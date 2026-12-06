"""Verification (DESIGN §7.4) and the /dev/shm block cache (§7.5), group E."""
from __future__ import annotations

import json
import shutil

import ml_dtypes
import numpy as np
import pytest

from ergo_tpu.loader import load as L
from ergo_tpu.loader import verify as vf
from ergo_tpu.loader.safetensors_index import HeaderError, read_index
from ergo_tpu.loader.shm_cache import ShmCache
from ergo_tpu.loader.source import LocalFileSource
from tests.loader.ckpt import write_checkpoint
from tests.loader.conftest import TINY4, make_cfg, make_mesh
from tests.loader.test_load import assert_same


def test_check_block_rules():
    # MXFP4 data nibbles: every byte is legal, incl. 0x7F (-6,+6) and 0xFF (-6,-6)
    vf.check_block("layers.1.feed_forward.up_proj", "U8", np.array([0x7F, 0xFF, 0x00, 0x88] * 8, np.uint8))
    vf.check_block("layers.1.feed_forward.down_proj", "U8", np.arange(256, dtype=np.uint8))
    # scale bytes: [2, 252] ok (warning outside [90, 130]); 255 (NaN) / 1 / 0 / 253 rejected
    vf.check_block("layers.1.feed_forward.up_proj_scale", "U8", np.array([99, 126], np.uint8))
    with pytest.warns(UserWarning):
        vf.check_block("layers.1.feed_forward.up_proj_scale", "U8", np.array([2, 120], np.uint8))
    for bad in (255, 1, 0, 253):
        with pytest.raises(vf.VerifyError):
            vf.check_block("layers.1.feed_forward.down_proj_scale", "U8", np.array([120, bad], np.uint8))
    # finite checks on raw bits
    b = np.array([1.0, -2.0, 0.0], ml_dtypes.bfloat16)
    vf.check_block("x", "BF16", b.view(np.uint8))
    for v in (np.nan, np.inf, -np.inf):
        with pytest.raises(vf.VerifyError):
            vf.check_block("x", "BF16", np.array([1.0, v], ml_dtypes.bfloat16).view(np.uint8))
        with pytest.raises(vf.VerifyError):
            vf.check_block("x", "F32", np.array([1.0, v], np.float32).view(np.uint8))
    assert vf.nonfinite_count("F32", np.array([np.finfo(np.float32).max, 1e-45], np.float32).view(np.uint8)) == 0


def test_host_bitsum_matches_device():
    import jax.numpy as jnp
    rng = np.random.default_rng(0)
    for a in (rng.integers(0, 256, 1000, dtype=np.uint8), rng.standard_normal(999).astype(np.float32),
              rng.standard_normal(77).astype(ml_dtypes.bfloat16), rng.integers(-2**31, 2**31 - 1, 500, dtype=np.int32)):
        assert vf.host_bitsum(a) == int(vf._device_bitsum(jnp.asarray(a)))


def _corrupt(d, tmp, name, fn):
    """Copy the checkpoint and overwrite tensor `name` in place with fn(original array)."""
    out = tmp / ("bad-" + name.replace(".", "_"))
    shutil.copytree(d, out)
    src = LocalFileSource(out)
    t = read_index(src)[name]
    raw = bytearray((out / t.file).read_bytes())
    arr = np.frombuffer(bytes(raw[t.data_offset:t.data_offset + t.nbytes]), np.uint8).copy()
    arr = fn(arr)
    raw[t.data_offset:t.data_offset + t.nbytes] = arr.tobytes()
    (out / t.file).write_bytes(bytes(raw))
    return out


def _nan_bf16(a):
    u = a.view(np.uint16).copy()
    u[123] = 0x7FC0
    return u.view(np.uint8)


def _scale(v):
    def f(a):
        a = a.copy()
        a[77] = v
        return a
    return f


@pytest.mark.parametrize("name,fn,err", [
    ("layers.2.attention.wqkv.weight", _nan_bf16, "non-finite"),
    ("layers.1.feed_forward.up_proj_scale", _scale(255), "scale"),
    ("layers.3.feed_forward.down_proj_scale", _scale(1), "scale"),
])
def test_load_rejects_bad_tensors(tiny_ckpt, tmp_path, name, fn, err):
    d, _ = tiny_ckpt
    bad = _corrupt(d, tmp_path, name, fn)
    cfg, mesh = make_cfg((8, 4)), make_mesh((8, 4))
    with pytest.raises(vf.VerifyError, match=err):
        L.load_weights(cfg, mesh, LocalFileSource(bad))
    # verify="none" loads it anyway (diagnostics)
    L.load_weights(make_cfg((8, 4), num_layers_override=1), mesh, LocalFileSource(bad), verify="none")


def test_load_accepts_nibble_bytes_7f_ff(tiny_ckpt, tmp_path):
    d, _ = tiny_ckpt
    ok = _corrupt(d, tmp_path, "layers.1.feed_forward.down_proj", lambda a: np.where(a % 2 == 0, 0x7F, 0xFF).astype(np.uint8))
    cfg, mesh = make_cfg((8, 4), num_layers_override=2), make_mesh((8, 4))
    w = L.load_weights(cfg, mesh, LocalFileSource(ok), verify="full")
    assert w.layers[1].ffn.down.data.shape[0] == 32


def test_truncated_shard_rejected(tiny_ckpt, tmp_path):
    d, _ = tiny_ckpt
    bad = tmp_path / "trunc"
    shutil.copytree(d, bad)
    f = bad / "model-00004-of-00005.safetensors"
    f.write_bytes(f.read_bytes()[:-4096])
    with pytest.raises(HeaderError, match="truncated"):
        L.load_weights(make_cfg((8, 4)), make_mesh((8, 4)), LocalFileSource(bad))


def test_check_header(tiny_ckpt, tmp_path):
    d, st = tiny_ckpt
    infos = read_index(LocalFileSource(d))
    vf.check_header(make_cfg((8, 4)), infos)
    vf.check_header(make_cfg((8, 4), num_layers_override=2), infos)
    bad = dict(st)
    bad["layers.1.feed_forward.router_bias"] = np.zeros(31, np.float32)
    d2, _ = write_checkpoint(tmp_path / "hdr", TINY4, state=bad)
    with pytest.raises(vf.VerifyError, match="router_bias"):
        vf.check_header(make_cfg((8, 4)), read_index(LocalFileSource(d2)))
    extra = {k: v for k, v in infos.items()}
    extra["layers.1.feed_forward.unknown"] = infos["norm.weight"]
    with pytest.raises(vf.VerifyError, match="unexpected"):
        vf.check_header(make_cfg((8, 4)), extra)


def test_manifest_and_device_checksum(tiny_ckpt, tmp_path):
    import jax
    d, _ = tiny_ckpt
    cfg, mesh = make_cfg((8, 4), num_layers_override=1), make_mesh((8, 4))
    w = L.load_weights(cfg, mesh, LocalFileSource(d), manifest_dir=tmp_path)
    man = vf.read_manifest(tmp_path / "load_manifest.rank0.json")
    assert len(man) > 0 and all(r["nbytes"] > 0 for r in man)
    golden = [dict(r) for r in man]
    golden[3]["crc32"] ^= 1
    assert len(vf.compare_manifest(man, golden)) == 1
    bad_path = tmp_path / "golden.json"
    vf.write_manifest(bad_path, golden)
    with pytest.raises(L.LoadError, match="golden"):
        L.load_weights(cfg, mesh, LocalFileSource(d), golden_manifest=bad_path)
    # device checksums: per chip, equal to the host value; a misplaced shard is detected
    sums = vf.device_checksums(w, mesh)
    assert len(sums[".embed"]) == 32
    emb = np.asarray(w.embed)
    assert sums[".embed"][(2, 1)] == vf.host_bitsum(emb[2 * 4 + 1])
    shards = sorted(w.embed.addressable_shards, key=lambda s: s.index[0].start)
    datas = [s.data for s in shards]
    swapped = [jax.device_put(datas[1], shards[0].device), jax.device_put(datas[0], shards[1].device)] + datas[2:]
    arr = jax.make_array_from_single_device_arrays(w.embed.shape, w.embed.sharding, swapped)
    s2 = vf.chip_bitsums(arr, mesh)
    assert s2[(0, 0)] == vf.host_bitsum(emb[1]) != vf.host_bitsum(emb[0])


class CountingSource(LocalFileSource):
    def __init__(self, root):
        super().__init__(root)
        self.bytes = 0

    def read(self, file, offset, length):
        if file.endswith(".safetensors") and offset >= 8 + 0 and length > 64:
            self.bytes += length
        return super().read(file, offset, length)


def test_shm_cache_roundtrip_and_corruption(tiny_ckpt, tmp_path):
    d, _ = tiny_ckpt
    cfg, mesh = make_cfg((8, 4)), make_mesh((8, 4))
    root = tmp_path / "shm"
    s1 = CountingSource(d)
    r1, r2, r3 = {}, {}, {}
    w1 = L.load_weights(cfg, mesh, s1, shm_cache=root, shm_reserve_bytes=0, report=r1)
    files = sorted(root.rglob("layer*.bin"))
    assert len(files) == 5 and r1["shm_cache"]["bytes_written"] > 0
    s2 = CountingSource(d)
    w2 = L.load_weights(cfg, mesh, s2, shm_cache=root, shm_reserve_bytes=0, report=r2)
    assert_same(w1, w2)
    assert r2["shm_cache"]["hits"] == 5 and s2.bytes < s1.bytes // 50       # headers only
    # corrupt one layer file -> crc mismatch -> that layer re-read from the source, result still exact
    f = [p for p in files if p.name == "layer2.bin"][0]
    raw = bytearray(f.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    f.write_bytes(bytes(raw))
    s3 = CountingSource(d)
    w3 = L.load_weights(cfg, mesh, s3, shm_cache=root, shm_reserve_bytes=0, report=r3)
    assert_same(w1, w3)
    assert r3["shm_cache"]["corrupt"] == 1 and r3["shm_cache"]["hits"] == 4 and s3.bytes > s2.bytes
    # the bad entry was rewritten by the re-read
    assert ShmCache(root, f.parts[-4], f.parts[-3], 0).get(2) is not None
    # truncated sidecar -> miss, not a crash
    js = f.with_suffix(".json")
    js.write_text(json.dumps({"layer": 2, "total": 5, "blocks": []}))
    assert ShmCache(root, f.parts[-4], f.parts[-3], 0).get(2) is None


def test_group_a_checkpoint_loads(tmp_path):
    """A's real-format TINY writer (when landed) loads through the same path on 32 CPU devices."""
    from ergo_tpu.synthetic import make_ckpt
    from ergo_tpu.synthetic.configs import TINY
    try:
        d = make_ckpt.make_checkpoint(tmp_path / "a", TINY, seed=0)
    except NotImplementedError:
        pytest.skip("synthetic.make_ckpt not landed yet (group A)")
    cfg = make_cfg((8, 4), cfg_dict=TINY)
    w = L.load_weights(cfg, make_mesh((8, 4)), LocalFileSource(d), verify="full")
    assert len(w.layers) == TINY["num_hidden_layers"]


def test_shm_cache_space_guard_and_failed_write_cleanup(tmp_path, monkeypatch):
    """Review fix: a write that would leave less than the reserve free is skipped and disables the cache; a failing
    write removes its partial *.tmp files and disables the cache; stale *.tmp files are swept on open."""
    import numpy as np
    from ergo_tpu.loader import shm_cache as sc
    blocks = {"a": np.arange(1000, dtype=np.uint8), "b": np.ones(300, np.uint8)}
    c = ShmCache(tmp_path, "i", "p", 0, reserve_bytes=10**6)
    monkeypatch.setattr(sc, "free_bytes", lambda p: 10**6 + 100)            # less than layer + reserve
    c.put(0, blocks)
    assert c.disabled and "reserve" in c.disabled and not list(tmp_path.rglob("*.bin*"))
    c.put(1, blocks)                                                          # stays off for the rest of the load
    assert not list(tmp_path.rglob("*.bin*"))
    monkeypatch.setattr(sc, "free_bytes", lambda p: 10**12)
    c2 = ShmCache(tmp_path, "i", "p", 0, reserve_bytes=0)
    real_replace = sc.os.replace

    def enospc(a, b):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(sc.os, "replace", enospc)
    c2.put(0, blocks)
    assert c2.disabled and "write of layer 0" in c2.disabled
    assert not list(tmp_path.rglob("*.tmp")) and not list(tmp_path.rglob("layer0.bin"))
    monkeypatch.setattr(sc.os, "replace", real_replace)
    # a stale tmp from a crashed process is swept when the cache is opened; a good write still round-trips
    (c2.dir / "layer5.bin.tmp").write_bytes(b"x" * 10)
    c3 = ShmCache(tmp_path, "i", "p", 0, reserve_bytes=0)
    assert c3.stats["stale_tmp_removed"] == 1 and not list(tmp_path.rglob("*.tmp"))
    c3.put(3, blocks)
    got = c3.get(3)
    assert np.array_equal(got["a"], blocks["a"]) and np.array_equal(got["b"], blocks["b"])
