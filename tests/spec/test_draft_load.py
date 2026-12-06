"""SPEC-DECODE §1 / §9 S2: the DSpark draft loads sharded on the mesh, deterministically, through the target loader
code (DraftLayout + plan_draft_host + the allowlisted GcsSource). Every chip block is checked against an independent
spelling of the §1 table (`want_block`); mutants (wrong kv head, renamed / F32 / missing tensor, wrong sha pin, a flipped
data byte under verify=full, a URL outside the allowlist) must fail."""
from __future__ import annotations

import concurrent.futures as cf
import json
import struct

import jax
import numpy as np
import pytest

from ergo_tpu.config import Config
from ergo_tpu.loader import draft as LD
from ergo_tpu.loader import load as L
from ergo_tpu.loader.layout import DRAFT_GLOBAL_LEAVES, DRAFT_LAYER_LEAVES, DraftLayout
from ergo_tpu.loader.plan import host_chips, plan_draft_host, plan_sha, plan_summary
from ergo_tpu.loader.safetensors_index import TensorInfo, read_single
from ergo_tpu.loader.source import (ALLOWED_GCS_PREFIX, DRAFT_GCS_PREFIX, GcsSource, LocalFileSource, SourceError,
                                    parse_gcs_url)
from ergo_tpu.loader.verify import VerifyError, read_manifest
from ergo_tpu.model import draft_weights as DW
from ergo_tpu.synthetic.configs import TINY
from ergo_tpu.synthetic.make_ckpt import DSPARK_CONFIG, write_safetensors
from tests.loader.conftest import make_mesh, sim_host
from tests.loader.fake_gcs import FakeClient, FakeStore
from tests.spec.conftest import spec_config

FIX = __import__("pathlib").Path(__file__).resolve().parents[1] / "fixtures" / "dspark"


def want_block(state: dict, cfg: Config, target: str, c: int) -> np.ndarray:
    """Independent spelling of the §1 table: chip c's block of a draft leaf."""
    d, C = cfg.draft, cfg.chips
    G, D = d.num_attention_heads // C, d.head_dim
    kv = c * d.num_key_value_heads // C
    parts = target.split(".")
    leaf = parts[-1]
    if parts[1] == "layers":
        i = int(parts[2])
        src = {"wq": "self_attn.q_proj", "wk": "self_attn.k_proj", "wv": "self_attn.v_proj", "wo": "self_attn.o_proj",
               "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm", "input_norm": "input_layernorm",
               "post_attn_norm": "post_attention_layernorm", "gate": "mlp.gate_proj", "up": "mlp.up_proj",
               "down": "mlp.down_proj"}[leaf]
        a = state[f"layers.{i}.{src}.weight"]
    else:
        a = state[{"fc": "fc", "hidden_norm": "hidden_norm", "norm": "norm", "markov_w1": "markov_head.markov_w1",
                   "markov_w2": "markov_head.markov_w2"}[leaf] + ".weight"]
    if a.ndim == 1:
        return a
    if leaf == "wq":
        return a[c * G * D:(c + 1) * G * D]
    if leaf in ("wk", "wv"):
        return a[kv * D:(kv + 1) * D]
    if leaf == "wo":
        return a[:, c * G * D:(c + 1) * G * D]
    if leaf == "down":
        n = a.shape[1] // C
        return a[:, c * n:(c + 1) * n]
    n = a.shape[0] // C                                           # fc, gate, up, markov_w1/w2: row blocks
    return a[c * n:(c + 1) * n]


def _bytes(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a)).view(np.uint8).tobytes()


def read_plan_blocks(cfg, src, infos, plans):
    """Execute the host plans with the loader's reader -> {(target, chip): u8 buffer}."""
    lay = DraftLayout(cfg)
    got = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for plan in plans:
            stats = {"read_bytes": 0, "read_s": 0.0}
            for g in lay.groups:
                bufs = L._GroupRead(plan, g, src, ex, L._ByteBudget(1 << 20), None, stats).result()
                for b in plan.blocks:
                    if b.group == g:
                        got[(b.target, b.chip)] = bufs[b.parts]
            assert stats["read_bytes"] == plan.total_bytes
    return lay, got


def host_plans(cfg, mesh, infos):
    return [plan_draft_host(cfg, infos, host_chips(mesh, host_of=sim_host, rank=r), rank=r) for r in range(8)]


@pytest.mark.parametrize("mesh_shape", [(8, 4), (32, 1)])
def test_draft_plan_bit_exact_8_hosts(tiny_draft, mesh_shape):
    d, _, state = tiny_draft
    cfg = spec_config(mesh_shape)
    cfg.validate(device_count=32)
    mesh = make_mesh(mesh_shape)
    src = LocalFileSource(d)
    infos = read_single(src)
    plans = host_plans(cfg, mesh, infos)
    assert all(len(p.blocks) and len({b.chip for b in p.blocks}) == 4 for p in plans)
    lay, got = read_plan_blocks(cfg, src, infos, plans)
    want_keys = {(lf.target, ch) for lf in lay.leaves for ch in lay.chips()}
    assert set(got) == want_keys                                  # every (leaf, chip) exactly once over 8 hosts
    assert {lf.source for lf in lay.leaves} == set(infos) - {"confidence_head.proj.weight", "confidence_head.proj.bias"}
    n_cmp = 0
    for (t, (e, f)), buf in got.items():
        w = want_block(state, cfg, t, e * cfg.mf + f)
        assert buf.tobytes() == _bytes(w), (t, (e, f))
        n_cmp += 1
    assert n_cmp == len(lay.leaves) * 32 == (5 + 11 * 5) * 32     # fail closed on the count
    again = host_plans(cfg, mesh, read_single(src))
    assert [plan_sha(p) for p in again] == [plan_sha(p) for p in plans]          # deterministic plan
    per_chip = {}
    for p in plans:                                               # device bytes per chip == the HBM formula
        for b in p.blocks:
            per_chip[b.chip] = per_chip.get(b.chip, 0) + b.nbytes
    assert set(per_chip.values()) == {cfg.draft_weight_bytes()}
    src.close()


def test_draft_plan_mutant_wrong_kv_head_fails(tiny_draft, monkeypatch):
    """Mutant: chip c gets kv head c % 8 instead of c // 4 -> the k/v blocks no longer match the §1 table."""
    d, _, state = tiny_draft
    cfg = spec_config((8, 4))
    mesh = make_mesh((8, 4))
    monkeypatch.setattr(Config, "draft_kv_head_of_chip", lambda self, c: c % 8)
    src = LocalFileSource(d)
    infos = read_single(src)
    _, got = read_plan_blocks(cfg, src, infos, host_plans(cfg, mesh, infos))
    bad = {t.split(".")[-1] for (t, (e, f)), buf in got.items()
           if buf.tobytes() != _bytes(want_block(state, cfg, t, e * cfg.mf + f))}
    assert bad == {"wk", "wv"}
    src.close()


@pytest.fixture(scope="module")
def loaded(tiny_draft):
    d, _, state = tiny_draft
    cfg = spec_config((8, 4))
    mesh = make_mesh((8, 4))
    rep = {}
    w = LD.load_draft_weights(cfg, mesh, LocalFileSource(d), report=rep, verify="full",
                              expect_sha256=LD.read_sums(LocalFileSource(d))["model.safetensors"])
    return cfg, mesh, w, rep


def test_load_draft_weights_places_the_table(loaded, tiny_draft):
    cfg, mesh, w, rep = loaded
    _, _, state = tiny_draft
    specs = DW.draft_weight_specs(cfg)
    shapes = DW.draft_weight_shapes(cfg)
    fw = jax.tree_util.tree_flatten_with_path(w)[0]
    fs = jax.tree_util.tree_leaves(specs, is_leaf=lambda x: isinstance(x, jax.sharding.PartitionSpec))
    fsh = jax.tree_util.tree_leaves(shapes)
    assert len(fw) == len(fs) == len(fsh) == 5 + 11 * 5
    n_cmp = 0
    for (path, arr), spec, sh in zip(fw, fs, fsh):
        assert arr.sharding.spec == spec and arr.shape == sh.shape and arr.dtype == sh.dtype, path
        keys = [getattr(k, "name", getattr(k, "idx", None)) for k in path]
        target = "draft." + (f"layers.{keys[1]}.{keys[2]}" if keys[0] == "layers" else keys[0])
        host = np.asarray(arr)
        for c in range(32):
            blk = host if spec == jax.sharding.PartitionSpec() else host[c]
            assert _bytes(blk) == _bytes(want_block(state, cfg, target, c)), (target, c)
            n_cmp += 1
    assert n_cmp == 60 * 32
    assert rep["device_checks"] == 60 * 32 and rep["sha256"] == rep["pinned_sha256"]
    ref = LD.draft_from_state_dict(cfg, mesh, state, check=True)
    for a, b in zip(jax.tree_util.tree_leaves(w), jax.tree_util.tree_leaves(ref)):
        assert a.sharding.is_equivalent_to(b.sharding, a.ndim) and _bytes(a) == _bytes(b)


def test_load_is_deterministic_and_gcs_allowlisted(loaded, tiny_draft, tmp_path):
    """Second load through the fake GCS under models/Ergo-dspark/ (with injected failures + retries): identical bits,
    identical manifest crc32s, same plan sha."""
    cfg, mesh, w, rep = loaded
    d, _, _ = tiny_draft
    store = FakeStore(d, "models/Ergo-dspark/", fail_every=7)
    src = GcsSource(DRAFT_GCS_PREFIX, client=FakeClient(store), backoff_s=0.0)
    rep2 = {}
    w2 = LD.load_draft_weights(cfg, mesh, src, report=rep2, manifest_dir=tmp_path)
    assert store.failures > 0
    assert rep2["plan_sha"] == rep["plan_sha"]
    for a, b in zip(jax.tree_util.tree_leaves(w), jax.tree_util.tree_leaves(w2)):
        assert _bytes(a) == _bytes(b)
    LD.load_draft_weights(cfg, mesh, LocalFileSource(d), manifest_dir=tmp_path / "local")
    a = read_manifest(tmp_path / "load_manifest_draft.rank0.json")
    b = read_manifest(tmp_path / "local" / "load_manifest_draft.rank0.json")
    assert len(a) == 60 * 32 and a == b                           # same blocks, same crc32s, gcs vs local


def test_gcs_allowlist():
    for ok in (ALLOWED_GCS_PREFIX, DRAFT_GCS_PREFIX, DRAFT_GCS_PREFIX.rstrip("/")):
        assert parse_gcs_url(ok)[0] == "YOUR_BUCKET"
    for bad in ("gs://YOUR_BUCKET/models/Ergo-dspark-evil/", "gs://YOUR_BUCKET/models/",
                "gs://other-bucket/models/Ergo-dspark/", "gs://YOUR_BUCKET/models/Ergo-dspark/../x/",
                "gs://YOUR_BUCKET/models/Ergo-dsparkX"):
        with pytest.raises(SourceError):
            parse_gcs_url(bad)


def _rewrite(tmp_path, d, edit):
    from ergo_tpu.reference.naive import read_safetensors
    st = {k: np.array(v) for k, v in read_safetensors(d / "model.safetensors").items()}
    edit(st)
    out = tmp_path / "mut"
    out.mkdir()
    write_safetensors(out / "model.safetensors", st)
    (out / "config.json").write_bytes((d / "config.json").read_bytes())
    return out


@pytest.mark.parametrize("name", ["renamed", "f32", "missing_confidence", "extra"])
def test_header_mutants_fail(tiny_draft, tmp_path, name):
    d, _, _ = tiny_draft
    cfg = spec_config((8, 4))
    mesh = make_mesh((8, 4))

    def edit(st):
        if name == "renamed":
            st["layers.0.self_attn.qproj.weight"] = st.pop("layers.0.self_attn.q_proj.weight")
        elif name == "f32":
            st["norm.weight"] = st["norm.weight"].astype(np.float32)
        elif name == "missing_confidence":
            st.pop("confidence_head.proj.bias")
        else:
            st["lm_head.weight"] = st["norm.weight"].copy()
    out = _rewrite(tmp_path, d, edit)
    with pytest.raises(VerifyError, match="draft checkpoint header mismatch"):
        LD.load_draft_weights(cfg, mesh, LocalFileSource(out))


def test_sha_pin_and_full_verify_mutants_fail(tiny_draft, tmp_path):
    d, _, _ = tiny_draft
    cfg = spec_config((8, 4))
    mesh = make_mesh((8, 4))
    with pytest.raises(L.LoadError, match="pinned"):
        LD.load_draft_weights(cfg, mesh, LocalFileSource(d), expect_sha256=LD.DRAFT_SHA256)   # the real sha != TINY
    # one flipped mantissa bit inside fc.weight, SHA256SUMS unchanged: standard verify cannot see it, full must
    mut = tmp_path / "flip"
    mut.mkdir()
    for f in ("config.json", "SHA256SUMS"):
        (mut / f).write_bytes((d / f).read_bytes())
    raw = bytearray((d / "model.safetensors").read_bytes())
    (n,) = struct.unpack("<Q", raw[:8])
    hdr = json.loads(raw[8:8 + n])
    raw[8 + n + hdr["fc.weight"]["data_offsets"][0] + 100] ^= 0x01
    (mut / "model.safetensors").write_bytes(bytes(raw))
    LD.load_draft_weights(cfg, mesh, LocalFileSource(mut), verify="standard")
    with pytest.raises(L.LoadError, match="content sha"):
        LD.load_draft_weights(cfg, mesh, LocalFileSource(mut), verify="full")
    (mut / "SHA256SUMS").unlink()
    with pytest.raises(L.LoadError, match="needs SHA256SUMS"):
        LD.load_draft_weights(cfg, mesh, LocalFileSource(mut), verify="full")


def test_layout_tables_agree_with_model_tree():
    assert DRAFT_LAYER_LEAVES == DW.LAYER_LEAVES and DRAFT_GLOBAL_LEAVES == DW.GLOBAL_LEAVES


def test_real_draft_plan_summary(capsys):
    """[E] per-host read of the real draft from the real header offsets (tests/fixtures/dspark): device bytes per chip
    == Config.draft_weight_bytes() (218.3 MB), read bytes per host recorded (o_proj / down_proj column blocks are
    read as whole-tensor envelopes, as the target's wo)."""
    raw = (FIX / "model.safetensors.header").read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    hdr = json.loads(raw[8:8 + n])
    infos = {k: TensorInfo(k, "model.safetensors", v["dtype"], tuple(v["shape"]), 8 + n + v["data_offsets"][0],
                           v["data_offsets"][1] - v["data_offsets"][0]) for k, v in hdr.items() if k != "__metadata__"}
    target = dict(TINY, hidden_size=8192, head_dim=128, vocab_size=262144, num_hidden_layers=64)
    cfg = spec_config((8, 4), target=target, draft=DSPARK_CONFIG)
    mesh_ids = np.arange(32).reshape(8, 4)
    out = []
    for r in (0, 7):
        chips = {(r, f): int(mesh_ids[r, f]) for f in range(4)}
        plan = plan_draft_host(cfg, infos, chips, rank=r)
        per_chip = {}
        for b in plan.blocks:
            per_chip[b.chip] = per_chip.get(b.chip, 0) + b.nbytes
        assert set(per_chip.values()) == {cfg.draft_weight_bytes()} == {218_302_976}
        s = plan_summary(plan)
        assert s["max_read"] <= 64 << 20
        out.append(s)
    with capsys.disabled():
        for s in out:
            print(f"\n[E] real draft plan rank {s['rank']}: read {s['read_bytes'] / 1e9:.2f} GB, useful "
                  f"{s['useful_bytes'] / 1e9:.3f} GB, amplification {s['amplification']:.2f}, {s['reads']} reads")
