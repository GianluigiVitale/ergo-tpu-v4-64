"""Header parse (synthetic + real index), expected tensors, §3.2 placement table (group E)."""
from __future__ import annotations

import json
import shutil
import struct

import numpy as np
import pytest

from ergo_tpu.config import Config, ModelConfig
from ergo_tpu.loader.convert import select_np
from ergo_tpu.loader.layout import build_layout, expected_shard, expected_tensors
from ergo_tpu.loader.safetensors_index import HeaderError, parse_header, read_index
from ergo_tpu.loader.source import LocalFileSource
from tests.loader.conftest import make_cfg


def real_cfg_dict(repo_root):
    return json.loads((repo_root / "fixtures/tokenizer/config.json").read_text())


def test_read_index_synthetic(tiny_ckpt, tmp_path):
    d, state = tiny_ckpt
    src = LocalFileSource(d)
    infos = read_index(src, cache_dir=tmp_path / "hc")
    assert set(infos) == set(state)
    for name, t in infos.items():
        raw = src.read(t.file, t.data_offset, t.nbytes)
        assert raw == state[name].tobytes(), name
        assert t.file == expected_shard(name, 5)
    assert len(list((tmp_path / "hc").glob("headers-*.json"))) == 1
    infos2 = read_index(src, cache_dir=tmp_path / "hc")       # header cache hit
    assert infos2 == infos


def test_truncated_and_bad_headers(tiny_ckpt, tmp_path):
    d, _ = tiny_ckpt
    bad = tmp_path / "bad"
    shutil.copytree(d, bad)
    f = bad / "model-00003-of-00005.safetensors"
    data = f.read_bytes()
    f.write_bytes(data[:-100])
    with pytest.raises(HeaderError, match="truncated"):
        read_index(LocalFileSource(bad))
    f.write_bytes(data[:6])
    with pytest.raises(Exception):
        read_index(LocalFileSource(bad))
    # truncated after the header was cached: the cached path still checks file sizes
    f.write_bytes(data)
    read_index(LocalFileSource(bad), cache_dir=tmp_path / "hc")
    f.write_bytes(data[:-1])
    with pytest.raises(HeaderError, match="truncated"):
        read_index(LocalFileSource(bad), cache_dir=tmp_path / "hc")
    # overlap / size / dtype errors
    with pytest.raises(HeaderError, match="overlap"):
        parse_header("f", {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                           "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}}, 16)
    with pytest.raises(HeaderError):
        parse_header("f", {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 4]}}, 16)
    with pytest.raises(HeaderError, match="dtype"):
        parse_header("f", {"a": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}, 16)
    # index names a tensor its shard does not contain
    f.write_bytes(data)
    idx = json.loads((bad / "model.safetensors.index.json").read_text())
    idx["weight_map"]["layers.9.ghost"] = "model-00003-of-00005.safetensors"
    (bad / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(HeaderError, match="missing"):
        read_index(LocalFileSource(bad))
    # implausible header length
    (bad / "model-00003-of-00005.safetensors").write_bytes(struct.pack("<Q", 1 << 40) + data[8:])
    with pytest.raises(HeaderError):
        read_index(LocalFileSource(bad))


def test_expected_tensors_match_real_index(repo_root):
    idx = json.loads((repo_root / "tests/fixtures/ergo_index.json").read_text())["weight_map"]
    m = ModelConfig.from_hf(real_cfg_dict(repo_root))
    exp = expected_tensors(m)
    assert len(idx) == 1275 and set(exp) == set(idx)
    n_files = len(set(idx.values()))
    assert n_files == 65
    assert all(expected_shard(k, n_files) == v for k, v in idx.items())
    assert exp["layers.1.feed_forward.up_proj"] == ("U8", (256, 4096, 4096))
    assert exp["layers.1.feed_forward.down_proj_scale"] == ("U8", (256, 8192, 128))
    assert exp["layers.0.attention.wqkv.weight"] == ("BF16", (10240, 8192))
    # num_layers_override restricts to the loaded layers
    cfg = Config.load(real_cfg_dict(repo_root), num_layers_override=2)
    assert set(expected_tensors(cfg)) == {k for k in idx if not k.startswith("layers.") or int(k.split(".")[1]) < 2}


@pytest.mark.parametrize("mesh_shape", [(8, 4), (4, 8), (32, 1)])
@pytest.mark.parametrize("shared", ["in_out", "out_in"])
def test_layout_table(tiny_ckpt, mesh_shape, shared):
    """Every chip block equals the §3.2 rule written out directly with numpy, and the blocks of all chips cover
    every byte of every source tensor."""
    _, st = tiny_ckpt
    if shared == "out_in":            # stored [out, in]: the transposes of the in_out tensors
        st = {k: (np.ascontiguousarray(v.T) if "shared_up_proj" in k or "shared_down_proj" in k else v)
              for k, v in st.items()}
    cfg = make_cfg(mesh_shape, shared_expert_layout=shared)
    lay = build_layout(cfg)
    m, me, mf, C = cfg.model, cfg.me, cfg.mf, cfg.chips
    H, D, Hq, Hkv, E, I = (m.hidden_size, m.head_dim, m.num_attention_heads, m.num_key_value_heads, m.num_experts,
                           m.moe_intermediate_size)
    G, el, i_f = Hq // C, E // me, I // mf
    covered = {n: np.zeros(a.size, bool) for n, a in st.items()}
    for leaf in lay.leaves:
        if leaf.source is None:
            continue
        a = st[leaf.source]
        idx = np.arange(a.size).reshape(a.shape)
        for e in range(me):
            for f in range(mf):
                c = e * mf + f
                blk = select_np(a, lay.select(leaf, (e, f)))
                t = leaf.target.split(".", 2)[-1]
                kv = cfg.kv_head_of_chip(c)
                if leaf.target in ("embed", "lm_head"):
                    want = a[c * a.shape[0] // C:(c + 1) * a.shape[0] // C]
                elif t == "attn.wqkv":
                    want = np.concatenate([a[c * G * D:(c + 1) * G * D], a[Hq * D + kv * D:Hq * D + (kv + 1) * D],
                                           a[Hq * D + Hkv * D + kv * D:Hq * D + Hkv * D + (kv + 1) * D]])
                elif t == "attn.wo":
                    want = a[:, c * G * D:(c + 1) * G * D]
                elif t == "ffn.up" and not m.is_moe(leaf.group):
                    n = a.shape[0] // C
                    want = a[c * n:(c + 1) * n]
                elif t == "ffn.down" and not m.is_moe(leaf.group):
                    n = a.shape[1] // C
                    want = a[:, c * n:(c + 1) * n]
                elif t.startswith("ffn.up.raw"):
                    want = a[e * el:(e + 1) * el, f * i_f:(f + 1) * i_f, :]
                elif t.startswith("ffn.down.raw"):
                    kb = a.shape[2] // mf
                    want = a[e * el:(e + 1) * el, :, f * kb:(f + 1) * kb]
                elif t == "ffn.shared_up":
                    n = a.shape[1] // C if shared == "in_out" else a.shape[0] // C
                    want = a[:, c * n:(c + 1) * n] if shared == "in_out" else a[c * n:(c + 1) * n]
                elif t == "ffn.shared_down":
                    n = a.shape[0] // C if shared == "in_out" else a.shape[1] // C
                    want = a[c * n:(c + 1) * n] if shared == "in_out" else a[:, c * n:(c + 1) * n]
                else:
                    assert leaf.placement == "rep", leaf.target
                    want = a
                assert blk.shape == want.shape and np.array_equal(blk.view(np.uint8), want.view(np.uint8)), \
                    (leaf.target, (e, f))
                covered[leaf.source][select_np(idx, lay.select(leaf, (e, f))).reshape(-1)] = True
    assert all(v.all() for v in covered.values()), [k for k, v in covered.items() if not v.all()]


def test_layout_shapes_agree_with_weight_specs():
    """B's weight_specs/weight_shapes (when landed) must equal the loader's leaves (DESIGN §2.3 vs §3.2)."""
    import jax
    from ergo_tpu.model import weights as W
    cfg = make_cfg((8, 4))
    try:
        specs, shapes = W.weight_specs(cfg), W.weight_shapes(cfg)
    except NotImplementedError:
        pytest.skip("model.weights.weight_specs not landed yet (group B)")
    lay = build_layout(cfg)
    flat_s = {jax.tree_util.keystr(p): v for p, v in jax.tree_util.tree_flatten_with_path(specs)[0]}
    flat_h = {jax.tree_util.keystr(p): v for p, v in jax.tree_util.tree_flatten_with_path(shapes)[0]}
    from ergo_tpu.loader.layout import partition_spec
    for leaf in lay.leaves:
        if leaf.placement == "expert":
            continue
        parts = leaf.target.split(".")
        key = "".join(f"[{p}]" if p.isdigit() else f".{p}" for p in parts)
        assert key in flat_s, key
        assert flat_s[key] == partition_spec(leaf.spec), key
        assert tuple(flat_h[key].shape) == leaf.global_shape, key


def test_layout_rejects_bad_mesh():
    cfg = make_cfg((8, 4))
    import dataclasses
    bad = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, mesh_shape=(3, 4)))
    with pytest.raises(ValueError):
        build_layout(bad)
