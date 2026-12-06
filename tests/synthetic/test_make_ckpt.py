"""Group A: synthetic checkpoint has the real names / dtypes / shapes / shard layout / MXFP4 packing."""
from __future__ import annotations

import hashlib
import json
import re
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.reference.mxfp import dequant_mxfp4
from ergo_tpu.reference.naive import load_state, read_safetensors
from ergo_tpu.synthetic.configs import SMALL, TINY
from ergo_tpu.synthetic.make_ckpt import (SCALE_MAX, SCALE_MIN, make_checkpoint, nbytes_of, shard_name,
                                          tensor_specs)

REPO = Path(__file__).resolve().parents[2]
REAL_INDEX = REPO / "tests" / "fixtures" / "ergo_index.json"
REAL_CONFIG = REPO / "fixtures" / "tokenizer" / "config.json"

MICRO = dict(TINY, hidden_size=256, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
             head_dim=32, num_experts=16, moe_intermediate_size=128, intermediate_size=128,
             shared_intermediate_size=256, first_dense_intermediate_size=512, vocab_size=512, model_flavor="micro")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    t0 = time.perf_counter()
    make_checkpoint(d, TINY, seed=0)
    return d, time.perf_counter() - t0


def _header(path: Path) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        assert n % 8 == 0
        h = json.loads(f.read(n))
    h.pop("__metadata__")
    return h


def test_tiny_generation_is_fast(tiny):
    _, dt = tiny
    assert dt < 10.0, f"TINY generation took {dt:.1f} s"


def test_real_config_specs_equal_real_index():
    real = json.loads(REAL_INDEX.read_text(encoding="utf-8"))
    cfg = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))
    specs = tensor_specs(cfg)
    assert set(specs) == set(real["weight_map"]) and len(specs) == 1275
    n = cfg["num_hidden_layers"] + 1
    for name, (_, _, k) in specs.items():
        assert real["weight_map"][name] == shard_name(k, n), name
    assert sum(nbytes_of(dt, sh) for dt, sh, _ in specs.values()) == real["metadata"]["total_size"]
    # spot shapes from u3/u6 (real header)
    assert specs["layers.1.feed_forward.up_proj"][:2] == ("U8", (256, 4096, 4096))
    assert specs["layers.1.feed_forward.down_proj_scale"][:2] == ("U8", (256, 8192, 128))
    assert specs["layers.0.attention.wqkv.weight"][:2] == ("BF16", (10240, 8192))
    assert specs["layers.5.feed_forward.gate_kernel"][:2] == ("BF16", (8192, 256))
    assert specs["tok_embeddings.weight"][:2] == ("F32", (262144, 8192))
    assert specs["output.weight"][:2] == ("BF16", (262144, 8192))


def test_tiny_names_shards_dtypes(tiny):
    d, _ = tiny
    real = json.loads(REAL_INDEX.read_text(encoding="utf-8"))["weight_map"]
    L = TINY["num_hidden_layers"]
    want = {k for k in real if not k.startswith("layers.") or int(k.split(".")[1]) < L}
    index = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = index["weight_map"]
    assert set(wm) == want                                    # generated names == real names for layers < L
    files = sorted(set(wm.values()))
    assert files == [shard_name(k, L + 1) for k in range(1, L + 2)]
    for name, f in wm.items():
        m = re.match(r"layers\.(\d+)\.", name)
        assert f == shard_name(int(m.group(1)) + 2 if m else 1, L + 1)
    specs = tensor_specs(TINY)
    total = 0
    for f in files:
        for name, h in _header(d / f).items():
            dt, sh, _ = specs[name]
            assert (h["dtype"], tuple(h["shape"])) == (dt, sh), name
            total += h["data_offsets"][1] - h["data_offsets"][0]
    assert total == index["metadata"]["total_size"]
    assert json.loads((d / "config.json").read_text(encoding="utf-8")) == json.loads(json.dumps(TINY))


def test_tiny_readable_by_safetensors_library(tiny):
    import torch
    from safetensors import safe_open
    d, _ = tiny
    f = d / shard_name(3, 9)
    ours = read_safetensors(f)
    with safe_open(str(f), framework="pt") as st:
        assert set(st.keys()) == set(ours)
        for k in st.keys():
            t = st.get_tensor(k)
            if t.dtype == torch.bfloat16:
                np.testing.assert_array_equal(t.float().numpy(), ours[k].astype(np.float32))
            else:
                np.testing.assert_array_equal(t.numpy(), ours[k])


def test_tiny_values_realistic(tiny):
    d, _ = tiny
    cfg, st = load_state(d)
    for k, a in st.items():
        if a.dtype != np.uint8:
            assert np.all(np.isfinite(a.astype(np.float32))), k
    for i in range(1, cfg["num_hidden_layers"]):
        for w in ("up_proj", "down_proj"):
            s = st[f"layers.{i}.feed_forward.{w}_scale"]
            assert s.min() == SCALE_MIN and s.max() == SCALE_MAX, (i, w, s.min(), s.max())
            assert 110 <= np.median(s) <= 122
        deq = dequant_mxfp4(st[f"layers.{i}.feed_forward.up_proj"][:2], st[f"layers.{i}.feed_forward.up_proj_scale"][:2])
        assert np.all(np.isfinite(deq)) and deq.shape == (2, cfg["moe_intermediate_size"], cfg["hidden_size"])
    rs = np.concatenate([st[f"layers.{i}.post_{n}_residual.scale"] for i in range(8) for n in ("attention", "ffn")])
    assert 0.2 < np.mean(rs < 1.0) < 0.8                       # both branches of the S1 coefficient formula
    assert st["tok_embeddings.weight"].dtype == np.float32
    assert str(st["output.weight"].dtype) == "bfloat16"


def _digest(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(d.glob("*.safetensors")):
        h.update(f.read_bytes())
    return h.hexdigest()


def test_deterministic_in_seed(tmp_path):
    a, b, c = (make_checkpoint(tmp_path / x, MICRO, seed=s) for x, s in (("a", 7), ("b", 7), ("c", 8)))
    assert _digest(a) == _digest(b) != _digest(c)


def test_real_vocab_copies_tokenizer(tmp_path):
    cfg = dict(MICRO, hidden_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, first_dense_intermediate_size=64, vocab_size=262144)
    d = make_checkpoint(tmp_path / "rv", cfg, seed=0)
    for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja"):
        assert (d / f).read_bytes() == (REPO / "fixtures" / "tokenizer" / f).read_bytes()


def test_bad_shard_count(tmp_path):
    with pytest.raises(ValueError):
        make_checkpoint(tmp_path / "x", MICRO, seed=0, n_shards=3)


def test_small_specs():
    specs = tensor_specs(SMALL)
    assert specs["layers.1.feed_forward.up_proj"][1] == (64, 1024, 512)
    assert specs["layers.1.feed_forward.down_proj_scale"][1] == (64, 1024, 32)
