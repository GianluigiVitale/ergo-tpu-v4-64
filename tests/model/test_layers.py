"""Unit ops of ergo_tpu.model.layers / moe.route vs numpy and A's numpy references (DESIGN §2.5)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from ergo_tpu import numerics
from ergo_tpu.model import layers as L

BF = ml_dtypes.bfloat16


def _bf(x):
    with np.errstate(over="ignore"):
        return np.asarray(x, np.float32).astype(BF).astype(np.float32)


def test_rnd_and_bf16():
    x = np.random.default_rng(0).standard_normal(4096).astype(np.float32) * 100
    assert np.array_equal(np.asarray(L.rnd(jnp.asarray(x))), _bf(x))
    assert np.asarray(jax.jit(L.rnd)(jnp.asarray(x))).dtype == np.float32
    assert np.array_equal(np.asarray(jax.jit(L.rnd)(jnp.asarray(x))), _bf(x))   # not dropped under jit


def test_dot_f32_requires_bf16():
    a = jnp.ones((4, 8), jnp.bfloat16)
    assert L.dot_f32(a, jnp.ones((8, 3), jnp.bfloat16)).dtype == jnp.float32
    assert L.dot_f32(a, jnp.ones((3, 8), jnp.bfloat16), "nt").shape == (4, 3)
    with pytest.raises(TypeError):
        L.dot_f32(a.astype(jnp.float32), jnp.ones((8, 3), jnp.bfloat16))


def test_rmsnorm_and_gated_residual():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 512)).astype(np.float32) * 3
    w = (1 + 0.1 * rng.standard_normal(512)).astype(np.float32)
    ref = x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-12) * w
    got = np.asarray(L.rmsnorm(jnp.asarray(x), jnp.asarray(w), 1e-12))
    assert np.abs(got - ref).max() < 3e-6 * np.abs(ref).max()
    bc, rc = numerics.residual_coefs(rng.uniform(-3, 3, 512).astype(np.float32))
    h = rng.standard_normal((5, 512)).astype(np.float32)
    assert np.array_equal(np.asarray(L.gated_residual(jnp.asarray(got), jnp.asarray(h), jnp.asarray(bc),
                                                      jnp.asarray(rc))), bc * got + rc * h)


@pytest.mark.parametrize("pos", [0, 1, 511, 512, 100000])
def test_rope_interleaved_positions(pos):
    D = 128
    cos, sin = numerics.rope_table(pos + 1, D, 1e6)
    rng = np.random.default_rng(pos)
    x = _bf(rng.standard_normal((1, 3, D)))
    c, s = cos[pos:pos + 1], sin[pos:pos + 1]
    got = np.asarray(L.rope_interleaved(jnp.asarray(x), jnp.asarray(c), jnp.asarray(s)))
    x0, x1 = x[..., 0::2].astype(np.float64), x[..., 1::2].astype(np.float64)
    c64, s64 = c[:, None, :].astype(np.float64), s[:, None, :].astype(np.float64)
    ref = np.stack([x0 * c64 - x1 * s64, x0 * s64 + x1 * c64], -1).reshape(x.shape)
    assert np.abs(got - ref).max() < 1e-6 * max(1.0, np.abs(ref).max())
    # pairs are interleaved (2j, 2j+1), not half-split: a rotation by 0 is the identity
    if pos == 0:
        assert np.array_equal(got, x)


def test_qk_norm_two_roundings():
    rng = np.random.default_rng(3)
    D = 32
    x = _bf(rng.standard_normal((7, 4, D)) * 5)
    w = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    q1 = np.asarray(L.qk_norm(jnp.asarray(x, jnp.bfloat16), jnp.asarray(w), 1e-12))
    assert q1.dtype == jnp.bfloat16
    ref1 = _bf(x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-12) * w)
    assert np.mean(q1.astype(np.float32) != ref1) < 0.01      # f32 vs f64 rms: rare 1-ulp ties only
    cos, sin = numerics.rope_table(16, D, 1e6)
    pos = np.arange(7) + 3
    q2 = L.rope_interleaved(jnp.asarray(q1).astype(jnp.float32), jnp.asarray(cos[pos]), jnp.asarray(sin[pos]))
    q2 = np.asarray(q2.astype(jnp.bfloat16)).astype(np.float32)          # rounding #2
    x0, x1 = q1.astype(np.float32)[..., 0::2], q1.astype(np.float32)[..., 1::2]
    c, s = cos[pos][:, None], sin[pos][:, None]
    ref2 = _bf(np.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).reshape(q1.shape))
    assert np.mean(q2 != ref2) < 0.01


def test_relu2_bf16():
    u = jnp.asarray(_bf(np.linspace(-4, 4, 4096)), jnp.bfloat16)
    got = np.asarray(L.relu2_bf16(u)).astype(np.float32)
    ref = _bf(np.maximum(np.asarray(u, np.float32), 0) ** 2)
    assert np.array_equal(got, ref)


def _all_bf16_blocks():
    bits = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    v = bits.view(BF).astype(np.float32)
    v = v[np.isfinite(v)]
    v = np.concatenate([v, np.zeros((-len(v)) % 32, np.float32)])
    return v.reshape(-1, 32)


def _edge_blocks():
    rng = np.random.default_rng(5)
    blocks = [np.zeros(32), np.full(32, 448.0), np.full(32, -448.0), np.linspace(-448, 448, 32),
              np.full(32, 2.0 ** -126), _bf(rng.standard_normal(32) * 448 * 2.0 ** -127),
              _bf(rng.standard_normal(32) * 1e-38), _bf(np.clip(rng.standard_normal(32), -3, 3) * 1e38),
              _bf(np.full(32, 1.75 * 2.0 ** 5)), _bf(np.full(32, 1.7578125 * 2.0 ** 5)),
              _bf(rng.standard_normal(32))]
    return _bf(np.stack(blocks).astype(np.float32))


@pytest.mark.parametrize("impl", ["int", "cast"])
def test_mxfp8_qdq_vs_reference(impl):
    from ergo_tpu.reference.mxfp import mxfp8_qdq_np
    x = np.concatenate([_all_bf16_blocks(), _edge_blocks()], 0)
    # mix magnitudes inside blocks too
    rng = np.random.default_rng(7)
    mixed = x[rng.permutation(x.shape[0])].reshape(-1)[rng.permutation(x.size)].reshape(x.shape)
    x = np.concatenate([x, mixed], 0)
    f = jax.jit(lambda a: L.mxfp8_qdq(a, impl))
    got = np.asarray(f(jnp.asarray(x, jnp.bfloat16))).astype(np.float32)
    ref = mxfp8_qdq_np(x).astype(BF).astype(np.float32)
    ok = (got == ref) | (np.isnan(got) & np.isnan(ref))
    # XLA flushes f32 subnormals (FTZ/DAZ, as TPU does): subnormal inputs / outputs may become 0 instead
    tiny = (np.abs(x) < 2.0 ** -126) | ((ref != 0) & (np.abs(ref) < 2.0 ** -126))
    ok |= tiny & (got == 0)
    assert ok.all(), (x[~ok][:8], got[~ok][:8], ref[~ok][:8])
    assert np.isfinite(x).all() and (~tiny).sum() > 0.9 * x.size


def test_mxfp8_qdq_vs_torch_formula():
    """Spot check vs the torch formula of mxfp8_utils.py (ceil(log2(amax/448)) + 127, e4m3fn cast)."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    x = _bf(rng.standard_normal((64, 256)) * np.exp(rng.uniform(-20, 20, (64, 1))))
    xb = torch.from_numpy(x).reshape(64, 8, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=2.0 ** -126)
    sb = torch.clamp(torch.ceil(torch.log2(amax / 448.0)) + 127, 0, 254)
    sc = torch.exp2(sb - 127)
    ref = ((xb / sc).to(torch.float8_e4m3fn).float() * sc).reshape(64, 256).to(torch.bfloat16).float().numpy()
    got = np.asarray(L.mxfp8_qdq(jnp.asarray(x, jnp.bfloat16))).astype(np.float32)
    assert np.array_equal(got, ref)


def test_route_ties_and_weights():
    """Biased top-k selection with ties (lower index wins), unbiased weights w/(sum+1e-20)*scale (f32)."""
    from ergo_tpu.config import Config
    from ergo_tpu.model.moe import route
    from tests.model.helpers import tiny_config, tiny_dict
    cfg: Config = tiny_config(tiny_dict(2))
    H, E = cfg.model.hidden_size, cfg.model.num_experts
    rng = np.random.default_rng(2)
    x = _bf(rng.standard_normal((6, H)))
    g = _bf(rng.standard_normal((H, E)) / np.sqrt(H))
    g[:, 5] = g[:, 9]                                 # identical columns -> exact score ties
    g[:, 20] = g[:, 9]
    bias = np.zeros(E, np.float32)
    bias[[5, 9, 20]] = 10.0                           # force the tied experts into the top-k
    idx, wt = route(cfg, jnp.asarray(g, jnp.bfloat16), jnp.asarray(bias), jnp.asarray(x, jnp.bfloat16))
    idx, wt = np.asarray(idx), np.asarray(wt)
    assert np.all(idx[:, :3] == [5, 9, 20])           # ties broken toward the lower index, in order
    logits = x.astype(np.float64) @ g.astype(np.float64)
    s = 1 / (1 + np.exp(-logits))
    top = np.argsort(-(s + bias), kind="stable")[:, :cfg.model.num_experts_per_tok]
    assert np.array_equal(np.sort(idx, -1), np.sort(top, -1))
    w0 = np.take_along_axis(s, idx, -1)
    ref = w0 / (w0.sum(-1, keepdims=True) + 1e-20) * cfg.model.moe_routed_scaling_factor
    assert np.abs(wt - ref).max() < 1e-5
    assert wt.dtype == np.float32
