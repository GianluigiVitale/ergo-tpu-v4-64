"""NumPy reference attention with the engine numerics (DESIGN §2.4, u6 B10.2) + comparison helpers (group D tests).

s = f32(q . k) * scale (bf16 inputs; products exact, accumulated in f64 then rounded to f32), mask -> -inf, f32
softmax, P rounded to bf16, P.V accumulated in f64 -> f32 -> bf16. `exact_attention` is the all-f64 version.
"""
from __future__ import annotations

import ml_dtypes
import numpy as np

BF16 = ml_dtypes.bfloat16


def bf16(x) -> np.ndarray:
    """Round to bf16 (RNE), returned as f32."""
    return np.asarray(x, np.float32).astype(BF16).astype(np.float32)


def rand_bf16(rng, shape, scale=1.0) -> np.ndarray:
    return bf16(rng.standard_normal(shape) * scale)


def ref_attention(q, k, v, visible, scale) -> np.ndarray:
    """q [Q, G, D], k/v [K, D] (bf16 values), visible bool [Q, K] -> f32 (bf16 values) [Q, G, D]."""
    q = np.asarray(q, np.float64)
    k = np.asarray(k, np.float64)
    v = np.asarray(v, np.float64)
    s = np.einsum("qgd,kd->gqk", q, k).astype(np.float32) * np.float32(scale)
    s = np.where(visible[None], s, -np.inf).astype(np.float32)
    m = s.max(-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0).astype(np.float32)
    e = np.exp(s - m).astype(np.float32)
    l = e.sum(-1, keepdims=True, dtype=np.float32)
    p = bf16(e / np.where(l > 0, l, 1))
    o = np.einsum("gqk,kd->qgd", p.astype(np.float64), v).astype(np.float32)
    return bf16(o)


def exact_attention(q, k, v, visible, scale) -> np.ndarray:
    q = np.asarray(q, np.float64)
    s = np.einsum("qgd,kd->gqk", q, np.asarray(k, np.float64)) * scale
    s = np.where(visible[None], s, -np.inf)
    m = s.max(-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0)
    e = np.exp(s - m)
    l = e.sum(-1, keepdims=True)
    p = e / np.where(l > 0, l, 1)
    return np.einsum("gqk,kd->qgd", p, np.asarray(v, np.float64))


def window_visible(q_pos, k_pos, window) -> np.ndarray:
    q_pos = np.asarray(q_pos)[:, None]
    k_pos = np.asarray(k_pos)[None, :]
    d = q_pos - k_pos
    return (k_pos >= 0) & (d >= 0) & (d <= window - 1)


def assert_attn_close(got, want, v_absmax, *, ulps=2.0, what=""):
    """|got - want| <= ulps * (2^-8 |want| + 2^-8 max|v|): bf16 rounding of P (one ulp per term, relative to the
    value scale of v) plus one output rounding."""
    got = np.asarray(got, np.float32)
    want = np.asarray(want, np.float32)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert np.all(np.isfinite(got)), f"{what}: non-finite output"
    tol = ulps * (2.0 ** -8) * (np.abs(want) + float(v_absmax))
    err = np.abs(got - want)
    bad = err > tol
    assert not bad.any(), f"{what}: {bad.sum()} / {bad.size} elements out of tolerance, max err {err.max():.3e}"
