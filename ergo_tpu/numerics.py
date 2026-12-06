"""Shared host-side numerics constants (group B, DESIGN §2.7). numpy only: imported by reference (A), model (B), loader (E).

Everything here is computed in float32 with the S1/S4 operation order so that the oracle (A, mode="engine") and the
device (B/E) use bit-identical constants. TPU never evaluates pow/sin/cos for RoPE.
"""
from __future__ import annotations

import numpy as np

_F32 = np.float32


def residual_coefs(scale_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gated-residual coefficients (u3 §3, S1 form), f32: s = sigmoid(scale); bc = s;
    rc = where(scale < 1, sqrt(1 - s*s), s * sqrt(2*exp(-scale) + exp(-2*scale)))."""
    x = np.asarray(scale_f32, dtype=_F32)
    one, two = _F32(1.0), _F32(2.0)
    with np.errstate(over="ignore"):
        s = (one / (one + np.exp(-x))).astype(_F32)                 # torch.sigmoid(f32)
        e1 = np.exp(-x).astype(_F32)
        e2 = np.exp(-two * x).astype(_F32)
        tail = (s * np.sqrt((two * e1 + e2).astype(_F32))).astype(_F32)
    head = np.sqrt((one - s * s).astype(_F32)).astype(_F32)
    rc = np.where(x < one, head, tail).astype(_F32)
    return s.astype(_F32), rc


def inv_freq(head_dim: int, theta: float) -> np.ndarray:
    """f32 [D/2] = 1 / theta ** (arange(0, D, 2, f32) / D); bitwise equal to the torch formula (test).

    torch evaluates `base ** tensor` with a python-float base as pow(f32(base), t) in f32 and `1.0 / x` in f32."""
    t = (np.arange(0, head_dim, 2, dtype=_F32) / _F32(head_dim)).astype(_F32)
    p = np.power(_F32(theta), t).astype(_F32)
    return (_F32(1.0) / p).astype(_F32)


def rope_table(max_seq: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """(cos, sin) f32 [max_seq, D/2]: angle = f32(pos) * inv_freq (one f32 multiply); cos/sin of the f32 angle
    evaluated in float64 and rounded to f32."""
    pos = np.arange(max_seq, dtype=_F32)
    ang = (pos[:, None] * inv_freq(head_dim, theta)[None, :]).astype(_F32)
    a64 = ang.astype(np.float64)
    return np.cos(a64).astype(_F32), np.sin(a64).astype(_F32)


__all__ = ["residual_coefs", "inv_freq", "rope_table"]
