"""bf16 -> MXFP4 quantizer with the real scaling rule (group A, MODULES A). numpy only.

Rule verified on the real checkpoint (u6 B1): per (expert, out row, 32-block of `in`) the UE8M0 byte is
`s = ceil(log2(amax / 6)) + 127` (no-overflow scaling: |w| / 2^(s-127) <= 6), codes are the nearest e2m1 value of
`w / 2^(s-127)` with ties to the even code, two codes per byte with the even `in` index in the low nibble.
"""
from __future__ import annotations

import numpy as np

from ergo_tpu.reference.mxfp import GROUP, pack_codes

# midpoints between consecutive e2m1 magnitudes [0, .5, 1, 1.5, 2, 3, 4, 6]
_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
ZERO_BLOCK_SCALE = 127        # scale byte written for an all-zero block (any value decodes to 0; 127 passes checks)


def mxfp4_scale_bits(amax: np.ndarray) -> np.ndarray:
    """ceil(log2(amax / 6)) + 127 from the f32 bits of amax (exact; amax = 0 -> ZERO_BLOCK_SCALE).

    amax = m * 2^(e-127), m in [1, 2): log2(amax/6) = e - 129 + log2(m / 1.5) -> s = e - 2 + (m > 1.5)."""
    a = np.asarray(amax, np.float32)
    b = np.ascontiguousarray(a).view(np.uint32).astype(np.int64)
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    if np.any((e == 0) & (m != 0)):
        raise ValueError("subnormal block amax is not supported")
    s = e - 2 + (m > 0x400000)
    s = np.where(a == 0, ZERO_BLOCK_SCALE, s)
    if np.any((s < 1) | (s > 254)):
        raise ValueError("block amax out of the UE8M0 range")
    return s.astype(np.uint8)


def e2m1_codes(v: np.ndarray) -> np.ndarray:
    """Nearest e2m1 code (0..15, bit 3 = sign) of f32 values with |v| <= 6; ties to the even code.
    Zero magnitudes get code 0 (no -0 codes are produced)."""
    v = np.asarray(v, np.float32)
    a = np.abs(v)
    if np.any(a > 6.0):
        raise ValueError("|v| > 6 cannot be represented in e2m1")
    c = np.searchsorted(_MIDS, a, side="left").astype(np.uint8)     # number of midpoints < a (ties -> lower code)
    tie = (c < 7) & (a == _MIDS[np.minimum(c, 6)]) & ((c & 1) == 1)
    c = c + tie.astype(np.uint8)                                      # odd lower code at a tie -> even upper code
    sign = ((v < 0) & (c != 0)).astype(np.uint8) << np.uint8(3)
    return c | sign


def quantize_mxfp4(w_bf16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[E, out, in] bf16-valued -> (u8 [E, out, in/2] low nibble = even in-index, scale u8 [E, out, in/32]) with
    s = ceil(log2(amax/6)) + 127 per 32-block and nearest-e2m1 rounding (ties to even code).

    Accepts any leading dims; input may be ml_dtypes.bfloat16 or f32 holding bf16 values."""
    w = np.asarray(w_bf16).astype(np.float32)
    k = w.shape[-1]
    if k % GROUP:
        raise ValueError(f"in dim {k} is not a multiple of {GROUP}")
    wb = w.reshape(w.shape[:-1] + (k // GROUP, GROUP))
    s = mxfp4_scale_bits(np.max(np.abs(wb), axis=-1))
    # divide by 2^(s-127) exactly: multiply by 2^(127-s) built from bits (127-s in [-127, 126] -> normal for s >= 1)
    inv = ((254 - s.astype(np.uint32)) << np.uint32(23)).view(np.float32)
    v = wb * inv[..., None]
    codes = e2m1_codes(v).reshape(w.shape)
    return pack_codes(codes), s
