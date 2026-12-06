"""MXFP4/MXFP8 numpy helpers (group A, MODULES A): E2M1 table, MXFP4 dequant, exact MXFP8 qdq (DESIGN §2.5).

numpy (+ ml_dtypes for bf16 views) only. Every function is exact: no transcendental is evaluated, scales are built
from float bits.

MXFP4 checkpoint layout (u3 §6, verified on real bytes in u6 B1): weight u8 [..., N, K/2] with the even K index in
the low nibble, scale u8 [..., N, K/32] (UE8M0, value 2^(s-127)), e2m1 code table below (bit 3 = sign).
"""
from __future__ import annotations

import numpy as np

GROUP = 32                    # MX block size (both MXFP4 weights and MXFP8 activations)

# e2m1 magnitudes for codes 0..7; bit 3 is the sign
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# all 16 codes (sign = bit 3); code 8 is -0.0
E2M1_ALL = np.concatenate([E2M1, -E2M1]).astype(np.float32)

E4M3_MAX = 448.0


def e8m0_to_f32(scale_u8: np.ndarray) -> np.ndarray:
    """UE8M0 byte s -> 2^(s-127) as f32 (exact; s = 0 gives the subnormal 2^-127; 255 = NaN is invalid input)."""
    s = np.asarray(scale_u8)
    if s.dtype != np.uint8:
        raise TypeError(f"scale must be uint8, got {s.dtype}")
    s32 = s.astype(np.uint32)
    normal = (s32 << np.uint32(23)).view(np.float32)            # 2^(s-127) for 1 <= s <= 254
    out = np.where(s32 == 0, np.float32(2.0 ** -127), normal)
    out = np.where(s32 == 255, np.float32(np.nan), out)
    return out.astype(np.float32)


def unpack_codes(weight_u8: np.ndarray) -> np.ndarray:
    """[..., N, K/2] u8 -> [..., N, K] u8 e2m1 codes (low nibble = even K)."""
    w = np.asarray(weight_u8)
    if w.dtype != np.uint8:
        w = w.view(np.uint8)
    codes = np.empty(w.shape[:-1] + (2 * w.shape[-1],), np.uint8)
    codes[..., 0::2] = w & np.uint8(15)
    codes[..., 1::2] = w >> np.uint8(4)
    return codes


def pack_codes(codes: np.ndarray) -> np.ndarray:
    """[..., N, K] u8 codes (< 16) -> [..., N, K/2] u8 (low nibble = even K). Inverse of `unpack_codes`."""
    c = np.asarray(codes, dtype=np.uint8)
    if c.shape[-1] % 2:
        raise ValueError("K must be even")
    return (c[..., 0::2] & np.uint8(15)) | ((c[..., 1::2] & np.uint8(15)) << np.uint8(4))


def dequant_mxfp4(weight_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """[E, N, K/2] u8 (low nibble = even K) + [E, N, K/32] u8 -> f32 [E, N, K] (any number of leading dims).

    W[..., n, k] = E2M1[code(n, k)] * 2^(scale[..., n, k // 32] - 127); exact in f32 and in bf16 for 2 <= s <= 252.
    """
    codes = unpack_codes(weight_u8)
    s = np.asarray(scale_u8)
    if s.dtype != np.uint8:
        s = s.view(np.uint8)
    k = codes.shape[-1]
    if k % GROUP or s.shape != codes.shape[:-1] + (k // GROUP,):
        raise ValueError(f"scale shape {s.shape} does not match weight {np.shape(weight_u8)}")
    vals = E2M1_ALL[codes].reshape(codes.shape[:-1] + (k // GROUP, GROUP))
    with np.errstate(over="ignore"):              # s >= 253 with |code| = 6 overflows to inf, like the references
        return (vals * e8m0_to_f32(s)[..., None]).reshape(codes.shape)


# ----------------------------------------------------------------------------------------------- MXFP8 (activations)
def _f32_bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)


def mxfp8_scale_bits(amax: np.ndarray) -> np.ndarray:
    """UE8M0 block scale from the block amax (f32), division-free (DESIGN §2.5):
    a = max(amax, 2^-126); sb = clamp(expbits(a) - 8 + (mantbits(a) > 0x600000), 0, 254).
    Equal to torch `clamp(ceil(log2(max(amax, 2^-126) / 448)) + 127, 0, 254)` for bf16-representable amax."""
    a = np.maximum(np.asarray(amax, np.float32), np.float32(2.0 ** -126))
    b = _f32_bits(a).astype(np.int64)
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    return np.clip(e - 8 + (m > 0x600000), 0, 254).astype(np.int32)


def _pow2_f32(n: np.ndarray) -> np.ndarray:
    """2^n as f32 for integer n in [-149, 127], exact (normal from bits, subnormal via ldexp)."""
    n = np.asarray(n, np.int64)
    normal = ((np.clip(n, -126, 127) + 127).astype(np.uint32) << np.uint32(23)).view(np.float32)
    sub = np.ldexp(np.float32(1.0), np.clip(n, -149, -127).astype(np.int32)).astype(np.float32)
    return np.where(n >= -126, normal, sub).astype(np.float32)


def e4m3fn_rne(y: np.ndarray) -> np.ndarray:
    """Round f32 |y| <= 448 to the nearest float8_e4m3fn value (ties to even), returned as f32.

    Integer form of u6 B8 (the device "int" impl): normals keep 3 mantissa bits with RNE on the f32 bits;
    |y| < 2^-6 uses the subnormal grid 2^-9 with round-half-even."""
    y = np.asarray(y, np.float32)
    b = _f32_bits(y)
    rne = (b + np.uint32(0x7FFFF) + ((b >> np.uint32(20)) & np.uint32(1))) & np.uint32(0xFFF00000)
    normal = rne.view(np.float32)
    sub = (np.round(y * np.float32(512.0)) / np.float32(512.0)).astype(np.float32)
    return np.where(np.abs(y) < np.float32(2.0 ** -6), sub, normal).astype(np.float32)


def mxfp8_qdq_np(x: np.ndarray, *, return_scale: bool = False):
    """Exact MXFP8 quantize-dequantize on blocks of 32 along the last dim (DESIGN §2.5 bits formula == torch
    `ceil(log2(max(amax, 2^-126)/448)) + 127` clamped to [0, 254]; e4m3fn RNE). Input values are bf16-representable.

    Returns f32 (bf16-representable unless the block scale is tiny: sb < 8). With `return_scale`, also the UE8M0
    scale bytes [..., K/32] (int32)."""
    x = np.asarray(x, np.float32)
    k = x.shape[-1]
    if k % GROUP:
        raise ValueError(f"last dim {k} is not a multiple of {GROUP}")
    xb = x.reshape(x.shape[:-1] + (k // GROUP, GROUP))
    amax = np.max(np.abs(xb), axis=-1)
    sb = mxfp8_scale_bits(amax)
    y = xb * _pow2_f32(127 - sb)[..., None]                       # exact power-of-two scaling, |y| <= 448
    q = e4m3fn_rne(y)
    with np.errstate(over="ignore"):              # bf16 values within 2^-8 of f32 max round up to inf, like torch
        out = (q * _pow2_f32(sb - 127)[..., None]).reshape(x.shape).astype(np.float32)
    return (out, sb) if return_scale else out
