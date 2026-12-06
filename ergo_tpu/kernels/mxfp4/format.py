# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modifications for ergo-tpu (2026): only the `fp4_bf16` format with packing axis "k" is kept; the scale layout drops
# the singleton pieces//4 axis; checkpoint unpack + repack are fused and vectorized (numpy and on-device jnp versions,
# bit-identical); an independent field-wise numpy dequant and an exact jnp dequant were added.
"""MXFP4 on-device container (group C, DESIGN §2.2, §3.3): gmm_fp4 `fp4_bf16` packing, axis "k".

Adapted from gmm_fp4 (Apache-2.0, Google LLC header; copy in tests/fixtures/third_party/gmm_fp4.py).

Container (per expert, logical weight W [K, N] = e2m1(code) * 2^(S - 127), S = UE8M0 byte per 32 K rows per column):

* data int32 [E, K/8, N]: K tile kt of `tk` rows, piece q (rows q*tk/4 .. (q+1)*tk/4 of the tile), word row r of the
  tile holds K rows kt*tk + q*tk/4 + 2r + h in 16-bit half h. Per half, the 3-bit "slot" of piece q sits at bits
  3q..3q+2 and its sign at bit 12+q. slot = e2m1 magnitude with 0 <-> 1 swapped, so a non-zero half decodes to the
  bf16 bits sign | ((slot << 6) + ((S - 1) << 7)) and slot 1 is zero (`fp4_bf16_bits`).
* scale int32 [E, K/tk, tk/128, N]: byte b of word (kt, g, n) is S of K rows kt*tk + b*tk/4 + 32g .. +32 (piece b).
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

GROUP = 32          # MXFP4 / UE8M0 block along K
PIECES = 4          # pieces of a K tile packed into one int32 word
SCALE_MIN, SCALE_MAX = 2, 252   # UE8M0 exponents the fp4_bf16 decode supports (carry-free, no inf/NaN)

# e2m1 code (bit 3 = sign) -> value
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


@dataclasses.dataclass(frozen=True)
class PackedMxfp4:
    data: jax.Array    # int32 [E, K/8, N]  8 e2m1 per word, fp4_bf16 slot/sign fields
    scale: jax.Array   # int32 [E, K/tk, tk/128, N]  UE8M0 bytes packed 4 per word
    k: int             # GLOBAL logical K
    n: int             # GLOBAL logical N
    tk: int            # packing K tile


jax.tree_util.register_dataclass(PackedMxfp4, data_fields=["data", "scale"], meta_fields=["k", "n", "tk"])


# ----------------------------------------------------------------------------------------------------------------------
# geometry checks
# ----------------------------------------------------------------------------------------------------------------------
def _check_tk(k: int, tk: int) -> None:
    if tk <= 0 or tk % (PIECES * GROUP) or k % tk:
        raise ValueError(f"MXFP4 packing tile tk={tk} must be a positive multiple of 128 dividing K={k}")


def _ckpt_geometry(weight_shape, scale_shape) -> tuple[int, int, int]:
    if len(weight_shape) != 3 or len(scale_shape) != 3:
        raise ValueError(f"checkpoint MXFP4 tensors must be [E, N, K/2] and [E, N, K/32], got {weight_shape}, "
                         f"{scale_shape}")
    e, n, k2 = weight_shape
    k = 2 * k2
    if k % GROUP or tuple(scale_shape) != (e, n, k // GROUP):
        raise ValueError(f"scale shape {tuple(scale_shape)} does not match weight {tuple(weight_shape)}")
    return e, n, k


def container_shapes(e: int, k: int, n: int, tk: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(data shape, scale shape) of a container holding E experts of logical [K, N]."""
    _check_tk(k, tk)
    return (e, k // 8, n), (e, k // tk, tk // 128, n)


def check_scale_range(scale_u8) -> tuple[int, int]:
    """(min, max) of scale bytes; raises ValueError if min < 2 or max > 252."""
    s = np.asarray(scale_u8)
    if s.dtype != np.uint8:
        s = s.view(np.uint8) if s.dtype.itemsize == 1 else s.astype(np.int64)
    if s.size == 0:
        raise ValueError("empty MXFP4 scale tensor")
    lo, hi = int(s.min()), int(s.max())
    if lo < SCALE_MIN or hi > SCALE_MAX:
        raise ValueError(f"UE8M0 exponents [{lo}, {hi}] outside the supported [{SCALE_MIN}, {SCALE_MAX}]")
    return lo, hi


# ----------------------------------------------------------------------------------------------------------------------
# load time: checkpoint MXFP4 -> container (numpy, host side)
# ----------------------------------------------------------------------------------------------------------------------
def _recode_np(codes: np.ndarray) -> np.ndarray:
    # e2m1 magnitude 0 (zero) <-> 1 (0.5): slot 0 is then 0.5 * 2^(S-127) and the bf16 bits (slot << 6) + ((S-1) << 7)
    # are linear in the slot.
    mag = codes & 7
    return (codes & 8) | np.where(mag < 2, mag ^ 1, mag).astype(np.uint8)


def repack_np(weight_u8: np.ndarray, scale_u8: np.ndarray, *, tk: int) -> tuple[np.ndarray, np.ndarray]:
    """checkpoint [E, N, K/2] u8 + [E, N, K/32] u8 -> (data int32 [E, K/8, N], scale int32 [E, K/tk, tk/128, N])."""
    w = np.asarray(weight_u8)
    s = np.asarray(scale_u8)
    w = w.view(np.uint8) if w.dtype.itemsize == 1 else w
    s = s.view(np.uint8) if s.dtype.itemsize == 1 else s
    if w.dtype != np.uint8 or s.dtype != np.uint8:
        raise ValueError("checkpoint MXFP4 tensors must be 1-byte (u8/i8/e8m0)")
    e, n, k = _ckpt_geometry(w.shape, s.shape)
    _check_tk(k, tk)
    check_scale_range(s)
    codes = np.empty((e, n, k), np.uint8)
    codes[:, :, 0::2] = w & 15
    codes[:, :, 1::2] = w >> 4
    vals = _recode_np(codes).transpose(0, 2, 1)                 # [E, K, N]
    v = vals.reshape(e, k // tk, PIECES, tk // 8, 2, n)          # K row = kt*tk + q*tk/4 + 2r + h
    word = np.zeros((e, k // tk, tk // 8, n), np.uint32)
    for q in range(PIECES):
        for h in range(2):
            x = v[:, :, q, :, h].astype(np.uint32)
            word |= (x & 7) << np.uint32(3 * q + 16 * h)
            word |= (x >> 3) << np.uint32(12 + q + 16 * h)
    data = word.reshape(e, k // 8, n).view(np.int32)
    sv = s.transpose(0, 2, 1).reshape(e, k // tk, PIECES, tk // 128, n)   # K group = kt*tk/32 + b*tk/128 + g
    sw = np.zeros((e, k // tk, tk // 128, n), np.uint32)
    for b in range(PIECES):
        sw |= sv[:, :, b].astype(np.uint32) << np.uint32(8 * b)
    return np.ascontiguousarray(data), np.ascontiguousarray(sw.view(np.int32))


# ----------------------------------------------------------------------------------------------------------------------
# load time on device: same function in jnp integer ops (runs per local shard on TPU)
# ----------------------------------------------------------------------------------------------------------------------
def _repack_chunk(w: jax.Array, s: jax.Array, *, tk: int) -> tuple[jax.Array, jax.Array]:
    e, n, k2 = w.shape
    k = 2 * k2
    w = w.astype(jnp.uint32)
    codes = jnp.stack([w & 15, w >> 4], axis=-1).reshape(e, n, k)          # K = 2*byte + nibble
    mag = codes & 7
    vals = (codes & 8) | jnp.where(mag < 2, mag ^ 1, mag)
    vals = jnp.transpose(vals, (0, 2, 1)).reshape(e, k // tk, PIECES, tk // 8, 2, n)
    word = jnp.zeros((e, k // tk, tk // 8, n), jnp.uint32)
    for q in range(PIECES):
        for h in range(2):
            x = vals[:, :, q, :, h]
            word = word | ((x & 7) << (3 * q + 16 * h)) | ((x >> 3) << (12 + q + 16 * h))
    data = lax.bitcast_convert_type(word.reshape(e, k // 8, n), jnp.int32)
    sv = jnp.transpose(s.astype(jnp.uint32), (0, 2, 1)).reshape(e, k // tk, PIECES, tk // 128, n)
    sw = sv[:, :, 0] | (sv[:, :, 1] << 8) | (sv[:, :, 2] << 16) | (sv[:, :, 3] << 24)
    return data, lax.bitcast_convert_type(sw, jnp.int32)


def repack_device(weight_u8: jax.Array, scale_u8: jax.Array, *, tk: int,
                  expert_chunk: int = 4) -> tuple[jax.Array, jax.Array]:
    """Same as repack_np in jnp int ops, lax.map over chunks of experts; bit-identical to repack_np.

    The chunk is the largest divisor of E that is <= expert_chunk (bounded temporaries). No range check here (traced
    values): the loader runs `check_scale_range` on the host bytes (loader/verify.py).
    """
    if weight_u8.dtype.itemsize != 1 or scale_u8.dtype.itemsize != 1:
        raise ValueError("checkpoint MXFP4 tensors must be 1-byte (u8/i8/e8m0)")
    if weight_u8.dtype != jnp.uint8:
        weight_u8 = lax.bitcast_convert_type(weight_u8, jnp.uint8)
    if scale_u8.dtype != jnp.uint8:
        scale_u8 = lax.bitcast_convert_type(scale_u8, jnp.uint8)
    e, n, k = _ckpt_geometry(weight_u8.shape, scale_u8.shape)
    _check_tk(k, tk)
    chunk = max(c for c in range(1, max(1, min(expert_chunk, e)) + 1) if e % c == 0)
    if chunk == e:
        return _repack_chunk(weight_u8, scale_u8, tk=tk)
    wc = weight_u8.reshape(e // chunk, chunk, n, k // 2)
    sc = scale_u8.reshape(e // chunk, chunk, n, k // GROUP)
    data, scale = lax.map(lambda a: _repack_chunk(a[0], a[1], tk=tk), (wc, sc))
    return data.reshape(e, k // 8, n), scale.reshape(e, k // tk, tk // 128, n)


# ----------------------------------------------------------------------------------------------------------------------
# decode (shared by the Pallas kernel, the XLA fallback and dequant_jnp)
# ----------------------------------------------------------------------------------------------------------------------
def _c(v: int):
    return jnp.int32(v - (1 << 32) if v >= (1 << 31) else v)


def _srl(a, s: int):
    return lax.shift_right_logical(a, jnp.int32(s)) if s else a


def _shl(a, s: int):
    return lax.shift_left(a, jnp.int32(s)) if s else a


def _shift(a, n: int):
    return _shl(a, n) if n >= 0 else _srl(a, -n)


def fp4_bf16_bits(c, q: int, base):
    """int32 container words -> int32 holding two bf16 bit patterns (rows 2r low half, 2r+1 high half) of piece q.

    base = ((S - 1) << 7) in both halves. With u = slot << 6, every slot but 1 decodes to u + base; slot 1 is zero.
    ~12 int32 ops per two weights, no carries across the halves ((7 << 6) + (251 << 7) < 2^15).
    """
    u = _shift(c, 6 - 3 * q) & _c(0x01C001C0)
    sign = _shift(c, 3 - q) & _c(0x80008000)
    # bit 15 of each half of t is set unless u == 64 (slot 1, zero)
    t = (u ^ _c(0x00400040)) + _c(0x7FC07FC0)
    m = t & _c(0x80008000)
    keep = m - _srl(m, 15)  # 0x7FFF in each non-zero half
    return ((u + base) & keep) | sign


def scale_byte(words, q: int):
    """UE8M0 exponents of piece q from packed int32 scale words (int32, 0..255)."""
    return _srl(words, 8 * q) & jnp.int32(255)


def piece_base(s):
    """UE8M0 exponents [G, cols] (int32) -> bf16 exponent base in both halves, expanded to the word rows [16G, cols]."""
    g, cols = s.shape[-2:]
    b = _shl(s - 1, 7)
    b = b | _shl(b, 16)
    b = jnp.broadcast_to(b[..., :, None, :], b.shape[:-2] + (g, GROUP // 2, cols))
    return b.reshape(b.shape[:-3] + (g * GROUP // 2, cols))


def _halves_to_bf16(bits):
    """int32 [..., R, N] (two bf16 per word) -> bf16 [..., 2R, N] (row 2r = low half), plain XLA ops."""
    lo = lax.bitcast_convert_type((bits & 0xFFFF).astype(jnp.uint16), jnp.bfloat16)
    hi = lax.bitcast_convert_type(_srl(bits, 16).astype(jnp.uint16), jnp.bfloat16)
    out = jnp.stack([lo, hi], axis=-2)                      # [..., R, 2, N]
    return out.reshape(out.shape[:-3] + (2 * bits.shape[-2], bits.shape[-1]))


def decode_tile_pieces(c, s, *, tk: int) -> list[jax.Array]:
    """XLA decode of K tiles: c int32 [..., tk/8, N], s int32 [..., tk/128, N] -> 4 pieces bf16 [..., tk/4, N]."""
    return [_halves_to_bf16(fp4_bf16_bits(c, q, piece_base(scale_byte(s, q)))) for q in range(PIECES)]


# ----------------------------------------------------------------------------------------------------------------------
# dequant
# ----------------------------------------------------------------------------------------------------------------------
def dequant_np(data: np.ndarray, scale: np.ndarray, *, tk: int) -> np.ndarray:
    """-> f32 [E, K, N]. Field-wise decode (independent of the bf16 bit trick): slot/sign -> e2m1 * 2^(S-127)."""
    d = np.asarray(data).view(np.uint32)
    sw = np.asarray(scale).view(np.uint32)
    e, k8, n = d.shape
    k = 8 * k8
    _check_tk(k, tk)
    if sw.shape != (e, k // tk, tk // 128, n):
        raise ValueError(f"scale shape {sw.shape} != {(e, k // tk, tk // 128, n)}")
    d = d.reshape(e, k // tk, tk // 8, n)
    out = np.empty((e, k // tk, PIECES, tk // 8, 2, n), np.float32)
    for q in range(PIECES):
        sexp = ((sw >> np.uint32(8 * q)) & np.uint32(255)).astype(np.int32)           # [e, kt, tk/128, n]
        sc = np.exp2(sexp.astype(np.float32) - 127.0)
        sc = np.repeat(sc, GROUP // 2, axis=2)                                          # word rows [e, kt, tk/8, n]
        for h in range(2):
            slot = ((d >> np.uint32(3 * q + 16 * h)) & np.uint32(7)).astype(np.uint8)
            sign = ((d >> np.uint32(12 + q + 16 * h)) & np.uint32(1)).astype(np.uint8)
            mag = np.where(slot < 2, slot ^ 1, slot)
            out[:, :, q, :, h] = E2M1[(sign << 3) | mag] * sc
    return out.reshape(e, k, n)


def dequant_jnp(data: jax.Array, scale: jax.Array, *, tk: int) -> jax.Array:
    """-> bf16 [E, K, N] (exact; same integer decode as the kernel)."""
    e, k8, n = data.shape
    k = 8 * k8
    _check_tk(k, tk)
    if scale.shape != (e, k // tk, tk // 128, n):
        raise ValueError(f"scale shape {scale.shape} != {(e, k // tk, tk // 128, n)}")
    c = data.reshape(e, k // tk, tk // 8, n)
    pieces = decode_tile_pieces(c, scale, tk=tk)                  # 4 x [e, kt, tk/4, n]
    return jnp.stack(pieces, axis=2).reshape(e, k, n)
