"""XLA fallback of `mxfp4_group_matmul` (group C, DESIGN §5.1): lax.map over groups, one decoded expert at a time.

Same semantics and the same f32 accumulation structure as the Pallas kernel (per K tile: the 4 piece dots summed in
order, then added to the running accumulator), so on CPU it is bitwise equal to the kernel in interpret mode. On TPU
the MXU accumulation order may differ (gate tolerance: 1 bf16 ulp of the f32 result, DESIGN §5.3).
Memory: one decoded expert slice [K, N] bf16 (16 MB at real shapes) per map step.
"""
from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
from jax import lax

from ergo_tpu.kernels.mxfp4.format import PIECES, decode_tile_pieces

Epilogue = Literal["none", "relu2", "relu2_mxfp8"]
EPILOGUES = ("none", "relu2", "relu2_mxfp8")


def _bf16_point(x: jax.Array, in_kernel: bool) -> jax.Array:
    """f32 -> nearest bf16 (RNE) -> f32: reduce_precision outside kernels (XLA must not drop the pair, DESIGN
    notation), a convert pair inside Mosaic."""
    return x.astype(jnp.bfloat16).astype(jnp.float32) if in_kernel else lax.reduce_precision(x, 8, 7)


def apply_epilogue(acc: jax.Array, epilogue: str, out_dtype, *, in_kernel: bool = False) -> jax.Array:
    """f32 accumulator [m, n] -> output. "relu2": out_dtype(relu(f32(bf16(acc)))^2) (u3 §5.1: GEMM1 output rounded
    to bf16, relu^2 in f32, rounded to bf16). "relu2_mxfp8": that relu2 value (kept at its bf16 rounding point), then
    the exact MXFP8 qdq on 32-lane blocks of the last dim (`mxfp8_qdq_block32`, bitwise = layers.mxfp8_qdq with either
    impl): the routed down-GEMM input written once (audit 2026-12-03 #5, PLAN P3(c))."""
    if epilogue == "none":
        return acc.astype(out_dtype)
    if epilogue in ("relu2", "relu2_mxfp8"):
        r = jnp.maximum(_bf16_point(acc, in_kernel), jnp.float32(0))
        if epilogue == "relu2":
            return (r * r).astype(out_dtype)
        return mxfp8_qdq_block32(_bf16_point(r * r, in_kernel), in_kernel=in_kernel).astype(out_dtype)
    raise ValueError(f"unknown epilogue {epilogue!r}")


# ---------------------------------------------------------------------------------------------------------------------
# MXFP8 qdq for the epilogue (audit 2026-12-03 #5): the math of model/layers.mxfp8_qdq (bitwise, tested for both
# impls), written for Mosaic on v4: signed int32 bit ops only (no uint32, no fp8 type: PB kernels-pallas-mosaic/006),
# no lane reshape (PB 011): the 32-lane block amax is an XOR butterfly of lane rolls, and the e4m3 subnormal RNE is
# trunc + exact fraction compare (no math.roundeven; NOT the (t + 2^23) - 2^23 trick: XLA folds it to t in interpret
# mode, measured). Needs n % 32 == 0; in the kernel every 32-block lies inside one N tile (tn % 128 == 0), so the
# tile-local blocks are the global blocks.
_E4M3_MIN_NORMAL = 2.0 ** -6
_SIGN = -(2 ** 31)                # int32 0x80000000
_TOP12 = -(2 ** 20)               # int32 0xFFF00000


def _i32(x: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(x, jnp.int32)


def _f32(x: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(x, jnp.float32)


def _pow2(e: jax.Array) -> jax.Array:
    """2^(e - 127) as f32 for an int32 exponent field e in [1, 254]."""
    return _f32(e << 23)


def block32_amax(xa: jax.Array, *, in_kernel: bool) -> jax.Array:
    """[m, n] non-negative f32 -> [m, n]: every lane holds the max of its aligned 32-lane block (exact: max is
    order-free). In a kernel: 5 butterfly rounds; the partner lane i ^ s is picked by rolling a lane iota with the same
    roll, so the result does not depend on the roll direction convention."""
    m, n = xa.shape
    if n % 32:
        raise ValueError(f"block32_amax: last dim {n} is not a multiple of 32")
    if not in_kernel:
        b = jnp.max(xa.reshape(m, n // 32, 32), axis=-1, keepdims=True)
        return jnp.broadcast_to(b, (m, n // 32, 32)).reshape(m, n)
    from jax.experimental.pallas import tpu as pltpu
    lane = lax.broadcasted_iota(jnp.int32, (m, n), 1)
    for s in (1, 2, 4, 8, 16):
        fwd = pltpu.roll(xa, s, 1)
        bwd = pltpu.roll(xa, n - s, 1)
        src = pltpu.roll(lane, s, 1)
        xa = jnp.maximum(xa, jnp.where(src == (lane ^ s), fwd, bwd))
    return xa


def _e4m3_rne_i32(y: jax.Array) -> jax.Array:
    """float8_e4m3fn round-to-nearest-even of f32 y (|y| <= 448) with int32 bit ops (= layers._e4m3_rne_int)."""
    b = _i32(y)
    normal = _f32((b + 0x7FFFF + ((b >> 20) & 1)) & _TOP12)
    small = jnp.abs(y) < jnp.float32(_E4M3_MIN_NORMAL)
    t = jnp.where(small, jnp.abs(y), 0.0) * jnp.float32(512.0)         # [0, 8): subnormal step 2^-9 (exact scaling)
    n = t.astype(jnp.int32)                                             # trunc
    frac = t - n.astype(jnp.float32)                                    # exact
    n = n + jnp.where((frac > 0.5) | ((frac == 0.5) & ((n & 1) == 1)), 1, 0)   # round half to even
    sub = _f32(_i32(n.astype(jnp.float32) * jnp.float32(1.0 / 512.0)) | (b & _SIGN))   # sign of y (round keeps -0)
    return jnp.where(small, sub, normal)


def mxfp8_qdq_block32(x: jax.Array, *, in_kernel: bool) -> jax.Array:
    """Exact MXFP8 qdq of f32 x [m, n] (already on its bf16 rounding point) on 32-blocks of the last dim -> f32 (values
    exact in bf16). sb = clamp(expbits(a) - 8 + (mantbits(a) > 0x600000), 0, 254), a = max(amax, 2^-126), as in
    layers.mxfp8_qdq."""
    a = jnp.maximum(block32_amax(jnp.abs(x), in_kernel=in_kernel), jnp.float32(2.0 ** -126))
    bits = _i32(a)
    ebits = (bits >> 23) & 0xFF
    mbits = bits & 0x7FFFFF
    sb = jnp.clip(ebits - 8 + jnp.where(mbits > 0x600000, 1, 0), 0, 254)
    q = _e4m3_rne_i32(x * _pow2(jnp.clip(254 - sb, 1, 254)))
    out = q * _pow2(jnp.maximum(sb, 1))
    return jnp.where(sb == 0, out * jnp.float32(0.5), out)


def tile_accumulate(x: jax.Array, pieces: list[jax.Array], acc: jax.Array) -> jax.Array:
    """acc + sum_q dot(x[:, q-th quarter], pieces[q]) with f32 accumulation (the kernel's per-K-tile step)."""
    r = pieces[0].shape[0]
    part = None
    for q in range(PIECES):
        d = jnp.dot(x[:, q * r:(q + 1) * r], pieces[q], preferred_element_type=jnp.float32)
        part = d if part is None else part + d
    return acc + part


def mxfp4_group_matmul_xla(lhs: jax.Array, data: jax.Array, scale: jax.Array, meta, *, tk: int, out_dtype,
                           shared_lhs: bool = False, epilogue: str = "none") -> jax.Array:
    """lhs [G_cap, m, K] (or [m, K] when shared_lhs) bf16 x local container -> [G_cap, m, N] out_dtype.

    For every active group g < num_groups: epilogue(lhs_g @ dequant(w)[expert[g]]) with f32 accumulation; inactive
    groups are exactly 0. Expert ids are clipped to [0, E_loc); num_groups to [0, G_cap]."""
    e_loc, k8, n = data.shape
    k = 8 * k8
    if k % tk or scale.shape != (e_loc, k // tk, tk // 128, n):
        raise ValueError(f"container geometry disagrees: data {data.shape}, scale {scale.shape}, tk {tk}")
    if epilogue not in EPILOGUES:
        raise ValueError(f"unknown epilogue {epilogue!r}")
    g_cap = meta.expert.shape[0]
    m = lhs.shape[-2]
    if lhs.shape != ((m, k) if shared_lhs else (g_cap, m, k)):
        raise ValueError(f"lhs shape {lhs.shape} disagrees with K={k}, G_cap={g_cap}, shared_lhs={shared_lhs}")
    expert = jnp.clip(meta.expert.astype(jnp.int32), 0, e_loc - 1)
    ng = jnp.clip(meta.num_groups.astype(jnp.int32), 0, g_cap)
    kt = k // tk
    zero = jnp.zeros((m, n), out_dtype)

    def compute(g):
        e = expert[g]
        c = lax.dynamic_index_in_dim(data, e, keepdims=False).reshape(kt, tk // 8, n)
        s = lax.dynamic_index_in_dim(scale, e, keepdims=False)
        x = lhs if shared_lhs else lax.dynamic_index_in_dim(lhs, g, keepdims=False)
        pieces = decode_tile_pieces(c, s, tk=tk)                   # 4 x [kt, tk/4, n]
        acc = jnp.zeros((m, n), jnp.float32)
        for t in range(kt):
            acc = tile_accumulate(x[:, t * tk:(t + 1) * tk], [p[t] for p in pieces], acc)
        return apply_epilogue(acc, epilogue, out_dtype)

    def one(g):
        return lax.cond(g < ng, compute, lambda _: zero, g)

    return lax.map(one, jnp.arange(g_cap, dtype=jnp.int32))
