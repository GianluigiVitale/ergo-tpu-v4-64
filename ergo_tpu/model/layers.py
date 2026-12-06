"""Elementwise / small ops with exact rounding points (group B, DESIGN §2.5).

Rules: dot_f32 takes bf16 operands only (f32 accumulation); rnd(x) = lax.reduce_precision(x, 8, 7) for every
f32 -> bf16 -> f32 rounding point; no f32-operand dot at DEFAULT precision.
"""
from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ergo_tpu.config import CHIP, CHIP_PSUM_IMPLS, EXPERT, FEATURE

Array = jax.Array
BF16, F32 = jnp.bfloat16, jnp.float32


# ---------------------------------------------------------------------------------------------------------------------
# rounding / matmul primitives

def rnd(x: Array) -> Array:
    """f32 value rounded to the nearest bf16 (RNE), kept as f32."""
    return lax.reduce_precision(x.astype(F32), exponent_bits=8, mantissa_bits=7)


def up(x: Array) -> Array:
    """f32 view of a bf16 rounding point: rnd(f32(x)).

    Use this (never a bare `.astype(F32)`) wherever a bf16 value produced by an f32 computation is only consumed by f32
    math. XLA may fold an f32 -> bf16 -> f32 convert pair when xla_allow_excess_precision is on (the default); the
    reduce-precision op survives that fold, so the reference rounding is kept either way. Exact identity on values that
    are already bf16 (no numeric change where the pair is not folded)."""
    return rnd(x.astype(F32))


def bf16(x: Array) -> Array:
    """Cast to bfloat16 (RNE). Rounding point `bf16(.)` of DESIGN §2.5."""
    return x.astype(BF16)


def dot_f32(a: Array, b: Array, dims=None) -> Array:
    """lax.dot_general with bf16 operands (asserted) and preferred_element_type=f32.

    `dims` = dot_general dimension_numbers; default contracts the last dim of `a` with the first dim of `b`
    (`a @ b`). Use `dims="nt"` for `a @ b.T` (b stored [out, in])."""
    if a.dtype != BF16 or b.dtype != BF16:
        raise TypeError(f"dot_f32 needs bf16 operands, got {a.dtype} x {b.dtype} (DESIGN §2.5 precision rule)")
    if dims is None:
        dims = (((a.ndim - 1,), (0,)), ((), ()))
    elif dims == "nt":
        dims = (((a.ndim - 1,), (b.ndim - 1,)), ((), ()))
    return lax.dot_general(a, b, dims, preferred_element_type=F32)


# ---------------------------------------------------------------------------------------------------------------------
# norms / residual / activations

def rmsnorm(x_f32: Array, w: Array, eps: float) -> Array:
    """x * rsqrt(mean(x^2, -1) + eps) * w, all f32."""
    x = x_f32.astype(F32)
    ms = jnp.mean(x * x, axis=-1, keepdims=True)
    return x * lax.rsqrt(ms + jnp.float32(eps)) * w.astype(F32)


def gated_residual(branch_n: Array, h: Array, bc: Array, rc: Array) -> Array:
    """bc * branch_n + rc * h (f32)."""
    return bc * branch_n + rc * h


def relu2_bf16(u_bf16: Array) -> Array:
    """bf16(relu(f32 u)^2)."""
    r = jnp.maximum(up(u_bf16), 0.0)                    # GEMM1 rounding point kept under convert-pair folding
    return (r * r).astype(BF16)


def qk_norm(x_bf16: Array, w: Array, eps: float) -> Array:
    """Per-head RMSNorm in f32 -> bf16 (rounding #1 of the two-rounding QK-norm)."""
    return rmsnorm(up(x_bf16), w, eps).astype(BF16)        # up(): the bf16 qkv projection rounding point


def rope_interleaved(x_f32: Array, cos: Array, sin: Array) -> Array:
    """x [T, n, D] f32, cos/sin [T, D/2] f32; pairs (2j, 2j+1): y0 = x0*c - x1*s, y1 = x0*s + x1*c."""
    x = x_f32.astype(F32)
    t, n, d = x.shape
    xp = x.reshape(t, n, d // 2, 2)
    x0, x1 = xp[..., 0], xp[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return jnp.stack([y0, y1], axis=-1).reshape(t, n, d)


def rope_roll_on(cfg) -> bool:
    """runtime.rope_roll (track glue2): the lane-table RoPE below instead of the reshape-[.., D/2, 2] form."""
    return bool(getattr(getattr(cfg, "runtime", None), "rope_roll", False))


def rope_lane_tables(cos_t: Array, sin_t: Array, positions: Array) -> tuple[Array, Array]:
    """cos_t / sin_t f32 [S, D/2], positions int [T] -> C, S f32 [T, D] with C[t, l] = cos_t[clip(p_t), l // 2] (the
    rows jnp.take(.., positions, axis=0, mode="clip") gives, each value repeated on its two lanes): the same row take as
    rope_interleaved's caller, then a lane take with the constant indices l // 2 ([D, 1] index array). Neither a
    [T, D/2, 2] broadcast (jnp.repeat) nor a [T, D, 2] (row, lane) index array (a 2-D element gather), no table reshape.
    Pure copies of table values: bit-exact."""
    half = cos_t.shape[1]
    j = np.arange(2 * half, dtype=np.int32) // 2

    def lanes(tab):
        rows = jnp.take(tab, positions, axis=0, mode="clip")                       # [T, D/2]
        return jnp.take(rows, j, axis=1, mode="clip")                               # [T, D]
    return lanes(cos_t), lanes(sin_t)


def rope_interleaved_lanes(x_f32: Array, c_lanes: Array, s_lanes: Array) -> Array:
    """rope_interleaved with [T, D] lane tables (rope_lane_tables), never building an array whose minor dim is 2.

    With xn = roll(x, -1) (xn[2j] = x[2j+1] = x1 of pair j), both outputs of pair j are evaluated AT the even lane 2j
    with the very expression of rope_interleaved: y0 = x*C - xn*S (= x0*c - x1*s), e = x*S + xn*C (= x0*s + x1*c);
    the odd lane 2j+1 takes e from lane 2j (roll(e, +1)). Same products, operand order and fsub / fadd, and the four
    products x*C, xn*S, x*S, xn*C are distinct single-use values. That last point is load-bearing: XLA:CPU lets LLVM
    contract mul+add into FMA, and on x86 it only contracts a single-use multiply, preferring the operand with fewer
    uses; a form whose even and odd branches both contain x*C (e.g. where(even, x*C - xn*S, xp*S + x*C)) shares it,
    LLVM fuses the other multiply and the even lanes differ by 1 ulp (measured at D=32). Bitwise, +-0 included."""
    x = x_f32.astype(F32)
    d = x.shape[-1]
    even = (lax.broadcasted_iota(jnp.int32, (d,), 0) % 2) == 0
    xn = jnp.roll(x, -1, axis=-1)
    c, s = c_lanes[:, None, :], s_lanes[:, None, :]
    return jnp.where(even, x * c - xn * s, jnp.roll(x * s + xn * c, 1, axis=-1))


# ---------------------------------------------------------------------------------------------------------------------
# MXFP8 activation fake-quant (u3 §5.7, u6 B8, DESIGN §2.5)

_E4M3_MIN_NORMAL = 2.0 ** -6


def _pow2_from_exp_field(e: Array) -> Array:
    """2^(e - 127) as f32 for an exponent field e in [1, 254] (built from bits, normal)."""
    return lax.bitcast_convert_type((e.astype(jnp.int32) << 23).astype(jnp.int32), F32)


def _e4m3_rne_int(y: Array) -> Array:
    """Exact float8_e4m3fn round-to-nearest-even of f32 y with |y| <= 448, integer ops (u6 B8 fallback)."""
    b = lax.bitcast_convert_type(y, jnp.uint32)
    rne = (b + jnp.uint32(0x7FFFF) + ((b >> 20) & jnp.uint32(1))) & jnp.uint32(0xFFF00000)
    normal = lax.bitcast_convert_type(rne, F32)
    sub = jnp.round(y * 512.0) * (1.0 / 512.0)          # e4m3 subnormal step 2^-9, round-half-even
    return jnp.where(jnp.abs(y) < _E4M3_MIN_NORMAL, sub, normal)


def mxfp8_qdq(x: Array, impl: str = "int") -> Array:
    """Exact MXFP8 qdq on 32-blocks of the last dim; division-free scale
    sb = clamp(expbits(a) - 8 + (mantbits(a) > 0x600000), 0, 254), a = max(amax, 2^-126) (DESIGN §2.5).

    Returns x.dtype (the qdq values are exact in bf16)."""
    shp = x.shape
    k = shp[-1]
    if k % 32:
        raise ValueError(f"mxfp8_qdq: last dim {k} is not a multiple of 32")
    xb = up(x) if x.dtype == BF16 else x.astype(F32)    # bf16 input = a rounding point (relu^2 / norm output)
    xf = xb.reshape(*shp[:-1], k // 32, 32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    a = jnp.maximum(amax, jnp.float32(2.0 ** -126))
    bits = lax.bitcast_convert_type(a, jnp.uint32)
    ebits = ((bits >> 23) & jnp.uint32(0xFF)).astype(jnp.int32)
    mbits = bits & jnp.uint32(0x7FFFFF)
    sb = jnp.clip(ebits - 8 + (mbits > jnp.uint32(0x600000)).astype(jnp.int32), 0, 254)
    # y = x * 2^(127 - sb): exponent field 254 - sb (>= 7 for every bf16 input since sb <= 247; clamp keeps it normal)
    y = xf * _pow2_from_exp_field(jnp.clip(254 - sb, 1, 254))
    if impl == "int":
        q = _e4m3_rne_int(y)
    elif impl == "cast":
        q = y.astype(jnp.float8_e4m3fn).astype(F32)
    else:
        raise ValueError(f"mxfp8_qdq impl {impl!r}")
    # q * 2^(sb - 127): exponent field sb (normal for sb >= 1); sb == 0 -> 2^-126 * 0.5 (two exact steps)
    out = q * _pow2_from_exp_field(jnp.maximum(sb, 1))
    out = jnp.where(sb == 0, out * 0.5, out)
    return out.reshape(shp).astype(x.dtype)


# ---------------------------------------------------------------------------------------------------------------------
# mesh helpers (valid inside shard_map on any mesh with axes (EXPERT, FEATURE))

def chip_index(mf: int) -> Array:
    """Flat chip index c = e*MF + f (block index of P(CHIP))."""
    return lax.axis_index(EXPERT) * mf + lax.axis_index(FEATURE)


def expert_index() -> Array:
    return lax.axis_index(EXPERT)


def feature_index() -> Array:
    return lax.axis_index(FEATURE)


def _psum_impl(impl) -> str:
    """impl: None (-> "flat"), "flat" | "hier", or a Config (its runtime.chip_psum_impl)."""
    if impl is None:
        return "flat"
    if not isinstance(impl, str):
        impl = impl.runtime.chip_psum_impl
    if impl not in CHIP_PSUM_IMPLS:
        raise ValueError(f"chip_psum_impl {impl!r} not in {CHIP_PSUM_IMPLS}")
    return impl


def psum_chip(x: Array, impl=None) -> Array:
    """psum over all chips. impl "flat" (default; the production HLO: ONE all-reduce over (EXPERT, FEATURE)) or "hier"
    (FEATURE first = the chips of one host at (8,4), then EXPERT = across hosts: two all-reduces). Same sum, different
    f32 summation order; both leave identical copies on every chip. `impl` may be the Config (PLAN PX1/P1)."""
    impl = _psum_impl(impl)
    if impl == "hier":
        return lax.psum(lax.psum(x, FEATURE), EXPERT)
    if impl == "hier_ob":            # XLA folds psum(psum(x, F), E) into one all-reduce: a barrier keeps two
        return lax.psum(lax.optimization_barrier(lax.psum(x, FEATURE)), EXPERT)
    if impl == "rd":                 # recursive doubling from collective-permutes: 2 rounds in-host + 3 across
        return _rd(_rd(x, FEATURE), EXPERT)
    if impl == "hier_rd":            # in-host all-reduce (~6 us [M PX1]) + recursive doubling across hosts
        return _rd(lax.psum(x, FEATURE), EXPERT)
    return lax.psum(x, CHIP)


def _axis_size(axis: str) -> int:
    f = getattr(lax, "axis_size", None)
    return int(f(axis)) if f is not None else int(lax.psum(1, axis))


def _rd(x: Array, axis: str) -> Array:
    """All-reduce over `axis` by recursive doubling: log2(n) rounds of x += ppermute(x, i <-> i ^ m). Every round
    both partners compute the same IEEE sum (a + b == b + a), so all copies stay bitwise identical. PX1 [M]: a 32 KB
    cross-host ppermute is 6.7 us vs 46 us for the flat all-chip psum."""
    n = _axis_size(axis)
    if n & (n - 1):
        raise ValueError(f"recursive doubling needs a power-of-two axis, {axis} has {n}")
    m = 1
    while m < n:
        x = x + lax.ppermute(x, axis, perm=[(i, i ^ m) for i in range(n)])
        m <<= 1
    return x


# Collective class tags (prefill M0 track P6, notes/prefill-m0-handover.md): a tagged collective (`# P<n>` line comment)
# is traced under jax.named_scope("coll_P<n>"), so its HLO op_name metadata (xprof `tf_op`) carries the class and
# scripts/perf/xprof_collectives.py --by-line reads it before the source-line fallback. Metadata only: lowered text
# without debug info and the compiled HLO minus metadata are unchanged (tests/model/test_coll_scopes.py).
COLL_SCOPES = True


def coll_scope(tag: str | None):
    """Context manager: named_scope `coll_<tag>` (tag "P4", ...), a no-op for tag None or COLL_SCOPES False."""
    return jax.named_scope(f"coll_{tag}") if tag and COLL_SCOPES else contextlib.nullcontext()


def psum_scatter_chip(x: Array, axis: int = 0, tag: str | None = None) -> Array:
    """Reduce-scatter over all chips on `axis` (tiled): chip c gets block c. `tag`: coll_scope class tag."""
    with coll_scope(tag):
        return lax.psum_scatter(x, CHIP, scatter_dimension=axis, tiled=True)


def all_gather_chip(x: Array, axis: int = 0, tag: str | None = None) -> Array:
    with coll_scope(tag):
        return lax.all_gather(x, CHIP, axis=axis, tiled=True)


def psum_scatter_tagged(x: Array, axis_name, scatter_dimension: int, tag: str | None = None) -> Array:
    """lax.psum_scatter(x, axis_name, scatter_dimension, tiled=True) under coll_scope(tag). A one-call form so a tagged
    statement keeps its source line: --by-line matches `# P<n>` lines, and a persistent-cache hit keeps the frames of
    the tree that compiled it (track P6), so tagged lines must not move (tests/model/test_coll_scopes.py golden)."""
    with coll_scope(tag):
        return lax.psum_scatter(x, axis_name, scatter_dimension=scatter_dimension, tiled=True)


def psum_tagged(x: Array, axis_name, tag: str | None = None) -> Array:
    """lax.psum(x, axis_name) under coll_scope(tag) (one-call form, see psum_scatter_tagged)."""
    with coll_scope(tag):
        return lax.psum(x, axis_name)


def bf16_after_reduce(x: Array) -> Array:
    """f32 collective result -> bf16 (RNE), bitwise equal to `x.astype(bf16)`, computed on the f32 BIT PATTERN.

    Audit A7 [U]: with `psum(f32).astype(bf16)` the collective's only user is the convert, so XLA's BF16 propagation
    (TPU) may narrow the all-reduce / reduce-scatter itself to bf16; the b=1 TPU census bytes fit 1 f32 + 65 bf16
    [b, H] all-reduces (embed f32; C1 x64 + dense bf16). Here the collective's only user is a bitcast-convert to u32,
    which that pass cannot narrow, so the reduction stays f32 and only the rounded result is bf16. CPU HLO cannot show
    the difference (the CPU pipeline keeps f32 either way). NaN stays NaN; overflow rounds to inf like the convert."""
    u = lax.bitcast_convert_type(x.astype(F32), jnp.uint32)
    lsb = (u >> 16) & jnp.uint32(1)
    r = (u + jnp.uint32(0x7FFF) + lsb) & jnp.uint32(0xFFFF0000)
    nan = (u & jnp.uint32(0x7FFFFFFF)) > jnp.uint32(0x7F800000)
    r = jnp.where(nan, (u | jnp.uint32(0x00400000)) & jnp.uint32(0xFFFF0000), r)   # quiet NaN
    return lax.bitcast_convert_type(r, F32).astype(BF16)       # exact: r is bf16-representable


__all__ = ["rnd", "up", "bf16", "dot_f32", "rmsnorm", "gated_residual", "relu2_bf16", "qk_norm", "rope_interleaved",
           "rope_roll_on", "rope_lane_tables", "rope_interleaved_lanes",
           "mxfp8_qdq", "chip_index", "expert_index", "feature_index", "psum_chip", "psum_scatter_chip",
           "all_gather_chip", "bf16_after_reduce", "coll_scope", "COLL_SCOPES", "psum_scatter_tagged", "psum_tagged"]
