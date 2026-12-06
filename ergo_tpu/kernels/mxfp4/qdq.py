"""Standalone Pallas MXFP8 qdq of the routed up-GEMM input (track qdq-kernel, runtime.mxfp8_input_kernel).

`mxfp8_qdq_rows(x)` on token rows x [T, H] (decode: [Tp, H] after the pad to round_up(b, 8); prefill: [Cp, H]) is
BITWISE equal to `layers.mxfp8_qdq(x, impl)` for impl "int", and for "cast" on every finite input (an inf block maps
to inf here and in "int", to NaN in "cast": e4m3fn has no inf; same contract as the fused up-kernel epilogue). NaN
is OUTSIDE the bitwise contract: the butterfly's jnp.maximum carries a NaN into its 32-block amax (sb = 247), so that
block's other 31 elements flush to +-0 (sign kept) and the NaN stays NaN, while layers.mxfp8_qdq (both impls; its
reduce-max skips the NaN on CPU) keeps them quantised. Other blocks stay bitwise; downstream health checks still see
the NaN (tests/model/test_mxfp8_input_kernel.py::test_kernel_nan_block_contract). The body
is the epilogue math (`xla.mxfp8_qdq_block32(in_kernel=True)`: int32 bit ops, no fp8 type, block-32 amax as an XOR
butterfly of lane rolls), so the Mosaic op set is the one already compiled on v4 in the fused epilogue. The bf16 ->
f32 widening is exact (layers.mxfp8_qdq's `up()` is an identity on bf16 values), so the kernel carries no
reduce_precision: one fewer lowered rounding point per MoE layer (programs.ROUNDING_PINS key field 6).

Tiles: lane tile tn | H (multiple of 128, so every 32-block lies inside one tile), row tile tm | T (multiple of 16 for
the bf16 sublane packing) or tm = T (full dim). The grid divides the array exactly (no partial or out-of-range block:
Pallas interpret mode would not trap an OOB DMA, DONT-REPEAT #39); `qdq_tiles` raises otherwise. Both grid axes are
"parallel" (megacore).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ergo_tpu.kernels.mxfp4.xla import mxfp8_qdq_block32

LANE_TILES = (1024, 512, 256, 128)
ROW_TILES = (512, 256, 128, 64, 32, 16)
MAX_TILE_ELEMS = 64 * 1024        # f32 temporaries of one [tm, tn] tile stay ~256 KiB each in VMEM


def qdq_tiles(t: int, h: int, *, max_tn: int = LANE_TILES[0], max_elems: int = MAX_TILE_ELEMS) -> tuple[int, int]:
    """(tm, tn) for x [t, h]: tn = the largest LANE_TILES entry <= max_tn dividing h (h itself when h < 128 or no
    entry divides), tm = the largest ROW_TILES entry dividing t with tm * tn <= max_elems (t itself when none does)."""
    if h % 32 or t < 1:
        raise ValueError(f"mxfp8_qdq_rows: shape ({t}, {h}) needs h % 32 == 0 and t >= 1")
    tn = next((c for c in LANE_TILES if c <= max_tn and h % c == 0), h)
    tm = next((c for c in ROW_TILES if t % c == 0 and c * tn <= max_elems), t)
    if t % tm or h % tn:                                            # unreachable by construction; DR#39 belt
        raise ValueError(f"mxfp8_qdq_rows: tiles ({tm}, {tn}) do not divide ({t}, {h})")
    return tm, tn


def kernel_name(t: int, h: int, tm: int, tn: int) -> str:
    return f"mxfp8_qdq_rows_t{t}_h{h}_tm{tm}_tn{tn}"


def mxfp8_qdq_rows(x: jax.Array, *, interpret: bool = False, max_tn: int = LANE_TILES[0]) -> jax.Array:
    """Exact MXFP8 qdq of x [T, H] (bf16 or f32) on 32-blocks of the last dim -> x.dtype (= layers.mxfp8_qdq)."""
    if x.ndim != 2:
        raise ValueError(f"mxfp8_qdq_rows: expected [T, H], got {x.shape}")
    if x.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError(f"mxfp8_qdq_rows: dtype {x.dtype} (bf16 / f32 only)")
    t, h = x.shape
    tm, tn = qdq_tiles(t, h, max_tn=max_tn)

    def kernel(x_ref, o_ref):
        xf = x_ref[...].astype(jnp.float32)                         # exact widening (bf16 values are f32 values)
        o_ref[...] = mxfp8_qdq_block32(xf, in_kernel=True).astype(o_ref.dtype)

    spec = pl.BlockSpec((tm, tn), lambda i, j: (i, j))
    nbytes = x.dtype.itemsize
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((t, h), x.dtype),
        grid=(t // tm, h // tn),
        in_specs=[spec],
        out_specs=spec,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        interpret=interpret,
        cost_estimate=pl.CostEstimate(flops=40 * t * h, bytes_accessed=2 * t * h * nbytes, transcendentals=0),
        name=kernel_name(t, h, tm, tn),
    )(x)


def lower_qdq_rows_for_tpu(t: int, h: int, dtype=jnp.bfloat16) -> str:
    """Lower one `mxfp8_qdq_rows` shape for TPU from abstract shapes (Mosaic MLIR emission only, kernel.lower_for_tpu)."""
    from ergo_tpu.kernels.mxfp4.kernel import lower_for_tpu
    return lower_for_tpu(lambda x: mxfp8_qdq_rows(x), jax.ShapeDtypeStruct((t, h), dtype))
