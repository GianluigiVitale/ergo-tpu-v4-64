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
# Modifications for ergo-tpu (2026): the per-tile decode + dot (`_tile_dot`, fp4_bf16, axis "k") of gmm_fp4 is driven
# by the prior GLM engine `fp8_routed_projection` grid (Apache-2.0, same author): scalar-prefetched compacted
# groups with a traced extent, zero buffer aliased into the output, forced empty group always written. Optional
# relu^2 epilogue (+ MXFP8 qdq: `relu2_mxfp8`).
# `tpu_v4_info` is from prior GLM engine's lowering helper (Apache-2.0, same author).
"""Pallas `mxfp4_group_matmul` (group C, DESIGN §5.1): traced group extent via scalar prefetch, zero-aliased output,
mandatory empty-group write, gmm_fp4 grid order (N/tn, groups, K/tk) by default.

One kernel serves decode slots (m = round_up(b, 8), groups = distinct owned experts, `shared_lhs` for the up
projection) and prefill panels (m = pm, groups = panels). Weights stay MXFP4 in HBM; each (tk/8, tn) int32 tile is
decoded in VMEM with integer ops only (`format.fp4_bf16_bits`) and fed to the MXU as bf16 with f32 accumulation.
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ergo_tpu.kernels.mxfp4.format import PIECES, fp4_bf16_bits, piece_base, scale_byte
from ergo_tpu.kernels.mxfp4.xla import EPILOGUES, apply_epilogue

GRID_ORDERS = ("n_first", "group_first")


def kernel_name(*, m: int, k: int, n: int, tk: int, tn: int, g_cap: int, grid_order: str, shared_lhs: bool = False,
                epilogue: str = "none") -> str:
    name = f"mxfp4_group_m{m}_k{k}_n{n}_tk{tk}_tn{tn}_g{g_cap}_{grid_order}"
    if shared_lhs:
        name += "_shared"
    if epilogue != "none":
        name += f"_{epilogue}"
    return name


def _check(lhs, data, scale, meta, *, m, tk, tn, out_dtype, shared_lhs, grid_order, epilogue) -> tuple[int, ...]:
    if data.ndim != 3 or data.dtype != jnp.int32 or scale.dtype != jnp.int32:
        raise ValueError(f"MXFP4 container must be int32 data [E, K/8, N] + int32 scale, got {data.shape} "
                         f"{data.dtype} / {scale.dtype}")
    e_loc, k8, n = data.shape
    k = 8 * k8
    if tk <= 0 or tk % (PIECES * 32) or k % tk:
        raise ValueError(f"tk={tk} must be a multiple of 128 dividing K={k}")
    if scale.shape != (e_loc, k // tk, tk // 128, n):
        raise ValueError(f"scale shape {scale.shape} != {(e_loc, k // tk, tk // 128, n)} (tk={tk})")
    if tn <= 0 or tn % 128 or n % tn:
        raise ValueError(f"tn={tn} must be a multiple of 128 dividing N={n}")
    if m <= 0 or m % 8:
        raise ValueError(f"m={m} must be a positive multiple of 8")
    if meta.expert.ndim != 1 or meta.expert.shape[0] < 1 or meta.num_groups.shape != ():
        raise ValueError("GroupMeta must hold expert [G_cap] and a scalar num_groups")
    g_cap = meta.expert.shape[0]
    want = (m, k) if shared_lhs else (g_cap, m, k)
    if lhs.shape != want or lhs.dtype != jnp.bfloat16:
        raise ValueError(f"lhs must be bf16 {want}, got {lhs.dtype} {lhs.shape}")
    if jnp.dtype(out_dtype) not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)):
        raise ValueError(f"out_dtype must be f32 or bf16, got {out_dtype}")
    if grid_order not in GRID_ORDERS:
        raise ValueError(f"grid_order must be one of {GRID_ORDERS}")
    if epilogue not in EPILOGUES:
        raise ValueError(f"epilogue must be one of {EPILOGUES}")
    if epilogue != "none" and jnp.dtype(out_dtype) != jnp.dtype(jnp.bfloat16):
        raise ValueError(f"the {epilogue} epilogue produces the bf16 activation (out_dtype must be bf16)")
    return e_loc, k, n, g_cap


def mxfp4_group_matmul(lhs, data, scale, meta, *, m: int, tk: int, tn: int, out_dtype, shared_lhs: bool = False,
                       grid_order: Literal["n_first", "group_first"] = "n_first",
                       epilogue: Literal["none", "relu2", "relu2_mxfp8"] = "none",
                       vmem_limit_bytes: int | None = None, interpret: bool = False, zero_inactive: bool = True):
    """lhs [G_cap, m, K] (or [m, K] when shared_lhs) bf16 x local container -> [G_cap, m, N] out_dtype.

    data int32 [E_loc, K/8, N], scale int32 [E_loc, K/tk, tk/128, N] (`tk` = the packing tile), meta = GroupMeta.
    For g < num_groups: out[g] = epilogue(lhs_g @ dequant(data, scale)[expert[g]]) (f32 accumulation); groups
    g >= num_groups are exactly 0 (never visited: aliased zero buffer; the forced step when num_groups == 0 writes its
    zero accumulator). Expert ids are clipped to [0, E_loc) and num_groups to [0, G_cap].

    `zero_inactive=False` drops the aliased zero buffer: groups g >= num_groups are then UNDEFINED (any bits, NaN
    included). Use it only when every consumer selects by ownership (moe.py does: `where(owned)` after the gather /
    unpack_rows); it saves a G_cap x m x N memset per call. With `zero_inactive=True` the zero buffer stays in HBM
    (memory_space=pl.ANY): no VMEM block and no per-block DMA, the kernel never reads it.
    """
    e_loc, k, n, g_cap = _check(lhs, data, scale, meta, m=m, tk=tk, tn=tn, out_dtype=out_dtype,
                                shared_lhs=shared_lhs, grid_order=grid_order, epilogue=epilogue)
    out_dtype = jnp.dtype(out_dtype)
    n_tiles, k_tiles = n // tn, k // tk
    r = tk // PIECES
    expert = jnp.clip(meta.expert.astype(jnp.int32), 0, e_loc - 1)
    ng = jnp.clip(meta.num_groups.astype(jnp.int32), 0, g_cap)
    prefetch = jnp.concatenate([expert, ng[None]])                    # [G_cap + 1]
    n_first = grid_order == "n_first"

    def ids(i0, i1, i2):
        return (i0, i1, i2) if n_first else (i1, i0, i2)              # -> (ni, g, ki)

    def kernel(meta_ref, x_ref, c_ref, s_ref, *refs):
        # zero_inactive: refs = (init_ref, o_ref, acc_ref); init_ref is the aliased HBM zero buffer (never read):
        # groups >= num_groups are never visited and stay zero
        o_ref, acc_ref = refs[-2:]
        ni, g, ki = ids(pl.program_id(0), pl.program_id(1), pl.program_id(2))
        del ni

        @pl.when(ki == 0)
        def _init():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        @pl.when(g < meta_ref[g_cap])
        def _compute():
            x = x_ref[...]
            c = c_ref[...]
            s = s_ref[...]
            part = None
            for q in range(PIECES):
                w = pltpu.bitcast(fp4_bf16_bits(c, q, piece_base(scale_byte(s, q))), jnp.bfloat16)
                d = jnp.dot(x[:, q * r:(q + 1) * r], w, preferred_element_type=jnp.float32)
                part = d if part is None else part + d
            acc_ref[...] += part

        # ALWAYS written at the last K step, also for the forced group when num_groups == 0 (acc is 0 there):
        # an aliased zero buffer is not zero on TPU for a visited-but-unwritten window (prior GLM engine write_empty_slot).
        @pl.when(ki == k_tiles - 1)
        def _store():
            o_ref[...] = apply_epilogue(acc_ref[...], epilogue, out_dtype, in_kernel=True)

    def lhs_index(i0, i1, i2, meta_ref):
        _, g, ki = ids(i0, i1, i2)
        return (0, ki) if shared_lhs else (g, 0, ki)

    def data_index(i0, i1, i2, meta_ref):
        ni, g, ki = ids(i0, i1, i2)
        return meta_ref[g], ki, ni

    def scale_index(i0, i1, i2, meta_ref):
        ni, g, ki = ids(i0, i1, i2)
        return meta_ref[g], ki, 0, ni

    def out_index(i0, i1, i2, meta_ref):
        ni, g, _ = ids(i0, i1, i2)
        return g, 0, ni

    lhs_spec = pl.BlockSpec((m, tk), lhs_index) if shared_lhs else pl.BlockSpec((None, m, tk), lhs_index)
    out_spec = pl.BlockSpec((None, m, tn), out_index)
    groups = jnp.maximum(ng, 1)
    grid = (n_tiles, groups, k_tiles) if n_first else (groups, n_tiles, k_tiles)
    semantics = ("parallel", "arbitrary", "arbitrary") if n_first else ("arbitrary", "parallel", "arbitrary")
    params: dict[str, Any] = dict(dimension_semantics=semantics)
    if vmem_limit_bytes is not None:
        params["vmem_limit_bytes"] = vmem_limit_bytes
    w_bytes = (k // 8 * n + k // 32 * n) * 4
    cost = pl.CostEstimate(
        flops=2 * g_cap * m * k * n,
        bytes_accessed=g_cap * w_bytes + lhs.size * 2 * n_tiles + g_cap * m * n * out_dtype.itemsize,
        transcendentals=0)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((g_cap, m, n), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[lhs_spec,
                      pl.BlockSpec((None, tk // 8, tn), data_index),
                      pl.BlockSpec((None, None, tk // 128, tn), scale_index)]
                     + ([pl.BlockSpec(memory_space=pl.ANY)] if zero_inactive else []),
            out_specs=out_spec,
            grid=grid,
            scratch_shapes=[pltpu.VMEM((m, tn), jnp.float32)],
        ),
        # prefetch, lhs, data, scale, zeros -> the zero buffer is aliased to the output
        input_output_aliases={4: 0} if zero_inactive else {},
        compiler_params=pltpu.CompilerParams(**params),
        interpret=interpret,
        cost_estimate=cost,
        name=kernel_name(m=m, k=k, n=n, tk=tk, tn=tn, g_cap=g_cap, grid_order=grid_order, shared_lhs=shared_lhs,
                         epilogue=epilogue),
    )
    if zero_inactive:
        return call(prefetch, lhs, data, scale, jnp.zeros((g_cap, m, n), out_dtype))
    return call(prefetch, lhs, data, scale)


# ----------------------------------------------------------------------------------------------------------------------
# TPU lowering on a CPU host: Pallas -> Mosaic MLIR emission ONLY. jax 0.11.2 serializes the tpu-dialect module
# (mosaic-serde); the Mosaic layout passes (infer-memref-layout, infer-vector-layout, apply-vector-layout) and the
# compile run later inside libtpu and are NOT run here, so this does not show that a kernel compiles on TPU (nor VMEM
# fit or numerics). The proof is scripts/tpu/aot_compile_kernels.py on a TPU host (bring-up rung L1a).
# ----------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def tpu_v4_info() -> Iterator[None]:
    """Make ``get_tpu_info()`` on the CPU backend describe one TPU v4 chip (prior GLM engine's lowering helper)."""
    from jax._src.pallas.mosaic import tpu_info

    missing = object()
    previous = tpu_info.registry.get("cpu", missing)
    tpu_info.registry["cpu"] = lambda: tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_V4, 1)
    tpu_info.get_tpu_info.cache_clear()
    try:
        yield
    finally:
        if previous is missing:
            tpu_info.registry.pop("cpu", None)
        else:
            tpu_info.registry["cpu"] = previous
        tpu_info.get_tpu_info.cache_clear()


def lower_for_tpu(fn, *abstract_args) -> str:
    """`jax.jit(fn).trace(*abstract_args).lower(lowering_platforms=("tpu",))` as text.

    Raises on Pallas -> Mosaic emission errors (block shapes, unsupported ops at trace time) only; the Mosaic layout and
    compile passes are not run (see the section comment above)."""
    with tpu_v4_info():
        return jax.jit(fn).trace(*abstract_args).lower(lowering_platforms=("tpu",)).as_text()


def lower_group_matmul_for_tpu(*, e_loc: int, k: int, n: int, m: int, tk: int, tn: int, g_cap: int, out_dtype,
                               shared_lhs: bool = False, grid_order: str = "n_first", epilogue: str = "none") -> str:
    """Lower one `mxfp4_group_matmul` configuration for TPU from abstract shapes (no data, any size)."""
    from ergo_tpu.kernels.mxfp4.panels import GroupMeta

    sds = jax.ShapeDtypeStruct
    lhs = sds((m, k) if shared_lhs else (g_cap, m, k), jnp.bfloat16)
    data = sds((e_loc, k // 8, n), jnp.int32)
    scale = sds((e_loc, k // tk, tk // 128, n), jnp.int32)
    meta = GroupMeta(expert=sds((g_cap,), jnp.int32), num_groups=sds((), jnp.int32))

    def fn(lhs, data, scale, meta):
        return mxfp4_group_matmul(lhs, data, scale, meta, m=m, tk=tk, tn=tn, out_dtype=out_dtype,
                                  shared_lhs=shared_lhs, grid_order=grid_order, epilogue=epilogue)

    return lower_for_tpu(fn, lhs, data, scale, meta)
