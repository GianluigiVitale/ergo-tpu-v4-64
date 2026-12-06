"""routed_projection(): backend dispatch on KernelConfig.moe (group C, DESIGN §2.4)."""
from __future__ import annotations

import jax.numpy as jnp

from ergo_tpu.kernels.mxfp4.configs import check_tiles, gated_tile
from ergo_tpu.kernels.mxfp4.format import PackedMxfp4
from ergo_tpu.kernels.mxfp4.kernel import mxfp4_group_matmul
from ergo_tpu.kernels.mxfp4.xla import mxfp4_group_matmul_xla


def routed_projection(lhs, w: PackedMxfp4, meta, *, cfg, out_dtype=jnp.bfloat16, shared_lhs: bool = False,
                      epilogue: str = "none", zero_inactive: bool = True):
    """For every active group g: out_dtype(lhs_g @ dequant(w)[expert[g]]) with f32 accumulation; inactive groups = 0.
    `cfg` is the KernelConfig; `w` the LOCAL PackedMxfp4 block.

    lhs: [G_cap, m, K_loc] bf16 (group g uses lhs[g]) or, with shared_lhs, [m, K_loc] for every group.
    Returns [G_cap, m, N_loc] out_dtype. K tile = the container's packing tile (from the local scale shape, must equal
    w.tk). Production (allow_untested_tiles off): N tile and grid order come from the gated `configs.TILES` entry of
    (m, K_loc, N_loc), and a shape without an entry (or with a different tk) raises. With allow_untested_tiles:
    N tile = cfg.moe_tn, grid order = cfg.mxfp4_grid. `epilogue="relu2"` (bf16 out only) returns
    bf16(relu(f32 bf16(.))^2) instead (P3 fusion; same values as applying it after the call); "relu2_mxfp8" also
    applies the exact MXFP8 qdq (bitwise = layers.mxfp8_qdq(relu2_bf16(.)), either impl; audit 2026-12-03 #5).
    Pallas tiles are checked by `configs.check_tiles` (production rules unless cfg.allow_untested_tiles; an odd
    parallel extent such as (4,8) up N_loc = 512 only warns: one TensorCore idle).
    `zero_inactive=False` (Pallas only): inactive groups are undefined instead of 0, saving the per-call memset; only
    for callers that select by ownership (moe.py). The XLA backend always returns 0 there.
    """
    k_loc = 8 * w.data.shape[-2]
    n_loc = w.data.shape[-1]
    tk = 128 * w.scale.shape[-2]
    if tk != w.tk:
        raise ValueError(f"local scale shape {w.scale.shape} implies tk={tk}, container says tk={w.tk}")
    m = lhs.shape[-2]
    if cfg.moe == "xla":
        return mxfp4_group_matmul_xla(lhs, w.data, w.scale, meta, tk=tk, out_dtype=out_dtype, shared_lhs=shared_lhs,
                                      epilogue=epilogue)
    if cfg.moe != "pallas":
        raise ValueError(f"unknown moe backend {cfg.moe!r}")
    if cfg.allow_untested_tiles:
        tn, grid_order = cfg.moe_tn, cfg.mxfp4_grid
    else:
        tn, grid_order = gated_tile(m, k_loc, n_loc, tk)
    check_tiles(m, k_loc, n_loc, tk, tn, grid_order, out_bytes=jnp.dtype(out_dtype).itemsize,
                allow_untested=cfg.allow_untested_tiles, megacore="warn", epilogue=epilogue)
    return mxfp4_group_matmul(lhs, w.data, w.scale, meta, m=m, tk=tk, tn=tn, out_dtype=out_dtype,
                              shared_lhs=shared_lhs, grid_order=grid_order, epilogue=epilogue,
                              vmem_limit_bytes=cfg.vmem_limit_bytes, interpret=cfg.interpret,
                              zero_inactive=zero_inactive)
