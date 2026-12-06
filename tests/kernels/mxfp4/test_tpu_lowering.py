"""Group C: lower `mxfp4_group_matmul` for the TPU platform on the CPU host (`.trace().lower(lowering_platforms=
("tpu",))` with the TPU v4 chip description, as prior GLM engine's lowering helper). Catches Pallas->Mosaic MLIR emission
errors only (not the Mosaic layout / compile passes) for every production tile config at the REAL shapes (abstract arrays, no data); it does not check VMEM fit or
the libtpu Mosaic compiler passes (L1 gate on the pod)."""
from __future__ import annotations

import jax.numpy as jnp
import pytest

from ergo_tpu.kernels.mxfp4.configs import SINGLE_CORE_TILES, TILES, check_tiles
from ergo_tpu.kernels.mxfp4.kernel import kernel_name, lower_group_matmul_for_tpu


def _g_cap(m: int, k: int, n: int) -> int:
    # decode: min(E_loc, b*K_top) slots; prefill: panel capacity of a 2048-route chunk
    return {8: 8, 16: 32}.get(m, 95)


def _cases():
    out = []
    for (m, k, n), (tk, tn, go) in sorted(TILES.items()):
        up = k == 8192
        out.append((m, k, n, tk, tn, go, up and m <= 16, "none", jnp.bfloat16 if up else jnp.float32))
    # alternative grid order and the relu2 epilogue on the (8,4) shapes
    for m in (8, 16, 32):
        out.append((m, 8192, 1024, 1024, 512, "group_first", m <= 16, "none", jnp.bfloat16))
        out.append((m, 1024, 8192, 1024, 512, "group_first", False, "none", jnp.float32))
        out.append((m, 8192, 1024, 1024, 512, "n_first", m <= 16, "relu2", jnp.bfloat16))
    # audit 2026-12-03 #5: the relu2_mxfp8 epilogue (lane rolls, int32 bit ops) on the (8,4) / (32,1) up shapes
    for m in (8, 16, 32, 64, 128):
        out.append((m, 8192, 1024, 1024, 512, "n_first", m <= 16, "relu2_mxfp8", jnp.bfloat16))
    out.append((8, 8192, 4096, 1024, 512, "n_first", True, "relu2_mxfp8", jnp.bfloat16))
    # CPU-test tiles (TINY: tk 512 up / 128 down, tn 128)
    out.append((8, 512, 128, 512, 128, "n_first", True, "none", jnp.bfloat16))
    out.append((8, 128, 512, 128, 128, "n_first", False, "none", jnp.float32))
    out.append((32, 512, 128, 512, 128, "group_first", False, "relu2", jnp.bfloat16))
    return out


@pytest.mark.parametrize("m,k,n,tk,tn,grid_order,shared,epilogue,out_dtype", _cases())
def test_lowers_for_tpu(m, k, n, tk, tn, grid_order, shared, epilogue, out_dtype):
    g_cap = _g_cap(m, k, n)
    txt = lower_group_matmul_for_tpu(e_loc=32, k=k, n=n, m=m, tk=tk, tn=tn, g_cap=g_cap, out_dtype=out_dtype,
                                     shared_lhs=shared, grid_order=grid_order, epilogue=epilogue)
    assert "tpu_custom_call" in txt
    name = kernel_name(m=m, k=k, n=n, tk=tk, tn=tn, g_cap=g_cap, grid_order=grid_order, shared_lhs=shared,
                       epilogue=epilogue)
    assert name in txt


def test_production_table_obeys_rules():
    for (m, k, n), (tk, tn, go) in TILES.items():
        check_tiles(m, k, n, tk, tn, go, out_bytes=4)                 # raises on a rule violation
        assert 256 not in (tk, tn)
    for (m, k, n), (tk, tn, go) in SINGLE_CORE_TILES.items():
        with pytest.raises(ValueError):
            check_tiles(m, k, n, tk, tn, go)
        check_tiles(m, k, n, tk, tn, go, allow_untested=True)
