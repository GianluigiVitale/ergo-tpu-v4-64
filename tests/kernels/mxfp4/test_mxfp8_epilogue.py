"""Audit 2026-12-03 #5: the `relu2_mxfp8` up-kernel epilogue (relu^2 + exact MXFP8 qdq of the routed down-GEMM input)
is BITWISE equal on CPU (Pallas interpret mode and the XLA twin) to the unfused production chain
`layers.mxfp8_qdq(layers.relu2_bf16(kernel out), impl)` for both impls, at the decode slot rows (b = 1, 5, 8, 16 ->
m = 8, 16) and prefill panel rows, over N tiles that put 32-blocks next to every 128 / 512 tile edge. A mutant with
a wrong scale block (16 or 64 lanes) must FAIL the same comparison (the test bites)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import pallas as pl

from ergo_tpu.kernels.mxfp4 import xla as X
from ergo_tpu.kernels.mxfp4.configs import check_tiles, vmem_estimate
from ergo_tpu.kernels.mxfp4.format import repack_np
from ergo_tpu.kernels.mxfp4.kernel import mxfp4_group_matmul
from ergo_tpu.kernels.mxfp4.panels import GroupMeta
from ergo_tpu.kernels.mxfp4.xla import mxfp4_group_matmul_xla
from ergo_tpu.model.layers import mxfp8_qdq, relu2_bf16
from tests.kernels.mxfp4._util import bits, ckpt_bytes

IMPLS = ("int", "cast")


def _ref(u_bf16, impl):
    """The production (unfused) chain on the kernel's bf16 output."""
    return np.asarray(jax.jit(lambda u: mxfp8_qdq(relu2_bf16(u), impl))(u_bf16))


def _qdq_in_kernel(x_f32):
    """mxfp8_qdq_block32 inside a Pallas kernel (interpret): the butterfly amax with pltpu.roll."""
    def k(x_ref, o_ref):
        o_ref[...] = X.mxfp8_qdq_block32(x_ref[...], in_kernel=True)
    return pl.pallas_call(k, out_shape=jax.ShapeDtypeStruct(x_f32.shape, jnp.float32), interpret=True)(x_f32)


def _all_bf16(rows: int = 8) -> np.ndarray:
    """Every finite bf16 bit pattern, [rows, n]: consecutive patterns share 32-blocks (dense amax / sb coverage)."""
    u = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    v = u.view(ml_dtypes.bfloat16).astype(np.float32)
    v = v[np.isfinite(v)]
    n = len(v) // (rows * 32) * 32
    return v[: rows * n].reshape(rows, n)


def _block_cases() -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    allv = _all_bf16()
    out = [allv, rng.permutation(allv.reshape(-1)).reshape(allv.shape)]          # sorted and shuffled blocks
    # mixed magnitudes inside one block (e4m3 subnormals / flush to 0 / exact ties), tiny blocks (sb == 0, 1), zeros
    x = rng.standard_normal((8, 4096)).astype(np.float32)
    x *= np.exp2(rng.integers(-40, 20, (8, 4096 // 32, 1))).repeat(32, -1).reshape(8, 4096)
    x *= np.exp2(rng.integers(-12, 1, (8, 4096))).astype(np.float32)
    out.append(x)
    tiny = rng.standard_normal((8, 1024)).astype(np.float32) * np.float32(2.0 ** -125)
    tiny[:, ::7] = 0.0
    tiny[2] = 0.0
    out.append(tiny)
    ties = (np.arange(16 * 32, dtype=np.float32).reshape(16, 32) + 0.5) / 512.0      # subnormal half steps
    out.append(np.concatenate([ties, -ties, ties * 2 ** 6, -ties * 2 ** 3], 0).reshape(8, -1))
    return [np.asarray(jnp.asarray(c).astype(jnp.bfloat16).astype(jnp.float32)) for c in out]


@pytest.mark.parametrize("impl", IMPLS)
def test_qdq_block32_equals_layers_qdq_on_every_bf16(impl):
    """The epilogue qdq (XLA form and in-kernel butterfly form) == layers.mxfp8_qdq bitwise, on every finite bf16 value
    and on structured blocks (sb == 0, e4m3 subnormal ties, signed zeros)."""
    for x in _block_cases():
        want = np.asarray(jax.jit(lambda v: mxfp8_qdq(v.astype(jnp.bfloat16), impl))(x)).astype(np.float32)
        got_x = np.asarray(X.mxfp8_qdq_block32(jnp.asarray(x), in_kernel=False))
        got_j = np.asarray(jax.jit(lambda v: X.mxfp8_qdq_block32(v, in_kernel=False))(x))   # XLA-optimized
        got_k = np.asarray(_qdq_in_kernel(jnp.asarray(x)))
        assert np.array_equal(bits(got_x), bits(want)), impl
        assert np.array_equal(bits(got_j), bits(want)), impl
        assert np.array_equal(bits(got_k), bits(want)), impl


# ----------------------------------------------------------------------------------------------------------------------
# the kernel epilogue
# ----------------------------------------------------------------------------------------------------------------------
def _container(e, k, n, tk, seed):
    rng = np.random.default_rng(seed)
    w, s = ckpt_bytes(rng, e, n, k, scale_lo=118, scale_hi=130)
    d, sc = repack_np(w, s, tk=tk)
    return jnp.asarray(d), jnp.asarray(sc)


def _lhs(rows, m, k, seed, groups=None):
    """bf16 lhs with `rows` live rows (the rest zero = decode padding) and per-row scales 2^-8..2^4."""
    rng = np.random.default_rng(seed)
    shape = (m, k) if groups is None else (groups, m, k)
    x = rng.standard_normal(shape).astype(np.float32)
    x *= np.exp2(rng.integers(-8, 5, shape[:-1] + (1,))).astype(np.float32)
    x[..., rows:, :] = 0.0
    return jnp.asarray(x, jnp.bfloat16)


def _meta(expert, ng):
    return GroupMeta(expert=jnp.asarray(expert, jnp.int32), num_groups=jnp.int32(ng))


# (E_loc, K, N, tk, tn): (8,4)-like up with N 1024 = 2 x 512 tiles; tn 128 (8 tiles: 32-blocks at every 128/512 edge);
# 2 K steps (tk 256) so the store branch follows a multi-step accumulation
GEOMS = [(4, 512, 1024, 512, 512), (4, 512, 1024, 512, 128), (3, 512, 640, 256, 128)]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("geom", GEOMS, ids=["n1024_tn512", "n1024_tn128", "n640_tn128_2k"])
@pytest.mark.parametrize("rows,m", [(1, 8), (5, 8), (8, 8), (16, 16)], ids=["b1", "b5", "b8", "b16"])
def test_epilogue_bitwise_decode_slots(rows, m, geom, impl):
    """Decode form (shared lhs, m = round_up(b, 8)): kernel(relu2_mxfp8) == unfused chain, and == the XLA twin;
    num_groups partial (inactive groups stay 0 on both sides) and 0 (the forced empty group)."""
    e, k, n, tk, tn = geom
    d, sc = _container(e, k, n, tk, seed=n + tn + rows)
    lhs = _lhs(rows, m, k, seed=rows)
    for meta in (_meta([2, 0, 1 % e, 0], 3), _meta([1, 0, 0, 0], 0)):
        u = mxfp4_group_matmul(lhs, d, sc, meta, m=m, tk=tk, tn=tn, out_dtype=jnp.bfloat16, shared_lhs=True,
                               interpret=True)
        got = mxfp4_group_matmul(lhs, d, sc, meta, m=m, tk=tk, tn=tn, out_dtype=jnp.bfloat16, shared_lhs=True,
                                 epilogue="relu2_mxfp8", interpret=True)
        twin = mxfp4_group_matmul_xla(lhs, d, sc, meta, tk=tk, out_dtype=jnp.bfloat16, shared_lhs=True,
                                      epilogue="relu2_mxfp8")
        want = _ref(u, impl)
        assert np.array_equal(bits(got), bits(want)) and np.array_equal(bits(twin), bits(want))
        assert np.any(np.asarray(want, np.float32) != 0) or int(meta.num_groups) == 0


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("grid_order", ["n_first", "group_first"])
def test_epilogue_bitwise_prefill_panels(grid_order, impl):
    """Prefill form (per-group lhs panels, pm = 32), both grid orders, one panel partly padded."""
    e, k, n, tk, tn = 4, 512, 1024, 256, 512
    d, sc = _container(e, k, n, tk, seed=11)
    lhs = _lhs(32, 32, k, seed=3, groups=3)
    lhs = lhs.at[1, 20:].set(0)
    meta = _meta([3, 1, 3], 3)
    u = mxfp4_group_matmul(lhs, d, sc, meta, m=32, tk=tk, tn=tn, out_dtype=jnp.bfloat16, grid_order=grid_order,
                           interpret=True)
    got = mxfp4_group_matmul(lhs, d, sc, meta, m=32, tk=tk, tn=tn, out_dtype=jnp.bfloat16, grid_order=grid_order,
                             epilogue="relu2_mxfp8", interpret=True)
    assert np.array_equal(bits(got), bits(_ref(u, impl)))


@pytest.mark.parametrize("block", [16, 64])
def test_wrong_scale_block_mutant_fails(monkeypatch, block):
    """must-FAIL: a qdq whose amax spans 16 or 64 lanes (wrong scale block) differs from the production chain."""
    e, k, n, tk, tn = GEOMS[1]
    d, sc = _container(e, k, n, tk, seed=5)
    lhs = _lhs(5, 8, k, seed=5)
    meta = _meta([0, 1, 2, 3], 4)
    u = mxfp4_group_matmul(lhs, d, sc, meta, m=8, tk=tk, tn=tn, out_dtype=jnp.bfloat16, shared_lhs=True,
                           interpret=True)
    want = _ref(u, "int")

    def bad_amax(xa, *, in_kernel):
        m_, n_ = xa.shape
        if in_kernel:
            from jax.experimental.pallas import tpu as pltpu
            from jax import lax
            lane = lax.broadcasted_iota(jnp.int32, (m_, n_), 1)
            for s in [1 << i for i in range(block.bit_length() - 1)]:
                src = pltpu.roll(lane, s, 1)
                xa = jnp.maximum(xa, jnp.where(src == (lane ^ s), pltpu.roll(xa, s, 1), pltpu.roll(xa, n_ - s, 1)))
            return xa
        b = jnp.max(xa.reshape(m_, n_ // block, block), axis=-1, keepdims=True)
        return jnp.broadcast_to(b, (m_, n_ // block, block)).reshape(m_, n_)

    monkeypatch.setattr(X, "block32_amax", bad_amax)
    got = mxfp4_group_matmul(lhs, d, sc, meta, m=8, tk=tk, tn=tn, out_dtype=jnp.bfloat16, shared_lhs=True,
                             epilogue="relu2_mxfp8", interpret=True)
    twin = mxfp4_group_matmul_xla(lhs, d, sc, meta, tk=tk, out_dtype=jnp.bfloat16, shared_lhs=True,
                                  epilogue="relu2_mxfp8")
    assert not np.array_equal(bits(got), bits(want))
    assert not np.array_equal(bits(twin), bits(want))


def test_epilogue_validation_and_vmem():
    e, k, n, tk, tn = GEOMS[0]
    d, sc = _container(e, k, n, tk, seed=1)
    with pytest.raises(ValueError, match="bf16"):
        mxfp4_group_matmul(_lhs(1, 8, k, 1), d, sc, _meta([0], 1), m=8, tk=tk, tn=tn, out_dtype=jnp.float32,
                           shared_lhs=True, epilogue="relu2_mxfp8", interpret=True)
    with pytest.raises(ValueError, match="multiple of 32"):
        X.block32_amax(jnp.zeros((8, 48)), in_kernel=False)
    # the epilogue temporaries never push a production tile over the VMEM bar (decode m 8/16, prefill pm <= 128)
    for m in (8, 16, 32, 64, 128):
        assert vmem_estimate(m, 1024, 512, 2, "relu2_mxfp8") >= vmem_estimate(m, 1024, 512, 2)
        check_tiles(m, 8192, 1024, 1024, 512, out_bytes=2, epilogue="relu2_mxfp8")
