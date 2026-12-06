"""Group C: MXFP4 container (DESIGN §2.2, §3.3)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.kernels.mxfp4.format import (PackedMxfp4, check_scale_range, container_shapes, dequant_jnp, dequant_np,
                                           repack_device, repack_np)
from tests.kernels.mxfp4._util import a_dequant_or_local, ckpt_bytes


@pytest.mark.parametrize("e,n,k,tk", [(3, 128, 512, 128), (3, 128, 512, 512), (2, 256, 1024, 256), (4, 128, 2048, 1024)])
def test_repack_np_dequant_matches_reference(e, n, k, tk):
    rng = np.random.default_rng(e * 1000 + k + tk)
    w, s = ckpt_bytes(rng, e, n, k)
    data, scale = repack_np(w, s, tk=tk)
    assert data.dtype == np.int32 and scale.dtype == np.int32
    assert (data.shape, scale.shape) == container_shapes(e, k, n, tk)
    ref = a_dequant_or_local(w, s).transpose(0, 2, 1)                     # [E, K, N]
    assert np.array_equal(dequant_np(data, scale, tk=tk), ref)
    dj = np.asarray(dequant_jnp(jnp.asarray(data), jnp.asarray(scale), tk=tk))
    assert dj.dtype == jnp.bfloat16
    assert np.array_equal(dj.astype(np.float32), ref)


@pytest.mark.parametrize("chunk", [1, 3, 4, 8])
@pytest.mark.parametrize("tk", [128, 512])
def test_repack_device_bitwise_equals_numpy(chunk, tk):
    rng = np.random.default_rng(chunk + tk)
    w, s = ckpt_bytes(rng, 8, 128, 512)
    d_np, s_np = repack_np(w, s, tk=tk)
    fn = jax.jit(lambda a, b: repack_device(a, b, tk=tk, expert_chunk=chunk))
    d_dev, s_dev = fn(jnp.asarray(w), jnp.asarray(s))
    assert np.array_equal(np.asarray(d_dev), d_np)
    assert np.array_equal(np.asarray(s_dev), s_np)


def test_scale_edges_2_and_252():
    rng = np.random.default_rng(7)
    w, s = ckpt_bytes(rng, 2, 128, 256, scale_lo=2, scale_hi=252)
    data, scale = repack_np(w, s, tk=128)
    ref = a_dequant_or_local(w, s).transpose(0, 2, 1)
    assert np.array_equal(dequant_np(data, scale, tk=128), ref)
    assert np.array_equal(np.asarray(dequant_jnp(jnp.asarray(data), jnp.asarray(scale), tk=128)).astype(np.float32),
                          ref)
    d2, s2 = repack_device(jnp.asarray(w), jnp.asarray(s), tk=128)
    assert np.array_equal(np.asarray(d2), data) and np.array_equal(np.asarray(s2), scale)


def test_int8_and_e8m0_views_accepted():
    rng = np.random.default_rng(3)
    w, s = ckpt_bytes(rng, 2, 128, 256)
    a = repack_np(w.view(np.int8), s, tk=256)
    b = repack_np(w, s, tk=256)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    c = repack_device(jnp.asarray(w.view(np.int8)), jnp.asarray(s), tk=256)
    assert all(np.array_equal(np.asarray(x), y) for x, y in zip(c, b))


def test_ksplit_slice_then_repack_equals_block_of_full():
    """down (K = I split over the feature axis): repacking a chip's K byte-column slice == its block of the full
    container (data word rows [f*I_f/8, ...), scale tiles [f*I_f/tk, ...))."""
    rng = np.random.default_rng(11)
    e, n, k, mf = 4, 256, 512, 4
    i_f = k // mf
    tk = min(512, i_f)
    w, s = ckpt_bytes(rng, e, n, k)
    d_full, s_full = repack_np(w, s, tk=tk)
    for f in range(mf):
        ws = w[:, :, f * i_f // 2:(f + 1) * i_f // 2]
        ss = s[:, :, f * i_f // 32:(f + 1) * i_f // 32]
        d, sc = repack_np(ws, ss, tk=tk)
        assert np.array_equal(d, d_full[:, f * i_f // 8:(f + 1) * i_f // 8])
        assert np.array_equal(sc, s_full[:, f * i_f // tk:(f + 1) * i_f // tk])
        dd, sd = repack_device(jnp.asarray(ws), jnp.asarray(ss), tk=tk, expert_chunk=2)
        assert np.array_equal(np.asarray(dd), d) and np.array_equal(np.asarray(sd), sc)


def test_nsplit_slice_then_repack_equals_block_of_full():
    """up (N = I split over the feature axis): a chip's expert rows/N slice repacks to its column block."""
    rng = np.random.default_rng(12)
    e, n, k, mf, me = 8, 512, 512, 4, 2
    w, s = ckpt_bytes(rng, e, n, k)
    d_full, s_full = repack_np(w, s, tk=512)
    nf, el = n // mf, e // me
    for ei in range(me):
        for f in range(mf):
            ex, cols = slice(ei * el, (ei + 1) * el), slice(f * nf, (f + 1) * nf)
            d, sc = repack_np(w[ex, cols], s[ex, cols], tk=512)
            assert np.array_equal(d, d_full[ex, :, cols])
            assert np.array_equal(sc, s_full[ex, :, :, cols])


def test_check_scale_range():
    assert check_scale_range(np.array([99, 126], np.uint8)) == (99, 126)
    assert check_scale_range(np.array([2, 252], np.uint8)) == (2, 252)
    for bad in ([1, 100], [100, 253], [255]):
        with pytest.raises(ValueError):
            check_scale_range(np.array(bad, np.uint8))
    rng = np.random.default_rng(0)
    w, s = ckpt_bytes(rng, 1, 128, 256)
    s[0, 0, 0] = 255
    with pytest.raises(ValueError):
        repack_np(w, s, tk=256)


def test_geometry_errors():
    rng = np.random.default_rng(0)
    w, s = ckpt_bytes(rng, 1, 128, 256)
    with pytest.raises(ValueError):
        repack_np(w, s, tk=192)              # not a multiple of 128
    with pytest.raises(ValueError):
        repack_np(w, s, tk=512)              # does not divide K
    with pytest.raises(ValueError):
        repack_np(w, s[:, :, :-1], tk=256)   # scale shape


def test_packed_pytree_roundtrip():
    rng = np.random.default_rng(0)
    w, s = ckpt_bytes(rng, 2, 128, 256)
    d, sc = repack_np(w, s, tk=256)
    p = PackedMxfp4(data=jnp.asarray(d), scale=jnp.asarray(sc), k=256, n=128, tk=256)
    leaves, tree = jax.tree_util.tree_flatten(p)
    assert len(leaves) == 2
    q = jax.tree_util.tree_unflatten(tree, leaves)
    assert (q.k, q.n, q.tk) == (256, 128, 256)
    r = jax.jit(lambda x: x)(p)
    assert np.array_equal(np.asarray(r.data), d)
