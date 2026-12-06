"""KV cache layout + lane-indexed writes (group D, DESIGN §2.4) vs a NumPy model."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P

from ergo_tpu.cache import kv as K
from ergo_tpu.config import CHIP, EXPERT, FEATURE, Config
from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME


def tiny_cfg(**over) -> Config:
    rt = dict(TINY_RUNTIME)
    rt.update(over)
    return Config.load(TINY, **rt)


def plain_mesh(cfg) -> Mesh:
    devs = np.array(jax.devices()[: cfg.chips]).reshape(cfg.runtime.mesh_shape)
    return Mesh(devs, (EXPERT, FEATURE))


def test_shapes_specs_counts():
    cfg = tiny_cfg()
    m = cfg.model
    sh = K.kv_shapes(cfg)
    assert len(sh.local_k) == len(sh.local_v) == 6 and len(sh.global_k) == len(sh.global_v) == 2
    assert sh.local_k[0].shape == (32, 4, m.local_attention_window, m.head_dim)
    assert sh.global_k[0].shape == (32, 4, cfg.runtime.max_seq, m.head_dim)
    assert sh.local_k[0].dtype == jnp.bfloat16
    sp = K.kv_specs(cfg)
    assert all(s == P(CHIP, None, None, None) for s in jax.tree_util.tree_leaves(
        sp, is_leaf=lambda x: isinstance(x, P)))
    rep = cfg.hbm_report()
    assert K.kv_bytes_per_chip(cfg) == rep["kv_local"] + rep["kv_global"]
    # layer index helpers agree with the tuple lengths
    for i in range(cfg.num_layers):
        if m.is_local(i):
            assert m.local_index(i) < len(sh.local_k)
        else:
            assert m.global_index(i) < len(sh.global_k)
    cfg4 = tiny_cfg(num_layers_override=4)
    sh4 = K.kv_shapes(cfg4)
    assert len(sh4.local_k) == 3 and len(sh4.global_k) == 1


def test_real_model_kv_bytes():
    from ergo_tpu.config import ModelConfig, RuntimeConfig
    cfg = Config(model=ModelConfig(), runtime=RuntimeConfig())
    rep = cfg.hbm_report()
    assert K.kv_bytes_per_chip(cfg) == rep["kv_local"] + rep["kv_global"]
    assert abs(rep["kv_global"] - 4.295e9) < 0.01e9 and abs(rep["kv_local"] - 0.201e9) < 0.01e9


@pytest.mark.parametrize("mesh_shape", [(8, 4), (32, 1)])
def test_init_kv_sharded(mesh_shape):
    cfg = tiny_cfg(mesh_shape=mesh_shape)
    mesh = plain_mesh(cfg)
    kv = K.init_kv(cfg, mesh)
    for leaf in jax.tree_util.tree_leaves(kv):
        assert leaf.dtype == jnp.bfloat16
        assert leaf.sharding.spec == P(CHIP, None, None, None)
        shards = leaf.addressable_shards
        assert len(shards) == 32 and all(s.data.shape[0] == 1 for s in shards)
        assert not np.asarray(leaf, np.float32).any()


# --------------------------------------------------------------------------------------------------- decode writes

def _np(x):
    return np.asarray(x.astype(jnp.float32)) if hasattr(x, "astype") else np.asarray(x, np.float32)


def test_ring_and_global_write_decode():
    B, W, S, D = 4, 16, 128, 8
    rng = np.random.default_rng(0)
    ring0 = jnp.asarray(rng.standard_normal((B, W, D)), jnp.bfloat16)
    glob0 = jnp.asarray(rng.standard_normal((B, S, D)), jnp.bfloat16)
    lanes = np.array([2, 0, 3], np.int32)
    pos_cases = [np.array([0, W - 2, W - 1], np.int32), np.array([W, 3 * W + 7, S - 1], np.int32),
                 np.array([S, 5, 17], np.int32)]                       # pos S: global drop (no clamp)
    wr = jax.jit(K.ring_write_decode)
    wg = jax.jit(K.global_write_decode)
    for pos in pos_cases:
        for mask in (np.array([True, True, True]), np.array([True, False, True])):
            new = jnp.asarray(rng.standard_normal((3, D)), jnp.bfloat16)
            r = _np(wr(ring0, new, jnp.asarray(lanes), jnp.asarray(pos), jnp.asarray(mask)))
            g = _np(wg(glob0, new, jnp.asarray(lanes), jnp.asarray(pos), jnp.asarray(mask)))
            r_ref, g_ref = _np(ring0).copy(), _np(glob0).copy()
            for i in range(3):
                if mask[i]:
                    r_ref[lanes[i], pos[i] % W] = _np(new)[i]
                    if pos[i] < S:
                        g_ref[lanes[i], pos[i]] = _np(new)[i]
            np.testing.assert_array_equal(r, r_ref)
            np.testing.assert_array_equal(g, g_ref)


def test_ring_positions():
    W = 16
    for start in list(range(0, 3 * W + 5)) + [1000, 1000003]:
        got = np.asarray(K.ring_positions(jnp.int32(start), W))
        for s in range(W):
            cands = [p for p in range(max(0, start - W), start) if p % W == s]
            want = cands[-1] if cands else None
            if want is None:
                assert got[s] < 0, (start, s, got[s])
            else:
                assert got[s] == want, (start, s, got[s], want)


def test_ring_context_returns_lane_rows():
    B, W, D = 4, 16, 8
    ring = jnp.asarray(np.random.default_rng(1).standard_normal((B, W, D)), jnp.bfloat16)
    rows, pos = jax.jit(K.ring_context)(ring, jnp.int32(3), jnp.int32(37))
    np.testing.assert_array_equal(_np(rows), _np(ring)[3])
    np.testing.assert_array_equal(np.asarray(pos), np.asarray(K.ring_positions(37, W)))


# --------------------------------------------------------------------------------------------------- prefill writes

@pytest.mark.parametrize("cp", [8, 16, 32, 40])
def test_ring_write_prefill(cp):
    B, W, D = 4, 16, 8
    rng = np.random.default_rng(cp)
    ring0 = jnp.asarray(rng.standard_normal((B, W, D)), jnp.bfloat16)
    fn = jax.jit(K.ring_write_prefill)
    for start in (0, 3, W - 1, W, 2 * W + 5):
        for n_valid in sorted({0, 1, W - 1, W, W + 1, cp} & set(range(cp + 1))):
            chunk = jnp.asarray(rng.standard_normal((cp, D)), jnp.bfloat16)
            lane = 1
            got = _np(fn(ring0, jnp.int32(lane), chunk, jnp.int32(start), jnp.int32(n_valid)))
            want = _np(ring0).copy()
            for j in range(max(0, n_valid - W), n_valid):
                want[lane, (start + j) % W] = _np(chunk)[j]
            np.testing.assert_array_equal(got, want, err_msg=f"start={start} n_valid={n_valid}")


def test_global_write_prefill_drops_past_end():
    B, S, D, cp = 4, 128, 8, 32
    rng = np.random.default_rng(5)
    g0 = jnp.asarray(rng.standard_normal((B, S, D)), jnp.bfloat16)
    fn = jax.jit(K.global_write_prefill)
    for start in (0, 5, S - cp, S - 10):
        chunk = jnp.asarray(rng.standard_normal((cp, D)), jnp.bfloat16)
        got = _np(fn(g0, jnp.int32(2), chunk, jnp.int32(start)))
        want = _np(g0).copy()
        n = min(cp, S - start)
        want[2, start:start + n] = _np(chunk)[:n]
        np.testing.assert_array_equal(got, want, err_msg=f"start={start}")


# --------------------------------------------------------------------------------------------------- sharded

def test_per_chip_kv_head_under_shard_map():
    """Chip c's cache block holds kv head cfg.kv_head_of_chip(c) when B computes k from its local wqkv slice
    (emulated: every chip picks its head out of a replicated [Hkv, b, D] tensor by axis_index)."""
    cfg = tiny_cfg()
    mesh = plain_mesh(cfg)
    m = cfg.model
    kv = K.init_kv(cfg, mesh)
    D, Hkv, b = m.head_dim, m.num_key_value_heads, 2
    heads = jnp.asarray(np.random.default_rng(7).standard_normal((Hkv, b, D)), jnp.bfloat16)
    head_of_chip = jnp.asarray([cfg.kv_head_of_chip(c) for c in range(cfg.chips)], jnp.int32)
    lanes = jnp.asarray([3, 1], jnp.int32)
    pos = jnp.asarray([5, 40], jnp.int32)
    mask = jnp.asarray([True, True])

    def body(ring, glob, heads, head_of_chip):
        c = jax.lax.axis_index(CHIP)
        new = heads[head_of_chip[c]]
        ring = K.ring_write_decode(ring[0], new, lanes, pos, mask)[None]
        glob = K.global_write_decode(glob[0], new, lanes, pos, mask)[None]
        return ring, glob

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P(CHIP), P(CHIP), P(), P()),
                              out_specs=(P(CHIP), P(CHIP)), check_vma=False), donate_argnums=(0, 1))
    ring, glob = f(kv.local_k[0], kv.global_k[0], heads, head_of_chip)
    ring, glob = np.asarray(ring, np.float32), np.asarray(glob, np.float32)
    W = m.local_attention_window
    for c in range(cfg.chips):
        h = cfg.kv_head_of_chip(c)
        for i in range(b):
            np.testing.assert_array_equal(ring[c, int(lanes[i]), int(pos[i]) % W], np.asarray(heads, np.float32)[h, i])
            np.testing.assert_array_equal(glob[c, int(lanes[i]), int(pos[i])], np.asarray(heads, np.float32)[h, i])
    assert sorted({cfg.kv_head_of_chip(c) for c in range(cfg.chips)}) == list(range(Hkv))
