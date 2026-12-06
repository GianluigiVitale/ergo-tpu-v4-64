"""Group C: `mxfp4_group_matmul` (Pallas, interpret mode) vs the XLA fallback and the dequant reference (DESIGN §5.1,
§5.3). On CPU the kernel and the XLA twin share the accumulation structure, so equality is BITWISE."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.config import KernelConfig
from ergo_tpu.kernels.mxfp4.api import routed_projection
from ergo_tpu.kernels.mxfp4.format import PackedMxfp4, dequant_np, repack_np
from ergo_tpu.kernels.mxfp4.kernel import mxfp4_group_matmul
from ergo_tpu.kernels.mxfp4.panels import GroupMeta, pack_rows, plan_panels, plan_slots, unpack_rows
from ergo_tpu.kernels.mxfp4.xla import mxfp4_group_matmul_xla
from tests.kernels.mxfp4._util import bits, ckpt_bytes


def _container(e, k, n, tk, seed=0):
    rng = np.random.default_rng(seed)
    w, s = ckpt_bytes(rng, e, n, k, scale_lo=118, scale_hi=130)   # O(1) weights: random dots stay well scaled
    d, sc = repack_np(w, s, tk=tk)
    return jnp.asarray(d), jnp.asarray(sc), dequant_np(d, sc, tk=tk)


def _meta(expert, ng):
    return GroupMeta(expert=jnp.asarray(expert, jnp.int32), num_groups=jnp.int32(ng))


def _run_both(lhs, d, sc, meta, *, m, tk, tn, out_dtype, shared_lhs=False, grid_order="n_first", epilogue="none"):
    a = mxfp4_group_matmul(lhs, d, sc, meta, m=m, tk=tk, tn=tn, out_dtype=out_dtype, shared_lhs=shared_lhs,
                           grid_order=grid_order, epilogue=epilogue, interpret=True)
    b = mxfp4_group_matmul_xla(lhs, d, sc, meta, tk=tk, out_dtype=out_dtype, shared_lhs=shared_lhs,
                               epilogue=epilogue)
    return np.asarray(a), np.asarray(b)


# (E_loc, K, N, tk, tn): TINY up (K 512, N 128), TINY K-split down (K 128, tk 128), multi K-tile, mid shape
SHAPES = [(4, 512, 128, 512, 128), (4, 128, 512, 128, 128), (3, 1024, 256, 256, 128), (4, 2048, 1024, 1024, 512)]


@pytest.mark.parametrize("grid_order", ["n_first", "group_first"])
@pytest.mark.parametrize("shared_lhs", [False, True])
@pytest.mark.parametrize("shape", SHAPES[:3])
def test_identity_exact(shape, shared_lhs, grid_order):
    """One-hot lhs rows: output == dequantized weight rows exactly (bf16 out)."""
    e, k, n, tk, tn = shape
    d, sc, deq = _container(e, k, n, tk, seed=k + n)
    m, groups = k, [2, 0, 3 % e]
    if shared_lhs:
        lhs = jnp.eye(k, dtype=jnp.bfloat16)
        perms = [np.arange(k)] * len(groups)
    else:
        perms = [np.random.default_rng(i).permutation(k) for i in range(len(groups))]
        lhs = jnp.asarray(np.stack([np.eye(k, dtype=np.float32)[p] for p in perms]), jnp.bfloat16)
    out = mxfp4_group_matmul(lhs, d, sc, _meta(groups, len(groups)), m=m, tk=tk, tn=tn, out_dtype=jnp.bfloat16,
                             shared_lhs=shared_lhs, grid_order=grid_order, interpret=True)
    out = np.asarray(out.astype(jnp.float32))
    for g, ex in enumerate(groups):
        assert np.array_equal(out[g], deq[ex][perms[g]])


@pytest.mark.parametrize("grid_order", ["n_first", "group_first"])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("shape", SHAPES)
def test_kernel_equals_xla_bitwise(shape, out_dtype, grid_order):
    e, k, n, tk, tn = shape
    d, sc, deq = _container(e, k, n, tk, seed=k * 3 + n)
    m, g_cap = 8, 4
    rng = np.random.default_rng(k + n)
    lhs = jnp.asarray(rng.standard_normal((g_cap, m, k)), jnp.bfloat16)
    expert, ng = [e - 1, 0, 1 % e, 2 % e], 3
    a, b = _run_both(lhs, d, sc, _meta(expert, ng), m=m, tk=tk, tn=tn, out_dtype=out_dtype, grid_order=grid_order)
    assert a.shape == (g_cap, m, n) and a.dtype == jnp.dtype(out_dtype)
    assert np.array_equal(bits(a), bits(b))
    assert np.all(a[ng:].astype(np.float32) == 0)
    ref = np.einsum("gmk,gkn->gmn", np.asarray(lhs.astype(jnp.float32))[:ng], deq[expert[:ng]])
    err = np.abs(a[:ng].astype(np.float32) - ref).max() / np.abs(ref).max()
    assert err < (1e-2 if out_dtype == jnp.bfloat16 else 1e-5)


@pytest.mark.parametrize("shape", [SHAPES[0], SHAPES[2]])
def test_shared_lhs_equals_broadcast(shape):
    e, k, n, tk, tn = shape
    d, sc, _ = _container(e, k, n, tk, seed=5)
    m, g_cap = 16, 3
    x = jnp.asarray(np.random.default_rng(1).standard_normal((m, k)), jnp.bfloat16)
    meta = _meta([1, 2, 0], 3)
    a, b = _run_both(x, d, sc, meta, m=m, tk=tk, tn=tn, out_dtype=jnp.float32, shared_lhs=True)
    c, _ = _run_both(jnp.broadcast_to(x, (g_cap, m, k)), d, sc, meta, m=m, tk=tk, tn=tn, out_dtype=jnp.float32)
    assert np.array_equal(bits(a), bits(b)) and np.array_equal(bits(a), bits(c))


@pytest.mark.parametrize("grid_order", ["n_first", "group_first"])
def test_zero_groups_returns_zeros(grid_order):
    e, k, n, tk, tn = SHAPES[2]
    d, sc, _ = _container(e, k, n, tk)
    lhs = jnp.ones((4, 8, k), jnp.bfloat16)
    for out_dtype in (jnp.float32, jnp.bfloat16):
        a, b = _run_both(lhs, d, sc, _meta([1, 2, 0, 1], 0), m=8, tk=tk, tn=tn, out_dtype=out_dtype,
                         grid_order=grid_order)
        assert np.all(a.astype(np.float32) == 0) and np.all(b.astype(np.float32) == 0)


def test_out_of_range_ids_clipped_and_num_groups_clamped():
    e, k, n, tk, tn = SHAPES[0]
    d, sc, deq = _container(e, k, n, tk, seed=9)
    lhs = jnp.asarray(np.random.default_rng(2).standard_normal((3, 8, k)), jnp.bfloat16)
    a, b = _run_both(lhs, d, sc, _meta([-3, 99, 1], 7), m=8, tk=tk, tn=tn, out_dtype=jnp.float32)
    c, _ = _run_both(lhs, d, sc, _meta([0, e - 1, 1], 3), m=8, tk=tk, tn=tn, out_dtype=jnp.float32)
    assert np.array_equal(bits(a), bits(b)) and np.array_equal(bits(a), bits(c))


@pytest.mark.parametrize("grid_order", ["n_first", "group_first"])
def test_relu2_epilogue(grid_order):
    e, k, n, tk, tn = SHAPES[2]
    d, sc, _ = _container(e, k, n, tk, seed=4)
    lhs = jnp.asarray(np.random.default_rng(3).standard_normal((8, k)), jnp.bfloat16)
    meta = _meta([2, 0, 1], 2)
    a, b = _run_both(lhs, d, sc, meta, m=8, tk=tk, tn=tn, out_dtype=jnp.bfloat16, shared_lhs=True,
                     grid_order=grid_order, epilogue="relu2")
    u, _ = _run_both(lhs, d, sc, meta, m=8, tk=tk, tn=tn, out_dtype=jnp.bfloat16, shared_lhs=True)
    uf = u.astype(np.float32)
    want = (np.maximum(uf, 0) ** 2).astype(jnp.bfloat16)                 # bf16(relu(f32 bf16(acc))^2)
    assert np.array_equal(bits(a), bits(b)) and np.array_equal(bits(a), bits(want))
    with pytest.raises(ValueError):
        mxfp4_group_matmul(lhs, d, sc, meta, m=8, tk=tk, tn=tn, out_dtype=jnp.float32, shared_lhs=True,
                           epilogue="relu2", interpret=True)


def test_geometry_validation():
    e, k, n, tk, tn = SHAPES[0]
    d, sc, _ = _container(e, k, n, tk)
    meta = _meta([0], 1)
    lhs = jnp.zeros((1, 8, k), jnp.bfloat16)
    for kw in (dict(m=8, tk=tk, tn=96), dict(m=8, tk=256, tn=tn), dict(m=6, tk=tk, tn=tn)):
        with pytest.raises(ValueError):
            mxfp4_group_matmul(lhs, d, sc, meta, out_dtype=jnp.float32, interpret=True, **kw)
    with pytest.raises(ValueError):
        mxfp4_group_matmul(lhs.astype(jnp.float32), d, sc, meta, m=8, tk=tk, tn=tn, out_dtype=jnp.float32,
                           interpret=True)


# ----------------------------------------------------------------------------------------------------------------------
# routed_projection end to end: decode slots and prefill panels, both backends
# ----------------------------------------------------------------------------------------------------------------------
_KC = KernelConfig(mxfp4_pack_tk=512, moe_tn=128, allow_untested_tiles=True, interpret=True)


def _packed(e, k, n, tk, seed):
    d, sc, deq = _container(e, k, n, tk, seed=seed)
    return PackedMxfp4(data=d, scale=sc, k=k, n=n, tk=tk), deq


@pytest.mark.parametrize("backend", ["pallas", "xla"])
def test_decode_slots_flow(backend):
    """up (shared xq) -> relu2 -> down per slot; selection after the kernel, vs a numpy per-route model."""
    cfg = dataclasses.replace(_KC, moe=backend)
    e_loc, h, i_f, t, k_top = 4, 512, 128, 3, 4
    tp = 8
    up, deq_up = _packed(e_loc, h, i_f, 512, 21)
    down, deq_dn = _packed(e_loc, i_f, h, 128, 22)
    rng = np.random.default_rng(5)
    le = np.stack([rng.permutation(8)[:k_top] % e_loc for _ in range(t)]).astype(np.int32)
    owned = (rng.random((t, k_top)) < 0.6) & (np.stack([rng.permutation(8)[:k_top] for _ in range(t)]) < 4)
    xq = np.zeros((tp, h), np.float32)
    xq[:t] = rng.standard_normal((t, h))
    xq = jnp.asarray(xq, jnp.bfloat16)

    @jax.jit
    def run(xq, le, owned):
        sl = plan_slots(le, owned, num_local_experts=e_loc)
        u = routed_projection(xq, up, sl.meta, cfg=cfg, shared_lhs=True)                  # [S, Tp, I_f] bf16
        act = jnp.square(jnp.maximum(u.astype(jnp.float32), 0)).astype(jnp.bfloat16)
        act2 = routed_projection(xq, up, sl.meta, cfg=cfg, shared_lhs=True, epilogue="relu2")
        yp = routed_projection(act, down, sl.meta, cfg=cfg, out_dtype=jnp.float32)        # [S, Tp, H] f32
        rows = yp[sl.route_slot, jnp.arange(t)[:, None]]                                 # [T, K_top, H]
        return jnp.where(sl.owned[..., None], rows, 0), act, act2

    y, act, act2 = run(xq, jnp.asarray(le), jnp.asarray(owned))
    assert np.array_equal(bits(act), bits(act2))
    y = np.asarray(y)
    xf = np.asarray(xq.astype(jnp.float32))
    for ti in range(t):
        for j in range(k_top):
            if not owned[ti, j]:
                assert np.all(y[ti, j] == 0)
                continue
            u = (xf[ti] @ deq_up[le[ti, j]]).astype(jnp.bfloat16).astype(np.float32)
            a = (np.maximum(u, 0) ** 2).astype(jnp.bfloat16).astype(np.float32)
            ref = a @ deq_dn[le[ti, j]]
            assert np.abs(y[ti, j] - ref).max() <= 2e-2 * np.abs(ref).max() + 1e-6


def test_decode_backends_bitwise():
    e_loc, h, i_f = 4, 512, 128
    up, _ = _packed(e_loc, h, i_f, 512, 31)
    xq = jnp.asarray(np.random.default_rng(0).standard_normal((8, h)), jnp.bfloat16)
    meta = _meta([1, 3, 0, 0], 2)
    outs = [np.asarray(routed_projection(xq, up, meta, cfg=dataclasses.replace(_KC, moe=b), shared_lhs=True))
            for b in ("pallas", "xla")]
    assert np.array_equal(bits(outs[0]), bits(outs[1]))


@pytest.mark.parametrize("backend", ["pallas", "xla"])
def test_prefill_panels_flow(backend):
    cfg = dataclasses.replace(_KC, moe=backend)
    e_loc, h, i_f, pm, rc, ntok = 4, 512, 128, 8, 40, 10
    up, deq_up = _packed(e_loc, h, i_f, 512, 41)
    rng = np.random.default_rng(6)
    le = rng.integers(0, e_loc, rc).astype(np.int32)
    owned = rng.random(rc) < 0.5
    tok = (np.arange(rc) // 4).astype(np.int32)
    xq = jnp.asarray(rng.standard_normal((ntok, h)), jnp.bfloat16)

    @jax.jit
    def run(xq, le, owned, tok):
        pan = plan_panels(le, owned, pm=pm, num_local_experts=e_loc)
        out = routed_projection(pack_rows(xq, tok, pan, pm=pm), up, pan.meta, cfg=cfg, out_dtype=jnp.float32)
        return unpack_rows(out, pan)

    y = np.asarray(run(xq, jnp.asarray(le), jnp.asarray(owned), jnp.asarray(tok)))
    xf = np.asarray(xq.astype(jnp.float32))
    for r in range(rc):
        if owned[r]:
            ref = xf[tok[r]] @ deq_up[le[r]]
            assert np.abs(y[r] - ref).max() <= 1e-5 * np.abs(ref).max()
        else:
            assert np.all(y[r] == 0)


def test_production_tile_rules_enforced():
    up, _ = _packed(4, 512, 128, 512, 1)
    meta = _meta([0], 1)
    with pytest.raises(ValueError):          # tn 128 is not a production tile
        routed_projection(jnp.zeros((1, 8, 512), jnp.bfloat16), up, meta,
                          cfg=dataclasses.replace(_KC, allow_untested_tiles=False))


def test_single_parallel_extent_only_warns():
    """(4,8) up N_loc = 512 with tn = 512: one TensorCore idle -> warning from the tile rules, not an error (DESIGN
    §5.1). The shape has no gated TILES entry, so routed_projection needs allow_untested_tiles for it."""
    from ergo_tpu.kernels.mxfp4.configs import check_tiles
    with pytest.warns(UserWarning, match="TensorCore"):
        check_tiles(8, 8192, 512, 1024, 512, megacore="warn")
    up, deq = _packed(2, 512, 512, 512, 2)
    x = jnp.asarray(np.random.default_rng(0).standard_normal((8, 512)), jnp.bfloat16)
    with pytest.raises(ValueError, match="TILES"):
        routed_projection(x, up, _meta([1], 1), cfg=KernelConfig(mxfp4_pack_tk=512, moe_tn=512, interpret=True),
                          shared_lhs=True, out_dtype=jnp.float32)
    cfg = KernelConfig(mxfp4_pack_tk=512, moe_tn=512, interpret=True, allow_untested_tiles=True)
    out = routed_projection(x, up, _meta([1], 1), cfg=cfg, shared_lhs=True, out_dtype=jnp.float32)
    ref = np.asarray(x.astype(jnp.float32)) @ deq[1]
    assert np.abs(np.asarray(out[0]) - ref).max() <= 1e-5 * np.abs(ref).max()


def _abstract_packed(e, k, n, tk):
    sds = jax.ShapeDtypeStruct
    return PackedMxfp4(data=sds((e, k // 8, n), jnp.int32), scale=sds((e, k // tk, tk // 128, n), jnp.int32),
                       k=k, n=n, tk=tk)


def _abstract_call(m, k, n, tk, cfg, out_dtype=jnp.bfloat16):
    sds = jax.ShapeDtypeStruct
    w = _abstract_packed(2, k, n, tk)
    meta = GroupMeta(expert=sds((4,), jnp.int32), num_groups=sds((), jnp.int32))
    return jax.eval_shape(lambda x, w, meta: routed_projection(x, w, meta, cfg=cfg, out_dtype=out_dtype),
                          sds((4, m, k), jnp.bfloat16), w, meta)


def test_runtime_enforces_gated_tiles_table():
    """Review fix: without allow_untested_tiles, routed_projection only runs (m, K_loc, N_loc) shapes that have a gated
    TILES entry, and takes tn / grid order from that entry (not the global cfg.moe_tn)."""
    from ergo_tpu.kernels.mxfp4 import configs as C
    prod = KernelConfig(interpret=True)
    out = _abstract_call(16, 8192, 1024, 1024, prod)                          # (8,4) up, decode b=16: gated
    assert out.shape == (4, 16, 1024)
    for m in (24, 48):                                                         # decode bucket 24 / moe_prefill_pm 48
        with pytest.raises(ValueError, match="TILES"):
            _abstract_call(m, 8192, 1024, 1024, prod)
    with pytest.raises(ValueError, match="tk"):                               # container tk differs from the table
        _abstract_call(16, 8192, 1024, 512, prod)
    # tn / grid come from the table: a global moe_tn of 1024 (not gated for this shape) does not reach the kernel
    seen = {}
    real = C.check_tiles

    def spy(m, k, n, tk, tn, grid_order="n_first", **kw):
        seen.update(tn=tn, grid=grid_order)
        return real(m, k, n, tk, tn, grid_order, **kw)
    import ergo_tpu.kernels.mxfp4.api as api
    old = api.check_tiles
    api.check_tiles = spy
    try:
        _abstract_call(8, 1024, 8192, 1024, dataclasses.replace(prod, moe_tn=1024, mxfp4_grid="group_first"),
                       out_dtype=jnp.float32)
    finally:
        api.check_tiles = old
    assert (seen["tn"], seen["grid"]) == C.TILES[(8, 1024, 8192)][1:]


def test_required_tile_keys_cover_config():
    """Every MXFP4 shape the default real config produces has a gated entry; extra buckets / pm are reported."""
    from ergo_tpu.config import Config, ModelConfig, RuntimeConfig
    from ergo_tpu.kernels.mxfp4.configs import missing_tiles, required_tile_keys
    cfg = Config(ModelConfig(), RuntimeConfig())
    keys = required_tile_keys(cfg)
    assert (8, 8192, 1024) in keys and (16, 1024, 8192) in keys and (32, 8192, 1024) in keys
    assert missing_tiles(cfg) == []
    bad = Config(ModelConfig(), RuntimeConfig(decode_lane_buckets=(1, 24),
                                              kernels=KernelConfig(moe_prefill_pm=48)))
    assert {k[0] for k in missing_tiles(bad)} == {24, 48}


def test_zero_inactive_false_drops_memset_keeps_active_groups():
    """Review fix: zero_inactive=False has no aliased zero buffer; active groups are bitwise the same as the default,
    which still returns exact zeros for inactive groups (its zero buffer lives in HBM, memory_space=pl.ANY)."""
    e, k, n, tk, tn, m, g_cap = 3, 512, 256, 512, 128, 8, 5
    d, sc, _ = _container(e, k, n, tk, seed=3)
    lhs = jnp.asarray(np.random.default_rng(1).standard_normal((g_cap, m, k)), jnp.bfloat16)
    meta = _meta([2, 0, 1, 0, 0], 3)
    kw = dict(m=m, tk=tk, tn=tn, out_dtype=jnp.float32, interpret=True)
    a = np.asarray(mxfp4_group_matmul(lhs, d, sc, meta, **kw))
    b = np.asarray(mxfp4_group_matmul(lhs, d, sc, meta, zero_inactive=False, **kw))
    assert np.array_equal(a[:3], b[:3])
    assert np.all(a[3:] == 0)
    from ergo_tpu.kernels.mxfp4.kernel import lower_for_tpu
    kw["interpret"] = False
    txt = {z: lower_for_tpu(lambda *x, z=z: mxfp4_group_matmul(*x, zero_inactive=z, **kw), lhs, d, sc, meta)
           for z in (True, False)}
    assert "output_operand_aliases" in txt[True] and "output_operand_aliases" not in txt[False]
    import re
    memset = re.compile(r"stablehlo\.broadcast_in_dim .*-> tensor<5x8x256xf32>")
    assert memset.search(txt[True]) and not memset.search(txt[False])                # the G_cap x m x N zero buffer


def test_inside_shard_map_8x4():
    """Container sharded as DESIGN §2.3 (up: P(EXPERT, None, FEATURE)); each chip runs routed_projection on its local
    block (decode slots of its own experts); gathered result == numpy."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devs = np.array(jax.devices()[:32]).reshape(8, 4)
    mesh = Mesh(devs, ("expert", "feature"))
    e, h, i, tk, k_top = 32, 512, 512, 512, 4
    up, deq = _packed(e, h, i, tk, 51)
    up = jax.device_put(up, PackedMxfp4(data=NamedSharding(mesh, P("expert", None, "feature")),
                                        scale=NamedSharding(mesh, P("expert", None, None, "feature")),
                                        k=h, n=i, tk=tk))
    experts = np.array([[1, 9, 17, 30]], np.int32)                               # one token, top-4
    xq = jnp.asarray(np.random.default_rng(0).standard_normal((8, h)), jnp.bfloat16)
    cfgs = {b: dataclasses.replace(_KC, moe=b) for b in ("pallas", "xla")}

    def body(w, x, ex, backend):
        e_loc = w.data.shape[0]
        row = jax.lax.axis_index("expert")
        local = ex - row * e_loc
        owned = (ex // e_loc) == row
        sl = plan_slots(local, owned, num_local_experts=e_loc)
        out = routed_projection(x, w, sl.meta, cfg=cfgs[backend], shared_lhs=True, out_dtype=jnp.float32)
        rows = out[sl.route_slot[0], 0]                                          # [K_top, I_f] (token 0)
        return jnp.where(owned[0][:, None], rows, 0)[None, None]

    outs = {}
    for backend in ("pallas", "xla"):
        f = jax.jit(jax.shard_map(lambda w, x, ex: body(w, x, ex, backend), mesh=mesh,
                                  in_specs=(PackedMxfp4(data=P("expert", None, "feature"),
                                                        scale=P("expert", None, None, "feature"), k=h, n=i, tk=tk),
                                            P(), P()),
                                  out_specs=P("expert", "feature"), check_vma=False))
        outs[backend] = np.asarray(f(up, xq, jnp.asarray(experts)))           # [8, 4, K_top, I_f]
    assert np.array_equal(bits(outs["pallas"]), bits(outs["xla"]))
    got = outs["pallas"].sum(axis=0)                                            # owner row only is nonzero
    got = np.concatenate([got[f] for f in range(4)], axis=-1)                   # [K_top, I]
    xf = np.asarray(xq.astype(jnp.float32))[0]
    for j, ex in enumerate(experts[0]):
        ref = xf @ deq[ex]
        assert np.abs(got[j] - ref).max() <= 1e-5 * np.abs(ref).max()
