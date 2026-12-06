"""Group C: prefill panels and decode slots planners (DESIGN §2.4, §5.1)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.kernels.mxfp4.panels import pack_rows, panel_capacity, plan_panels, plan_slots, unpack_rows


def _check_panels(le: np.ndarray, owned: np.ndarray, pm: int, e_loc: int) -> None:
    rc = le.size
    pan = jax.jit(lambda a, b: plan_panels(a, b, pm=pm, num_local_experts=e_loc))(jnp.asarray(le), jnp.asarray(owned))
    cap = panel_capacity(rc, pm, e_loc)
    expert, ng = np.asarray(pan.meta.expert), int(pan.meta.num_groups)
    row_start, live = np.asarray(pan.row_start), np.asarray(pan.live)
    order, restore = np.asarray(pan.order), np.asarray(pan.restore)
    assert expert.shape == row_start.shape == live.shape == (cap,)
    assert order.shape == restore.shape == (rc,)
    # order: stable sort by (not owned, local expert, route id)
    key = [(0 if owned[r] else 1, int(le[r]) if owned[r] else 0, r) for r in range(rc)]
    assert list(order) == sorted(range(rc), key=lambda r: key[r])
    counts = np.bincount(le[owned], minlength=e_loc) if owned.any() else np.zeros(e_loc, int)
    want_panels = int(np.sum((counts + pm - 1) // pm))
    assert ng == want_panels <= cap
    assert np.all(live[ng:] == 0) and np.all(expert[ng:] == 0) and np.all(row_start[ng:] == 0)
    assert np.all((live[:ng] >= 1) & (live[:ng] <= pm))
    assert live.sum() == owned.sum()
    # every owned route restored exactly once, at a live row of a panel of its expert, holding that route
    flat_route = np.full(cap * pm, -1)
    for p in range(ng):
        for i in range(live[p]):
            flat_route[p * pm + i] = order[row_start[p] + i]
            assert le[order[row_start[p] + i]] == expert[p] and owned[order[row_start[p] + i]]
    rows = restore[owned]
    assert len(set(rows.tolist())) == rows.size
    for r in np.nonzero(owned)[0]:
        assert flat_route[restore[r]] == r
    assert np.all(restore[~owned] == 0)

    # pack / unpack round trip through an identity "kernel"
    t = max(1, rc // 3)
    src_row = np.arange(rc) % t
    src = jnp.asarray(np.random.default_rng(rc).standard_normal((t, 16)), jnp.bfloat16)
    packed = pack_rows(src, jnp.asarray(src_row, jnp.int32), pan, pm=pm)
    assert packed.shape == (cap, pm, 16)
    pk = np.asarray(packed.astype(jnp.float32))
    for p in range(cap):
        assert np.all(pk[p, live[p]:] == 0)
    back = np.asarray(unpack_rows(packed, pan).astype(jnp.float32))
    srcf = np.asarray(src.astype(jnp.float32))
    assert np.array_equal(back[owned], srcf[src_row[owned]])
    assert np.all(back[~owned] == 0)


@pytest.mark.parametrize("rc,pm,e_loc,p_owned", [
    (64, 8, 4, 0.5), (256, 32, 4, 0.3), (256, 8, 8, 1.0), (100, 32, 32, 0.7), (1, 32, 4, 1.0), (1, 8, 4, 0.0),
    (33, 32, 2, 1.0)])
def test_panels_random(rc, pm, e_loc, p_owned):
    rng = np.random.default_rng(rc * 7 + pm + e_loc)
    le = rng.integers(0, e_loc, rc).astype(np.int32)
    owned = rng.random(rc) < p_owned
    le_garbage = np.where(owned, le, rng.integers(-5, 50, rc)).astype(np.int32)   # unowned ids are arbitrary
    _check_panels(le_garbage, owned, pm, e_loc)


@pytest.mark.parametrize("pm", [8, 32])
def test_panels_all_unowned_and_one_expert(pm):
    rc, e_loc = 96, 4
    _check_panels(np.zeros(rc, np.int32), np.zeros(rc, bool), pm, e_loc)
    _check_panels(np.full(rc, 3, np.int32), np.ones(rc, bool), pm, e_loc)


def test_panel_capacity_bound_is_tight():
    # worst case: every expert gets ceil-straddling counts
    pm, e_loc = 8, 4
    counts = [9, 9, 9, 5]                     # 2+2+2+1 = 7 panels; bound ceil(32/8)+3 = 7
    le = np.repeat(np.arange(e_loc), counts).astype(np.int32)
    assert panel_capacity(le.size, pm, e_loc) == 7
    _check_panels(le, np.ones(le.size, bool), pm, e_loc)
    assert panel_capacity(1, 32, 32) == 1 and panel_capacity(2048, 32, 32) == 95


@pytest.mark.parametrize("t,k_top,e_loc,p_owned", [(1, 8, 32, 0.5), (4, 4, 4, 0.5), (16, 8, 32, 0.3),
                                                  (16, 8, 4, 1.0), (2, 4, 32, 0.0), (8, 4, 4, 1.0)])
def test_slots(t, k_top, e_loc, p_owned):
    rng = np.random.default_rng(t * 100 + k_top + e_loc)
    # top-k experts are distinct per token
    le = np.stack([rng.choice(e_loc * 2, k_top, replace=False) % e_loc for _ in range(t)]).astype(np.int32)
    owned = rng.random((t, k_top)) < p_owned
    sl = jax.jit(lambda a, b: plan_slots(a, b, num_local_experts=e_loc))(jnp.asarray(le), jnp.asarray(owned))
    cap = min(e_loc, t * k_top)
    expert, ng = np.asarray(sl.meta.expert), int(sl.meta.num_groups)
    want = sorted(set(le[owned].tolist()))
    assert expert.shape == (cap,)
    assert ng == len(want) and list(expert[:ng]) == want and np.all(expert[ng:] == 0)
    rs = np.asarray(sl.route_slot)
    assert rs.shape == (t, k_top)
    assert np.all(expert[rs[owned]] == le[owned])
    assert np.all(rs[~owned] == 0)
    assert np.array_equal(np.asarray(sl.owned), owned)


def test_slots_jaxpr_has_no_sort_or_gather():
    le = jnp.zeros((16, 8), jnp.int32)
    ow = jnp.ones((16, 8), bool)
    txt = str(jax.make_jaxpr(lambda a, b: plan_slots(a, b, num_local_experts=32))(le, ow))
    assert "sort" not in txt and "gather" not in txt and "searchsorted" not in txt
