"""Track sampler-slots lever 6: plan_slots_pallas (one SMEM scalar kernel, interpret mode on CPU) is BITWISE equal to
the XLA panels.plan_slots on random routings (distinct top-k per token, as the router gives, and arbitrary repeats),
with placement replica slots (E_loc = experts_per_row + X, configs/placement/rs1r8.json style), all-unowned,
all-one-expert, every expert used, owned out-of-range ids (clipped), and the real decode dims (b 1 / 16, K 8,
E_loc 32 + replicas). Mosaic lowering at the real dims: tests/kernels/mxfp4/test_slots_pallas.py::test_mosaic_lowers.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.kernels.mxfp4.panels import plan_slots
from ergo_tpu.kernels.mxfp4.slots_pallas import plan_slots_pallas


def _both(le, owned, e_loc):
    ref = jax.jit(lambda a, b: plan_slots(a, b, num_local_experts=e_loc))(jnp.asarray(le), jnp.asarray(owned))
    got = jax.jit(lambda a, b: plan_slots_pallas(a, b, num_local_experts=e_loc, interpret=True))(
        jnp.asarray(le), jnp.asarray(owned))
    return jax.tree.map(np.asarray, ref), jax.tree.map(np.asarray, got)


def _assert_bitwise(ref, got):
    la, lb = jax.tree.leaves(ref), jax.tree.leaves(got)
    assert len(la) == len(lb)
    for a, b in zip(la, lb):
        assert a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b), (a, b)


def _routing(rng, t, k_top, e_loc, p_owned, distinct=True):
    if distinct and k_top <= e_loc:
        le = np.stack([rng.choice(e_loc, k_top, replace=False) for _ in range(t)])
    else:
        le = rng.integers(0, e_loc, (t, k_top))
    return le.astype(np.int32), rng.random((t, k_top)) < p_owned


# (t, k_top, e_loc): tiny (K 4, E_loc 4/8), real decode b1 / b16 (K 8, E_loc 32), placement replica slots (32 + X)
GEOMS = [(1, 4, 4), (8, 4, 8), (1, 8, 32), (16, 8, 32), (5, 8, 33), (16, 8, 34), (16, 8, 40), (3, 2, 64), (2, 8, 4),
         (80, 8, 32), (144, 8, 40)]   # spec verify rows b16 x (spec.k + 1), k 4 / 8 (above the default route cap)


@pytest.mark.parametrize("t,k_top,e_loc", GEOMS)
@pytest.mark.parametrize("p_owned", [0.0, 0.15, 0.5, 1.0])
def test_random_routings_bitwise(t, k_top, e_loc, p_owned):
    rng = np.random.default_rng(t * 1000 + k_top * 10 + e_loc + int(p_owned * 7))
    for distinct in (True, False):
        for _ in range(3):
            le, owned = _routing(rng, t, k_top, e_loc, p_owned, distinct)
            _assert_bitwise(*_both(le, owned, e_loc))


def test_edge_cases_bitwise():
    t, k, e_loc = 16, 8, 34
    rng = np.random.default_rng(1)
    cases = [
        (np.zeros((t, k), np.int32), np.ones((t, k), bool)),                       # one expert for every route
        (np.full((t, k), e_loc - 1, np.int32), np.ones((t, k), bool)),            # the last (replica) slot only
        (np.arange(t * k, dtype=np.int32).reshape(t, k) % e_loc, np.ones((t, k), bool)),   # every expert used
        (rng.integers(-5, e_loc + 5, (t, k)).astype(np.int32), rng.random((t, k)) < 0.6),  # out of range: clipped
        (rng.integers(0, e_loc, (t, k)).astype(np.int32), np.zeros((t, k), bool)),         # nothing owned
    ]
    for le, owned in cases:
        ref, got = _both(le, owned, e_loc)
        _assert_bitwise(ref, got)
    # all experts used and cap == E_loc: the scan fills every slot
    le = np.arange(64, dtype=np.int32).reshape(8, 8) % 32
    ref, got = _both(le, np.ones((8, 8), bool), 32)
    _assert_bitwise(ref, got)
    assert int(got.meta.num_groups) == 32 and list(got.meta.expert) == list(range(32))


def test_placement_rs1r8_slots_per_row():
    """E_loc of every layer of configs/placement/rs1r8.json (replica slots included), random owned routings."""
    from pathlib import Path
    from ergo_tpu.placement import load_placement
    pl_ = load_placement(Path(__file__).resolve().parents[3] / "configs/placement/rs1r8.json")
    sprs = sorted({pl_.experts_per_row + int(x) for x in pl_.extra.values()} | {pl_.experts_per_row})
    assert max(sprs) > pl_.experts_per_row            # the file has replica slots
    rng = np.random.default_rng(8)
    for spr in sprs:
        for t in (1, 16):
            for p in (0.125, 0.5):
                le, owned = _routing(rng, t, 8, spr, p, distinct=True)
                _assert_bitwise(*_both(le, owned, spr))


@pytest.mark.parametrize("t,e_loc", [(1, 32), (16, 32), (16, 33), (16, 40), (80, 32), (80, 40), (144, 32), (144, 40)])
def test_mosaic_lowers(t, e_loc):
    """The kernel lowers under Mosaic (TPU platform, from the CPU host) at the real decode dims, and at the spec verify
    rows (b16 x (spec.k + 1) = 80 / 144), which moe_decode only reaches if plan_slots_kernel_max_routes is raised."""
    le = jax.ShapeDtypeStruct((t, 8), jnp.int32)
    ow = jax.ShapeDtypeStruct((t, 8), jnp.bool_)
    f = jax.jit(lambda a, b: plan_slots_pallas(a, b, num_local_experts=e_loc, interpret=False))
    txt = f.trace(le, ow).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in txt
