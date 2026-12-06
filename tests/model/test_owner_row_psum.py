"""Review finding (track hot-expert-rep, placement.py:271): with replicas a route's owner row depends on the OTHER live
lanes of the step, so batch invariance needs the C2 route_psum all-reduce to sum one row's feature partials in the
same association for every row. CPU XLA does (all impls); a TPU "flat" all-reduce leaves the order to the
implementation. gates.owner_row_psum (scripts/tpu/owner_row_psum.py, weight-free) checks it on the target.

Here: (1) the precondition is real: the same lane's slots change with the batch composition; (2) the gate PASSes on
every chip_psum_impl on CPU with a control that fails; (3) it FAILs on an emulated ring all-reduce whose per-chunk
start chip sits inside a row (a legal flat all-reduce order), i.e. it has power for exactly this hazard."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from ergo_tpu import placement as xplace
from ergo_tpu.config import CHIP, CHIP_PSUM_IMPLS, Config, ModelConfig, RuntimeConfig, SpecConfig
from ergo_tpu.model import moe as M
from ergo_tpu.runtime import gates as G
from tests.model.helpers import tiny_config
from tests.model.test_expert_placement import _moe_layers, perm_slots
from tests.model.test_expert_replicas import rep_plan, write2

SHAPES = [(1, 3, 128), (5, 3, 128)]


def _cfg(impl="flat", mesh=(8, 4)):
    return Config(model=ModelConfig(), runtime=RuntimeConfig(chip_psum_impl=impl, mesh_shape=mesh))


def _ring_psum(x):
    """Emulated ring all-reduce over all chips (chip = expert-major): element chunk c is accumulated starting at chip
    (c + 1) mod C, so a chunk whose start chip lies inside a row re-associates that row's partials."""
    g = lax.all_gather(x, CHIP, axis=0)
    c = g.shape[0]
    flat = g.reshape(c, -1)
    n = flat.shape[1]
    pad = (-n) % c
    flat = jnp.pad(flat, ((0, 0), (0, pad)))
    ch = flat.reshape(c, c, -1)                                      # [chip, chunk, m]
    ar = jnp.arange(c)
    acc = jnp.zeros(ch.shape[1:], x.dtype)
    for i in range(c):
        acc = acc + ch[(ar + 1 + i) % c, ar]
    return acc.reshape(-1)[:n].reshape(x.shape)


def test_lane_slots_depend_on_batch_composition(tmp_path, tiny4):
    """The hazard's precondition: lane 0's routes (identical inputs) go to different rows when other lanes are live."""
    cfgd, _ = tiny4
    E, rows, epr, K = 32, 8, 4, cfgd["num_experts_per_tok"]
    layer = _moe_layers(cfgd)[0]
    slots = perm_slots(E, rows, [layer], seed=5)
    reps = rep_plan(slots, E, rows, 8, seed=6)
    cfg = tiny_config(cfgd, expert_placement=write2(tmp_path, "c", slots, reps, E, epr, (8, 4), "parallel"))
    spr = xplace.get(cfg).slots_per_row(layer)
    fn = jax.jit(lambda i, lv: M.decode_slots(cfg, i, lv, layer))
    rng = np.random.default_rng(11)
    hot = np.array(list(reps[layer]))
    changed = 0
    for _ in range(40):
        lane0 = rng.choice(hot, 1).tolist()
        lane0 += rng.choice(np.setdiff1d(np.arange(E), lane0), K - 1, replace=False).tolist()
        idx = np.stack([lane0] + [rng.choice(E, K, replace=False) for _ in range(15)]).astype(np.int32)
        alone = np.zeros(16, bool)
        alone[0] = True
        a = np.asarray(fn(jnp.asarray(idx), jnp.asarray(alone)))[0] // spr
        b = np.asarray(fn(jnp.asarray(idx), jnp.ones(16, bool)))[0] // spr
        changed += int(not np.array_equal(a, b))
    assert changed > 0, "lane 0's owner rows never changed with the batch composition (the hazard is vacuous)"


def test_owner_row_shapes_production_and_spec():
    assert G.owner_row_shapes(_cfg()) == [(1, 9, 8192), (16, 9, 8192)]
    spec = Config(model=ModelConfig(), runtime=RuntimeConfig(), spec=SpecConfig(enabled=True, k=4))
    assert G.owner_row_shapes(spec) == [(1, 9, 8192), (5, 9, 8192), (16, 9, 8192), (80, 9, 8192)]


@pytest.mark.parametrize("impl", CHIP_PSUM_IMPLS)
def test_gate_passes_on_cpu_every_impl(impl):
    cfg = _cfg(impl)
    r = G.owner_row_psum(None, mesh=G.standalone_mesh((8, 4)), cfg=cfg, shapes=SHAPES)
    assert r["status"] == "PASS", r
    assert r["chip_psum_impl"] == impl and r["n_compared"] == r["n_expected"] == 2 * 7
    assert all(c["mismatched_elements"] == 0 for c in r["cases"])
    assert r["control"]["ok"] is False and r["control"]["mismatched_elements"] > 0, r["control"]


def test_gate_fails_on_position_dependent_flat_order():
    """Must-FAIL: a legal flat all-reduce order that depends on chip position (ring, per-chunk start) breaks it."""
    r = G.owner_row_psum(None, mesh=G.standalone_mesh((8, 4)), cfg=_cfg(), shapes=SHAPES, psum=_ring_psum)
    assert r["status"] == "FAIL" and r["emulated_psum"], r
    assert sum(c["mismatched_elements"] for c in r["cases"]) > 0


def test_gate_vacuous_without_feature_axis():
    """MF == 1: nothing to re-associate; the control cannot fail -> INVALID, never a PASS."""
    r = G.owner_row_psum(None, mesh=G.standalone_mesh((32, 1)), cfg=_cfg(mesh=(32, 1)), shapes=SHAPES[:1])
    assert r["status"] == "INVALID" and any("control" in x for x in r["invalid_reasons"]), r


def test_script_is_weight_free_and_registered():
    from ergo_tpu.cli import NO_WEIGHTS_MODES
    from ergo_tpu.runtime.worker import load_gate
    mod = load_gate("owner_row_psum")
    assert callable(mod.run_gate) and mod.NEEDS_WEIGHTS is False
    assert "gate:owner_row_psum" in NO_WEIGHTS_MODES
