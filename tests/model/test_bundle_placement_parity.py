"""Glue bundle vs the old path under the PRODUCTION expert placement (rs1), CPU (track bundle-rs1, 2026-12-04).

TPU: the bundle (mxfp8_input_kernel, moe_row_gather, plan_slots_kernel, sampler_one_sort) was bitwise vs the old path
at decode b1 and b16 with the identity placement (glue3np) and at b1 under rs1, but NOT at b16 plain decode under rs1
(svp-20261204-061009). This pins the CPU side of that question at the production routing geometry (E = 256 experts,
K_top = 8, mesh (8, 4) -> E_loc = 32, b16 -> 128 routes = plan_slots_kernel_max_routes, slot cap 32) with rs1's own
slot permutations of layers 1-3, the Pallas MoE in interpret mode:
- every placement-dependent quantity the bundle touches is an integer (physical slot, ownership, local id, slot plan,
  route slot) and is identical on both paths;
- moe_decode (route_psum, the production combine) is bitwise equal, bundle vs old path, at b = 1 / 5 / 16, with all
  rows live and with a partly dead batch.
So the TPU divergence is not a program-semantics difference reachable on CPU (notes/spec-path-parity-handover.md "Bundle vs rs1").
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.kernels.mxfp4 import panels as mx_panels
from ergo_tpu.kernels.mxfp4.slots_pallas import plan_slots_pallas
from ergo_tpu.model import moe as M
from ergo_tpu.model.weights import local_view, weight_specs
from tests.model.helpers import build_weights, make_mesh, tiny_config, tiny_dict
from tests.model.test_expert_placement import _bits, write

OFF = {"mxfp8_input_kernel": False, "moe_row_gather": False, "sampler_one_sort": False, "plan_slots_kernel": False}
LAYERS = (1, 2, 3)
BS = (1, 5, 16)
E, KT = 256, 8


@pytest.fixture(scope="module")
def tiny256(tmp_path_factory, repo_root):
    from ergo_tpu.reference.naive import load_state
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    d = tmp_path_factory.mktemp("tiny256")
    make_checkpoint(d / "ck", dict(tiny_dict(4), num_experts=E, num_experts_per_tok=KT), 2561)
    cfgd, state = load_state(d / "ck")
    rs1 = json.loads((repo_root / "configs" / "placement" / "rs1.json").read_text(encoding="utf-8"))
    slots = {x: np.asarray(rs1["layers"][str(x)]["slot_expert"]) for x in LAYERS}
    return cfgd, state, write(d, "rs1_l123", slots, E, E // 8, (8, 4))


def _moe(cfg, mesh, w, layer, xf):
    fw, spec = w.layers[layer].ffn, weight_specs(cfg).layers[layer].ffn

    def body(fw, xf):
        fw = local_view(fw)
        outs = [M.moe_decode(cfg, fw, xf[:b], jnp.ones((b,), bool), "route_psum", layer=layer) for b in BS]
        outs.append(M.moe_decode(cfg, fw, xf, jnp.arange(16) % 3 != 1, "route_psum", layer=layer))
        return outs

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=[P()] * (len(BS) + 1),
                              check_vma=False))
    return [np.asarray(o.astype(jnp.float32)) for o in f(fw, xf)]


@pytest.fixture(scope="module")
def built(tiny256):
    cfgd, state, place = tiny256
    kern = {"moe": "pallas"}
    on = tiny_config(cfgd, kernels=kern, expert_placement=place)
    off = tiny_config(cfgd, kernels=kern, expert_placement=place, **OFF)
    mesh = make_mesh(on)
    return cfgd, on, off, mesh, build_weights(on, mesh, state), build_weights(off, mesh, state)


def test_bundle_equals_old_path_under_rs1_at_b16(built):
    cfgd, on, off, mesh, w_on, w_off = built
    assert all(getattr(on.runtime, k) for k in OFF) and M.input_kernel_on(on) and M._row_gather_on(on)
    assert M.use_slots_kernel(on, 16 * KT) and on.experts_per_row == 32
    rng = np.random.default_rng(7)
    for layer in LAYERS:
        xf = jnp.asarray(rng.standard_normal((16, cfgd["hidden_size"])).astype(np.float32), jnp.bfloat16)
        a, b = _moe(on, mesh, w_on, layer, xf), _moe(off, mesh, w_off, layer, xf)
        for i, (x, y) in enumerate(zip(a, b)):
            np.testing.assert_array_equal(_bits(x), _bits(y), err_msg=f"layer {layer} case {i}")


def test_mutant_bundle_only_slot_fault_fails_at_b16(built, monkeypatch):
    """Must-FAIL (mutant power of the comparison above): plan_slots_pallas (bundle path only) drops the ownership of the
    last token row's routes -> the b16 output differs from the old path."""
    cfgd, on, off, mesh, w_on, w_off = built
    orig = M.plan_slots_pallas

    def ps(local, owned, **kw):
        return orig(local, owned.at[-1].set(False), **kw)

    monkeypatch.setattr(M, "plan_slots_pallas", ps)
    xf = jnp.asarray(np.random.default_rng(8).standard_normal((16, cfgd["hidden_size"])).astype(np.float32),
                     jnp.bfloat16)
    a, b = _moe(on, mesh, w_on, 1, xf), _moe(off, mesh, w_off, 1, xf)
    i16 = BS.index(16)
    assert np.any(_bits(a[i16]) != _bits(b[i16]))


def test_slot_plan_integers_equal_under_rs1(tiny256):
    """plan_slots_pallas == the XLA plan_slots on the rs1 slots of b16 routings (owned / local per expert row)."""
    cfgd, _, place = tiny256
    cfg = tiny_config(cfgd, kernels={"moe": "pallas"}, expert_placement=place)
    from ergo_tpu import placement as xplace
    rng = np.random.default_rng(3)
    for layer in LAYERS:
        phys = np.asarray(xplace.phys_of_expert(cfg, layer))
        for _ in range(8):
            idx = np.stack([rng.choice(E, KT, replace=False) for _ in range(16)]).astype(np.int32)
            pidx = phys[idx]
            for row in range(8):
                owned = jnp.asarray(pidx // 32 == row)
                local = jnp.asarray(np.clip(pidx - row * 32, 0, 31).astype(np.int32))
                x = mx_panels.plan_slots(local, owned, num_local_experts=32)
                y = plan_slots_pallas(local, owned, num_local_experts=32, interpret=True)
                for u, v in ((x.meta.expert, y.meta.expert), (x.meta.num_groups, y.meta.num_groups),
                             (x.route_slot, y.route_slot)):
                    np.testing.assert_array_equal(np.asarray(u), np.asarray(v))
