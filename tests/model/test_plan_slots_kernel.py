"""Track sampler-slots lever 6: runtime.plan_slots_kernel (decode MoE slot metadata as one Pallas SMEM kernel).
MoE sublayer outputs BITWISE equal flag on vs off: identity layout and a placement with hot-expert replica slots
(E_loc = epr + X), decode b = 1/5/8/16, dead lanes, route_psum and scatter combines, XLA and Pallas MoE backends
(prefill does not use plan_slots: unchanged). Program level (prefill + decode b1/b5/b16, spec_decode, score /
check_replicas text): tests/runtime/test_sampler_one_sort.py::test_programs_bitwise_prefill_decode_spec.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ergo_tpu import placement as xplace
from tests.model.helpers import build_weights, make_mesh, tiny_config as _tiny_config
from tests.model.test_expert_placement import _bits, _moe_layers, _xf, perm_slots
from tests.model.test_expert_replicas import _hot_reps, _moe_out, write2


def tiny_config(*a, **kw):
    """TINY config with runtime.plan_slots_kernel OFF unless given: the reference arm of every flag-on vs flag-off
    comparison here is the old path (the flag is default ON since the 2026-12-04 glue-bundle GO)."""
    kw.setdefault("plan_slots_kernel", False)
    return _tiny_config(*a, **kw)


def _on(cfg):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, plan_slots_kernel=True))


@pytest.mark.parametrize("backend,replicas", [("xla", False), ("xla", True), ("pallas", True)])
def test_moe_sublayer_bitwise(backend, replicas, tiny4, tmp_path):
    cfgd, state = tiny4
    mesh_shape = (8, 4)
    E, rows = cfgd["num_experts"], mesh_shape[0]
    kern = {"moe": backend}
    cfg0 = tiny_config(cfgd, mesh_shape, kernels=kern)
    mesh = make_mesh(cfg0)
    layers = _moe_layers(cfgd)[:2]
    if replicas:
        w0 = build_weights(cfg0, mesh, state)
        slots = perm_slots(E, rows, layers, seed=11)
        xf_of = lambda x: _xf(cfg0, 100 + x)                                 # noqa: E731
        reps = _hot_reps(cfg0, w0, layers, slots, E, rows, xf_of, rows + 1)  # X = 2 on one row
        cfg = tiny_config(cfgd, mesh_shape, kernels=kern,
                          expert_placement=write2(tmp_path, "r", slots, reps, E, E // rows, mesh_shape, "parallel"))
        assert xplace.get(cfg).slots_per_row(layers[0]) > E // rows
    else:
        cfg = cfg0
    w = build_weights(cfg, mesh, state)
    for layer in layers:
        xf = _xf(cfg0, 100 + layer)
        ref = _moe_out(cfg, mesh, w, layer, xf)
        got = _moe_out(_on(cfg), mesh, w, layer, xf)
        assert len(ref) == len(got)
        for k in range(len(ref)):
            np.testing.assert_array_equal(_bits(got[k]), _bits(ref[k]), err_msg=f"layer {layer} out {k}")


def test_mutant_wrong_slot_metadata_differs(tiny4, monkeypatch):
    """must-FAIL: a kernel that drops the last used expert (num_groups - 1) changes the MoE output."""
    from ergo_tpu.kernels.mxfp4 import slots_pallas as SP
    from ergo_tpu.model import moe as M
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, (8, 4), kernels={"moe": "xla"})
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    layer = _moe_layers(cfgd)[0]
    xf = _xf(cfg, 100 + layer)
    ref = _moe_out(cfg, mesh, w, layer, xf)
    real = SP.plan_slots_pallas

    def bad(*a, **kw):
        s = real(*a, **kw)
        meta = dataclasses.replace(s.meta, num_groups=s.meta.num_groups - 1)
        return dataclasses.replace(s, meta=meta)

    monkeypatch.setattr(M, "plan_slots_pallas", bad)
    got = _moe_out(_on(cfg), mesh, w, layer, xf)
    assert any(not np.array_equal(_bits(g), _bits(r)) for g, r in zip(got[1:], ref[1:]))


def _cap(cfg, n):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, plan_slots_kernel_max_routes=n))


@pytest.mark.parametrize("rows,k_top,on", [
    (1, 8, True), (16, 8, True),            # plain decode b1 / b16 at real K 8: n = 8 / 128
    (5, 8, True),                           # spec verify b1, spec.k 4: n = 40
    (80, 8, False), (144, 8, False),        # spec verify b16, spec.k 4 / 8: n = 640 / 1152 -> XLA plan_slots
])
def test_route_cap_real_geometries(rows, k_top, on, tiny4):
    """review fix: the serial scalar kernel only runs up to plan_slots_kernel_max_routes (default 128) routes."""
    from ergo_tpu.model.moe import use_slots_kernel
    cfg = _on(tiny_config(tiny4[0], (8, 4), kernels={"moe": "xla"}))
    assert cfg.runtime.plan_slots_kernel_max_routes == 128
    assert use_slots_kernel(cfg, rows * k_top) is on
    off = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, plan_slots_kernel=False))
    assert use_slots_kernel(off, rows * k_top) is False


def test_route_cap_falls_back_bitwise(tiny4, monkeypatch):
    """moe_decode calls the kernel only for b * K_top <= cap (tiny K 4, cap 20: b 1 and 5 kernel, b 8 and 16 XLA) and
    the MoE output stays bitwise equal to the flag-off path on both sides of the cap."""
    from ergo_tpu.kernels.mxfp4 import slots_pallas as SP
    from ergo_tpu.model import moe as M
    cfgd, state = tiny4
    cfg = tiny_config(cfgd, (8, 4), kernels={"moe": "xla"})
    K = cfg.model.num_experts_per_tok
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    layer = _moe_layers(cfgd)[0]
    xf = _xf(cfg, 100 + layer)
    ref = _moe_out(cfg, mesh, w, layer, xf)
    seen, real = [], SP.plan_slots_pallas

    def spy(local, owned, **kw):
        seen.append(local.shape[0] * local.shape[1])
        return real(local, owned, **kw)

    monkeypatch.setattr(M, "plan_slots_pallas", spy)
    got = _moe_out(_cap(_on(cfg), 5 * K), mesh, w, layer, xf)
    assert seen and sorted(set(seen)) == [K, 5 * K], seen
    for k in range(len(ref)):
        np.testing.assert_array_equal(_bits(got[k]), _bits(ref[k]), err_msg=f"out {k}")
