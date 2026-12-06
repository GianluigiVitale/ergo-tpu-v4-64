"""Audit 2026-12-03 #13 (DR#10): the compile-time CC0 census pins the LOWERED reduce-precision count of every
production program (PROGRAM_CENSUS "rounding" -> programs.rounding_spec / ROUNDING_PINS).

- the pins equal the measured per-layer-kind series of prefill / decode / score / check_replicas (TINY, mxfp8 on and
  off), and the TINY step row equals gates.ROUNDING_POINTS (one source of truth for the L1 gate);
- knobs that do not move rounding points keep the asserted pin (kv_take_fast, local_ring_k_lhs, mxfp8_impl cast,
  scatter combine, hier psum, moe_row_gather row / tile, router_onehot, and the old path (False) of sampler_one_sort /
  plan_slots_kernel / moe_row_gather, default ON since the glue-bundle GO, and of rope_roll, default ON since its
  rr1 + rr2 GO: no dot / conv, the pinned rows at the defaults are unchanged); knobs that do (route-weight rounding,
  fused epilogue, spec) and stub models are recorded, not asserted; the input qdq kernel (default ON, Pallas MoE) is a
  key field;
- the real model on the production Pallas kernels gets the pallas-tpu pin RECORD-ONLY (64 layers: total computed);
- a real compile records the census in the program info (asserted, lowered == expected);
- must-FAIL mutant: the MoE combine loses its per-expert bf16 rounding (moe.up -> plain f32 cast) -> the compile
  raises AdmissionError "rounding census failed"; `compile_census_skip: ["rounding"]` is the operator's hatch;
- the COMPILED count must stay >= the lowered one (the optimizer may duplicate a rounding, never drop one: PB
  compiler-xla-compile/007, XLA:TPU folding): asserted pin -> raises, record-only (pallas-tpu) -> alarm log.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.model.moe import input_kernel_on
from ergo_tpu.runtime import compile as cmp
from ergo_tpu.runtime import gates
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import make_mesh, tiny_config, tiny_dict

ROOT = Path(__file__).resolve().parents[2]


def _cfg(layers=4, kernels=None, **rt):
    return tiny_config(tiny_dict(layers), (8, 4), kernels=kernels, **rt)


@pytest.mark.parametrize("kind", pg.ROUNDING_KINDS)
@pytest.mark.parametrize("act", [True, False])
def test_pins_match_measured_series(kind, act):
    cfg = _cfg(mxfp8_act=act)
    r = pg.rounding_series(cfg, make_mesh(cfg), kind)
    assert r["ok"] is True and not r["inconsistent"], r
    if kind != "check_replicas":
        assert r["per_kind"] == gates.ROUNDING_POINTS[(act, "hlo")]


@pytest.mark.parametrize("over", [({"kv_take_fast": True}, {}), ({"local_ring_k_lhs": True}, {}),
                                  ({}, {"mxfp8_impl": "cast"}),
                                  ({}, {"moe_decode_combine": "scatter"}), ({}, {"chip_psum_impl": "hier_ob"}),
                                  # glue-bundle flags default ON since 2026-12-04: their old path (False) is the
                                  # non-production value of the neutral ones
                                  ({}, {"sampler_one_sort": False}), ({}, {"plan_slots_kernel": False}),
                                  # rope_roll default ON since 2026-12-04 (rr1 + rr2 GO): old path False
                                  ({}, {"rope_roll": False}), ({}, {"router_onehot": True}),
                                  ({"moe": "pallas", "attn_decode": "pallas", "attn_prefill": "pallas"},
                                   {"rope_roll": False, "router_onehot": True}),
                                  ({"moe": "pallas", "attn_decode": "pallas", "attn_prefill": "pallas"}, {}),
                                  ({"moe": "pallas"}, {"moe_row_gather": False}),
                                  ({"moe": "pallas", "row_gather_dma": "tile"}, {}),
                                  ({"moe": "pallas"}, {"sampler_one_sort": False, "plan_slots_kernel": False})])
def test_neutral_knobs_keep_the_asserted_pin(over):
    kern, rt = over
    cfg = _cfg(kernels=kern, **rt)
    spec = pg.rounding_spec(cfg, "decode")
    # the Pallas MoE puts the (default-on) fused epilogue in effect: 2 fewer lowered points per MoE layer, and the
    # (default-on since the glue-bundle GO) up-GEMM input qdq kernel: 1 fewer (ROUNDING_PINS key fields 5 and 6)
    pal = str(cfg.runtime.kernels.moe) == "pallas"
    moe_d = (2 if pal and cfg.runtime.mxfp8_fused_epilogue else 0) + (1 if input_kernel_on(cfg) else 0)
    assert input_kernel_on(cfg) is pal and pg.rounding_key(cfg, "decode")[4:] == (pal, pal)
    assert spec["assert"] and spec["expected"] == 7 + 18 + 18 + 16 - 3 * moe_d
    from ergo_tpu.runtime.hlo_checks import count_lowered_rounding
    assert count_lowered_rounding(pg.lowered_program_text(cfg, make_mesh(cfg), "decode")) == spec["expected"]


def test_off_production_knobs_and_stub_are_recorded_only():
    # mxfp8_fused_epilogue is a ROUNDING_PINS key field (default ON), not an off knob
    assert pg.rounding_spec(_cfg(mxfp8_fused_epilogue=False), "decode")["assert"]
    for rt in ({"round_route_weights_bf16": True}, {"embed_pert_seed": 3}):
        s = pg.rounding_spec(_cfg(**rt), "decode")
        assert not s["assert"] and s["expected"] is None and "off production" in s["why"], s
    s = pg.rounding_spec(_cfg(), None)
    assert not s["assert"] and s["expected"] is None
    assert pg.program_census(pg.PROGRAM_CENSUS, ("rounding",))[0].get("rounding") is None
    assert pg.PROGRAM_CENSUS["rounding"] == "pinned" and "rounding" in pg.CENSUS_CHECKS


def test_real_model_pallas_tpu_pin_is_asserted():
    sys.path.insert(0, str(ROOT / "scripts" / "tpu"))
    import lower_real as LR
    cfg = LR.real_cfg(None)
    assert pg.rounding_signature(cfg) == "pallas-tpu" and cfg.num_layers == 64
    s = pg.rounding_spec(cfg, "decode")
    kinds = [pg._layer_kind(cfg.model, i) for i in range(64)]
    # production: fused epilogue on (measured -2 / MoE layer) and, since the glue-bundle GO, the up-GEMM input qdq
    # kernel on (measured -1 / MoE layer: test_mxfp8_input_kernel.py::test_real_dims_pins_and_tpu_lowering)
    assert cfg.runtime.mxfp8_fused_epilogue and input_kernel_on(cfg)
    assert pg.rounding_key(cfg, "decode")[4:] == (True, True)
    d = 2 + 1
    want = 7 + (22 - d) * kinds.count("moe/local") + (20 - d) * kinds.count("moe/global-NoPE")
    assert kinds[0] == "dense/local" and s["expected"] == want and s["assert"], s   # pod-confirmed kvt-20261203-202921
    assert pg.rounding_spec(cfg, "check_replicas")["expected"] == (
        5 + (20 - d) * kinds.count("moe/local") + (19 - d) * kinds.count("moe/global-NoPE"))


def _compile_decode(cfg, b=1):
    mesh = make_mesh(cfg)
    progs = pg.build_programs(cfg, mesh, np.zeros(cfg.model.vocab_size, bool), admit=False)
    w, st = pg.abstract_weights_state(cfg, mesh)
    return progs.decode[b].compile(w, st, pg.abstract_decode_input(cfg, mesh, b))


def test_compile_records_and_asserts_the_pin(monkeypatch):
    seen = {}
    real = cmp._lowered_rounding

    def spy(name, spec, lowered_text, text):
        seen[name] = real(name, spec, lowered_text, text)
        return seen[name]
    monkeypatch.setattr(cmp, "_lowered_rounding", spy)
    _compile_decode(_cfg(layers=2))
    r = seen["decode_b1"]
    assert r["asserted"] and r["lowered"] == r["expected"] == 7 + 18 and r["match"] and r["compiled"] >= 1, r
    assert r["compiled_ok"] and r["compiled"] >= r["lowered"], r


@pytest.mark.parametrize("asserted", [True, False])
def test_compiled_drop_of_a_rounding_is_caught(monkeypatch, asserted):
    """must-FAIL: the optimizer elides a rounding (compiled reduce-precision < lowered; DR#10 / PB 007's XLA:TPU
    failure, which the lowered pin alone cannot see). Asserted pin: raises. Record-only: alarm log, compiled_ok False."""
    from ergo_tpu.runtime import hlo_checks
    logged = []
    monkeypatch.setattr(cmp.observe, "log", lambda ev, **kw: logged.append((ev, kw)))
    lowered = "stablehlo.reduce_precision\n" * 3
    spec = {"key": ("decode", "x"), "expected": 3, "assert": asserted, "why": "t"}
    line = "%rp.1 = f32[4]{0} reduce-precision(f32[4]{0} %p), exponent_bits=8, mantissa_bits=7\n"
    ok_text = line * 4
    assert cmp._lowered_rounding("d", spec, lowered, ok_text)["compiled_ok"] and not logged
    drop = line * 2                                                     # 2 compiled < 3 lowered
    assert hlo_checks.count_ops(drop, ("reduce-precision",))["reduce-precision"] == 2
    if asserted:
        with pytest.raises(hlo_checks.HloAdmissionError, match="compiled reduce-precision ops < 3 lowered"):
            cmp._lowered_rounding("d", spec, lowered, drop)
    else:
        r = cmp._lowered_rounding("d", spec, lowered, drop)
        assert r["compiled_ok"] is False and r["match"] and logged[0][0] == "rounding_census_compiled_drop"


def test_mutant_lost_rounding_point_fails_compile(monkeypatch):
    """must-FAIL: the MoE combine's per-expert `up` loses its reduce_precision (DR#10's failure mode)."""
    from ergo_tpu.model import moe
    from ergo_tpu.model.layers import F32
    monkeypatch.setattr(moe, "up", lambda x: x.astype(F32))
    with pytest.raises(cmp.AdmissionError, match="rounding census failed"):
        _compile_decode(_cfg(layers=2))
    skip = _cfg(layers=2, compile_census_skip=("rounding",))
    _compile_decode(skip)                                          # the operator's narrow hatch
