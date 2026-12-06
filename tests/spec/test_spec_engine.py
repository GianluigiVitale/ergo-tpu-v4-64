"""SPEC-DECODE §4 / §7: the engine's spec mode (TINY target + TINY draft on 32 fake CPU devices, real programs).

- test_engine_switches_spec_ordinary: 1 -> 2 -> 1 live lanes = spec_decode -> decode[b] -> spec_decode; both
  requests pass the G-S1 check (== solo non-spec greedy up to a near tie, every token scored, BAD = 0).
- auto-off: a break-even above any reachable L puts the lane in back-off for `backoff_calls` ordinary calls, then
  spec is probed again; the acceptance-collapse alarm fires on the (random-weight) TINY draft.
- the per-call self-check fails closed on inconsistent outputs (mutants), sampling lanes never take spec (S2).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ergo_tpu.runtime import observe
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H


@pytest.fixture(scope="module")
def E(tmp_path_factory):
    cfg = H.make_cfg()
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("eng_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("eng_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    return dict(cfg=cfg, mesh=mesh, w=w, special=special, progs=progs)


def _ids(n, off):
    return H.prompt(n, off=off, step=(off % 11) + 3)


def _engine(E, cfg=None, **kw):
    cfg = cfg or E["cfg"]
    progs = E["progs"] if cfg is E["cfg"] else pg.build_programs(cfg, E["mesh"], E["special"], admit=False)
    return Engine(cfg, progs, E["w"], None, mesh=E["mesh"], pipelined=False, metrics=observe.Metrics(), **kw)


def _collect(h):
    toks, last = [], None
    while not h._q.empty():
        ev = h._q.get()
        toks.extend(ev.token_ids)
        last = ev
    return toks, last


def _run_until_done(eng, handles, max_steps=400):
    for _ in range(max_steps):
        if all(h.done.is_set() for h in handles):
            return
        eng.step()
    raise AssertionError("engine did not finish")


def _reason(name):
    return {"stop": 1, "length": 2}[name]


def test_engine_switches_spec_ordinary(E):
    cfg, mesh = E["cfg"], E["mesh"]
    eng = _engine(E)
    a_ids, b_ids = _ids(41, 20), _ids(30, 20)
    ha = eng.submit(GenerationRequest("a", tuple(a_ids), 128, temperature=0.0))
    for _ in range(3):
        eng.step()
    assert list(eng.op_log) == [("spec_decode", 1)] * 3
    hb = eng.submit(GenerationRequest("b", tuple(b_ids), 20, temperature=0.0))
    _run_until_done(eng, [ha, hb])
    ops = [op for op, _ in eng.op_log]
    first_dec = ops.index("decode")
    last_dec = len(ops) - 1 - ops[::-1].index("decode")
    assert set(ops[:first_dec]) == {"spec_decode"} and set(ops[first_dec:last_dec + 1]) == {"decode"}
    assert all(n == 2 for op, n in list(eng.op_log)[first_dec:last_dec + 1])
    assert ops[last_dec + 1:] and set(ops[last_dec + 1:]) == {"spec_decode"}          # 1 -> 2 -> 1
    assert eng.calls["spec_decode"] >= 4 and eng.calls["decode"] >= 1
    assert eng.metrics.get("ergo_spec_mode_switches_total", reason="lanes") == 1
    assert eng.metrics.get("ergo_spec_mode_switches_total", reason="spec_on") == 1
    for ids, h, max_new in ((a_ids, ha, 128), (b_ids, hb, 20)):
        toks, last = _collect(h)
        assert last.finished and last.error is None
        # the engine caps max_new at S_max - prompt length (Engine._prefill)
        ref, _ = H.run_request(E["progs"], cfg, mesh, E["w"], ids, max_new=min(max_new, cfg.runtime.max_seq - len(ids)),
                               spec=False)
        got = H.Result(toks, _reason(last.finish_reason))
        H.check_greedy(cfg, mesh, E["w"].target, E["special"], ids, ref, got, label=h.request.request_id)
    assert eng.metrics.get("ergo_spec_rounds_total") > 0
    assert eng.health()["ready"]


def test_engine_auto_off_backoff_and_collapse_alarm(E):
    sp = dataclasses.replace(E["cfg"].spec, break_even=((1 << 20, 10.0),), backoff_calls=2)
    cfg = dataclasses.replace(E["cfg"], spec=sp)
    cfg.validate(device_count=32)
    eng = _engine(E, cfg)
    h = eng.submit(GenerationRequest("a", tuple(_ids(41, 20)), 128, temperature=0.0))
    _run_until_done(eng, [h])
    ops = [op for op, _ in eng.op_log]
    # spec, then 2 ordinary calls of back-off, then the probe: S D D S D D ...
    assert ops[:4] == ["spec_decode", "decode", "decode", "spec_decode"], ops[:6]
    assert eng.metrics.get("ergo_spec_backoff_total") >= 2
    # no back-off table: the random-weight TINY draft accepts far below 0.5 drafts/round -> collapse alarm
    eng2 = _engine(E)
    h2 = eng2.submit(GenerationRequest("b", tuple(_ids(41, 20)), 128, temperature=0.0))
    _run_until_done(eng2, [h2])
    assert set(op for op, _ in eng2.op_log) == {"spec_decode"}
    assert eng2.metrics.get("ergo_spec_rounds_total") >= 64
    assert eng2.metrics.get("ergo_spec_acceptance_collapse_total") >= 1


def test_sampling_lanes_never_take_spec(E):
    eng = _engine(E)
    h = eng.submit(GenerationRequest("s", tuple(_ids(12, 20)), 12, temperature=0.7, top_p=0.9, seed=3))
    _run_until_done(eng, [h])
    assert {op for op, _ in eng.op_log} == {"decode"}
    # the debug op log is bounded (a serve process runs for days): the oldest entries drop
    from ergo_tpu.runtime import engine as engine_mod
    assert eng.op_log.maxlen == engine_mod.OP_LOG_MAX
    n0 = len(eng.op_log)
    for i in range(engine_mod.OP_LOG_MAX + 5):
        eng.op_log.append(("x", i))
    assert len(eng.op_log) == engine_mod.OP_LOG_MAX and eng.op_log[-1] == ("x", engine_mod.OP_LOG_MAX + 4) and n0 > 0


def test_spec_self_check_fails_closed(E):
    eng = _engine(E)
    K, B, n_out = 4, 4, 8 * 5
    toks = np.full((B, n_out), -1, np.int32)
    toks[0, :6] = [5, 6, 7, 8, 9, 10]
    counts = np.array([6, 0, 0, 0], np.int32)
    stats = np.zeros((B, K + 1), np.int32)
    stats[0, [4, 0]] = 1                               # tau 4 (5 tokens) + tau 0 (1 token) = 6
    assert eng._spec_check(toks, counts, stats, 2) is None
    bad = {
        "count > rounds*(K+1)": (toks, np.array([11, 0, 0, 0]), stats, 2),
        "-1 inside counts": (np.where(np.arange(n_out) == 3, -1, toks), counts, stats, 2),
        "id >= V": (np.where(np.arange(n_out) == 0, 512, toks), counts, stats, 2),
        "token past counts": (np.where(np.arange(n_out) == 7, 3, toks), counts, stats, 2),
        "stats > rounds": (toks, counts, stats, 1),
        "counts above stats bound": (toks, counts, stats * np.array([1, 0, 0, 0, 0], np.int32),
                                     2),
    }
    for name, args in bad.items():
        assert eng._spec_check(*args) is not None, name


def test_spec_stats_summary():
    s = observe.spec_stats_summary([3, 0, 1, 0, 2])          # K = 4: tau 0 x3, tau 2 x1, tau 4 x2
    assert s == {"rounds": 6, "drafted": 24, "accepted": 10, "L": 10 / 6 + 1.0, "emitted_hist": {1: 3, 3: 1, 5: 2},
                 "accept_by_position": [3, 3, 2, 2]}
    assert observe.spec_stats_summary([0, 0, 0])["L"] is None
