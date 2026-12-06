"""G-S6 speed gate (scripts/tpu/spec_speed.py) on CPU: TINY target + TINY DSpark draft, launch K = 4, 32 fake devices.

CPU numbers are not TPU evidence. These prove the gate runs end to end through gate:ladder exactly as the worker runs it
(startup set, lazily built K programs, interleaved arms, slope tails, setups, seal), that its numbers have the right
structure (L read two ways and equal, n_compared == n_expected, per-ctx verdict, break-even table), that a faithful
spec engine with oracle drafts PASSES the 1.2x bar while the real random TINY draft (L ~ 1) honestly FAILS it, and that
the must-FAIL mutants are caught: a "spec" arm that silently runs ordinary decode (with fabricated or honest
spec_stats), L / emitted tokens computed from the wrong spec_stats field, a spec engine that emits other tokens."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.config import STOP_IDS
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

ROOT = Path(__file__).resolve().parents[2]
P2 = H.prompt(40, off=3, step=5)


def _mod():
    name = "ergo_gate_spec_speed"
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "tpu" / "spec_speed.py")
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


S6 = _mod()


def _gate(name):
    from ergo_tpu.runtime.worker import load_gate
    return load_gate(name)


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    from ergo_tpu.runtime.engine import Executor
    cfg = H.make_cfg()
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("s6_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("s6_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)
    # the greedy sequence of P2 (ordinary decode to max_seq): the "32k" TINY prompt is its first 70 tokens, so the
    # oracle table (the true continuation) serves both buckets
    res, _ = H.run_request(progs, cfg, mesh, w, P2, max_new=cfg.runtime.max_seq - len(P2), spec=False)
    seq = list(P2) + res.tokens
    gate = {"speed_prompts": {"2k": [P2], "32k": [seq[:70]]}, "ks": [3, 4], "n_gen": {"2k": 24, "32k": 16},
            "reps": {"2k": 6, "32k": 3}, "reps_per_setup": {"2k": 2}, "rounds_per_call": 2,
            "slope_steps": [2, 8], "slope_rounds": [1, 2], "max_aa_spread": None, "max_rel_iqr": None,
            "max_loadavg": None, "warmups": 1}
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "gate": gate, "spec": {"enabled": True, "k": 4}}, receipt=None, mask=special,
               channel=None)
    return dict(ctx=ctx, cfg=cfg, mesh=mesh, w=w, special=special, seq=seq, progs=progs)


NOISE = "must-FAIL control did not fail"
TRIES = 3


def _cpu_noise_only(res) -> bool:
    """INVALID only because the A-vs-A pair differed by >= the ship bar: CPU wall-clock noise (shared host; on TPU the
    0.05 A/A bar and the loadavg check guard it). Such a run is re-run, never accepted."""
    r = res.get("invalid_reasons") or []
    return res.get("status") == "INVALID" and bool(r) and all(x.startswith(NOISE) for x in r)


def _cpu_timing_only(res) -> bool:
    """FAIL with no fail / invalid reasons: only the measured wall speedup missed the bar (shared CPU host under load,
    e.g. the full suite). Correctness checks (L, spec stream == ordinary stream, spec_stats) always give a reason."""
    return res.get("status") == "FAIL" and not res.get("fail_reasons") and not res.get("invalid_reasons")


def _caught(res, needle: str) -> bool:
    """A mutant is caught: its correctness reason is in fail_reasons and the status is FAIL, or INVALID only from
    A-vs-A CPU wall-clock noise (the status precedence puts INVALID first; the correctness reason still fires)."""
    hit = any(needle in f for f in res.get("fail_reasons") or [])
    return hit and (res.get("status") == "FAIL" or _cpu_noise_only(res))


def _run(S, tmp_path, **gate_kw):
    for i in range(TRIES):
        ctx = dict(S["ctx"], run=dict(S["ctx"]["run"], gate=dict(S["ctx"]["run"]["gate"], **gate_kw),
                                      paths={"run_dir": str(tmp_path / f"try{i}")}))
        res = S6.spec_speed(ctx)
        if not _cpu_noise_only(res):
            return res
    return res


def _oracle_refresh(S, monkeypatch, hold):
    """Keep the oracle table = the true greedy continuation (ordinary decode[1], own state) of whatever each lane was
    prefilled with: setups continue the text in a sliding window (no text timed twice), so the prompts change."""
    cfg, mesh = S["cfg"], S["mesh"]
    cache = {}
    orig = S6.Setup.prefill

    def cont(ids):
        key = tuple(int(t) for t in ids)
        if key not in cache:
            res, _ = H.run_request(S["progs"], cfg, mesh, S["w"], list(key), max_new=cfg.runtime.max_seq - len(key),
                                   spec=False)
            cache[key] = list(key) + res.tokens
        return cache[key]

    def prefill(self, *, next_prompt):
        ok = orig(self, next_prompt=next_prompt)
        seqs = dict(hold["seqs"])
        for arm in self.group["arms"]:
            for j, ln in enumerate(arm["lanes"]):
                seqs[ln] = cont(self.ids[arm["name"]][j])
        hold["seqs"] = seqs
        hold["arg"] = H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, seqs))
        return ok
    monkeypatch.setattr(S6.Setup, "prefill", prefill)


def _oracle_programs(S, monkeypatch, *, mutate=None):
    """spec_program -> spec_decode[1] with the test draft hook in table mode = the true greedy continuation on every
    lane (oracle drafts, tau = K unless a near tie flips); `mutate(cfg_k, prog, call, ctx, hold)` returns a
    replacement call (hold["arg"] = the current oracle hook argument)."""
    cfg, mesh = S["cfg"], S["mesh"]
    seqs = {ln: S["seq"] for ln in range(cfg.runtime.batch_lanes)}
    hold = {"seqs": seqs, "arg": H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, seqs))}
    _oracle_refresh(S, monkeypatch, hold)
    cache = {}

    def fake(ctx, K, b=1):
        if K not in cache:
            cfg_k = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k=int(K)))
            prog = pg.build_programs(cfg_k, mesh, S["special"], admit=False, spec_draft_hook=H.table_hook).spec_decode[b]
            ex = ctx["executor"]
            call = (lambda st, inp, p=prog: p(ex.weights, st, inp, hold["arg"]))
            if mutate is not None:
                call = mutate(cfg_k, prog, call, ctx, hold)
            cache[K] = {"cfg": cfg_k, "prog": prog, "startup": False, "compile_s": 0.0, "call": call}
        return cache[K]
    monkeypatch.setattr(S6, "spec_program", fake)


# ------------------------------------------------------------------------------------------------ static
def test_pure_helpers():
    assert S6.emitted_from_hist([2, 0, 3]) == 2 * 1 + 3 * 3                       # tau 0 x2, tau 2 x3
    assert S6.first_divergence([1, 2, 3], [1, 2, 4, 5]) == 2 and S6.first_divergence([1, 2], [1, 2, 3]) is None
    v = {"by_ctx": {"2k": {"ctx_len": 2100, "break_even_L_wall": 1.8, "status": "PASS"},
                    "32k": {"ctx_len": 30720, "break_even_L_wall": 2.4, "status": "PASS"}}}
    assert S6.break_even_table(v, 32768) == [[30720, 1.8], [32768, 2.4]]
    v["by_ctx"]["32k"]["status"] = "INVALID"
    assert S6.break_even_table(v, 32768) == [[32768, 1.8]]
    # same-text rule: cover = first unexcused divergence / overlap
    assert S6.agree_fraction([1, 2, 3, 4], [1, 9, 3, 4, 5]) == 0.75
    assert S6.agreement_cover(None, None, 40, 0.1) == {"first_unexcused": None, "cover": 1.0, "judged": True}
    nj = S6.agreement_cover(12, None, 40, 0.1)                                  # no scorer: report only
    assert nj["cover"] == 12 / 40 and nj["judged"] is False
    g = np.zeros(40)
    g[12] = 0.05                                                                # near tie at the divergence: excused
    g[30] = 0.5                                                                 # B's own text leaves greedy at 30
    assert S6.agreement_cover(12, g, 40, 0.1)["first_unexcused"] == 30
    g[12] = 0.2                                                                 # not a near tie: unexcused at 12
    c = S6.agreement_cover(12, g, 40, 0.1)
    assert c["first_unexcused"] == 12 and c["cover"] == 0.3 and c["judged"] is True
    g[12] = np.inf                                                              # a banned token is never excused
    assert S6.agreement_cover(12, g, 40, 0.1)["first_unexcused"] == 12
    g[:] = 0.0
    assert S6.agreement_cover(12, g, 40, 0.1)["cover"] == 1.0


def test_setup_windows_continue_the_text():
    """Prompt rotation / room refresh: a reused prompt continues where its previous setup stopped (same length);
    a retry after a stop goes back to the original prompt, one token shorter."""
    p0, p1 = list(range(100, 110)), list(range(200, 210))
    su = S6.Setup(None, {"prompts": [p0, p1], "arms": [{"name": "A", "lanes": [0]}]})
    su.pidx = 0
    assert su.prompt(0) == p0
    su.ids, su.streams = {"A": [p0]}, {"A": [[1, 2, 3]]}
    su.advance("A")
    su.pidx = 2                                                   # the rotation is back on prompt 0
    assert su.prompt(0) == p0[3:] + [1, 2, 3]
    su.ids, su.streams = {"A": [su.prompt(0)]}, {"A": [[4, 5]]}
    su.advance("A")                                               # room refresh: same prompt, further on
    assert su.prompt(0) == p0[5:] + [1, 2, 3, 4, 5] and su.where(0) == [0, 5, 0]   # 5 tokens already generated
    assert su.prompt(1) == p1 and su.where(1) == [1, 0, 0]       # the other prompt is untouched
    su.restart()
    su.shift = 1
    assert su.prompt(0) == p0[:-1] and su.where(0) == [0, 0, 1]


# ------------------------------------------------------------------------------------------------ ml2 harness repro
# ml2-20261204-152720: group 2k/b2 INVALID ("4 re-prefills in a row without a valid rep (last: a lane stopped at
# prefill)", 6 samples != reps 8). A fake strict-thinking model drives the real Setup / run_group code (gates._prefill,
# _call faked): the speed prompts end with ctrl1, the text is one long reasoning block whose raw argmax is a stop id
# every PERIOD tokens (the strict-thinking mask removes it while thinking is open, as sampler.thinking_mask), and
# after a stop the raw text keeps stopping (post end-of-turn).
_CTRL1, _CTRL2, _STOP, _EOS = 8, 9, 248, 1
_PERIOD = 40


def _fake_next(last: int, prev: int, thinking: bool) -> int:
    if last in (_STOP, _EOS):
        return _EOS                                       # past a stop the raw text keeps stopping
    if last == _CTRL1:
        return 10_000 * (prev - 700 + 1)                  # prompt i (token 700 + i before ctrl1) -> its own text
    c = last + 1
    if c % _PERIOD == 0 and not thinking:                 # raw argmax = a stop id; strict thinking masks it
        return _STOP
    return c


def _fake_model(monkeypatch, bad=()):
    """`bad`: ordinals (1-based) of the setups whose prefill comes back health false (every lane of it)."""
    from types import SimpleNamespace as NS
    from ergo_tpu.runtime import gates
    calls, lane, stops = [], {}, []
    nset = [0]

    def prefill(ctx, ids, ln, max_new, sampling=None, **kw):
        calls.append((ln, [int(t) for t in ids], dict(kw)))
        nset[0] += ln == 0                                # lane 0 (arm A) is the first lane prefilled per setup
        th = kw["thinking_open"] if kw.get("thinking_open") is not None else ids[-1] == _CTRL1
        tok = _fake_next(int(ids[-1]), int(ids[-2]), th)
        lane[ln] = {"th": th and tok != _CTRL2, "last": tok}
        if tok in (_STOP, _EOS):
            stops.append(("prefill", ln))
        return NS(health=nset[0] not in bad, finished=tok in (_STOP, _EOS), token=tok)

    def call(ctx, arm, n, setup):
        r = {"ms": 1.0, "health": True, "tokens": 0, "rounds": 0, "consistent": True}
        full, hist = True, None
        per = int(arm["K"]) + 1 if arm["kind"] == "B" else 1
        if arm["kind"] == "B":
            hist = np.zeros(int(arm["K"]) + 1, np.int64)
            r["rounds"] = int(n)
        for j, ln in enumerate(arm["lanes"]):
            st, out = lane[ln], []
            for _ in range(int(n) * per):
                tok = _fake_next(st["last"], 0, st["th"])
                st["th"] = st["th"] and tok != _CTRL2
                st["last"] = tok
                out.append(tok)
                if tok in (_STOP, _EOS):
                    stops.append((arm["name"], ln))
                    break
            fin = out[-1] in (_STOP, _EOS)
            full &= not fin
            if hist is not None and not fin:
                hist[-1] += int(n)
            r["tokens"] += len(out)
            setup.pos[ln] += len(out)
            setup.streams[arm["name"]][j] += out
        r["full"], r["hist"] = bool(full), hist
        return r

    monkeypatch.setattr(gates, "_reset", lambda ex: None)
    monkeypatch.setattr(gates, "_prefill", prefill)
    monkeypatch.setattr(pg, "read_replicated", lambda x: x)
    monkeypatch.setattr(S6, "_call", call)
    return calls, stops


def _fake_group(b: int):
    from types import SimpleNamespace as NS
    prompts = [[2] + [300 + 7 * i + k for k in range(56 + i)] + [700 + i, _CTRL1] for i in range(3)]
    if b == 1:
        arms = [S6._arm("A", "A", [0], None, None, 4), S6._arm("A2", "A", [1], None, None, 4),
                S6._arm("B3", "B", [2], None, None, 1, K=3)]
    else:
        arms = [S6._arm("A", "A", [0, 1], None, None, 4), S6._arm("B3", "B", [2, 3], None, None, 1, K=3),
                S6._arm("F", "A", [4, 5], None, None, 4)]
    group = {"name": f"2k/b{b}", "ctx": "2k", "b": b, "prompts": prompts, "arms": arms, "gating": False, "room": 64}
    sp = dict(S6.DEFAULTS, per_ctx={"2k": {"n_gen": 16, "reps": 8, "reps_per_setup": 2}}, slope_steps=[],
              slope_rounds=[], excuse_scorer=False, profile=False)
    ctx = {"cfg": NS(runtime=NS(max_seq=100_000)), "executor": None}
    log = {"setup_retries": 0, "retry_reasons": [], "health": [], "inconsistent": [], "invalid_samples": 0}
    return ctx, group, sp, log


def test_b2_continued_windows_keep_strict_thinking_and_finish_8_reps(monkeypatch):
    """ml2 repro: before the fix every continued window of a b2 setup (7 of 10 lane-setups: 2 lanes over 3 prompts) was
    prefilled with thinking OFF (serving rule ids[-1] == ctrl1), so a stop id serving masks became the argmax, the
    retry continued past it into text that keeps stopping and the group gave up after 4 re-prefills in a row (the
    exact ml2 reason). Fixed: each window carries its text's strict-thinking state; the b2 group times its 8 reps
    with no retry, every timed segment distinct, and the timed reps restart on the original prompts after the warmup
    (rewind: warmup text is never timed)."""
    calls, stops = _fake_model(monkeypatch)
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    assert group.get("error") is None, (group.get("error"), log["retry_reasons"])
    assert [len(a["samples"]) for a in group["arms"]] == [8, 8, 8] and log["retry_reasons"] == []
    keys = [s["segment"]["key"] for s in group["arms"][0]["samples"]]
    texts = [s["segment"]["text"] for s in group["arms"][0]["samples"]]
    assert len(set(keys)) == len(set(texts)) == 8                     # no text timed twice
    # every prefill of a continued window kept thinking open (no ctrl2 in this text); originals use the prompt rule
    for ln, ids, kw in calls:
        assert kw.get("thinking_open") is True, (ln, ids[-3:], kw)
    assert stops == []
    # rewind: warmup setup, then the same original prompts again for reps 0-1 (2 prefills of pidx 0), 4 timed setups
    lane0 = [ids for ln, ids, _ in calls if ln == 0]
    assert lane0[0] == lane0[1] == group["prompts"][0] and group["setup"]["prefills"] == 5
    for e in group["arms"][1]["divergence"]:
        assert e["first_div"] is None


def test_b2_stop_mid_reasoning_still_retries_like_b1(monkeypatch):
    """A text whose reasoning really closes (ctrl2) is no longer masked after it: a stop there is the conversation's
    own end and the retry protocol (continue past the stop, max_setup_retries in a row) is unchanged: same bars."""
    calls, _ = _fake_model(monkeypatch)
    ctx, group, sp, log = _fake_group(2)
    su = S6.Setup(ctx, group)
    su.pidx = 0
    su.thinking_at = [True, True]
    su.ids, su.streams = {"A": [group["prompts"][0], group["prompts"][1]]}, {"A": [[10_000, _CTRL2, 10_002], [20_000]]}
    su.advance("A")
    assert su.think == {0: False, 1: True}
    assert su.thinking_open(0) is False and su.thinking_open(1) is True
    su.pidx = 2                                                      # lanes on prompts 2 (original) and 0 (continued)
    assert su.thinking_open(0) is True and su.thinking_open(1) is False
    su.restart()                                                     # health false: back to the original prompts
    assert su.think == {1: True} and su.thinking_open(1) is True
    assert calls == []


def test_b2_health_false_keeps_the_thinking_prompt_and_the_warmup_shift(monkeypatch):
    """Review fix: a b2 health-false retry shortens the original prompt BEFORE its trailing ctrl1 (dropping ctrl1
    prefilled the prompt with thinking off, never reopened: stop ids unmasked in every later continued window of
    that prompt, the ml2 cascade), and the post-warmup rewind keeps the shift, so the timed reps re-prefill the
    prompts the warmup ran on, not the originals that already failed health. Same retry protocol: the health false
    is still a counted retry."""
    calls, stops = _fake_model(monkeypatch, bad={1})
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    assert group.get("error") is None, (group.get("error"), log["retry_reasons"])
    assert log["retry_reasons"] == ["2k/b2: health false at prefill"] and stops == []
    assert [len(a["samples"]) for a in group["arms"]] == [8, 8, 8]
    assert all(kw.get("thinking_open") is True for _, _, kw in calls)
    p0 = group["prompts"][0]
    lane0 = [ids for ln, ids, _ in calls if ln == 0]
    assert lane0[0] == p0                                            # the original prompt: health false
    assert lane0[1] == p0[:-2] + [_CTRL1]                            # warmup: one token shorter, ctrl1 kept
    assert lane0[2] == lane0[1]                                      # timed reps after the rewind: same shift
    texts = [s["segment"]["text"] for s in group["arms"][0]["samples"]]
    assert len(set(texts)) == 8


def test_b2_warmup_reps_restart_the_retries_in_a_row_count(monkeypatch):
    """Review fix: the timed reps replay the warmup text after the rewind (greedy), so a retry the warmup counted can
    come back; the warmup reps were valid reps, so max_setup_retries (unchanged, 4) counts the timed phase's own
    retries in a row. 3 health falses before the warmup rep + 2 after the rewind: 5 in total but never more than 3 in
    a row without a valid rep -> no give-up (the old count, carried over the warmup, gave up at 5)."""
    calls, stops = _fake_model(monkeypatch, bad={1, 2, 3, 5, 6})
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    assert group.get("error") is None, (group.get("error"), log["retry_reasons"])
    assert log["retry_reasons"] == ["2k/b2: health false at prefill"] * 5 and stops == []
    assert [len(a["samples"]) for a in group["arms"]] == [8, 8, 8]
    # the limit itself is unchanged: 5 health falses in a row still give up
    calls, stops = _fake_model(monkeypatch, bad={1, 2, 3, 4, 5})
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    assert "4 re-prefills in a row" in (group.get("error") or ""), log["retry_reasons"]


def test_b1_setup_sequence_is_unchanged(monkeypatch):
    """b1 groups keep the serving rule and the certified b1 protocol byte for byte: same prefill sequence (lane, ids, no
    thinking override), same retries, same samples as the pre-fix harness (sha pinned at the pre-fix commit e28f375
    with this fake model; the b1 group stops on its continued windows, retries and gives up exactly as before)."""
    calls, stops = _fake_model(monkeypatch)
    ctx, group, sp, log = _fake_group(1)
    S6.run_group(ctx, group, sp, log)
    seq = [(ln, ids, sorted(kw.items())) for ln, ids, kw in calls]
    assert all(kw == [] for _, _, kw in seq)
    got = S6._sha([seq, stops, log["retry_reasons"], group.get("error"), group["setup"],
                   [s["segment"]["key"] for s in group["arms"][0]["samples"]], [len(a["samples"]) for a in group["arms"]]])
    assert got == B1_SHA, (got, log["retry_reasons"], group.get("error"), group["setup"])


B1_SHA = "61c1683ba7a22b78"          # pre-fix e28f375, this fake model


# ------------------------------------------------------------------------------------------------ ml2p repro
# ml2-20261204-152720 and ml2r-20261204-193845 gave up identically on 2k/b2 (deterministic greedy): 2 lanes over 3
# prompts, 4 timed setups -> prompts 0 and 1 are used in 3 setups, so their text runs 3 setups deep; there the answer
# closes its reasoning (ctrl2) and ends (stop id), and "continue past the stop" only stops again at prefill. A depth
# fake: the token at generated offset k on prompt i is 10000 (i + 1) + k, except ctrl2 at offset _CLOSE and the stop
# ids from offset _END on once thinking is closed (the raw text past a stop keeps stopping). One setup of the fake
# group = 33 tokens per lane (prefill token + 2 reps x 16), so offsets 66.. are only reached by a third setup.
_SETUP_TOKENS, _CLOSE, _END = 33, 70, 75


def _depth_model(monkeypatch):
    from types import SimpleNamespace as NS
    from ergo_tpu.runtime import gates
    lane, seen = {}, {"max_k": {}, "stops": []}

    def tok_at(pi: int, k: int, th: bool) -> int:
        if k == _CLOSE:
            return _CTRL2
        if k >= _END and not th:
            return _STOP if k == _END else _EOS
        return 10_000 * (pi + 1) + k

    def where(ids):                                  # (prompt index, next generated offset) of a window
        for m in range(len(ids) - 1, -1, -1):
            if ids[m] >= 10_000:
                return ids[m] // 10_000 - 1, ids[m] % 10_000 + len(ids) - m
        return int(ids[-2]) - 700, 0

    def emit(ln, st):
        t = tok_at(st["pi"], st["k"], st["th"])
        seen["max_k"][st["pi"]] = max(seen["max_k"].get(st["pi"], -1), st["k"])
        st["k"] += 1
        st["th"] = st["th"] and t != _CTRL2
        return t

    def prefill(ctx, ids, ln, max_new, sampling=None, **kw):
        pi, k = where([int(t) for t in ids])
        th = kw["thinking_open"] if kw.get("thinking_open") is not None else ids[-1] == _CTRL1
        lane[ln] = st = {"pi": pi, "k": k, "th": th}
        tok = emit(ln, st)
        if tok in (_STOP, _EOS):
            seen["stops"].append(("prefill", ln))
        return NS(health=True, finished=tok in (_STOP, _EOS), token=tok)

    def call(ctx, arm, n, setup):
        r = {"ms": 1.0, "health": True, "tokens": 0, "rounds": 0, "consistent": True, "fin": []}
        full, hist = True, None
        per = int(arm["K"]) + 1 if arm["kind"] == "B" else 1
        if arm["kind"] == "B":
            hist = np.zeros(int(arm["K"]) + 1, np.int64)
            r["rounds"] = int(n)
        for j, ln in enumerate(arm["lanes"]):
            out = []
            for _ in range(int(n) * per):
                out.append(emit(ln, lane[ln]))
                if out[-1] in (_STOP, _EOS):
                    seen["stops"].append((arm["name"], ln))
                    break
            fin = out[-1] in (_STOP, _EOS)
            full &= not fin
            if fin:
                r["fin"].append(j)
            elif hist is not None:
                hist[-1] += int(n)
            r["tokens"] += len(out)
            setup.pos[ln] += len(out)
            setup.streams[arm["name"]][j] += out
        r["full"], r["hist"] = bool(full), hist
        return r

    monkeypatch.setattr(gates, "_reset", lambda ex: None)
    monkeypatch.setattr(gates, "_prefill", prefill)
    monkeypatch.setattr(pg, "read_replicated", lambda x: x)
    monkeypatch.setattr(S6, "_call", call)
    return seen


def test_b2_rotation_depth_three_vs_four_prompts():
    """The rotation itself: 2 lanes x 4 timed setups ((pidx + j) % n) use two of 3 prompts in 3 setups; with 4
    prompts every prompt is used in exactly 2 setups (the depth the ml2 / ml2r b2 lanes passed; b1: 5 setups over 3
    prompts, 1 lane, also 2)."""
    from collections import Counter
    for n, worst in ((3, 3), (4, 2), (5, 2)):
        su = S6.Setup(None, {"b": 2, "prompts": [[1]] * n, "arms": [{"name": "A", "lanes": [0, 1]}]})
        use = Counter()
        for pidx in range(4):
            su.pidx = pidx
            use.update(su._pi(j) for j in range(2))
        assert max(use.values()) == worst, (n, use)
    su = S6.Setup(None, {"b": 1, "prompts": [[1]] * 3, "arms": [{"name": "A", "lanes": [0]}]})
    use = Counter()
    for pidx in range(5):                             # b1: warmup setup + 4 timed setups on 1 lane, no rewind
        su.pidx = pidx
        use[su._pi(0)] += 1
    assert max(use.values()) == 2


def test_rotation_depth_matches_setup_and_refuses_deep_sets():
    """rotation_depth = the Setup._pi rotation counted (also b > 2, where n >= 2b is NOT enough: 8 prompts x 4 lanes x 4
    setups take prompt 3 four setups deep); lane_prompts refuses a set deeper than MAX_PROMPT_DEPTH and a ctx other
    than gating_ctx[0] (build_groups times b-lane groups only there: such a set would be ignored silently)."""
    from collections import Counter
    for n in range(1, 10):
        for b in (1, 2, 3, 4):
            for setups in (1, 3, 4, 5):
                su = S6.Setup(None, {"b": b, "prompts": [[1]] * n, "arms": [{"name": "A", "lanes": list(range(b))}]})
                use = Counter()
                for pidx in range(setups):
                    su.pidx = pidx
                    use.update(su._pi(j) for j in range(b))
                assert S6.rotation_depth(n, b, setups) == max(use.values()), (n, b, setups)
    assert S6.rotation_depth(4, 2, 4) == 2 and S6.rotation_depth(3, 2, 4) == 3 and S6.rotation_depth(8, 4, 4) == 4
    assert S6.MAX_PROMPT_DEPTH == 2
    sp = {"spec_lanes": [2, 4], "ctx": ["2k", "32k"], "gating_ctx": ["2k"], "reps": {"2k": 8, "32k": 6},
          "reps_per_setup": {"2k": 2, "32k": 1000}}
    four = [[1, 2]] * 4
    assert S6.lane_prompts({"speed_prompts_lanes": {"2": {"2k": four}}}, sp) == {2: {"2k": four}}
    for bad, msg in (({"2": {"2k": four[:3]}}, "3 setups deep"), ({"4": {"2k": [[1]] * 8}}, "4 setups deep"),
                     ({"2": {"32k": four}}, "gating ctx")):
        with pytest.raises(ValueError, match=msg):
            S6.lane_prompts({"speed_prompts_lanes": bad}, sp)
    # reps / reps_per_setup decide the timed setup count: 3 prompts are fine for 2 timed setups
    assert S6.lane_prompts({"speed_prompts_lanes": {"2": {"2k": four[:3]}}},
                           dict(sp, reps={"2k": 4}, reps_per_setup={"2k": 2}))[2]["2k"] == four[:3]


def test_retry_records_unknown_finish_and_per_group_cap():
    """retry_detail stays truthful when the call reported no finished lane ("lane stopped" from a short call, "spec arm
    emits no tokens"): every lane of the arm, finish "other"; a "lane stopped" with finished lanes records only those
    (stop_id / length from the last token). The result keeps the first RETRY_DETAIL_PER_GROUP records of each group."""
    from ergo_tpu.config import CTRL
    sid = sorted(STOP_IDS)[0]
    su = S6.Setup(None, {"b": 2, "prompts": [[1, CTRL["ctrl1"]]] * 4, "arms": [{"name": "B3", "lanes": [0, 1]}]})
    su.pidx, su.thinking_at = 0, [True, True]
    su.streams = {"B3": [[5, 6, sid], [8, 9]]}
    su.ids = {"B3": [[1, CTRL["ctrl1"]], [1, CTRL["ctrl1"]]]}
    for reason, fin in (("lane stopped", []), ("lane stopped", None), ("spec arm emits no tokens", None),
                        ("lane stopped in the slope tail", [])):
        recs = su.retry_records(reason, "B3", fin)
        assert [(d["lane"], d["finish"]) for d in recs] == [(0, "other"), (1, "other")], (reason, fin, recs)
    recs = su.retry_records("lane stopped", "B3", [0])
    assert [(d["lane"], d["finish"], d["stop_token"]) for d in recs] == [(0, "stop_id", sid)]
    assert [d["finish"] for d in su.retry_records("lane stopped in the slope tail", "B3", [1])] == ["length"]
    assert [d["finish"] for d in su.retry_records("health false", "B3", [1])] == ["health", "health"]
    recs = [{"group": "2k/b1", "i": i} for i in range(150)] + [{"group": "2k/b2", "i": i} for i in range(70)]
    kept = S6.cap_per_group(recs, S6.RETRY_DETAIL_PER_GROUP)
    assert S6.RETRY_DETAIL_PER_GROUP == 60 and len(kept) == 120
    assert [d["i"] for d in kept if d["group"] == "2k/b2"] == list(range(60))


def test_retry_record_error_never_crashes_the_group(monkeypatch):
    """retry_records is report only: an exception in it becomes an {error} record and the retry protocol runs on
    exactly as without it (same give-up reason, same retry count)."""
    _depth_model(monkeypatch)
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    want = (group.get("error"), list(log["retry_reasons"]))
    _depth_model(monkeypatch)

    def boom(self, reason, arm_name, fin):
        raise KeyError("unexpected shape")
    monkeypatch.setattr(S6.Setup, "retry_records", boom)
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    assert (group.get("error"), log["retry_reasons"]) == want and want[0]
    det = log["retry_detail"]
    assert len(det) == len(want[1]) and all("KeyError" in d["error"] and d["group"] == "2k/b2" for d in det)


def test_b2_three_prompts_reach_the_end_of_answer_and_give_up_four_finish(monkeypatch):
    """ml2p: with 3 prompts the b2 group drives prompt 0 a third setup deep, past its ctrl2 into its stop: the retry
    continues past the stop and stops again at prefill until the group gives up (the exact ml2 / ml2r reason), and
    retry_detail shows it (arm, lane, prompt, depth >= 2 setups, stop id, thinking closed, ctrl2 offset). With 4 prompts
    (speed_prompts_lanes) no prompt goes deeper than 2 setups: 8 reps, no retry, every segment distinct. Same bars,
    reps and retry rule."""
    from ergo_tpu.config import STOP_IDS as SIDS
    seen = _depth_model(monkeypatch)
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    assert "4 re-prefills in a row" in (group.get("error") or ""), (group.get("error"), log["retry_reasons"])
    assert seen["max_k"][0] >= 2 * _SETUP_TOKENS
    det = log["retry_detail"]
    assert len(log["retry_reasons"]) == 5 and all(d["group"] == "2k/b2" for d in det)
    assert sorted({d["retry"] for d in det}) == [1, 2, 3, 4, 5]
    # retry 1: the 4th timed setup (pidx 3) holds prompts 0 and 1, each in its 3rd setup: both A lanes stop in the
    # same call at offset _END, after their ctrl2 at _CLOSE
    first = [d for d in det if d["retry"] == 1]
    assert [(d["arm"], d["lane"], d["prompt"]) for d in first] == [("A", 0, 0), ("A", 1, 1)], first
    for d in first:
        assert d["reason"] == "lane stopped" and d["finish"] == "stop_id" and d["stop_token"] == _STOP
        assert d["depth"] == _END + 1 and d["gen_before"] == 2 * _SETUP_TOKENS and d["pidx"] == 3
        assert d["ctrl2_at"] == _CLOSE and d["thinking_at_prefill"] is True and d["thinking_rule"] == "tracked"
        assert d["phase"] == "timed" and d["in_row"] == 1
        assert d["prefill_token"] == 10_000 * (d["prompt"] + 1) + 2 * _SETUP_TOKENS
    for d in det:                                     # continued past the stop: closed thinking, stops at prefill
        if d["retry"] > 1:
            assert d["reason"] == "a lane stopped at prefill" and d["prompt"] in (0, 1) and d["finish"] == "stop_id"
            assert d["thinking_at_prefill"] is False and d["ctrl2_at"] == _CLOSE and d["stop_token"] in SIDS
            assert d["stream_len"] == 1 and d["depth"] > _END + 1 and d["in_row"] == d["retry"]
    assert len(det) == 2 + 4 * 6                      # every lane of the 3 arms stops at each re-prefill
    # 4 prompts: the 4th is a different text (prompt index 3 -> token 703 before ctrl1)
    seen = _depth_model(monkeypatch)
    ctx, group, sp, log = _fake_group(2)
    group["prompts"] = group["prompts"] + [[2] + [400 + k for k in range(57)] + [703, _CTRL1]]
    S6.run_group(ctx, group, sp, log)
    assert group.get("error") is None, (group.get("error"), log["retry_reasons"])
    assert [len(a["samples"]) for a in group["arms"]] == [8, 8, 8] and log["retry_reasons"] == []
    assert log.get("retry_detail", []) == [] and seen["stops"] == []
    assert sorted(seen["max_k"]) == [0, 1, 2, 3] and max(seen["max_k"].values()) < 2 * _SETUP_TOKENS
    texts = [s["segment"]["text"] for s in group["arms"][0]["samples"]]
    assert len(set(texts)) == 8


def test_retry_detail_on_a_forced_stop_b1_serving_rule(monkeypatch):
    """retry_detail is report only and also covers b1 (serving thinking rule, recorded as such); a health false is
    recorded per lane with finish "health". The b1 sequence itself is pinned by test_b1_setup_sequence_is_unchanged."""
    _fake_model(monkeypatch)
    ctx, group, sp, log = _fake_group(1)
    S6.run_group(ctx, group, sp, log)
    det = log["retry_detail"]
    assert det and len(det) >= len(log["retry_reasons"])
    assert all(d["thinking_rule"] == "serving" for d in det)
    stops = [d for d in det if d["finish"] == "stop_id"]
    assert stops and all(d["stop_token"] in STOP_IDS and d["depth"] == d["gen_before"] + d["stream_len"]
                         for d in stops)
    _fake_model(monkeypatch, bad={1})
    ctx, group, sp, log = _fake_group(2)
    S6.run_group(ctx, group, sp, log)
    det = log["retry_detail"]
    assert [d["finish"] for d in det] == ["health"] * 6           # every lane of the 3 arms x 2 lanes at prefill
    assert {(d["arm"], d["lane"]) for d in det} == {(a, j) for a in ("A", "B3", "F") for j in (0, 1)}


def test_speed_prompts_lanes_resolve_and_ladder_spec_2lane_set():
    """configs/ladder_spec_2lane.json (ml2p): the b2 set = the 3 b1 2k prompts byte-identical + 1 extra 2000-token
    prompt from the same generator (same chat suffix, thinking on), sha / lengths recorded, K for b2 stays 3; the key
    is validated (b in spec_lanes, ctx measured) and absent = old behaviour; its prefill chunks are in the startup set."""
    import hashlib
    from ergo_tpu.config import CTRL, Config, ModelConfig, RuntimeConfig, SpecConfig
    raw = json.loads((ROOT / "configs" / "ladder_spec_2lane.json").read_text(encoding="utf-8"))
    b1 = raw["speed_prompts"]["2k"]
    lanes = raw["speed_prompts_lanes"]["2"]["2k"]
    assert len(lanes) == 4 and lanes[:3] == b1
    assert raw["_sha"]["2k"] == "eb548854460548aac5ccc0552c50ea8126a4e55cebc538749eb7ebb990f2ce8b"   # b1 unchanged
    sha = lambda ps: hashlib.sha256(json.dumps([list(map(int, p)) for p in ps]).encode()).hexdigest()  # noqa: E731
    assert sha(b1) == raw["_sha"]["2k"] and sha(lanes) == raw["_sha"]["b2/2k"]
    assert sha(lanes[3:]) == raw["_sha"]["b2/2k_extra"]
    assert raw["_lengths"]["b2/2k"] == [len(p) for p in lanes] == [1900, 2000, 2100, 2000]
    assert all(1900 <= len(p) <= 2100 for p in lanes)
    assert lanes[3][:12] == b1[0][:12] and lanes[3][-6:] == b1[0][-6:]          # same chat prefix / suffix
    assert lanes[3][-2:] == [CTRL["ctrl0"], CTRL["ctrl1"]]                     # thinking on
    # no shared text: no 24-token run in common past the shared chat prefix (the question cycle may repeat a question:
    # longest common run with prompt 0 is 15 tokens)
    grams = lambda p: {tuple(p[i:i + 24]) for i in range(16, len(p) - 24)}      # noqa: E731
    assert all(not (grams(lanes[3]) & grams(p)) for p in b1)
    sc = SpecConfig.from_json(json.loads((ROOT / "configs" / "spec_2lane.json").read_text()))
    assert sc.k_call(2, max(len(p) for p in lanes)) == 3
    rt = RuntimeConfig(decode_lane_buckets=(1, 2, 5, 8, 16))
    sp = S6.resolve(raw, rt, sc)
    assert sp["lane_prompt_lens"] == {2: {"2k": [1900, 2000, 2100, 2000]}}
    assert sp["per_ctx"]["2k"]["prompt_lens"] == [1900, 2000, 2100]
    assert S6.lane_prompts(raw, sp)[2]["2k"] == lanes
    old = {k: v for k, v in raw.items() if k != "speed_prompts_lanes"}
    assert S6.resolve(old, rt, sc)["lane_prompt_lens"] == {} and S6.lane_prompts(old, sp) == {}
    for bad, msg in (({"3": {"2k": lanes}}, "spec_lanes"), ({"2": {"32k": lanes}}, "ctx"),
                     ({"2": {"2k": []}}, "non-empty"), ([], "must be")):
        with pytest.raises(ValueError, match=msg):
            S6.resolve(dict(raw, speed_prompts_lanes=bad), rt, sc)
    cfg = Config(ModelConfig(), rt, spec=sc)
    keys = S6.startup_programs(cfg, raw)
    assert keys == S6.startup_programs(cfg, old)       # 2000 tokens: the same prefill chunks as the b1 prompts


def test_resolve_and_preflight_fail_fast(S):
    sp = S6.resolve(S["ctx"]["run"]["gate"], S["cfg"].runtime, S["cfg"].spec)
    assert sp["ctx"] == ["2k", "32k"] and sp["ks"] == [3, 4] and sp["bars"] == {"2k": 1.2, "32k": 1.1}
    g = S["ctx"]["run"]["gate"]
    with pytest.raises(ValueError, match="SPEC_MAX_K"):
        S6.resolve(dict(g, ks=[4, 8]))
    with pytest.raises(ValueError, match="no pre-registered bar"):
        S6.resolve(dict(g, speed_prompts={"8k": [P2]}))
    with pytest.raises(ValueError, match="positions"):
        S6.resolve(dict(g, speed_prompts={"2k": [H.prompt(120)]}), S["cfg"].runtime, S["cfg"].spec)
    with pytest.raises(ValueError, match="batch_lanes"):
        S6.resolve(dict(g, ks=[2, 3, 4]), S["cfg"].runtime, S["cfg"].spec)        # 5 arms > 4 TINY lanes
    with pytest.raises(ValueError, match="enabled"):
        S6.preflight({"gate": g})
    assert S6.resolve(dict(g, speed_bars={"2k": 1.0}))["bars_overridden"] == ["2k"]


def test_ladder_config_composes(S):
    """configs/ladder_spec_speed.json: gate:ladder check_spec + the step's preflight on the production runtime (spec
    K = 7, max_seq 32768: the 30720-token prompt leaves room for every rep), real-text lengths, startup set."""
    lad = _gate("ladder")
    spec = json.loads((ROOT / "configs" / "ladder_spec_speed.json").read_text(encoding="utf-8"))
    steps, req = lad.check_spec(spec)
    assert steps == ["spec_speed"] and not req and spec["ks"] == [4, 5, 7]
    assert spec["_lengths"] == {"2k": [1900, 2000, 2100], "32k": [30720]}
    assert {k: [len(p) for p in v] for k, v in spec["speed_prompts"].items()} == spec["_lengths"]
    lad.preflight({"run_id": "x", "gate": spec, "spec": {"enabled": True, "k": 7}})
    with pytest.raises(ValueError, match="spec"):
        lad.preflight({"run_id": "x", "gate": spec})
    with pytest.raises(ValueError, match="SPEC_MAX_K"):
        lad.preflight({"run_id": "x", "gate": dict(spec, ks=[7, 8]), "spec": {"enabled": True, "k": 7}})
    keys = lad.startup_programs(S["cfg"], spec)
    assert ["decode", 1] in keys and all(k[0] in ("decode", "prefill") for k in keys)


# ------------------------------------------------------------------------------------------------ end to end
def test_ladder_runs_and_real_tiny_draft_fails_the_bar(S, tmp_path):
    """Through gate:ladder like the worker: K=3 compiled lazily, K=4 = the startup program, no live compile in the
    gating step; L read two ways agree; counts sealed; the random TINY draft (L ~ 1) is an honest FAIL."""
    lad = _gate("ladder")
    g = dict(S["ctx"]["run"]["gate"], steps=["spec_speed"])
    ctx = dict(S["ctx"], run=dict(S["ctx"]["run"], gate=g, paths={"run_dir": str(tmp_path)}))
    from ergo_tpu.runtime.worker import compile_programs
    ex = ctx["executor"]
    compile_programs(ctx["programs"], ex.weights, ex.state, lad.startup_programs(S["cfg"], g), S["cfg"], S["mesh"])
    for i in range(TRIES):
        d = tmp_path / f"try{i}"
        r = lad.run_gate(dict(ctx, run=dict(ctx["run"], paths={"run_dir": str(d)})))
        assert r["live_compiles_in_gating_steps"] == []
        res = json.loads((d / "gate-spec_speed.rank0.json").read_text(encoding="utf-8"))
        if not _cpu_noise_only(res):
            break
    assert res["status"] == "FAIL", (res["invalid_reasons"], res["fail_reasons"])
    assert res["k_programs"]["4"]["startup"] is True and res["k_programs"]["3"]["startup"] is False
    assert res["n_compared"] == res["n_expected"] == 4 * 6                 # gating 2k: 4 arms x 6 reps
    assert res["control"]["ok"] is False and res["health"] is True and not res["fail_reasons"]
    v = res["verdict"]
    assert set(v["by_ctx"]) == {"2k", "32k"} and v["by_ctx"]["2k"]["pass"] is False and v["ship_k"] is None
    for name in ("2k/b1", "32k/b1"):
        rows = res["table"][name]
        assert [r_["K"] for r_ in rows] == [3, 4]
        for row in rows:
            assert row["L"] == pytest.approx(row["L_from_stats"], abs=1e-3) and 1.0 <= row["L"] < 2.0
            assert row["speedup"] < 1.2 and row["A_ms_per_token"] > 0 and row["B_ms_per_round_slope"] is not None
            assert row["first_divergence_median"] >= 8                # lossless: spec stream == ordinary stream
            assert row["agree_cover_median"] >= 0.5 and row["agree_judged"] is True
            assert row["rounds"] > 0 and len(row["by_position"]) == row["K"]
            assert row["A_kind"].startswith("spec-enabled ordinary decode") and row["spec_off_ref_ms"] == 22.27
            assert row["A_vs_spec_off_ref_ms"] == pytest.approx(row["A_ms_per_step_slope"] - 22.27)
        arms = res["arms"][name]
        assert {"A", "A2", "B3", "B4"} == set(arms) and arms["A"]["slope_ms"] is not None
    assert res["ctx_status"]["32k/b1"]["status"] in ("PASS", "FAIL")
    assert res["break_even"] and res["break_even"][-1][0] == S["cfg"].runtime.max_seq
    assert any("b > 1 spec not timed" in n for n in res["notes"])
    assert res["verdict"]["headline"]["spec_off_ref_tok_s"] == pytest.approx(1000 / 22.27)
    assert res["loadavg_scope"].startswith("rank 0 only")


def test_oracle_drafts_pass_the_bar(S, tmp_path, monkeypatch):
    """A faithful spec engine with oracle drafts: L ~ K+1, measured wall speedup clears 1.2x -> PASS, ship K."""
    _oracle_programs(S, monkeypatch)
    for i in range(TRIES):          # a wall-clock-only miss of the 1.2x bar (FAIL, no reasons) is CPU load: re-run
        res = _run(S, tmp_path / f"t{i}")
        if not _cpu_timing_only(res):
            break
    aa = {g["name"]: {a: [(round(s["wall_ms"], 1), s["tokens"], round(s.get("lead_ms") or 0, 1)) for s in ss]
                      for a, ss in g["samples"].items() if a.startswith("A")} for g in res["groups"]}
    assert res["status"] == "PASS", (res["invalid_reasons"], res["fail_reasons"], res["control"], aa)
    row = {r_["K"]: r_ for r_ in res["table"]["2k/b1"]}
    # L ~ K+1 but not exactly: the windows continue the TINY text past its stop tokens, where a near-tie flip moves B's
    # stream off the oracle (A's text) for the rest of the setup (measured 3.5 / 3.1)
    assert row[4]["L"] > 3.0 and row[3]["L"] > 2.5
    assert res["verdict"]["ship_k"] in (3, 4) and res["verdict"]["by_ctx"]["2k"]["best_speedup"] >= 1.2
    # one prompt per bucket, 6 / 3 reps over several setups (2k: rotation, 32k: out of positions): every timed
    # segment sits at a fresh position of the prompt's text (the old cycling re-prefilled the same prompt and replayed
    # it); distinct_text is not asserted: the TINY greedy text loops
    for name, n in (("2k/b1", 6), ("32k/b1", 3)):
        assert res["timed_segments"][name] == dict(res["timed_segments"][name], timed=n, distinct=n), res["retry_reasons"]
    assert next(g for g in res["groups"] if g["name"] == "2k/b1")["setup"]["prefills"] >= 3


def _as_ordinary(tau_claim):
    """Mutant: the "spec" arm runs ordinary decode[1] (n_steps = n_rounds) and dresses the output as spec output,
    claiming tau = `tau_claim` per round in spec_stats."""
    from ergo_tpu.runtime.state import SpecDecodeOutput

    def mutate(cfg_k, prog, call, ctx, hold):
        K = int(cfg_k.spec.k)
        dec = ctx["programs"].decode[1]
        ex = ctx["executor"]

        def run(st, inp):
            n = int(pg.read_replicated(inp.n_rounds))
            lanes = [int(x) for x in pg.read_replicated(inp.lanes)]
            st, o = dec(ex.weights, st, pg.make_decode_input(ctx["mesh"], ctx["cfg"], lanes=lanes, n_steps=n))
            B = ctx["cfg"].runtime.batch_lanes
            stats = np.zeros((B, K + 1), np.int32)
            stats[lanes, tau_claim] = n
            put = lambda x: pg._put_replicated(ctx["mesh"], np.asarray(x))  # noqa: E731
            return st, SpecDecodeOutput(tokens=o.tokens, counts=o.counts, finished=o.finished,
                                        finish_reason=o.finish_reason, health=o.health, spec_stats=put(stats),
                                        rounds=put(np.int32(n)))
        return run
    return mutate


@pytest.mark.parametrize("tau_claim", ["K", 0])
def test_mutant_spec_arm_runs_ordinary_decode_fails(S, tmp_path, monkeypatch, tau_claim):
    claim = {"K": 3, 0: 0}[tau_claim]      # K=3 arm claims tau = 3 (looks perfect) / honest tau = 0
    _oracle_programs(S, monkeypatch, mutate=_as_ordinary(claim))
    res = _run(S, tmp_path, ks=[3], speed_prompts={"2k": [P2]})
    assert res["status"] == "FAIL", (res["invalid_reasons"], res["fail_reasons"])
    if claim:
        assert any("spec_stats inconsistent" in f for f in res["fail_reasons"])
        assert any("L from counts" in f for f in res["fail_reasons"])
    else:
        assert res["table"]["2k/b1"][0]["L"] == pytest.approx(1.0) and res["verdict"]["by_ctx"]["2k"]["pass"] is False


def test_mutant_wrong_spec_stats_field_fails(S, tmp_path, monkeypatch):
    """emitted tokens read as the round count of the histogram (h.sum(), not sum (tau+1) h) -> FAIL; and L from the
    acceptance helper without the +1 (accepted drafts read as tokens per step) -> FAIL."""
    _oracle_programs(S, monkeypatch)
    monkeypatch.setattr(S6, "emitted_from_hist", lambda h: int(np.asarray(h).sum()))
    res = _run(S, tmp_path / "a", ks=[4], speed_prompts={"2k": [P2]})
    assert _caught(res, "spec_stats inconsistent"), res
    monkeypatch.undo()
    _oracle_programs(S, monkeypatch)
    from ergo_tpu.runtime import spec_gates as SG
    orig = SG.acceptance
    monkeypatch.setattr(SG, "acceptance", lambda h: dict(orig(h), L=orig(h)["mean_accepted"]))
    res = _run(S, tmp_path / "b", ks=[4], speed_prompts={"2k": [P2]})
    assert _caught(res, "L from counts"), res


def test_mutant_spec_emits_other_tokens_fails(S, tmp_path, monkeypatch):
    """tau + 1 accept (SPEC G-S1 mutant): the 'fast' arm emits a different stream -> divergence FAIL (DR#27)."""
    from ergo_tpu.spec import verify as SV
    orig = SV.greedy_accept
    monkeypatch.setattr(SV, "greedy_accept", lambda d, t, v: jnp.minimum(orig(d, t, v) + 1, d.shape[1]))
    # oracle drafts would give tau = K (tau + 1 capped: no bite): always-wrong drafts (true continuation + 1)
    cfg, mesh = S["cfg"], S["mesh"]
    seqs = {ln: S["seq"] for ln in range(cfg.runtime.batch_lanes)}
    arg = H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, seqs, shift=1))

    def fake(ctx, K, b=1):
        cfg_k = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k=int(K)))
        prog = pg.build_programs(cfg_k, mesh, S["special"], admit=False, spec_draft_hook=H.table_hook).spec_decode[b]
        ex = ctx["executor"]
        return {"cfg": cfg_k, "prog": prog, "startup": False, "compile_s": 0.0,
                "call": lambda st, inp: prog(ex.weights, st, inp, arg)}
    monkeypatch.setattr(S6, "spec_program", fake)
    res = _run(S, tmp_path, ks=[4], speed_prompts={"2k": [P2]})
    assert res["status"] == "FAIL" and any("ordinary greedy stream" in f for f in res["fail_reasons"])


def _stop_variant(S, monkeypatch, *, gross: bool):
    """Variant: a token of the oracle continuation, partway through a spec round, is a stop id of the SPEC arm
    (programs.STOP_IDS / verify.STOP_IDS patched while that program is traced; A keeps the production stop set, so the
    spec lane is the one that stops: a stop A sees first drops the rep before any spec round). One-shot: after the
    first stop the ordinary oracle program runs (the retry would hit the same stop again). gross: the stop call
    reports an empty tau histogram for the stopped lane (emitted > sum (tau+1) h: a wiring bug)."""
    from ergo_tpu.spec import verify as SV
    n = len(P2)
    gen = S["seq"][n:]
    # B stream index s (0 = the prefill token; oracle drafts: round r = indices 5r+1..5r+5 at K = 4): mid-round, not
    # earlier in the stream, not already a stop id
    cand = [s for s in (13, 12, 17, 18, 14, 11, 16, 19) if gen[s] not in gen[:s] and gen[s] not in STOP_IDS]
    assert cand, f"no usable stop token in the TINY continuation {gen[:20]}"
    stops = tuple(STOP_IDS) + (int(gen[cand[0]]),)
    fired = []
    orig_run = S6.spec_speed
    # one-shot per gate run (a CPU-noise re-run of _run reuses the cached program)
    monkeypatch.setattr(S6, "spec_speed", lambda ctx: (fired.clear(), orig_run(ctx))[1])

    def mutate(cfg_k, prog, call, ctx, hold):
        ex, mesh = ctx["executor"], S["mesh"]
        with pytest.MonkeyPatch.context() as m:
            m.setattr(pg, "STOP_IDS", stops)
            m.setattr(SV, "STOP_IDS", stops)
            ps = pg.build_programs(cfg_k, mesh, S["special"], admit=False, spec_draft_hook=H.table_hook).spec_decode[1]
            ps.compile(ex.weights, ex.state, pg.make_spec_decode_input(mesh, cfg_k, lanes=[2], n_rounds=2), hold["arg"])

        def run(st, inp):
            if fired:
                return call(st, inp)
            st, o = ps(ex.weights, st, inp, hold["arg"])
            lanes = [int(x) for x in pg.read_replicated(inp.lanes)]
            fin = pg.read_replicated(o.finished)
            done = [ln for ln in lanes if bool(fin[ln])]
            if done:
                fired.append(done)
                if gross:
                    stats = np.array(pg.read_replicated(o.spec_stats))
                    stats[done] = 0
                    o = dataclasses.replace(o, spec_stats=pg._put_replicated(mesh, stats))
            return st, o
        return run
    return mutate


@pytest.mark.parametrize("gross", [False, True])
def test_stop_mid_round_is_not_inconsistent(S, tmp_path, monkeypatch, gross):
    """Regression (review HIGH, fixed in 9a9f9b0): a spec lane that stops partway through a round emits fewer than
    tau + 1 tokens in that round; that sample is dropped and the setup refreshed, never 'spec_stats inconsistent'.
    Must-FAIL: the same stop with a gross mismatch (emitted > sum (tau+1) h) still FAILs."""
    _oracle_programs(S, monkeypatch, mutate=_stop_variant(S, monkeypatch, gross=gross))
    seen = []
    orig = S6._call
    orig_run = S6.spec_speed

    def spy(ctx, arm, n, setup):
        r = orig(ctx, arm, n, setup)
        if arm["kind"] == "B" and not r["full"]:
            seen.append((r["tokens"], S6.emitted_from_hist(r["hist"]), r["consistent"]))
        return r
    monkeypatch.setattr(S6, "_call", spy)
    monkeypatch.setattr(S6, "spec_speed", lambda ctx: (seen.clear(), orig_run(ctx))[1])   # evidence of the last run
    res = _run(S, tmp_path, ks=[4], speed_prompts={"2k": [P2]})
    assert any("lane stopped" in x for x in res["retry_reasons"]), res["retry_reasons"]
    incons = [f for f in res["fail_reasons"] if "spec_stats inconsistent" in f]
    if gross:
        assert any(t > e and not c for t, e, c in seen), seen
        assert res["status"] == "FAIL" and incons, (res["invalid_reasons"], res["fail_reasons"])
    else:
        # the stop really cut a round: the call emitted fewer tokens than its tau histogram counts
        assert any(0 < t < e for t, e, _ in seen), seen
        assert not incons and all(c for _, _, c in seen), (res["fail_reasons"], seen)
        assert res["status"] == "PASS", (res["invalid_reasons"], res["fail_reasons"])


def test_mutant_honest_then_accept_all_fails(S, tmp_path, monkeypatch):
    """Reviewer's mutation: the spec arm is honest for the first 12 generated tokens of every setup, then accepts every
    draft (real TINY draft: not the target's text). Its first divergence (>= 12) passes the median >= 8 check; the
    same-text cover (excusal by the score program) FAILs it."""
    from ergo_tpu.spec import verify as SV
    cfg, mesh = S["cfg"], S["mesh"]
    cache = {}

    def accept_all(d, t, v):
        return jnp.sum(jnp.cumprod(v[:, 1:].astype(jnp.int32), axis=1), axis=1).astype(jnp.int32)

    def fake(ctx, K, b=1):
        if K not in cache:
            cfg_k = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k=int(K)))
            ex = ctx["executor"]
            inp0 = pg.make_spec_decode_input(mesh, cfg_k, lanes=[2], n_rounds=2)
            honest = pg.build_programs(cfg_k, mesh, S["special"], admit=False).spec_decode[b]
            honest.compile(ex.weights, ex.state, inp0)
            with pytest.MonkeyPatch.context() as m:
                m.setattr(SV, "greedy_accept", accept_all)
                cheat = pg.build_programs(cfg_k, mesh, S["special"], admit=False).spec_decode[b]
                cheat.compile(ex.weights, ex.state, inp0)

            def run(st, inp):
                lanes = [int(x) for x in pg.read_replicated(inp.lanes)]
                pos = pg.read_replicated(st.pos)
                p = cheat if min(int(pos[ln]) for ln in lanes) >= len(P2) + 12 else honest
                return p(ex.weights, st, inp)
            cache[K] = {"cfg": cfg_k, "prog": honest, "startup": False, "compile_s": 0.0, "call": run}
        return cache[K]
    monkeypatch.setattr(S6, "spec_program", fake)
    res = _run(S, tmp_path, ks=[4], speed_prompts={"2k": [P2]})
    row = res["table"]["2k/b1"][0]
    assert row["first_divergence_median"] >= 8, row["first_divergence"]          # the older check is fooled
    assert not any("at median token" in f for f in res["fail_reasons"])
    assert row["agree_judged"] is True and row["agree_cover_median"] < 0.5, row["agree_cover"]
    assert res["status"] == "FAIL" and any("over a median" in f for f in res["fail_reasons"]), res["fail_reasons"]


def test_prefix_rule_v2_and_its_must_fail_control(S, tmp_path, monkeypatch):
    """GATES v2.11: the default prefix_rule is v2 (recorded in spec, no quality deviation); the in-run control (A's
    stream with every token id + 1, judged by the score program like a spec lane) FAILs it in every gating group; a
    judge that excuses everything (prefix_value -> overlap) lets the control pass -> INVALID. The old rule can still be
    selected (recorded as a quality deviation) but is a bar override (review 2026-12-04): INVALID without the "TINY"
    token."""
    _oracle_programs(S, monkeypatch)
    res = _run(S, tmp_path / "v2", ks=[4], speed_prompts={"2k": [P2]})
    assert res["prefix_rule"] == res["spec"]["prefix_rule"] == "median_first_unexcused_v2"
    assert "prefix_rule" not in res["quality_vs_default"] and not res["bars_overridden"]
    c = res["prefix_control"]["2k/b1"]
    assert c["failed_as_expected"] is True and c["judged"] is True and c["first_div"] == 0 and c["median"] < 8, c
    assert "ok" not in c and "excuse_nat" in c["scope"]
    row = res["table"]["2k/b1"][0]
    assert row["prefix_rule"] == "median_first_unexcused_v2" and row["prefix_median"] >= 8
    assert not res["invalid_reasons"] and not any("at median token" in f for f in res["fail_reasons"]), res
    res = _run(S, tmp_path / "v1", ks=[4], speed_prompts={"2k": [P2]}, prefix_rule="median_first_div_v1")
    assert res["quality_vs_default"]["prefix_rule"]["used"] == "median_first_div_v1"
    assert res["prefix_control"]["2k/b1"]["failed_as_expected"] is True
    assert res["bars_overridden"] == ["prefix_rule"] and res["status"] == "INVALID"
    assert any("bars overridden" in r and "prefix_rule" in r for r in res["invalid_reasons"]), res["invalid_reasons"]
    monkeypatch.setattr(S6, "prefix_value", lambda e, rule: e.get("compared"))
    res = _run(S, tmp_path / "blind", ks=[4], speed_prompts={"2k": [P2]})
    assert res["status"] == "INVALID"
    assert any("prefix-judge must-FAIL control did not fail" in r for r in res["invalid_reasons"]), res["invalid_reasons"]


def test_bar_override_is_invalid_unless_tiny(S, tmp_path, monkeypatch):
    _oracle_programs(S, monkeypatch)
    res = _run(S, tmp_path, ks=[4], speed_prompts={"2k": [P2]}, speed_bars={"2k": 1.0})
    assert res["status"] == "INVALID" and any("bars overridden" in x for x in res["invalid_reasons"])


def test_profile_arms_resolve_fail_fast(S):
    """profile_arms (track bundle-cfg): default = A + launch-K B of the gating ctx; a name that matches no arm of the
    plan (wrong K, ctx, spec_lanes b) is refused before the weight load; nothing is checked while profile is off."""
    g = S["ctx"]["run"]["gate"]
    rt, sc = S["cfg"].runtime, S["cfg"].spec
    assert S6.resolve(dict(g, profile_arms=["2k/B9"]), rt, sc)["profile_arms"] == ["2k/B9"]       # profile off
    assert S6.resolve(dict(g, profile=True), rt, sc)["profile_arms"] == ["2k/A", "2k/B4"]
    sp = S6.resolve(dict(g, profile=True, profile_arms=["2k/B3", "32k/A2"]), rt, sc)
    assert sp["profile_arms"] == ["2k/B3", "32k/A2"]
    for bad in (["2k/B5"], ["8k/A"], ["2k/b2/B4"], ["2k/B4", "2k/B4"], [], "2k/B4"):
        with pytest.raises(ValueError, match="profile_arms"):
            S6.resolve(dict(g, profile=True, profile_arms=bad), rt, sc)
    with pytest.raises(ValueError, match="launch spec.k"):
        S6.resolve(dict(g, profile=True))
    assert S6.resolve(dict(g, profile=True, spec_lanes=[2], profile_arms=["2k/b2/B4"]), rt, sc)["profile_arms"]
    with pytest.raises(ValueError, match="profile_arms"):
        S6.resolve(dict(g, profile=True, spec_lanes=[2], profile_arms=["2k/b2/B3"]), rt, sc)   # b>1 runs launch K
    with pytest.raises(ValueError, match="profile_calls"):
        S6.resolve(dict(g, profile=True, profile_calls=0), rt, sc)


def test_profile_traces_spec_round_and_decode(S, tmp_path):
    """profile: true traces the DSpark spec round (B, K=3: a lazily built K program) and ordinary decode (A) after the
    timed reps: exact-path manifest xprof_manifest-spec_speed.json with gs:// objects, module_re per kind, untimed
    (n_compared == n_expected unchanged), DR#30 caps (a trace over profile_max_bytes = INVALID; once the total cap is
    reached the next arm is skipped, the calls still run), and the P0c parser finds the spec_decode executions."""
    run = dict(S["ctx"]["run"], run_id="s6-prof", artifacts={"upload": "gs://YOUR_BUCKET/ergo-tpu/runs"},
               gate=dict(S["ctx"]["run"]["gate"], ctx=["2k"], profile=True, profile_arms=["2k/B3", "2k/A"],
                         profile_min_free_bytes=0, profile_max_bytes=1),
               paths={"run_dir": str(tmp_path / "s6-prof")})
    res = S6.spec_speed(dict(S["ctx"], run=run))
    assert res["status"] == "INVALID"
    assert any("over profile_max_bytes" in x and "DR#30" in x for x in res["invalid_reasons"]), res["invalid_reasons"]
    assert res["n_compared"] == res["n_expected"] == 4 * 6 and res["health"] is True     # profile calls are untimed
    man_path = Path(res["xprof_manifest"])
    assert man_path.name == "xprof_manifest-spec_speed.json" and man_path.parent == tmp_path / "s6-prof"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["gate"] == "spec_speed" and man["skipped"] == []
    by = {t["arm"]: t for t in man["traces"]}
    assert list(by) == ["2k/A", "2k/B3"]                      # group arm order, not profile_arms order
    a, b = by["2k/A"], by["2k/B3"]
    assert (b["kind"], b["K"], b["module_re"], b["unit"], b["n_steps"]) == ("B", 3, "spec_decode", "round", 2)
    assert (a["kind"], a["module_re"], a["unit"]) == ("A", "decode", "step")
    assert a["n_steps"] == S["cfg"].runtime.decode_steps_per_call and a["calls"] == b["calls"] == 2
    for t in (a, b):
        assert t["counts_ok"] and t["over_cap"] and t["bytes"] > 1 and t["group"] == "2k/b1" and t["lanes"] == 1
        pb = [f for f in t["files"] if f["rel_path"].endswith(".xplane.pb")]
        assert pb and (man_path.parent / pb[0]["rel_path"]).is_file()
        assert pb[0]["rel_path"].startswith(f"xprof/{t['arm'].replace('/', '_')}/")
        assert pb[0]["object"] == f"gs://YOUR_BUCKET/ergo-tpu/runs/s6-prof/rank0/{pb[0]['rel_path']}"
    xb = _script_mod("scripts/perf/xprof_breakdown.py", "s6_xprof_breakdown")
    out = tmp_path / "p0c.json"
    xb.main([str(man_path), "--out", str(out)])
    rep = {e["arm"]: e for e in json.loads(out.read_text(encoding="utf-8"))["entries"]}
    e = rep["rank0/2k/B3"]
    assert not e.get("error"), e
    assert e["backend"] == "cpu" and e["executions_per_core"] == 2 and e["steps_per_execution"] == 2
    assert e["sum_per_step_ms"] > 0 and e["module_re"] == "spec_decode"


def _script_mod(rel: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def test_trace_calls_caps_skip_but_still_run(tmp_path):
    """decode_bench.trace_calls (shared by spec_speed): below profile_min_free_bytes or past profile_total_max_bytes
    the trace is skipped with the DR#30 reason, yet run_calls still runs (SPMD: same calls on every rank)."""
    import jax.numpy as jnp_
    db = S6._db()
    ctx = {"run": {"run_id": "tc", "paths": {"run_dir": str(tmp_path / "tc")}}, "rank": 0}
    prof = {"traces": [], "skipped": []}
    ran = []

    def calls():
        ran.append(1)
        return bool((jnp_.arange(4) + 1).sum().block_until_ready() == 10)

    caps = {"profile_min_free_bytes": 0, "profile_total_max_bytes": 1, "profile_max_bytes": 10 ** 9}
    db.trace_calls(ctx, caps, prof, "2k/A", calls, {"module_re": "decode"})
    db.trace_calls(ctx, caps, prof, "2k/B5", calls, {"module_re": "spec_decode"})
    db.trace_calls(ctx, dict(caps, profile_min_free_bytes=10 ** 18, profile_total_max_bytes=None), prof, "2k/A2",
                   calls, {})
    assert len(ran) == 3
    assert [t["arm"] for t in prof["traces"]] == ["2k/A"] and prof["traces"][0]["counts_ok"] is True
    assert prof["traces"][0]["files"][0]["object"] is None and not prof["traces"][0]["over_cap"]
    assert [s["arm"] for s in prof["skipped"]] == ["2k/B5", "2k/A2"]
    assert "profile_total_max_bytes" in prof["skipped"][0]["reason"] and "DR#30" in prof["skipped"][1]["reason"]


def test_profile_resolve_refuses_none_caps_and_launch_k_outside_ks(S):
    """Review of track bundle-cfg: profile_calls / profile_max_bytes / profile_min_free_bytes = None would pass the
    preflight and raise a TypeError in trace_calls AFTER the timed reps (crashing the run): refused at resolve; only
    profile_total_max_bytes may be None (no total cap). Unset profile_arms with the launch K not in ks names the real
    cause (not "profile_arms ... match no arm")."""
    g = S["ctx"]["run"]["gate"]
    rt, sc = S["cfg"].runtime, S["cfg"].spec
    for k in ("profile_calls", "profile_max_bytes", "profile_min_free_bytes"):
        with pytest.raises(ValueError, match=k):
            S6.resolve(dict(g, profile=True, **{k: None}), rt, sc)
    assert S6.resolve(dict(g, profile=True, profile_total_max_bytes=None), rt, sc)["profile_total_max_bytes"] is None
    with pytest.raises(ValueError, match="launch K 4 is not in ks"):
        S6.resolve(dict(g, profile=True, ks=[3]), rt, sc)
    assert S6.resolve(dict(g, profile=True, ks=[3], profile_arms=["2k/A"]), rt, sc)["profile_arms"] == ["2k/A"]


class _ProfSetup:
    def __init__(self, rooms, prefill_ok=True):
        self.rooms, self.prefill_ok, self.prefills = list(rooms), prefill_ok, 0

    def room(self):
        return self.rooms.pop(0) if len(self.rooms) > 1 else self.rooms[0]

    def prefill(self, *, next_prompt):
        assert next_prompt is False
        self.prefills += 1
        return self.prefill_ok


def test_profile_group_never_errors_the_group(monkeypatch):
    """Review of track bundle-cfg: profile_group runs inside run_group's try after the timed reps. An admission-like
    error of a profile call is now a `skipped` entry (the timed group keeps no `error`); a non-admission error still
    raises. After a re-prefill that fails, or still leaves no room for the calls (max_seq), the arm is skipped with a
    reason instead of running calls past max_seq."""
    group = {"name": "2k/b1", "ctx": "2k", "b": 1,
             "arms": [{"name": "A", "kind": "A", "K": None, "per_call": 8, "lanes": [0]},
                      {"name": "B3", "kind": "B", "K": 3, "per_call": 2, "lanes": [2]}]}
    sp = {"profile_arms": ["2k/A", "2k/B3"], "profile_calls": 2}
    ran = []

    def fake_arm(ctx, grp, sp_, setup, prof, arm, key, calls):
        if key == "2k/B3" and "raise" in ran:
            raise RuntimeError("RESOURCE_EXHAUSTED: profiler buffers")
        ran.append(key)

    monkeypatch.setattr(S6, "_profile_arm", fake_arm)
    log = {"profile": {"traces": [], "skipped": []}}
    S6.profile_group({}, group, sp, _ProfSetup([100]), log)                      # room enough: both run
    assert ran == ["2k/A", "2k/B3"] and log["profile"]["skipped"] == []
    ran.clear()
    st = _ProfSetup([1], prefill_ok=False)
    S6.profile_group({}, group, sp, st, log)                                    # re-prefill fails: skip, no calls
    assert ran == [] and st.prefills == 2
    assert [s["arm"] for s in log["profile"]["skipped"]] == ["2k/A", "2k/B3"]
    assert all("re-prefill" in s["reason"] for s in log["profile"]["skipped"])
    log = {"profile": {"traces": [], "skipped": []}}
    S6.profile_group({}, group, sp, _ProfSetup([1, 10, 100]), log)              # A: still 10 < 16 after prefill
    assert ran == ["2k/B3"] and "room 10 < 16" in log["profile"]["skipped"][0]["reason"]
    log = {"profile": {"traces": [], "skipped": []}}
    ran[:] = ["raise"]
    S6.profile_group({}, group, sp, _ProfSetup([100]), log)                     # admission-like: skipped, no raise
    assert log["profile"]["skipped"][0]["arm"] == "2k/B3" and "not admitted" in log["profile"]["skipped"][0]["reason"]

    def boom(*a, **k):
        raise ValueError("a real bug")
    monkeypatch.setattr(S6, "_profile_arm", boom)
    with pytest.raises(ValueError, match="real bug"):
        S6.profile_group({}, group, sp, _ProfSetup([100]), log)


def test_counts_ok_false_is_a_manifest_warning_and_breakdown_error(tmp_path):
    """A trace whose calls were not full / healthy (counts_ok false) has wrong per-step numbers: the manifest lists
    it under `warnings` and xprof_breakdown refuses it (exit 1, entry error) instead of dividing by n_steps."""
    db = S6._db()
    ctx = {"run": {"run_id": "cw", "paths": {"run_dir": str(tmp_path / "cw")}}, "rank": 0}
    prof = {"traces": [{"arm": "2k/B5", "counts_ok": False, "files": [], "bytes": 0, "over_cap": False,
                        "n_steps": 8, "module_re": "spec_decode"},
                       {"arm": "2k/A", "counts_ok": True, "files": [], "bytes": 0, "over_cap": False}],
            "skipped": []}
    man = json.loads(Path(db.write_manifest(ctx, prof, "spec_speed")).read_text(encoding="utf-8"))
    assert len(man["warnings"]) == 1 and man["warnings"][0].startswith("2k/B5: counts_ok false")
    xb = _script_mod("scripts/perf/xprof_breakdown.py", "s6_xprof_breakdown")
    out = tmp_path / "cw.json"
    assert xb.main([str(tmp_path / "cw" / "xprof_manifest-spec_speed.json"), "--out", str(out)]) == 1
    ent = {e["arm"]: e for e in json.loads(out.read_text(encoding="utf-8"))["entries"]}
    assert "counts_ok false" in ent["rank0/2k/B5"]["error"]
    assert "missing" in ent["rank0/2k/A"]["error"]                    # the other trace: ordinary path


def test_dry_run_composes_the_operator_command(tmp_path):
    """The operator command (gate:ladder + spec K=7 + the census skip) composes with --dry-run: run.json carries the
    spec, the ladder spec and the step list."""
    cmd = [sys.executable, "-m", "ergo_tpu", "launch", "--mode", "gate:ladder", "--verify", "standard",
           "--spec-json", '{"enabled":true,"k":7}', "--gate-json", "@configs/ladder_spec_speed.json",
           "--runtime-json", '{"compile_census_skip":["kv_copy","collectives"]}', "--run-id", "s6-dry", "--dry-run"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    out = p.stdout
    assert '"spec_speed"' in out and '"k": 7' in out and '"collectives"' in out and '"speed_prompts"' in out


SPEED_CORPUS_FROZEN = ROOT     # public release: the frozen SPEED_CORPUS (prompts/corpus/) is in the repo


@pytest.mark.skipif(not (ROOT / "fixtures" / "tokenizer").exists() or not SPEED_CORPUS_FROZEN.exists(),
                    reason="needs fixtures/tokenizer (gitignored)")
def test_b2_extra_prompt_rebuilds_from_the_pinned_corpus():
    """Provenance of the b2/2k set: scripts/make_spec_speed_prompts.py on the frozen corpus files (their shas
    = configs/ladder_spec_speed.json _source_sha) reproduces the base ladder exactly and, with extra {"2k": (2000,)},
    the extra prompt of configs/ladder_spec_2lane.json (_sha["b2/2k_extra"]): a later edit to V2Builder or
    SPEED_CORPUS that breaks reproducibility fails here."""
    s = importlib.util.spec_from_file_location("make_spec_speed_prompts", ROOT / "scripts" / "make_spec_speed_prompts.py")
    P = importlib.util.module_from_spec(s)
    s.loader.exec_module(P)  # type: ignore[union-attr]
    spd = json.loads((ROOT / "configs" / "ladder_spec_speed.json").read_text(encoding="utf-8"))
    lane = json.loads((ROOT / "configs" / "ladder_spec_2lane.json").read_text(encoding="utf-8"))
    res = P.build(ROOT / "fixtures" / "tokenizer", root=SPEED_CORPUS_FROZEN, extra={"2k": (2000,)})
    assert res["_source_sha"] == spd["_source_sha"]                     # the pinned corpus itself
    assert res["_sha"] == spd["_sha"] and res["_sha_all"] == spd["_sha_all"]    # base keys unchanged by extra
    assert res["speed_prompts"] == spd["speed_prompts"]
    assert res["_extra_sha"]["2k"] == lane["_sha"]["b2/2k_extra"] and res["_extra_lengths"]["2k"] == [2000]
    assert res["speed_prompts"]["2k"] + res["extra_prompts"]["2k"] == lane["speed_prompts_lanes"]["2"]["2k"]
    assert lane["speed_prompts"]["2k"] == spd["speed_prompts"]["2k"]
