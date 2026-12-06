"""Track spec-k-ctx: DSpark K by context (SpecConfig.k_by_ctx, SPEC-DECODE §4 "K by context") on the TINY spec setup
(tests/spec/spec_harness.py: TINY target + TINY draft, ring slack 8, S_max 128, 32 fake CPU devices, real programs).

- config: k_at / all_ks / JSON round trip; validate mutants (launch K not served, ctx not increasing, K > 7, K > ring
  slack, a spec_round collective override with several K).
- the measured preset configs/spec_kctx.json is re-derived here from the s6b-20261203-192659 numbers (r1 DSpark rows).
- HLO: an empty table builds exactly the single-K programs (lowered text equal, no extra program); a table K program
  == the single-K program of that K; compile_startup AOT-compiles every served K (DR#15) and they enter the HBM SUM set.
- every served K alone: greedy tokens == ordinary decode (oracle / random / always-wrong drafts, run to S_max).
- one lane crossing the 3 table edges mid-generation (K 7 -> 5 -> 4 -> 2): tokens == ordinary decode, and the final
  target KV (global [0, pos), local ring window slots) and draft context [0, pos) == the ordinary decode's state within
  bf16 numerics (R-row vs 1-row), with a shifted-by-one control far outside that tolerance.
- engine: the command carries K = k_at(max live ctx) (no "k" key without a table), switch at the edge, auto-off EMA
  crossing per context bucket (unit, synthetic stats incl. a K switch) and end to end (back-off starts at the edge).
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.config import SpecConfig
from ergo_tpu.runtime import observe
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine, _Pending
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

TABLE = ((50, 7), (64, 5), (88, 4), (128, 2))     # launch K = H.K = 4; a 41-token prompt crosses every edge
PRESET = Path(__file__).resolve().parents[2] / "configs" / "spec_kctx.json"
N_PROMPT, OFF, MAX_NEW = 41, 20, 128              # runs to S_max: 88 tokens (the G-S1 "edge" case)
KV_TOL = 0.125                                    # bf16: 8 ulps at |x| in [2, 4) (measured max 0.048, R vs 1 row)


def _ids():
    return H.prompt(N_PROMPT, off=OFF, step=(OFF % 11) + 3)


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    cfg = H.make_cfg(spec_extra={"k_by_ctx": TABLE})
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("kctx_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("kctx_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    hook = pg.build_programs(cfg, mesh, special, spec_draft_hook=H.table_hook, admit=False)
    prod = pg.build_programs(cfg, mesh, special, admit=False)
    ids = _ids()
    ref, st_ref = H.run_request(hook, cfg, mesh, w, ids, max_new=MAX_NEW, spec=False)
    assert ref.reason == 2 and N_PROMPT + len(ref.tokens) == cfg.runtime.max_seq + 1, (ref.reason, len(ref.tokens))
    return dict(cfg=cfg, mesh=mesh, w=w, special=special, hook=hook, prod=prod, ids=ids, ref=ref,
                ref_state=_state_np(st_ref))


def _state_np(st):
    kv = {f: [np.asarray(x, np.float32) for x in getattr(st.kv, f)]
          for f in ("local_k", "local_v", "global_k", "global_v")}
    kv["dkv_k"] = [np.asarray(x, np.float32) for x in st.dkv.k]
    kv["dkv_v"] = [np.asarray(x, np.float32) for x in st.dkv.v]
    kv["pos"] = np.asarray(st.pos)
    return kv


def _arg(S, mode):
    cfg, mesh = S["cfg"], S["mesh"]
    if mode == "oracle":
        return H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {0: S["ids"] + S["ref"].tokens}))
    if mode == "wrong":
        return H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {0: S["ids"] + S["ref"].tokens}, shift=1))
    return H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {}, rand_seed=5))


def _run(S, kfn, mode, n_rounds):
    """Prefill lane 0, then spec calls of `n_rounds` rounds at K = kfn(ctx), ctx = prompt + generated at dispatch
    (the engine's rule). -> (tokens, reason, [(ctx, K)], {K: tau histogram}, final state)."""
    cfg, mesh, w, progs = S["cfg"], S["mesh"], S["w"], S["hook"]
    arg = _arg(S, mode)
    st = progs.init_state()
    st, tok, fin, reason = H.prefill(progs, cfg, mesh, w, st, S["ids"], 0, max_new=MAX_NEW)
    toks, klog, stats = [tok], [], {}
    while not fin:
        ctx = len(S["ids"]) + len(toks)
        k = int(kfn(ctx))
        klog.append((ctx, k))
        inp = pg.make_spec_decode_input(mesh, cfg, lanes=[0, 1, 2, 3][:1], n_rounds=n_rounds)
        st, o = progs.spec_program(k, 1)(w, st, inp, arg)
        assert bool(pg.read_replicated(o.health))
        sr = pg.read_replicated(o.spec_stats)
        assert sr.shape == (cfg.runtime.batch_lanes, k + 1)
        stats[k] = stats.get(k, 0) + sr[0]
        c = int(pg.read_replicated(o.counts)[0])
        row = pg.read_replicated(o.tokens)[0]
        assert (row[:c] >= 0).all() and (row[c:] == -1).all()
        toks += [int(t) for t in row[:c]]
        fin = bool(pg.read_replicated(o.finished)[0])
        reason = int(pg.read_replicated(o.finish_reason)[0])
        assert len(klog) < 200
    return toks, reason, klog, stats, st


# ------------------------------------------------------------------------------------------------ config
def test_k_table_config():
    sp = SpecConfig.from_json({"enabled": True, "k": 4, "k_by_ctx": [list(x) for x in TABLE]})
    assert sp.k_by_ctx == TABLE and sp.all_ks() == (2, 4, 5, 7)
    assert [sp.k_at(c) for c in (0, 50, 51, 64, 65, 88, 89, 128, 10 ** 6)] == [7, 7, 5, 5, 4, 4, 2, 2, 2]
    assert SpecConfig.from_json(json.loads(json.dumps(sp.to_json()))) == sp
    one = SpecConfig(k=5)
    assert one.k_by_ctx == () and one.all_ks() == (5,) and one.k_at(10 ** 6) == 5
    good = H.make_cfg(spec_extra={"k_by_ctx": TABLE})
    rep = lambda c, **kw: dataclasses.replace(c, spec=dataclasses.replace(c.spec, **kw))  # noqa: E731
    mutants = {
        "launch K not served": (rep(good, k=3), "not in k_by_ctx"),
        "ctx not increasing": (rep(good, k_by_ctx=((64, 4), (50, 7))), "increasing ctx_max"),
        "K = 8": (rep(good, k_by_ctx=((50, 8), (128, 4))), "increasing ctx_max"),
        "K > ring slack": (H.unvalidated(good, local_ring_slack=6), "local_ring_slack 6 < k 7"),
        "draft slack": (rep(good, draft_ring_slack=6), "draft_ring_slack < k"),
        "override x several K": (rep(good, collective_table=(("spec_round", (("all-gather", 3),)),)),
                                 "measure per K first"),
    }
    for name, (cfg, msg) in mutants.items():
        with pytest.raises(ValueError, match=msg):
            cfg.validate(device_count=32)
    # one K in the table: the measured override stays allowed
    rep(good, k_by_ctx=((128, 4),), collective_table=(("spec_round", (("all-gather", 3),)),)).validate(device_count=32)


# Measured, v4-64 run s6b-20261203-192659 (notes/r1-tpu-results.md DSpark G-S6 re-run, MXFP8 fused ON): ordinary
# b1 step slope (A, spec-enabled decode) 21.48 ms; per bucket and K: L, round slope ms, wall tok/s; the gate's printed
# wall break-even of the best K per bucket.
STEP_MS = 21.48
MEAS = {"2k": {4: (3.05, 33.4, 88.7), 5: (3.43, 35.2, 92.1), 7: (3.69, 38.9, 88.1)},
        "32k": {4: (2.52, 35.4, 73.0), 5: (2.74, 37.5, 69.1), 7: (2.86, 41.8, 64.9)}}
WALL_BE = {"2k": 1.646, "32k": 1.625}
# kctx-20261204-005113 (GO under notes/spec-k-ctx-handover.md): measured wall break_even_by_k of the served K;
# the go rule sets break_even = max(preset, measured) rounded UP to 3 dp
KCTX_BE = {"2k": 1.6484935613018792, "32k": 1.6331401483805341}
CTX_MEASURED = {"2k": (2100, 2100 + 256 + 48), "32k": (30720, 30720 + 192 + 48)}   # prompt .. + n_gen + 1 call


def test_preset_is_the_measured_derivation():
    """configs/spec_kctx.json == the derivation in SPEC-DECODE §4 "K by context" (step function, no interpolation):
    K = the wall-clock best K of each measured bucket; edge 4096 just above the 2K bucket's measured span (the lower
    regret K, K4, everywhere the 2K numbers do not cover); break-even = max(device round/step, wall) of the served K
    over the measured contexts it covers (the 2K step for 32K too: conservative, the 32K step is >= it)."""
    raw = json.loads(PRESET.read_text(encoding="utf-8"))
    sp = SpecConfig.from_json(raw)
    best = {c: max(m, key=lambda k: m[k][2]) for c, m in MEAS.items()}
    assert best == {"2k": 5, "32k": 4}
    assert sp.enabled and sp.k == best["2k"] and sp.k_by_ctx == ((4096, 5), (32768, 4))
    assert CTX_MEASURED["2k"][1] <= 4096 < CTX_MEASURED["32k"][0]
    assert all(sp.k_at(n) == best[c] for c, span in CTX_MEASURED.items() for n in span)
    dev = {c: {k: r / STEP_MS for k, (_, r, _) in m.items()} for c, m in MEAS.items()}
    # regret of one K everywhere (wall tok/s vs the bucket's best): K4 3.7 % at 2K, K5 5.3 % at 32K -> K4 past 2K
    regret = {k: max(1 - MEAS[c][k][2] / MEAS[c][best[c]][2] for c in MEAS) for k in (4, 5)}
    assert regret[4] < regret[5]
    be1 = max(dev["2k"][5], WALL_BE["2k"])
    be2 = max(dev["2k"][4], dev["32k"][4], WALL_BE["32k"])
    assert (round(be1, 3), round(be2, 3)) == (1.646, 1.648)               # the s6b preset
    up = lambda x: math.ceil(x * 1000 - 1e-9) / 1000
    be1, be2 = max(round(be1, 3), up(KCTX_BE["2k"])), max(round(be2, 3), up(KCTX_BE["32k"]))
    assert sp.break_even == ((4096, be1), (32768, be2)) == ((4096, 1.649), (32768, 1.648))
    # the served K pays at both measured contexts with margin (L / break-even >= 1.5)
    for c, span in CTX_MEASURED.items():
        k = sp.k_at(span[0])
        assert MEAS[c][k][0] / sp.break_even_at(span[0]) >= 1.5
    cfg = H.make_cfg(spec_extra={kk: v for kk, v in raw.items() if kk != "enabled"})       # validates (slack 8)
    assert cfg.spec.all_ks() == (4, 5)


# ------------------------------------------------------------------------------------------------ programs / HLO
def _spec_text(progs, cfg, mesh, w, k):
    st = progs.init_state()
    return progs.spec_program(k, 1).lower(w, st, pg.abstract_spec_input(cfg, mesh, 1)).as_text()


def test_empty_table_is_the_single_k_program(S):
    cfg_t, mesh, w = S["cfg"], S["mesh"], S["w"]
    cfg_1 = dataclasses.replace(cfg_t, spec=dataclasses.replace(cfg_t.spec, k_by_ctx=()))
    cfg_1.validate(device_count=32)
    p1 = pg.build_programs(cfg_1, mesh, S["special"], admit=False)
    assert p1.spec_decode_k == {} and cfg_1.spec.all_ks() == (4,)
    # launch K: the same program with or without a table (decode too)
    assert _spec_text(p1, cfg_1, mesh, w, 4) == _spec_text(S["prod"], cfg_t, mesh, w, 4)
    st = p1.init_state()
    assert p1.decode[1].lower(w, st, pg.abstract_decode_input(cfg_1, mesh, 1)).as_text() == \
        S["prod"].decode[1].lower(w, st, pg.abstract_decode_input(cfg_t, mesh, 1)).as_text()
    # a table K == the single-K program of that K; K matters (K2 != K4)
    cfg_7 = dataclasses.replace(cfg_1, spec=dataclasses.replace(cfg_1.spec, k=7))
    p7 = pg.build_programs(cfg_7, mesh, S["special"], admit=False)
    t7 = _spec_text(S["prod"], cfg_t, mesh, w, 7)
    assert t7 == _spec_text(p7, cfg_7, mesh, w, 7) and t7 != _spec_text(S["prod"], cfg_t, mesh, w, 4)
    assert S["prod"].spec_program(7, 1).name == "spec_decode_b1_k7"
    assert S["prod"].spec_program(None, 1) is S["prod"].spec_decode[1]
    with pytest.raises(ValueError, match="not a served K"):
        S["prod"].spec_program(3, 1)
    # census: each K program carries its own §3 collective count (all-gather 1 + 1 + K)
    for k in cfg_t.spec.all_ks():
        assert S["prod"].spec_program(k, 1).census["collectives"]["all-gather"] == 2 + k


def test_compile_startup_compiles_every_served_k(S):
    cfg, mesh = S["cfg"], S["mesh"]
    progs = pg.build_programs(cfg, mesh, S["special"], admit=False)
    st = progs.init_state()
    progs.compile_startup(S["w"], st)
    names = set(progs.compiled_programs())
    assert {f"spec_decode_b1_k{k}" for k in cfg.spec.all_ks()} <= names, names
    assert "decode_b1" in names


# ------------------------------------------------------------------------------------------------ greedy == ordinary
@pytest.mark.parametrize("k", [2, 4, 5, 7])
def test_every_k_greedy_equals_ordinary(S, k):
    ref = S["ref"]
    for mode in ("oracle", "random", "wrong"):
        toks, reason, klog, stats, _ = _run(S, lambda ctx: k, mode, S["cfg"].spec.rounds_per_call)
        assert toks == ref.tokens and reason == ref.reason, (k, mode)
        st = stats[k]
        if mode == "oracle":
            assert st[k] >= st.sum() - 1, st          # tau = K every full round (the S_max edge cuts the last)
        if mode == "wrong":
            assert st[0] == st.sum(), st              # tau = 0 every round


@pytest.mark.parametrize("mode", ["oracle", "random"])
def test_lane_crossing_contexts_keeps_kv_and_draft_ring(S, mode):
    cfg = S["cfg"]
    toks, reason, klog, stats, st = _run(S, cfg.spec.k_at, mode, 2)
    assert toks == S["ref"].tokens and reason == S["ref"].reason
    ks = [k for _, k in klog]
    assert ks == [cfg.spec.k_at(c) for c, _ in klog]
    seq = [k for i, k in enumerate(ks) if i == 0 or ks[i - 1] != k]
    assert seq == [7, 5, 4, 2], klog                # every edge crossed mid-generation, in order
    got, ref = _state_np(st), S["ref_state"]
    p = int(got["pos"][0])
    assert p == int(ref["pos"][0]) == cfg.runtime.max_seq
    W, slots = cfg.model.local_attention_window, got["local_k"][0].shape[2]
    win = np.arange(p - W, p) % slots
    n = 0
    for f in ("global_k", "global_v", "local_k", "local_v", "dkv_k", "dkv_v"):
        for a, b in zip(ref[f], got[f]):
            idx = win if f.startswith("local") else np.arange(p)
            x, y = a[:, 0][:, idx], b[:, 0][:, idx]
            assert float(np.abs(x - y).max()) <= KV_TOL, (f, float(np.abs(x - y).max()))
            if not f.startswith("local"):           # control: one position off is far outside the tolerance
                assert float(np.abs(x[:, 1:] - y[:, :-1]).max()) > 8 * KV_TOL, f
            assert np.array_equal(a[:, 1:], b[:, 1:]), f      # the other lanes are untouched
            n += 1
    assert n == 2 * (len(ref["global_k"]) + len(ref["local_k"]) + len(ref["dkv_k"]))


# ------------------------------------------------------------------------------------------------ engine
def _engine(S, cfg, pipelined=False, counts=None, hook_mode=None):
    """hook_mode ("oracle"/"rand"): the test draft-hook programs; spec calls get the _arg(S, hook_mode) table."""
    if hook_mode is not None:
        progs = S["hook"]
    else:
        progs = S["prod"] if cfg is S["cfg"] else pg.build_programs(cfg, S["mesh"], S["special"], admit=False)
    eng = Engine(cfg, progs, S["w"], None, mesh=S["mesh"], pipelined=pipelined, metrics=observe.Metrics())
    cmds = []
    run = eng.executor.run
    arg = _arg(S, hook_mode) if hook_mode is not None else None

    def run_hook(cmd):
        if arg is None or cmd["op"] != "spec_decode":
            return run(cmd)
        ex = eng.executor
        inp = pg.make_spec_decode_input(ex.mesh, ex.cfg, lanes=cmd["lanes"], n_rounds=int(cmd["n_rounds"]),
                                        cancel=cmd.get("cancel") or ())
        ex.state, out = ex.programs.spec_program(cmd.get("k"), int(cmd["b"]))(ex.weights, ex.state, inp, arg)
        return out

    def spy(cmd):
        cmds.append(dict(cmd))
        out = run_hook(cmd)
        if counts is not None and cmd["op"] in ("decode", "spec_decode"):
            counts.append(np.asarray(out.counts))      # test-side read: the real tokens per lane of this call
        return out
    eng.executor.run = spy
    return eng, cmds


def _eng_ref(S):
    """The ordinary greedy tokens the engine must emit: it caps max_new at S_max - prompt (Engine._prefill)."""
    return S["ref"].tokens[: S["cfg"].runtime.max_seq - N_PROMPT]


def _drain(eng, h, max_steps=400):
    for _ in range(max_steps):
        if h.done.is_set():
            break
        eng.step()
    assert h.done.is_set()
    toks, last = [], None
    while not h._q.empty():
        ev = h._q.get()
        toks.extend(ev.token_ids)
        last = ev
    assert last.finished and last.error is None
    return toks


def test_engine_k_switch_at_the_boundary(S):
    cfg = S["cfg"]
    eng, cmds = _engine(S, cfg)
    h = eng.submit(GenerationRequest("a", tuple(S["ids"]), MAX_NEW, temperature=0.0))
    toks = _drain(eng, h)
    assert toks == _eng_ref(S)
    spec_cmds = [c for c in cmds if c["op"] == "spec_decode"]
    assert spec_cmds and [c["k"] for c in spec_cmds] == [k for _, k in eng.spec_k_log]
    assert all(k == cfg.spec.k_at(c) for c, k in eng.spec_k_log)
    ctxs = [c for c, _ in eng.spec_k_log]
    for edge, k_lo in ((50, 7), (64, 5), (88, 4)):      # the last call at or below the edge vs the first past it
        lo = max(i for i, c in enumerate(ctxs) if c <= edge)
        assert eng.spec_k_log[lo][1] == k_lo and eng.spec_k_log[lo + 1][1] != k_lo
    by_k = {k: eng.metrics.get("ergo_spec_calls_by_k_total", k=k) for k in cfg.spec.all_ks()}
    assert sum(by_k.values()) == len(spec_cmds) and all(v > 0 for v in by_k.values()), by_k
    # no table: the command stream has no "k" (the launch K program, as before this track)
    cfg_1 = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k_by_ctx=()))
    eng1, cmds1 = _engine(S, cfg_1)
    h1 = eng1.submit(GenerationRequest("b", tuple(S["ids"][:20]), 12, temperature=0.0))
    _drain(eng1, h1)
    assert all("k" not in c for c in cmds1) and {k for _, k in eng1.spec_k_log} == {4}


@pytest.mark.parametrize("mode", ["oracle", "prod"])
def test_engine_k_pipelined_never_lags_the_real_position(S, mode):
    """Engine default (pipelined=True, the serve path): call n+1 is dispatched before call n is read, so h.generated
    is one call behind. K must come from an upper bound of the real position (never below it), else K switches one
    call late at every edge (review: real ctx 58 ran K7, 66 ran K5, 91 ran K4). Tokens equal ordinary decode.
    oracle drafts (full acceptance): the bound is exact, every K of the table runs exactly at its contexts; prod
    programs (TINY draft, ~0 acceptance): the bound is above the real position by at most the in-flight maximum."""
    # few rounds per call (the compiled maximum is the cap, n_rounds is a runtime input) -> many calls per edge
    cfg = dataclasses.replace(S["cfg"], spec=dataclasses.replace(S["cfg"].spec,
                                                                 rounds_per_call=1 if mode == "oracle" else 2))
    counts = []
    eng, cmds = _engine(S, cfg, pipelined=True, counts=counts, hook_mode="oracle" if mode == "oracle" else None)
    h = eng.submit(GenerationRequest("p", tuple(S["ids"]), MAX_NEW, temperature=0.0))
    toks = _drain(eng, h)
    eng._drain()
    assert toks == _eng_ref(S)
    calls = [c for c in cmds if c["op"] in ("decode", "spec_decode")]
    assert len(calls) == len(counts)
    pos, real, cap, prev_max = N_PROMPT + 1, [], N_PROMPT + len(_eng_ref(S)), 0
    for c, n in zip(calls, counts):         # real position when each call starts on device; in-flight maximum
        if c["op"] == "spec_decode":
            real.append((pos, prev_max, c))
        pos += int(n[h.lane])
        prev_max = c["n_rounds"] * (c["k"] + 1) if c["op"] == "spec_decode" else c["n_steps"]
    log = list(eng.spec_k_log)
    assert len(real) == len(log) >= 6
    for (r, pm, c), (ctx, k) in zip(real, log):
        assert k == c["k"] == cfg.spec.k_at(ctx)
        assert r <= ctx <= min(r + pm, cap), (r, ctx, log)              # an upper bound, at most one call ahead
    late = [(r, k) for (r, _, _), (_, k) in zip(real, log) if k > cfg.spec.k_at(r)]
    assert not late, late                                             # the table only lowers K with ctx
    if mode == "oracle":
        assert [ctx for ctx, _ in log] == [r for r, _, _ in real], (log, real)   # exact: every call emitted its max
        assert {k for _, k in log} == set(cfg.spec.all_ks())


def test_engine_auto_off_ema_crossing_unit(S):
    """EMA of L (alpha 0.25) against break_even_at(ctx): L 3.0, 3.0, then 1.2 per call -> EMA 3.0, 3.0, 2.55, 2.2125,
    1.959, 1.770, 1.627: below 1.646 at call 6 (ctx bucket <= 100), still above 1.6 there (bucket > 100: back-off one
    call later at 1.520). The calls alternate K 5 / 4 (stats rows of K+1): the EMA is per lane across K switches."""
    def stats_for(L, K):                     # 5 rounds per call: L 3.0 = tau 2 x5; L 1.2 = tau 0 x4 + tau 1 x1
        row = np.zeros((4, K + 1), np.int32)
        if L == 3.0:
            row[0, 2] = 5
        else:
            row[0, 0], row[0, 1] = 4, 1
        return row
    Ls = [3.0, 3.0] + [1.2] * 6
    for ctx, expect in ((90, 6), (110, 7)):
        sp = dataclasses.replace(S["cfg"].spec, break_even=((100, 1.646), (128, 1.6)), backoff_calls=3,
                                 ema_alpha=0.25)
        cfg = dataclasses.replace(S["cfg"], spec=sp)
        eng, _ = _engine(S, cfg)
        hit = None
        for i, L in enumerate(Ls):
            K = 5 if i % 2 == 0 else 4
            st = stats_for(L, K)
            assert observe.spec_stats_summary(st[0])["L"] == pytest.approx(L)
            p = _Pending(out=None, snapshot={0: object()}, t_dispatch=time.perf_counter(), b=1, op="spec_decode",
                         ctx={0: ctx}, k=K)
            eng._spec_account(p, np.array([int(L * 5), 0, 0, 0]), st, 5)
            if eng._spec_backoff[0]:
                hit = i
                break
        assert hit == expect, (ctx, hit)
        assert eng._spec_backoff[0] == 3 and eng.metrics.get("ergo_spec_backoff_total") == 1


def test_engine_auto_off_starts_at_the_context_edge(S):
    """break_even 0 (never off) up to ctx 56, 10 (always off) past it: spec calls until the first call past 56, then
    exactly backoff_calls ordinary calls, then a spec probe; tokens == ordinary decode throughout."""
    sp = dataclasses.replace(S["cfg"].spec, break_even=((56, 0.0), (128, 10.0)), backoff_calls=2)
    cfg = dataclasses.replace(S["cfg"], spec=sp)
    cfg.validate(device_count=32)
    eng, cmds = _engine(S, cfg)
    h = eng.submit(GenerationRequest("a", tuple(S["ids"]), MAX_NEW, temperature=0.0))
    toks = _drain(eng, h)
    assert toks == _eng_ref(S)
    ops = [c["op"] for c in cmds if c["op"] in ("spec_decode", "decode")]
    ctxs = [c for c, _ in eng.spec_k_log]
    first_past = next(i for i, c in enumerate(ctxs) if c > 56)
    assert ops[:first_past + 1] == ["spec_decode"] * (first_past + 1)          # no back-off at ctx <= 56
    assert ops[first_past + 1:first_past + 4] == ["decode", "decode", "spec_decode"], ops
    assert eng.metrics.get("ergo_spec_backoff_total") >= 1


def test_spec_speed_k_ctx_check_report():
    """scripts/tpu/spec_speed.k_ctx_check (report only, no bar): the preset against a verdict shaped like s6b's."""
    import importlib.util
    import sys
    name = "ergo_gate_spec_speed"
    if name not in sys.modules:
        s = importlib.util.spec_from_file_location(name, PRESET.parents[1] / "scripts" / "tpu" / "spec_speed.py")
        m = importlib.util.module_from_spec(s)
        sys.modules[name] = m
        s.loader.exec_module(m)
    S6 = sys.modules[name]
    sp = SpecConfig.from_json(json.loads(PRESET.read_text(encoding="utf-8")))
    v = {"by_ctx": {
        "2k": {"ctx_len": 2100, "best_k": 5, "best_speedup": 2.02, "speedups": {4: 1.95, 5: 2.02, 7: 1.93},
               "break_even_by_k": {4: 1.58, 5: 1.646, 7: 1.80}},
        "32k": {"ctx_len": 30720, "best_k": 4, "best_speedup": 1.63, "speedups": {4: 1.63, 5: 1.54, 7: 1.45},
                "break_even_by_k": {4: 1.625, 5: 1.75, 7: 1.95}}}}
    out = S6.k_ctx_check(v, sp)
    assert out["2k"]["served_k"] == 5 and out["32k"]["served_k"] == 4
    assert out["2k"]["agrees"] and out["32k"]["agrees"] and out["2k"]["served_over_best"] == 1.0
    v["by_ctx"]["32k"].update(best_k=5, best_speedup=1.70, speedups={4: 1.63, 5: 1.70})
    out = S6.k_ctx_check(v, sp)
    assert not out["32k"]["agrees"] and out["32k"]["served_over_best"] == pytest.approx(1.63 / 1.70)
    one = SpecConfig(enabled=True, k=5)          # no table: spec.k everywhere, no configured break-even
    assert S6.k_ctx_check(v, one)["32k"]["served_k"] == 5 and not S6.k_ctx_check(v, one)["2k"]["agrees"]
