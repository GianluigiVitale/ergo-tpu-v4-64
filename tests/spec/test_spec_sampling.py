"""SPEC-DECODE §8 G-S4 (c) and the S4 program / engine wiring (docs/GATES.md v2.4 §9), TINY on 32 fake CPU devices.

- test_e2e_first_two_tokens_law: `spec.sampling` spec_decode[16] vs decode[16] from the SAME fixed prefix (prompt +
  the prefill's sampled anchor; lanes reset to the post-prefill scalars per batch of seeds: rows >= pos are never
  read before they are rewritten, SPEC §5), top_p 0.9, strict thinking open, sample_candidates 4 per chip
  (exact nucleus path reachable): joint law of the first 2 decoded tokens over 4000 seeds per arm, chi^2
  homogeneity on the pooled top-20 pairs + other, p > 1e-3; mid sequence and the S_max edge (K_eff = 2 < K) at
  T 1.0, and mid sequence at T 0.7 (review spec-s4 W1: the per-lane temperature must reach the verify target law;
  at T 1 a "verify every sampling lane at T 1" wiring bug is invisible). Must-FAIL controls: the same judge against
  the ordinary arm at another temperature (T 0.7 for the T 1 cases; T 1.0 for the T 0.7 case = the law the W1
  wiring mutant emits), and the W1 mutant itself (programs._verify_row_temp swapped) at T 0.7.
- greedy lanes of a sampling program emit exactly the greedy spec program's tokens (G-S1 carries over), mixed
  greedy + sampling lanes in one spec_decode[4] call; the S4 collective table == the compiled TINY program
  (the program's own census asserts it at compile; +1 all-reduce FAILS); spec.sampling false keeps today's program.
- engine: with spec.sampling a sampling request takes spec_decode (false: ordinary decode, test_spec_engine).
"""
from __future__ import annotations

import dataclasses
from collections import Counter

import numpy as np
import pytest

import jax.numpy as jnp

from ergo_tpu.runtime import observe
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine
from ergo_tpu.runtime.engine_api import GenerationRequest
from ergo_tpu.runtime.spec_gates_s5 import chi2_homogeneity
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

P_BAR = 1e-3
N_SEEDS = 4000
N_MUT = 2000
B = 16
TOP_P = 0.9
SCALARS = ("pos", "last_token", "live", "generated", "max_new", "temperature", "top_p", "seed", "thinking",
           "think_len")


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    cfg = H.make_cfg(spec_extra={"sampling": True, "lane_buckets": (1, 4, B), "max_lanes": B}, batch_lanes=B,
                     decode_lane_buckets=(1, 4, B), sample_candidates_per_chip=4)
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("samp_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("samp_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    return dict(cfg=cfg, mesh=mesh, w=w, special=special, progs=progs, st=st, ds=ds)


def _prefix_state(S, ids, *, max_new, T):
    """Every lane prefilled with the same prompt and prefill seed (same anchor) at temperature T -> (state, host
    scalars incl. T, anchor)."""
    cfg, mesh, w, progs = S["cfg"], S["mesh"], S["w"], S["progs"]
    st = progs.init_state()
    anchors = set()
    for lane in range(B):
        st, tok, fin, _ = H.prefill(progs, cfg, mesh, w, st, ids, lane, max_new=max_new, thinking_open=True,
                                    temperature=T, top_p=TOP_P, seed=99)
        assert not fin
        anchors.add(tok)
    assert len(anchors) == 1
    return st, {f: np.array(pg.read_replicated(getattr(st, f))) for f in SCALARS}, anchors.pop()


def _restore(S, st, snap, seeds, temp=None):
    vals = {f: np.array(snap[f]) for f in SCALARS}
    vals["seed"] = np.asarray(seeds, np.uint32)
    if temp is not None:
        vals["temperature"] = np.full(B, temp, np.float32)
    return dataclasses.replace(st, **{f: pg._put_replicated(S["mesh"], vals[f]) for f in SCALARS})


def _first_two(S, ids, *, spec: bool, max_new: int, T: float, temp=None, n=N_SEEDS, spec_progs=None):
    """`T`: prefill (anchor) and lane temperature; `temp` overrides the lane temperature after the prefix (control
    arms); `spec_progs`: another build's spec_decode (wiring mutant), same cfg / state layout."""
    cfg, mesh, w, progs = S["cfg"], S["mesh"], S["w"], S["progs"]
    st, snap, anchor = _prefix_state(S, ids, max_new=max_new, T=T)
    pairs, rounds_tau, fb = [], Counter(), 0
    lanes = list(range(B))
    for j in range(n // B):
        st = _restore(S, st, snap, [1 + j * B + i for i in range(B)], temp)
        if spec:
            inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=2)
            st, o = (spec_progs or progs).spec_decode[B](w, st, inp)
            stats = pg.read_replicated(o.spec_stats)
            for row in stats:
                rounds_tau.update({t: int(c) for t, c in enumerate(row) if c})
            fb += int(pg.read_replicated(o.residual_fallback).sum())
        else:
            inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=2)
            st, o = progs.decode[B](w, st, inp)
        assert bool(pg.read_replicated(o.health))
        toks, cnt = pg.read_replicated(o.tokens), pg.read_replicated(o.counts)
        for i in range(B):
            c = int(cnt[i])
            assert c >= 1
            t1, t2 = int(toks[i, 0]), int(toks[i, 1]) if c >= 2 else -1
            pairs.append(t1 * 1000 + (t2 if t2 >= 0 else 999))
    return pairs, anchor, rounds_tau, fb


# name -> (prompt, max_new, T, control temperature of the ordinary arm)
CASES = {"mid": (H.prompt(40, off=20, step=9), 40, 1.0, 0.7), "edge": (H.prompt(125, off=31, step=5), 3, 1.0, 0.7),
         "mid_t07": (H.prompt(40, off=20, step=9), 40, 0.7, 1.0)}
_ORDINARY: dict = {}         # case -> (ordinary-arm pairs, anchor): reused by the wiring-mutant test
FIRST, SECOND = (lambda x: x // 1000), (lambda x: x % 1000)


def _judge(a, b) -> dict:
    """joint first-2 law + the two per-position marginals (TINY's law is flat: top-20 pairs ~4 % of the mass, the
    marginals bin more of it) -> {name: chi2 result}."""
    return {"joint": chi2_homogeneity(a, b), "first": chi2_homogeneity([FIRST(x) for x in a], [FIRST(x) for x in b]),
            "second": chi2_homogeneity([SECOND(x) for x in a], [SECOND(x) for x in b])}


def _ordinary(S, case, n=N_SEEDS):
    if case not in _ORDINARY:
        ids, max_new, T, _ = CASES[case]
        b, anc, _, _ = _first_two(S, ids, spec=False, max_new=max_new, T=T, n=n)
        _ORDINARY[case] = (b, anc)
    return _ORDINARY[case]


@pytest.mark.parametrize("case", sorted(CASES))
def test_e2e_first_two_tokens_law(S, case):
    ids, max_new, T, T_ctl = CASES[case]
    assert S["cfg"].runtime.max_seq == 128
    a, anc_a, taus, fb = _first_two(S, ids, spec=True, max_new=max_new, T=T)
    b, anc_b = _ordinary(S, case)
    assert anc_a == anc_b and len(a) == len(b) == N_SEEDS
    for name, t in _judge(a, b).items():
        assert t["p"] > P_BAR, (name, t)
    assert fb == 0
    # the test exercises accepted drafts and both cut-offs: some rounds accept >= 1 draft
    assert taus[0] > 0 and sum(c for k, c in taus.items() if k >= 1) > 0, taus
    if case == "edge":                         # K_eff = 2 at pos = S_max - 3: tau never exceeds 2 in round 1
        assert max(taus) <= 2, taus
    # must-FAIL control: the same judge against the ordinary arm at another temperature (same prefix)
    c, _, _, _ = _first_two(S, ids, spec=False, max_new=max_new, T=T, temp=T_ctl, n=N_SEEDS // 2)
    tc = _judge(a, c)
    assert min(x["p"] for x in tc.values()) < P_BAR, tc


def test_e2e_mutant_verify_at_t1_fails(S, monkeypatch):
    """Must-FAIL wiring mutant (review spec-s4 W1): every sampling lane verifies at T 1 (row_temp = repeat(temp > 0))
    while its drafts follow Q at the lane's T 0.7. Block verification is lossless for any draft law, so the mutant
    emits the T 1 law; the T 0.7 judge of test_e2e_first_two_tokens_law[mid_t07] must FAIL it (it passes every T 1
    case). The real wiring is the same judge's PASS above."""
    monkeypatch.setattr(pg, "_verify_row_temp",
                        lambda temp, R: jnp.repeat(jnp.where(temp > 0, 1.0, 0.0), R).astype(jnp.float32))
    progs_m = pg.build_programs(S["cfg"], S["mesh"], S["special"], admit=False)
    ids, max_new, T, _ = CASES["mid_t07"]
    a, anc_a, _, _ = _first_two(S, ids, spec=True, max_new=max_new, T=T, n=N_MUT, spec_progs=progs_m)
    b, anc_b = _ordinary(S, "mid_t07")
    assert anc_a == anc_b
    t = _judge(a, b)
    assert min(x["p"] for x in t.values()) < P_BAR, t


def test_greedy_lanes_of_a_sampling_program_match_greedy(S, tmp_path_factory):
    """spec.sampling = True: greedy lanes (T = 0) keep the greedy chain and accept -> the same tokens as the
    greedy-only spec program and the non-spec decode (G-S1 carries over); mixed greedy + sampling lanes in one call."""
    cfg, mesh, w, progs = S["cfg"], S["mesh"], S["w"], S["progs"]
    cfg_g = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, sampling=False))
    progs_g = pg.build_programs(cfg_g, mesh, S["special"], admit=False)
    ids = H.prompt(30, off=20, step=7)
    a, _ = H.run_request(progs, cfg, mesh, w, ids, max_new=48, spec=True)
    g, _ = H.run_request(progs_g, cfg_g, mesh, w, ids, max_new=48, spec=True)
    d, _ = H.run_request(progs, cfg, mesh, w, ids, max_new=48, spec=False)
    assert a.tokens == g.tokens and len(a.tokens) == 48            # bitwise: the same greedy program path
    H.check_greedy(cfg, mesh, w.target, S["special"], ids, d, a, label="sampling-program greedy lane")   # G-S1 rule
    # mixed lanes in one spec_decode[4]: lane 0 greedy, lanes 1-3 sampling
    st = progs.init_state()
    st, tok, _, _ = H.prefill(progs, cfg, mesh, w, st, ids, 0, max_new=48)
    toks = {0: [tok]}
    for lane in (1, 2, 3):
        st, t_, _, _ = H.prefill(progs, cfg, mesh, w, st, H.prompt(20 + lane, off=lane * 13), lane, max_new=48,
                                 temperature=1.0, top_p=0.95, seed=lane)
        toks[lane] = [t_]
    fin = False
    while not fin:
        st, o = progs.spec_decode[4](w, st, pg.make_spec_decode_input(mesh, cfg, lanes=[0, 1, 2, 3], n_rounds=8))
        c = pg.read_replicated(o.counts)
        rows = pg.read_replicated(o.tokens)
        for lane in toks:
            toks[lane] += [int(x) for x in rows[lane][: int(c[lane])]]
        fin = bool(pg.read_replicated(o.finished)[0])
    assert toks[0] == g.tokens
    assert all(len(toks[lane]) > 1 for lane in (1, 2, 3))


def test_sampling_collective_table_is_the_compiled_census(S):
    from ergo_tpu.runtime import hlo_checks as hc
    cfg, mesh, w, progs = S["cfg"], S["mesh"], S["w"], S["progs"]
    table = pg.spec_collective_table(cfg)
    cfg_g = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, sampling=False))
    tg = pg.spec_collective_table(cfg_g)
    # sampling adds the [R, 2] psum + the 8 key-search psums (TINY: k 4 < V/C 16) + the residual gather
    assert table["spec_round"]["all-reduce"] == tg["spec_round"]["all-reduce"] + 9
    assert table["spec_round"]["all-gather"] == tg["spec_round"]["all-gather"] + 1
    st = progs.init_state()
    txt = progs.spec_decode[1].jitted.lower(w, st, pg.abstract_spec_input(cfg, mesh, 1),
                                            progs.spec_decode[1].consts).compile().as_text()
    got = dict(Counter(x["kind"] for x in hc.collective_summary(txt)))
    assert got == table["spec_round"], (got, table["spec_round"])
    assert progs.spec_decode[1].census["collectives"] == table["spec_round"]
    bad = dict(table["spec_round"], **{"all-reduce": table["spec_round"]["all-reduce"] + 1})
    with pytest.raises(hc.HloAdmissionError):
        hc.check_collectives(hc.collective_summary(txt), bad)


def test_engine_sampling_request_takes_spec(S):
    cfg, mesh, w, progs = S["cfg"], S["mesh"], S["w"], S["progs"]
    eng = Engine(cfg, progs, w, None, mesh=mesh, pipelined=False, metrics=observe.Metrics())
    h = eng.submit(GenerationRequest("s", tuple(H.prompt(12, off=20)), 24, temperature=0.8, top_p=0.9, seed=3))
    for _ in range(200):
        if h.done.is_set():
            break
        eng.step()
    assert h.done.is_set()
    assert "spec_decode" in {op for op, _ in eng.op_log}
