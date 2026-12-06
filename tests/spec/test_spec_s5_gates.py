"""The S4 TPU gate scripts on CPU (TINY target + TINY draft, K = 4, spec.sampling, 32 fake devices), run exactly as
the worker runs them (ctx with the Executor): G-S5 scripts/tpu/spec_sampling.py seals PASS with its controls FAILing
and FAILs on mutants (spec arm at another temperature; the T 0.7 law entry's spec arm at T 1 = the review W1 wiring
law); spec.sampling false -> INVALID; the audit #14 K sweep scripts/tpu/spec_ksweep.py measures every K (lazy compiles
outside the startup set) and decides; preflights, startup sets and the ladder configs (S4 ladder = G-S5, then G-S1 /
G-S3 spec_greedy on the sampling program, then the sweep). CPU numbers are not TPU evidence: these prove the gates run
and seal fail-closed.

Logprob judge on CPU (review spec-s4 #5): a paired 2-SE rule over n prompts fails a correct engine with P(|t_{n-1}| >
2) (n = 3: 18 %); a PASS that holds only for the fixed seeds would flip on any numeric change. The CPU plumbing runs
use n = 8 prompts and the TINY-only bar override spec_s5_se 4 (gates.contract_values, allow_bar_override "TINY";
P(|t_7| > 4) ~ 0.5 %); the default 2-SE decision is covered by test_chi2_judges_and_paired_test and the TPU bar is
unchanged (GATES §0).

Law judge (GATES v2.10, notes/gs5-v210-handover.md; v2.9 notes/gs5-law-fix-handover.md): each arm vs the law of the
program that drew it (probe builds return the logits), judged by a Monte-Carlo-calibrated goodness of fit (exact
multinomial null, Cochran bins), with hard FAILs on zero-probability tokens, the cross-program gap TV(P_v, P_d) barred
by a tolerance (sized from the run under explanation: circular, GATES v2.10 (c)), probe == production barred
(agreement 1.0), y_2 | y_1 = v* tested, draft independence non-vacuous, the residual test (rejected first rounds vs
norm((P_v - Q_1)+)) and a device power control (the resample-on-reject verifier on device) that must FAIL.
test_spec_sampling_law_judges_own_program_under_decode_offset (regression of s4-20261203-205451): a decode-only logit
offset within the tolerance PASSes while the pre-v2.9 homogeneity judge FAILs (this ENCODES the tolerance's blind spot:
the mirror case, a verify-forward defect of the same size, passes too); test_spec_sampling_verify_offset_fails:
a verify-only offset past the bound FAILs by (4) although both own-law fits pass (the v2.9 blind spot);
test_spec_sampling_resample_on_reject_mutant_fails: a lossy verifier in the probe only FAILs the residual test (h)
and makes the entry INVALID by (d) (probe != production)."""
from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime import spec_gates_s5 as S5
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = [H.prompt(20, off=3, step=5), H.prompt(33, off=12, step=7), H.prompt(41, off=29, step=4),
           H.prompt(24, off=41, step=3), H.prompt(28, off=7, step=11), H.prompt(36, off=55, step=6),
           H.prompt(22, off=17, step=13), H.prompt(30, off=63, step=2)]
GATE = {"spec_prompts": PROMPTS, "temperature": 1.0, "top_p": 0.9, "law_prompts": [0], "law_temperatures": [1.0, 0.7],
        "law_seeds": 600, "lp_prompts": 8, "lp_new": 24, "bars_override": {"spec_s5_se": 4.0},
        "allow_bar_override": "TINY", "census": True, "ksweep_ks": [2, 3, 4], "ksweep_prompts": 2,
        "ksweep_n_new": 24, "ksweep_temperatures": [0.0, 1.0], "ksweep_timing_rounds": [1, 4],
        "ksweep_timing_steps": [1, 4], "ksweep_timing_reps": 2, "ksweep_min_r2": 0.0}


def _gate(name):
    from ergo_tpu.runtime.worker import load_gate
    return load_gate(name)


def _ctx(tmp_path_factory, sampling=True):
    from ergo_tpu.runtime.engine import Executor
    cfg = H.make_cfg(spec_extra={"sampling": sampling})
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("s5_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("s5_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)
    run_dir = tmp_path_factory.mktemp("s5_run")
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
                run={"run_id": "t", "gate": dict(GATE, dump_dir=str(run_dir)),
                     "spec": {"enabled": True, "sampling": sampling}},
                receipt=None, mask=special, channel=None)


@pytest.fixture(scope="module")
def C(tmp_path_factory):
    return _ctx(tmp_path_factory)


def _with_gate(ctx, **kw):
    return dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], **kw)))


# ------------------------------------------------------------------------------------------------ pure judges
def test_chi2_judges_and_paired_test():
    rng = np.random.default_rng(0)
    p = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    a, b = rng.choice(6, 3000, p=p).tolist(), rng.choice(6, 3000, p=p).tolist()
    assert S5.chi2_homogeneity(a, b)["p"] > 1e-3 and S5.chi2_gof(a, p)["p"] > 1e-3
    q = np.array([0.4, 0.3, 0.1, 0.1, 0.05, 0.05])
    c = rng.choice(6, 3000, p=q).tolist()
    assert S5.chi2_homogeneity(a, c)["p"] < 1e-3 and S5.chi2_gof(c, p)["p"] < 1e-3
    x = rng.normal(-1.0, 0.2, 16)
    t = S5.paired_mean_test(x + rng.normal(0, 0.02, 16), x, 2.0)
    assert t["ok"] and t["detectable"] == pytest.approx(2.0 * t["se"])
    assert not S5.paired_mean_test(x + 0.1, x, 2.0)["ok"]


def test_target_law_is_the_reference_law():
    """v2.9 judge's law: the vectorized target_law == spec/verify_ref.target_law_ref (the sampler's contract) on the
    fast path, the exact path (k < V/C with the nucleus past a chip's k-th candidate), exact ties, strict-thinking
    masks and T <= 0; relabel_set covers >= 10 % of the law."""
    from ergo_tpu.spec.verify_ref import target_law_ref
    rng = np.random.default_rng(3)
    V, chips = 64, 4
    special = np.zeros(V, bool)
    special[[3, 9, 40]] = True
    paths = set()
    for case in range(60):
        x = rng.normal(0, 2.0, V)
        if case % 3 == 0:
            x = np.round(x * 2) / 2                            # exact ties
        T = [1.0, 0.7, 1.3, 0.0][case % 4]
        top_p = [0.9, 0.99, 0.5][case % 3]
        k = [None, 2, 4, 16][case % 4]
        th, tl = bool(case % 2), case % 5
        ref = target_law_ref(x, T, top_p, th, tl, special, chips=chips, k=k)
        got = S5.target_law(x, T, top_p, th, tl, special, chips=chips, k=k)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-15)
        assert ((got > 0) == (ref > 0)).all()
        paths.add("greedy" if T <= 0 else "fast" if np.array_equal(
            ref, target_law_ref(x, T, top_p, th, tl, special, chips=chips)) else "exact")
        rl = S5.relabel_set(got)
        assert ref[sorted(rl)].sum() >= min(S5.RELABEL_MASS, 1.0) - 1e-12
        assert len(rl) == 1 or ref[sorted(rl)].sum() - min(ref[t] for t in rl) < S5.RELABEL_MASS
    assert paths == {"greedy", "fast", "exact"}, paths
    assert S5.total_variation([0.5, 0.5, 0.0], [0.25, 0.5, 0.25]) == pytest.approx(0.25)


def _long_tail_logits(V: int, top1: float, zipf: float) -> np.ndarray:
    """A peaked LLM-like law: top-1 mass `top1`, the rest a Zipf(zipf) tail over V - 1 tokens (raw logits, T 1)."""
    p = np.r_[top1, np.arange(1, V, dtype=np.float64) ** -zipf]
    p[1:] *= (1.0 - top1) / p[1:].sum()
    return np.log(p)


def _false_fail_rate(q, n: int, reps: int, alpha: float, seed: int, draws: int) -> tuple[float, float, float]:
    """(v2.10 MC judge at alpha, v2.10 at 1e-3, v2.9 top-20 chi^2 at 1e-3) false-FAIL rates of an EXACT sampler of
    law q at sample size n: reps independent samples, vectorized (bin counts by index), null drawn independently."""
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(q)
    toks = np.minimum(np.searchsorted(cdf, rng.random((reps, n)) * cdf[-1], side="right"), q.size - 1)
    null = S5.gof_null([q], [n], draws=draws, seed=seed + 1, alpha=alpha)
    idx = np.full(q.size, null["exp"].size - 1)
    idx[null["bins"]] = np.arange(len(null["bins"]))
    obs = np.stack([np.bincount(idx[t], minlength=null["exp"].size) for t in toks])
    st = (((obs - null["exp"]) ** 2) / null["exp"]).sum(axis=1)
    new = float(np.mean(st > null["threshold"]))
    new3 = float(np.mean(st > S5.gof_threshold(null, 1e-3)))
    top = np.lexsort((np.arange(q.size), -q))[:20]           # the v2.9 judge: top-20 + other, exp > 1e-9, chi^2_df
    e = np.append(q[top], max(0.0, 1.0 - q[top].sum())) * n
    keep = e > 1e-9
    i20 = np.full(q.size, 20)
    i20[top] = np.arange(20)
    o20 = np.stack([np.bincount(i20[t], minlength=21) for t in toks])[:, keep]
    s20 = (((o20 - e[keep]) ** 2) / e[keep]).sum(axis=1)
    df = int(keep.sum()) - 1
    old = float(np.mean([df > 0 and S5.chi2_sf(x, df) <= 1e-3 for x in s20]))
    return new, new3, old


def test_v210_mc_judge_is_calibrated_on_peaked_long_tail_laws():
    """GATES v2.10 (1) (FAILS before v2.10: no calibrated judge): an EXACT sampler at the production n 2000 on a
    peaked long-tail law at the lane temperature (V 150k, top1 0.98 / 0.9 at T 1 / 0.7, Zipf 0.6 tail, top_p 0.99)
    FAILs the Monte-Carlo judge at its nominal rate (alpha 1e-2, so 3000 replicates resolve it: expected 30; and at
    1e-3: expected 3), while the v2.9 top-20 chi^2 judge FAILs >= 10x above its nominal 1e-3 on the same samples
    (measured 12.8 % / 3.9 %; the review: 8-21 %). The full table at alpha 1e-3, V 150k / 262k:
    scripts/gs5_v210_calibration.py (GATES v2.10 (1a))."""
    reps, alpha = 3000, 1e-2
    for T, top1 in ((1.0, 0.98), (0.7, 0.9)):
        x = T * _long_tail_logits(150_000, top1, 0.6)                # the law at T is the long-tail law itself
        q = S5.law_parts(x, T, 0.99, False, 0, None)["q"]
        new, new3, old = _false_fail_rate(q, 2000, reps, alpha, seed=int(T * 10), draws=20_000)
        hi = alpha + 4 * np.sqrt(alpha * (1 - alpha) / reps)         # +4 sd
        assert new <= hi and new3 <= 12 / reps, (T, new, new3)
        assert old >= 0.01, (T, old)                                 # >= 10x its nominal 1e-3


def test_v210_token_classification_and_nucleus_band():
    """GATES v2.10 (2): a token of zero probability under the drawing row's nucleus is a hard FAIL, the OTHER sentinel
    too; a token excluded by less than the f32 band (NUCLEUS_BAND) of the top_p edge is INVALID (edge), not FAIL.
    The v2.9 top-20 chi^2 folded zero-probability tokens into "other" (power 0 against "ignores top_p")."""
    x = np.log(np.array([0.5, 0.3, 0.15, 0.03, 0.02]))
    edge_p = 0.95 - 3e-6                       # token 3's mass before = 0.95: excluded by 3e-6 < band
    P = S5.law_parts(x, 1.0, edge_p, False, 0, None)
    assert P["q"][3] == 0 and abs(P["margin"][3]) < S5.NUCLEUS_BAND and P["margin"][4] > S5.NUCLEUS_BAND
    c = S5.classify_tokens([0, 1, 2, 3, 4, S5.OTHER, 99], P)
    assert c["edge"] == [3] and c["zero"] == [4, 99] and c["sentinel"] == 1
    assert S5.nucleus_report(P)["ambiguous_mass"] == pytest.approx(0.03)
    far = S5.law_parts(x, 1.0, 0.9, False, 0, None)            # token 3 excluded by 0.05: a hard FAIL
    assert S5.classify_tokens([3], far)["zero"] == [3]
    # the v2.9 judge does not see an "ignores top_p" sampler on a long nucleus; the per-token check does
    q = S5.law_parts(_long_tail_logits(5000, 0.5, 0.6), 1.0, 0.99, False, 0, None)
    full = np.exp(_long_tail_logits(5000, 0.5, 0.6))
    smp = np.random.default_rng(1).choice(5000, 2000, p=full / full.sum()).tolist()
    assert S5.classify_tokens(smp, q)["n_zero"] > 0


def test_v210_bounds_power_and_threshold():
    """tv_bound is the GATES v2.10 (4) formula; the MC threshold matches the MC p-value; the minimum-detectable TV
    shrinks with n; mc_power of the null itself ~ alpha and of a far law ~ 1."""
    assert S5.tv_bound(1.0, 0.99) == pytest.approx(0.2065, abs=1e-4)
    assert S5.tv_bound(0.7, 0.99) == pytest.approx(0.2525, abs=1e-4)
    rng = np.random.default_rng(5)
    q = S5.target_law(rng.normal(0, 2.0, 200), 1.0, 0.99, False, 0, None)
    null = S5.gof_null([q], [2000], draws=20_000, alpha=1e-2)
    thr = null["threshold"]
    assert S5.gof_p(null, thr) > 1e-2 >= S5.gof_p(null, thr * 1.0001 + 1e-9)
    assert S5.min_detectable_tv(null["df"], 8000, thr) < S5.min_detectable_tv(null["df"], 2000, thr) < 1
    assert S5.mc_power(null, [q], alpha=1e-2, sims=4000) < 0.03
    hot = S5.target_law(np.log(q + 1e-300) / 1.5, 1.0, 0.99, False, 0, None)
    assert S5.mc_power(null, [hot], alpha=1e-2, sims=1000) > 0.99


def _spec_round(P, Q, n, rng, resample=False):
    """n first rounds of an exact token-level speculative sampler (d_1 ~ Q, accepted w.p. min(1, P/Q), else the
    correction from norm((P - Q)+): the law block verification also draws a tau = 0 correction from), or of the
    resample-on-reject mutant (correction from P) -> y_1, d_1."""
    V = P.size
    d = rng.choice(V, n, p=Q)
    acc = rng.random(n) < np.minimum(1.0, P[d] / np.maximum(Q[d], 1e-300))
    w = np.maximum(P - Q, 0.0)
    y = np.where(acc, d, rng.choice(V, n, p=P if resample else w / w.sum()))
    return y.tolist(), d.tolist()


def _synthetic_entry(rng, V=64, n=2000, T=1.0, top_p=0.95, offset_v=0.0, drafts=2, agree=1.0, row0_variant=None,
                     agree_c2=None, resample=False, logits_d=None, q_sigma=1.0):
    """first_token_samples' output for an exact device (pure numpy): spec y_1 from a speculative round on P_v with
    draft law Q_1 (logits + N(0, q_sigma^2)), ordinary y_1 from P_d, y_2 | y_1 = v* from row-1 laws; offset_v shifts
    the verify rows' logits only (a draft-independent verify-forward defect); resample: the resample-on-reject
    verifier."""
    lv = rng.normal(0, 2.0, V).astype(np.float32)
    ld = lv.copy() if logits_d is None else np.asarray(logits_d, np.float32)
    lv = (lv + offset_v * rng.normal(0, 1.0, V)).astype(np.float32)
    lq = ((lv + q_sigma * rng.normal(0, 1.0, V)) / T).astype(np.float32)
    law = lambda x, th, tl: S5.law_parts(x, T, top_p, th, tl, None)  # noqa: E731
    Pv, Pd = law(lv, False, 0)["q"], law(ld, False, 0)["q"]
    ys, ds = _spec_round(Pv, S5.draft_law(lq), n, rng, resample)
    s = {"thinking": False, "think_len": 0, "logits_v": lv, "logits_d": ld, "logits_q": lq, "d1": ds,
         "spec": ys, "ordinary": rng.choice(V, n, p=Pd).tolist(),
         "vstar": {"spec": int(np.argmax(Pv)), "ordinary": int(np.argmax(Pd))},
         "y2_not_applicable": {"spec": 0, "ordinary": 0}, "agree_spec": agree, "agree_ord": 1.0, "n_agree": 200,
         "agree_c2": agree_c2, "n_agree_c2": 0 if agree_c2 is None else 10,
         "agree_flips": {"spec": 0, "ordinary": 0}, "agree_n": {"spec": 200, "ordinary": 200},
         "v_bitwise": True, "d_bitwise": True, "n_logit_reads": 64, "n_check": 16, "n_distinct_drafts": 400,
         "n_distinct_drafts_checked": drafts}
    s["q_rows"] = S5._Rows()
    s["q_rows"].add(b"q", lambda: lq, False, 0)
    s["v_rows"], s["d_rows"] = S5._Rows(), S5._Rows()
    s["v_rows"].add(b"v", lambda: lv, False, 0)
    s["d_rows"].add(b"d", lambda: ld, False, 0)
    if row0_variant is not None:
        s["v_rows"].add(b"v2", lambda: (lv + row0_variant * np.random.default_rng(9).normal(0, 1, V)).astype(
            np.float32), False, 0)
    s["y2"] = {k: S5._Rows() for k in ("r1", "c2", "d1")}
    l2 = rng.normal(0, 2.0, V).astype(np.float32)
    for kd, x, nn in (("r1", l2, 300), ("c2", l2, 200), ("d1", l2, 500)):
        q2 = law(x, False, 0)["q"]
        for t in rng.choice(V, nn, p=q2):
            s["y2"][kd].add(kd.encode(), lambda x=x: x, False, 0, int(t))
    return s, law


def test_v210_judge_entry_parts():
    """judge_law_entry on synthetic exact-device samples (FAILS before v2.10): PASS; a verify-only logit offset FAILs
    by the barred cross-program TV (c) although both own-law fits pass; agreement != 1.0 or missing (d), a single
    distinct draft vector (e) and a ULP-level row-0 variant are INVALID; a row-0 variant past the ULP bar, a
    zero-probability token and the OTHER sentinel (b) FAIL."""
    kw = dict(temperature=1.0, top_p=0.95, alpha=1e-3, seed=[1, 2])
    s, law = _synthetic_entry(np.random.default_rng(0))
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert j["verdict"] == "PASS", (j["fail_reasons"], j["invalid_reasons"])
    assert j["y2"]["spec"]["n"] == 500 and j["y2"]["ordinary"]["n"] == 500
    assert j["residual"]["gof"]["p"] > 1e-3 and j["residual"]["n_rejected"] > 100, j["residual"]
    s, law = _synthetic_entry(np.random.default_rng(0), offset_v=1.5)
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert j["verdict"] == "FAIL" and j["y1"]["spec"]["p"] > 1e-3 and j["y1"]["ordinary"]["p"] > 1e-3
    assert [f for f in j["fail_reasons"] if f.startswith("TV(P_v, P_d)")], j["fail_reasons"]
    for bad, needle in ((dict(agree=0.995), "probe agreement"), (dict(agree=None), "fail closed"),
                        (dict(drafts=1), "vacuous"), (dict(row0_variant=1e-5), "distinct rows")):
        s, law = _synthetic_entry(np.random.default_rng(0), **bad)
        j = S5.judge_law_entry(s, law_of=law, **kw)
        assert j["verdict"] == "INVALID" and any(needle in r for r in j["invalid_reasons"]), (bad, j)
    s, law = _synthetic_entry(np.random.default_rng(0), row0_variant=3.0)
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert j["verdict"] == "FAIL" and any("distinct rows" in r for r in j["fail_reasons"])
    s, law = _synthetic_entry(np.random.default_rng(0))
    Pv = law(s["logits_v"], False, 0)["q"]
    s["spec"][7] = int(np.argmin(np.where(Pv > 0, np.inf, 0.0)))  # a token outside P_v's nucleus
    s["ordinary"][3] = S5.OTHER
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert j["verdict"] == "FAIL" and j["tokens_check"]["spec_y1"]["n_zero"] == 1
    assert j["tokens_check"]["ordinary_y1"]["sentinel"] == 1


def test_v210_review_fixes_variants_c2_and_ordinary_informative():
    """Adversarial review (FAILS before the amendment): a row-0 law variant that is not ULP-level but whose law is
    within the cross-program tolerance is FAIL evidence (was INVALID with no fail reason, re-runs stayed INVALID
    forever); a production continuation (c2) that disagrees with the probe is INVALID; an ordinary y_1 test with df
    0 is INVALID (was checked only for spec y_1); the probe agreement reports a flip-rate upper bound."""
    kw = dict(temperature=1.0, top_p=0.95, alpha=1e-3, seed=[1, 2])
    s, law = _synthetic_entry(np.random.default_rng(0), row0_variant=0.3)
    j = S5.judge_law_entry(s, law_of=law, **kw)
    v = j["draft_independence"]["variants"]["row0"]
    assert v["max_tv"] < S5.tv_bound(1.0, 0.95) and v["max_bf16_ulps"] > S5.VARIANT_BF16_ULPS, v
    assert j["verdict"] == "FAIL" and any("distinct rows" in r for r in j["fail_reasons"]), j
    s, law = _synthetic_entry(np.random.default_rng(0), agree_c2=0.9)
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert j["verdict"] == "INVALID" and any("c2 0.9" in r for r in j["invalid_reasons"]), j["invalid_reasons"]
    peaked = np.full(64, -30.0, np.float32)
    peaked[3] = 0.0
    s, law = _synthetic_entry(np.random.default_rng(0), logits_d=peaked)
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert any(r.startswith("ordinary y_1 test uninformative") for r in j["invalid_reasons"]), j["invalid_reasons"]
    s, law = _synthetic_entry(np.random.default_rng(0))
    ucb = S5.judge_law_entry(s, law_of=law, **kw)["probe_agreement"]["flip_rate_ucb"]
    assert ucb["spec"] == pytest.approx(1 - 0.05 ** (1 / 200), rel=1e-3) and 0.014 < ucb["spec"] < 0.016
    assert S5.max_bf16_ulps([1.0, -np.inf], [1.0, -np.inf]) == 0.0
    assert S5.max_bf16_ulps([1.0, 2.0], [1.0, np.inf]) == float("inf")
    assert S5.max_bf16_ulps([1.0], [1.0 + 2 ** -7]) == pytest.approx(1.0)


def test_v210_residual_test_catches_resample_on_reject_at_high_acceptance():
    """Adversarial review high #1 (FAILS before the amendment: no residual test, the mutant entry PASSes): at a
    production-like law (V 151552, top1 0.9, Zipf 1.1 tail, top_p 0.99) with a good draft (Q_1 = target logits +
    N(0, 0.6^2): acceptance ~0.97) the y_1 fit cannot see the resample-on-reject verifier (bug TV ~0.02), while the
    residual test (rejected rounds vs norm((P_v - Q_1)+): zero-weight tokens + calibrated fit) catches it and its
    simulated power is ~1; the exact sampler passes it. On the synthetic entry the mutant FAILs by (h)."""
    V, n, alpha = 151552, 2000, 1e-3
    p = np.r_[0.9, np.arange(1, V, dtype=np.float64) ** -1.1]
    p[1:] *= 0.1 / p[1:].sum()
    lp = np.log(p).astype(np.float32)
    parts = S5.law_parts(lp, 1.0, 0.99, False, 0, None)
    P = parts["q"]
    rng = np.random.default_rng(1)
    Q = S5.draft_law((lp + rng.normal(0, 0.6, V)).astype(np.float32))
    rp = S5.residual_parts(parts, Q)
    ys, ds = _spec_round(P, Q, n, rng)
    ym, dm = _spec_round(P, Q, n, rng, resample=True)
    ex = S5.residual_test(ys, ds, rp, alpha=alpha, seed=[1])
    mu = S5.residual_test(ym, dm, rp, alpha=alpha, seed=[2])
    assert not ex["detected"] and ex["gof"]["p"] > alpha and ex["n_rejected"] > 30, ex
    assert mu["detected"] and mu["classify"]["n_zero"] > 0, mu
    assert S5.mc_gof([(ym, P)], alpha=alpha, draws=20_000)["p"] > alpha       # the y_1 fit is blind to it
    assert S5.residual_mutant_power(P, Q, rp, ex["n_rejected"], alpha=alpha, sims=200)["power"] >= 0.99
    kw = dict(temperature=1.0, top_p=0.95, alpha=1e-3, seed=[1, 2])
    s, law = _synthetic_entry(np.random.default_rng(0), resample=True)
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert j["verdict"] == "FAIL" and any(r.startswith("residual test") for r in j["fail_reasons"]), j["fail_reasons"]
    s, law = _synthetic_entry(np.random.default_rng(0))
    del s["logits_q"]
    j = S5.judge_law_entry(s, law_of=law, **kw)
    assert j["verdict"] == "INVALID" and any("Q_1 / d_1 missing" in r for r in j["invalid_reasons"])


def test_probe_off_spec_programs_keep_the_pre_probe_hlo():
    """Review G-S5 v2.9 low #6: the lowered StableHLO of spec_decode[1] (greedy and sampling cfg) and decode[1] built
    with probe_logits=False == the texts recorded before any probe code (0166091~1, re-checked at 0ba0c73 and after
    v2.10): the gate-only probe never reaches a production program. The probe builds differ (extra outputs) with the
    same collective op counts (no collective added). The pins are old-path texts: since the glue-bundle default flip
    (ce57c8c) the cfg pins the four bundle flags false (= the old programs byte-identically, tests/spec/hlo_golden.py
    GLUE_OFF), and since the rope_roll default flip rope_roll false too (ROPE_OFF). These are the old-path texts,
    no longer what a spec launch compiles: since rr3-20261204-091250 PASSED a spec launch kept rope_roll ON, and
    since hop + svo + svos PASSED the bundle pin (config.SPEC_BUNDLE_PIN) is lifted (spec launches = the defaults). The production programs at the defaults and under the spec pin
    are pinned by tests/spec/test_spec_hlo_identity.py."""
    import hashlib
    import re
    import tempfile
    want = {(False, "spec"): "986ef8ebea7c692619cdfa173afa64545a229344687b63a69b6a3fc49f86af5d",
            (True, "spec"): "f2c311f41dc89dc2d6178d39d2946cbef0e61054e74bdbf07dd54395693f414c",
            (False, "dec"): "bdac1d4df24c1ab8434d486acc68e28af4c8762d4b65588a3c3b4b8be0dea8f5",
            (True, "dec"): "bdac1d4df24c1ab8434d486acc68e28af4c8762d4b65588a3c3b4b8be0dea8f5"}
    st0, ds = H.target_state(tempfile.mkdtemp()), H.draft_state(tempfile.mkdtemp())
    coll = re.compile(r"stablehlo\.(all_reduce|all_gather|reduce_scatter|all_to_all|collective_permute)")
    for samp in (False, True):
        cfg = H.make_cfg(spec_extra={"sampling": samp}, mxfp8_input_kernel=False, moe_row_gather=False,
                         sampler_one_sort=False, plan_slots_kernel=False, rope_roll=False)
        mesh = make_mesh(cfg)
        w = H.weights(cfg, mesh, st0, ds)
        texts = {}
        for probe in (False, True):
            progs = pg.build_programs(cfg, mesh, H.special_mask(cfg), admit=False, probe_logits=probe)
            st = progs.init_state()
            sp, dc = progs.spec_decode[1], progs.decode[1]
            texts[probe] = {"spec": sp.jitted.lower(w, st, pg.abstract_spec_input(cfg, mesh, 1), sp.consts).as_text(),
                            "dec": dc.jitted.lower(w, st, pg.abstract_decode_input(cfg, mesh, 1), dc.consts).as_text()}
        for name in ("spec", "dec"):
            assert hashlib.sha256(texts[False][name].encode()).hexdigest() == want[(samp, name)], (samp, name)
            assert texts[True][name] != texts[False][name]
            assert sorted(coll.findall(texts[True][name])) == sorted(coll.findall(texts[False][name])), (samp, name)


def test_choose_k_measured_and_prior():
    rows = {4: {"L": 3.0, "t_round_ms": 20.0, "r2_round": 0.999, "t_step_ms": 10.0, "r2_step": 0.999},
            5: {"L": 3.3, "t_round_ms": 21.0, "r2_round": 0.999, "t_step_ms": 10.0, "r2_step": 0.999},
            7: {"L": 3.6, "t_round_ms": 26.0, "r2_round": 0.999, "t_step_ms": 10.0, "r2_step": 0.999}}
    d = S5.choose_k(rows, min_r2=0.99)
    assert d["k"] == 5 and d["basis"] == "measured"                 # 3.3 / 21 > 3.6 / 26 > 3.0 / 20
    bad = {**rows, 7: dict(rows[7], r2_round=0.5)}
    d2 = S5.choose_k(bad, min_r2=0.99)
    assert d2["basis"] != "measured"                                 # a noisy fit falls back to the r1 prior
    # keyed by R = K + 1 (review spec-s4 #4): K 4 -> R5 1.54 [M], K 5 -> R6 1.61 [E], K 7 -> R8 1.75 [M]
    assert S5.r1_ratio(4 + 1) == (1.54, "M") and S5.r1_ratio(7 + 1) == (1.75, "M")
    assert S5.r1_ratio(5 + 1) == (pytest.approx(1.61), "E")
    h7 = np.array([10, 5, 5, 5, 5, 5, 5, 60])
    assert S5.derived_L(h7, 7) == pytest.approx(1 + (5 + 10 + 15 + 20 + 25 + 30 + 7 * 60) / 100)


# ------------------------------------------------------------------------------------------------ G-S5
def test_spec_sampling_gate_passes_and_seals(C):
    r = _gate("spec_sampling").run_gate(C)
    assert r["status"] == "PASS", (r.get("invalid_reasons"), r.get("law"), r.get("logprob", {}).get("mean_diff"))
    assert r["n_compared"] == r["n_expected"] > 0 and r["residual_fallback"] == 0
    assert r["control"]["ok"] is False
    assert r["census"]["ok"] is True, r["census"]
    assert len(r["logprob"]["per_prompt"]) == 8 and [x["temperature"] for x in r["law"]] == [1.0, 0.7]
    assert r["bars_overridden"] == ["spec_s5_se"] and r["bars"]["spec_s5_se"] == 4.0
    assert r["logprob"]["detectable"] == pytest.approx(4.0 * r["logprob"]["se"])
    for x in r["law"]:          # v2.10: every part of the law judge, on the probes == the production programs
        assert x["verdict"] == "PASS" and x["ok"] and not x["fail_reasons"] and not x["invalid_reasons"], x
        assert x["ordinary_vs_own_law"]["p"] > 1e-3 and x["y1"]["spec"]["informative"], x["y1"]
        assert x["row0_logits_draft_independent"] and x["decode_logits_seed_independent"] and x["n_logit_checks"] == 16
        di = x["draft_independence"]
        assert di["n_distinct_drafts_checked"] >= 2 and di["n_logit_reads"] >= 16
        assert all(v["n_rows"] <= 1 for v in di["variants"].values()), di["variants"]
        pa = x["probe_agreement"]
        assert {k: pa[k] for k in ("spec", "ordinary", "n")} == {"spec": 1.0, "ordinary": 1.0, "n": 200}, pa
        assert len(x["spec_tokens"]) == len(x["ordinary_tokens"]) == 600
        for a in ("spec", "ordinary"):                         # y_2 | y_1 = v*, calibrated, informative
            assert x["y2"][a]["n"] >= S5.S5_Y2_MIN_N and x["y2"][a]["p"] > 1e-3, x["y2"][a]
        cp = x["cross_program"]                                # CPU: verify row 0 ~ the decode row, far under (4)
        assert cp["tv_verify_vs_decode"] < 0.05 and cp["bound"] == pytest.approx(S5.tv_bound(x["temperature"], 0.9))
        assert all(c["n_zero"] == 0 and c["sentinel"] == 0 for c in x["tokens_check"].values())
        rs = x["residual"]                                     # (h) rejected rounds follow norm((P_v - Q_1)+)
        assert rs["available"] and rs["gof"]["p"] > 1e-3 and rs["classify"]["n_zero"] == 0, rs
        assert rs["n_rejected"] >= 50 and rs["mutant_power"]["power"] >= S5.RES_POWER_TARGET, rs
        pc = x["power_control"]                                # resample-on-reject on device: must be detected
        assert pc["mutant"] == "resample_on_reject" and pc["pre_power"]["power"] >= S5.CONTROL_POWER_TARGET, pc
        assert pc["run"] and pc["same_rows"] and pc["ok"] is False and pc["n_rejected"] > 0, pc
        assert x["probe_agreement"]["c2"] in (None, 1.0) and 0 < x["probe_agreement"]["flip_rate_ucb"]["spec"] < 0.02
        assert {"probe_s", "c2_s", "agree_s", "n_c2", "judge_s", "power_control_s"} <= set(x["timing"]), x["timing"]
        assert x["law_prompt_selected"] == x["prompt"] and x["degenerate_skipped"] == []
        assert 0 < x["y1"]["spec"]["mdtv"] < 1
    assert all(c["relabelled_mass"] >= S5.RELABEL_MASS and not c["ok"] for c in r["control"]["law"])
    assert len(r["control"]["power"]) == 2 and r["bars_v210"]["mc_draws"] == S5.S5_MC_DRAWS
    assert r["residual_power"]["combined"] >= S5.RES_POWER_TARGET and r["probe_mutant_compile_s"] > 0


def _decode_offset(monkeypatch, sigma: float, seed: int = 7):
    """Programs built after this: every DECODE step's logits += a fixed N(0, sigma^2) vector over the vocab (the
    spec verify, prefill and score programs untouched): the s4-20261203-205451 situation (verify row 0 and the decode
    row are different programs with different logits; G-S3 measured p90 |dlogprob| 0.13 nat on TPU), made larger."""
    _logit_offset(monkeypatch, "_decode_body", sigma, seed)


def _verify_offset(monkeypatch, sigma: float, seed: int = 11):
    """Programs built after this: the spec program's VERIFY forward logits += a fixed N(0, sigma^2) vector (the draft
    head, decode, prefill and score untouched): a draft-independent verify-forward defect (wrong row, stale KV, bias),
    which any own-law judge accepts by construction (review G-S5 v2.9 #3)."""
    _logit_offset(monkeypatch, "_spec_decode_body", sigma, seed)


def _logit_offset(monkeypatch, body_name: str, sigma: float, seed: int):
    import jax
    import jax.numpy as jnp
    from ergo_tpu.runtime import sampler as smp
    real_body = getattr(pg, body_name)

    def body(cfg, model, b, *a, **k):
        real_fl = model.final_logits

        def fl(cfg_, w, h):
            out = real_fl(cfg_, w, h)
            vc = out.shape[-1]
            off = np.random.default_rng(seed).normal(0.0, sigma, vc * cfg_.chips).astype(np.float32)
            return out + jax.lax.dynamic_slice_in_dim(jnp.asarray(off), smp.chip_index() * vc, vc)[None, :]
        return real_body(cfg, SimpleNamespace(**{**vars(model), "final_logits": fl}), b, *a, **k)

    monkeypatch.setattr(pg, body_name, body)


def test_spec_sampling_law_judges_own_program_under_decode_offset(tmp_path_factory, monkeypatch):
    """Regression of the s4-20261203-205451 G-S5 FAIL (FAILS on the pre-v2.9 judge): a fixed logit offset (sigma 0.5)
    in the decode program only, a cross-program gap within the v2.10 tolerance (TV ~0.2 < 0.30 at top_p 0.9). The
    spec sampler is unchanged (lossless w.r.t. its own verify rows), so the law entries PASS at T 1 and T 0.7 (every
    v2.10 part: own-law fits of y_1 and y_2, residual test, TV tolerance, agreement, power control), while the
    pre-v2.9 two-sample homogeneity judge spec vs ordinary (reported under `numerics`) FAILs at least one entry.
    This test ENCODES the tolerance's blind spot (adversarial review, GATES v2.10 (c)): the mirror case, the same
    offset in the VERIFY forward (the production spec path then emits a wrong law), also PASSes; a G-S5 PASS is not
    "lossless vs non-spec decode" for cross-program gaps below the tolerance. lp_prompts 1: the logprob part is FAIL
    by construction, so the law entries carry the assertion."""
    _decode_offset(monkeypatch, 0.5)
    ctx = _ctx(tmp_path_factory)
    r = _gate("spec_sampling").run_gate(_with_gate(ctx, lp_prompts=1, lp_new=8))
    law = r["law"]
    assert [x["temperature"] for x in law] == [1.0, 0.7]
    assert all(x["verdict"] == "PASS" for x in law), [(x["fail_reasons"], x["invalid_reasons"]) for x in law]
    hom = [x["numerics"]["homogeneity_vs_ordinary"]["p"] for x in law]
    assert min(hom) < 1e-3, hom                                     # the old judge FAILs this lossless engine
    assert all(0.1 < x["cross_program"]["tv_verify_vs_decode"] <= x["cross_program"]["bound"] for x in law)
    assert all(not c["ok"] for c in r["control"]["law"]) and r["residual_fallback"] == 0


def test_spec_sampling_verify_offset_fails(tmp_path_factory, monkeypatch):
    """Item 8 of the v2.9 review (FAILS on v2.9: both own-law fits pass, TV was report-only): a fixed logit offset
    (sigma 2) in the spec program's verify forward only. Every own-law judge accepts it (the sampler is exact w.r.t.
    the offset rows) but the cross-program gap TV(P_v, P_d) exceeds the recorded-noise bound -> the entries FAIL by
    (4) and the gate FAILs."""
    _verify_offset(monkeypatch, 2.0)
    ctx = _ctx(tmp_path_factory)
    r = _gate("spec_sampling").run_gate(_with_gate(ctx, lp_prompts=1, lp_new=8))
    assert r["status"] == "FAIL", (r["status"], r["invalid_reasons"])
    for x in r["law"]:
        cp = x["cross_program"]
        assert x["verdict"] == "FAIL" and cp["tv_verify_vs_decode"] > cp["bound"], cp
        assert any(f.startswith("TV(P_v, P_d)") for f in x["fail_reasons"]), x["fail_reasons"]
        assert x["p"] > 1e-3 and x["ordinary_vs_own_law"]["p"] > 1e-3    # the own-law judges alone are blind to it


def test_spec_sampling_resample_on_reject_mutant_fails(C, monkeypatch):
    """Must-FAIL verifier mutant: block_verify draws the rejection correction from P_tau instead of the residual
    (max(pi P - Q, 0)): lossy (emits too many draft-law tokens). Only the gate's probe programs are rebuilt with it
    (ctx programs stay correct), so the law judge sees the mutant's draws: the residual test (h) FAILs BOTH entries
    (rejected rounds vs norm((P_v - Q_1)+); FAILS before the review amendment, where only the T 0.7
    entry's y_1 fit caught it, T 1 p ~0.05), and v2.10 (d) makes the run INVALID: the judged probe no longer is the
    production program (agreement < 1.0)."""
    from ergo_tpu.spec import verify as SV
    monkeypatch.setattr(SV, "block_verify", functools.partial(SV.block_verify, resample=True))
    r = _gate("spec_sampling").run_gate(_with_gate(C, lp_prompts=1, lp_new=8))
    assert r["status"] == "INVALID" and r["ok"] is None
    assert [x["temperature"] for x in r["law"]] == [1.0, 0.7]
    for x in r["law"]:
        assert x["verdict"] == "INVALID" and x["residual"]["detected"], x["residual"]
        assert any(f.startswith("residual test") for f in x["fail_reasons"]), x["fail_reasons"]
        assert any("probe agreement" in y for y in x["invalid_reasons"])
        assert x["ordinary_vs_own_law"]["p"] > 1e-3               # the ordinary sampler is still exact
    assert min(x["probe_agreement"]["spec"] for x in r["law"]) < 1.0


def test_spec_sampling_degenerate_law_moves_to_the_alternate_prompt(C, monkeypatch):
    """Adversarial review #9 (FAILS before the amendment: no alternates, a degenerate law (df 0, e.g. top1 >= 0.99 at
    T 0.7) made the entry INVALID by construction): the screen after seed 0 (laws only, never tokens) sees the law
    prompt 0 entry as degenerate (gof_df patched to 0 for its first two calls) and the entry moves to the next spec
    prompt not among law_prompts (1), which is judged and PASSes."""
    real, calls = S5.gof_df, []

    def fake(laws, ns, **k):
        calls.append(1)
        return 0 if len(calls) <= 2 else real(laws, ns, **k)

    monkeypatch.setattr(S5, "gof_df", fake)
    r = _gate("spec_sampling").run_gate(_with_gate(C, lp_prompts=1, lp_new=8, law_temperatures=[1.0],
                                                   law_seeds=1000, law_power_seeds=300, law_agree_seeds=20))
    (x,) = r["law"]
    assert x["law_prompt_selected"] == 0 and x["prompt"] == 1, (x["law_prompt_selected"], x["prompt"])
    sk = x["degenerate_skipped"]
    assert [d["prompt"] for d in sk] == [0] and "degenerate" in sk[0]["reason"]
    assert x["verdict"] == "PASS", (x["fail_reasons"], x["invalid_reasons"])


def _spec_arm_temperature_mutant(monkeypatch, temp, only_at=None):
    """first_token_samples: the spec arm (and its production twin, so probe == production still holds: the mutant is
    a program that verifies at another T; so does the device power control, the same program with the resample
    mutant) runs at `temp` (law entries whose prefill temperature is `only_at`, or all)."""
    real = S5.restore_scalars

    def mut(ctx, snap, **lane0):
        if lane0.get("_arm") in ("spec", "agree_spec", "power") and (
                only_at is None or abs(float(snap["temperature"][0]) - only_at) < 1e-6):
            lane0["temperature"] = temp
        return real(ctx, snap, **lane0)

    monkeypatch.setattr(S5, "restore_scalars", mut)


def test_spec_sampling_mutant_temperature_fails(C, monkeypatch):
    """Mutant: the spec arm of the law test runs at T 0.6 (the ordinary arm at T 1) -> the LAW judge FAILs. Asserted
    on the law entry itself: lp_prompts 1 (fast) makes the paired logprob judge (and its control) ok False whatever
    the law says, so the status alone would be vacuous."""
    _spec_arm_temperature_mutant(monkeypatch, 0.6)
    r = _gate("spec_sampling").run_gate(_with_gate(C, lp_prompts=1, lp_new=8, law_temperatures=[1.0]))
    assert r["status"] == "FAIL", (r["status"], [x["p"] for x in r["law"]], r["invalid_reasons"])
    assert [x["ok"] for x in r["law"]] == [False], [x["p"] for x in r["law"]]


def test_spec_sampling_law_t07_catches_verify_at_t1(C, monkeypatch):
    """Review spec-s4 W1 at gate level: the T 0.7 law entry's spec arm emits the T 1 law (what a lane verified at T 1
    emits, block verification being lossless for any draft) -> that entry FAILs, the T 1 entry still PASSes: the
    second law temperature is what catches the wiring class (tests/spec/test_spec_sampling.py runs the program
    mutant itself). lp_prompts 1: the status is FAIL by the logprob part anyway; the law entries carry the bite."""
    _spec_arm_temperature_mutant(monkeypatch, 1.0, only_at=0.7)
    r = _gate("spec_sampling").run_gate(_with_gate(C, lp_prompts=1, lp_new=8, law_seeds=1000))
    assert r["status"] == "FAIL", (r["status"], r["invalid_reasons"])
    assert [(x["temperature"], x["ok"]) for x in r["law"]] == [(1.0, True), (0.7, False)], \
        [(x["temperature"], x["p"]) for x in r["law"]]


def test_spec_sampling_invalid_without_sampling_and_preflight(tmp_path_factory):
    mod = _gate("spec_sampling")
    with pytest.raises(ValueError, match="sampling"):
        mod.preflight({"spec": {"enabled": True}, "gate": GATE})
    with pytest.raises(ValueError, match="law_prompts"):
        mod.preflight({"spec": {"enabled": True, "sampling": True}, "gate": dict(GATE, law_prompts=[17])})
    for bad in ([], [0.0], 0.7):
        with pytest.raises(ValueError, match="law_temperatures"):
            mod.preflight({"spec": {"enabled": True, "sampling": True}, "gate": dict(GATE, law_temperatures=bad)})
    for key, bad, msg in (("law_logit_checks", 1, "vacuous"), ("law_agree_seeds", 0, "barred"),
                          ("law_power_seeds", 50, "power control")):        # GATES v2.10 (6), (3), (7)
        with pytest.raises(ValueError, match=msg):
            mod.preflight({"spec": {"enabled": True, "sampling": True}, "gate": dict(GATE, **{key: bad})})
    mod.preflight({"spec": {"enabled": True, "sampling": True}, "gate": GATE})
    ctx = _ctx(tmp_path_factory, sampling=False)
    r = mod.run_gate(ctx)
    assert r["status"] == "INVALID" and "spec.sampling is false" in r["invalid_reasons"][0]


# ------------------------------------------------------------------------------------------------ K sweep
def test_spec_ksweep_measures_and_decides(C):
    r = _gate("spec_ksweep").run_gate(C)
    assert r["kind"] == "measurement" and r["ks"] == [2, 3, 4] and r["health"]
    assert r["n_compared"] == r["n_expected"] == 3 and not r["invalid_reasons"], r["invalid_reasons"]
    for K in (2, 3, 4):
        e = r["per_k"][K]
        assert "error" not in e, e
        assert e["startup_program"] == (K == 4)
        for T in ("0.0", "1.0"):
            a = e["acceptance"][T]
            assert a["rounds"] > 0 and len(a["hist"]) == K + 1 and a["residual_fallback"] == 0
        assert e["timing"]["round"]["b"] is not None and e["timing"]["step"]["b"] is not None
    assert r["decision"]["k"] in (2, 3, 4) and r["decision"]["basis"] == "measured"
    assert r["recommended_spec_json"] == {"enabled": True, "k": r["decision"]["k"], "sampling": True}
    assert set(r["derived_from_kmax"]["L_derived"]) == {2, 3, 4}
    # the greedy K = 4 histogram reproduces itself through derived_L
    assert r["derived_from_kmax"]["L_derived"][4] == pytest.approx(r["derived_from_kmax"]["L_measured"][4], abs=1e-3)


def test_spec_ksweep_bad_k_is_recorded_not_raised(C):
    r = _gate("spec_ksweep").run_gate(_with_gate(C, ksweep_ks=[4, 9], ksweep_temperatures=[0.0],
                                                 ksweep_decision_temperature=0.0, ksweep_prompts=1))
    assert "error" in r["per_k"][9] and "error" not in r["per_k"][4]
    assert any("not measured" in x for x in r["invalid_reasons"]) and r["status"] != "PASS"


def test_ksweep_preflight():
    mod = _gate("spec_ksweep")
    sp = {"enabled": True, "k": 7}
    mod.preflight({"spec": sp, "gate": {"spec_prompts": PROMPTS}})
    with pytest.raises(ValueError, match="sampling"):
        mod.preflight({"spec": sp, "gate": {"spec_prompts": PROMPTS, "ksweep_decision_temperature": 1.0}})
    with pytest.raises(ValueError, match="ksweep_ks"):
        mod.preflight({"spec": sp, "gate": {"spec_prompts": PROMPTS, "ksweep_ks": [4, 12]}})
    with pytest.raises(ValueError, match="enabled"):
        mod.preflight({"spec": {}, "gate": {"spec_prompts": PROMPTS}})


# ------------------------------------------------------------------------------------------------ configs
@pytest.mark.parametrize("name,spec", [("ladder_spec_s4.json", {"enabled": True, "k": 7, "sampling": True}),
                                       ("ladder_spec_ksweep.json", {"enabled": True, "k": 7})])
def test_ladder_configs_preflight_and_startup(name, spec):
    g = json.loads((ROOT / "configs" / name).read_text())
    s3 = json.loads((ROOT / "configs" / "ladder_spec_s3.json").read_text())
    assert g["spec_prompts"] == s3["spec_prompts"] and g["_sha_all"] == s3["_sha_all"]
    lad = _gate("ladder")
    run = {"spec": spec, "gate": g}
    lad.preflight(run)
    if name == "ladder_spec_s4.json":
        # review spec-s4 #2: G-S1 / G-S3 re-run on the sampling program (a different compiled program than S3's), as
        # a gating step (no `requires`) before the measurement; the second law temperature (W1)
        assert g["steps"] == ["spec_sampling", "spec_greedy", "spec_ksweep"] and "requires" not in g
        assert g["law_temperatures"] == [1.0, 0.7]
        assert {k: g[k] for k in ("n_new", "gs3_every", "gs3_count", "free_running")} == \
            {k: s3[k] for k in ("n_new", "gs3_every", "gs3_count", "free_running")}
        with pytest.raises(ValueError, match="sampling"):
            lad.preflight({"spec": {"enabled": True, "k": 7}, "gate": g})
    cfg = H.make_cfg(spec_extra={"sampling": bool(spec.get("sampling"))})
    cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, max_seq=4096))
    keys = lad.startup_programs(cfg, g)
    assert ["spec_decode", 1] in keys and ["decode", 1] in keys
    assert any(k[0] == "prefill" for k in keys)
    if name == "ladder_spec_s4.json":
        assert any(k[0] == "score" for k in keys)
        for step in ("spec_sampling", "spec_greedy"):            # the gating steps' programs are all in the set
            own = _gate(step).startup_programs(cfg, {k: v for k, v in g.items() if k != "steps"})
            assert {tuple(k) for k in own} <= {tuple(k) for k in keys}, step


def test_operator_command_dry_run(capsys):
    """The handover's exact operator flags compose: run.json carries spec.sampling and the S4 ladder gate."""
    from ergo_tpu import cli
    base = ["launch", "--dry-run", "--no-stage", "--tokenizer-dir", "/dev/shm/ergo/tokenizer/x", "--commit", "abc123"]
    assert cli.main([*base, "--mode", "gate:ladder", "--verify", "standard",
                     "--spec-json", '{"enabled":true,"k":7,"sampling":true}',
                     "--gate-json", f"@{ROOT / 'configs' / 'ladder_spec_s4.json'}",
                     "--runtime-json", '{"compile_census_skip":["kv_copy","collectives"]}']) == 0
    run = json.loads(capsys.readouterr().out.split("run.json:\n", 1)[1])
    assert run["spec"] == {"enabled": True, "k": 7, "sampling": True}
    assert run["gate"]["steps"] == ["spec_sampling", "spec_greedy", "spec_ksweep"]


def test_s4_ladder_runs_all_steps_on_cpu(C, tmp_path):
    """One ladder = G-S5 (gating) + G-S1 / G-S3 spec_greedy on the same sampling program (gating) + the K sweep
    (measurement, last): the startup set covers the gating steps (no live compile in them); the sweep's lazy K
    programs are its own (not ctx programs)."""
    lad = _gate("ladder")
    # G-S5 keys as in test_spec_sampling_gate_passes_and_seals (module docstring: n = 8 logprob prompts, TINY bar
    # override); spec_greedy as in test_spec_s3_gates (small n_new, anchors every 9 rows)
    g = dict(C["run"]["gate"], steps=["spec_sampling", "spec_greedy", "spec_ksweep"], ksweep_ks=[3, 4],
             ksweep_prompts=1, ksweep_n_new=12, n_new=24, gs3_every=9, gs3_count=2, max_prompts=2,
             free_running=False)
    ctx = dict(C, run=dict(C["run"], gate=g, paths={"run_dir": str(tmp_path)}))
    from ergo_tpu.runtime.worker import compile_programs
    ex = ctx["executor"]
    compile_programs(ctx["programs"], ex.weights, ex.state, lad.startup_programs(C["cfg"], g), C["cfg"], C["mesh"])
    r = lad.run_gate(ctx)
    st = {e["step"]: e["status"] for e in r["steps"]}
    res = json.loads((tmp_path / "gate-spec_sampling.rank0.json").read_text())
    assert st["spec_sampling"] == "PASS", ([x["p"] for x in res["law"]], res["logprob"]["mean_diff"],
                                           res["logprob"].get("se"), res["logprob"]["ok"], res["residual_fallback"],
                                           res["health"], res.get("invalid_reasons"))
    gr = json.loads((tmp_path / "gate-spec_greedy.rank0.json").read_text())
    assert st["spec_greedy"] == "PASS", (gr.get("invalid_reasons"), gr.get("gs1"), gr.get("gs3"))
    assert gr["control"]["ok"] is False and gr["n_compared"] == gr["n_expected"] > 0
    assert all(e["spec_seconds"] > 0 for e in gr["per_prompt"])     # greedy speed of the sampling program, reported
    assert st["spec_ksweep"] in ("PASS", "INVALID") and not r["live_compiles_in_gating_steps"], r["steps"]
