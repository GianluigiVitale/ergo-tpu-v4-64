"""Spec-decode gates of stages S4/S5 (SPEC-DECODE §8 / §9; criteria and bars: docs/GATES.md §9, §0 `spec_s5_*`).

  G-S5 sampling  (scripts/tpu/spec_sampling.py): T = 1, top_p 0.99, strict thinking (the spec prompts end on ctrl1).
                 (1) law (GATES v2.10, pre-registered 2026-12-04 before any v2.9 / v2.10 run): per law prompt and
                 law temperature (`law_temperatures`, [1.0, 0.7] in configs/ladder_spec_s4.json), the prefix (prompt +
                 the prefill's sampled anchor) is prefilled ONCE; every seed restores the lane scalars and runs the
                 gate-only PROBE builds (build_programs(probe_logits=True): the production bodies + one output, the
                 raw logit rows the tokens are drawn from, their per-chip checksums, the first round's drafts) of
                 spec_decode[1] (one round; spec arm) and decode[1] (two steps; ordinary arm). Each token is judged
                 against the law of the row that drew it (target_law == spec/verify_ref.target_law_ref): y_1 (spec:
                 verify row 0 -> P_v; ordinary: decode step 0 -> P_d) and y_2 | y_1 = v* (v* = argmax of the arm's
                 y_1 law; spec: verify row 1 when the round emitted >= 2 tokens, else the next call's row 0; ordinary:
                 decode step 1). Bars per entry (judge_law_entry): Monte-Carlo goodness of fit (exact multinomial
                 null, Cochran bins: mc_gof) p > `spec_s5_chi2_p` (1e-3) for the four samples; no token of zero
                 probability under the row's nucleus and no empty call (FAIL; within the f32 band of the edge:
                 INVALID); TV(P_v, P_d) <= tv_bound(T, top_p) (recorded-noise bound; FAIL); probe vs production
                 agreement == 1.0 over `law_agree_seeds` (INVALID); row-0 / decode row checksums equal on every seed
                 and >= 2 distinct draft vectors among the bitwise checks (INVALID; variants past the TV bound FAIL);
                 df >= 2 for y_1, n >= 50 for y_2 (else uninformative: INVALID); the device power control (a
                 lane-temperature mutant T' calibrated to power >= 0.999 at `law_power_seeds`) must FAIL. Reported:
                 the minimum-detectable TV, max |dlogit|, the pre-v2.9 homogeneity p, every seed's tokens.
                 (2) mean target logprob: `lp_prompts` prompts x `lp_new` tokens sampled by each arm (same prefill
                 seed, so the same anchor), every token scored teacher-forced by the production score program
                 (raw T = 1 logprob, prefill path, the same scorer for both arms); paired by prompt: PASS iff
                 |mean(d)| <= `spec_s5_se` (2) x SE(d), d = per-prompt mean(spec) - mean(ordinary), SE = sd(d)/sqrt(n).
                 Low power by design (a cross-check, not the losslessness proof): the result reports `detectable`
                 = spec_s5_se x SE, the smallest |bias| in nats / token this run could flag (CPU sd ~0.3 -> ~0.15).
                 (3) residual fallback counter == 0, health on every call, n_compared == n_expected.
                 Must-FAIL controls: the spec sample with the most probable tokens of P_v (>= 10 % of its mass,
                 `relabel_set`) relabelled "other" (law, v2.9), and the spec tokens scored one position late
                 (successor targets, logprob); both must FAIL.
  K sweep        (scripts/tpu/spec_ksweep.py; measurement, audit 2026-12-03 #14): K in `ksweep_ks` (4, 5, 7), each
                 spec_decode[1] (the launch K is the startup program, the others compile lazily, a failed admission
                 is recorded), acceptance L_K = E[tau + 1] over `ksweep_prompts` x `ksweep_n_new` per temperature,
                 in-program round cost by a least-squares slope over n_rounds (interleaved with the ordinary decode
                 step slope: A B A B), predicted tok/s = L_K / T_round(K), speedup = L_K T_step / T_round(K). The
                 chosen K maximizes the predicted tok/s at `ksweep_decision_temperature`; the r1 verify-cost table
                 at R = K + 1 (K 4 -> R5 1.54 [M], K 5 -> R6 1.61 [E] interpolated, K 7 -> R8 1.75 [M] x T1;
                 notes/r1-tpu-results.md perf1) is the reported prior and the fallback when the slope fit is invalid.
                 The prior is VERIFY-ONLY (perf1: "before draft cost"): L / ratio ignores the draft's K serial steps,
                 so the fallback leans to a larger K; it never makes the sweep PASS (ok needs basis "measured").
                 Also: the audit's L_K = E[min(tau_7, K) + 1] from the K=7 histogram (greedy) and a break-even L
                 per K (= T_round / T_step) for SpecConfig.break_even.

Pure judges first (no jax, no scipy: the pod has neither scipy nor a test extra), then the drivers. Every rank runs
the same control flow (decisions read replicated outputs only); rank 0 writes files.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import time
from typing import Any

import numpy as np

# ------------------------------------------------------------------------------------------------ pure judges
OTHER = -1


def chi2_sf(x: float, df: int) -> float:
    """P(chi^2_df >= x): the regularized upper incomplete gamma Q(df/2, x/2) (series / continued fraction,
    Numerical Recipes gammp / gammq; scipy.stats.chi2.sf to ~1e-12, tested)."""
    x, a = float(x), 0.5 * float(df)
    if df <= 0:
        raise ValueError(f"df {df} <= 0")
    if x <= 0.0:
        return 1.0
    x2 = 0.5 * x
    lg = -x2 + a * math.log(x2) - math.lgamma(a)
    if x2 < a + 1.0:                                   # series for P(a, x2)
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(100000):
            ap += 1.0
            d *= x2 / ap
            s += d
            if abs(d) < abs(s) * 1e-16:
                break
        return float(min(1.0, max(0.0, 1.0 - s * math.exp(lg))))
    tiny = 1e-300                                      # Lentz continued fraction for Q(a, x2)
    b = x2 + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-16:
            break
    return float(min(1.0, max(0.0, math.exp(lg) * h)))


def top_bins(*samples, top: int = 20) -> list[int]:
    """The `top` most frequent tokens of the pooled samples (ties: lower id first)."""
    from collections import Counter
    c = Counter()
    for s in samples:
        c.update(int(t) for t in s)
    return [t for t, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top]]


def binned(sample, bins: list[int]) -> np.ndarray:
    """counts over bins + one final "other" bin."""
    idx = {t: i for i, t in enumerate(bins)}
    out = np.zeros(len(bins) + 1, np.int64)
    for t in sample:
        out[idx.get(int(t), len(bins))] += 1
    return out


def chi2_homogeneity(a, b, *, top: int = 20) -> dict:
    """Two-sample chi^2 homogeneity test of token samples a, b on the pooled top-`top` tokens + other (bins with a
    pooled count of 0 dropped; df = bins - 1). -> stat, df, p, bins, counts."""
    bins = top_bins(a, b, top=top)
    ca, cb = binned(a, bins), binned(b, bins)
    keep = (ca + cb) > 0
    ca, cb = ca[keep], cb[keep]
    na, nb = int(ca.sum()), int(cb.sum())
    if na == 0 or nb == 0 or ca.size < 2:
        return {"stat": 0.0, "df": 0, "p": 1.0 if ca.size < 2 and na and nb else None, "bins": bins,
                "counts_a": ca.tolist(), "counts_b": cb.tolist(), "n_a": na, "n_b": nb}
    pool = (ca + cb).astype(np.float64)
    ea, eb = pool * na / (na + nb), pool * nb / (na + nb)
    stat = float((((ca - ea) ** 2) / ea).sum() + (((cb - eb) ** 2) / eb).sum())
    df = int(ca.size - 1)
    return {"stat": round(stat, 4), "df": df, "p": chi2_sf(stat, df), "bins": bins, "counts_a": ca.tolist(),
            "counts_b": cb.tolist(), "n_a": na, "n_b": nb}


def chi2_gof(sample, probs, *, top: int = 20) -> dict:
    """One-sample chi^2 goodness of fit of a token sample against a law `probs` [V] on the `top` most probable
    tokens + other (bins with expected count < 1e-9 merged away; df = bins - 1)."""
    p = np.asarray(probs, np.float64)
    n = len(sample)
    order = sorted(range(p.size), key=lambda i: (-p[i], i))[:top]
    obs = binned(sample, order)
    exp = np.append(p[order], max(0.0, 1.0 - p[order].sum())) * n
    keep = exp > 1e-9
    if (obs[~keep] > 0).any():
        return {"stat": float("inf"), "df": int(keep.sum() - 1), "p": 0.0, "note": "a zero-probability bin was hit"}
    obs, exp = obs[keep], exp[keep]
    stat = float((((obs - exp) ** 2) / exp).sum())
    df = int(obs.size - 1)
    return {"stat": round(stat, 4), "df": df, "p": chi2_sf(stat, df) if df > 0 else 1.0}


def target_law(logits, temperature: float, top_p: float, thinking: bool, think_len: int, special, *,
               chips: int = 1, k: int | None = None) -> np.ndarray:
    """The sampler's law of one row from its raw logits [V]: spec/verify_ref.target_law_ref (the contract: strict-
    thinking masks, z = x / T, the fast nucleus on the (-z, id) order with `mass before < top_p`, the exact rule
    "strictly-larger mass < top_p" when the C*k per-chip candidates may miss a nucleus token, one-hot at T <= 0),
    vectorized (O(V log V); the reference's exact path is O(V^2), too slow at the real vocab). float64 [V]."""
    return law_parts(logits, temperature, top_p, thinking, think_len, special, chips=chips, k=k)["q"]


def law_parts(logits, temperature: float, top_p: float, thinking: bool, think_len: int, special, *,
              chips: int = 1, k: int | None = None) -> dict:
    """target_law plus what the v2.10 nucleus checks need: {"q": the law [V], "p": the untruncated softmax of the
    masked z [V], "margin": per token, the mass the device compares with top_p minus top_p (the fast path's
    `mass before`, the exact path's strictly-larger mass; float64; < 0 = kept, +inf = masked / -inf logit; the
    first token of the order is always kept)}."""
    from ergo_tpu.config import CTRL
    x = np.asarray(logits, np.float64).reshape(-1).copy()
    V = x.size
    if thinking:
        if special is not None:
            x[np.asarray(special, bool).reshape(-1)[:V]] = -np.inf
        if int(think_len) == 0 and CTRL["ctrl2"] < V:
            x[CTRL["ctrl2"]] = -np.inf
    if temperature <= 0:
        out = np.zeros(V)
        out[int(np.argmax(x))] = 1.0
        mg = np.full(V, np.inf)
        mg[int(np.argmax(x))] = -1.0
        return {"q": out, "p": out.copy(), "margin": mg}
    z = x / float(temperature)
    fin = np.isfinite(z)
    p = np.where(fin, np.exp(z - np.max(z[fin])), 0.0)
    p /= p.sum()
    order = np.lexsort((np.arange(V), -z))                  # (-z, id): the sampler's stable order
    zs, ps, fs = z[order], p[order], fin[order]
    excl = np.concatenate([[0.0], np.cumsum(ps)[:-1]])      # mass before (sequential, as the reference)
    keep_s = fs & (excl < float(top_p))
    keep_s[0] = bool(fs[0])
    vc = V // int(chips)
    kk = vc if k is None else min(int(k), vc)
    need = False
    if kk < vc:
        kth = float(np.max(-np.partition(-z[:vc * int(chips)].reshape(int(chips), vc), kk - 1, axis=1)[:, kk - 1]))
        cut = float(np.min(zs[keep_s]))
        need = bool(np.isfinite(kth) and cut <= kth)
    mass_s = excl
    if need:                                                # strictly-larger mass: the first index of each tie group
        first = np.searchsorted(-zs, -zs, side="left")
        mass_s = excl[first]
        keep_s = fs & (mass_s < float(top_p))
    keep = np.zeros(V, bool)
    keep[order] = keep_s
    q = np.where(keep, p, 0.0)
    mg_s = np.where(fs, mass_s - float(top_p), np.inf)
    if fs[0]:
        mg_s[0] = min(mg_s[0], -float(top_p))
    margin = np.empty(V)
    margin[order] = mg_s
    return {"q": q / q.sum(), "p": p, "margin": margin, "band": nucleus_band(chips, k, V)}


# ------------------------------------------------------------------------------------------------ GATES v2.10 judges
# Pre-registered 2026-12-04 before any run of v2.9 / v2.10 (docs/GATES.md §9 G-S5 + version log v2.10). Module
# constants, echoed in every result under `bars_v210`: not §0 keys, because the §0 `version` is a float and "2.10"
# would read as 2.1 < 2.3 (gates.CONTRACT_KEY_SINCE would mis-replay older contract files).
S5_MC_DRAWS = 100_000          # null draws of the Monte-Carlo p-value (p resolution 1e-5; MC sd at p = 1e-3 ~1e-4)
S5_MC_SEED = 20261204          # base seed of the null draws (deterministic: every rank, every replay, same p)
S5_MIN_EXPECTED = 5.0          # Cochran: a token gets its own bin iff its expected count >= 5; the rest pool "other"
S5_MIN_DF = 1                  # an entry's y_1 test with df < 1 is "uninformative" (INVALID, never PASS); power
#                                is required separately: the device power control must calibrate and FAIL
S5_Y2_MIN_N = 50               # fewer y_2 | y_1 = v* samples than this: the y_2 test is uninformative (INVALID)
NUCLEUS_BAND_BASE = 1e-5       # f32 rounding band of the device's nucleus edge = BASE + n_cand 2^-24, n_cand = C k
#                                (the fast path's f32 cumsum length; derivation: GATES v2.10 (2)); C k 2048 -> 1.32e-4


def nucleus_band(chips: int = 1, k: int | None = None, vocab: int | None = None) -> float:
    """GATES v2.10 (2): worst-case f32 error of the device's compared mass: a sequential f32 cumsum over the C k
    fast-path candidates (<= C k 2^-24 of a mass <= 1) plus the f32 z = x / T, lse and exp roundings (|lse| <= 64:
    ~5e-6, inside BASE); the exact path's tree reductions (~1e-6) are inside it too."""
    vc = (vocab // int(chips)) if vocab else None
    kk = int(k) if k is not None else (vc or 1)
    if vc:
        kk = min(kk, vc)
    return float(NUCLEUS_BAND_BASE + int(chips) * kk * 2.0 ** -24)


NUCLEUS_BAND = nucleus_band(32, 64)   # the production geometry (32 chips x 64 candidates), for reports / defaults
AMBIGUOUS_MASS_MAX = 1e-3      # softmax mass of tokens inside the band above this: the law is ambiguous (INVALID)
GS3_ROW0_Q90 = 0.123           # TOLERANCE input (s4-20261203-205451 G-S3, the run under explanation: circular, see
#                                GATES v2.10 (c)): verify row 0 vs decode step |dlogprob| p90 (nat, raw T = 1)
GS3_ALL_Q90 = 0.134            # ... the same p90 over ALL verify rows (bars verify row 1 vs decode step 1)
GS3_ROW_MAX = 2.57             # ... and the max over the run's verify rows (nat, raw T = 1)
POWER_SIMS = 4000              # alternative draws per mutant in mc_power
MDT_POWER = 0.9                # the reported minimum-detectable TV is at this power
MAX_VARIANTS = 8               # distinct law rows (checksums) per law row kind before the entry stops reading logits
# GATES v2.10 (h) residual test + (g) device power control (amended 2026-12-04 before any TPU run, adversarial review)
RESIDUAL_BAND_REL = 1e-4       # a token with residual weight 0 on the host is "edge" (INVALID, not FAIL) when
#                                Q_1 - P_1 <= this x max(P_1, Q_1) (f32 P / Q roundings ~1e-5 relative) or when it is
#                                within the f32 nucleus band of P_1
RES_POWER_TARGET = 0.99        # simulated power of the entry's residual test vs resample-on-reject, else INVALID
CONTROL_POWER_TARGET = 0.9     # pre-run simulated power of the device power control (resample-on-reject on device)
RES_POWER_SIMS = 1000          # simulated samples per residual power figure
RES_NULL_DRAWS = 20_000        # MC null draws per sample size inside the power simulation (the verdict uses 100k)
VARIANT_BF16_ULPS = 4.0        # a law-row variant whose logits differ from the first row by <= this many bf16 ulps
#                                (per token, of max(|x|, |x'|)) is INVALID (ULP-level); beyond it FAIL
AGREE_CONF = 0.95              # one-sided Clopper-Pearson upper bound reported for the probe != production flip rate


def tv_bound(temperature: float, top_p: float, q90: float = GS3_ROW0_Q90) -> float:
    """GATES v2.10 (4): the largest TV(P_v, P_d) between the verify row-0 law and the decode-step law that recorded
    cross-program noise explains. |P_v(t) - P_d(t)| = max(P_v, P_d)(1 - e^-|d_t|), d_t = log P_v(t) - log P_d(t), so
    TV <= 1/2 (E_Pv + E_Pd)[1 - e^-|d|]; with |d| at a drawn token distributed as G-S3's verify-row-vs-step |dlogprob|
    (<= GS3_ROW0_Q90 w.p. 0.9, <= GS3_ROW_MAX always), scaled by 1/T (tempered logits), plus (1 - top_p) for the two
    nucleus truncations: 0.9 (1 - e^-q90/T) + 0.1 (1 - e^-max/T) + (1 - top_p). T 1 / top_p 0.99: 0.206; T 0.7:
    0.252 (row 1, q90 = GS3_ALL_Q90: 0.215 / 0.263). A TOLERANCE, not a noise bound: it is sized from the run whose
    G-S5 FAIL v2.10 re-judges (circular), and a verify-forward defect below it passes (GATES v2.10 (c))."""
    t = float(temperature)
    return float(0.9 * (1 - math.exp(-float(q90) / t)) + 0.1 * (1 - math.exp(-GS3_ROW_MAX / t)) + (1 - top_p))


def classify_tokens(sample, parts: dict, band: float | None = None) -> dict:
    """GATES v2.10 (2): every sampled token against the law of the row that drew it. "zero": q[t] == 0 and t is not
    within `band` of the nucleus edge (masked, -inf, or outside the nucleus by more than the f32 band) or t outside
    [0, V): a hard FAIL; "sentinel": OTHER (the call emitted no token): a hard FAIL; "edge": q[t] == 0 but the device's
    compared mass is within `band` of top_p (the f32 nucleus may keep it): INVALID, not FAIL."""
    q, mg = parts["q"], parts["margin"]
    band = parts.get("band", NUCLEUS_BAND) if band is None else band
    V = q.size
    zero, edge, sent = [], [], 0
    for t in sample:
        t = int(t)
        if t == OTHER:
            sent += 1
        elif not 0 <= t < V:
            zero.append(t)
        elif q[t] <= 0.0:
            (edge if abs(mg[t]) <= band else zero).append(t)
    return {"n": len(sample), "sentinel": sent, "zero": sorted(set(zero)), "n_zero": len(zero), "band": band,
            "edge": sorted(set(edge)), "n_edge": len(edge),
            "edge_margins": [float(mg[t]) for t in sorted(set(edge))]}


def nucleus_report(parts: dict, band: float | None = None) -> dict:
    """The nucleus-edge margin of a law (min |compared mass - top_p| over finite tokens other than the forced first)
    and the softmax mass of the tokens within `band` of the edge (whose membership f32 rounding may flip)."""
    mg, p = parts["margin"], parts["p"]
    band = parts.get("band", NUCLEUS_BAND) if band is None else band
    fin = np.isfinite(mg) & (mg != -np.inf)
    a = np.abs(mg[fin])
    amb = fin.copy()
    amb[fin] = a <= band
    return {"margin": float(a.min()) if a.size else None, "ambiguous_mass": float(p[amb].sum()),
            "n_ambiguous": int(amb.sum()), "band": band}


def gof_null(laws, ns, *, draws: int = S5_MC_DRAWS, seed=S5_MC_SEED, min_expected: float = S5_MIN_EXPECTED,
             alpha: float | None = None) -> dict:
    """The calibrated null of the v2.10 goodness of fit (GATES v2.10 (1)): samples from groups g of sizes ns[g], each
    under its own fully specified law laws[g] [V]. Bins: tokens whose expected count sum_g n_g P_g(t) >= min_expected
    (Cochran's rule, chosen from the laws only, never from the data), the rest pooled into "other" (merged into the
    smallest kept bin while "other" expects < min_expected). Statistic: Pearson's sum (O - E)^2 / E over the bins.
    Null: `draws` exact multinomial draws per group (np.random.default_rng(seed)), so the p-value
    (1 + #{sim >= stat}) / (1 + draws) is exact up to Monte-Carlo error whatever the expected counts (the chi^2
    approximation is never used for the verdict). -> bins, probs per group, expected, df, sorted sims, threshold."""
    laws = [np.asarray(q, np.float64) for q in laws]
    ns = [int(n) for n in ns]
    n = sum(ns)
    E = sum(n_g * q for n_g, q in zip(ns, laws))
    order = np.lexsort((np.arange(E.size), -E))
    nb = int(np.searchsorted(-E[order], -float(min_expected), side="right"))
    bins = [int(t) for t in order[:nb]]
    while len(bins) >= 2 and 1e-9 * max(1, n) < n - float(E[bins].sum()) < min_expected:
        bins.pop()
    pg = []
    for q in laws:
        pb = q[bins]
        pg.append(np.append(pb, max(0.0, 1.0 - float(pb.sum()))))
    exp = sum(n_g * p for n_g, p in zip(ns, pg))
    keep_other = exp[-1] > 1e-9 * max(1, n)
    if not keep_other:
        pg = [p[:-1] / p[:-1].sum() for p in pg]
        exp = exp[:-1]
    rng = np.random.default_rng(seed)
    sims = np.empty(draws)
    step = max(1, min(draws, 4_000_000 // max(1, exp.size)))
    for a in range(0, draws, step):
        m = min(step, draws - a)
        c = sum(rng.multinomial(n_g, p, size=m) for n_g, p in zip(ns, pg) if n_g > 0)
        sims[a:a + m] = (((c - exp) ** 2) / exp).sum(axis=1) if exp.size else 0.0
    sims.sort()
    out = {"bins": bins, "other": bool(keep_other), "pg": pg, "exp": exp, "n": n, "ns": ns, "df": int(exp.size - 1),
           "sims": sims, "draws": int(draws), "expected_min": float(exp.min()) if exp.size else None}
    if alpha is not None:
        out["threshold"] = gof_threshold(out, alpha)
    return out


def gof_counts(null: dict, sample) -> np.ndarray:
    idx = {t: i for i, t in enumerate(null["bins"])}
    nb = null["exp"].size
    o = np.zeros(nb, np.int64)
    last = len(null["bins"]) if null["other"] else nb - 1
    for t in sample:
        o[idx.get(int(t), last)] += 1
    return o


def gof_stat(null: dict, obs) -> float:
    e = null["exp"]
    return float((((np.asarray(obs, np.float64) - e) ** 2) / e).sum()) if e.size else 0.0


def gof_p(null: dict, stat: float) -> float:
    s = null["sims"]
    ge = s.size - int(np.searchsorted(s, stat - 1e-9 * max(1.0, abs(stat)), side="left"))
    return float((1 + ge) / (1 + s.size))


def gof_threshold(null: dict, alpha: float) -> float:
    """The statistic above which p <= alpha (FAIL): p <= alpha <=> #{sim >= stat} <= m = floor(alpha (1 + B)) - 1."""
    s = null["sims"]
    m = int(math.floor(alpha * (1 + s.size) + 1e-9)) - 1
    return float("inf") if m < 0 else float(s[s.size - m - 1])


def _norm_sf(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def min_detectable_tv(df: int, n: int, threshold: float, power: float = MDT_POWER) -> float | None:
    """The binned-law TV a deviation must reach to be detected with `power` (asymptotic, reported): the Pearson
    statistic under an alternative is ~ noncentral chi^2(df, lam), lam = n chi2dist(P', P) >= 4 n TV^2, so any binned
    deviation with TV >= sqrt(lam* / (4 n)) has lam >= lam*, where P(N(df + lam*, 2 (df + 2 lam*)) > threshold) =
    power. Deviations inside one pooled bin (e.g. within "other") are invisible to this test."""
    if df < 1 or n < 1 or not math.isfinite(threshold):
        return None
    lo, hi = 0.0, 1e7
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _norm_sf((threshold - df - mid) / math.sqrt(2 * (df + 2 * mid))) >= power:
            hi = mid
        else:
            lo = mid
    return float(min(1.0, math.sqrt(hi / (4.0 * n))))


def mc_gof(groups, *, alpha: float, seed=S5_MC_SEED, draws: int = S5_MC_DRAWS,
           min_expected: float = S5_MIN_EXPECTED) -> dict:
    """GATES v2.10 (1) judge: groups = [(tokens, law [V])] (one group per distinct law row the tokens were drawn
    from) -> stat, df, p (Monte-Carlo, exact multinomial null), threshold, min-detectable TV, informative (df >=
    S5_MIN_DF). Tokens of zero probability are classified (classify_tokens) BEFORE this; here they pool to "other"."""
    groups = [(list(t), q) for t, q in groups if len(t)]
    if not groups:
        return {"stat": None, "df": 0, "p": None, "n": 0, "informative": False, "mdtv": None}
    null = gof_null([q for _, q in groups], [len(t) for t, _ in groups], draws=draws, seed=seed,
                    min_expected=min_expected, alpha=alpha)
    obs = sum(gof_counts(null, t) for t, _ in groups)
    stat = gof_stat(null, obs)
    p = gof_p(null, stat) if null["df"] >= 1 else 1.0
    return {"stat": round(stat, 4), "df": null["df"], "p": p, "n": null["n"], "bins": len(null["bins"]),
            "other_bin": null["other"], "expected_min": null["expected_min"], "threshold": null["threshold"],
            "mdtv": min_detectable_tv(null["df"], null["n"], null["threshold"]),
            "informative": bool(null["df"] >= S5_MIN_DF), "draws": draws}


def mc_power(null: dict, alt_laws, *, alpha: float, sims: int = POWER_SIMS, seed=S5_MC_SEED + 1) -> float:
    """Share of `sims` samples (group sizes null["ns"], each group under alt_laws[g]) the judge FAILs at alpha."""
    thr = gof_threshold(null, alpha)
    rng = np.random.default_rng(seed)
    pa = []
    for q in alt_laws:
        q = np.asarray(q, np.float64)
        pb = q[null["bins"]]
        p = np.append(pb, max(0.0, 1.0 - float(pb.sum()))) if null["other"] else pb / pb.sum()
        pa.append(p / p.sum())
    c = sum(rng.multinomial(n_g, p, size=sims) for n_g, p in zip(null["ns"], pa) if n_g > 0)
    st = (((c - null["exp"]) ** 2) / null["exp"]).sum(axis=1)
    return float(np.mean(st > thr))


def gof_df(laws, ns, min_expected: float = S5_MIN_EXPECTED) -> int:
    """df of the v2.10 judge for these laws and sizes (Cochran bins, no draws): the pre-sampling informativeness."""
    return int(gof_null(laws, ns, draws=1, min_expected=min_expected)["df"])


def draft_law(qz) -> np.ndarray:
    """Q_1 [V] float64 from the probe's "qz" (z = draft logits / T over the full vocab; no top_p / mask on drafts)."""
    z = np.asarray(qz, np.float64).reshape(-1)
    fin = np.isfinite(z)
    q = np.where(fin, np.exp(z - np.max(z[fin])), 0.0)
    return q / q.sum()


def residual_parts(parts: dict, Q, band: float | None = None) -> dict:
    """GATES v2.10 (h): the law of y_1 on a rejected first round (block verification, tau = 0: the correction is drawn
    from w_0 = max(pi_0 P_1 - Q_1, 0), pi_0 = 1; spec/verify.block_verify) -> {"q": r = norm((P_1 - Q_1)+) or None
    when P_1 <= Q_1 everywhere, "rho": sum (P_1 - Q_1)+, "edge": bool [V], tokens of r = 0 whose membership f32
    rounding may flip (Q_1 - P_1 <= RESIDUAL_BAND_REL max(P_1, Q_1), or within the nucleus band of P_1)}. y_1 != d_1
    iff tau = 0 (P_1(d_1) >= Q_1(d_1) forces h_1 = 1, i.e. tau >= 1; else w_0(d_1) = 0)."""
    P, Q = np.asarray(parts["q"], np.float64), np.asarray(Q, np.float64)
    band = parts.get("band", NUCLEUS_BAND) if band is None else band
    w = np.maximum(P - Q, 0.0)
    rho = float(w.sum())
    mg = parts["margin"]
    edge = (w <= 0.0) & (((Q - P) <= RESIDUAL_BAND_REL * np.maximum(P, Q)) | (np.abs(mg) <= band))
    return {"q": (w / rho) if rho > 0 else None, "rho": rho, "edge": edge, "band_rel": RESIDUAL_BAND_REL}


def classify_residual(sample, rp: dict) -> dict:
    """Rejected-round y_1 tokens against r: "zero" (r = 0 beyond the band, or outside [0, V)): hard FAIL; "edge":
    INVALID."""
    r, edge = rp["q"], rp["edge"]
    V = edge.size
    zero, ed = [], []
    for t in sample:
        t = int(t)
        if not 0 <= t < V:
            zero.append(t)
        elif r is None or r[t] <= 0.0:
            (ed if edge[t] else zero).append(t)
    return {"n": len(sample), "n_zero": len(zero), "zero": sorted(set(zero))[:16], "n_edge": len(ed),
            "edge": sorted(set(ed))[:16]}


def residual_mutant_power(P, Q, rp: dict, n_tau0: int, *, alpha: float, sims: int = RES_POWER_SIMS,
                          seed=S5_MC_SEED + 11, draws: int = RES_NULL_DRAWS) -> dict:
    """Simulated power of the residual test (zero check + MC goodness of fit vs r) against the resample-on-reject
    verifier (the correction drawn from P_1 instead of r) given n_tau0 rejected rounds (tau = 0 does not depend on
    the correction, so the mutant shares the exact engine's count). Per rejected round: d_1 ~ norm((Q_1 - P_1)+)
    (token-level law of d_1 given rejection; block verification's differs [E]), y_1 ~ P_1; the round reads as
    rejected only when y_1 != d_1. -> power, expected rejected-and-visible count."""
    P, Q = np.asarray(P, np.float64), np.asarray(Q, np.float64)
    out = {"n_tau0": int(n_tau0), "sims": int(sims), "power": 0.0, "visible_mean": 0.0}
    dl = np.maximum(Q - P, 0.0)
    if n_tau0 < 1 or rp["q"] is None or dl.sum() <= 0:
        return out
    cP, cD = np.cumsum(P), np.cumsum(dl)
    V = P.size
    zero = (rp["q"] <= 0.0) & ~rp["edge"]
    rng = np.random.default_rng(seed)
    nulls: dict = {}
    fails, vis = 0, 0
    for _ in range(int(sims)):
        d = np.minimum(np.searchsorted(cD, rng.random(n_tau0) * cD[-1], side="right"), V - 1)
        y = np.minimum(np.searchsorted(cP, rng.random(n_tau0) * cP[-1], side="right"), V - 1)
        kept = y[y != d]
        vis += kept.size
        if kept.size == 0:
            continue
        if zero[kept].any():
            fails += 1
            continue
        m = int(kept.size)
        if m not in nulls:
            nulls[m] = gof_null([rp["q"]], [m], draws=draws, seed=[*np.atleast_1d(seed).tolist(), m], alpha=alpha)
        nl = nulls[m]
        if nl["df"] >= 1 and gof_stat(nl, gof_counts(nl, kept)) > nl["threshold"]:
            fails += 1
    out.update(power=fails / float(sims), visible_mean=round(vis / float(sims), 2))
    return out


def residual_test(tokens, drafts1, rp: dict, *, alpha: float, seed) -> dict:
    """GATES v2.10 (h) on one sample of first rounds (y_1, d_1): the rejected rounds (y_1 != d_1; OTHER excluded, it
    is judged by (b)) -> classify_residual + mc_gof vs r. FAIL evidence: n_zero > 0 or p <= alpha."""
    rej = [int(y) for y, d in zip(tokens, drafts1) if y != OTHER and int(y) != int(d)]
    c = classify_residual(rej, rp)
    if rp["q"] is None:
        g = {"stat": None, "df": 0, "p": None, "n": len(rej), "informative": False, "mdtv": None}
    else:
        g = mc_gof([(rej, rp["q"])], alpha=alpha, seed=seed)
    detected = bool(c["n_zero"] or (g["p"] is not None and g["p"] <= alpha))
    return {"n_rejected": len(rej), "n_rounds": len(tokens), "classify": c, "gof": g, "detected": detected}


def max_bf16_ulps(a, b) -> float:
    """max over tokens of |a - b| in bf16 ulps of max(|a|, |b|) (inf when finiteness differs; 0 when identical)."""
    a, b = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    fa, fb = np.isfinite(a), np.isfinite(b)
    if (fa != fb).any() or (~fa & (a != b)).any():
        return float("inf")
    m = np.maximum(np.abs(a[fa]), np.abs(b[fb]))
    ulp = np.exp2(np.floor(np.log2(np.maximum(m, 2.0 ** -126))) - 7.0)
    d = np.abs(a[fa] - b[fb]) / ulp
    return float(d.max()) if d.size else 0.0


def binom_ucb(k: int, n: int, conf: float = AGREE_CONF) -> float | None:
    """One-sided Clopper-Pearson upper bound of a binomial rate (k of n)."""
    if n < 1:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        cdf = sum(math.comb(n, i) * mid ** i * (1 - mid) ** (n - i) for i in range(k + 1))
        if cdf > 1 - conf:
            lo = mid
        else:
            hi = mid
    return float(hi)


RELABEL_MASS = 0.1


def relabel_set(probs, mass: float = RELABEL_MASS) -> set[int]:
    """The law-control token set: the most probable tokens (ties: lower id) until their mass reaches `mass` (at least
    one). Relabelled "other" in the judged sample, the chi^2 goodness of fit must FAIL: the judge sees a 10 % hole."""
    p = np.asarray(probs, np.float64)
    order = np.lexsort((np.arange(p.size), -p))
    n = int(np.searchsorted(np.cumsum(p[order]), mass, side="left")) + 1
    return {int(t) for t in order[:max(1, n)]}


def total_variation(p, q) -> float:
    return float(0.5 * np.abs(np.asarray(p, np.float64) - np.asarray(q, np.float64)).sum())


def paired_mean_test(a_means, b_means, n_se: float) -> dict:
    """Paired by prompt: d_i = a_i - b_i; PASS iff |mean(d)| <= n_se x sd(d)/sqrt(n) (n >= 2). `detectable` = n_se x
    SE: the |mean bias| at the PASS limit (a smaller real bias passes; the judge's power is reported, not assumed)."""
    a, b = np.asarray(a_means, np.float64), np.asarray(b_means, np.float64)
    d = a - b
    n = int(d.size)
    if n < 2 or not np.isfinite(d).all():
        return {"ok": False, "n": n, "mean_diff": float(d.mean()) if n else None, "se": None}
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    md = float(d.mean())
    return {"ok": bool(abs(md) <= n_se * se), "n": n, "mean_diff": md, "se": se, "z": md / se if se > 0 else None,
            "detectable": n_se * se, "mean_a": float(a.mean()), "mean_b": float(b.mean())}


# r1 verify-cost table (notes/r1-tpu-results.md, perf1 spec_verify_cost: verify of R rows / one b=1 step, T1 22.3
# ms) [M], keyed by R = K + 1 (K 4 -> R5, K 7 -> R8); R6, R7 linearly interpolated between R5 and R8 [E]. Verify
# only: no draft cost (the fallback L / ratio favours a larger K).
R1_VERIFY_RATIO = {4: 1.60, 5: 1.54, 8: 1.75, 9: 2.22, 16: 2.48}


def r1_ratio(R: int) -> tuple[float | None, str]:
    if R in R1_VERIFY_RATIO:
        return R1_VERIFY_RATIO[R], "M"
    lo = max((r for r in R1_VERIFY_RATIO if r < R), default=None)
    hi = min((r for r in R1_VERIFY_RATIO if r > R), default=None)
    if lo is None or hi is None:
        return None, "U"
    f = (R - lo) / (hi - lo)
    return round(R1_VERIFY_RATIO[lo] + f * (R1_VERIFY_RATIO[hi] - R1_VERIFY_RATIO[lo]), 4), "E"


def derived_L(hist, k: int) -> float:
    """Audit #14: L_k = E[min(tau, k) + 1] from a greedy tau histogram of a larger K (the first k drafts of the greedy
    chain are the same for every K >= k; positions shift between runs, so it is an estimate)."""
    h = np.asarray(hist, np.float64)
    n = h.sum()
    if n <= 0:
        return 1.0
    t = np.arange(h.size)
    return float((h * (np.minimum(t, k) + 1)).sum() / n)


def slope_fit(xs, ys) -> dict:
    """Least squares y = a + b x -> a, b, r2 (None when degenerate)."""
    x, y = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    if x.size < 2 or np.ptp(x) == 0:
        return {"a": None, "b": None, "r2": None, "n": int(x.size)}
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - yhat) ** 2).sum()) / ss if ss > 0 else 1.0
    return {"a": float(a), "b": float(b), "r2": float(r2), "n": int(x.size)}


def choose_k(rows: dict, *, min_r2: float) -> dict:
    """rows {K: {"L", "t_round_ms", "t_step_ms", "r2_round", "r2_step", "ratio_r1"}} -> decision: by the measured
    tok/s when every measured K has a valid fit (r2 >= min_r2 both), else by the r1 table prior (L / ratio)."""
    measured = {k: r for k, r in rows.items() if r.get("t_round_ms") and r.get("t_step_ms")}
    valid = bool(measured) and all((r.get("r2_round") or 0) >= min_r2 and (r.get("r2_step") or 0) >= min_r2
                                   for r in measured.values()) and len(measured) == len(rows)
    out: dict[str, Any] = {"basis": "measured" if valid else "r1_table", "per_k": {}}
    best, best_v = None, -1.0
    for k, r in sorted(rows.items()):
        if valid:
            v = r["L"] / r["t_round_ms"]                  # tokens per ms
            sp = r["L"] * r["t_step_ms"] / r["t_round_ms"]
        else:
            rr = r.get("ratio_r1")
            v = r["L"] / rr if rr else -1.0               # tokens per T1
            sp = v if rr else None
        out["per_k"][int(k)] = {"score": round(v, 6), "speedup": None if sp is None else round(sp, 4)}
        if v > best_v:
            best, best_v = int(k), v
    out["k"] = best
    return out


# ------------------------------------------------------------------------------------------------ drivers
def _G():
    from ergo_tpu.runtime import gates as G
    return G


def _SG():
    from ergo_tpu.runtime import spec_gates as SG
    return SG


STATE_SCALARS = ("pos", "last_token", "live", "generated", "max_new", "temperature", "top_p", "seed", "thinking",
                 "think_len")


def prefill_sampled(ctx: dict, ids: list[int], lane: int, max_new: int, *, temperature: float, top_p: float,
                    seed: int):
    """Production prefill chunks of `ids` on `lane` with sampling params (gates._prefill is greedy-only)."""
    from ergo_tpu.config import CTRL
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    ex, rt = ctx["executor"], ctx["cfg"].runtime
    start, out = 0, None
    chunks = plan_prompt_chunks(len(ids), rt)
    for k, (cp, nv) in enumerate(chunks):
        inp = dict(lane=lane, max_new=max_new, temperature=float(temperature), top_p=float(top_p), seed=int(seed),
                   thinking_open=ids[-1] == CTRL["ctrl1"], tokens=ids[start:start + nv], start=start, n_valid=nv,
                   finalize=k == len(chunks) - 1)
        out = ex.run({"op": "prefill", "cp": cp, "input": inp})
        start += nv
    return out


def snapshot_scalars(ctx: dict) -> dict:
    from ergo_tpu.runtime import programs as pg
    st = ctx["executor"].state
    return {f: np.array(pg.read_replicated(getattr(st, f))) for f in STATE_SCALARS}


def restore_scalars(ctx: dict, snap: dict, **lane0) -> None:
    """Executor state := snapshot scalars (lane 0 fields overridden by `lane0`, e.g. seed); kv / dkv untouched (rows
    >= pos are rewritten before they are read: SPEC-DECODE §5)."""
    from ergo_tpu.runtime import programs as pg
    ex, mesh = ctx["executor"], ctx["mesh"]
    new = {}
    for f in STATE_SCALARS:
        a = np.array(snap[f])
        if f in lane0:
            a[0] = lane0[f]
        new[f] = pg._put_replicated(mesh, a)
    ex.state = dataclasses.replace(ex.state, **new)


def generate(ctx: dict, prompt: list[int], n_new: int, *, spec: bool, temperature: float, top_p: float, seed: int,
             prog=None, cfg=None) -> dict:
    """One request on lane 0 through the production prefill and spec_decode[1] (or `prog` built from `cfg`) or
    decode[1] -> tokens, tau histogram (spec), residual fallbacks, health, calls, seconds."""
    from ergo_tpu.runtime import programs as pg
    G = _G()
    ex, mesh = ctx["executor"], ctx["mesh"]
    cfg = cfg or ctx["cfg"]
    rt = cfg.runtime
    G._reset(ex)
    max_new = int(min(n_new, rt.max_seq - len(prompt)))
    out = prefill_sampled(ctx, prompt, 0, max_new, temperature=temperature, top_p=top_p, seed=seed)
    toks = [int(pg.read_replicated(out.token))]
    fin = bool(pg.read_replicated(out.finished))
    health = [bool(pg.read_replicated(out.health))]
    K = int(cfg.spec.k)
    hist = np.zeros(K + 1, np.int64)
    fb, calls, t0 = 0, 0, time.perf_counter()
    while not fin and calls < max_new + 2:
        if spec:
            p = prog if prog is not None else ctx["programs"].spec_decode[1]
            inp = pg.make_spec_decode_input(mesh, cfg, lanes=[0], n_rounds=int(cfg.spec.rounds_per_call))
            ex.state, o = p(ex.weights, ex.state, inp)
            hist += pg.read_replicated(o.spec_stats)[0].astype(np.int64)
            if o.residual_fallback is not None:
                fb += int(pg.read_replicated(o.residual_fallback)[0])
        else:
            o = ex.run({"op": "decode", "b": 1, "n_steps": int(rt.decode_steps_per_call), "lanes": [0],
                        "cancel": []})
        c = int(pg.read_replicated(o.counts)[0])
        toks += [int(t) for t in pg.read_replicated(o.tokens)[0][:c]]
        health.append(bool(pg.read_replicated(o.health)))
        fin = bool(pg.read_replicated(o.finished)[0])
        calls += 1
    return {"tokens": toks, "hist": hist, "fallback": fb, "health": all(health), "calls": calls, "finished": fin,
            "seconds": round(time.perf_counter() - t0, 3)}


def probe_programs(ctx: dict, resample: bool = False) -> dict:
    """The G-S5 law probes (v2.9): spec_decode[1] and decode[1] of the launch cfg built with
    programs.build_programs(probe_logits=True): the production bodies plus one extra output, the raw logits their
    first token is drawn from (spec: verify row 0 of the first round; decode: the first step), compiled here (the
    sweep's lazy-program pattern; gate-only, never serves). -> {"spec", "decode", "compile_s"}. `resample` (GATES
    v2.10 (g), the device power control): only the spec probe, built with the resample-on-reject verifier mutant
    (build_programs(probe_resample=True)) -> {"spec", "compile_s"}."""
    from ergo_tpu.runtime import programs as pg
    SG = _SG()
    cfg, mesh, ex = ctx["cfg"], ctx["mesh"], ctx["executor"]
    consts, admit = SG._consts(ctx)
    t0 = time.perf_counter()
    progs = pg.build_programs(cfg, mesh, consts, receipts=ctx.get("receipt"), admit=admit, probe_logits=True,
                              probe_resample=resample)
    spec, dec = progs.spec_decode[1], progs.decode[1]
    spec.compile(ex.weights, ex.state, pg.abstract_spec_input(cfg, mesh, 1))
    if resample:
        return {"spec": spec, "compile_s": round(time.perf_counter() - t0, 2)}
    dec.compile(ex.weights, ex.state, pg.make_decode_input(mesh, cfg, lanes=[0], n_steps=1))
    return {"spec": spec, "decode": dec, "compile_s": round(time.perf_counter() - t0, 2)}


def think_after(thinking: bool, think_len: int, token: int) -> tuple[bool, int]:
    """Host copy of sampler.update_thinking (ctrl2 closes thinking; think_len += 1 while thinking): the strict-thinking
    state of the row after `token` (verify row r = this over d_1..d_r: spec/verify.row_thinking)."""
    from ergo_tpu.config import CTRL
    return bool(thinking) and int(token) != CTRL["ctrl2"], int(think_len) + int(bool(thinking))


def _probe_ck(pr) -> tuple[bytes, bytes]:
    """The per-chip bit checksums of the two probe rows (global [b, 2 C], chip-major) of lane 0."""
    from ergo_tpu.runtime import programs as pg
    ck = np.asarray(pg.read_gathered(pr["ck"]))[0].reshape(-1, 2)
    return ck[:, 0].tobytes(), ck[:, 1].tobytes()


def _probe_row(pr, j: int) -> np.ndarray:
    from ergo_tpu.runtime import programs as pg
    return np.asarray(pg.read_gathered(pr["vl"]))[0, j].astype(np.float32)


class _Rows:
    """Distinct law rows of one kind (keyed by checksum): the logits (read once per new checksum, at most
    MAX_VARIANTS), the row's strict-thinking state, and the tokens drawn from it."""

    def __init__(self):
        self.rows: dict = {}
        self.overflow = 0

    def add(self, key, read, thinking, think_len, token=None):
        if key not in self.rows:
            if len(self.rows) >= MAX_VARIANTS:
                self.overflow += 1
                return
            self.rows[key] = {"logits": read(), "thinking": bool(thinking), "think_len": int(think_len),
                              "tokens": []}
        if token is not None:
            self.rows[key]["tokens"].append(int(token))


def _probe_qck(pr) -> bytes:
    """The per-chip bit checksum of the probe's Q_1 row ("qck", global [b, C]) of lane 0."""
    from ergo_tpu.runtime import programs as pg
    return np.asarray(pg.read_gathered(pr["qck"]))[0].tobytes()


def _probe_q(pr) -> np.ndarray:
    from ergo_tpu.runtime import programs as pg
    return np.asarray(pg.read_gathered(pr["qz"]))[0].astype(np.float32)


def first_token_samples(ctx: dict, prompt: list[int], n_seeds: int, *, temperature: float, top_p: float,
                        prefill_seed: int, seed_base: int, probes: dict, law_of, n_check: int = 16,
                        n_agree: int = 0, screen=None) -> dict:
    """GATES v2.10 G-S5 (1) samples: after the fixed prefix (prompt + the prefill's sampled anchor), n_seeds seeds,
    spec arm (probe spec_decode[1], one round) and ordinary arm (probe decode[1], two steps), interleaved per seed;
    every call starts from the same restored lane scalars (rows >= pos are rewritten before they are read).

    y_1 (both arms) and y_2 | y_1 = v* (v* = the argmax of the arm's own y_1 law, fixed before the seeds run: a fixed
    sequence index and a fixed conditioning value, no selection on acceptance). Spec y_2: when the round emitted >= 2
    tokens it is the round's second token, drawn from verify row 1 (kind "r1"); else the next call (same program, no
    restore) emits it from its verify row 0 (kind "c2"); block verification is lossless, so given y_1 = v* each kind's
    y_2 follows its own row's law. Ordinary y_2: the second decode step (kind "d1"). Per seed also d_1 (the first
    draft) for the residual test (h), and with spec.sampling the checksum of Q_1 (the draft law of d_1; logits read
    once per new checksum).

    Per seed (no [V] read): the per-chip bit checksums of verify row 0 and of the decode step-0 row (draft- / seed-
    independence on EVERY seed; a new checksum is a law-row variant whose logits are read, at most MAX_VARIANTS), the
    first round's drafts (distinct draft vectors). Full row-0 logits are read and compared bitwise on the first
    `n_check` seeds and on every seed whose draft vector is new (up to n_check + 48 reads). The first `n_agree` seeds
    also run the PRODUCTION programs from the same state and seed (every token of the call must match the probe's;
    for a seed with a "c2" continuation the production continuation is compared too).
    `law_of(logits, thinking, think_len)` -> law_parts of one row (the caller's T, top_p, mask).
    `screen(logits_v, logits_d, thinking, think_len)` -> a reason (str) when the entry's laws are degenerate (GATES
    v2.10 (f): judged from the laws after seed 0, never from the tokens), which stops the entry: res["degenerate"]."""
    from ergo_tpu.runtime import programs as pg
    G = _G()
    ex, mesh, cfg = ctx["executor"], ctx["mesh"], ctx["cfg"]
    G._reset(ex)
    max_new = int(min(64, cfg.runtime.max_seq - len(prompt) - 2))
    out = prefill_sampled(ctx, prompt, 0, max_new, temperature=temperature, top_p=top_p, seed=prefill_seed)
    anchor = int(pg.read_replicated(out.token))
    fin0 = bool(pg.read_replicated(out.finished))
    health = [bool(pg.read_replicated(out.health))]
    res: dict[str, Any] = {"anchor": anchor, "spec": [], "ordinary": [], "fallback": 0, "prefix_finished": fin0}
    if fin0:
        return dict(res, health=all(health))
    snap = snapshot_scalars(ctx)
    th0, tl0 = bool(snap["thinking"][0]), int(snap["think_len"][0])
    res.update(snap=snap, thinking=th0, think_len=tl0, n_check=min(n_check, n_seeds), n_agree=min(n_agree, n_seeds))
    v0, d0, q0 = _Rows(), _Rows(), _Rows()        # y_1 law rows (verify row 0 / decode step 0) and Q_1, by checksum
    y2 = {"r1": _Rows(), "c2": _Rows(), "d1": _Rows()}
    vstar = {}
    v_bitwise, d_bitwise, n_reads = True, True, 0
    drafts_all, drafts_checked = set(), set()
    d1s: list[int] = []
    agree = {"spec": [], "ordinary": [], "c2": []}
    y2_na = {"spec": 0, "ordinary": 0}
    tm = {"probe_s": 0.0, "c2_s": 0.0, "agree_s": 0.0, "n_c2": 0}

    def toks(o) -> list[int]:
        c = int(pg.read_replicated(o.counts)[0])
        return [int(t) for t in pg.read_replicated(o.tokens)[0][:c]]

    t0 = time.perf_counter()
    spec_inp = pg.make_spec_decode_input(mesh, cfg, lanes=[0], n_rounds=1)
    dec_inp = pg.make_decode_input(mesh, cfg, lanes=[0], n_steps=2)
    for s in range(n_seeds):
        seed = (seed_base + s) & 0xFFFFFFFF
        ta = time.perf_counter()
        c2_s = 0.0
        # ---- spec arm
        restore_scalars(ctx, snap, seed=seed, _arm="spec")
        ex.state, o, pr = probes["spec"](ex.weights, ex.state, spec_inp)
        ts = toks(o)
        fin = bool(pg.read_replicated(o.finished)[0])
        res["spec"].append(ts[0] if ts else OTHER)
        if o.residual_fallback is not None:
            res["fallback"] += int(pg.read_replicated(o.residual_fallback)[0])
        health.append(bool(pg.read_replicated(o.health)))
        ck0, ck1 = _probe_ck(pr)
        dr = tuple(int(x) for x in np.asarray(pg.read_replicated(pr["drafts"]))[0])
        d1s.append(dr[0])
        new_draft = dr not in drafts_all
        drafts_all.add(dr)
        v0.add(ck0, lambda: _probe_row(pr, 0), th0, tl0)
        if "qz" in pr:
            qk = _probe_qck(pr)
            q0.add(qk, lambda: _probe_q(pr), th0, tl0)
            if s == 0:
                res["logits_q"] = q0.rows[qk]["logits"]
        if s == 0:
            res["logits_v"] = v0.rows[ck0]["logits"]
            vstar["spec"] = int(np.argmax(law_of(res["logits_v"], th0, tl0)["q"]))
        if s < n_check or (new_draft and n_reads < n_check + 48):
            n_reads += 1
            drafts_checked.add(dr)
            if s and not np.array_equal(_probe_row(pr, 0).view(np.uint32), res["logits_v"].view(np.uint32)):
                v_bitwise = False
        t2 = None
        if ts and ts[0] == vstar["spec"] and (len(ts) >= 2 or not fin):   # y_2 exists (no selection on stop)
            th1, tl1 = think_after(th0, tl0, ts[0])
            if len(ts) >= 2:          # y_2 from verify row 1 of this round (d_1 = y_1 accepted)
                y2["r1"].add(ck1, lambda: _probe_row(pr, 1), th1, tl1, ts[1])
            else:                     # tau = 0: the next call's verify row 0 draws y_2 (production continuation)
                tc = time.perf_counter()
                ex.state, o2, pr2 = probes["spec"](ex.weights, ex.state, spec_inp)
                t2 = toks(o2)
                health.append(bool(pg.read_replicated(o2.health)))
                if o2.residual_fallback is not None:
                    res["fallback"] += int(pg.read_replicated(o2.residual_fallback)[0])
                c20, _ = _probe_ck(pr2)
                y2["c2"].add(c20, lambda: _probe_row(pr2, 0), th1, tl1, t2[0] if t2 else OTHER)
                c2_s = time.perf_counter() - tc
                tm["n_c2"] += 1
        elif ts and ts[0] == vstar["spec"]:
            y2_na["spec"] += 1
        # ---- ordinary arm
        restore_scalars(ctx, snap, seed=seed, _arm="ordinary")
        ex.state, o, pr = probes["decode"](ex.weights, ex.state, dec_inp)
        td = toks(o)
        res["ordinary"].append(td[0] if td else OTHER)
        health.append(bool(pg.read_replicated(o.health)))
        e0, e1 = _probe_ck(pr)
        d0.add(e0, lambda: _probe_row(pr, 0), th0, tl0)
        if s == 0:
            res["logits_d"] = d0.rows[e0]["logits"]
            vstar["ordinary"] = int(np.argmax(law_of(res["logits_d"], th0, tl0)["q"]))
        elif s < n_check and not np.array_equal(_probe_row(pr, 0).view(np.uint32), res["logits_d"].view(np.uint32)):
            d_bitwise = False
        if td and td[0] == vstar["ordinary"]:
            if len(td) >= 2:
                th1, tl1 = think_after(th0, tl0, td[0])
                y2["d1"].add(e1, lambda: _probe_row(pr, 1), th1, tl1, td[1])
            else:
                y2_na["ordinary"] += 1
        tm["c2_s"] += c2_s
        tm["probe_s"] += time.perf_counter() - ta - c2_s
        if s == 0 and screen is not None:
            why = screen(res["logits_v"], res["logits_d"], th0, tl0)
            if why:
                res.update(degenerate=why, health=all(health), seconds=round(time.perf_counter() - t0, 2))
                return res
        # ---- the production programs from the same state and seed (every token of the call)
        if s < n_agree:
            tg = time.perf_counter()
            restore_scalars(ctx, snap, seed=seed, _arm="agree_spec")
            ex.state, o = ctx["programs"].spec_decode[1](ex.weights, ex.state, spec_inp)
            agree["spec"].append(toks(o) == ts)
            health.append(bool(pg.read_replicated(o.health)))
            if t2 is not None:        # the production continuation of a "c2" seed (spec y_2 source)
                ex.state, o = ctx["programs"].spec_decode[1](ex.weights, ex.state, spec_inp)
                agree["c2"].append(toks(o) == t2)
                health.append(bool(pg.read_replicated(o.health)))
            restore_scalars(ctx, snap, seed=seed, _arm="agree_ordinary")
            o = ex.run({"op": "decode", "b": 1, "n_steps": 2, "lanes": [0], "cancel": []})
            agree["ordinary"].append(toks(o) == td)
            health.append(bool(pg.read_replicated(o.health)))
            tm["agree_s"] += time.perf_counter() - tg
    mean = lambda a: round(float(np.mean(a)), 6) if a else None  # noqa: E731
    res.update(
        v_rows=v0, d_rows=d0, q_rows=q0, y2=y2, vstar=vstar, y2_not_applicable=y2_na, v_bitwise=v_bitwise,
        d_bitwise=d_bitwise, d1=d1s, n_logit_reads=n_reads, n_distinct_drafts=len(drafts_all),
        n_distinct_drafts_checked=len(drafts_checked), agree_spec=mean(agree["spec"]),
        agree_ord=mean(agree["ordinary"]),
        agree_c2=mean(agree["c2"]), n_agree_c2=len(agree["c2"]),
        agree_flips={k_: int(len(v) - sum(v)) for k_, v in agree.items()},
        agree_n={k_: len(v) for k_, v in agree.items()},
        timing={k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in tm.items()},
        seconds=round(time.perf_counter() - t0, 2), health=all(health))
    return res


def power_control_samples(ctx: dict, snap: dict, prog, n: int, *, seed_base: int) -> dict:
    """GATES v2.10 (g) device power control (amended): n first rounds of the resample-on-reject MUTANT probe
    (probe_programs(..., resample=True): block verification draws the correction from P_1 instead of the residual)
    from the law prefix at the lane's own temperature -> y_1 tokens, d_1 per call, the distinct verify row-0 / Q_1
    checksums (must equal the entry's: the mutant changes only the correction), health."""
    from ergo_tpu.runtime import programs as pg
    ex, mesh, cfg = ctx["executor"], ctx["mesh"], ctx["cfg"]
    inp = pg.make_spec_decode_input(mesh, cfg, lanes=[0], n_rounds=1)
    out, d1, cks, qcks, health, t0 = [], [], set(), set(), [], time.perf_counter()
    for s in range(n):
        restore_scalars(ctx, snap, seed=(seed_base + s) & 0xFFFFFFFF, _arm="power")
        ex.state, o, pr = prog(ex.weights, ex.state, inp)
        c = int(pg.read_replicated(o.counts)[0])
        out.append(int(pg.read_replicated(o.tokens)[0][0]) if c else OTHER)
        d1.append(int(np.asarray(pg.read_replicated(pr["drafts"]))[0][0]))
        cks.add(_probe_ck(pr)[0])
        if "qz" in pr:
            qcks.add(_probe_qck(pr))
        health.append(bool(pg.read_replicated(o.health)))
    return {"tokens": out, "d1": d1, "row0_checksums": cks, "q_checksums": qcks, "health": all(health),
            "seconds": round(time.perf_counter() - t0, 2)}


def bars_v210(top_p: float, temps) -> dict:
    """The v2.10 constants of one run (echoed in the result)."""
    return {"mc_draws": S5_MC_DRAWS, "mc_seed": S5_MC_SEED, "min_expected": S5_MIN_EXPECTED, "min_df": S5_MIN_DF,
            "y2_min_n": S5_Y2_MIN_N, "nucleus_band_base": NUCLEUS_BAND_BASE, "ambiguous_mass_max": AMBIGUOUS_MASS_MAX,
            "gs3_row0_q90": GS3_ROW0_Q90, "gs3_all_q90": GS3_ALL_Q90, "gs3_row_max": GS3_ROW_MAX,
            "residual_band_rel": RESIDUAL_BAND_REL, "res_power_target": RES_POWER_TARGET,
            "control_power_target": CONTROL_POWER_TARGET, "res_power_sims": RES_POWER_SIMS,
            "res_null_draws": RES_NULL_DRAWS, "variant_bf16_ulps": VARIANT_BF16_ULPS, "agree_conf": AGREE_CONF,
            "mdt_power": MDT_POWER, "max_variants": MAX_VARIANTS,
            "tv_tolerance": {str(t): round(tv_bound(t, top_p), 6) for t in temps},
            "tv_tolerance_row1": {str(t): round(tv_bound(t, top_p, GS3_ALL_Q90), 6) for t in temps}}


def _max_tv(laws: list) -> float:
    return max((total_variation(a, b) for i, a in enumerate(laws) for b in laws[i + 1:]), default=0.0)


def judge_law_entry(s: dict, *, temperature: float, top_p: float, law_of, alpha: float, seed) -> dict:
    """GATES v2.10 G-S5 (1) verdict of one (law prompt, temperature) entry from first_token_samples' output.
    FAIL: (a) a calibrated goodness of fit at p <= alpha (spec y_1 vs P_v, ordinary y_1 vs P_d, spec y_2 | y_1 = v*
    vs its rows' laws, ordinary y_2 | y_1 = v* vs its row's law); (b) a token of zero probability under the drawing
    row's own nucleus, or a call that emitted no token; (c) TV(P_v, P_d) above the tolerance tv_bound(T, top_p) (and
    TV of the y_2 rows r1 vs d1 when both arms condition on the same v*, at tv_bound(T, top_p, GS3_ALL_Q90)); (e) a
    law-row variant across seeds (verify row 0, decode row 0, Q_1 or one y_2 row kind) whose logits differ from the
    first row by more than VARIANT_BF16_ULPS bf16 ulps; (h) the residual test: a rejected-round y_1 (y_1 != d_1) of
    zero residual weight, or its goodness of fit vs r = norm((P_v - Q_1)+) at p <= alpha. INVALID: a token within
    the f32 band of the nucleus edge (or of the residual's support), an ambiguous nucleus (band mass >
    AMBIGUOUS_MASS_MAX), (d) probe vs production agreement != 1.0 or missing, (e) ULP-level law-row variants, fewer
    than 2 bitwise logit checks or distinct draft vectors among them, (f) an uninformative y_1 test (either arm, df
    < S5_MIN_DF) or y_2 test (n < S5_Y2_MIN_N or df < 1), (h) Q_1 missing. The residual test's simulated power
    against resample-on-reject is returned (residual.mutant_power) and barred over the run's entries by
    spec_sampling (1 - prod(1 - power) >= RES_POWER_TARGET). PASS otherwise. INVALID outranks FAIL (gates.seal);
    `fail_reasons` stay in the entry (FAIL evidence for the serve decision)."""
    fail, inval = [], []
    th0, tl0 = s["thinking"], s["think_len"]
    Pv, Pd = law_of(s["logits_v"], th0, tl0), law_of(s["logits_d"], th0, tl0)
    bound = tv_bound(temperature, top_p)
    bound1 = tv_bound(temperature, top_p, GS3_ALL_Q90)

    def tokens_check(name, sample, parts):
        c = classify_tokens(sample, parts)
        if c["n_zero"]:
            fail.append(f"{name}: {c['n_zero']} token(s) of zero probability under the drawing row's own nucleus "
                        f"{c['zero'][:8]}")
        if c["sentinel"]:
            fail.append(f"{name}: {c['sentinel']} call(s) emitted no token (OTHER)")
        if c["n_edge"]:
            inval.append(f"{name}: {c['n_edge']} token(s) within the f32 band {c['band']:.3g} of the nucleus edge "
                         f"(margins {[round(m, 9) for m in c['edge_margins'][:4]]})")
        return {k: c[k] for k in ("n", "sentinel", "n_zero", "zero", "n_edge", "edge", "edge_margins")}

    def gof(name, groups, arm):
        g = mc_gof(groups, alpha=alpha, seed=[*seed, arm])
        if g["p"] is not None and g["p"] <= alpha:
            fail.append(f"{name}: calibrated goodness of fit p {g['p']:.3g} <= {alpha}")
        return g

    def variants(name, rows, overflow, law=True):
        """(e) amended: every row must be bitwise the first (the row depends on the prefix only); a variant within
        VARIANT_BF16_ULPS bf16 ulps of the first row is INVALID (ULP-level), beyond it FAIL (a draft- / seed-
        dependent law row is a losslessness violation, e.g. a stale-KV read)."""
        ulps = max((max_bf16_ulps(rows[0]["logits"], r["logits"]) for r in rows[1:]), default=0.0)
        tv = _max_tv([law_of(r["logits"], r["thinking"], r["think_len"])["q"] for r in rows]) if law else None
        if overflow:
            inval.append(f"{name}: more than {MAX_VARIANTS} distinct law rows across seeds")
        if len(rows) > 1:
            (fail if ulps > VARIANT_BF16_ULPS else inval).append(
                f"{name}: {len(rows)} distinct rows across seeds (max {ulps:.3g} bf16 ulps vs the first, bar "
                f"{VARIANT_BF16_ULPS:g}; max TV {'-' if tv is None else f'{tv:.4g}'})")
        return {"n_rows": len(rows), "overflow": overflow, "max_bf16_ulps": None if not math.isfinite(ulps) else
                round(ulps, 3), "nonfinite_mismatch": not math.isfinite(ulps),
                "max_tv": None if tv is None else round(tv, 6)}

    tok = {"spec_y1": tokens_check("spec y_1", s["spec"], Pv), "ordinary_y1": tokens_check("ordinary y_1",
                                                                                        s["ordinary"], Pd)}
    nuc = {"P_v": nucleus_report(Pv), "P_d": nucleus_report(Pd)}
    for k_, nr in nuc.items():
        if nr["ambiguous_mass"] > AMBIGUOUS_MASS_MAX:
            inval.append(f"{k_}: nucleus edge ambiguous (mass {nr['ambiguous_mass']:.3g} within the f32 band)")
    gv = gof("spec y_1 vs P_v", [(s["spec"], Pv["q"])], 1)
    gd = gof("ordinary y_1 vs P_d", [(s["ordinary"], Pd["q"])], 2)
    for arm, g_ in (("spec", gv), ("ordinary", gd)):
        if not g_["informative"]:
            inval.append(f"{arm} y_1 test uninformative (df {g_['df']} < {S5_MIN_DF})")
    # (5) y_2 | y_1 = v*
    y2: dict[str, Any] = {"vstar": s["vstar"], "not_applicable": s["y2_not_applicable"]}
    var = {"row0": variants("verify row 0", list(s["v_rows"].rows.values()), s["v_rows"].overflow),
           "decode_row0": variants("decode step-0 row", list(s["d_rows"].rows.values()), s["d_rows"].overflow)}
    if "q_rows" in s:
        var["q1"] = variants("draft law Q_1", list(s["q_rows"].rows.values()), s["q_rows"].overflow, law=False)
    laws2 = {}
    for arm, kinds, a in (("spec", ("r1", "c2"), 3), ("ordinary", ("d1",), 4)):
        groups = []
        for kd in kinds:
            R_ = s["y2"][kd]
            rows = list(R_.rows.values())
            var[kd] = variants(f"{arm} y_2 rows {kd}", rows, R_.overflow)
            for r in rows:
                P2 = law_of(r["logits"], r["thinking"], r["think_len"])
                laws2.setdefault(kd, P2["q"])
                tok[f"{arm}_y2_{kd}"] = tokens_check(f"{arm} y_2 ({kd})", r["tokens"], P2)
                groups.append(([t for t in r["tokens"] if t != OTHER], P2["q"]))
        g2 = gof(f"{arm} y_2 | y_1 = v*", groups, a)
        g2["by_kind"] = {kd: sum(len(r["tokens"]) for r in s["y2"][kd].rows.values()) for kd in kinds}
        if g2["n"] < S5_Y2_MIN_N or g2["df"] < 1:
            inval.append(f"{arm} y_2 test uninformative (n {g2['n']} < {S5_Y2_MIN_N} or df {g2['df']} < 1)")
        y2[arm] = g2
    # (h) the residual test: rejected first rounds vs norm((P_v - Q_1)+), with its simulated power vs resample-on-reject
    resid: dict[str, Any] = {"available": "logits_q" in s and "d1" in s}
    if not resid["available"]:
        inval.append("residual test: Q_1 / d_1 missing (spec.sampling probe required): fail closed")
    else:
        Q1 = draft_law(s["logits_q"])
        rp = residual_parts(Pv, Q1)
        rt = residual_test(s["spec"], s["d1"], rp, alpha=alpha, seed=[*seed, 5])
        pw = residual_mutant_power(Pv["q"], Q1, rp, rt["n_rejected"], alpha=alpha, seed=[*seed, 6])
        resid.update(rt, rho=round(rp["rho"], 6), tv_p_q=round(total_variation(Pv["q"], Q1), 6),
                     acceptance_d1=round(1.0 - rt["n_rejected"] / max(1, rt["n_rounds"]), 4), mutant_power=pw)
        c_ = rt["classify"]
        if c_["n_zero"]:
            fail.append(f"residual test: {c_['n_zero']} rejected-round y_1 of zero residual weight "
                        f"(Q_1 >= P_v there) {c_['zero'][:8]}")
        if c_["n_edge"]:
            inval.append(f"residual test: {c_['n_edge']} rejected-round y_1 within the f32 band of the residual "
                         "support")
        g_ = rt["gof"]
        if g_["p"] is not None and g_["p"] <= alpha:
            fail.append(f"residual test: rejected-round y_1 vs norm((P_v - Q_1)+) p {g_['p']:.3g} <= {alpha}")
        # power is barred over the gate's entries (spec_sampling): the defect is a code path present at every prefix
    # (c) cross-program gap, barred by the tolerance (circular: GATES v2.10 (c))
    tv = total_variation(Pv["q"], Pd["q"])
    if tv > bound:
        fail.append(f"TV(P_v, P_d) {tv:.4g} > {bound:.4g} (cross-program tolerance)")
    tv2 = None
    if s["vstar"].get("spec") == s["vstar"].get("ordinary") and "r1" in laws2 and "d1" in laws2:
        tv2 = total_variation(laws2["r1"], laws2["d1"])
        if tv2 > bound1:
            fail.append(f"TV(verify row 1, decode step 1 | v*) {tv2:.4g} > {bound1:.4g}")
    dl = np.abs(s["logits_v"].astype(np.float64) - s["logits_d"].astype(np.float64))
    cross = {"tv_verify_vs_decode": round(tv, 6), "bound": round(bound, 6), "bound_row1": round(bound1, 6),
             "tv_y2_r1_vs_d1": None if tv2 is None else round(tv2, 6),
             "tv_y2_r1_vs_c2": round(total_variation(laws2["r1"], laws2["c2"]), 6) if {"r1", "c2"} <= set(laws2)
             else None, "max_abs_dlogit": round(float(dl[np.isfinite(dl)].max()), 6) if np.isfinite(dl).any()
             else None}
    # (d) the probe is the production program
    agr = {"spec": s["agree_spec"], "ordinary": s["agree_ord"], "n": s["n_agree"], "c2": s.get("agree_c2"),
           "n_c2": s.get("n_agree_c2", 0)}
    fl, na = s.get("agree_flips", {}), s.get("agree_n", {})
    agr["flip_rate_ucb"] = {k_: binom_ucb(fl.get(k_, 0), na[k_]) for k_ in ("spec", "ordinary") if na.get(k_)}
    if agr["spec"] is None or agr["ordinary"] is None:
        inval.append("probe agreement missing (law_agree_seeds 0): fail closed")
    elif agr["spec"] != 1.0 or agr["ordinary"] != 1.0 or agr["c2"] not in (None, 1.0):
        inval.append(f"probe agreement spec {agr['spec']} / ordinary {agr['ordinary']} / c2 {agr['c2']} != 1.0: the "
                     "judged probe is not the production program")
    # (e) draft independence, non-vacuous
    di = {"row0_bitwise": s["v_bitwise"], "decode_bitwise": s["d_bitwise"], "n_logit_reads": s["n_logit_reads"],
          "n_check": s["n_check"], "n_distinct_drafts": s["n_distinct_drafts"],
          "n_distinct_drafts_checked": s["n_distinct_drafts_checked"], "variants": var}
    if not (s["v_bitwise"] and s["d_bitwise"]) and var["row0"]["n_rows"] == 1 and var["decode_row0"]["n_rows"] == 1:
        inval.append("row-0 logits not bit-identical across checked seeds (checksums equal)")
    if s["n_check"] < 2:
        inval.append(f"law_logit_checks {s['n_check']} < 2")
    if s["n_distinct_drafts_checked"] < 2:
        inval.append(f"draft independence vacuous: {s['n_distinct_drafts_checked']} distinct draft vector(s) among "
                     "the bitwise-checked seeds")
    verdict = "INVALID" if inval else "FAIL" if fail else "PASS"
    return {"verdict": verdict, "fail_reasons": fail, "invalid_reasons": inval, "Pv": Pv["q"], "Pd": Pd["q"],
            "y1": {"spec": gv, "ordinary": gd}, "y2": y2, "residual": resid, "tokens_check": tok, "nucleus": nuc,
            "cross_program": cross, "probe_agreement": agr, "draft_independence": di}


def _spread(ps: list, n: int) -> list[int]:
    if len(ps) <= n:
        return list(range(len(ps)))
    return sorted({int(round(x)) for x in np.linspace(0, len(ps) - 1, n)})


def spec_sampling(ctx: dict) -> dict:
    """G-S5 (module docstring). Gate keys: spec_prompts (required), temperature (1.0), top_p (0.99), law_prompts
    (2: evenly spaced indices into spec_prompts, or a list of indices), law_temperatures ([temperature]; every law
    prompt is judged at each), law_seeds (2000), law_logit_checks (16, >= 2: seeds whose probe row-0 logits are read
    and compared bitwise, plus every seed with a new draft vector up to 48 more), law_agree_seeds (200, >= 1: seeds
    also run on the production programs; agreement barred at 1.0), law_power_seeds (1000: the device power control,
    resample-on-reject on device), law_alternates (3: when an entry's laws are degenerate (df < 1 at law_seeds, judged
    from the laws after seed 0) the entry moves to the next spec prompt in index order not among law_prompts, up to
    this many), lp_prompts (16), lp_new (512), prefill_seed (0), seed_base (1)."""
    from ergo_tpu.runtime import observe
    G, SG = _G(), _SG()
    cfg = ctx["cfg"]
    spec = G.gate_spec(ctx)
    vals, overridden = G.contract_values(ctx)
    prompts = SG.spec_prompts(ctx)
    T, top_p = float(spec.get("temperature", 1.0)), float(spec.get("top_p", 0.99))
    lp_sel = spec.get("law_prompts", 2)
    law_idx = [int(i) for i in lp_sel] if isinstance(lp_sel, list) else _spread(prompts, int(lp_sel))
    law_temps = [float(x) for x in spec.get("law_temperatures") or [T]]
    n_seeds = int(spec.get("law_seeds", 2000))
    lp_idx = _spread(prompts, int(spec.get("lp_prompts", 16)))
    lp_new = int(spec.get("lp_new", 512))
    p_bar, se_bar = float(vals["spec_s5_chi2_p"]), float(vals["spec_s5_se"])
    res: dict[str, Any] = {"k": int(cfg.spec.k), "temperature": T, "top_p": top_p, "law_prompts": law_idx,
                           "law_temperatures": law_temps, "law_seeds": n_seeds, "lp_prompts": lp_idx, "lp_new": lp_new,
                           "bars": {"spec_s5_chi2_p": p_bar, "spec_s5_se": se_bar},
                           "bars_overridden": overridden, "invalid_reasons": []}
    if not getattr(cfg.spec, "sampling", False):
        res.update(ok=None, n_compared=0, n_expected=None, control={"ok": None},
                   invalid_reasons=["spec.sampling is false: launch with --spec-json '{...,\"sampling\":true}'"])
        return G.finish(ctx, "spec_sampling", res)
    health, n_cmp, n_exp, fallback = [], 0, 0, 0
    law, ctl_law, ctl_pow = [], [], []
    try:
        probes = probe_programs(ctx)
        res["probe_compile_s"] = probes["compile_s"]
    except Exception as e:  # noqa: BLE001
        if not (SG._admission_error(e) or isinstance(e, ValueError)):
            raise
        probes = None
        res["invalid_reasons"].append(f"law probes not compiled: {type(e).__name__}: {e!r}"[:600])
    from ergo_tpu.runtime import programs as pg
    special = pg.read_gathered(probes["spec"].consts.special_mask) if probes else None
    n_check, n_agree = int(spec.get("law_logit_checks", 16)), int(spec.get("law_agree_seeds", 200))
    n_power = int(spec.get("law_power_seeds", 1000))
    n_alt = int(spec.get("law_alternates", 3))
    mutant = {}
    seed_base = int(spec.get("seed_base", 1))
    lawkw = dict(special=special, chips=cfg.chips, k=cfg.sample_candidates)
    t_law = time.perf_counter()
    def screen(xv, xd, th, tl, law_of):
        dv, dd = gof_df([law_of(xv, th, tl)["q"]], [n_seeds]), gof_df([law_of(xd, th, tl)["q"]], [n_seeds])
        return None if min(dv, dd) >= S5_MIN_DF else f"degenerate laws: y_1 df {dv} / {dd} < {S5_MIN_DF}"

    for i0, TL in [(i_, t_) for i_ in law_idx for t_ in law_temps] if probes else []:   # every law prompt at every T
        def law_of(x, th, tl, TL=TL):
            return law_parts(x, TL, top_p, th, tl, **lawkw)
        cands = [i0] + [k_ for k_ in [(i0 + d_) % len(prompts) for d_ in range(1, len(prompts))]
                        if k_ not in law_idx][:max(0, n_alt)]
        skipped = []
        for i in cands:                  # (f) pre-registered alternates: a degenerate law moves to the next prompt
            s = first_token_samples(ctx, prompts[i], n_seeds, temperature=TL, top_p=top_p,
                                    prefill_seed=int(spec.get("prefill_seed", 0)), seed_base=seed_base, probes=probes,
                                    law_of=law_of, n_check=n_check, n_agree=n_agree,
                                    screen=functools.partial(screen, law_of=law_of))
            health.append(s["health"])
            fallback += s["fallback"]
            if not s.get("degenerate"):
                break
            skipped.append({"prompt": i, "reason": s["degenerate"]})
        n_exp += 2 * n_seeds
        n_cmp += len(s["spec"]) + len(s["ordinary"])
        if s["prefix_finished"]:
            res["invalid_reasons"].append(f"law prompt {i} T {TL}: the prefill anchor finished the request")
            continue
        if s.get("degenerate"):
            res["invalid_reasons"].append(f"law prompt {i0} T {TL}: degenerate laws at every alternate {skipped}")
            continue
        tj = time.perf_counter()
        mseed = [S5_MC_SEED, int(i), int(round(TL * 1000))]
        j = judge_law_entry(s, temperature=TL, top_p=top_p, law_of=law_of, alpha=p_bar, seed=mseed)
        Pv = j.pop("Pv")
        j.pop("Pd")
        judge_s = time.perf_counter() - tj
        # (g) device power control (amended): the resample-on-reject verifier on device, judged by the residual test
        # vs this entry's r; pre-run simulated power >= CONTROL_POWER_TARGET at the control's expected rejections
        rs = j["residual"]
        pc_entry: dict[str, Any] = {"prompt": i, "temperature": TL, "n": n_power, "mutant": "resample_on_reject"}
        if not rs["available"]:
            pc_entry.update(p=None, ok=None, pre_power=None)
        else:
            Q1 = draft_law(s["logits_q"])
            rp = residual_parts(law_of(s["logits_v"], s["thinking"], s["think_len"]), Q1)
            n_tau0 = int(round(n_power * rs["n_rejected"] / max(1, rs["n_rounds"])))
            pre = residual_mutant_power(Pv, Q1, rp, n_tau0, alpha=p_bar, seed=[*mseed, 7])
            pc_entry["pre_power"] = pre
            if pre["power"] < CONTROL_POWER_TARGET:      # not run here; the run needs >= 1 calibrated entry
                pc_entry.update(p=None, ok=None, run=False,
                                note=f"pre-run simulated power {pre['power']:.3g} < {CONTROL_POWER_TARGET} at "
                                     f"{n_power} seeds (~{n_tau0} rejected rounds): not run at this entry")
            else:
                if "spec" not in mutant:
                    mutant.update(probe_programs(ctx, resample=True))
                    res["probe_mutant_compile_s"] = mutant["compile_s"]
                pc = power_control_samples(ctx, s["snap"], mutant["spec"], n_power, seed_base=seed_base + 1_000_000)
                health.append(pc["health"])
                n_exp += n_power
                n_cmp += len(pc["tokens"])
                rt = residual_test(pc["tokens"], pc["d1"], rp, alpha=p_bar, seed=[*mseed, 9])
                gy = mc_gof([(pc["tokens"], Pv)], alpha=p_bar, seed=[*mseed, 10])
                same = (pc["row0_checksums"] == set(s["v_rows"].rows) and
                        pc["q_checksums"] == set(s["q_rows"].rows))
                detected = bool(rt["detected"] or (gy["p"] is not None and gy["p"] <= p_bar))
                pc_entry.update(run=True, p=rt["gof"]["p"], y1_p=gy["p"], n_rejected=rt["n_rejected"],
                                n_zero=rt["classify"]["n_zero"], same_rows=same, seconds=pc["seconds"],
                                ok=None if not same else not detected)
                if not same:
                    j["invalid_reasons"].append("power control: the mutant probe's verify row-0 / Q_1 checksums differ "
                                                "from the entry's (the mutant must change only the correction)")
        if j["invalid_reasons"]:
            j["verdict"] = "INVALID"
        ctl_pow.append(pc_entry)
        top1 = int(np.argmax(Pv))
        rl = relabel_set(Pv)
        tc = mc_gof([([OTHER if x in rl else x for x in s["spec"]], Pv)], alpha=p_bar, seed=[*mseed, 8])
        hom = chi2_homogeneity(s["spec"], s["ordinary"])   # the pre-v2.9 judge: numerics between programs, reported
        gv, gd = j["y1"]["spec"], j["y1"]["ordinary"]
        law.append({"prompt": i, "law_prompt_selected": i0, "degenerate_skipped": skipped, "temperature": TL,
                    "anchor": s["anchor"], "seconds": s.get("seconds"),
                    "timing": dict(s.get("timing", {}), judge_s=round(judge_s, 2),
                                   power_control_s=pc_entry.get("seconds")),
                    "verdict": j["verdict"], "ok": j["verdict"] == "PASS", "fail_reasons": j["fail_reasons"],
                    "invalid_reasons": j["invalid_reasons"], "stat": gv["stat"], "df": gv["df"], "p": gv["p"],
                    "y1": j["y1"], "y2": j["y2"], "residual": j["residual"],
                    "ordinary_vs_own_law": {"stat": gd["stat"], "df": gd["df"], "p": gd["p"]},
                    "tokens_check": j["tokens_check"], "nucleus": j["nucleus"],
                    "cross_program": j["cross_program"], "draft_independence": j["draft_independence"],
                    "row0_logits_draft_independent": s["v_bitwise"], "decode_logits_seed_independent": s["d_bitwise"],
                    "n_logit_checks": s["n_check"],
                    "numerics": {"tv_verify_vs_decode": j["cross_program"]["tv_verify_vs_decode"],
                                 "max_abs_dlogit": j["cross_program"]["max_abs_dlogit"],
                                 "homogeneity_vs_ordinary": {k_: hom[k_] for k_ in ("stat", "df", "p")}},
                    "probe_agreement": j["probe_agreement"], "power_control": pc_entry,
                    "law_top1": top1, "law_top1_p": round(float(Pv[top1]), 6),
                    "spec_top1_share": round(s["spec"].count(top1) / max(1, len(s["spec"])), 4),
                    "ordinary_top1_share": round(s["ordinary"].count(top1) / max(1, len(s["ordinary"])), 4),
                    "spec_tokens": s["spec"], "ordinary_tokens": s["ordinary"],
                    "y2_tokens": {kd: [r["tokens"] for r in s["y2"][kd].rows.values()] for kd in s["y2"]}})
        res["invalid_reasons"] += [f"law prompt {i} T {TL}: {r_}" for r_ in j["invalid_reasons"]]
        ctl_law.append({"prompt": i, "temperature": TL, "p": tc["p"], "ok": tc["p"] is not None and tc["p"] > p_bar,
                        "relabelled": sorted(rl), "relabelled_mass": round(float(Pv[sorted(rl)].sum()), 6)})
        observe.log("spec_sampling_law", prompt=i, temperature=TL, verdict=j["verdict"], p=gv["p"],
                    ordinary_p=gd["p"], y2_p=[j["y2"][a]["p"] for a in ("spec", "ordinary")],
                    tv=j["cross_program"]["tv_verify_vs_decode"], residual_p=j["residual"].get("gof", {}).get("p"),
                    power_ok=pc_entry.get("ok"), control_p=tc["p"],
                    fail=j["fail_reasons"][:3], invalid=j["invalid_reasons"][:3])
    res["law_seconds"] = round(time.perf_counter() - t_law, 2)
    if probes:
        for p_ in (probes["spec"], probes["decode"], mutant.get("spec")):
            if p_ is not None:
                p_.compiled = None                      # free the probe executables before (2)
    # (2) mean target logprob, paired by prompt
    lp_spec, lp_ord, lp_ctl, per = [], [], [], []
    for j, i in enumerate(lp_idx):
        p = prompts[i]
        seed = int(spec.get("seed_base", 1)) + 100000 + j
        a = generate(ctx, p, lp_new, spec=True, temperature=T, top_p=top_p, seed=seed)
        b = generate(ctx, p, lp_new, spec=False, temperature=T, top_p=top_p, seed=seed)
        health += [a["health"], b["health"]]
        fallback += a["fallback"]
        Sa, Sb = a["tokens"], b["tokens"]
        sa = SG.score_rows(ctx, p + Sa, list(p[1:]) + Sa + [0])
        sb = SG.score_rows(ctx, p + Sb, list(p[1:]) + Sb + [0])
        n0 = len(p)
        la = sa["target_lp"][n0:n0 + len(Sa) - 1]      # logprob of Sa[1:] (token 0 = the prefill's, both arms)
        lb = sb["target_lp"][n0:n0 + len(Sb) - 1]
        ctl_t = list(p[1:]) + Sa[:1] + Sa[2:] + [0, 0]    # successor targets: S[j+1] scored at S[j]'s row
        sc = SG.score_rows(ctx, p + Sa, ctl_t[:len(p) + len(Sa)])
        lc = sc["target_lp"][n0:n0 + len(Sa) - 1]
        # each arm: every generated token after the prefill's (expected_tokens: shorter only on a stop id)
        n_exp += sum(G.expected_tokens(p, S_, lp_new, cfg.runtime.max_seq) - 1 for S_ in (Sa, Sb))
        n_cmp += len(la) + len(lb)
        m = lambda x: float(np.mean(np.where(np.isfinite(x), x, -1e4))) if len(x) else float("nan")  # noqa: E731
        lp_spec.append(m(la))
        lp_ord.append(m(lb))
        lp_ctl.append(m(np.where(np.isfinite(lc), lc, -1e4)))
        per.append({"prompt": i, "n_spec": len(la), "n_ord": len(lb), "mean_spec": lp_spec[-1],
                    "mean_ord": lp_ord[-1], "acceptance": SG.acceptance(a["hist"]), "spec_calls": a["calls"],
                    "spec_seconds": a["seconds"], "ord_seconds": b["seconds"]})
    lpt = paired_mean_test(lp_spec, lp_ord, se_bar)
    lpc = paired_mean_test(lp_ctl, lp_ord, se_bar)
    if spec.get("census", True):            # report only here: the sampling round's §3 row is [E] at the real geometry
        try:
            res["census"] = SG.census_check(ctx)
        except Exception as e:  # noqa: BLE001
            res["census"] = {"ok": None, "error": repr(e)[:400]}
    law_ok = bool(law) and all(x["ok"] for x in law) and len(law) == len(law_idx) * len(law_temps)
    # (h)/(g) power over the run's entries (the resample-on-reject defect is one code path, present at every prefix)
    pws = [x["residual"]["mutant_power"]["power"] for x in law if x["residual"].get("mutant_power")]
    res["residual_power"] = {"per_entry": pws, "combined": round(1.0 - float(np.prod([1.0 - p_ for p_ in pws])), 6)
                             if pws else None, "target": RES_POWER_TARGET}
    if probes and law and (not pws or res["residual_power"]["combined"] < RES_POWER_TARGET):
        res["invalid_reasons"].append(f"law part underpowered vs resample-on-reject: combined simulated power "
                                      f"{res['residual_power']['combined']} < {RES_POWER_TARGET} (more law_seeds)")
    if probes and law and not any(c.get("run") for c in ctl_pow):
        res["invalid_reasons"].append(f"device power control uncalibrated: no entry reaches pre-run simulated power "
                                      f"{CONTROL_POWER_TARGET} at {n_power} seeds")
    res.update(law=law, logprob=dict(lpt, per_prompt=per), residual_fallback=fallback, health=all(health),
               n_compared=n_cmp, n_expected=n_exp,
               control={"ok": bool(any(c["ok"] for c in ctl_law) or any(c["ok"] is True for c in ctl_pow)
                                   or lpc["ok"]), "law": ctl_law, "power": ctl_pow,
                        "logprob": {k: lpc.get(k) for k in ("ok", "mean_diff", "se")}},
               fail_reasons=[f"law prompt {x['prompt']} T {x['temperature']}: {r_}" for x in law
                             for r_ in x["fail_reasons"]],
               bars_v210=bars_v210(top_p, law_temps),
               ok=bool(law_ok and lpt["ok"] and fallback == 0 and all(health)))
    G.gate_progress(ctx, "spec_sampling", law_verdicts=[x["verdict"] for x in law], law_p=[x["p"] for x in law],
                    lp=lpt, fallback=fallback, health=res["health"])
    return G.finish(ctx, "spec_sampling", res)


def time_calls(ctx: dict, prog, cfg_k, prompt: list[int], *, rounds: list[int], steps: list[int], reps: int,
               temperature: float, top_p: float, seed: int) -> dict:
    """In-program cost by slope (DR#20, PB coll-017/018): from ONE prefilled prefix (scalars restored before every
    call), interleaved A B A B per rep: spec `prog` with n_rounds in `rounds`, ordinary decode[1] with n_steps in
    `steps`; wall seconds per call (sync on the read) regressed on the rounds / steps the call really ran. Rep 0
    warms up and is dropped. -> fits (ms), raw points, health."""
    from ergo_tpu.runtime import programs as pg
    G = _G()
    ex, mesh = ctx["executor"], ctx["mesh"]
    G._reset(ex)
    max_new = int(cfg_k.runtime.max_seq - len(prompt) - 1)
    out = prefill_sampled(ctx, prompt, 0, max_new, temperature=temperature, top_p=top_p, seed=seed)
    health = [bool(pg.read_replicated(out.health))]
    snap = snapshot_scalars(ctx)
    xr, yr, xs, ys = [], [], [], []
    for rep in range(reps + 1):
        for n in rounds:
            restore_scalars(ctx, snap)
            inp = pg.make_spec_decode_input(mesh, cfg_k, lanes=[0], n_rounds=int(n))
            t0 = time.perf_counter()
            ex.state, o = prog(ex.weights, ex.state, inp)
            r = int(pg.read_replicated(o.rounds))
            dt = time.perf_counter() - t0
            health.append(bool(pg.read_replicated(o.health)))
            if rep:
                xr.append(r)
                yr.append(dt * 1e3)
        for n in steps:
            restore_scalars(ctx, snap)
            t0 = time.perf_counter()
            o = ex.run({"op": "decode", "b": 1, "n_steps": int(n), "lanes": [0], "cancel": []})
            c = int(pg.read_replicated(o.counts)[0])
            dt = time.perf_counter() - t0
            health.append(bool(pg.read_replicated(o.health)))
            if rep:
                xs.append(c)
                ys.append(dt * 1e3)
    return {"round": slope_fit(xr, yr), "step": slope_fit(xs, ys), "points": {"rounds": [xr, yr], "steps": [xs, ys]},
            "ctx": len(prompt), "health": all(health)}


def spec_ksweep(ctx: dict) -> dict:
    """K sweep (module docstring; measurement). Gate keys: spec_prompts (required), ksweep_ks ([4, 5, 7]),
    ksweep_prompts (8), ksweep_n_new (256), ksweep_temperatures ([0.0, 1.0]; T > 0 needs spec.sampling, else
    skipped and recorded), ksweep_top_p (0.99), ksweep_decision_temperature (1.0 with sampling, else 0.0),
    ksweep_timing_prompt (index into the selected prompts, 0), ksweep_timing_rounds ([2, 8]), ksweep_timing_steps
    ([2, 8]), ksweep_timing_reps (5), ksweep_min_r2 (0.99, the S0 fit rule), seed_base (1)."""
    from ergo_tpu.runtime import observe
    from ergo_tpu.runtime import programs as pg
    G, SG = _G(), _SG()
    cfg, mesh, ex = ctx["cfg"], ctx["mesh"], ctx["executor"]
    spec = G.gate_spec(ctx)
    sampling = bool(getattr(cfg.spec, "sampling", False))
    ks = [int(k) for k in spec.get("ksweep_ks", [4, 5, 7])]
    temps_all = [float(t) for t in spec.get("ksweep_temperatures", [0.0, 1.0])]
    temps = [t for t in temps_all if t <= 0.0 or sampling]
    dec_t = spec.get("ksweep_decision_temperature")
    dec_t = float(dec_t) if dec_t is not None else (1.0 if sampling and 1.0 in temps else 0.0)
    prompts_all = SG.spec_prompts(ctx)
    sel = _spread(prompts_all, int(spec.get("ksweep_prompts", 8)))
    prompts = [prompts_all[i] for i in sel]
    n_new = int(spec.get("ksweep_n_new", 256))
    top_p = float(spec.get("ksweep_top_p", 0.99))
    seed_base = int(spec.get("seed_base", 1))
    min_r2 = float(spec.get("ksweep_min_r2", 0.99))
    tp = prompts[int(spec.get("ksweep_timing_prompt", 0))]
    res: dict[str, Any] = {"kind": "measurement", "launch_k": int(cfg.spec.k), "ks": ks, "temperatures": temps,
                           "temperatures_skipped": [t for t in temps_all if t not in temps],
                           "decision_temperature": dec_t, "prompts": sel, "n_new": n_new, "top_p": top_p,
                           "invalid_reasons": [], "per_k": {}}
    if dec_t not in temps:
        res["invalid_reasons"].append(f"decision temperature {dec_t} not measured (temperatures {temps})")
    consts, admit = SG._consts(ctx)
    health, rows, hists = [], {}, {}
    for K in ks:
        entry: dict[str, Any] = {"R": K + 1}
        startup = K == int(cfg.spec.k)
        cfg_k = cfg if startup else dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k=K, k_by_ctx=()))
        try:
            if startup:
                prog = ctx["programs"].spec_decode[1]
            else:
                cfg_k.validate(device_count=cfg.chips)
                t0 = time.perf_counter()
                prog = pg.build_programs(cfg_k, mesh, consts, receipts=ctx.get("receipt"),
                                         admit=admit).spec_decode[1]
                prog.compile(ex.weights, ex.state, pg.abstract_spec_input(cfg_k, mesh, 1))
                entry["compile_s"] = round(time.perf_counter() - t0, 2)
        except Exception as e:  # noqa: BLE001
            if not (SG._admission_error(e) or isinstance(e, ValueError)):
                raise
            entry["error"] = f"{type(e).__name__}: {e!r}"[:600]
            res["per_k"][K] = entry
            observe.log("spec_ksweep_k", k=K, error=entry["error"], alarm=True)
            continue
        entry["startup_program"] = startup
        acc = {}
        for T in temps:
            hist = np.zeros(K + 1, np.int64)
            fb = 0
            for i, p in enumerate(prompts):
                g = generate(ctx, p, n_new, spec=True, temperature=T, top_p=top_p, seed=seed_base + i, prog=prog,
                             cfg=cfg_k)
                hist += g["hist"]
                fb += g["fallback"]
                health.append(g["health"])
            acc[str(T)] = dict(SG.acceptance(hist), residual_fallback=fb)
            if T <= 0.0:
                hists[K] = hist
        entry["acceptance"] = acc
        tm = time_calls(ctx, prog, cfg_k, tp, rounds=[int(x) for x in spec.get("ksweep_timing_rounds", [2, 8])],
                        steps=[int(x) for x in spec.get("ksweep_timing_steps", [2, 8])],
                        reps=int(spec.get("ksweep_timing_reps", 5)), temperature=dec_t, top_p=top_p, seed=seed_base)
        health.append(tm["health"])
        entry["timing"] = tm
        ratio, lab = r1_ratio(K + 1)
        L = acc.get(str(dec_t), {}).get("L")
        t_r, t_s = tm["round"]["b"], tm["step"]["b"]
        entry["prior_r1"] = {"ratio": ratio, "label": lab}
        if L is not None:
            rows[K] = {"L": L, "t_round_ms": t_r, "t_step_ms": t_s, "r2_round": tm["round"]["r2"],
                       "r2_step": tm["step"]["r2"], "ratio_r1": ratio}
            if t_r and t_s and t_r > 0 and t_s > 0:
                entry["tok_per_s"] = round(1e3 * L / t_r, 2)
                entry["speedup"] = round(L * t_s / t_r, 4)
                entry["break_even_L"] = round(t_r / t_s, 4)
        observe.log("spec_ksweep_k", k=K, L=L, t_round_ms=t_r, t_step_ms=t_s, speedup=entry.get("speedup"))
        res["per_k"][K] = entry
        if not startup:
            prog.compiled = None                       # free the executable before the next K
    if hists:
        kmax = max(hists)
        res["derived_from_kmax"] = {"k_max": kmax, "L_measured": {k: SG.acceptance(h)["L"] for k, h in hists.items()},
                                    "L_derived": {k: round(derived_L(hists[kmax], k), 4) for k in ks}}
    errs = [k for k in ks if "error" in res["per_k"].get(k, {})]
    if errs:
        res["invalid_reasons"].append(f"K {errs} not measured (compile / admission)")
    res["decision"] = choose_k(rows, min_r2=min_r2) if rows else {"k": None, "basis": None}
    k_star = res["decision"]["k"]
    if k_star is not None:
        res["recommended_spec_json"] = {"enabled": True, "k": k_star, "sampling": sampling}
    res.update(health=all(health), n_compared=len(rows), n_expected=len(ks),
               ok=bool(rows) and len(rows) == len(ks) and res["decision"]["basis"] == "measured" and all(health))
    G.gate_progress(ctx, "spec_ksweep", decision=res["decision"], per_k={k: {x: e.get(x) for x in (
        "speedup", "tok_per_s", "break_even_L")} for k, e in res["per_k"].items()})
    return G.finish(ctx, "spec_ksweep", res, kind="meas")


__all__ = ["chi2_sf", "top_bins", "binned", "chi2_homogeneity", "chi2_gof", "target_law", "law_parts", "tv_bound",
           "classify_tokens", "nucleus_report", "gof_null", "gof_counts", "gof_stat", "gof_p", "gof_threshold",
           "min_detectable_tv", "mc_gof", "mc_power", "think_after", "judge_law_entry", "power_control_samples",
           "gof_df", "draft_law", "residual_parts", "classify_residual", "residual_mutant_power", "residual_test",
           "max_bf16_ulps", "binom_ucb", "bars_v210", "RELABEL_MASS",
           "relabel_set", "total_variation", "paired_mean_test", "R1_VERIFY_RATIO", "r1_ratio", "derived_L",
           "slope_fit", "choose_k", "prefill_sampled", "snapshot_scalars", "restore_scalars", "generate",
           "probe_programs", "first_token_samples", "spec_sampling", "time_calls", "spec_ksweep"]
