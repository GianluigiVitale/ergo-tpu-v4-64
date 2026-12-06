"""GATES v2.10 G-S5 (1) calibration and power by CPU simulation (no jax; numpy only). Evidence for docs/GATES.md v2.10.

For peaked long-tail laws at the production sample size (n 2000, top_p 0.99, V 151552 and 262144, the law at T 1 and at
T 0.7) it draws `--reps` samples from an EXACT sampler and reports the false-FAIL rate at alpha 1e-3 of
  * the v2.10 judge (spec_gates_s5.gof_null: Monte-Carlo p-value, exact multinomial null of S5_MC_DRAWS draws,
    Cochran bins), and
  * the v2.9 judge (Pearson chi^2 on the top-20 tokens + other, chi^2_df tail),
plus, per law: df, the minimum-detectable binned TV (90 % power), the hard-FAIL count of draws from a device-style
f32 nucleus (f32 log-probs, sequential f32 cumsum) under the f64 law with the f32 band (must be 0: edge tokens are
INVALID, never FAIL), and the power of the v2.10 judge against small mutants (lane temperature x1.05 / x1.1, a 5 %
leak of the untruncated law, a nucleus that ignores top_p (caught by the per-token zero-probability check)).
The LAWS have Zipf 0.6-1.0 tails over ~150k tokens: only the top-1 token reaches an expected count of 5, so df = 1 and
the judge is a binomial test of the top-1 frequency there (adversarial review #3; a defect that keeps P(top1) is
invisible at df 1).

Section 2 (adversarial review #1-#3, concentrated tails: Zipf 1.1 / 1.2, top1 0.3-0.9, df 5-25, `--reps2`): per law
the df, the min-detectable TV, the y_1 judge's false-FAIL, its power against a lane-temperature mutant (x1.05) and a
tail-rank swap that keeps P(top1) (ranks 2 <-> 3), and, per draft quality (Q_1 = target logits + N(0, sigma^2),
sigma 0.3 / 0.6 / 1.0 -> acceptance), the resample-on-reject verifier's TV and the power against it of (i) the y_1
judge (closed-form mutant law min(P, Q) + rho P, token-level) and (ii) the residual test (h) (spec_gates_s5.
residual_mutant_power at the expected rejected count n rho), plus the residual test's false-FAIL on an exact sampler.

  python scripts/gs5_v210_calibration.py [--reps 20000] [--vocab 150000 262144] [--reps2 2000] [--section 1 2]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo_tpu.runtime import spec_gates_s5 as S5  # noqa: E402

ALPHA = 1e-3
N = 2000
TOP_P = 0.99
LAWS = [(1.0, 0.98, 0.6), (1.0, 0.9, 0.6), (1.0, 0.73, 0.6), (1.0, 0.9, 1.0), (0.7, 0.98, 0.6), (0.7, 0.9, 0.6)]
LAWS2 = [(1.0, 0.98, 1.1), (1.0, 0.9, 1.1), (1.0, 0.7, 1.2), (1.0, 0.5, 1.2), (1.0, 0.3, 1.2), (0.7, 0.9, 1.1), (0.7, 0.5, 1.2)]
SIGMAS = (0.3, 0.6, 1.0)


def long_tail_logits(V: int, top1: float, zipf: float, T: float) -> np.ndarray:
    """Raw logits whose law at temperature T is: top-1 mass top1, a Zipf(zipf) tail over V - 1 tokens."""
    p = np.r_[top1, np.arange(1, V, dtype=np.float64) ** -zipf]
    p[1:] *= (1.0 - top1) / p[1:].sum()
    return T * np.log(p)


def f32_nucleus(x, T: float, top_p: float, chips: int = 32, k: int = 64) -> np.ndarray:
    """The device's nucleus arithmetic in f32 -> the law an f32 device draws from. Fast path (sampler.target_dist):
    logp = z - lse over the C k sorted candidates, p = exp, keep (cum - p) < top_p with a SEQUENTIAL f32 cumsum (the
    pessimistic scan order). When the cut reaches past the C k candidates (`_needs_exact`), the exact path
    (nucleus_key_threshold): token kept iff the f32 mass of strictly larger tokens < top_p, that mass a per-chip f32
    sum (numpy pairwise ~ the device's tree reduce) plus a sum over chips; evaluated near the f64 edge."""
    z = (np.asarray(x, np.float32) / np.float32(T)).astype(np.float32)
    V = z.size
    m = z.max()
    lse = np.float32(m + np.log(np.exp(z - m, dtype=np.float32).reshape(chips, -1).sum(axis=1, dtype=np.float32)
                                .sum(dtype=np.float32)))
    order = np.lexsort((np.arange(V), -z))
    nc = chips * k
    p_s = np.exp((z[order] - lse).astype(np.float32)).astype(np.float32)
    cum = np.cumsum(p_s[:nc], dtype=np.float32)
    keep_c = (cum - p_s[:nc]) < np.float32(top_p)
    keep_c[0] = True
    q = np.zeros(V)
    if not keep_c[-1]:                                       # the nucleus ends inside the candidates: fast path
        q[order[:nc][keep_c]] = p_s[:nc][keep_c]
        return q / q.sum()
    p_all = np.exp((z - lse).astype(np.float32)).astype(np.float32)
    ex = np.concatenate([[0.0], np.cumsum(p_s.astype(np.float64))[:-1]])
    e = int(np.searchsorted(ex, top_p))                      # the f64 edge in the sorted order
    keep_s = np.zeros(V, bool)
    keep_s[:max(0, e - 64)] = True
    for i in range(max(0, e - 64), min(V, e + 64)):          # f32 strictly-larger mass of the tokens near the edge
        larger = z > z[order[i]]
        mass = np.where(larger, p_all, np.float32(0)).reshape(chips, -1).sum(axis=1, dtype=np.float32)
        keep_s[i] = mass.sum(dtype=np.float32) < np.float32(top_p)
    q[order[keep_s]] = p_s[keep_s]
    return q / q.sum()


def draws(q, reps: int, n: int, rng) -> np.ndarray:
    cdf = np.cumsum(q)
    return np.minimum(np.searchsorted(cdf, rng.random((reps, n)) * cdf[-1], side="right"), q.size - 1)


def v29_fail(q, toks, n: int) -> np.ndarray:
    top = np.lexsort((np.arange(q.size), -q))[:20]
    e = np.append(q[top], max(0.0, 1.0 - q[top].sum())) * n
    keep = e > 1e-9
    i20 = np.full(q.size, 20)
    i20[top] = np.arange(20)
    o = np.stack([np.bincount(i20[t], minlength=21) for t in toks])
    hit0 = (o[:, ~keep] > 0).any(axis=1)                    # the v2.9 "zero-probability bin was hit" FAIL
    o = o[:, keep]
    s = (((o - e[keep]) ** 2) / e[keep]).sum(axis=1)
    df = int(keep.sum()) - 1
    return hit0 | np.array([df > 0 and S5.chi2_sf(x, df) <= ALPHA for x in s])


def judge_counts(null, toks, V: int) -> np.ndarray:
    nb = null["exp"].size
    idx = np.full(V, len(null["bins"]) if null["other"] else nb - 1)
    idx[null["bins"]] = np.arange(len(null["bins"]))
    o = np.stack([np.bincount(idx[t], minlength=nb) for t in toks])
    return (((o - null["exp"]) ** 2) / null["exp"]).sum(axis=1)


def section2(V: int, reps: int, power_reps: int) -> None:
    """Concentrated-tail laws: df per law, y_1 judge calibration / power, the residual test vs resample-on-reject."""
    print(f"\n[section 2] V {V}, n {N}, alpha {ALPHA}, reps {reps}, power sims {power_reps}")
    print("T    top1 zipf | df  mdtv  | y1 false-FAIL | y1 power: Tx1.05 swap2<->3 | sigma acc   bugTV  | y1 power "
          "| residual: n_rej power false-FAIL")
    for T, top1, z in LAWS2:
        t0 = time.perf_counter()
        x = long_tail_logits(V, top1, z, T)
        parts = S5.law_parts(x, T, TOP_P, False, 0, None, chips=32, k=64)
        q = parts["q"]
        rng = np.random.default_rng([V, int(T * 100), int(top1 * 100), int(z * 10), 2])
        null = S5.gof_null([q], [N], seed=[S5.S5_MC_SEED, V, int(T * 100), 2], alpha=ALPHA)
        thr = null["threshold"]
        nf = 0
        for c in range(0, reps, 2000):
            nf += int((judge_counts(null, draws(q, min(2000, reps - c), N, rng), V) > thr).sum())
        o = np.lexsort((np.arange(V), -q))
        sw = q.copy()
        sw[o[1]], sw[o[2]] = q[o[2]], q[o[1]]
        pw_t = S5.mc_power(null, [S5.law_parts(x, T * 1.05, TOP_P, False, 0, None)["q"]], alpha=ALPHA,
                           sims=power_reps)
        pw_s = S5.mc_power(null, [sw], alpha=ALPHA, sims=power_reps)
        mdtv = S5.min_detectable_tv(null["df"], N, thr)
        head = (f"{T:<4} {top1:<4} {z:<4} | {null['df']:<3d} {mdtv:.3f} | {nf / reps:.5f}       | "
                f"{pw_t:.3f}  {pw_s:.3f}     ")
        for sig in SIGMAS:
            Q = S5.draft_law((x / T + np.random.default_rng([7, int(sig * 10)]).normal(0, sig, V)).astype(np.float32))
            acc = float(np.minimum(q, Q).sum())
            rho = 1.0 - acc
            mut = np.minimum(q, Q) + rho * q                 # token-level resample-on-reject y_1 law
            bug_tv = S5.total_variation(q, mut)
            pw_y1 = S5.mc_power(null, [mut], alpha=ALPHA, sims=power_reps)
            rp = S5.residual_parts(parts, Q)
            n_rej = int(round(N * rho))
            pw_r = S5.residual_mutant_power(q, Q, rp, n_rej, alpha=ALPHA, sims=min(power_reps, 500))["power"]
            ff = 0                                           # exact sampler: rejected rounds ~ r exactly
            if rp["q"] is not None and n_rej > 0:
                rnull = S5.gof_null([rp["q"]], [n_rej], seed=[S5.S5_MC_SEED, 3], alpha=ALPHA)
                rr = min(reps, 2000)
                ff = int((judge_counts(rnull, draws(rp["q"], rr, n_rej, rng), V) > rnull["threshold"]).sum()) / rr
            print(f"{head}| {sig:<5} {acc:.3f} {bug_tv:.4f} | {pw_y1:.3f}    | {n_rej:<5d} {pw_r:.3f} {ff:.4f}"
                  f"   [{time.perf_counter() - t0:.0f} s]", flush=True)
            head = " " * len(head)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--power-reps", type=int, default=2000)
    ap.add_argument("--vocab", type=int, nargs="+", default=[151_552, 262_144])   # multiples of 32 chips
    ap.add_argument("--reps2", type=int, default=2000)
    ap.add_argument("--section", type=int, nargs="+", default=[1, 2])
    a = ap.parse_args(argv)
    if 2 in a.section:
        section2(a.vocab[0], a.reps2, min(a.power_reps, 1000))
    if 1 not in a.section:
        return 0
    print(f"alpha {ALPHA}, n {N}, top_p {TOP_P}, null draws {S5.S5_MC_DRAWS}, reps {a.reps}")
    print("V       T    top1 zipf | nucleus  df  mdtv  | v2.10 false-FAIL (sd)     | v2.9 false-FAIL | f32-device "
          "hard FAIL / edge | power: Tx1.05 Tx1.1 leak5% | zero-check: ignore-top_p leak5%")
    for V in a.vocab:
        for T, top1, z in LAWS:
            t0 = time.perf_counter()
            x = long_tail_logits(V, top1, z, T)
            P = S5.law_parts(x, T, TOP_P, False, 0, None, chips=32, k=64)
            q = P["q"]
            rng = np.random.default_rng([V, int(T * 100), int(top1 * 100), int(z * 10)])
            null = S5.gof_null([q], [N], seed=[S5.S5_MC_SEED, V, int(T * 100)], alpha=ALPHA)
            thr = null["threshold"]
            nf_new = nf_old = 0
            for c in range(0, a.reps, 2000):
                toks = draws(q, min(2000, a.reps - c), N, rng)
                nf_new += int((judge_counts(null, toks, V) > thr).sum())
                nf_old += int(v29_fail(q, toks, N).sum())
            r_new, r_old = nf_new / a.reps, nf_old / a.reps
            sd = (ALPHA * (1 - ALPHA) / a.reps) ** 0.5
            # f32 device nucleus drawn, judged by the f64 law + band
            q32 = f32_nucleus(x, T, TOP_P)
            t32 = draws(q32, 50, N, rng).reshape(-1)
            cl = S5.classify_tokens(t32.tolist(), P)
            # power of the v2.10 judge against small mutants (n 2000)
            pw = []
            for f in (1.05, 1.1):
                pw.append(S5.mc_power(null, [S5.law_parts(x, T * f, TOP_P, False, 0, None)["q"]], alpha=ALPHA,
                                      sims=a.power_reps))
            full = P["p"]
            pw.append(S5.mc_power(null, [0.95 * q + 0.05 * full], alpha=ALPHA, sims=a.power_reps))
            # ignore top_p: P(at least one zero-probability token among n draws)
            out_mass = float(full[q == 0].sum())
            p_zero = 1 - (1 - out_mass) ** N
            p_leak = 1 - (1 - 0.05 * out_mass) ** N
            mdtv = S5.min_detectable_tv(null["df"], N, thr)
            print(f"{V:<7d} {T:<4} {top1:<4} {z:<4} | {int((q > 0).sum()):<7d} {null['df']:<3d} {mdtv:.3f} | "
                  f"{r_new:.5f} ({sd:.5f})        | {r_old:.4f}          | {cl['n_zero']} / {cl['n_edge']} of "
                  f"{t32.size}           | {pw[0]:.3f} {pw[1]:.3f} {pw[2]:.3f}     | {p_zero:.3f} {p_leak:.3f}   "
                  f"[{time.perf_counter() - t0:.0f} s]",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
