"""Calibration of the spec_speed early-divergence judge (GATES v2.11, prefix_rule "median_first_unexcused_v2").

Input: the divergence entries of recorded pod runs (tests/fixtures/spec_div/recorded_runs.json, extracted from the
gate JSONs). CALIBRATION uses ONLY runs recorded BEFORE prod1-20261204-021000 (the run that failed the v1 rule; DR#1:
the bar is never set on the run it would judge):
  spec_speed   s6-20261203-185206, s6b-20261203-192659, s6c-20261203-223204, kctx-20261204-005113
               (B lanes vs the ordinary greedy stream: two correct bf16 programs, the same text)
  decode_parity rsB-20261203-215727, ho24-20261203-224633, rsC-20261204-003126
               (batched_vs_solo: decode b16 vs b1 of the same prompt, first differing token and its gap)
Identical streams recorded twice (s6b / s6c / kctx share their B streams; B5 == B7; rsC == rsB) are counted once.
Spec streams are identified by content, not by setup index: the fixture has no token streams, so a setup's identity is
its fingerprint (the first divergence of every B arm of that setup, same lane); s6 setups 4 and 5 repeat the
fingerprints of its setups 1 and 2 (B4 10 / 100, B5 24 / 56) and are counted once with them (review 2026-12-04).

Output (JSON): the honest divergence-gap pool (n, max, quantiles) vs the noise bar excuse_nat 3.8 (the gap AT the
first divergence only); the honest first-divergence pool and the v1 false-FAIL rate it implies (P[median of 5 setups
< 8] by resampling, seed 0), pooled and spec-streams-only; the honest first-unexcused pool (runs with excuse_nat 3.8:
ONE stream set, s6c == kctx), its censoring at the overlap, the resampled v2 rate AND the 95 % upper bound on it (0
early values of n: per-setup p <= 1 - 0.05^(1/n), then P[Binom(5, p) >= 3]); the honest gaps AFTER the divergence
(B's own later tokens at >= 3.8 nat: the first-unexcused values that are not censored, and the covers they give);
and, labelled INFORMATION ONLY, prod1 judged by v1 (its recorded rule: FAIL stands) and by v2.

  python scripts/spec_prefix_calibration.py [fixture.json]
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "spec_div" / "recorded_runs.json"
PROD1 = "prod1-20261204-021000"
CALIBRATION_SPEC = ("s6-20261203-185206", "s6b-20261203-192659", "s6c-20261203-223204", "kctx-20261204-005113")
CALIBRATION_DP = ("dp-rsB-20261203-215727", "dp-ho24-20261203-224633", "dp-rsC-20261204-003126")
NOISE_BAR = 3.8             # excuse_nat (GATES spec_s1_bad_gap, B6a flip-gap p99): the bar v2 judges against
MIN_PREFIX = 8              # min_prefix_agree (unchanged)
N_SETUPS = 5                # setups per arm of the 2k gating group (5 in every recorded run)


def _s6():
    name = "ergo_gate_spec_speed"
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "tpu" / "spec_speed.py")
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def run_stamp(run: str) -> str:
    """'<YYYYmmdd>-<HHMMSS>' of a run id (the launch time)."""
    parts = run.split("-")
    return f"{parts[-2]}-{parts[-1]}"


def _p_median_below(pool: list[int], bar: float, n: int = N_SETUPS, draws: int = 20000) -> float:
    rng = np.random.default_rng(0)
    x = rng.choice(np.asarray(pool, np.float64), size=(draws, n), replace=True)
    return float(np.mean(np.median(x, axis=1) < bar))


def _p_median_below_upper(n_ok: int, n: int = N_SETUPS, conf: float = 0.95) -> float:
    """Upper `conf` bound on P[median of n setups < bar] when 0 of `n_ok` iid honest values were below the bar: the
    per-setup rate p <= 1 - (1 - conf)^(1 / n_ok) (one-sided, exact binomial), then P[Binom(n, p) > n / 2]."""
    from math import comb
    p = 1.0 - (1.0 - conf) ** (1.0 / n_ok)
    return float(sum(comb(n, k) * p ** k * (1.0 - p) ** (n - k) for k in range(n // 2 + 1, n + 1)))


def _fingerprints(group: dict) -> dict:
    """{(setup, lane): fingerprint} of one group: the (arm, first divergence) of every B arm of the setup (the fixture
    keeps no token streams; equal fingerprints on the same lane = the same prompt's streams)."""
    fp: dict = {}
    for arm, dv in sorted(group["divergence"].items()):
        if arm.startswith("B"):
            for e in dv:
                fp.setdefault((e.get("setup"), e.get("lane")), []).append((arm, e["first_div"]))
    return {k: tuple(v) for k, v in fp.items()}


def calibrate(fx: dict) -> dict:
    """Calibration statistics from the pre-prod1 runs only (module docstring)."""
    assert PROD1 not in CALIBRATION_SPEC
    assert all(run_stamp(r) < run_stamp(PROD1) for r in CALIBRATION_SPEC + CALIBRATION_DP)
    gaps, fds, fus, fu_n = {}, {}, {}, {}
    for run in CALIBRATION_SPEC:
        r = fx["spec_speed"][run]
        ex = r["spec"].get("excuse_nat")
        for g in r["groups"]:
            fps = _fingerprints(g)
            for arm, dv in g["divergence"].items():
                if not arm.startswith("B"):
                    continue
                for e in dv:
                    key = ("spec", g["name"], fps[(e.get("setup"), e.get("lane"))], e.get("lane"), e["first_div"])
                    fds[key] = e["first_div"] if e["first_div"] is not None else e["compared"]
                    if e.get("gap_at_div") is not None:
                        gaps[key] = float(e["gap_at_div"])
                    if ex == NOISE_BAR and e.get("judged"):
                        fus[key] = e["first_unexcused"] if e["first_unexcused"] is not None else e["compared"]
                        fu_n[key] = (e["first_unexcused"], int(e["compared"]))
    for run in CALIBRATION_DP:
        for e in fx["decode_parity"][run]["batched_vs_solo"]:
            key = ("dp", e["lane"], e["first_diff"], e["gap"])
            fds[key] = e["first_diff"] if e["first_diff"] is not None else fx["decode_parity"][run]["n_new"]
            if e["gap"] is not None:
                gaps[key] = float(e["gap"])
    g = np.asarray(sorted(gaps.values()))
    fd = sorted(int(v) for v in fds.values())
    fd_spec = sorted(int(v) for k, v in fds.items() if k[0] == "spec")
    fd_spec2k = sorted(int(v) for k, v in fds.items() if k[0] == "spec" and k[1].startswith("2k"))
    fu = sorted(int(v) for v in fus.values())
    after = sorted((u, n) for u, n in fu_n.values() if u is not None)     # B's later token at >= the noise bar
    fu_ok = bool(fu) and not any(v < MIN_PREFIX for v in fu)
    return {
        "runs": {"spec_speed": list(CALIBRATION_SPEC), "decode_parity": list(CALIBRATION_DP),
                 "excluded": [PROD1]},
        "gap_at_divergence": {"n": int(g.size), "max": float(g.max()), "p50": float(np.quantile(g, 0.5)),
                              "p90": float(np.quantile(g, 0.9)), "n_zero": int((g == 0).sum()),
                              "n_ge_bar": int((g >= NOISE_BAR).sum()), "bar": NOISE_BAR,
                              "bar_over_max": float(NOISE_BAR / g.max())},
        "first_divergence": {"n": len(fd), "values": fd, "n_below_min_prefix": sum(v < MIN_PREFIX for v in fd),
                             "v1_p_fail_median_of_5": _p_median_below(fd, MIN_PREFIX),
                             "spec_only": {"n": len(fd_spec), "min": min(fd_spec),
                                           "n_below_min_prefix": sum(v < MIN_PREFIX for v in fd_spec),
                                           "v1_p_fail_median_of_5": _p_median_below(fd_spec, MIN_PREFIX)},
                             "spec_2k_only": {"n": len(fd_spec2k),
                                              "n_below_min_prefix": sum(v < MIN_PREFIX for v in fd_spec2k),
                                              "v1_p_fail_median_of_5": _p_median_below(fd_spec2k, MIN_PREFIX)}},
        "first_unexcused": {"n": len(fu), "values": fu, "min": min(fu) if fu else None,
                            "n_below_min_prefix": sum(v < MIN_PREFIX for v in fu),
                            "n_censored": sum(u is None for u, _ in fu_n.values()),
                            "stream_sets": "one (s6c and kctx record the same B streams)",
                            "v2_p_fail_median_of_5": _p_median_below(fu, MIN_PREFIX) if fu else None,
                            "v2_p_fail_median_of_5_upper95": _p_median_below_upper(len(fu)) if fu_ok else None},
        "gap_after_divergence": {"note": "B's own later tokens at a gap >= the noise bar (excuse_nat judges them too; "
                                         "the bar_over_max ratio above is about the gap AT the divergence only)",
                                 "n_judged": len(fu_n), "n_with_token_ge_bar": len(after),
                                 "positions": [u for u, _ in after], "covers": [round(u / n, 3) for u, n in after]},
    }


def prod1_info(fx: dict) -> dict:
    """INFORMATION ONLY: prod1 under its recorded rule (v1: the FAIL stands) and under v2."""
    s6 = _s6()
    r = fx["spec_speed"][PROD1]
    v1 = s6.rejudge_prefix(r)
    v2 = s6.rejudge_prefix(r, "median_first_unexcused_v2")
    gaps = {f"{g['name']}/{a}": [e.get("gap_at_div") for e in dv] for g in r["groups"]
            for a, dv in g["divergence"].items() if a.startswith("B")}
    return {"note": "information only: prod1 is judged by v1 (its recorded rule) and stays FAIL (DR#1)",
            "recorded_status": r["status"], "v1": {"fail": v1["fail"], "fail_reasons": v1["fail_reasons"]},
            "v2": {"fail": v2["fail"], "fail_reasons": v2["fail_reasons"],
                   "medians": {k: a["median"] for k, a in v2["arms"].items()}},
            "gap_at_divergence": gaps}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    fx = json.loads(Path(argv[0] if argv else FIXTURE).read_text(encoding="utf-8"))
    print(json.dumps({"calibration": calibrate(fx), "prod1_information_only": prod1_info(fx)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
