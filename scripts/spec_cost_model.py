"""S0 cost model (PLAN S0 / DP7, SPEC-DECODE §4): measured T(R) -> predicted spec tok/s per K -> K choice.

    speedup(K) = L(K) x T_step / (T(K+1) + T_draft(K)),   L(K) = E[accepted + 1] = (1 - a^(K+1)) / (1 - a)

T_step = T(1) (the interleaved R=1 slope), T(R) = in-program ms per decode step of the R-lane prefix proxy (measured
R; other R by a least-squares line over the measured R >= 2, labelled [E-interp]); T_draft(K) = --t-draft-ms +
K x --t-draft-per-k-ms (default 1.8 ms + 0 [E], SD §4). Acceptance a = 0.72 by default (DP7), also a grid.

DP7 flags: T(5)/T(1) <= 1.6 -> initial K = 4; > 2.0 -> K = 3 and pull shared-lane attention + fused kernel ahead;
busiest-row distinct experts D(5) < 5 -> try K 5-7 first. K per prompt (context) from the per-prompt ratios.

Input: gate-spec_verify_cost.rank0.json (verify_cost / routes) or gate-decode_bench.rank0.json (b=1 + R arms).
  python scripts/spec_cost_model.py --in scratch/gate-spec_verify_cost.rank0.json [--alpha 0.72] [--out OUT.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALPHA_GRID = (0.6, 0.72, 0.8, 0.9)


def accept_len(k: int, alpha: float) -> float:
    """E[accepted drafts + 1] for K drafts with i.i.d. per-token acceptance alpha."""
    if alpha >= 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def measured_T(res: dict) -> tuple[float, dict[int, float], dict[str, dict[int, float]], str]:
    """-> (T1 ms, {R: ms} mean over prompts, {prompt: {R: ratio}}, source) from a spec_verify_cost or decode_bench
    result (sealed gate JSON)."""
    vc = res.get("verify_cost")
    if vc:
        T = {int(R): v["T_R_ms_mean"] for R, v in vc["T"].items() if v.get("T_R_ms_mean") is not None}
        per: dict[str, dict[int, float]] = {}
        for R, v in vc["T"].items():
            for row in v.get("per_prompt", []):
                if row.get("ratio") is not None:
                    per.setdefault(f"p{row['prompt']}(n0={row['n0']})", {})[int(R)] = row["ratio"]
        t1 = vc.get("T_step_ms") or T.get(1)
        return float(t1), T, per, "spec_verify_cost"
    rows = res.get("table") or []
    t1 = [r["slope_ms"] for r in rows if r.get("b") == 1 and r["arm"].startswith("b1/") and r.get("slope_ms")]
    if not t1:
        raise ValueError("no T(1): the input has neither verify_cost nor a b1 arm")
    T = {1: sorted(t1)[len(t1) // 2]}
    for r in rows:
        if r["arm"].startswith("R") and r.get("slope_ms") is not None and r["arm"].endswith("/v0"):
            T[int(r["b"])] = r["slope_ms"]
    return float(T[1]), T, {}, "decode_bench"


def line_fit(T: dict[int, float]) -> tuple[float, float, float | None] | None:
    pts = sorted((R, t) for R, t in T.items() if R >= 2)
    if len(pts) < 2:
        return None
    n = len(pts)
    mx = sum(R for R, _ in pts) / n
    my = sum(t for _, t in pts) / n
    sxx = sum((R - mx) ** 2 for R, _ in pts)
    b = sum((R - mx) * (t - my) for R, t in pts) / sxx
    a = my - b * mx
    sst = sum((t - my) ** 2 for _, t in pts)
    r2 = None if n < 3 or sst <= 0 else 1 - sum((t - a - b * R) ** 2 for R, t in pts) / sst
    return a, b, r2


def T_of(R: int, T: dict[int, float], fit) -> tuple[float | None, str]:
    if R in T:
        return T[R], "M"
    if fit is None:
        return None, "none"
    return fit[0] + fit[1] * R, "E-interp" if min(T) <= R <= max(T) else "E-extrap"


def model(t1: float, T: dict[int, float], *, alpha: float, k_max: int, t_draft: float, t_draft_k: float) -> dict:
    fit = line_fit(T)
    rows = []
    for k in range(1, k_max + 1):
        tv, how = T_of(k + 1, T, fit)
        if tv is None:
            continue
        L = accept_len(k, alpha)
        td = t_draft + k * t_draft_k
        rnd = tv + td
        rows.append({"K": k, "R": k + 1, "T_R_ms": tv, "T_R_label": how, "T_R_over_T1": tv / t1, "L": L,
                     "round_ms": rnd, "tok_s": 1000.0 * L / rnd, "speedup": L * t1 / rnd})
    best = max(rows, key=lambda r: r["tok_s"]) if rows else None
    return {"alpha": alpha, "rows": rows, "best_K": best["K"] if best else None,
            "best": best, "fit": None if fit is None else {"a_ms": fit[0], "b_ms_per_row": fit[1], "r2": fit[2]}}


def dp7(t1: float, T: dict[int, float], fit, res: dict) -> dict:
    t5, how5 = T_of(5, T, fit)
    r5 = None if t5 is None else t5 / t1
    flags = []
    if r5 is not None and r5 <= 1.6:
        flags.append("T(5)/T(1) <= 1.6: initial K = 4")
    if r5 is not None and r5 > 2.0:
        flags.append("T(5)/T(1) > 2.0: K = 3; pull shared-lane attention + P3(c) fused kernel ahead")
    d5 = (((res.get("routes") or {}).get("D") or {}).get("5") or {}).get("mean_over_layers")
    d5_row = None if not d5 else d5["row_distinct"]["mean"]
    if d5_row is not None and d5_row < 5:
        flags.append(f"busiest-row D(5) mean {d5_row:.2f} < 5: try K 5-7 first")
    return {"T5_over_T1": r5, "T5_label": how5, "D5_row_distinct_mean": d5_row, "flags": flags}


def run(res: dict, *, alpha: float = 0.72, k_max: int = 8, t_draft: float = 1.8, t_draft_k: float = 0.0) -> dict:
    t1, T, per, src = measured_T(res)
    main = model(t1, T, alpha=alpha, k_max=k_max, t_draft=t_draft, t_draft_k=t_draft_k)
    grid = {str(a): model(t1, T, alpha=a, k_max=k_max, t_draft=t_draft, t_draft_k=t_draft_k)["best_K"]
            for a in ALPHA_GRID}
    per_prompt = {}
    for name, ratios in per.items():
        Tp = {R: r * t1 for R, r in ratios.items()}
        per_prompt[name] = model(t1, Tp, alpha=alpha, k_max=k_max, t_draft=t_draft, t_draft_k=t_draft_k)["best_K"]
    fit = line_fit(T)
    return {"source": src, "status_of_input": res.get("status"), "T_step_ms": t1, "T_ms": {str(k): v for k, v in
            sorted(T.items())}, "baseline_tok_s": 1000.0 / t1, "t_draft_ms": t_draft, "t_draft_per_k_ms": t_draft_k,
            "model": main, "best_K_by_alpha": grid, "best_K_by_prompt": per_prompt, "dp7": dp7(t1, T, fit, res),
            "routes_D": {R: v.get("mean_over_layers") for R, v in ((res.get("routes") or {}).get("D") or {}).items()},
            "label": "[E] prediction from [M] T(R) (+ [E] T_draft, alpha)"}


def markdown(out: dict) -> str:
    m = out["model"]
    lines = [f"T_step {out['T_step_ms']:.3f} ms ({out['baseline_tok_s']:.1f} tok/s b=1), alpha {m['alpha']}, "
             f"T_draft {out['t_draft_ms']} ms + {out['t_draft_per_k_ms']} ms/K  [{out['source']}, input status "
             f"{out['status_of_input']}]", "",
             "| K | R | T(R) ms | label | T(R)/T1 | L | tok/s | speedup |", "|---|---|---|---|---|---|---|---|"]
    for r in m["rows"]:
        lines.append(f"| {r['K']} | {r['R']} | {r['T_R_ms']:.3f} | {r['T_R_label']} | {r['T_R_over_T1']:.2f} | "
                     f"{r['L']:.2f} | {r['tok_s']:.1f} | {r['speedup']:.2f}x |")
    lines += ["", f"best K = {m['best_K']} (alpha grid: {out['best_K_by_alpha']}; per prompt: "
              f"{out['best_K_by_prompt']})", f"DP7: {out['dp7']}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", required=True, help="gate-spec_verify_cost / gate-decode_bench JSON")
    ap.add_argument("--alpha", type=float, default=0.72)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--t-draft-ms", type=float, default=1.8)
    ap.add_argument("--t-draft-per-k-ms", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-non-pass", action="store_true",
                    help="model a FAIL / INVALID / unsealed input anyway (output stamped [non-PASS input])")
    a = ap.parse_args(argv)
    res = json.loads(Path(a.inp).read_text(encoding="utf-8"))
    non_pass = res.get("status") != "PASS"
    if non_pass:
        why = f"input status {res.get('status')} ({res.get('fail_reasons') or res.get('invalid_reasons')})"
        if not a.allow_non_pass:
            print(f"ERROR: {why}: numbers are not evidence (--allow-non-pass to model them anyway)", file=sys.stderr)
            return 2
        print(f"WARNING: {why}: numbers are not evidence", file=sys.stderr)
    out = run(res, alpha=a.alpha, k_max=a.k_max, t_draft=a.t_draft_ms, t_draft_k=a.t_draft_per_k_ms)
    if non_pass:
        out["stamp"] = f"[non-PASS input: status {res.get('status')}]"
        print(out["stamp"])
    print(markdown(out))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
