"""Prefill M0 decisions from one measurement launch (pre-registered in notes/prefill-m0-handover.md (unpublished), judge plan item 1).

Inputs (any subset; a rule whose input is missing is reported "not evaluated", never guessed):
  --bench  gate-prefill_bench.rank0.json  (scripts/tpu/prefill_bench.py result; status must be PASS)
  --breakdown p0c.json                    (scripts/perf/xprof_breakdown.py --out, on xprof_manifest-prefill_bench.json)
  --coll   coll.json                      (scripts/perf/xprof_collectives.py --by-line --module-re _prefill_body --out)

Rules (fixed before data, DR#1; thresholds are constants here, not flags):
  R1 chunk split, on CALL time: t_call(Cp) = device slope(Cp) (bench `decision.points_ms`, starts[0] = 0 arms) +
     overhead_call (bench `decision.overhead_call_ms` = max(0, prod wall - prod pipelined slope), per call,
     Cp-independent). Fit t_call = a + b Cp by least squares AND the two-point line through Cp 256 / 1024: both
     a / t_call(1024) must be on the same side of 0.5, else not evaluated. a / t >= 0.5 -> packed_prefill (plan item
     5a); a / t < 0.5 and t_call(256) <= 0.25 s -> cp256_bucket (item 3); a / t < 0.5 and t_call(256) > 0.25 s ->
     none_preregistered (escalate). Not evaluated unless: bench status PASS (incl. the loop-vs-production slope bar),
     spec cps == [256, 512, 1024], starts[0] == 0, every bench bar == BENCH_BARS, bars_overridden empty.
  R2 collectives: (P4 + P6) / module ms per chunk (same trace) >= 0.15 on BOTH op ms (mean over cores, incl. waits)
     and wire ms -> collective_trim (item 4). Not evaluated unless the coll result's line_tags_sha equals the bench
     result's model_line_tags sha (same model source lines as the launch) and the bench has no profile_fail_reasons.
     P6 labelled by the xprof_collectives shape rule (track P6, pre-registered 2026-12-05: a metadata-free collective
     f32[Cp, 2, 8192]) counts only if P6 per step == MOE_LAYERS (63, one combine per MoE layer; P4 runs once per
     route pass, so its count is not the reference) and every P6 shape is f32[Cp, 2, 8192] with Cp the traced chunk
     of the bench's profile traces; else not evaluated. A shape-ruled R2 is a decision only if the bench's launch
     commit already carried the rule (bench model_line_tags.p6_shape_rule == coll p6_shape_rule); otherwise the rule
     was written after the trace was seen (pm0) and R2 is post_hoc: evaluated and reported (provisional_pick), but
     no pick. A class labelled by source line counts only if every trace compile tree (coll trace_root_line_tags:
     the persistent cache keeps the frames of the tree that compiled the executable) has that class on the same
     lines as the bench's model_line_tags; a missing tree map refuses a decision (post_hoc results only note it).
     The bar does not move.
  R3 MXFP4: breakdown per_step_ms["MXFP4"] / module_ms_per_step, mean over the prefill entries given, >= 0.25 -> kx2
     (item 5b). Not evaluated if the bench (when given) has profile_fail_reasons.
  python scripts/perf/prefill_m0_decide.py --bench B.json --breakdown p0c.json --coll coll.json [--out OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

A_FRAC_BAR = 0.5
T_MIN_CP_MAX_S = 0.25
COLL_SHARE_BAR = 0.15
MXFP4_SHARE_BAR = 0.25
CPS = [256, 512, 1024]
MOE_LAYERS = 63          # Ergo ModelConfig: 64 layers, 1 dense block (tests check it against ergo_tpu.config)
BENCH_BARS = {"max_aa_spread": 0.05, "max_rel_iqr": 0.10, "min_r2": 0.99, "max_loadavg": 20.0,
              "max_prod_spread": 0.05, "a_frac_bar": A_FRAC_BAR, "t_min_cp_max_s": T_MIN_CP_MAX_S}


def _lsq(xs, ys) -> tuple[float, float]:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def bench_ok(bench: dict | None) -> str | None:
    """None if the bench result may feed R1, else why not."""
    if bench is None:
        return "no bench result"
    if bench.get("status") != "PASS":
        return (f"bench status {bench.get('status')} (invalid_reasons {bench.get('invalid_reasons')}, fail_reasons "
                f"{bench.get('fail_reasons')})")
    sp = bench.get("spec") or {}
    if [int(c) for c in sp.get("cps") or []] != CPS or (sp.get("starts") or [None])[0] != 0:
        return f"bench spec cps {sp.get('cps')} starts {sp.get('starts')}: R1 is registered for cps {CPS}, starts[0] 0"
    bad = {k: sp.get(k) for k, v in BENCH_BARS.items() if sp.get(k) != v}
    if bad or bench.get("bars_overridden"):
        return f"bench bars differ from the pre-registered ones: {bad} / bars_overridden {bench.get('bars_overridden')}"
    return None


def rule_split(bench: dict | None) -> dict:
    why = bench_ok(bench)
    if why:
        return {"evaluated": False, "why": why}
    d = bench.get("decision") or {}
    pts = sorted((int(c), float(t)) for c, t in (d.get("points_ms") or {}).items() if t is not None)
    oh = d.get("overhead_call_ms")
    if [c for c, _ in pts] != CPS or oh is None:
        return {"evaluated": False, "why": f"points {pts} / overhead_call_ms {oh}: need all of {CPS} and the overhead"}
    call = [(c, t + float(oh)) for c, t in pts]
    a, b = _lsq([c for c, _ in call], [t for _, t in call])
    t_max, t_min = call[-1][1], call[0][1]
    b2 = (t_max - t_min) / (call[-1][0] - call[0][0])
    a2 = t_min - b2 * call[0][0]
    frac, frac2, t_min_s = a / t_max, a2 / t_max, t_min / 1e3
    out = {"evaluated": True, "a_over_t_max": frac, "a2_over_t_max": frac2, "t_cp_min_s": t_min_s,
           "overhead_call_ms": oh, "call_points_ms": {str(c): t for c, t in call}, "fit": {"a_ms": a, "b_ms": b},
           "device_points_ms": {str(c): t for c, t in pts}, "bench_pick": d.get("pick")}
    if (frac >= A_FRAC_BAR) != (frac2 >= A_FRAC_BAR):
        return dict(out, evaluated=False, pick=None,
                    why=f"least-squares a/t {frac:.3f} and two-point a/t {frac2:.3f} straddle {A_FRAC_BAR}")
    if frac >= A_FRAC_BAR:
        pick = "packed_prefill"
    elif t_min_s <= T_MIN_CP_MAX_S:
        pick = "cp256_bucket"
    else:
        pick = "none_preregistered"
    return dict(out, pick=pick, agree_with_bench=d.get("pick") == pick)


def _profile_bad(bench: dict | None) -> str | None:
    if bench is not None and bench.get("profile_fail_reasons"):
        return f"bench profile_fail_reasons {bench['profile_fail_reasons']}"
    return None


def rule_coll(coll: dict | None, bench: dict | None = None) -> dict:
    if coll is None:
        return {"evaluated": False, "why": "no collectives result"}
    if _profile_bad(bench):
        return {"evaluated": False, "why": _profile_bad(bench)}
    want = ((bench or {}).get("model_line_tags") or {}).get("sha")
    if want is None or coll.get("line_tags_sha") != want:
        return {"evaluated": False, "why": f"coll line_tags_sha {coll.get('line_tags_sha')} != bench model_line_tags "
                                           f"sha {want} (run xprof_collectives --by-line on the launch commit)"}
    cls = coll.get("classes") or {}
    mod = coll.get("module_ms_per_step")
    miss = [k for k in ("P4", "P6") if k not in cls]
    if miss or not mod:
        return {"evaluated": False, "why": f"classes {miss} missing (no source_stack in the trace?) or module ms {mod}"}
    how = coll.get("label_how") or {}
    p6_how = how.get("P6") or {}
    post_hoc = None
    if p6_how.get("shape_rule"):
        cps = sorted({int(t["cp"]) for t in ((bench or {}).get("profile") or {}).get("traces") or [] if t.get("cp")})
        shapes = cls["P6"].get("shapes") or {}
        bad = [s for s in shapes if len(cps) != 1 or not _p6_shape(s, cps[0])]
        n6 = cls["P6"].get("per_step")
        if bad or not shapes or n6 is None or abs(float(n6) - MOE_LAYERS) > 1e-6:
            return {"evaluated": False, "why": f"shape-ruled P6 fails its check: per_step {n6} vs MoE layers "
                                               f"{MOE_LAYERS}, shapes not f32[Cp={cps},2,8192] {bad}"}
        if ((bench or {}).get("model_line_tags") or {}).get("p6_shape_rule") != coll.get("p6_shape_rule"):
            post_hoc = ("the bench's launch commit did not carry the P6 shape rule: the rule was written after this "
                        "trace was seen, so R2 is informative only (DR#1); confirm on a fresh launch")
    stale = _compile_tree_check(coll, bench, [c for c in ("P4", "P6") if (how.get(c) or {}).get("line")])
    if stale and not post_hoc:
        return {"evaluated": False, "why": stale}
    op = cls["P4"]["op_ms_per_step"] + cls["P6"]["op_ms_per_step"]
    wire = cls["P4"].get("wire_ms_per_step")
    wire = None if wire is None or cls["P6"].get("wire_ms_per_step") is None else wire + cls["P6"]["wire_ms_per_step"]
    if wire is None:
        return {"evaluated": False, "why": "wire_ms_per_step missing for P4 / P6"}
    share_op, share_wire = op / mod, wire / mod
    fire = share_op >= COLL_SHARE_BAR and share_wire >= COLL_SHARE_BAR
    pick = "collective_trim" if fire else None
    out = {"evaluated": True, "p4_ms": cls["P4"]["op_ms_per_step"], "p6_ms": cls["P6"]["op_ms_per_step"],
           "module_ms": mod, "share": share_op, "share_op": share_op, "share_wire": share_wire,
           "p5_ms": (cls.get("P5") or {}).get("op_ms_per_step"), "fire": fire, "pick": pick,
           "p6_labelled_by": p6_how or None}
    if post_hoc:
        out.update(pick=None, post_hoc=True, provisional_pick=pick, why_post_hoc=post_hoc,
                   compile_tree_check=stale or "ok")
    return out


def _compile_tree_check(coll: dict, bench: dict | None, line_classes: list[str]) -> str | None:
    """None if every trace compile tree has each line-labelled class on the launch commit's lines, else why not."""
    if not line_classes:
        return None
    want = ((bench or {}).get("model_line_tags") or {}).get("tags") or {}
    roots = coll.get("trace_source_roots") or {}
    per_root = coll.get("trace_root_line_tags") or {}
    if not roots:
        return f"line-labelled {line_classes} but no trace_source_roots (compile tree unknown)"
    for r in roots:
        got = per_root.get(r)
        if got is None:
            return (f"compile tree {r}: no tag map (trace_root_line_tags; rerun xprof_collectives with "
                    f"--root-model-dir {r}=<its ergo_tpu/model>)")
        for c in line_classes:
            a, b = sorted(k for k, v in got.items() if v == c), sorted(k for k, v in want.items() if v == c)
            if a != b:
                return f"compile tree {r} has {c} at {a}, the launch commit at {b}: stale frames, lines do not match"
    return None


def _p6_shape(shape: str, cp: int | None = None) -> bool:
    """f32[Cp, 2, 8192] (= xprof_collectives.p6_shape; kept local so this script stays import-free); with `cp`, dim 0
    must be that traced chunk."""
    if not isinstance(shape, str) or not shape.startswith("f32["):
        return False
    dims = [d for d in shape[4:].rstrip("]").split(",") if d]
    return len(dims) == 3 and dims[1] == "2" and dims[2] == "8192" and (cp is None or dims[0] == str(cp))


def rule_mxfp4(bd: dict | None, bench: dict | None = None) -> dict:
    if bd is None:
        return {"evaluated": False, "why": "no breakdown result"}
    if _profile_bad(bench):
        return {"evaluated": False, "why": _profile_bad(bench)}
    es = [e for e in bd.get("entries") or [] if not e.get("error") and e.get("module_ms_per_step")]
    if not es:
        return {"evaluated": False, "why": "no usable breakdown entry"}
    shares = [e["per_step_ms"]["MXFP4"] / e["module_ms_per_step"] for e in es]
    share = sum(shares) / len(shares)
    return {"evaluated": True, "share": share, "per_entry": {e.get("arm"): s for e, s in zip(es, shares)},
            "fire": share >= MXFP4_SHARE_BAR, "pick": "kx2" if share >= MXFP4_SHARE_BAR else None}


def decide(bench=None, breakdown=None, coll=None) -> dict:
    r = {"R1_split": rule_split(bench), "R2_collectives": rule_coll(coll, bench),
         "R3_mxfp4": rule_mxfp4(breakdown, bench),
         "bars": {"a_frac": A_FRAC_BAR, "t_cp_min_s": T_MIN_CP_MAX_S, "coll_share": COLL_SHARE_BAR,
                  "mxfp4_share": MXFP4_SHARE_BAR}}
    r["picks"] = [x["pick"] for x in (r["R1_split"], r["R2_collectives"], r["R3_mxfp4"]) if x.get("pick")]
    r["provisional"] = [x["provisional_pick"] for x in (r["R1_split"], r["R2_collectives"], r["R3_mxfp4"])
                        if x.get("post_hoc") and x.get("provisional_pick")]
    return r


def _load(p: str | None):
    return None if p is None else json.loads(Path(p).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench")
    ap.add_argument("--breakdown")
    ap.add_argument("--coll")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = decide(_load(a.bench), _load(a.breakdown), _load(a.coll))
    for k in ("R1_split", "R2_collectives", "R3_mxfp4"):
        x = r[k]
        print(f"{k}: " + (f"pick={x.get('pick')} " + ", ".join(f"{n}={x[n]}" for n in
                                                               ("a_over_t_max", "t_cp_min_s", "share_op",
                                                                "share_wire", "share") if n in x)
                          if x["evaluated"] else f"not evaluated ({x['why']})"))
        if x.get("post_hoc"):
            print(f"  POST-HOC (no pick, provisional {x.get('provisional_pick')}): {x['why_post_hoc']}")
    print("picks:", r["picks"], "provisional (post-hoc, no decision):", r["provisional"])
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
