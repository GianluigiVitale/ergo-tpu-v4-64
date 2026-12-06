"""LC3 v3 O-vs-Q A/B judge (notes/lc3-handover.md (unpublished) "PRE-REGISTERED LC3 v3"; CPU only, no device).

    python3 scripts/tpu/lc3v3_eval.py --dir <dir> [--oracle <verdict.json>] [--rank-hits <file>]

<dir> holds per launch <id> = lc3v3-<o|q>-r<r>-<utc>: <id>.json (serve_smoke --token-ids), <id>.log (smoke log ending
in "EXIT <rc>"), <id>.flight.jsonl (the run dir's flight.jsonl). --oracle: the stdout JSON of
`l5_oracle.py verdict --arms lc3v3`. --rank-hits: per run and host the grep hits (lines naming the run's rank*.log)
for worker_error / "different launch id" / "Involuntary full rematerialization", each host followed by
"CHECKED <id> w<h> rc=<grep rc>" (0 hit, 1 clean; the last line per host counts).
Clauses: (a') every run: verdict PASS, exit 0, skipped == [], live_compiles_zero + health_after PASS, cross_request
empty in every *_equality, rank logs of all 8 hosts checked without a hit, and the held 30K lanes (not oracle-judged):
the long stall lane's token_ids == stall_ref/1's, and stall_ref/1 == lc3v3-o-r1's stall_ref/1 (every O and Q run);
(h)+(h') lc3_bar.evaluate PASS and (i) mid_prefill true + prefill_cancelled_total >= 1 on every Q run; (e) (f) (g) on
conc16 medians of 3 vs the fresh O arm; (d') oracle status, tied to <dir>: sources (labels + sha256 of the bytes) ==
the 6 JSONs, arms lc3v3, n_not_oracle_judged 12, l5_oracle_sha256 == this tree's l5_oracle.py, a 40-hex
launch_commit (else INVALID).
Outcome (first match): INVALID (inputs not the 6 rotated runs / files missing / oracle not of these runs / a rank log
unreadable, grep rc 2); VOID (an O run fails (a'), or the oracle FAILs with an O lane or O defect implicated or nothing
attributable, or a 1-token output in an O run); NO-GO (Q fails any clause, or the oracle FAILs on Q lanes / Q defects
only, or a 1-token output in a Q run only); INVALID (oracle INVALID: re-run per the rule); PENDING (oracle not given,
or a host's rank logs not checked / ssh rc 255); GO. Prints one JSON object; exit 0 GO, 1 NO-GO, 2 VOID,
3 INVALID / PENDING.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import statistics as S
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_lc3v3_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L5 = _load("l5_oracle")
BAR = _load("lc3_bar")
L5_SHA = hashlib.sha256((HERE / "l5_oracle.py").read_bytes()).hexdigest()


def _status(checks: dict, k: str):
    c = checks.get(k)
    return c.get("status") if isinstance(c, dict) else c


HOSTS = tuple(range(8))
CHECKED = re.compile(r"^CHECKED (\S+) w(\d+) rc=(\d+)\s*$")


def rank_log_facts(rid: str, text: str | None) -> tuple[list[str] | None, str]:
    """-> (hit lines of run `rid`, state): state "checked" (all 8 hosts, last rc 0 / 1), "pending" (a host missing
    or ssh rc 255: re-run the check), "unreadable" (grep rc 2 or other: rank logs missing, INVALID). text None ->
    (None, "pending")."""
    if text is None:
        return None, "pending"
    hits, rc = [], {}
    for ln in text.splitlines():
        m = CHECKED.match(ln)
        if m:
            if m[1] == rid:
                rc[int(m[2])] = int(m[3])
        elif rid in ln:
            hits.append(ln)
    hits += [f"w{h}: grep rc 0 (a match) without its hit line" for h in HOSTS if rc.get(h) == 0 and not hits]
    if any(rc.get(h) not in (0, 1, 255, None) for h in HOSTS):
        return hits, "unreadable"
    if any(rc.get(h) in (None, 255) for h in HOSTS):
        return hits, "pending"
    return hits, "checked"


def held_ids(smoke: dict) -> tuple[list | None, list | None, list[str]]:
    """The held (not oracle-judged) 30K lanes: (long stall lane ids, stall_ref/1 ids, problems). The long lane is
    metrics.stall.long_pos; both must carry the same non-empty prompt ids and non-empty generated ids."""
    sets = ((smoke.get("token_ids") or {}).get("sets")) or {}
    lp = (smoke.get("metrics") or {}).get("stall", {}).get("long_pos")
    lo = (sets.get("stall") or {}).get(str(lp)) or {}
    rf = (sets.get("stall_ref") or {}).get("1") or {}
    bad = []
    if not sets:
        bad.append("no token_ids (serve_smoke --token-ids): held 30K lanes unverifiable")
    elif not (isinstance(lo.get("prompt_token_ids"), list) and lo["prompt_token_ids"]
              and lo["prompt_token_ids"] == rf.get("prompt_token_ids")):
        bad.append(f"held lanes: stall/{lp} and stall_ref/1 lack the same non-empty prompt ids")
    a, b = lo.get("token_ids"), rf.get("token_ids")
    if sets and not (isinstance(a, list) and a and isinstance(b, list) and b):
        bad.append("held lanes: generated ids missing")
    return a, b, bad


def run_row(rid: str, smoke: dict, log_text: str, flight_lines, hits: list[str] | None,
            rank_state: str | None = None) -> dict:
    """Per-run clause facts: (a') items (incl. the in-run held-lane equality), (h)/(h') via lc3_bar.evaluate, (i),
    conc16 metrics. rank_state: rank_log_facts state (default: "checked" when hits is a list, else "pending")."""
    rank_state = rank_state or ("pending" if hits is None else "checked")
    checks = smoke.get("checks") or {}
    ex = re.findall(r"^EXIT (\d+)\s*$", log_text, re.M)
    cross = {k: (v.get("detail") or {}).get("cross_request") for k, v in checks.items()
             if k.endswith("_equality") and isinstance(v, dict)}
    a_fail = []
    if smoke.get("verdict") != "PASS":
        a_fail.append(f"verdict {smoke.get('verdict')!r}")
    if not ex or ex[-1] != "0":
        a_fail.append(f"smoke exit {ex[-1] if ex else None!r}")
    if smoke.get("skipped") != []:
        a_fail.append(f"skipped {smoke.get('skipped')!r}")
    for k in ("live_compiles_zero", "health_after", "stall_complete", "stall_equality", "stall_covered",
              "cancel_prefill_frees_lane"):
        if _status(checks, k) != "PASS":
            a_fail.append(f"{k} {_status(checks, k)!r}")
    if not cross:
        a_fail.append("no *_equality check")
    a_fail += [f"{k} cross_request {v!r}" for k, v in cross.items() if v not in ([], 0)]
    if hits:
        a_fail.append(f"rank-log hits: {hits[:3]}")
    long_ids, ref_ids, hbad = held_ids(smoke)
    a_fail += hbad
    if not hbad and long_ids != ref_ids:
        k = next((k for k, (x, y) in enumerate(zip(long_ids, ref_ids)) if x != y), min(len(long_ids), len(ref_ids)))
        a_fail.append(f"held 30K lane: stall token_ids != stall_ref/1 (first diff at token {k})")
    _, bar = BAR.evaluate(smoke, flight_lines)
    cp = (checks.get("cancel_prefill_frees_lane") or {}).get("detail") or {}
    m = smoke.get("metrics") or {}
    c16 = m.get("conc16") or {}
    i_ok = cp.get("mid_prefill") is True and (cp.get("prefill_cancelled_total") or 0) >= 1
    return {"run": rid, "arm": rid.split("-")[1].upper(), "a_fail": a_fail, "rank_log": rank_state,
            "stall_ref1_ids": ref_ids,
            "h": bar.get("verdict_h"), "h_robust": bar.get("verdict_robust"), "bar": bar.get("bar_s"),
            "bar_robust": bar.get("bar_robust_s"), "i": i_ok, "mid_prefill": cp.get("mid_prefill"),
            "prefill_cancelled_total": cp.get("prefill_cancelled_total"),
            "gap": c16.get("max_inter_token_gap_s"), "ttft_med": c16.get("ttft_s_median"), "agg": c16.get("agg_tok_s"),
            "stall_gap": (m.get("stall") or {}).get("max_inter_token_gap_s")}


def relative(rows: list[dict]) -> dict:
    """(e) (f) (g) of Q against the fresh O arm (medians of 3, conc16), exactly as LC3 v2."""
    oa = {k: [r[k] for r in rows if r["arm"] == "O"] for k in ("gap", "ttft_med", "agg")}
    qa = {k: [r[k] for r in rows if r["arm"] == "Q"] for k in ("gap", "ttft_med", "agg")}
    if any(v is None for d in (oa, qa) for xs in d.values() for v in xs):
        return {"e": False, "f": False, "g": False, "missing": True}
    f_bar = S.median(oa["ttft_med"]) + max(0.25, max(oa["ttft_med"]) - min(oa["ttft_med"]))
    g_ratio = S.median(qa["agg"]) / S.median(oa["agg"])
    return {"e": all(x < min(oa["gap"]) for x in qa["gap"]) and S.median(qa["gap"]) <= 0.5 * S.median(oa["gap"]),
            "f": S.median(qa["ttft_med"]) <= f_bar, "f_med_q": S.median(qa["ttft_med"]), "f_bar": round(f_bar, 4),
            "g": g_ratio >= 0.95, "g_ratio": round(g_ratio, 4), "O": oa, "Q": qa}


def one_token_arms(oracle: dict | None) -> dict:
    """(d') prep_invalid_reasons "1-token output" entries ("<run>/<set>/<i>: 1-token output ...") by arm."""
    out = {}
    for x in (oracle or {}).get("prep_invalid_reasons") or []:
        if "1-token output" in str(x):
            out.setdefault(L5._lc3v3_arm(str(x).split("/")[0]), []).append(str(x)[:120])
    return out


def oracle_problems(oracle: dict | None, srcs: dict[str, str]) -> list[str]:
    """(d') must be the verdict of THESE 6 runs: sources (label, sha256) == srcs, arms lc3v3, 12 held lanes, the
    l5_oracle.py of this tree, a 40-hex launch_commit. No oracle -> [] (PENDING)."""
    if oracle is None:
        return []
    bad = []
    got = {s.get("label"): s.get("sha256") for s in oracle.get("sources") or [] if isinstance(s, dict)}
    if got != srcs or len(oracle.get("sources") or []) != len(srcs):
        bad.append(f"(d') verdict sources {sorted(got)} / sha256 are not the 6 JSONs in --dir")
    if oracle.get("arms") != "lc3v3":
        bad.append(f"(d') verdict arms {oracle.get('arms')!r} != 'lc3v3'")
    if oracle.get("n_not_oracle_judged") != 12:
        bad.append(f"(d') n_not_oracle_judged {oracle.get('n_not_oracle_judged')!r} != 12")
    if oracle.get("l5_oracle_sha256") != L5_SHA:
        bad.append(f"(d') l5_oracle_sha256 {str(oracle.get('l5_oracle_sha256'))[:16]} != this tree's {L5_SHA[:16]}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(oracle.get("launch_commit"))):
        bad.append(f"(d') launch_commit {oracle.get('launch_commit')!r} is not a 40-hex sha")
    return bad


def decide(rows: list[dict], rel: dict, oracle: dict | None, problems: list[str]) -> tuple[str, list[str]]:
    why = []
    unread = [f"{r['run']}: a rank log unreadable (grep rc 2 / other): rank logs missing" for r in rows
              if r["rank_log"] == "unreadable"]
    if problems or unread:
        return "INVALID", problems + unread
    one = one_token_arms(oracle)
    o_bad = [f"{r['run']}: (a') {r['a_fail']}" for r in rows if r["arm"] == "O" and r["a_fail"]]
    o_bad += [f"(d') 1-token output in an O / unattributed run: {x}" for k in ("O", "?") for x in one.get(k, [])]
    ost = (oracle or {}).get("status")
    fa, da = set((oracle or {}).get("failing_arms") or []), set((oracle or {}).get("defect_arms") or [])
    if o_bad:
        return "VOID", o_bad
    if ost == "FAIL" and ("O" in fa or "O" in da or "?" in fa | da or not (fa | da)):
        return "VOID", [f"(d') FAIL implicates O or is unattributable: failing_arms {sorted(fa)}, defect_arms "
                        f"{sorted(da)}"]
    for r in rows:
        if r["arm"] != "Q":
            continue
        if r["a_fail"]:
            why.append(f"{r['run']}: (a') {r['a_fail']}")
        if r["h"] != "PASS" or r["h_robust"] != "PASS":
            why.append(f"{r['run']}: (h) {r['h']} (h') {r['h_robust']}")
        if not r["i"]:
            why.append(f"{r['run']}: (i) mid_prefill {r['mid_prefill']!r} cancelled {r['prefill_cancelled_total']!r}")
    why += [f"({k}) FAIL" for k in ("e", "f", "g") if not rel.get(k)]
    if ost == "FAIL":
        why.append(f"(d') FAIL on Q only: failing_arms {sorted(fa)}, defect_arms {sorted(da)}")
    why += [f"(d') 1-token output in a Q run (NO-GO pending diagnosis): {x}" for x in one.get("Q", [])]
    if why:
        return "NO-GO", why
    if ost == "INVALID":
        return "INVALID", ["(d') INVALID: re-run the oracle chain once (or the A/B if the cause is in the runs)"]
    pend = [] if ost == "PASS" else ["(d') oracle verdict not given"]
    pend += [f"{r['run']}: rank logs not checked on all 8 hosts (missing CHECKED line or ssh rc 255)"
             for r in rows if r["rank_log"] != "checked"]
    return ("PENDING", pend) if pend else ("GO", [])


def evaluate(d: Path, oracle: dict | None, rank_hits: str | None) -> tuple[str, dict]:
    ids = sorted(p.stem for p in d.glob("lc3v3-*.json"))
    srcs = {i: hashlib.sha256((d / f"{i}.json").read_bytes()).hexdigest() for i in ids}
    problems = L5.lc3v3_problems([{"label": i, "spec": False, "sha256": srcs[i]} for i in ids])
    problems += oracle_problems(oracle, srcs)
    rows = []
    for rid in ids:
        need = [d / f"{rid}.json", d / f"{rid}.log", d / f"{rid}.flight.jsonl"]
        if not all(p.exists() for p in need):
            problems.append(f"{rid}: missing {[p.name for p in need if not p.exists()]}")
            continue
        hits, state = rank_log_facts(rid, rank_hits)
        with open(need[2], encoding="utf-8") as fl:
            rows.append(run_row(rid, json.loads(need[0].read_text(encoding="utf-8")),
                                need[1].read_text(encoding="utf-8", errors="replace"), fl, hits, state))
    ref = next((r["stall_ref1_ids"] for r in rows if r["run"].startswith("lc3v3-o-r1-")), None)
    for r in rows:                      # held 30K lane, across runs: every stall_ref/1 == O r1's (solo path O == Q)
        ids_r = r.pop("stall_ref1_ids")
        if ref and ids_r and ids_r != ref:
            r["a_fail"].append("held 30K lane: stall_ref/1 token_ids != lc3v3-o-r1's stall_ref/1")
    rel = relative(rows) if not problems else {}
    outcome, why = decide(rows, rel, oracle, problems)
    return outcome, {"outcome": outcome, "why": why, "runs": rows, "relative": rel,
                     "lc3v3_eval_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "oracle": {k: (oracle or {}).get(k) for k in ("status", "failing_arms", "defect_arms", "arms",
                                                                    "n_not_oracle_judged", "l5_oracle_sha256",
                                                                    "launch_commit")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--oracle", default=None, help="stdout JSON of l5_oracle.py verdict --arms lc3v3")
    ap.add_argument("--rank-hits", default=None, help="rank-log grep hits + one CHECKED line per run and host")
    a = ap.parse_args(argv)
    oracle = json.loads(Path(a.oracle).read_text(encoding="utf-8")) if a.oracle else None
    hits = Path(a.rank_hits).read_text(encoding="utf-8") if a.rank_hits else None
    outcome, out = evaluate(Path(a.dir), oracle, hits)
    print(json.dumps(out, default=str))
    return {"GO": 0, "NO-GO": 1, "VOID": 2}.get(outcome, 3)


if __name__ == "__main__":
    sys.exit(main())
