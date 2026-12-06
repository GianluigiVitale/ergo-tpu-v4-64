"""Track LC3: the absolute PLAN LC3 stall bar of one serve_smoke run (CPU, no device).

    python3 scripts/tpu/lc3_bar.py --smoke <id>.json --flight flight.jsonl [--margin-s 0.25]

PLAN LC3 pass: max inter-token gap of running lanes <= one prefill chunk + one decode call. Measured here, all from
the SAME run (pre-registered in notes/lc3-handover.md (unpublished), rule (h)):
  chunk_s = metrics.stall.chunk_s_est of the smoke JSON (the long prompt's SOLO TTFT / its chunk count: an upper
            bound on one prefill chunk, HTTP included);
  call_s  = the largest `call_ms` of the flight records (decode / spec_decode) with `chunks == 0` (no prefill chunk
            dispatched in that step, so call_ms is the call alone);
  bar_s   = chunk_s + call_s + margin_s (client-side jitter allowance, fixed in advance: 0.25 s).
PASS iff metrics.stall.max_inter_token_gap_s <= bar_s AND metrics.conc16.max_inter_token_gap_s <= bar_s.
Prints one JSON object; exit 0 PASS, 1 FAIL, 2 missing input (fail closed: no stall set, no chunks==0 record).

Amendment (h') 2026-12-05, written after the first O-arm run and BEFORE any L / LS data was read: call_s above is
self-referential. A host-side stall during a pipelined call (the old scheduler prefilling a 30K prompt while a decode
call is in flight) inflates that call's call_ms, so the stall raises its own bar (O r1: call_s 20.84 s for a 16-step
b1 call whose honest cost is ~0.3 s; stall gap 20.84 s "passed"). (h') adds a stricter, stall-proof bar:
  call_s_robust = max n_steps over the same records x median(call_ms / n_steps) over the same records;
  bar_robust_s  = chunk_s + call_s_robust + margin_s.
PASS now requires BOTH bars (h) and (h'): verdict = (h) AND (h'). Stricter only; (h) alone is reported as verdict_h.
"""
from __future__ import annotations

import statistics

import argparse
import json
import sys


def call_s(flight_lines) -> tuple[float | None, int]:
    """(largest call_ms / 1e3 over decode / spec_decode records with chunks == 0, number of such records)."""
    best, n = None, 0
    for line in flight_lines:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("op") not in ("decode", "spec_decode") or r.get("chunks") != 0 or r.get("call_ms") is None:
            continue
        n += 1
        v = float(r["call_ms"]) / 1e3
        best = v if best is None else max(best, v)
    return best, n


def call_s_robust(flight_lines) -> float | None:
    """(h'): max n_steps x median per-step call_ms over decode / spec_decode records with chunks == 0 (seconds)."""
    per, steps = [], []
    for line in flight_lines:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("op") not in ("decode", "spec_decode") or r.get("chunks") != 0 or r.get("call_ms") is None:
            continue
        n = int(r.get("n_steps") or 0)
        if n <= 0:
            continue
        per.append(float(r["call_ms"]) / n)
        steps.append(n)
    if not per:
        return None
    return max(steps) * statistics.median(per) / 1e3


def evaluate(smoke: dict, flight_lines, margin_s: float = 0.25) -> tuple[int, dict]:
    m = smoke.get("metrics") or {}
    st, c16 = m.get("stall") or {}, m.get("conc16") or {}
    chunk = st.get("chunk_s_est")
    flight_lines = list(flight_lines)
    call, n_calls = call_s(flight_lines)
    robust = call_s_robust(flight_lines)
    gaps = {"stall": st.get("max_inter_token_gap_s"), "conc16": c16.get("max_inter_token_gap_s")}
    out = {"chunk_s": chunk, "call_s": call, "n_call_records": n_calls, "margin_s": margin_s, "gaps_s": gaps,
           "long_chunks": st.get("long_chunks"), "covered": st.get("covered")}
    missing = [k for k, v in (("chunk_s", chunk), ("call_s", call), ("stall_gap", gaps["stall"]),
                              ("conc16_gap", gaps["conc16"]), ("call_s_robust", robust)) if v is None]
    if missing:
        out.update(verdict="MISSING", missing=missing)
        return 2, out
    bar = chunk + call + margin_s
    bar_r = chunk + robust + margin_s
    ok_h = all(g <= bar for g in gaps.values())
    ok_r = all(g <= bar_r for g in gaps.values())
    ok = ok_h and ok_r
    out.update(bar_s=round(bar, 4), verdict_h="PASS" if ok_h else "FAIL",
               call_s_robust=round(robust, 4), bar_robust_s=round(bar_r, 4),
               verdict_robust="PASS" if ok_r else "FAIL", verdict="PASS" if ok else "FAIL",
               over_s={k: round(g - bar, 4) for k, g in gaps.items() if g > bar},
               over_robust_s={k: round(g - bar_r, 4) for k, g in gaps.items() if g > bar_r})
    return (0 if ok else 1), out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--flight", required=True)
    ap.add_argument("--margin-s", type=float, default=0.25)
    a = ap.parse_args(argv)
    with open(a.smoke, encoding="utf-8") as f:
        smoke = json.load(f)
    with open(a.flight, encoding="utf-8") as f:
        rc, out = evaluate(smoke, f, a.margin_s)
    print(json.dumps(out))
    return rc


if __name__ == "__main__":
    sys.exit(main())
