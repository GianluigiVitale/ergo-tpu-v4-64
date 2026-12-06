"""Turn the measured collective counts of a run into a `spec.collective_table` override (SPEC-DECODE §3; S2 open
issue 2: if XLA:TPU merges or splits collectives, the compile-time census fails closed).

Sources, in order: the spec_wiring gate result (`census.suggested_collective_table`, written when the launch used
`compile_census_skip: ["collectives"]`), else the receipt's program entries (`collectives` of spec_decode_b1_k<K> and
decode_b1, also recorded on a census failure by runtime/compile.py).

  python scripts/spec_census_table.py --run /dev/shm/ergo/runs/<run_id>
prints {"collective_table": {"spec_round": {...}, "decode_spec": {...}}} to merge into --spec-json, and the diff vs
the table the run expected. Update the SPEC-DECODE §3 table in the same commit as the override (GATES v2.2 §9 G-S0).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _by_kind(summary: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, v in summary.items():
        kind = key.split("/", 1)[0]
        out[kind] = out.get(kind, 0) + int(v["count"] if isinstance(v, dict) else v)
    return out


def from_run(run: Path) -> dict:
    gate = sorted(run.glob("gate-spec_wiring.rank0.json")) + sorted(run.glob("gate-spec_wiring.rank*.json"))
    for g in gate:
        c = (json.loads(g.read_text(encoding="utf-8")).get("census") or {})
        if c.get("suggested_collective_table"):
            return {"source": str(g), "table": c["suggested_collective_table"], "expected": c.get("table")}
    rec = sorted(run.glob("receipt.rank0.json")) + sorted(run.glob("receipt.rank*.json"))
    for r in rec:
        d = json.loads(r.read_text(encoding="utf-8"))
        progs = d.get("programs") or {}
        t = {}
        for name, info in progs.items():
            if re.fullmatch(r"spec_decode_b1_k\d+", name) and info.get("collectives"):
                t["spec_round"] = _by_kind(info["collectives"])
            elif name == "decode_b1" and info.get("collectives"):
                t["decode_spec"] = _by_kind(info["collectives"])
        if t:
            return {"source": str(r), "table": t, "expected": (d.get("spec") or {}).get("collective_table")}
    raise SystemExit(f"no census in {run} (gate-spec_wiring.rank*.json or receipt.rank*.json)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path)
    a = ap.parse_args(argv)
    got = from_run(a.run)
    exp = got.get("expected") or {}
    diff = {p: {k: [exp.get(p, {}).get(k), n] for k, n in c.items() if exp.get(p, {}).get(k) != n}
            for p, c in got["table"].items()}
    print(json.dumps({"collective_table": got["table"]}))
    print(json.dumps({"source": got["source"], "diff_expected_vs_measured": diff}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
