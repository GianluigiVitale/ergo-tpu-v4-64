"""Load-time breakdown across ranks from the worker `rank<r>.jsonl` files (audit 2026-12-03 item #6, PLAN LD1).

Per rank: sums of the per-group stages the loader logs (`load_group` rows: read_wait_s, read_span_s, convert_s,
device_put_s, repack_s) and the `load_report` / `phase=load` wall. Across ranks:
  - critical rank  = the rank with the largest read_wait_s (the host whose GCS reads gate the load);
  - lockstep test  = per group, the spread of the `load_group` timestamps over ranks. Groups finishing within a
                     fraction of a second on every host while one host waits on reads means the device stage is
                     synchronised across hosts (every global-mesh dispatch / checksum fetch), so the other hosts'
                     device_put_s is mostly waiting for the critical host, not host->device copy;
  - intrinsic device stage = device_put_s of the critical rank (it never waits on anyone else in that stage);
  - critical_read_GBps     = critical rank bytes / wall. A definition, not an independent read-rate measurement;
  - aggregate_read_GBps    = bytes of all ranks / max wall: what the 8 hosts drew from GCS together. Lock-step
                             caps it, so it is a lower bound on what the reader + GCS path can deliver.
`read_span_s` runs from a group's read issue until the loop collects it, so it includes queueing behind the
previous groups and lock-step time: it is not a read duration. The logs carry no per-group read duration.

Read-only, CPU only. Inputs: rank*.jsonl files or directories containing them (e.g. a `gcloud storage cp` of
ergo-tpu/runs/<run>/rank<r>/rank<r>.jsonl, or /dev/shm/ergo/runs/<run>/ on each host).

  python scripts/perf/load_breakdown.py <rank*.jsonl | dir>... [--out results/perf/load.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

STAGES = ("read_wait_s", "read_span_s", "convert_s", "device_put_s", "repack_s", "check_s")   # check_s: local_checks


def read_rank(path: Path) -> dict:
    groups, report, load_phase, rank, run_id = [], None, None, None, None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev = d.get("event")
        rank = d.get("rank", rank)
        run_id = d.get("run_id", run_id)
        if ev == "load_group":
            groups.append(d)
        elif ev == "load_report":
            report = d
        elif ev == "phase" and d.get("phase") == "load":
            load_phase = d.get("seconds")
    return {"rank": rank, "run_id": run_id, "groups": groups, "report": report, "load_phase_s": load_phase,
            "path": str(path)}


def summarize(ranks: list[dict]) -> dict:
    ranks = [r for r in ranks if r["groups"]]
    if not ranks:
        return {"error": "no load_group rows"}
    rows = {}
    for r in ranks:
        s = {k: sum(float(g.get(k, 0.0) or 0.0) for g in r["groups"]) for k in STAGES}
        s["bytes"] = sum(int(g.get("bytes", 0) or 0) for g in r["groups"])
        s["n_groups"] = len(r["groups"])
        s["from_cache"] = sum(1 for g in r["groups"] if g.get("from_cache"))
        rep = r["report"] or {}
        s["wall_s"] = rep.get("wall_s", r["load_phase_s"])
        s["verify"] = (rep.get("knobs") or {}).get("verify")
        s["unaccounted_s"] = (s["wall_s"] - s["read_wait_s"] - s["convert_s"] - s["device_put_s"] - s["repack_s"]
                              - s["check_s"]) \
            if s["wall_s"] is not None else None
        rows[r["rank"]] = s
    crit = max(rows, key=lambda k: rows[k]["read_wait_s"])
    others = [k for k in rows if k != crit]
    # per-group timestamp spread over ranks (lockstep evidence) and per-group critical rank
    by_group: dict[int, dict[int, dict]] = {}
    for r in ranks:
        for g in r["groups"]:
            by_group.setdefault(g["group"], {})[r["rank"]] = g
    spreads, crit_count = [], {}
    for _g, per in sorted(by_group.items()):
        ts = [float(x["ts"]) for x in per.values() if "ts" in x]
        if len(ts) > 1:
            spreads.append(max(ts) - min(ts))
        worst = max(per, key=lambda k: float(per[k].get("read_wait_s", 0.0)))
        crit_count[worst] = crit_count.get(worst, 0) + 1
    c = rows[crit]
    dev_wait = {k: rows[k]["device_put_s"] - c["device_put_s"] for k in others}
    walls = [s["wall_s"] for s in rows.values() if s["wall_s"]]
    out = {
        "run_id": ranks[0]["run_id"], "n_ranks": len(rows), "per_rank": rows,
        "critical_rank": crit,
        "critical_read_GBps": (c["bytes"] / 1e9 / c["wall_s"]) if c["wall_s"] else None,
        "aggregate_read_GBps": (sum(s["bytes"] for s in rows.values()) / 1e9 / max(walls)) if walls else None,
        "critical_stages_s": {k: c[k] for k in ("read_wait_s", "convert_s", "device_put_s", "repack_s")},
        "intrinsic_device_put_s": c["device_put_s"],
        "intrinsic_convert_s": statistics.median(rows[k]["convert_s"] for k in rows),
        "lockstep_device_wait_s": {"median_other_ranks": statistics.median(dev_wait.values()) if dev_wait else None,
                                   "per_rank": dev_wait},
        "group_ts_spread_s": {"median": statistics.median(spreads) if spreads else None,
                              "p90": sorted(spreads)[int(0.9 * (len(spreads) - 1))] if spreads else None,
                              "max": max(spreads) if spreads else None},
        "groups_where_rank_has_max_read_wait": crit_count,
    }
    return out


def _inputs(paths: list[str]) -> list[Path]:
    out = []
    for s in paths:
        p = Path(s)
        out.extend(sorted(p.rglob("rank*.jsonl")) if p.is_dir() else [p])
    return out


def _f(v, spec: str, width: int = 0) -> str:
    """Format a number or show '-' (partial logs: no load_report / phase=load row, a single rank)."""
    return format(v, spec) if isinstance(v, (int, float)) else "-".rjust(width)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = summarize([read_rank(p) for p in _inputs(a.inputs)])
    if res.get("error"):
        print("ERROR", res["error"])
        return 1
    print(f"run {res['run_id']}: {res['n_ranks']} ranks")
    print("rank   wall  read_wait  read_span  convert  device_put  repack  unaccounted  GB")
    for k, s in sorted(res["per_rank"].items()):
        print(f"{k:>4} {_f(s['wall_s'], '6.0f', 6)} {s['read_wait_s']:10.1f} {s['read_span_s']:10.1f} "
              f"{s['convert_s']:8.1f} {s['device_put_s']:11.1f} {s['repack_s']:7.1f} "
              f"{_f(s['unaccounted_s'], '12.1f', 12)} {s['bytes'] / 1e9:5.1f}")
    sp = res["group_ts_spread_s"]
    print(f"critical rank {res['critical_rank']} (bytes/wall {_f(res['critical_read_GBps'], '.3f')} GB/s; all ranks "
          f"{_f(res['aggregate_read_GBps'], '.3f')} GB/s); intrinsic device_put "
          f"{res['intrinsic_device_put_s']:.0f} s, convert {res['intrinsic_convert_s']:.0f} s; other ranks wait "
          f"{_f(res['lockstep_device_wait_s']['median_other_ranks'], '.0f')} s in device_put; group ts spread median "
          f"{_f(sp['median'], '.2f')} s p90 {_f(sp['p90'], '.2f')} s max {_f(sp['max'], '.2f')} s; max-read-wait "
          f"groups per rank {res['groups_where_rank_has_max_read_wait']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
