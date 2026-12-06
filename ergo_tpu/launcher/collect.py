"""`ergo collect` (PLAN §2 R) and `ergo shm-clean` (PLAN §2 R0). Stdlib only, imports no JAX.

collect: per-file `gcloud storage cp gs://.../ergo-tpu/runs/<id>/rank<r>/<file> results/<date>-<rung>/rank<r>/`
(never a recursive copy or listing, never a write to GCS) of the 8 receipts, the gate JSON of every rank (+ rank 0's
ladder step JSONs), the per-rank xprof manifests (optional: legacy `xprof_manifest.json` and
`xprof_manifest-<gate>.json` of decode_bench / spec_verify_cost), for gate:router_stats (or a ladder step of it) rank
0's `router_idx.npz` + `router_summary.json` (optional; mesh_sim input), for gate:route_stats rank 0's
`route_stats.npz` + `route_stats.json` (optional; make_placement input), for gate:mxfp8_probe rank 0's
`mxfp8_probe.npz` + the `mxfp8_probe_hlo/<file>` dumps its gate JSON names (optional), and for gate:load_check,
optionally every
`load_report.rank<r>.<i>.json`. Then it diffs env_fingerprint / commit / contract sha across the ranks and writes
`summary.json` + `summary.md` (run id, commit, contract / prompt sha, load s min/max, compile s + cache hits, HBM min
free, verdict, labels). It never writes notes/r1-tpu-results.md (the operator merges).

shm-clean (R0 hygiene, our dirs only): per host a read-only inventory of `/dev/shm/ergo/{src,runs,tpu_logs}` (+ `du`
of every top-level entry), a plan on the controller, and with `--execute` a delete whose remote half re-validates
every path (under the root, one name level, never `current`, never a live run) before removing it. Kept: the newest
`keep_runs` runs, live runs (pid record alive or tmux session `ergo-<id>`), the `--keep` names, the `current` src,
the src of every kept run and the newest `keep_src` src dirs. An old run dir is removed only after a verified upload
(its rank<r>.jsonl has an `artifacts_upload` event with `uploaded: true`); `tpu_logs` entries older than the oldest
kept run are removed. jax-cache-* is never touched here (CC0's cache-prepare keeps the 2 newest keys).
"""
from __future__ import annotations

import json
import re
import shlex
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ergo_tpu.launcher.hosts import run_all
from ergo_tpu.launcher.launch import ARTIFACTS_PREFIX, ROOT

_NAME = re.compile(r"[A-Za-z0-9_.\-]+")
PER_RANK_ENV = {"ERGO_PROCESS_ID"}          # env_fingerprint keys expected to differ between ranks
COLLECT_TIMEOUT_S = 180.0


class CollectError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ gcloud copy
def default_runner(argv: list[str], timeout: float = COLLECT_TIMEOUT_S) -> tuple[int, str, str]:
    """Run `gcloud <argv>` locally (no shell)."""
    import subprocess

    from ergo_tpu.launcher.hosts import gcloud_argv
    p = subprocess.run([*gcloud_argv(), *argv], capture_output=True, timeout=timeout)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def cp_argv(src: str, dst: Path, *, prefix: str = ARTIFACTS_PREFIX) -> list[str]:
    """`storage cp <one object> <local file>` with the bucket guard: the source is one object under `prefix` (no
    wildcard, no `..`, no trailing `/`), the destination is a local path."""
    if not src.startswith(prefix) or ".." in src or src.endswith("/") or any(c in src for c in "*?[]"):
        raise CollectError(f"refused source {src!r}: one object under {prefix} only")
    if str(dst).startswith("gs://"):
        raise CollectError(f"refused destination {dst}: collect never writes to GCS")
    return ["storage", "cp", src, str(dst)]


def _fetch(src: str, dst: Path, runner, prefix: str) -> tuple[bool, str]:
    argv = cp_argv(src, dst, prefix=prefix)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        rc, _, err = runner(argv)
    except Exception as e:  # noqa: BLE001  (timeout / no gcloud: recorded as missing)
        return False, repr(e)[:300]
    if rc != 0 or not dst.is_file():
        return False, (err or f"exit {rc}").strip()[-300:]
    return True, ""


def _read_json(p: Path) -> dict | None:
    try:
        v = json.loads(p.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def _gate_name(receipt: dict | None) -> str | None:
    if not receipt:
        return None
    mode = receipt.get("mode") or (receipt.get("run") or {}).get("mode") or ""
    return mode.split(":", 1)[1] if isinstance(mode, str) and mode.startswith("gate:") else None


PROFILING_GATES = ("decode_bench", "spec_verify_cost", "spec_speed", "prefill_bench")   # write <run_dir>/xprof_manifest-<gate>.json
ROUTER_FILES = ("router_idx.npz", "router_summary.json")   # gate:router_stats, rank 0 (PLAN PX2 -> P2 mesh_sim)
ROUTE_FILES = ("route_stats.npz", "route_stats.json")      # gate:route_stats, rank 0 (expert-balance -> make_placement)
PROBE_NPZ, PROBE_HLO_DIR = "mxfp8_probe.npz", "mxfp8_probe_hlo"   # gate:mxfp8_probe, rank 0 (track mxfp8-rs1)


def probe_files(gate_res: dict | None) -> list[str]:
    """rank-0 files of a gate:mxfp8_probe result: the npz + the HLO dumps its `hlo` entries name (basename only)."""
    hl = ((gate_res or {}).get("hlo") or {}).values()
    names = sorted({str(h["path"]).replace("\\", "/").rsplit("/", 1)[-1] for h in hl
                    if isinstance(h, dict) and h.get("path")})
    return [PROBE_NPZ] + [f"{PROBE_HLO_DIR}/{n}" for n in names if _NAME.fullmatch(n)]


def collect(run_id: str, rung: str, *, out_root: Path = Path("results"), date: str | None = None,
            prefix: str | None = None, xprof: bool = True, load_reports: bool = False, runner=None,
            num_processes: int | None = None, max_workers: int = 8) -> dict:
    """Copy one run's artifacts to `<out_root>/<date>-<rung>/` and write summary.json / summary.md."""
    if not _NAME.fullmatch(run_id or "") or not _NAME.fullmatch(rung or ""):
        raise CollectError(f"bad run id {run_id!r} or rung {rung!r}")
    prefix = prefix or ARTIFACTS_PREFIX
    if not prefix.endswith("/"):
        prefix += "/"
    if not prefix.startswith(ARTIFACTS_PREFIX):
        raise CollectError(f"prefix {prefix!r} outside {ARTIFACTS_PREFIX}")
    runner = runner or default_runner
    date = date or time.strftime("%Y-%m-%d", time.gmtime())
    dest = Path(out_root) / f"{date}-{rung}"
    old = _read_json(dest / "summary.json")
    if old is not None and old.get("run_id") != run_id:
        raise CollectError(f"{dest} already holds run {old.get('run_id')}; pick another --rung")
    base = f"{prefix}{run_id}/"
    copied: list[str] = []
    missing: list[dict] = []
    optional_missing: list[str] = []

    def get(rank: int, name: str, required: bool = True) -> Path | None:
        rel = f"rank{rank}/{name}"
        ok, why = _fetch(base + rel, dest / f"rank{rank}" / name, runner, prefix)
        if ok:
            copied.append(rel)
            return dest / f"rank{rank}" / name
        (missing.append({"file": rel, "error": why}) if required else optional_missing.append(rel))
        return None

    def many(items):
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            return list(ex.map(lambda a: get(*a), items))

    receipts: dict[int, dict] = {}
    p0 = get(0, "receipt.rank0.json")
    r0 = _read_json(p0) if p0 else None
    if r0 is not None:
        receipts[0] = r0
    run = (r0 or {}).get("run") or {}
    n = int(num_processes or run.get("num_processes") or 8)
    for r, p in zip(range(1, n), many([(r, f"receipt.rank{r}.json") for r in range(1, n)])):
        d = _read_json(p) if p else None
        if d is not None:
            receipts[r] = d
            run = run or d.get("run") or {}
    gate = _gate_name(r0) or next((g for g in map(_gate_name, receipts.values()) if g), None)
    gates: dict[tuple[str, int], dict] = {}
    steps: list[str] = []
    if gate:
        for r, p in zip(range(n), many([(r, f"gate-{gate}.rank{r}.json", r == 0) for r in range(n)])):
            if p and _read_json(p) is not None:
                gates[(gate, r)] = _read_json(p)
        steps = [s for s in ((run.get("gate") or {}).get("steps") or []) if isinstance(s, str) and _NAME.fullmatch(s)]
        for s, p in zip(steps, many([(0, f"gate-{s}.rank0.json", False) for s in steps])):
            if p and _read_json(p) is not None:
                gates[(s, 0)] = _read_json(p)
        if gate == "load_check" and load_reports:
            k = max(1, len((run.get("gate") or {}).get("sweep") or []))
            many([(r, f"load_report.rank{r}.{i}.json", False) for r in range(n) for i in range(k)])
    names = {gate} | set(steps) if gate else set()
    if "router_stats" in names:
        many([(0, ROUTER_FILES[0], False), (0, ROUTER_FILES[1], False)])
    if "route_stats" in names:
        many([(0, ROUTE_FILES[0], False), (0, ROUTE_FILES[1], False)])
    if "mxfp8_probe" in names:
        many([(0, f, False) for f in probe_files(gates.get(("mxfp8_probe", 0)))])
    if xprof:
        mans = ["xprof_manifest.json"] + [f"xprof_manifest-{g}.json" for g in PROFILING_GATES if g in names]
        many([(r, m, False) for r in range(n) for m in mans])
    summ = summarize(run_id, rung, date, receipts, gates, gate=gate, num_processes=n,
                     missing=missing, optional_missing=optional_missing)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    (dest / "summary.md").write_text(summary_markdown(summ), encoding="utf-8")
    return {"dest": str(dest), "copied": len(copied), "files": sorted(copied), "missing": missing,
            "optional_missing": sorted(optional_missing), "summary": summ}


# ------------------------------------------------------------------------------------------------ summary
def _minmax(vals: dict[int, float]) -> dict | None:
    vals = {r: v for r, v in vals.items() if isinstance(v, (int, float))}
    if not vals:
        return None
    lo, hi = min(vals, key=vals.get), max(vals, key=vals.get)
    return {"min": vals[lo], "min_rank": lo, "max": vals[hi], "max_rank": hi,
            "median": statistics.median(vals.values()), "n": len(vals)}


def _hbm_dicts(obj, depth: int = 0):
    if depth > 6:
        return
    if isinstance(obj, dict):
        if "bytes_limit" in obj and ("peak_bytes_in_use" in obj or "bytes_in_use" in obj):
            yield obj
        for v in obj.values():
            yield from _hbm_dicts(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:64]:
            yield from _hbm_dicts(v, depth + 1)


def hbm_min_free(receipt: dict) -> dict | None:
    """Min over every HBM snapshot in the receipt of bytes_limit - max(peak, in use) [M], + min largest free block."""
    frees, blocks = [], []
    for d in _hbm_dicts(receipt):
        try:
            used = max(int(d.get("peak_bytes_in_use") or 0), int(d.get("bytes_in_use") or 0))
            frees.append(int(d["bytes_limit"]) - used)
            if d.get("largest_free_block_bytes") is not None:
                blocks.append(int(d["largest_free_block_bytes"]))
        except (TypeError, ValueError):
            continue
    if not frees:
        return None
    return {"min_free_bytes": min(frees), "min_largest_free_block_bytes": min(blocks) if blocks else None}


def _diff(field: str, per_rank: dict[int, object]) -> dict | None:
    vals = {r: v for r, v in per_rank.items() if v is not None}
    if len({json.dumps(v, sort_keys=True, default=str) for v in vals.values()}) > 1:
        return {"field": field, "values": {str(r): v for r, v in sorted(vals.items())}}
    return None


def _gate_status(res: dict | None) -> str | None:
    if not isinstance(res, dict):
        return None
    if res.get("status") in ("PASS", "FAIL", "INVALID"):
        return res["status"]
    if res.get("kind") == "measurement":      # review:0 #6: only a declared measurement may go by `ok`
        ok = res.get("ok")
        return "PASS" if ok is True else ("FAIL" if ok is False else "INVALID")
    return "INVALID"


def summarize(run_id: str, rung: str, date: str, receipts: dict[int, dict], gates: dict[tuple[str, int], dict], *,
              gate: str | None, num_processes: int, missing=(), optional_missing=()) -> dict:
    ranks = sorted(receipts)
    diffs = []
    run0 = (receipts.get(0) or (receipts[ranks[0]] if ranks else {})).get("run") or {}
    commits = {r: (receipts[r].get("run") or {}).get("commit") or (receipts[r].get("env") or {}).get("ERGO_COMMIT")
               for r in ranks}
    envs = {r: dict(receipts[r].get("env") or {}) for r in ranks}
    for k in sorted(set().union(*envs.values()) if envs else ()):
        if k in PER_RANK_ENV:
            continue
        d = _diff(f"env.{k}", {r: envs[r].get(k, "<unset>") for r in ranks})
        if d:
            diffs.append(d)
    contract = {r: (gates.get((gate, r)) or {}).get("contract_sha") or (receipts[r].get("run") or {}).get(
        "contract_sha") for r in ranks} if gate else {}
    run_ids = {r: receipts[r].get("run_id") for r in ranks}
    for d in (_diff("commit", commits), _diff("contract_sha", contract), _diff("run_id", run_ids)):
        if d:
            diffs.append(d)
    foreign = sorted(r for r, v in run_ids.items() if v not in (None, run_id))
    if foreign:
        diffs.append({"field": "run_id_mismatch", "values": {str(r): run_ids[r] for r in foreign}})
    timings = {r: receipts[r].get("timings") or {} for r in ranks}
    hits = {r: sum(int(((p or {}).get("cache") or {}).get("hits") or 0)
                   for p in (receipts[r].get("programs") or {}).values()) for r in ranks}
    misses = {r: sum(int(((p or {}).get("cache") or {}).get("misses") or 0)
                     for p in (receipts[r].get("programs") or {}).values()) for r in ranks}
    hbm = {r: hbm_min_free(receipts[r]) for r in ranks}
    hbm_free = {r: v["min_free_bytes"] for r, v in hbm.items() if v}
    hbm_block = {r: v["min_largest_free_block_bytes"] for r, v in hbm.items()
                 if v and v["min_largest_free_block_bytes"] is not None}
    gspec = run0.get("gate") or {}
    g0 = gates.get((gate, 0)) if gate else None
    prompt_sha = gspec.get("_sha_all") or (g0 or {}).get("prompt_sha") or (g0 or {}).get("prompts_sha")
    steps = {name: _gate_status(res) for (name, r), res in gates.items() if r == 0 and name != gate}
    verdict = _gate_status(g0) if gate else "n/a (not a gate run)"
    if gate and g0 is None:
        verdict = "MISSING (no rank-0 gate JSON)"
    load = {r: receipts[r].get("load") or {} for r in ranks}
    sweep = _sweep_table({r: receipts[r].get("load_sweep") for r in ranks})
    return {
        "run_id": run_id, "rung": rung, "date": date, "mode": run0.get("mode"), "gate": gate,
        "num_processes": num_processes, "ranks_with_receipt": ranks,
        "ranks_missing_receipt": [r for r in range(num_processes) if r not in receipts],
        "commit": sorted({c for c in commits.values() if c}),
        "contract_sha": sorted({c for c in contract.values() if c}),
        "prompt_sha": prompt_sha,
        "load_s": _minmax({r: t.get("load") for r, t in timings.items()}),
        "load_gb_per_s": _minmax({r: v.get("gb_per_s") for r, v in load.items()}),
        "load_verify": sorted({(v.get("knobs") or {}).get("verify") for v in load.values() if v.get("knobs")}),
        "compile_startup_s": _minmax({r: t.get("compile_startup") for r, t in timings.items()}),
        "compile_cache": {"hits": sum(hits.values()), "misses": sum(misses.values()),
                          "hits_per_rank": {str(r): h for r, h in hits.items()}},
        "hbm_min_free_bytes": _minmax(hbm_free),
        "hbm_min_largest_free_block_bytes": _minmax(hbm_block),
        "verdict": verdict, "ladder_steps": steps or None,
        "load_sweep": sweep,
        "diffs": diffs, "missing": list(missing), "optional_missing": sorted(optional_missing),
        "labels": "[M] read from the per-rank receipts / gate JSONs of the pod run; not merged into R1 (operator)",
    }


def _sweep_table(per_rank: dict[int, list | None]) -> list[dict] | None:
    """load_check sweep rows per config: GB/s min/median/max + slowest rank (DP3 input), the concurrent aggregate
    (LD1 decision number) and the in-load HBM max."""
    rows: dict[int, dict] = {}
    for r, lst in per_rank.items():
        for i, row in enumerate(lst or []):
            if isinstance(row, dict):
                rows.setdefault(i, {"knobs": row.get("knobs"), "gbps": {}, "wall": {}, "bytes": {}, "hbm": {}})
                rows[i]["gbps"][r] = row.get("gb_per_s")
                rows[i]["wall"][r] = row.get("wall_s")
                rows[i]["bytes"][r] = row.get("read_bytes")
                rows[i]["hbm"][r] = row.get("hbm_in_load_max_bytes")
    if not rows:
        return None
    num = (int, float)
    out = []
    for i in sorted(rows):
        g, w = _minmax(rows[i]["gbps"]), _minmax(rows[i]["wall"])
        vals = [v for v in rows[i]["gbps"].values() if isinstance(v, num)]
        both = [(b, rows[i]["wall"].get(r)) for r, b in rows[i]["bytes"].items()]
        both = [(b, t) for b, t in both if isinstance(b, num) and isinstance(t, num)]
        agg = (sum(b for b, _ in both) / max(t for _, t in both) / 1e9) if both and max(t for _, t in both) > 0             else None
        hbm = [v for v in rows[i]["hbm"].values() if isinstance(v, num)]
        out.append({"config": i, "knobs": rows[i]["knobs"], "gb_per_s": g, "wall_s": w,
                    "slowest_over_median": (w["max"] / w["median"]) if w and w["median"] else None,
                    # audit #6 LD1 decision number: all ranks' bytes over the slowest rank's wall = what the slice
                    # drew CONCURRENTLY (all ranks start together at the per-config barrier)
                    "gb_per_s_agg": agg, "n_ranks_agg": len(both),
                    # per-rank bytes / own wall, summed: overstates the concurrent aggregate when ranks finish at
                    # different times (informational only, not the LD1 number)
                    "gb_per_s_sum": sum(vals) if vals else None,
                    "hbm_in_load_max_bytes": max(hbm) if hbm else None})
    return out


def _fmt(mm: dict | None, scale: float = 1.0, unit: str = "") -> str:
    if not mm:
        return "n/a"
    return (f"min {mm['min'] / scale:.3f}{unit} (rank {mm['min_rank']}) / max {mm['max'] / scale:.3f}{unit} "
            f"(rank {mm['max_rank']}), n={mm['n']}")


def summary_markdown(s: dict) -> str:
    cc = s["compile_cache"]
    lines = [
        f"# {s['date']} {s['rung']} — run {s['run_id']}",
        "",
        f"Labels: {s['labels']}",
        "",
        "| field | value |",
        "|---|---|",
        f"| mode / gate | {s['mode']} / {s['gate']} |",
        f"| verdict | **{s['verdict']}** |",
        f"| commit | {', '.join(c[:12] for c in s['commit']) or 'n/a'} |",
        f"| contract sha | {', '.join(c[:12] for c in s['contract_sha']) or 'n/a'} |",
        f"| prompt sha | {(s['prompt_sha'] or 'n/a')[:16]} |",
        f"| load s [M] | {_fmt(s['load_s'], unit=' s')} |",
        f"| load GB/s per host [M] | {_fmt(s['load_gb_per_s'])} |",
        f"| load verify | {', '.join(map(str, s['load_verify'])) or 'n/a'} |",
        f"| compile_startup s [M] | {_fmt(s['compile_startup_s'], unit=' s')} |",
        f"| compile cache | hits {cc['hits']} / misses {cc['misses']} |",
        f"| HBM min free [M] | {_fmt(s['hbm_min_free_bytes'], 1e9, ' GB')} |",
        f"| HBM min largest free block [M] | {_fmt(s['hbm_min_largest_free_block_bytes'], 1e9, ' GB')} |",
        f"| receipts | {len(s['ranks_with_receipt'])}/{s['num_processes']}"
        f"{' missing ' + str(s['ranks_missing_receipt']) if s['ranks_missing_receipt'] else ''} |",
    ]
    if s.get("ladder_steps"):
        lines += ["", "## Steps (rank 0)", ""] + [f"- {k}: {v}" for k, v in sorted(s["ladder_steps"].items())]
    if s.get("load_sweep"):
        lines += ["", "## Load sweep [M]", "",
                  "| # | knobs | GB/s min/median/max | GB/s aggregate (sum bytes / max wall) | GB/s sum over ranks "
                  "| wall max s | wall max/median | HBM in-load max GB/chip |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in s["load_sweep"]:
            g = row["gb_per_s"] or {}
            w = row.get("wall_s") or {}
            ratio = row["slowest_over_median"]
            tot, agg, hb = row.get("gb_per_s_sum"), row.get("gb_per_s_agg"), row.get("hbm_in_load_max_bytes")
            lines.append(f"| {row['config']} | `{json.dumps(row['knobs'], sort_keys=True)}` | "
                         f"{g.get('min', float('nan')):.3f} / {g.get('median', float('nan')):.3f} / "
                         f"{g.get('max', float('nan')):.3f} | {'n/a' if agg is None else f'{agg:.3f}'} | "
                         f"{'n/a' if tot is None else f'{tot:.3f}'} | "
                         f"{w.get('max', float('nan')):.1f} | {ratio if ratio is None else round(ratio, 3)} | "
                         f"{'n/a' if hb is None else f'{hb / 1e9:.2f}'} |")
    lines += ["", "## Cross-rank diffs", ""]
    lines += ([f"- {d['field']}: {json.dumps(d['values'], default=str)[:300]}" for d in s["diffs"]]
              or ["- none (env_fingerprint, commit, contract sha and run id agree)"])
    if s["missing"]:
        lines += ["", "## Missing (required)", ""] + [f"- {m['file']}: {m['error'][:160]}" for m in s["missing"]]
    if s["optional_missing"]:
        lines += ["", f"Optional files not found: {len(s['optional_missing'])}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ R0 shm-clean
# remote half, stdin to `python3 -` (stdlib only). --op inventory: read-only JSON; --op delete: re-validate + remove.
SHM_SCRIPT = r'''
import argparse, json, os, re, shutil, subprocess, sys
NAME = re.compile(r"[A-Za-z0-9_.\-]+$")

def size(p):
    tot = 0
    try:
        if os.path.islink(p) or not os.path.isdir(p):
            return os.lstat(p).st_size
    except OSError:
        return 0
    for d, _, fs in os.walk(p):
        for f in fs:
            try:
                tot += os.lstat(os.path.join(d, f)).st_size
            except OSError:
                pass
    return tot

def boot_id():
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return None

def pid_ok(rec):
    pid = int(rec.get("pid", -1))
    if pid <= 0 or not os.path.exists("/proc/%d" % pid):
        return False
    b = boot_id()
    if rec.get("boot_id") and b and b != rec["boot_id"]:
        return False
    try:
        with open("/proc/%d/stat" % pid) as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        return rec.get("start_ticks") is None or ticks == int(rec["start_ticks"])
    except Exception:
        return False

PROC = "/proc"
UPLOADED = ".uploaded"     # ergo_tpu.reference.cache.UPLOADED_SUFFIX: the entry's upload was verified

def our_pids():
    """pids of OUR uid (None: process table unreadable -> callers fail safe)."""
    try:
        names = os.listdir(PROC)
    except OSError:
        return None
    uid = os.getuid() if hasattr(os, "getuid") else None
    out = []
    for d in names:
        if not d.isdigit():
            continue
        try:
            if uid is not None and os.stat(os.path.join(PROC, d)).st_uid != uid:
                continue
        except OSError:
            continue
        out.append(d)
    return out

def oracle_running():
    """True / False, or None when the process table is unreadable (review:1 MED 1: oracle-ckpt is in use)."""
    pids = our_pids()
    if pids is None:
        return None
    for d in pids:
        try:
            with open(os.path.join(PROC, d, "cmdline"), "rb") as f:
                if b"oracle_precompute.py" in f.read():
                    return True
        except OSError:
            pass
    return False

def cwd_srcs(root):
    """src/<name> dirs that a live process of ours uses as its cwd (review:1 MED-LOW 4: single-host jobs and the
    oracle run from src/current and have no run.json). None: process table unreadable."""
    pids = our_pids()
    if pids is None:
        return None
    sd = os.path.realpath(os.path.join(root, "src"))
    out = set()
    for d in pids:
        c = os.path.join(PROC, d, "cwd")
        try:
            if os.path.islink(c):
                t = os.path.realpath(c)
            elif os.path.isfile(c):             # fake process trees (tests) store the cwd as text
                with open(c) as f:
                    t = os.path.realpath(f.read().strip())
            else:
                continue
        except OSError:
            continue
        rel = os.path.relpath(t, sd) if (t == sd or t.startswith(sd + os.sep)) else None
        if rel and rel != ".":
            out.add(rel.replace(os.sep, "/").split("/")[0])
    return out

def tmux_sessions():
    try:
        p = subprocess.run(["tmux", "ls", "-F", "#S"], capture_output=True, text=True, timeout=10)
        return set(p.stdout.split()) if p.returncode == 0 else set()
    except Exception:
        return set()

def live(rdir, name, sessions):
    if "ergo-" + name in sessions:
        return True
    for f in os.listdir(rdir):
        if re.match(r"rank\d+\.pid\.json$", f):
            try:
                with open(os.path.join(rdir, f)) as fh:
                    if pid_ok(json.load(fh)):
                        return True
            except Exception:
                return True          # unreadable pid record: treat as live (fail safe)
    return False

def uploaded(rdir):
    seen = False
    for f in os.listdir(rdir):
        if not re.match(r"rank\d+\.jsonl$", f):
            continue
        try:
            with open(os.path.join(rdir, f), "rb") as fh:
                fh.seek(max(0, os.path.getsize(os.path.join(rdir, f)) - (1 << 20)))
                tail = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return False
        ok = False
        for ln in tail:
            if '"artifacts_upload"' not in ln:
                continue
            try:
                rec = json.loads(ln)
            except ValueError:
                continue
            if rec.get("event") == "artifacts_upload" and rec.get("uploaded") is True:
                ok = True
        if not ok:
            return False
        seen = True
    return seen

def run_src(rdir):
    try:
        with open(os.path.join(rdir, "run.json")) as f:
            return os.path.basename(str(json.load(f).get("paths", {}).get("src", "")).rstrip("/")) or None
    except Exception:
        return None

def mtime(p):
    try:
        q = os.path.join(p, "run.json")
        return os.path.getmtime(q if os.path.isfile(q) else p)
    except OSError:
        return 0.0

def entries(d):
    try:
        return sorted(os.listdir(d))
    except OSError:
        return []

def inventory(root):
    sessions = tmux_sessions()
    out = {"ok": True, "root": root, "boot_id": boot_id(), "src": [], "runs": [], "tpu_logs": [], "du": {},
           "src_current": None}
    sd = os.path.join(root, "src")
    cur = os.path.join(sd, "current")
    if os.path.islink(cur):
        out["src_current"] = os.path.basename(os.readlink(cur).rstrip("/"))
    for n in entries(sd):
        p = os.path.join(sd, n)
        out["src"].append({"name": n, "mtime": mtime(p), "link": os.path.islink(p)})
    rd = os.path.join(root, "runs")
    for n in entries(rd):
        p = os.path.join(rd, n)
        if os.path.islink(p) or not os.path.isdir(p):
            continue
        out["runs"].append({"name": n, "mtime": mtime(p), "live": live(p, n, sessions), "uploaded": uploaded(p),
                            "src": run_src(p), "bytes": size(p)})
    td = os.path.join(root, "tpu_logs")
    for n in entries(td):
        p = os.path.join(td, n)
        out["tpu_logs"].append({"name": n, "mtime": os.lstat(p).st_mtime, "bytes": size(p)})
    out["oracle_running"] = oracle_running()
    cs = cwd_srcs(root)
    out["cwd_src"] = sorted(cs) if cs is not None else None
    out["oracle_ckpt"] = [{"name": n, "bytes": size(os.path.join(root, "oracle-ckpt", n))}
                          for n in entries(os.path.join(root, "oracle-ckpt"))
                          if not os.path.islink(os.path.join(root, "oracle-ckpt", n))]
    cd = os.path.join(root, "oracle-cache")
    out["oracle_cache"] = [{"name": n, "bytes": size(os.path.join(cd, n)),
                            "uploaded": os.path.isfile(os.path.join(cd, n + UPLOADED))}
                           for n in entries(cd) if n.endswith(".npz") and os.path.isfile(os.path.join(cd, n))
                           and not os.path.islink(os.path.join(cd, n))]
    for n in entries(root):
        out["du"][n] = size(os.path.join(root, n))
    return out

def delete(root, paths):
    sessions = tmux_sessions()
    rootn = os.path.normpath(root)
    cur = os.path.join(root, "src", "current")
    cur_t = os.path.basename(os.readlink(cur).rstrip("/")) if os.path.islink(cur) else None
    live_src = set()
    cwd_src = cwd_srcs(root)
    orc = oracle_running()
    rd = os.path.join(root, "runs")
    for n in entries(rd):
        p = os.path.join(rd, n)
        if os.path.isdir(p) and not os.path.islink(p) and live(p, n, sessions):
            live_src.add(run_src(p))
    done, refused = [], []
    for p in paths:
        pn = os.path.normpath(p)
        rel = os.path.relpath(pn, rootn).replace(os.sep, "/") if pn.startswith(rootn + os.sep) else None
        parts = rel.split("/") if rel else []
        why = None
        if len(parts) != 2 or parts[0] not in ("src", "runs", "tpu_logs", "oracle-ckpt", "oracle-cache") \
                or not NAME.match(parts[1]) or parts[1] in (".", "..", "current"):
            why = "not <root>/{src,runs,tpu_logs,oracle-ckpt,oracle-cache}/<name>"
        elif not os.path.lexists(pn):
            why = "gone"
        elif os.path.islink(pn):
            why = "symlink"
        elif parts[0] == "runs" and live(pn, parts[1], sessions):
            why = "live run"
        elif parts[0] == "runs" and not uploaded(pn):
            why = "no verified upload"
        elif parts[0] == "src" and (parts[1] == cur_t or parts[1] in live_src):
            why = "current or used by a live run"
        elif parts[0] == "src" and cwd_src is None:
            why = "process table unreadable (cannot rule out a live job in this src)"
        elif parts[0] == "src" and parts[1] in cwd_src:
            why = "cwd of a live process"
        elif parts[0] == "oracle-ckpt" and orc is not False:
            why = "oracle process running" if orc else "process table unreadable"
        elif parts[0] == "oracle-cache" and not (parts[1].endswith(".npz") and os.path.isfile(pn + UPLOADED)):
            why = "no verified upload marker"
        if why:
            refused.append([p, why])
            continue
        try:
            shutil.rmtree(pn) if os.path.isdir(pn) else os.remove(pn)
            if parts[0] == "oracle-cache":
                os.remove(pn + UPLOADED)
            done.append(p)
        except OSError as e:
            refused.append([p, "error: %r" % (e,)])
    return {"ok": True, "deleted": done, "refused": refused,
            "du": {n: size(os.path.join(root, n)) for n in entries(root)}}

ap = argparse.ArgumentParser()
ap.add_argument("--op", required=True, choices=["inventory", "delete"])
ap.add_argument("--root", required=True)
ap.add_argument("--paths-json", default="[]")
ap.add_argument("--proc-root", default="/proc")
a = ap.parse_args()
PROC = a.proc_root
if os.path.basename(os.path.normpath(a.root)) != "ergo":
    print(json.dumps({"ok": False, "error": "root must be .../ergo"}))
    sys.exit(2)
print(json.dumps(inventory(a.root) if a.op == "inventory" else delete(a.root, json.loads(a.paths_json))))
'''


def plan_cleanup(inv: dict, *, keep_runs: int = 2, keep_src: int = 2, keep=(), root: str = ROOT) -> dict:
    """One host's inventory -> {delete: [paths], kept: [[path, why]], skipped: [[path, why]]} (pure, tested)."""
    keep = {k for k in keep if k}
    delete, kept, skipped = [], [], []
    runs = sorted(inv.get("runs") or [], key=lambda x: x.get("mtime") or 0.0, reverse=True)
    kept_runs = []
    for i, r in enumerate(runs):
        p = f"{root}/runs/{r['name']}"
        why = ("live" if r.get("live") else "newest" if i < keep_runs else "keep-list" if r["name"] in keep
               else None)
        if why:
            kept.append([p, why])
            kept_runs.append(r)
        elif not r.get("uploaded"):
            skipped.append([p, "no verified upload (no artifacts_upload uploaded=true in rank*.jsonl)"])
            kept_runs.append(r)
        else:
            delete.append(p)
    used_src = {r.get("src") for r in kept_runs if r.get("src")}
    srcs = sorted((s for s in inv.get("src") or [] if s["name"] != "current"),
                  key=lambda x: x.get("mtime") or 0.0, reverse=True)
    for i, s in enumerate(srcs):
        p = f"{root}/src/{s['name']}"
        why = ("current" if s["name"] == inv.get("src_current") else "symlink" if s.get("link")
               else "used by a kept run" if s["name"] in used_src else "newest" if i < keep_src
               else "keep-list" if any(s["name"] == k[:12] or s["name"] == k for k in keep) else None)
        (kept.append([p, why]) if why else delete.append(p))
    cut = min((r.get("mtime") or 0.0 for r in kept_runs), default=None)
    for t in inv.get("tpu_logs") or []:
        p = f"{root}/tpu_logs/{t['name']}"
        if cut is not None and (t.get("mtime") or 0.0) < cut:
            delete.append(p)
    # review:1 MED-LOW 4: a src dir that a live process uses as cwd (single-host job, oracle) is never deleted
    cwd = inv.get("cwd_src")
    for p in [p for p in delete if p.startswith(f"{root}/src/")]:
        name = p.rsplit("/", 1)[1]
        if cwd is None or name in cwd:
            delete.remove(p)
            kept.append([p, "cwd of a live process" if cwd is not None else "process table unreadable"])
    # review:1 MED 1: oracle leftovers in RAM. Layer checkpoints go only when no oracle process runs; local cache
    # entries only once their upload was verified (marker written by OracleCache.put)
    orc = inv.get("oracle_running")
    for c in inv.get("oracle_ckpt") or []:
        p = f"{root}/oracle-ckpt/{c['name']}"
        if orc is False:
            delete.append(p)
        else:
            kept.append([p, "oracle process running" if orc else "process table unreadable"])
    for c in inv.get("oracle_cache") or []:
        p = f"{root}/oracle-cache/{c['name']}"
        (delete.append(p) if c.get("uploaded") else skipped.append([p, "no verified upload marker"]))
    return {"delete": delete, "kept": kept, "skipped": skipped}


def _parse_last_json(stdout: str) -> dict | None:
    for ln in reversed((stdout or "").strip().splitlines()):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                return json.loads(ln)
            except ValueError:
                return None
    return None


def _gb(n) -> str:
    return f"{(n or 0) / 1e9:.2f} GB"


def shm_clean(hosts, *, keep_runs: int = 2, keep_src: int = 2, keep=(), execute: bool = False, runner=None,
              root: str = ROOT, proc_root: str = "/proc") -> dict:
    """R0 per host: inventory -> plan -> (execute) delete. Dry run unless `execute`. Returns {ok, lines, hosts}."""
    if root != ROOT and not root.endswith("/ergo"):
        raise CollectError(f"root {root!r}: shm-clean only works on {ROOT}")
    if keep_runs < 1:
        raise CollectError("keep_runs must be >= 1")
    script = SHM_SCRIPT.encode("utf-8")
    inv_cmd = f"python3 - --op inventory --root {shlex.quote(root)} --proc-root {shlex.quote(proc_root)}"
    res = run_all(hosts, lambda h: inv_cmd, input_for=lambda h: script, runner=runner, timeout=300)
    lines, per_host, ok = [], {}, True
    plans = {}
    for r in res:
        inv = _parse_last_json(r.stdout) if r.ok else None
        if not inv or not inv.get("ok"):
            ok = False
            lines.append(f"rank {r.host.rank} ({r.host.target}): inventory FAILED rc={r.returncode} "
                         f"{(r.stderr or '')[-200:].strip()}")
            continue
        pl = plan_cleanup(inv, keep_runs=keep_runs, keep_src=keep_src, keep=keep, root=root)
        plans[r.host.rank] = pl
        sized = {f"{root}/runs/{x['name']}": x.get("bytes") or 0 for x in inv.get("runs") or []}
        sized.update({f"{root}/oracle-ckpt/{x['name']}": x.get("bytes") or 0 for x in inv.get("oracle_ckpt") or []})
        sized.update({f"{root}/oracle-cache/{x['name']}": x.get("bytes") or 0 for x in inv.get("oracle_cache") or []})
        free = sum(sized.get(p, 0) for p in pl["delete"])
        per_host[r.host.rank] = {"inventory_du": inv.get("du"), "plan": pl}
        lines.append(f"rank {r.host.rank} ({r.host.target}): delete {len(pl['delete'])} (runs+oracle ~{_gb(free)}), "
                     f"keep {len(pl['kept'])}, skip {len(pl['skipped'])}; du: "
                     + ", ".join(f"{k}={_gb(v)}" for k, v in sorted((inv.get('du') or {}).items())))
        lines += [f"  - {p}" for p in pl["delete"]] + [f"  ! {p}: {w}" for p, w in pl["skipped"]]
    if execute and plans:
        by_rank = {h.rank: h for h in hosts}
        todo = [by_rank[k] for k, pl in plans.items() if pl["delete"]]

        def cmd(h):
            return (f"python3 - --op delete --root {shlex.quote(root)} --proc-root {shlex.quote(proc_root)} "
                    f"--paths-json {shlex.quote(json.dumps(plans[h.rank]['delete']))}")
        for r in run_all(todo, cmd, input_for=lambda h: script, runner=runner, timeout=600):
            rep = _parse_last_json(r.stdout) if r.ok else None
            if not rep or not rep.get("ok"):
                ok = False
                lines.append(f"rank {r.host.rank}: delete FAILED rc={r.returncode} {(r.stderr or '')[-200:].strip()}")
                continue
            per_host[r.host.rank]["deleted"] = rep["deleted"]
            per_host[r.host.rank]["refused"] = rep["refused"]
            lines.append(f"rank {r.host.rank}: deleted {len(rep['deleted'])}, refused {len(rep['refused'])}; du now: "
                         + ", ".join(f"{k}={_gb(v)}" for k, v in sorted((rep.get('du') or {}).items())))
            lines += [f"  refused {p}: {w}" for p, w in rep["refused"]]
    elif not execute:
        lines.append("(dry run: nothing deleted; add --execute)")
    return {"ok": ok, "lines": lines, "hosts": per_host}


__all__ = ["collect", "summarize", "summary_markdown", "cp_argv", "hbm_min_free", "plan_cleanup", "shm_clean",
           "SHM_SCRIPT", "CollectError"]
