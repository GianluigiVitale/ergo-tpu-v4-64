"""P0c step breakdown from xprof traces (PLAN PX0 / P0c; DR#18, PB proven-paths/step-breakdown-before-tuning.md).

Input: decode_bench / spec_verify_cost `xprof_manifest-<gate>.json` (one per rank; files resolved next to the
manifest by their `rel_path`) and/or `*.xplane.pb` files. Fetch exact objects only (no recursive ls on the bucket):
`--print-cp` prints the `gcloud storage cp <object> <local>` lines for every file the manifest names.

Per program execution (XLA Modules line on TPU; one (device, run_id) group of thunks on CPU) matching `--module-re`
(manifest `module_re`, default "decode") and per core, device time is split into the PLAN categories:
  all-reduce   all-reduce / psum / reduce-scatter (incl. async start/done)
  all-gather   all-gather / all-to-all / collective-permute
  MXFP4        Pallas MXFP4 group matmul (mxfp4_group_* / gmm, or source in kernels/mxfp4)
  attention    attention kernels / XLA attention (name or source in kernels/attention)
  glue         every other compute op (fusions, router, norms, sampler, embed)
  copy         copy / transpose / dynamic-update-slice (KV writes) / data formatting
  control      while / conditional / call self time, non-collective async markers, host transfer
  gap          execution window minus the union of top-level ops (device idle inside the program)
Nested XLA Ops (while bodies) are handled by self time (stack sweep). Collectives are split into wire vs wait: the
same collective instance (module, execution, op, occurrence) on every core; wire = the fastest core's duration, wait
= the rest (straggler wait, DR#21 / PB 009). Results per step (= execution / n_steps) and per token (/ lanes), mean
over cores and the slowest core; coverage = (sum of categories per step) / the decode_bench slope (P0c pass >= 0.9).

No protobuf / tensorflow dependency: a minimal protobuf wire decoder for XSpace (tsl/profiler/protobuf/xplane.proto
field numbers, as an earlier xplane parser). CPU traces parse (thunk events with hlo_op / device_ordinal);
CPU numbers are not TPU evidence.

  python scripts/perf/xprof_breakdown.py <manifest.json | x.xplane.pb>... [--tokens N] [--steps N] [--module-re RE]
         [--arm NAME] [--print-cp] [--out results/perf/p0c.json]
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

CATEGORIES = ("all-reduce", "all-gather", "MXFP4", "attention", "glue", "copy", "control", "gap")
COLLECTIVE_CATS = ("all-reduce", "all-gather")


# ------------------------------------------------------------------------------------------------ protobuf wire
def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, i
        s += 7


def fields(b: bytes) -> Iterator[tuple[int, int, Any]]:
    """(field number, wire type, value): varint -> int, len-delimited -> bytes, fixed64/32 -> raw bytes."""
    i, n = 0, len(b)
    while i < n:
        k, i = _varint(b, i)
        f, t = k >> 3, k & 7
        if t == 0:
            v, i = _varint(b, i)
        elif t == 2:
            ln, i = _varint(b, i)
            v = b[i:i + ln]
            i += ln
        elif t == 1:
            v = b[i:i + 8]
            i += 8
        elif t == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported wire type {t} (field {f})")
        yield f, t, v


def _i64(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


def _stat(b: bytes, stat_names: dict[int, str]) -> tuple[str, Any]:
    mid, val = None, None
    for f, t, v in fields(b):
        if f == 1:
            mid = v
        elif f == 2:
            val = struct.unpack("<d", v)[0]
        elif f in (3, 7):
            val = v if f == 3 else ("ref", v)
        elif f == 4:
            val = _i64(v)
        elif f in (5, 6):
            val = v.decode("utf-8", "replace")
    if isinstance(val, tuple):
        val = stat_names.get(val[1], str(val[1]))
    return stat_names.get(mid, str(mid)), val


class Plane:
    """Decoded XPlane subset: name, stat names, event metadata {id: (name, stats)}, lines [(name, ts_ns, events)].
    Events: (metadata_id, offset_ps, duration_ps, stats dict or None)."""

    def __init__(self, raw: bytes, *, want_lines=None, event_stats: bool = False, md_stats=None):
        self.name = ""
        self.stat_names: dict[int, str] = {}
        md_raw: list[bytes] = []
        line_raw: list[bytes] = []
        for f, t, v in fields(raw):
            if f == 2:
                self.name = v.decode("utf-8", "replace")
            elif f == 3:
                line_raw.append(v)
            elif f == 4:
                md_raw.append(v)
            elif f == 5:
                key, val = None, b""
                for g, _, w in fields(v):
                    if g == 1:
                        key = w
                    elif g == 2:
                        val = w
                for g, _, w in fields(val):
                    if g == 2:
                        self.stat_names[key] = w.decode("utf-8", "replace")
        self.event_md: dict[int, tuple[str, dict]] = {}
        for v in md_raw:
            key, val = None, b""
            for g, _, w in fields(v):
                if g == 1:
                    key = w
                elif g == 2:
                    val = w
            name, disp, st = "", "", {}
            for g, _, w in fields(val):
                if g == 2:
                    name = w.decode("utf-8", "replace")
                elif g == 4:
                    disp = w.decode("utf-8", "replace")
                elif g == 5 and md_stats:
                    k, x = _stat(w, self.stat_names)
                    if k in md_stats:
                        st[k] = x
            self.event_md[key] = (disp or name, st)
        self.lines: list[tuple[str, int, list]] = []
        for v in line_raw:
            name, disp, ts, evs = "", "", 0, []
            ev_raw = []
            for g, _, w in fields(v):
                if g == 2:
                    name = w.decode("utf-8", "replace")
                elif g == 11:
                    disp = w.decode("utf-8", "replace")
                elif g == 3:
                    ts = _i64(w)
                elif g == 4:
                    ev_raw.append(w)
            lname = disp or name
            if want_lines is not None and not any(s.lower() in lname.lower() for s in want_lines):
                continue
            for w in ev_raw:
                mid = off = dur = 0
                st = {} if event_stats else None
                for g, _, x in fields(w):
                    if g == 1:
                        mid = x
                    elif g == 2:
                        off = _i64(x)
                    elif g == 3:
                        dur = _i64(x)
                    elif g == 4 and event_stats:
                        k, y = _stat(x, self.stat_names)
                        st[k] = y
                evs.append((mid, off, dur, st))
            self.lines.append((lname, ts, evs))

    def ev_name(self, mid: int) -> str:
        return self.event_md.get(mid, (str(mid), {}))[0]


def plane_names(raw_space: bytes) -> list[tuple[str, bytes]]:
    out = []
    for f, _, v in fields(raw_space):
        if f == 1:
            nm = ""
            for g, _, w in fields(v):
                if g == 2:
                    nm = w.decode("utf-8", "replace")
                    break
            out.append((nm, v))
    return out


# ------------------------------------------------------------------------------------------------ categories
_AR = re.compile(r"all-reduce|all_reduce|allreduce|psum|reduce-scatter|reduce_scatter")
_AG = re.compile(r"all-gather|all_gather|allgather|all-to-all|all_to_all|collective-permute|ppermute")
_MX = re.compile(r"mxfp4|gmm|group_matmul")
_ATT = re.compile(r"attn|attention|flash|_decode_kernel|_prefill_kernel")
_CTRL = re.compile(r"^(while|conditional|call)\b|^(while|conditional|call)[.\d]*$|-start$|-done$|infeed|outfeed"
                   r"|host|send|recv")
_CTRL_CATS = ("while", "conditional", "call", "async-start", "async-done", "infeed", "outfeed", "host")
_COPY = re.compile(r"^copy|copy-start|copy-done|transpose|dynamic-update-slice|dynamic_update_slice|bitcast|reshape"
                   r"|data formatting")


def categorize(name: str, hlo_cat: str | None = None, source: str | None = None) -> str:
    n = (name or "").lower()
    c = (hlo_cat or "").lower()
    s = (source or "").lower().replace("\\", "/")
    if c in ("all-reduce", "reduce-scatter") or _AR.search(n):
        return "all-reduce"
    if c in ("all-gather", "all-to-all", "collective-permute") or _AG.search(n):
        return "all-gather"
    if _MX.search(n) or "kernels/mxfp4" in s:
        return "MXFP4"
    if _ATT.search(n) or "kernels/attention" in s:
        return "attention"
    if c in _CTRL_CATS or _CTRL.search(n):
        return "control"
    if c in ("copy", "data formatting", "transpose", "dynamic-update-slice") or _COPY.search(n):
        return "copy"
    return "glue"


# ------------------------------------------------------------------------------------------------ executions
def _base(name: str) -> str:
    return re.sub(r"\.\d+$", "", name)


def executions_from_file(path: Path, module_re: str) -> tuple[str, dict[str, list[dict]]]:
    """-> (backend, {core: [execution]}), execution = {module, start, end, ops: [(start, dur, name, cat)]} in ps."""
    raw = Path(path).read_bytes()
    planes = plane_names(raw)
    mre = re.compile(module_re)
    tpu = [(n, v) for n, v in planes if n.startswith("/device:TPU:")]
    cores: dict[str, list[dict]] = {}
    if tpu:
        for nm, v in tpu:
            p = Plane(v, want_lines=("XLA Ops", "XLA Modules"), md_stats=("hlo_category", "source", "tf_op"))
            mods = next((ln for ln in p.lines if "xla modules" in ln[0].lower()), None)
            ops = next((ln for ln in p.lines if "xla ops" in ln[0].lower()), None)
            if mods is None or ops is None:
                continue
            ex = []
            for mid, off, dur, _ in mods[2]:
                mname = p.ev_name(mid)
                if mre.search(mname):
                    a = mods[1] * 1000 + off
                    ex.append({"module": mname, "start": a, "end": a + dur, "ops": []})
            ex.sort(key=lambda e: e["start"])
            starts = [e["start"] for e in ex]
            for mid, off, dur, _ in ops[2]:
                a = ops[1] * 1000 + off
                k = bisect.bisect_right(starts, a + dur // 2) - 1
                if k < 0 or a + dur // 2 >= ex[k]["end"]:
                    continue
                name, st = p.event_md.get(mid, (str(mid), {}))
                cat = categorize(name, st.get("hlo_category"), f"{st.get('source', '')} {st.get('tf_op', '')}")
                ex[k]["ops"].append((a, dur, name, cat))
            cores[nm] = ex
        return "tpu", cores
    cpu = [(n, v) for n, v in planes if n == "/host:CPU"]
    groups: dict[tuple, dict] = {}
    for _nm, v in cpu:
        p = Plane(v, event_stats=True)
        for lname, ts, evs in p.lines:
            for mid, off, dur, st in evs:
                if not st or "hlo_op" not in st:
                    continue
                mod = str(st.get("hlo_module", ""))
                if not mre.search(mod):
                    continue
                a = ts * 1000 + off
                key = (st.get("device_ordinal", 0), st.get("run_id", 0), mod)
                g = groups.setdefault(key, {"module": mod, "start": a, "end": a + dur, "ops": []})
                g["start"], g["end"] = min(g["start"], a), max(g["end"], a + dur)
                name = str(st.get("hlo_op") or p.ev_name(mid))
                g["ops"].append((a, dur, name, categorize(name)))
    for (dev, _run, _mod), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[1]["start"])):
        cores.setdefault(f"cpu:{dev}", []).append(g)
    return "cpu", cores


def analyse_execution(ex: dict) -> dict:
    """Self time per category, gap, collective instances (name, occurrence) -> duration, top-level busy."""
    ops = sorted(ex["ops"], key=lambda o: (o[0], -o[1]))
    self_t = [o[1] for o in ops]
    stack: list[int] = []
    top: list[tuple[int, int]] = []
    for i, (a, d, _n, _c) in enumerate(ops):
        while stack and ops[stack[-1]][0] + ops[stack[-1]][1] <= a:
            stack.pop()
        if stack:
            p = stack[-1]
            self_t[p] -= min(a + d, ops[p][0] + ops[p][1]) - a
        else:
            top.append((max(a, ex["start"]), min(a + d, ex["end"])))
        stack.append(i)
    busy, cur_a, cur_b = 0, None, None
    for a, b in sorted(top):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                busy += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        busy += cur_b - cur_a
    cats = dict.fromkeys(CATEGORIES, 0)
    occ: dict[str, int] = defaultdict(int)
    coll: dict[tuple, int] = {}
    n_coll = 0
    for (a, d, name, cat), s in zip(ops, self_t):
        cats[cat] += max(0, s)
        if cat in COLLECTIVE_CATS:
            base = _base(name)
            coll[(base, occ[base])] = d
            occ[base] += 1
            if not name.lower().endswith("-done"):
                n_coll += 1
    window = ex["end"] - ex["start"]
    cats["gap"] = max(0, window - busy)
    return {"window": window, "busy": busy, "cats": cats, "coll": coll, "n_coll": n_coll}


# ------------------------------------------------------------------------------------------------ fleet
def breakdown(files: list[Path], *, module_re: str = "decode", steps: int | None = None, lanes: int = 1,
              tokens: int | None = None, slope_ms: float | None = None, arm: str | None = None) -> dict:
    cores: dict[str, list[dict]] = {}
    backend = None
    for i, f in enumerate(files):
        be, cs = executions_from_file(f, module_re)
        backend = backend or be
        for k, v in cs.items():
            cores[f"{i}:{k}" if len(files) > 1 else k] = v
    cores = {k: v for k, v in cores.items() if v}
    if not cores:
        return {"arm": arm, "files": [str(f) for f in files], "backend": backend, "error":
                f"no program execution matching module_re {module_re!r} in the trace"}
    per_core = {k: [analyse_execution(e) for e in v] for k, v in cores.items()}
    n_exec = min(len(v) for v in per_core.values())
    # wire vs wait: the same instance on every core (execution index, op, occurrence); wire = fastest core
    wire_min: dict[tuple, int] = {}
    for v in per_core.values():
        for j, r in enumerate(v[:n_exec]):
            for key, d in r["coll"].items():
                kk = (j,) + key
                wire_min[kk] = min(d, wire_min.get(kk, d))
    # (an instance missing on another core keeps its own duration as wire: no invented wait)
    if tokens is not None and n_exec:
        steps_call = steps or 1
        lanes = max(1, round(tokens / (n_exec * steps_call)))
    steps_call = steps or 1
    ps_to_ms = 1e-9
    rows = {}
    for k, v in per_core.items():
        v = v[:n_exec]
        cats = {c: sum(r["cats"][c] for r in v) / n_exec * ps_to_ms / steps_call for c in CATEGORIES}
        wire = sum(wire_min[(j,) + key] for j, r in enumerate(v) for key in r["coll"]) / n_exec * ps_to_ms / steps_call
        coll = sum(d for r in v for d in r["coll"].values()) / n_exec * ps_to_ms / steps_call
        rows[k] = {"per_step_ms": cats, "module_ms_per_step": sum(r["window"] for r in v) / n_exec * ps_to_ms
                   / steps_call, "collective_wire_ms_per_step": wire, "collective_wait_ms_per_step": coll - wire,
                   "collectives_per_step": sum(r["n_coll"] for r in v) / n_exec / steps_call}
    keys = list(rows)

    def mean(get):
        return sum(get(rows[k]) for k in keys) / len(keys)
    per_step = {c: mean(lambda r, c=c: r["per_step_ms"][c]) for c in CATEGORIES}
    slow = max(keys, key=lambda k: rows[k]["module_ms_per_step"])
    total = sum(per_step.values())
    out = {"arm": arm, "files": [str(f) for f in files], "backend": backend, "module_re": module_re,
           "n_cores": len(keys), "executions_per_core": n_exec, "steps_per_execution": steps_call, "lanes": lanes,
           "per_step_ms": per_step, "per_token_ms": {c: x / lanes for c, x in per_step.items()},
           "shares": {c: (x / total if total else None) for c, x in per_step.items()},
           "sum_per_step_ms": total, "module_ms_per_step": mean(lambda r: r["module_ms_per_step"]),
           "collectives": {"per_step": mean(lambda r: r["collectives_per_step"]),
                           "wire_ms_per_step": mean(lambda r: r["collective_wire_ms_per_step"]),
                           "wait_ms_per_step": mean(lambda r: r["collective_wait_ms_per_step"])},
           "slowest_core": {"core": slow, **rows[slow]}, "slope_ms": slope_ms,
           "coverage": (total / slope_ms) if slope_ms else None,
           "coverage_kind": "window coverage: (all categories incl. gap + glue) / slope = module window vs slope; "
                            "loop entry / n_steps biases it above 1 (review L6)",
           "explained_coverage": ((total - per_step.get("gap", 0.0) - per_step.get("glue", 0.0)) / slope_ms)
           if slope_ms else None}
    out["coverage_ok"] = None if out["coverage"] is None else out["coverage"] >= 0.9
    if backend == "cpu":
        out["label"] = "CPU trace: categories exercised, not TPU evidence"
    return out


def load_inputs(paths: list[str]) -> list[dict]:
    """Manifest(s) and/or xplane files -> [{arm, files, steps, lanes, slope_ms, module_re, missing, cp}]."""
    jobs = []
    for s in paths:
        p = Path(s)
        if p.suffix == ".json":
            man = json.loads(p.read_text(encoding="utf-8"))
            for t in man.get("traces", []):
                files, missing, cp = [], [], []
                for f in t.get("files", []):
                    rel = f["rel_path"]
                    if not rel.endswith(".xplane.pb"):
                        continue
                    local = (p.parent / rel)
                    if not local.is_file():         # also accept the manifest next to the rank dir's files
                        alt = p.parent / Path(rel).name
                        local = alt if alt.is_file() else local
                    (files if local.is_file() else missing).append(local)
                    if f.get("object"):
                        cp.append(f"gcloud storage cp {f['object']} {(p.parent / rel).as_posix()}")
                jobs.append({"arm": f"rank{man.get('rank')}/{t['arm']}", "files": files, "missing": missing,
                             "steps": t.get("n_steps"), "lanes": t.get("lanes", 1), "slope_ms": t.get("slope_ms"),
                             "module_re": t.get("module_re") or "decode", "cp": cp,
                             "counts_ok": t.get("counts_ok", True)})
        else:
            jobs.append({"arm": p.name, "files": [p], "missing": [] if p.is_file() else [p], "steps": None,
                         "lanes": 1, "slope_ms": None, "module_re": "decode", "cp": []})
    return jobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", help="xprof_manifest-<gate>.json and/or *.xplane.pb")
    ap.add_argument("--tokens", type=int, default=None, help="tokens covered by the trace (overrides lanes)")
    ap.add_argument("--steps", type=int, default=None, help="decode steps per program execution")
    ap.add_argument("--module-re", default=None, help="regex of the measured program (default: manifest / 'decode')")
    ap.add_argument("--arm", default=None, help="only manifest traces whose arm contains this")
    ap.add_argument("--print-cp", action="store_true", help="print the exact gcloud cp lines and exit")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    jobs = [j for j in load_inputs(a.inputs) if a.arm is None or a.arm in j["arm"]]
    if a.print_cp:
        for j in jobs:
            print("\n".join(j["cp"]))
        return 0
    out = {"categories": list(CATEGORIES), "entries": []}
    rc = 0
    for j in jobs:
        if j.get("counts_ok") is False:         # the traced calls ran fewer steps than n_steps (or unhealthy)
            out["entries"].append({"arm": j["arm"], "error": "counts_ok false in the manifest: a traced call was not "
                                   "full / healthy, so per-step numbers would be wrong"})
            rc = 1
            continue
        if j["missing"] or not j["files"]:
            out["entries"].append({"arm": j["arm"], "error": "trace files missing locally",
                                   "missing": [str(m) for m in j["missing"]], "fetch": j["cp"]})
            rc = 1
            continue
        r = breakdown(j["files"], module_re=a.module_re or j["module_re"], steps=a.steps or j["steps"],
                      lanes=j["lanes"], tokens=a.tokens, slope_ms=j["slope_ms"], arm=j["arm"])
        rc |= 1 if r.get("error") else 0
        out["entries"].append(r)
    for e in out["entries"]:
        if e.get("error"):
            print(f"{e['arm']}: ERROR {e['error']}")
            continue
        cells = " ".join(f"{c}={e['per_step_ms'][c]:.3f}" for c in CATEGORIES)
        print(f"{e['arm']}: ms/step {cells} | sum {e['sum_per_step_ms']:.3f} coll/step "
              f"{e['collectives']['per_step']:.1f} wait {e['collectives']['wait_ms_per_step']:.3f} "
              f"coverage {e['coverage']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
