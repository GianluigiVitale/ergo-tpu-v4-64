"""Per-collective wire vs straggler wait across ALL hosts' xprof traces (audit 2026-12-03 item #2, PB 009).

xprof_breakdown.py parsed only host 0 (one expert row of 4 chips) and merged every all-reduce by base name (".N"
suffix stripped), so C1 (attention out-proj psum, attention.py:72, f32[b, H]) and C2 (MoE combine psum, moe.py:145,
f32[b, K+1, H]) could not be told apart and the straggler wait of the other expert rows was invisible.

This tool, for every xplane given (one per host, all from the same decode_bench arm):
  1. extract: per TPU core, per execution of the program matching --module-re, every collective op instance
     (full HLO name incl. ".N", occurrence index inside the execution, duration, class). Class by HLO source line
     (attention.py -> C1, moe.py -> C2, dense.py -> dense_ffn, forward.py -> embed, sampler.py -> sampler; from
     the `source_stack` stat, since psum_chip itself is in layers.py) and by shape when the trace
     carries one; cached as <xplane>.coll.json next to the input (parsing a 250 MB xplane takes minutes);
  2. combine: the same instance (execution j, op name, occurrence) on every core of every host; wire = the minimum
     duration over all cores (the last core to arrive waits ~0), wait = duration - wire. Per class: count/step,
     op ms/step (mean over cores), wire ms/step, wait ms/step (mean and max core), and which host holds the minimum
     (the straggler = the last arrival) how often.

Clocks of different hosts are never compared: only per-op durations. Read-only; run where the xplanes are.

  python scripts/perf/xprof_collectives.py <x.xplane.pb>... --steps 32 [--module-re decode] [--jobs 8]
         [--arm b1] [--by-line] [--out results/perf/coll.json]
  (--steps = decode steps covered by all matched executions of one core, e.g. calls 2 x n_steps 16 = 32)

`--by-line` (prefill M0, notes/prefill-m0-handover.md (unpublished)): a collective whose source stack names a line of
ergo_tpu/model/*.py that carries a `# P<n>` tag comment in THIS checkout (moe.py P4 / P5 / P6, attention.py P2) is
classed by that tag ("P4", "P6", ...) instead of C1 / C2; run it on the launch commit (line numbers must match: the
output carries `line_tags_sha`, prefill_m0_decide refuses R2 unless it equals the bench result's model_line_tags sha;
the cache name carries the sha too).
Prefill chunk: `--module-re _prefill_body --steps <chunks traced> --by-line`.
--by-line label order (track P6, 2026-12-05; `label_how` in the output counts instances per class and route):
  1. scope: the op_name (`tf_op`) names a `coll_P<n>` scope (layers.coll_scope at the tagged model lines);
  2. line: a frame of `source` / `source_stack` is a `# P<n>` line of the model source given (--model-dir, default
     this checkout's ergo_tpu/model);
  3. shape_rule (pre-registered 2026-12-05 before any re-run): a collective with NO metadata at all (no source,
     source_stack, tf_op) and shape f32[Cp, 2, H=8192] is P6. XLA lowers the all-chip P6 reduce-scatter as an
     all-reduce it creates without metadata (pm0 trace: all-reduce f32[1024,2,8192], 63 per chunk), so neither a
     scope nor a line can reach it; no other prefill collective has that shape. prefill_m0_decide accepts a
     shape-ruled P6 only if its count per step equals the MoE layer count (63; P4 runs once per route pass, so not
     P4's count) and every P6 shape is f32[Cp, 2, 8192] with Cp the traced chunk (bench profile traces), and it is a
     decision only when the bench's launch commit already carried this rule (model_line_tags.p6_shape_rule), else
     post_hoc (informative, no pick: pm0);
  4. the default classes (C1 / C2 / ...).
Trace source lines come from the source tree that COMPILED the executable: the persistent compilation cache key
strips debug info, so a cached executable keeps an older tree's lines and scopes (pm0: frames of src/52a72145d895,
P6 at moe.py:365, while the launch commit 147b71c has it at :408). `trace_source_roots` lists the trees seen, and
`trace_root_line_tags` gives each tree's own `# P<n>` map (read from <root>/ergo_tpu/model, or --root-model-dir
ROOT=DIR, e.g. a `git archive <sha12>` of it; null if neither exists): prefill_m0_decide refuses a line-labelled R2
class unless every compile tree has that class on the same lines as the launch commit.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xprof_breakdown as xb  # noqa: E402

COLL_HLO_CATS = ("all-reduce", "reduce-scatter", "all-gather", "all-to-all", "collective-permute")
MD_STATS = ("hlo_category", "source", "source_stack", "tf_op", "shape_with_layout", "long_name", "shape", "hlo_op")
_SHAPE = re.compile(r"([a-z]+\d+)\[([\d,]*)\]")


def shape_of(name: str, st: dict) -> str | None:
    for k in ("shape_with_layout", "long_name", "shape", "hlo_op"):
        v = st.get(k)
        if isinstance(v, str):
            m = _SHAPE.search(v)
            if m:
                return f"{m.group(1)}[{m.group(2)}]"
    m = _SHAPE.search(name or "")
    return f"{m.group(1)}[{m.group(2)}]" if m else None


_SRC_LINE = re.compile(r"model/([A-Za-z_0-9]+\.py):(\d+)")
_TAG = re.compile(r"#\s*(P\d+)\b")
_SCOPE = re.compile(r"(?:^|/)coll_(P\d+)(?=/|:|$)")         # layers.coll_scope name in the op_name (tf_op)
_ROOT = re.compile(r"([^\s|:]*)/ergo_tpu/")
HIDDEN = 8192
P6_SHAPE_RULE = ("--by-line: a collective with no source / source_stack / tf_op metadata and shape f32[Cp, 2, 8192] "
                 "is P6 (pre-registered 2026-12-05, track P6)")


def scope_tag(st: dict) -> str | None:
    """P<n> of a `coll_P<n>` scope in the op_name (xprof `tf_op`), else None."""
    m = _SCOPE.search(str(st.get("tf_op") or ""))
    return m.group(1) if m else None


def is_bare(st: dict) -> bool:
    """No source, source_stack or op_name metadata (an op XLA created without copying metadata)."""
    return not any(st.get(k) for k in ("source", "source_stack", "tf_op"))


def p6_shape(shape: str | None) -> bool:
    """f32[Cp, 2, H]: the P6 combine payload (shape_rule)."""
    if not shape or not shape.startswith("f32["):
        return False
    dims = [d for d in shape.split("[", 1)[1].rstrip("]").split(",") if d]
    return len(dims) == 3 and dims[1] == "2" and dims[2] == str(HIDDEN)


def line_tags(model_dir: Path | None = None) -> dict[tuple[str, int], str]:
    """{(file, line): "P<n>"} of every `# P<n>` comment in ergo_tpu/model/*.py of this checkout (--by-line)."""
    d = model_dir or Path(__file__).resolve().parents[2] / "ergo_tpu" / "model"
    out = {}
    for f in sorted(Path(d).glob("*.py")):
        for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            m = _TAG.search(ln)
            if m:
                out[(f.name, i)] = m.group(1)
    return out


def tags_json(tags: dict) -> dict[str, str]:
    """{(file, line): tag} -> {"file:line": tag} (sorted; JSON form stored in results)."""
    return {f"{f}:{ln}": t for (f, ln), t in sorted(tags.items())}


def tags_sha(tags_js: dict[str, str]) -> str:
    """Short sha of a tag map in JSON form: the --by-line cache name and the launch-commit check use it."""
    import hashlib
    return hashlib.sha256(json.dumps(tags_js, sort_keys=True).encode()).hexdigest()[:12]


def classify(name: str, st: dict, shape: str | None = None, tags: dict | None = None) -> str:
    """C1 attention out-proj psum / C2 MoE combine psum / dense_ffn / embed / sampler / other:<base>; with `tags`
    (--by-line; may be {}) first the coll scope, the P<n> line tag, the P6 shape rule (module docstring)."""
    return classify_how(name, st, shape, tags)[0]


def classify_how(name: str, st: dict, shape: str | None = None, tags: dict | None = None) -> tuple[str, str]:
    """-> (class, how): how is scope / line / shape_rule (--by-line routes) or default."""
    # psum_chip lives in layers.py, so the caller is found in the source stack (TPU xplane stat `source_stack`)
    src = (str(st.get("source") or "") + "\n" + str(st.get("source_stack") or "")).replace("\\", "/")
    if tags is not None:
        t = scope_tag(st)
        if t:
            return t, "scope"
        for m in _SRC_LINE.finditer(src):
            t = tags.get((m.group(1), int(m.group(2))))
            if t:
                return t, "line"
        if is_bare(st) and p6_shape(shape):
            return "P6", "shape_rule"
    return _default_class(name, src, shape), "default"


def _default_class(name: str, src: str, shape: str | None) -> str:
    base = xb._base(name)
    if "model/attention.py" in src:
        return "C1"
    if "model/moe.py" in src:
        return "C2"
    if "model/dense.py" in src:
        return "dense_ffn"
    if "model/forward.py" in src:
        return "embed"
    if "sampler.py" in src:
        return "sampler"
    if shape:
        dims = [d for d in shape.split("[", 1)[1].rstrip("]").split(",") if d]
        if shape.startswith("f32") and len(dims) == 3 and dims[-1] == "8192":
            return "C2"
        if shape.startswith("f32") and len(dims) == 2 and dims[-1] == "8192":
            return "C1_or_embed"
    return f"other:{base}"


def is_collective(name: str, st: dict) -> bool:
    c = str(st.get("hlo_category") or "").lower()
    if c in COLL_HLO_CATS:
        return True
    return xb.categorize(name, c) in xb.COLLECTIVE_CATS


# ------------------------------------------------------------------------------------------------ extract
def extract(path: Path, module_re: str = "decode", tags: dict | None = None) -> dict:
    """-> {"file", "cores": {core: {"windows_ps": [..], "execs": [[[name, cls, shape, dur_ps], ...], ...]}},
    "label_how": {cls: {how: instances}}, "source_roots": {tree: collective ops}}"""
    raw = Path(path).read_bytes()
    mre = re.compile(module_re)
    out: dict = {"file": str(path), "module_re": module_re, "cores": {}}
    how_n: dict[str, Counter] = defaultdict(Counter)
    roots: Counter = Counter()
    for nm, v in xb.plane_names(raw):
        if not nm.startswith("/device:TPU:"):
            continue
        p = xb.Plane(v, want_lines=("XLA Ops", "XLA Modules"), md_stats=MD_STATS)
        mods = next((ln for ln in p.lines if "xla modules" in ln[0].lower()), None)
        ops = next((ln for ln in p.lines if ln[0].lower() == "xla ops"), None)
        if mods is None or ops is None:
            continue
        ex = []
        for mid, off, dur, _ in mods[2]:
            if mre.search(p.ev_name(mid)):
                a = mods[1] * 1000 + off
                ex.append((a, a + dur))
        ex.sort()
        if not ex:
            continue
        starts = [e[0] for e in ex]
        md_cache: dict[int, tuple | None] = {}
        rows: list[list] = [[] for _ in ex]
        for mid, off, dur, _ in sorted(ops[2], key=lambda e: e[1]):
            if mid not in md_cache:
                name, st = p.event_md.get(mid, (str(mid), {}))
                if is_collective(name, st):
                    shp = shape_of(name, st)
                    md_cache[mid] = (name, *classify_how(name, st, shp, tags), shp)
                    for r in set(_ROOT.findall(str(st.get("source") or "") + "|" + str(st.get("source_stack") or ""))):
                        roots[r] += 1
                else:
                    md_cache[mid] = None
            info = md_cache[mid]
            if info is None:
                continue
            a = ops[1] * 1000 + off
            k = bisect.bisect_right(starts, a + dur // 2) - 1
            if k < 0 or a + dur // 2 >= ex[k][1]:
                continue
            rows[k].append([info[0], info[1], info[3], int(dur)])
            how_n[info[1]][info[2]] += 1
        out["cores"][nm] = {"windows_ps": [b - a for a, b in ex], "execs": rows}
    out["label_how"] = {c: dict(v) for c, v in sorted(how_n.items())}
    out["source_roots"] = dict(roots.most_common())
    return out


def extract_cached(path: str, module_re: str, by_line: bool = False, model_dir: str | None = None) -> str:
    p = Path(path)
    tags = line_tags(Path(model_dir) if model_dir else None) if by_line else None
    suf = f"-byline2-{tags_sha(tags_json(tags))}" if by_line else ""     # a moved tag line never reuses a cache
    cache = p.with_name(p.name + f".coll-{re.sub(r'[^A-Za-z0-9]+', '_', module_re)}{suf}.json")
    if not cache.is_file():
        cache.write_text(json.dumps(extract(p, module_re, tags)), encoding="utf-8")
    return str(cache)


# ------------------------------------------------------------------------------------------------ combine
def root_line_tags(roots, root_dirs: dict[str, str] | None = None) -> dict[str, dict | None]:
    """{trace source root: tags_json of that tree's ergo_tpu/model (root_dirs[root] overrides the dir), None if absent}."""
    out = {}
    for r in roots:
        d = Path((root_dirs or {}).get(r) or Path(r) / "ergo_tpu" / "model")
        out[r] = tags_json(line_tags(d)) if d.is_dir() else None
    return out


def combine(extracts: list[dict], steps: int, host_names: list[str] | None = None) -> dict:
    """Wire = min over every core of every host per instance; wait = duration - wire. Per class, ms per step."""
    if host_names is not None and len(host_names) != len(extracts):
        raise ValueError(f"{len(host_names)} host names for {len(extracts)} extracts")
    cores: dict[str, dict] = {}
    for i, e in enumerate(extracts):
        h = host_names[i] if host_names else f"h{i}"
        for c, v in e["cores"].items():
            key = f"{h}{c.replace('/device:TPU:', '/tpu')}"
            if key in cores:      # two inputs with one host label: one would silently overwrite the other
                raise ValueError(f"duplicate core {key!r}: host labels must be unique per input")
            cores[key] = v
    if not cores:
        return {"error": "no cores"}
    assert len(cores) == sum(len(e["cores"]) for e in extracts)
    n_exec = min(len(v["execs"]) for v in cores.values())
    n_exec_all = sorted({len(v["execs"]) for v in cores.values()})
    # instance table: key (j, name, occ) -> {core: dur}
    inst: dict[tuple, dict[str, int]] = defaultdict(dict)
    cls_of: dict[str, str] = {}
    shape_of_cls: dict[str, Counter] = defaultdict(Counter)
    for c, v in cores.items():
        for j, rows in enumerate(v["execs"][-n_exec:]):        # align on the LAST n_exec executions
            occ: Counter = Counter()
            for name, cls, shp, dur in rows:
                inst[(j, name, occ[name])][c] = dur
                occ[name] += 1
                cls_of[name] = cls
                shape_of_cls[cls][shp] += 1
    ncores = len(cores)
    host_of = {c: c.split("/")[0] for c in cores}
    per_class: dict[str, dict] = {}
    incomplete = 0
    for (j, name, o), per in inst.items():
        cls = cls_of[name]
        d = per_class.setdefault(cls, {"n": 0, "op": defaultdict(float), "wait": defaultdict(float), "wire": 0.0,
                                       "argmin_host": Counter(), "wait_frac": []})
        if len(per) < ncores:
            incomplete += 1
        w = min(per.values())
        d["n"] += 1
        d["wire"] += w
        for c, x in per.items():
            d["op"][c] += x
            d["wait"][c] += x - w
        d["argmin_host"][host_of[min(per, key=per.get)]] += 1
        mean = sum(per.values()) / len(per)
        d["wait_frac"].append((mean - w) / mean if mean else 0.0)
    ps = 1e-9 / steps     # ps -> ms per step
    res = {}
    for cls, d in sorted(per_class.items()):
        ops = [d["op"][c] for c in cores]
        waits = [d["wait"][c] for c in cores]
        wf = sorted(d["wait_frac"])
        res[cls] = {"per_step": d["n"] / steps, "shapes": dict(shape_of_cls[cls].most_common(3)),
                    "op_ms_per_step": statistics.mean(ops) * ps, "op_ms_per_step_max_core": max(ops) * ps,
                    "wire_ms_per_step": d["wire"] * ps,
                    "wait_ms_per_step": statistics.mean(waits) * ps, "wait_ms_per_step_max_core": max(waits) * ps,
                    "wait_ms_per_step_min_core": min(waits) * ps,
                    "wire_us_per_op": d["wire"] / d["n"] * 1e-6 if d["n"] else None,
                    "op_us_per_op_mean": statistics.mean(ops) / d["n"] * 1e-6 if d["n"] else None,
                    "wait_share_p50": wf[len(wf) // 2] if wf else None,
                    "straggler_host_counts": dict(d["argmin_host"].most_common())}
    tot = {k: sum(r[k] for r in res.values()) for k in ("op_ms_per_step", "wire_ms_per_step", "wait_ms_per_step")}
    win = statistics.mean(sum(v["windows_ps"][-n_exec:]) for v in cores.values()) * ps
    how: dict[str, Counter] = defaultdict(Counter)
    roots: Counter = Counter()
    for e in extracts:
        for c, v in (e.get("label_how") or {}).items():
            how[c].update(v)
        roots.update(e.get("source_roots") or {})
    return {"n_hosts": len(extracts), "n_cores": ncores, "executions_per_core": n_exec,
            "executions_seen": n_exec_all, "steps": steps, "module_ms_per_step": win,
            "incomplete_instances": incomplete, "classes": res, "total": tot,
            "label_how": {c: dict(v) for c, v in sorted(how.items())}, "trace_source_roots": dict(roots.most_common())}


def host_labels(paths: list[str]) -> list[str] | None:
    """One unique label per input: `w-<n>` / `rank<n>` from the path, else the file stem. If two inputs get the same
    label (e.g. hostA/b1.xplane.pb and hostB/b1.xplane.pb), fall back to the full resolved path. None if two inputs
    are the same file (it would count its cores twice)."""
    full = [str(Path(c).resolve()) for c in paths]
    if len(set(full)) != len(full):
        return None
    labels = []
    for c in paths:
        m = re.search(r"(w-\d+|rank\d+)", c)
        labels.append(m.group(1) if m else Path(c).stem)
    return labels if len(set(labels)) == len(labels) else full


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", help="*.xplane.pb (one per host) or cached *.coll-*.json")
    ap.add_argument("--steps", type=int, required=True, help="decode steps covered per core (calls x n_steps)")
    ap.add_argument("--module-re", default="decode")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--by-line", action="store_true", help="class tagged model lines by their # P<n> tag")
    ap.add_argument("--model-dir", default=None, help="--by-line tag source (default: this checkout's ergo_tpu/model;"
                    " give the LAUNCH commit's model dir when re-parsing an old trace)")
    ap.add_argument("--root-model-dir", action="append", default=[], metavar="ROOT=DIR",
                    help="--by-line: model dir of a trace source root (trace_root_line_tags) when ROOT/ergo_tpu/model "
                    "is not on this host")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    xs = [s for s in a.inputs if not s.endswith(".json")]
    caches = [s for s in a.inputs if s.endswith(".json")]
    if xs:
        if a.jobs > 1:
            from multiprocessing import Pool
            with Pool(min(a.jobs, len(xs))) as pool:
                caches += pool.starmap(extract_cached, [(s, a.module_re, a.by_line, a.model_dir) for s in xs])
        else:
            caches += [extract_cached(s, a.module_re, a.by_line, a.model_dir) for s in xs]
    ex = [json.loads(Path(c).read_text(encoding="utf-8")) for c in caches]
    hosts = host_labels(caches)
    if hosts is None:
        print("ERROR the same input is given twice (identical resolved paths)")
        return 2
    r = combine(ex, a.steps, hosts)
    r["arm"] = a.arm
    if a.by_line:
        r["line_tags"] = tags_json(line_tags(Path(a.model_dir) if a.model_dir else None))
        r["line_tags_sha"] = tags_sha(r["line_tags"])     # prefill_m0_decide R2: must equal the bench's (launch commit)
        r["p6_shape_rule"] = P6_SHAPE_RULE
        r["trace_root_line_tags"] = root_line_tags(r.get("trace_source_roots") or {},
                                                   dict(x.split("=", 1) for x in a.root_model_dir))
    if r.get("error"):
        print("ERROR", r["error"])
        return 1
    print(f"{a.arm}: {r['n_hosts']} hosts {r['n_cores']} cores, exec/core {r['executions_seen']}, steps {r['steps']}, "
          f"module {r['module_ms_per_step']:.2f} ms/step, incomplete instances {r['incomplete_instances']}")
    print(f"{'class':<26} {'n/step':>6} {'op':>7} {'wire':>7} {'wait':>7} {'waitmax':>7} {'wire_us':>8}  shapes")
    for cls, x in r["classes"].items():
        print(f"{cls[:26]:<26} {x['per_step']:6.1f} {x['op_ms_per_step']:7.3f} {x['wire_ms_per_step']:7.3f} "
              f"{x['wait_ms_per_step']:7.3f} {x['wait_ms_per_step_max_core']:7.3f} {x['wire_us_per_op']:8.1f}  "
              f"{list(x['shapes'])[:2]} straggler {list(x['straggler_host_counts'].items())[:3]}")
    if a.by_line:
        print(f"label_how {r['label_how']}")
    print(f"trace_source_roots {r['trace_source_roots']}")
    t = r["total"]
    print(f"TOTAL op {t['op_ms_per_step']:.3f} wire {t['wire_ms_per_step']:.3f} wait {t['wait_ms_per_step']:.3f} "
          "ms/step")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
