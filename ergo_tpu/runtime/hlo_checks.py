"""Compiled-HLO admission (group F, DESIGN §6.2): collective counts/axes/payload bytes (per-chip operand size) per
layer, rejection of weight or cache-buffer copies/transposes in the decode loop, f32-operand dot precision lint,
temp-size check.

Pure text parsing (no JAX import): works on `compiled.as_text()` (optimized HLO) and `lowered.as_text()` (StableHLO).
Every violation raises `HloAdmissionError`; the compile step (runtime/compile.py) refuses to run such a program.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Mapping

COLLECTIVE_KINDS = ("all-reduce", "all-gather", "reduce-scatter", "all-to-all", "collective-permute")
_DTYPE_BYTES = {"pred": 1, "s8": 1, "u8": 1, "s16": 2, "u16": 2, "bf16": 2, "f16": 2, "s32": 4, "u32": 4, "f32": 4,
                "s64": 8, "u64": 8, "f64": 8, "f8e4m3fn": 1, "f8e5m2": 1, "s4": 1, "u4": 1}
_SHAPE_RE = re.compile(r"\b([a-z]+[0-9a-z]*)\[([0-9,]*)\]")
_INSTR_RE = re.compile(r"^\s*(?:ROOT\s+)?%?([\w.\-]+)\s*=\s*(.+?)\s+([a-z][a-z0-9\-]*)\((.*)$")


class HloAdmissionError(AssertionError):
    """A compiled program violates the admission rules (DESIGN §6.2)."""


def _shape_bytes(dtype: str, dims: str) -> int:
    n = 1
    for d in dims.split(","):
        if d:
            n *= int(d)
    return n * _DTYPE_BYTES.get(dtype, 4)


def _result_bytes(result_type: str) -> int:
    return sum(_shape_bytes(dt, dims) for dt, dims in _SHAPE_RE.findall(result_type))


def _group_size(rest: str) -> int | None:
    m = re.search(r"replica_groups=mesh\[([^\]]*)\]\s*\{([^}]*)\}", rest)
    if m:
        sizes = dict((k.strip("' "), int(v)) for k, v in (kv.split("=") for kv in m.group(1).split(",") if "=" in kv))
        axes = [a.strip("' ") for a in m.group(2).split(",") if a.strip("' ")]
        n = 1
        for a in axes:
            n *= sizes.get(a, 1)
        return n
    m = re.search(r"replica_groups=\[(\d+),(\d+)\]<=", rest)
    if m:
        return int(m.group(2))
    m = re.search(r"replica_groups=\{\{([^}]*)\}", rest)
    if m:
        return len([x for x in m.group(1).split(",") if x.strip()])
    m = re.search(r"source_target_pairs=\{([^}]*(?:\}[^}]*)*)\}", rest)
    if m:
        return None
    return None


def _axes(rest: str) -> tuple[str, ...] | None:
    m = re.search(r"replica_groups=mesh\[[^\]]*\]\s*\{([^}]*)\}", rest)
    if m:
        return tuple(a.strip("' ") for a in m.group(1).split(",") if a.strip("' "))
    return None


def _top_level_tuple(t: str) -> list[str] | None:
    """Elements of a tuple type `(a, (b, c), d)` at depth 1, or None if `t` is not a tuple."""
    t = t.strip()
    if not t.startswith("("):
        return None
    out, depth, cur = [], 0, ""
    for ch in t[1:]:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [x.strip() for x in out]


def _operand_bytes(kind: str, rtype: str, args: str, group: int | None, is_async: bool) -> tuple[int, str]:
    """Per-chip payload (operand) bytes of one collective and how it was derived.

    1. typed operands in the instruction (`all-gather(f32[1,8]{1,0} %x)`): their sizes;
    2. async `-start` with a tuple result (operand(s), result(s)[, context]): the first tuple element;
    3. otherwise from the result: all-reduce / all-to-all / collective-permute = result, all-gather = result / group,
       reduce-scatter = result x group."""
    typed = _SHAPE_RE.findall(args.split(")")[0])
    if typed:
        return sum(_shape_bytes(dt, d) for dt, d in typed), "operands"
    elems = _top_level_tuple(rtype)
    if is_async and elems:
        return _result_bytes(elems[0]), "start tuple[0]"
    rb = _result_bytes(rtype)
    g = group or 1
    if kind == "all-gather":
        return rb // g, "result / group"
    if kind == "reduce-scatter":
        return rb * g, "result x group"
    return rb, "result"


def _payload_dtypes(rtype: str, args: str, is_async: bool) -> tuple[str, ...]:
    """Element types of the collective's payload: the typed operands, else EVERY element of the result type.

    Review fix (day-0 review:0 #1): for an async combined `(f32[8], bf16[8]) all-reduce-start(%a, %b)` only tuple[0]
    was read, so a bf16 reducer passed the f32-only rule. Reading the whole result is a superset (operands and
    results of a reduction share dtypes; context scalars are integers, which the reducer rule allows)."""
    typed = _SHAPE_RE.findall(args.split(")")[0])
    if not typed:
        typed = _SHAPE_RE.findall(rtype)
    return tuple(sorted({dt for dt, _ in typed}))


def collective_summary(hlo_text: str) -> list[dict]:
    """One dict per collective instruction: {name, kind, bytes, result_bytes, bytes_from, group_size, axes, async,
    dtypes}.

    `bytes` is the per-chip PAYLOAD (operand size: what the chip contributes; the M1 collective tables are indexed by
    it), `result_bytes` the instruction's result type (for an async `-start` the whole tuple: operand + result +
    context). Review fix: `bytes` used to be the result size, so reduce-scatters were understated by the group size
    and async all-gathers counted operand + result."""
    out: list[dict] = []
    for line in hlo_text.splitlines():
        m = _INSTR_RE.match(line)
        if not m:
            continue
        name, rtype, op, rest = m.groups()
        is_async = False
        kind = op
        if op.endswith("-start"):
            kind, is_async = op[: -len("-start")], True
        elif op.endswith("-done"):
            continue
        if kind not in COLLECTIVE_KINDS:
            continue
        group = _group_size(rest)
        payload, how = _operand_bytes(kind, rtype, rest, group, is_async)
        out.append({"name": name, "kind": kind, "bytes": payload, "result_bytes": _result_bytes(rtype),
                    "bytes_from": how, "group_size": group, "axes": _axes(rest), "async": is_async,
                    "dtypes": _payload_dtypes(rtype, rest, is_async)})
    return out


def count_collectives(summary: list[dict]) -> Counter:
    """Counter keyed by (kind, group_size)."""
    return Counter((s["kind"], s["group_size"]) for s in summary)


def check_collectives(summary: list[dict], expected: Mapping) -> None:
    """`expected` maps `kind` or `(kind, group_size)` to an exact count; kinds not listed must not appear unless
    `expected` contains the key "allow_other" set to True."""
    got = count_collectives(summary)
    by_kind = Counter(s["kind"] for s in summary)
    errs = []
    keys = set()
    for key, n in expected.items():
        if key == "allow_other":
            continue
        if isinstance(key, tuple):
            have = got.get(key, 0)
            keys.add(key)
        else:
            have = by_kind.get(key, 0)
            keys.update(k for k in got if k[0] == key)
        if have != n:
            errs.append(f"{key}: expected {n}, found {have}")
    if not expected.get("allow_other", False):
        for k, n in got.items():
            if k not in keys and k[0] not in expected:
                errs.append(f"unexpected collective {k} x{n}")
    if errs:
        raise HloAdmissionError("collective admission failed: " + "; ".join(errs))


def _norm_shape(s) -> str:
    if isinstance(s, str):
        return s.replace(" ", "")
    dtype, shape = s
    return f"{dtype}[{','.join(str(int(d)) for d in shape)}]"


def check_no_weight_copies(hlo_text: str, param_names: Iterable, *, min_bytes: int = 1 << 20) -> None:
    """Reject `copy` / `transpose` instructions whose result is one of the protected buffers.

    `param_names`: protected LOCAL buffer shapes (per-device, as in the partitioned HLO), each an HLO shape string
    such as "bf16[4,128,32]" or a `(dtype, shape)` tuple (weights and `[B, S, D]` / `[B, W, D]` cache buffers).
    Buffers below `min_bytes` are ignored (small replicated vectors are legitimately copied).
    """
    bad = [f"{c['op']} {c['name']} -> {c['hit']}" for c in buffer_copies(hlo_text, param_names, min_bytes=min_bytes)]
    if bad:
        raise HloAdmissionError("weight/cache buffer copies: " + "; ".join(bad[:10]))


def buffer_copies(hlo_text: str, param_names: Iterable, *, min_bytes: int = 1 << 20) -> list[dict]:
    """Every instruction check_no_weight_copies rejects (same match: `copy` / `transpose` / `copy-start` whose result
    is a protected shape of >= min_bytes), in text order: {"op", "name", "hit" (sorted matched shapes), "result" (the
    result type as printed, layout included), "operand_op" / "operand_type" (the defining instruction of the first
    operand, when it is in the text), + the context of hlo_instructions: "computation", "where" (entry / loop / other:
    once per call vs once per decode step), "in_fusion", "op_name" (JAX source tail: k vs v, dot vs gather),
    "consumers" (first 3 "op name" users)}. KV1 layout (notes/kv1-layout-handover.md): the result / operand layouts
    say which physical form the compiler moved the ring into. Exact-shape match only: a relayout whose result has
    permuted dims, or one done by a fusion, is NOT here (ring_layout_census reads those)."""
    protected = {_norm_shape(p) for p in param_names}
    protected = {p for p in protected if _result_bytes(p) >= min_bytes}
    insts = hlo_instructions(hlo_text)
    hits = [(i, sorted({f"{dt}[{dims}]" for dt, dims in _SHAPE_RE.findall(i["result"])} & protected))
            for i in insts if i["op"] in ("copy", "transpose", "copy-start")]
    index = _index(insts) if any(h for _, h in hits) else ({}, {})
    return [dict(_context(i, index), hit=h) for i, h in hits if h]


_OPERAND_RE = re.compile(r"%([\w.\-]+)")
_TYPED_RE = re.compile(r"\b([a-z]+[0-9a-z]*)\[([0-9,]*)\](\{[^}]*\})?")
_HEADER_RE = re.compile(r"^\s*(ENTRY\s+)?%?([\w.\-]+)\s*\(.*->.*\{\s*$")
_CALLS_RE = re.compile(r"\b(calls|body|condition|to_apply|true_computation|false_computation)=%?([\w.\-]+)")
_BRANCHES_RE = re.compile(r"\bbranch_computations=\{([^}]*)\}")
_OPNAME_RE = re.compile(r'op_name="([^"]*)"')


def hlo_instructions(hlo_text: str) -> list[dict]:
    """Every instruction of an HLO module text, in text order: {"name", "op", "result" (type as printed), "operands"
    (instruction names, in order), "op_name" (metadata), "computation", "in_fusion" (the computation is reached
    through a fusion's calls=: the value is not materialized), "where" ("entry": once per program call; "loop":
    inside a while body / condition, i.e. once per decode step; "other": reducers etc.; "" without computation
    headers, e.g. a bare instruction list)}."""
    comp, comps, rows = "", {}, []
    callers: dict[str, tuple[str, str, str]] = {}               # callee -> (caller computation, relation, caller op)
    for line in hlo_text.splitlines():
        m = _INSTR_RE.match(line)
        if not m:
            h = _HEADER_RE.match(line)
            if h:
                comp = h.group(2)
                comps[comp] = bool(h.group(1))
            continue
        name, rtype, op, rest = m.groups()
        refs = set()
        for rel, callee in _CALLS_RE.findall(rest):
            callers.setdefault(callee, (comp, rel, op))
            refs.add(callee)
        for b in _BRANCHES_RE.findall(rest):
            for callee in (x.strip().lstrip("%") for x in b.split(",") if x.strip()):
                callers.setdefault(callee, (comp, "branch", op))
                refs.add(callee)
        meta = _OPNAME_RE.search(rest)
        rows.append({"name": name, "op": op, "result": rtype.strip(), "computation": comp,
                     "operands": [o for o in _OPERAND_RE.findall(rest.split("metadata=")[0]) if o not in refs],
                     "op_name": meta.group(1) if meta else None})
    ctx: dict[str, tuple[bool, str]] = {}

    def where(c: str) -> tuple[bool, str]:
        if c not in ctx:
            ctx[c] = (False, "")                                  # also the cycle guard / no headers
            if comps.get(c):
                ctx[c] = (False, "entry")
            elif c in callers:
                parent, rel, op = callers[c]
                fused, w = where(parent)
                ctx[c] = (fused or (rel == "calls" and op == "fusion"),
                          "loop" if rel in ("body", "condition") or w == "loop" else (w if rel in ("calls", "branch")
                                                                                       else "other"))
            elif c:
                ctx[c] = (False, "other")
        return ctx[c]
    for r in rows:
        r["in_fusion"], r["where"] = where(r["computation"])
    return rows


def _index(insts: list[dict]) -> tuple[dict, dict]:
    by_name, users = {}, {}
    for x in insts:
        by_name[x["name"]] = x
        for o in x["operands"]:
            users.setdefault(o, []).append(f"{x['op']} {x['name']}")
    return by_name, users


def _context(i: dict, index: tuple[dict, dict]) -> dict:
    """The readout fields of one instruction (buffer_copies / ring_layout_census rows)."""
    by_name, users = index
    d = by_name.get(i["operands"][0]) if i["operands"] else None
    return {"op": i["op"], "name": i["name"], "result": i["result"][:120],
            "operand_op": d["op"] if d else None, "operand_type": d["result"][:120] if d else None,
            "computation": i["computation"], "where": i["where"], "in_fusion": i["in_fusion"],
            "op_name": (i["op_name"] or "")[-100:] or None, "consumers": users.get(i["name"], [])[:3]}


def _physical(dims: str, layout: str | None) -> tuple[int, ...]:
    """Dims of a typed shape in physical major-to-minor order (layout = the printed {minor_to_major[:tiling]}; none
    printed -> row-major), size-1 dims dropped (they do not move bytes)."""
    d = [int(x) for x in dims.split(",") if x]
    order = list(range(len(d)))
    if layout:
        m2m = [int(x) for x in layout.strip("{}").split(":")[0].split(",") if x.strip()]
        if sorted(m2m) == order:
            order = m2m[::-1]
    return tuple(d[j] for j in order if d[j] != 1)


_VIEW_OPS = ("parameter", "bitcast", "reshape", "tuple", "constant")


def ring_layout_census(hlo_text: str, param_names: Iterable, *, min_bytes: int = 1 << 20) -> dict:
    """KV1 layout readout (not an admission check): every value whose type is a protected buffer up to the ORDER of
    its dims (same dtype, same multiset of non-1 dims, >= min_bytes) held in a physical form other than the native
    one. Native = the major-to-minor dim order of the ENTRY parameters of a protected shape (row-major when there is
    none), applied to every protected shape of the same rank. This sees what buffer_copies cannot: a transpose to
    [B, D, W] / [W, B, D] (permuted result dims) and a relayout done by any op (fusion, gather, ...), not only copy /
    transpose. View ops (parameter / bitcast / reshape / tuple / constant) are skipped: they move no bytes.
    -> {"native": sorted forms, "materialized": [rows of values outside fusions: written to memory],
        "in_fusion": [rows inside fused computations: a relayout folded into a fusion]}; rows as in buffer_copies."""
    prot: dict[tuple[str, tuple[int, ...]], list[tuple[int, ...]]] = {}
    for p in {_norm_shape(p) for p in param_names}:
        if _result_bytes(p) < min_bytes:
            continue
        dt, dims = _SHAPE_RE.match(p).groups()
        nd = tuple(int(x) for x in dims.split(",") if x and int(x) != 1)
        prot.setdefault((dt, tuple(sorted(nd))), []).append(nd)
    insts = hlo_instructions(hlo_text)
    perms: dict[int, set[tuple[int, ...]]] = {}
    for i in insts:
        if i["op"] != "parameter" or i["where"] not in ("entry", "") or i["in_fusion"]:
            continue
        m = _TYPED_RE.match(i["result"])
        if not m or i["result"].startswith("("):
            continue
        dt, dims, lay = m.groups()
        nd = tuple(int(x) for x in dims.split(",") if x and int(x) != 1)
        if nd not in prot.get((dt, tuple(sorted(nd))), []):
            continue
        ph = list(_physical(dims, lay))
        idx = list(range(len(nd)))
        perm = []
        for s in ph:                                             # logical index of each physical dim (sizes repeat:
            j = next(j for j in idx if nd[j] == s)               # first unused one)
            idx.remove(j)
            perm.append(j)
        perms.setdefault(len(nd), set()).add(tuple(perm))
    native = {k: {tuple(nd[j] for j in pm) for nd in v for pm in (perms.get(len(nd)) or {tuple(range(len(nd)))})}
              for k, v in prot.items()}
    out = {"native": sorted(f"{k[0]}[{','.join(map(str, f))}]" for k, v in native.items() for f in v),
           "materialized": [], "in_fusion": []}
    for i in insts:
        if i["op"] in _VIEW_OPS or i["result"].startswith("("):
            continue
        m = _TYPED_RE.match(i["result"])
        if not m:
            continue
        dt, dims, lay = m.groups()
        key = (dt, tuple(sorted(int(x) for x in dims.split(",") if x and int(x) != 1)))
        if key not in native or _physical(dims, lay) in native[key]:
            continue
        out["in_fusion" if i["in_fusion"] else "materialized"].append(i)
    index = _index(insts)
    for k in ("materialized", "in_fusion"):
        out[k] = [_context(i, index) for i in out[k]]
    return out


def buffer_reads(hlo_text: str, buffers: Iterable, ops: Iterable[str] = ("gather", "dynamic-slice", "copy")) -> dict:
    """Compiled-HLO census of the instructions of `ops` whose FIRST operand is one of `buffers` (shapes as in
    check_no_weight_copies: per-device "bf16[16,512,128]" or (dtype, shape)): {op: {"n": count, "bytes": result bytes
    summed}} (audit 2026-12-03 #7: the per-layer KV ring take is a gather of the [B, W, D] cache). Operand shapes are
    resolved through the module's instruction / parameter names (unique per module, fused computations included)."""
    want = {_norm_shape(p) for p in buffers}
    ops = tuple(ops)
    shape_of: dict[str, str] = {}
    hits = []
    for line in hlo_text.splitlines():
        m = _INSTR_RE.match(line)
        if not m:
            continue
        name, rtype, op, rest = m.groups()
        sh = _SHAPE_RE.search(rtype)
        if sh:
            shape_of[name] = f"{sh.group(1)}[{sh.group(2)}]"
        if op in ops:
            first = _OPERAND_RE.search(rest)
            if first:
                hits.append((op, first.group(1), rtype))
    out = {op: {"n": 0, "bytes": 0} for op in ops}
    for op, operand, rtype in hits:
        if shape_of.get(operand) in want:
            out[op]["n"] += 1
            out[op]["bytes"] += _result_bytes(rtype)
    return out


_STABLEHLO_DOT = re.compile(r"stablehlo\.(dot_general|convolution|dot)\b(.*)$")


def check_dot_precision(hlo_or_stablehlo_text: str) -> None:
    """Reject any dot_general / convolution with an f32 operand at DEFAULT precision (DESIGN §2.5).

    StableHLO (`lowered.as_text()`): operand types are in the trailing signature. Optimized HLO: operands are untyped,
    so the check uses the instruction's typed operands when present (`dot(f32[..] %a, ...)`)."""
    bad = []
    for line in hlo_or_stablehlo_text.splitlines():
        m = _STABLEHLO_DOT.search(line)
        if m:
            sig = line.rsplit(":", 1)[-1]
            ins = sig.split("->")[0]
            f32_operand = "xf32>" in ins or "<f32>" in ins
            highest = re.search(r"precision\s*=\s*\[\s*HIGHEST\s*,\s*HIGHEST\s*\]", line) is not None
            if f32_operand and not highest:
                bad.append(line.strip()[:160])
            continue
        mi = _INSTR_RE.match(line)
        if mi and mi.group(3) in ("dot", "convolution"):
            args = mi.group(4)
            typed = _SHAPE_RE.findall(args.split(")")[0])
            if any(dt == "f32" for dt, _ in typed) and "operand_precision={highest,highest}" not in args:
                bad.append(line.strip()[:160])
    if bad:
        raise HloAdmissionError(f"{len(bad)} f32-operand dot(s) at DEFAULT precision: " + " | ".join(bad[:5]))


def check_temp_size(memory_stats, limit_bytes: int) -> None:
    temp = int(getattr(memory_stats, "temp_size_in_bytes", 0) or 0)
    if temp > limit_bytes:
        raise HloAdmissionError(f"temp {temp} B > activation reserve {limit_bytes} B")


def summarize(summary: list[dict]) -> dict:
    """Compact receipt form: {"all-reduce/32": {"count": n, "bytes": total, "result_bytes": total}, ...}.

    "bytes" = summed per-chip PAYLOAD (operand) bytes, one definition for every kind (comparable with the M1 tables);
    "result_bytes" = summed result-type bytes (async starts include operand + result + context)."""
    out: dict[str, dict] = {}
    for s in summary:
        k = f"{s['kind']}/{s['group_size']}"
        e = out.setdefault(k, {"count": 0, "bytes": 0, "result_bytes": 0})
        e["count"] += 1
        e["bytes"] += s["bytes"]
        e["result_bytes"] += s.get("result_bytes", s["bytes"])
    return out


# ---- CC0 census (PLAN §2 CC0; DR#10, DR#11, DR#19, DR#6) -------------------------------------------------------
REDUCER_KINDS = ("all-reduce", "reduce-scatter")
_FLOAT_DTYPES = {"bf16", "f16", "f32", "f64", "f8e4m3fn", "f8e5m2", "f8e4m3", "f8e4m3fnuz", "f8e5m2fnuz", "f8e3m4"}
MAX_ALL_GATHER_BYTES = 4 << 20            # DR#19: a weight all-gather >= 4 MiB per chip is an implicit reshard
ROUNDING_OPS = ("reduce-precision", "convert")
_FATAL_LOG_PATTERNS = ("Involuntary full rematerialization",)      # DR#15, PB xla-009


def check_reducer_dtypes(summary: list[dict], *, allowed: Iterable[str] = ("f32", "f64")) -> None:
    """Every floating-point reduction collective (all-reduce / reduce-scatter) must reduce in f32 (DR#19: bf16
    partial all-reduces from a contraction-dim sharding). Integer / pred reducers are exact and allowed."""
    allowed = set(allowed)
    bad = [f"{s['kind']} {s['name']} {'/'.join(s.get('dtypes') or ())}" for s in summary
           if s["kind"] in REDUCER_KINDS and any(dt in _FLOAT_DTYPES and dt not in allowed
                                                  for dt in (s.get("dtypes") or ()))]
    # fail closed (review:0 #1): a reducer whose dtypes could not be parsed is not evidence of an f32 reduction
    bad += [f"{s['kind']} {s['name']} <no dtypes parsed>" for s in summary
            if s["kind"] in REDUCER_KINDS and not s.get("dtypes")]
    if bad:
        raise HloAdmissionError(f"{len(bad)} non-f32 floating reducer(s): " + "; ".join(bad[:8]))


def check_all_gather_bytes(summary: list[dict], max_bytes: int = MAX_ALL_GATHER_BYTES) -> None:
    """No all-gather whose per-chip operand is >= `max_bytes` (DR#19: implicit weight all-gathers)."""
    bad = [f"{s['name']} {s['bytes']} B" for s in summary if s["kind"] == "all-gather" and s["bytes"] >= max_bytes]
    if bad:
        raise HloAdmissionError(f"{len(bad)} all-gather operand(s) >= {max_bytes} B: " + "; ".join(bad[:8]))


def count_ops(hlo_text: str, ops: Iterable[str] = ROUNDING_OPS) -> dict[str, int]:
    """Instruction count per opcode over the whole module (fused computations included)."""
    want = set(ops)
    c: Counter = Counter()
    for line in hlo_text.splitlines():
        m = _INSTR_RE.match(line)
        if m and m.group(3) in want:
            c[m.group(3)] += 1
    return {op: int(c.get(op, 0)) for op in want}


def count_lowered_rounding(lowered_text: str) -> int:
    """`stablehlo.reduce_precision` ops in a LOWERED (pre-optimization) module text: the model's explicit bf16 rounding
    points (layers.up / rnd), before XLA fusion can duplicate them (audit 2026-12-03 #13, programs.ROUNDING_PINS)."""
    return lowered_text.count("stablehlo.reduce_precision")


def _within(have: int, spec) -> bool:
    if isinstance(spec, Mapping):
        return spec.get("min", -1) <= have <= spec.get("max", 1 << 62)
    if isinstance(spec, (tuple, list)):
        lo, hi = spec
        return lo <= have <= hi
    return have == int(spec)


def check_op_counts(counts: Mapping[str, int], expected: Mapping) -> None:
    """`expected` maps an opcode to an exact count, a `(lo, hi)` range or `{"min": n, "max": m}` (DR#10: a program
    that silently lost its bf16 roundings has fewer reduce-precision ops than layers x per-layer)."""
    errs = [f"{op}: expected {spec}, found {counts.get(op, 0)}" for op, spec in expected.items()
            if not _within(int(counts.get(op, 0)), spec)]
    if errs:
        raise HloAdmissionError("rounding census failed: " + "; ".join(errs))


_ALIAS_RE = re.compile(r"\{[\d,\s]*\}:\s*\((\d+),")


def aliased_params(hlo_text: str) -> list[int]:
    """Entry parameter numbers listed in the module's `input_output_alias={...}` (donated + reused buffers)."""
    i = hlo_text.find("input_output_alias={")
    if i < 0:
        return []
    j, depth = i + len("input_output_alias="), 0
    for k in range(j, len(hlo_text)):
        ch = hlo_text[k]
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return sorted({int(x) for x in _ALIAS_RE.findall(hlo_text[j:k + 1])})
    return []


def check_donation(alias_bytes: int | None, donated_bytes: int, *, n_aliased: int | None = None,
                   n_donated: int | None = None) -> None:
    """The donated arguments (KV state, DR#6: no room for a 4.4 GB copy) must be aliased to outputs: the program's
    alias bytes (memory_analysis, per device) cover the donated per-device bytes, and (when known) at least as many
    entry params are aliased as donated leaves."""
    errs = []
    if donated_bytes and (alias_bytes is None or alias_bytes < donated_bytes):
        errs.append(f"alias {alias_bytes} B < donated {donated_bytes} B")
    if n_donated and n_aliased is not None and n_aliased < n_donated:
        errs.append(f"{n_aliased} aliased params < {n_donated} donated leaves")
    if errs:
        raise HloAdmissionError("donation census failed (state copied, not donated): " + "; ".join(errs))


def check_compile_log(text: str) -> None:
    """Fatal compile-log lines (DR#15: 'Involuntary full rematerialization' preceded the multi-host halts)."""
    hits = [ln.strip()[:200] for ln in text.splitlines() if any(p in ln for p in _FATAL_LOG_PATTERNS)]
    if hits:
        raise HloAdmissionError(f"fatal compile log line(s): {' | '.join(hits[:3])}")


def census(hlo_text: str, summary: list[dict] | None = None) -> dict:
    """Observed census of one compiled program (always recorded in the receipt, asserted only where expected)."""
    summary = collective_summary(hlo_text) if summary is None else summary
    reducers = sorted({dt for s in summary if s["kind"] in REDUCER_KINDS for dt in (s.get("dtypes") or ())})
    ags = [s["bytes"] for s in summary if s["kind"] == "all-gather"]
    return {"collectives": {k: v["count"] for k, v in summarize(summary).items()}, "reducer_dtypes": reducers,
            "max_all_gather_bytes": max(ags) if ags else 0, "ops": count_ops(hlo_text),
            "aliased_params": len(aliased_params(hlo_text))}
