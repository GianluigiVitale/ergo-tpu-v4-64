"""Track mxfp8-rs1 (2026-12-04): WHICH side deviates and WHERE when production (glue bundle on) and a single-flag-off
variant disagree at decode b16 under rs1 (bsmx: mxfp8_input_kernel false, bsrg: moe_row_gather false, same lanes).
DIAGNOSTIC (kind "measurement"): nothing is judged against an oracle; `diagnosis` names the branch of the decision
tree (notes/mxfp8-rs1-handover.md (unpublished)), `ok` only says the probe itself is sound.

Arms: "prod" = the launched programs, plus one arm per entry of `variants` (default [{"mxfp8_input_kernel": false},
{"moe_row_gather": false}]; layout-neutral overrides, decode_bench.variant_programs, same weights). Per arm:
  plain: (`plain`, default true) greedy decode of the rows with the arm's ordinary decode[b] (repro of the bisect:
         `plain_repro`, and the transparency reference of the probe stream);
  probe: the same stream through a GATE-ONLY probe program (programs._decode_body(qdq_probe={"other": probe_other}),
         runtime/mxfp8_probe.py; production programs never trace it): per decode step and MoE layer, row checksums of
         xf, router idx / wt, the qdq the program used (xq), the Pallas kernel qdq (xk) and the XLA qdq (xx) of the
         SAME xf (the side the arm does not use is computed only with probe_other), the chip-local expert GEMM rows
         (yp), C2 payload (pay) and shared partial (sp), the C2 psum result (comb), expert_norm rows (en), yn, the MoE
         output (f) and the layer residual (h); and the full xf / xk / xx [L_moe, b, H] of each call's first step.
Rows: bucket `b` (default the largest decode bucket), row i decodes prompt i % n_prompts (fill_lanes), lanes rotated
by one (`permute_lanes`, default true: variant_parity's parity_lanes, the bisect's lane order). Prefill: the
production prefill programs for every arm (`prefill` "production", default: identical start state by construction;
"own": each arm's own prefill, like variant_parity). `steps_per_call` (default 1: every decode step is captured in
full; N = decode_steps_per_call: full arrays of each call's first step only, checksums of every step).

Host analysis (rank 0):
  qdq_exact[arm][side]: every captured xk / xx vs the exact numpy MXFP8 qdq of the captured xf
      (reference/mxfp.mxfp8_qdq_np, RNE to bf16): mismatch count, per-layer counts, first (step, layer, row, col,
      xf, got, want);
  divergence[variant]: production vs that arm, checksums in data-flow order (step, then layer, then ORDER): the FIRST
      differing (step, layer, tensor) and its rows, the first step/layer of every tensor, and at that point (if it is
      a captured step) the full-array diff of xf / xk / xx; divergence_between_variants likewise for variant pairs;
  integrity: host row checksums of the captured full arrays == the device checksums (probe self-consistency);
  tokens: plain_repro (prod vs variant, plain programs), probe_repro, transparency (probe == plain per arm);
  self_test: a 1-ulp flip of one captured qdq element must be flagged by the host comparator (must-FAIL control).
  diagnosis: kernel_inexact | xla_qdq_inexact | both_qdq_inexact | upstream_xf | moe_chip_partials | c2_psum |
      moe_tail | residual_tail | router | qdq_differs_on_equal_xf | no_divergence_in_probe (see the handover).
Files (rank 0, <run_dir>): mxfp8_probe.npz (per arm: ck, ckc, tokens; full arrays of `save_full_calls`, default [0]),
mxfp8_probe_hlo/<program>.<arm>.hlo.txt.gz (`dump_hlo`: "plain" (default) = the optimized HLO of decode_b<b> of every
arm, "all" = also the probe programs, false = none; sha256 + bytes in the result).

Needs the model: `ergo launch --mode gate:mxfp8_probe --gate-json @configs/diag_mxfp8_rs1.json` (handover)."""
from __future__ import annotations

import contextlib
import functools
import gzip
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True
DEFAULT_VARIANTS = ({"mxfp8_input_kernel": False}, {"moe_row_gather": False})
NPZ_NAME = "mxfp8_probe.npz"
HLO_DIR = "mxfp8_probe_hlo"
# data-flow order inside one MoE layer (REP + CHIP of runtime/mxfp8_probe.py); "c:" = chip-local
ORDER = ("xf", "idx", "wt", "xq", "xk", "xx", "c:yp", "c:pay", "c:sp", "comb", "en", "yn", "f", "h")
DIAG = {"xf": "upstream_xf", "idx": "router", "wt": "router", "xq": "qdq_differs_on_equal_xf",
        "xk": "qdq_differs_on_equal_xf", "xx": "qdq_differs_on_equal_xf", "c:yp": "moe_chip_partials",
        "c:pay": "moe_chip_partials", "c:sp": "moe_chip_partials", "comb": "c2_psum", "en": "moe_tail",
        "yn": "moe_tail", "f": "moe_tail", "h": "residual_tail"}


def _db():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("decode_bench")


# ------------------------------------------------------------------------------------------------ spec
def resolve(spec: dict, rt) -> dict:
    variants = [dict(v) for v in (spec.get("variants") or DEFAULT_VARIANTS)]
    if not variants or any(not v for v in variants):
        raise ValueError("mxfp8_probe: `variants` must be a non-empty list of non-empty override dicts")
    b = int(spec.get("b", max(rt.decode_lane_buckets)))
    if b not in rt.decode_lane_buckets:
        raise ValueError(f"mxfp8_probe: b {b} not in runtime.decode_lane_buckets {rt.decode_lane_buckets}")
    n_per = int(spec.get("steps_per_call", 1))
    if not 1 <= n_per <= int(rt.decode_steps_per_call):
        raise ValueError(f"mxfp8_probe: steps_per_call {n_per} not in [1, {rt.decode_steps_per_call}]")
    sp = {"variants": variants, "b": b, "n_prompts": int(spec.get("n_prompts", 8)), "n_new": int(spec.get("n_new", 32)),
          "steps_per_call": n_per, "probe_other": bool(spec.get("probe_other", True)),
          "plain": bool(spec.get("plain", True)), "permute_lanes": bool(spec.get("permute_lanes", True)),
          "prefill": str(spec.get("prefill", "production")), "dump_hlo": spec.get("dump_hlo", "plain"),
          "save_full_calls": [int(x) for x in spec.get("save_full_calls", [0])],
          "max_report": int(spec.get("max_report", 16))}
    if sp["prefill"] not in ("production", "own"):
        raise ValueError(f"mxfp8_probe: prefill {sp['prefill']!r} not in ('production', 'own')")
    if sp["dump_hlo"] not in ("plain", "all", False, None):
        raise ValueError(f"mxfp8_probe: dump_hlo {sp['dump_hlo']!r} not in ('plain', 'all', false)")
    if sp["n_prompts"] < 1 or sp["n_new"] < 2 or (b > 1 and b < sp["n_prompts"]):
        raise ValueError("mxfp8_probe: n_prompts >= 1, n_new >= 2, b >= n_prompts")
    return sp


def check_static(rt, spec: dict) -> dict:
    sp = resolve(spec, rt)
    for v in sp["variants"]:
        _db().variant_runtime(rt, v)                 # unknown / layout keys raise
    prompts = spec.get("prompts") or spec.get("decode_prompts") or []
    if prompts and max(len(p) for p in prompts[: sp["n_prompts"]]) + sp["n_new"] >= rt.max_seq:
        raise ValueError(f"mxfp8_probe: a prompt + n_new reaches max_seq {rt.max_seq}")
    return sp


def preflight(run: dict) -> None:
    from ergo_tpu.runtime.worker import runtime_config
    run = run or {}
    if (run.get("spec") or {}).get("enabled"):
        raise ValueError("mxfp8_probe: run it on a non-spec launch (the probe decode body has no draft model)")
    check_static(runtime_config(run), dict(run.get("gate") or {}))


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production prefill programs of the prompts and decode[b]; the variant and probe programs compile in the step."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    rt = cfg.runtime
    sp = resolve(spec, rt)
    lens = [len(p) for p in (spec.get("prompts") or spec.get("decode_prompts") or [])][: sp["n_prompts"]] or [64]
    keys = {("decode", sp["b"])} | {("prefill", c) for n in lens for c, _ in plan_prompt_chunks(int(n), rt)}
    return [list(k) for k in sorted(keys)]


# ------------------------------------------------------------------------------------------------ host analysis
def _bits16(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a)).view(np.uint16)


def ref_qdq_bf16(xf) -> np.ndarray:
    """Exact MXFP8 qdq of bf16 xf [..., H] (reference/mxfp.mxfp8_qdq_np), rounded to bf16 as the device returns it."""
    import ml_dtypes

    from ergo_tpu.reference.mxfp import mxfp8_qdq_np
    return mxfp8_qdq_np(np.asarray(xf).astype(np.float32)).astype(ml_dtypes.bfloat16)


def qdq_check(xf, side, rows, *, step: int, layers: list[int]) -> dict:
    """side [L, b, H] vs ref_qdq_bf16(xf) on the live `rows` -> {n, per_layer, first}."""
    ref = ref_qdq_bf16(xf)
    bad = _bits16(side) != _bits16(ref)
    bad[:, [r for r in range(bad.shape[1]) if r not in set(rows)], :] = False
    n = int(bad.sum())
    out = {"n": n, "per_layer": {}, "first": None}
    if n:
        per = bad.sum(axis=(1, 2))
        out["per_layer"] = {int(layers[i]): int(c) for i, c in enumerate(per) if c}
        li, r, c = (int(x) for x in np.argwhere(bad)[0])
        out["first"] = {"step": step, "layer": int(layers[li]), "row": r, "col": c,
                        "xf": float(np.asarray(xf[li, r, c], np.float32)),
                        "got": float(np.asarray(side[li, r, c], np.float32)),
                        "want": float(np.asarray(ref[li, r, c], np.float32)),
                        "got_bits": int(_bits16(side)[li, r, c]), "want_bits": int(_bits16(ref)[li, r, c])}
    return out


def _ck_order(ck, ckc, C: int):
    """[S, L, len(ORDER), b, C] comparable checksums: replicated tensors broadcast over chips."""
    from ergo_tpu.runtime import mxfp8_probe as qp
    S, L, _, b = ck.shape
    chip = np.asarray(ckc).reshape(S, L, len(qp.CHIP), C, b).transpose(0, 1, 2, 4, 3)       # [S, L, NC, b, C]
    cols = []
    for name in ORDER:
        if name.startswith("c:"):
            cols.append(chip[:, :, qp.CHIP.index(name[2:])])
        else:
            cols.append(np.repeat(np.asarray(ck)[:, :, qp.REP.index(name), :, None], C, axis=-1))
    return np.stack(cols, axis=2)


def first_divergence(a: dict, b: dict, layers: list[int], C: int, max_report: int = 16) -> dict:
    """Production-vs-arm checksum comparison in data-flow order over the steps both streams ran, live rows only."""
    S = min(a["ck"].shape[0], b["ck"].shape[0])
    ka, kb = _ck_order(a["ck"][:S], a["ckc"][:S], C), _ck_order(b["ck"][:S], b["ckc"][:S], C)
    live = a["live"][:S] & b["live"][:S]                                                     # [S, b]
    diff = np.any(ka != kb, axis=-1) & live[:, None, None, :]                               # [S, L, T, b]
    out: dict = {"steps": int(S), "equal": not bool(diff.any()), "first": None, "per_tensor": {}}
    if out["equal"]:
        return out
    hit = np.argwhere(diff.any(axis=-1))                                                     # (s, l, t) C-order
    s, l, t = (int(x) for x in hit[0])
    rows = [int(r) for r in np.flatnonzero(diff[s, l, t])]
    out["first"] = {"step": s, "layer": int(layers[l]), "layer_index": l, "tensor": ORDER[t], "rows": rows[:max_report],
                    "n_rows": len(rows),
                    "equal_before_in_layer": [ORDER[j] for j in range(t) if not diff[s, l, j].any()]}
    for j, name in enumerate(ORDER):
        h = np.argwhere(diff[:, :, j].any(axis=-1))
        if h.size:
            out["per_tensor"][name] = {"step": int(h[0][0]), "layer": int(layers[int(h[0][1])])}
    return out


def full_diff(a, b, rows) -> dict:
    """Element diff of two bf16 [b, H] arrays on `rows`."""
    x, y = _bits16(a)[rows], _bits16(b)[rows]
    bad = x != y
    out = {"n": int(bad.sum())}
    if out["n"]:
        r, c = (int(v) for v in np.argwhere(bad)[0])
        fa, fb = np.asarray(a, np.float32)[rows], np.asarray(b, np.float32)[rows]
        out.update(first={"row": int(rows[r]), "col": c, "a": float(fa[r, c]), "b": float(fb[r, c])},
                   max_abs=float(np.max(np.abs(fa - fb)[bad])))
    return out


def tokens_diff(ta: list[list[int]], tb: list[list[int]]) -> dict:
    rows = {}
    for i, (x, y) in enumerate(zip(ta, tb)):
        d = next((j for j, (p, q) in enumerate(zip(x, y)) if p != q), None)
        if d is None and len(x) != len(y):
            d = min(len(x), len(y))
        if d is not None:
            rows[i] = d
    return {"equal": not rows, "rows_first_diff": rows}


def self_test(xf, side, layers) -> dict:
    """Must-FAIL control of the host comparator: side with one element moved by 1 ulp is flagged exactly once."""
    s = np.array(side, copy=True)
    u = s.view(np.uint16)
    u[0, 0, 0] ^= np.uint16(1)
    base = qdq_check(xf, side, list(range(side.shape[1])), step=-1, layers=layers)["n"]
    got = qdq_check(xf, s, list(range(side.shape[1])), step=-1, layers=layers)["n"]
    return {"base": base, "flipped": got, "ok": abs(got - base) == 1}


def integrity(arm: dict, layers: list[int]) -> list[str]:
    """Host row checksums of the captured full arrays == the device checksums of the same steps."""
    from ergo_tpu.runtime import mxfp8_probe as qp
    bad = []
    for s, full in arm["full"].items():
        for name, arr in full.items():
            ti = qp.REP.index(name)
            for li in range(len(layers)):
                host = qp.row_checksum_np(arr[li])
                dev = np.asarray(arm["ck"][s, li, ti])
                if not np.array_equal(host, dev):
                    bad.append(f"step {s} layer {layers[li]} {name}: host checksum != device")
    return bad[:8]


def diagnose(qdq: dict, divergence: dict, plain_repro: dict | None) -> str:
    k = any(v.get("xk", {}).get("n", 0) for v in qdq.values())
    x = any(v.get("xx", {}).get("n", 0) for v in qdq.values())
    if k and x:
        return "both_qdq_inexact"
    if k:
        return "kernel_inexact"
    if x:
        return "xla_qdq_inexact"
    firsts = [d["first"] for d in divergence.values() if d.get("first")]
    if not firsts:
        if plain_repro and any(not r["equal"] for r in plain_repro.values()):
            return "no_divergence_in_probe"
        return "no_divergence"
    f = min(firsts, key=lambda d: (d["step"], d["layer_index"], ORDER.index(d["tensor"])))
    return DIAG[f["tensor"]]


# ------------------------------------------------------------------------------------------------ device
def probe_program(ctx: dict, cfg_a, b: int, other: bool, tag: str):
    """jit(shard_map(_decode_body(qdq_probe=...))) (weights, state, DecodeInput) -> (state, DecodeOutput, probe);
    state donated; compiled through programs.Program (admission + census + receipt)."""
    import jax
    from jax.sharding import PartitionSpec as P

    from ergo_tpu.config import CHIP
    from ergo_tpu.runtime import mxfp8_probe as qp
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.state import DecodeInput, DecodeOutput, SamplerConsts
    model, kvmod = pg.default_model(), pg.default_kv()
    if pg.spec_on(cfg_a):
        raise ValueError("mxfp8_probe: spec decoding weights are not supported (run with spec off)")
    s_specs = pg.state_specs(cfg_a, kvmod)
    rep = P()
    out_specs = (s_specs, DecodeOutput(tokens=rep, counts=rep, finished=rep, finish_reason=rep, health=rep),
                 qp.out_specs(cfg_a, other))
    body = functools.partial(pg._decode_body, cfg_a, model, b, qdq_probe={"other": bool(other)})
    fn = jax.jit(jax.shard_map(body, mesh=ctx["mesh"],
                               in_specs=(model.weight_specs(cfg_a), s_specs, DecodeInput(n_steps=rep, cancel=rep,
                                                                                         lanes=rep),
                                         SamplerConsts(special_mask=P(CHIP))),
                               out_specs=out_specs, check_vma=False), donate_argnums=(1,))
    consts = ctx["executor"].programs.decode[b].consts
    return pg.Program(f"mxfp8_probe_decode_b{b}_{tag}", fn, consts, cfg_a, ctx.get("receipt"))


@contextlib.contextmanager
def _running(ctx: dict, cfg_a, progs_a):
    ex = ctx["executor"]
    old = (ex.cfg, ex.programs)
    ex.cfg, ex.programs = cfg_a, progs_a
    try:
        yield
    finally:
        ex.cfg, ex.programs = old


def lanes_rows(b: int, n_prompts: int, batch_lanes: int, permute: bool) -> tuple[list[int], list[int]]:
    lanes = list(range(b)) if not permute else ([batch_lanes - 1] if b == 1 else list(range(1, b)) + [0])
    return lanes, [i % n_prompts for i in range(b)]


def run_stream(ctx: dict, sp: dict, arm: dict, prompts: list[list[int]], prog, probe: bool) -> dict:
    """Reset, prefill every row, then greedy decode with `prog` (plain decode[b] or the probe program) until n_new
    tokens per row. -> tokens per row, health, and (probe) ck / ckc / live [S, ...] + full arrays per captured step."""
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import programs as pg
    ex, mesh = ctx["executor"], ctx["mesh"]
    cfg_a, rt = arm["cfg"], arm["cfg"].runtime
    b, n_new, n_per = sp["b"], sp["n_new"], sp["steps_per_call"]
    lanes, rows = lanes_rows(b, sp["n_prompts"], rt.batch_lanes, sp["permute_lanes"])
    gates._reset(ex)
    toks, done, health = [], [], []
    pf = _running(ctx, cfg_a, arm["progs"]) if sp["prefill"] == "own" else contextlib.nullcontext()
    with pf:
        for i, r in enumerate(rows):
            out = gates._prefill(ctx, prompts[r], lanes[i], int(min(n_new, rt.max_seq - len(prompts[r]))))
            toks.append([int(pg.read_replicated(out.token))])
            done.append(bool(pg.read_replicated(out.finished)))
            health.append(bool(pg.read_replicated(out.health)))
    n_calls = math.ceil(max(0, n_new - 1) / n_per)
    ck, ckc, live, full = [], [], [], {}
    lead = int(ctx.get("rank", 0) or 0) == 0
    for call in range(n_calls):
        inp = pg.make_decode_input(mesh, cfg_a, lanes=lanes, n_steps=n_per, cancel=[])
        res = prog(ex.weights, ex.state, inp)
        ex.state, out = res[0], res[1]
        tk = pg.read_replicated(out.tokens)
        cnt = pg.read_replicated(out.counts)
        fin = pg.read_replicated(out.finished)
        health.append(bool(pg.read_replicated(out.health)))
        for i in range(b):
            if not done[i]:
                toks[i].extend(int(t) for t in tk[lanes[i], : int(cnt[lanes[i]])])
                done[i] = bool(fin[lanes[i]])
        if probe:
            q = res[2]
            ckc_g = pg.read_gathered(q["ckc"])               # every rank: may be a collective
            if lead:
                ck.append(pg.read_replicated(q["ck"])[:n_per])
                ckc.append(ckc_g[:n_per])
                live.append(np.stack([tk[lanes, s] >= 0 for s in range(n_per)]))
                full[call * n_per] = {k: pg.read_replicated(v) for k, v in q.items() if k not in ("ck", "ckc")}
    gates._reset(ex)
    res = {"tokens": toks, "health": all(health), "lanes": lanes, "rows": rows, "calls": n_calls}
    if probe and lead:
        res.update(ck=np.concatenate(ck), ckc=np.concatenate(ckc), live=np.concatenate(live), full=full)
    return res


def _dump_hlo(ctx: dict, prog, arm_name: str, out_dir: Path) -> dict:
    try:                                 # a persistent-cache hit may carry no HLO text: recorded, not fatal
        txt = prog.compiled.as_text() if prog.compiled is not None else None
    except Exception as e:  # noqa: BLE001
        return {"error": f"as_text: {e!r}"[:300]}
    if not txt:
        return {"error": "no compiled text"}
    data = txt.encode()
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{prog.name}.{arm_name}.hlo.txt.gz"
    p.write_bytes(gzip.compress(data, 6))
    return {"path": str(p), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "n_fusions": txt.count(" fusion("), "n_custom_calls": txt.count("custom-call(")}


def run_gate(ctx: dict) -> dict:
    from ergo_tpu import placement as xplace
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import mxfp8_probe as qp
    from ergo_tpu.runtime.worker import run_paths
    t0 = time.perf_counter()
    cfg = ctx["cfg"]
    spec = gates.gate_spec(ctx)
    sp = check_static(cfg.runtime, spec)
    prompts = ([[int(t) for t in p] for p in spec["prompts"]] if spec.get("prompts")
               else gates.decode_prompt_set(ctx))[: sp["n_prompts"]]
    sp["n_prompts"] = len(prompts)
    layers = qp.moe_layers(cfg)
    C = int(np.prod(ctx["mesh"].devices.shape))
    lead = int(ctx.get("rank", 0) or 0) == 0
    run_dir = Path(run_paths(ctx["run"])["run_dir"])
    built = _db().variant_programs(ctx, [{}] + sp["variants"])
    arms = [{"name": "prod", "variant": {}, "cfg": built[0][0], "progs": built[0][1]}]
    arms += [{"name": f"v{i}", "variant": v, "cfg": c, "progs": p} for i, (v, (c, p)) in
             enumerate(zip(sp["variants"], built[1:]), 1)]
    out: dict = {"gate": "mxfp8_probe", "kind": "measurement", "b": sp["b"], "n_new": sp["n_new"],
                 "steps_per_call": sp["steps_per_call"], "probe_other": sp["probe_other"], "prefill": sp["prefill"],
                 "moe_layers": len(layers), "chips": C,
                 "arms": {a["name"]: a["variant"] for a in arms},
                 "expert_placement": (lambda pl: pl.summary() if pl is not None else None)(xplace.get(cfg)),
                 "flags": {a["name"]: {k: getattr(a["cfg"].runtime, k, None) for k in
                                       ("mxfp8_input_kernel", "moe_row_gather", "plan_slots_kernel",
                                        "sampler_one_sort", "mxfp8_act", "mxfp8_impl")} for a in arms}}
    noop = [a["name"] for a in arms[1:] if a["cfg"].runtime == cfg.runtime]
    reasons, hlo, plain, probe = [], {}, {}, {}
    timings: dict = {}
    for a in arms:
        if sp["plain"]:
            t = time.perf_counter()
            prog = a["progs"].decode[sp["b"]]
            plain[a["name"]] = run_stream(ctx, sp, a, prompts, prog, probe=False)
            if lead and sp["dump_hlo"] in ("plain", "all"):
                hlo[f"plain.{a['name']}"] = _dump_hlo(ctx, prog, a["name"], run_dir / HLO_DIR)
            timings[f"plain.{a['name']}"] = time.perf_counter() - t
        t = time.perf_counter()
        pprog = probe_program(ctx, a["cfg"], sp["b"], sp["probe_other"], a["name"])
        probe[a["name"]] = run_stream(ctx, sp, a, prompts, pprog, probe=True)
        if lead and sp["dump_hlo"] == "all":
            hlo[f"probe.{a['name']}"] = _dump_hlo(ctx, pprog, a["name"], run_dir / HLO_DIR)
        pprog.compiled = None
        timings[f"probe.{a['name']}"] = time.perf_counter() - t
    health = all(r["health"] for r in list(plain.values()) + list(probe.values()))
    out.update(health=health, timings_s=timings, hlo=hlo or None, noop_variants=noop,
               lanes=probe["prod"]["lanes"], rows=probe["prod"]["rows"])
    names = [a["name"] for a in arms]
    if plain:
        out["plain_repro"] = {n: tokens_diff(plain["prod"]["tokens"], plain[n]["tokens"]) for n in names[1:]}
        out["transparency"] = {n: tokens_diff(plain[n]["tokens"], probe[n]["tokens"]) for n in names}
    out["probe_repro"] = {n: tokens_diff(probe["prod"]["tokens"], probe[n]["tokens"]) for n in names[1:]}
    n_compared = n_expected = 0
    if lead:
        mr = sp["max_report"]
        qdq: dict = {}
        for n in names:
            pa = probe[n]
            qdq[n] = {}
            n_expected += len(pa["full"]) * len(layers)
            for side in ("xk", "xx"):
                if not all(side in f for f in pa["full"].values()):
                    continue
                agg: dict = {"n": 0, "per_layer": {}, "first": None, "steps": 0}
                for s, f in sorted(pa["full"].items()):
                    rows_live = [int(r) for r in np.flatnonzero(pa["live"][s])] if s < len(pa["live"]) else []
                    q = qdq_check(f["xf"], f[side], rows_live, step=s, layers=layers)
                    agg["n"] += q["n"]
                    agg["steps"] += 1
                    for k2, v2 in q["per_layer"].items():
                        agg["per_layer"][k2] = agg["per_layer"].get(k2, 0) + v2
                    agg["first"] = agg["first"] or q["first"]
                agg["per_layer"] = dict(list(agg["per_layer"].items())[:mr])
                qdq[n][side] = agg
            n_compared += len(pa["full"]) * len(layers)
            bad = integrity(pa, layers)
            if bad:
                reasons.append(f"probe integrity ({n}): {bad[0]}")
        div = {n: first_divergence(probe["prod"], probe[n], layers, C, mr) for n in names[1:]}
        for n, d in div.items():
            f = d.get("first")
            if f and f["step"] in probe["prod"]["full"] and f["step"] in probe[n]["full"]:
                fa, fb = probe["prod"]["full"][f["step"]], probe[n]["full"][f["step"]]
                d["full_at_first"] = {k: full_diff(fa[k][f["layer_index"]], fb[k][f["layer_index"]], f["rows"])
                                      for k in qp.FULL if k in fa and k in fb}
        out["divergence_between_variants"] = {f"{x}-{y}": first_divergence(probe[x], probe[y], layers, C, mr)
                                              for i, x in enumerate(names[1:]) for y in names[i + 2:]}
        out["qdq_exact"] = qdq
        out["divergence"] = div
        f0 = probe["prod"]["full"].get(0) or next(iter(probe["prod"]["full"].values()), None)
        side0 = next((k for k in ("xk", "xx") if f0 is not None and k in f0), None)
        out["self_test"] = self_test(f0["xf"], f0[side0], layers) if side0 else None
        if out["self_test"] is not None and not out["self_test"]["ok"]:
            reasons.append(f"self_test: the host comparator missed a 1-ulp flip {out['self_test']}")
        out["diagnosis"] = diagnose(qdq, div, out.get("plain_repro"))
        run_dir.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for n in names:
            pa = probe[n]
            arrays[f"{n}.ck"], arrays[f"{n}.ckc"], arrays[f"{n}.live"] = pa["ck"], pa["ckc"], pa["live"]
            arrays[f"{n}.tokens"] = np.array([r + [-1] * (sp["n_new"] - len(r)) for r in pa["tokens"]], np.int64)
            for c in sp["save_full_calls"]:
                s = c * sp["steps_per_call"]
                for k, v in (pa["full"].get(s) or {}).items():
                    arrays[f"{n}.full.s{s}.{k}"] = np.asarray(v).view(np.uint16)
        npz = run_dir / NPZ_NAME
        np.savez_compressed(npz, layers=np.asarray(layers), order=np.asarray(ORDER), **arrays)
        out["npz"] = str(npz)
    if not health:
        reasons.append("decode health flag false")
    if noop:
        reasons.append(f"variants {noop} equal the launched runtime (no-op arm)")
    out["fail_reasons"] = reasons
    out["ok"] = not reasons
    out["n_compared"], out["n_expected"] = (n_compared, n_expected) if lead else (None, None)
    out["seconds"] = time.perf_counter() - t0
    if not lead:
        out.pop("n_compared")
        out.pop("n_expected")
    res = gates.finish(ctx, "mxfp8_probe", out, kind="meas")
    res["kind"] = "measurement"
    return res


def main(argv: list[str] | None = None) -> int:
    print("mxfp8_probe needs the loaded model: `ergo launch --mode gate:mxfp8_probe --gate-json "
          "@configs/diag_mxfp8_rs1.json` (notes/mxfp8-rs1-handover.md (unpublished))", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
