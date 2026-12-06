"""M0 prefill chunk bench (judge plan 2026-12-04 item 1; prerequisite of PLAN LC3 / Cp-bucket / packed prefill).

Measures the DEVICE time of one prefill chunk at Cp in `cps` (default 256, 512, 1024) on real weights, so the chunk
time can be split as t(Cp) = a + b * Cp (fixed vs per-token cost). Bench-only: no production program, config or startup
set changes; the production HLO (tests/spec/test_spec_hlo_identity.py golden) is untouched.

Programs (all GATE-ONLY, built here, compiled lazily inside this step; never put into ctx["programs"], so the ladder's
live-compile accounting of production programs and every serve / gate startup set are unchanged):
  prefill_loop_<Cp>[_specoff]  jit(shard_map) running the PRODUCTION prefill body (programs._prefill_body, the same
                               function prefill[Cp] lowers) `n` times in an on-device fori_loop on the same chunk
                               (lane, start, n_valid = Cp, finalize false: KV / draft-context rows are rewritten with
                               identical values, lane bookkeeping untouched). `slope_mode: "pipelined"` instead runs a
                               one-chunk program n times back to back with ONE block at the end (fallback if the loop
                               program is refused, e.g. a KV copy in the while loop: census kv_copy, fail closed).
  _specoff                     (spec launches only, `spec_off_arm`) the same body with spec.enabled false (target
                               weights, no draft-context update): prefill spec-on vs spec-off cost.
  prefill_bench_taps_<Cp>      route taps (forward.route_tap, as gates.route_taps_program but at any lane / start and
                               spec-aware) -> per-layer count of MoE route passes n_chunks = ceil(max owned routes of a
                               mesh row / route_chunk(Cp)) (moe.py moe_prefill), n_chunks >= 2 = a second pass.
Timing (DR#18 / DR#20, decode_bench protocol): per arm and n in `n_list` (default 1, 2, 4) one call, timed host side
around the call + block; per rep slope = least squares of t(n) over n = device ms per chunk, intercept = per-call
overhead. Arms rotate every rep, n order reversed every other rep (A B A B). Slope arms (validity-checked) all run at
starts[0] = 0 in lane 0 (empty prefix: repeating the chunk rewrites identical KV, the ring window reads nothing):
  cp<Cp>@0           the loop program per Cp (R1 points). The loop body passes (inp, i) through an optimization barrier
                     so no chunk work is hoisted out of the while loop as loop-invariant.
  cp<max>@0/aa       a second, interleaved arm of the same program: median-slope spread = noise floor (`max_aa_spread`).
  prod<C>@0/pipe     the PRODUCTION prefill[prefill_chunks[0]] called n times back to back, ONE block: the production
                     per-chunk slope. |slope(cp<C>@0) - slope(prod pipe)| / slope(prod pipe) <= `max_prod_spread` is a
                     validity condition (the loop program measures what production runs: no per-iteration KV carry
                     copy, no hoisting).
  prod<C>@0          wall ms of ONE production call incl. dispatch + block (the 0.47-0.57 s/chunk serve figure).
                     overhead_call = max(0, median wall - prod pipe slope) = per-call host / dispatch cost, used by R1.
  cp<Cp>@<s>, s > 0  REPORT-ONLY context arms (not validity-checked, never used by R1). Local layers keep a ring whose
                     slot positions derive from `start` (kv.ring_positions), so a chunk repeated at s > 0 overwrites the
                     window it reads. Each sample therefore re-prefills the prefix [0, s) of lane starts.index(s) with
                     the production programs (untimed) and times ONE chunk (n = 1): t1_ms; device_est_ms = t1 median -
                     the overhead (fit intercept) of cp<Cp>@0 (same program).
  cp<max>@0/specoff  (spec launches) see below.
Compile: each gate-only program is compiled explicitly (largest Cp first) before any execution; a compile error is
recorded on its arms (no PASS: they lack samples; the other arms, routes, profile and later ladder steps still run).
A refused loop program falls back to the pipelined one-chunk program for that Cp (`slope_mode_used`). Route counts and
the profile run under their own try (errors in `aux_errors`, never a timing FAIL); a profile over its byte cap goes
to `profile_fail_reasons` (R2 / R3 refuse it, R1 does not depend on it). KV-shaped copy / transpose counts of every
gate-only program and of production prefill[C] are reported (`kv_copies`).

Profile (`profile: true`): decode_bench.trace_calls (jax.profiler, DR#30 caps, exact object paths) brackets
`profile_calls` consecutive full prefill[prefill_chunks[0]] chunks of the bench prompt (production program, module
`_prefill_body`) -> <run_dir>/xprof_manifest-prefill_bench.json (steps = chunks, lanes = Cp: per_token = per row).
Breakdown: scripts/perf/xprof_breakdown.py <manifest>; collectives: scripts/perf/xprof_collectives.py <xplanes>
--module-re _prefill_body --steps <profile_calls> --by-line (P4 / P5 / P6 tags). Decisions:
scripts/perf/prefill_m0_decide.py (pre-registered rules, notes/prefill-m0-handover.md (unpublished)).

Refusals (fail closed): the step runs only in mode gate:prefill_bench or gate:ladder (ctx["mode"], set by the
worker); serve / bench / any other mode or a missing mode raises BenchModeError before any compile. preflight(run)
refuses a run.json whose mode is serve / bench. The production programs dict must be unchanged after the step.

run.json `gate` keys (defaults): cps [256, 512, 1024], starts [0, 1024], n_list [1, 2, 4], reps 6, warmups 1,
slope_mode "loop", aa true, prod_call_arm true, prod_calls 2, spec_off_arm true, route_counts true, route_prompts
null (= every prompt), bench_prompt null (= the longest prompt), prompts from bench_prompts / prefill_prompts (else
random), profile false, profile_calls 2, profile_max_bytes 500 MB, profile_total_max_bytes 1 GB,
profile_min_free_bytes 4 GB, max_aa_spread 0.05, max_rel_iqr 0.10, min_r2 0.99, max_loadavg 20 (timing window),
max_prod_spread 0.05, a_frac_bar 0.5, t_min_cp_max_s 0.25 (bars: BAR_KEYS; starts[0] must be 0). Result kind
"measurement" (never satisfies a ladder `requires`).

Pod: `ergo launch --mode gate:ladder --gate-json @configs/ladder_prefill_m0.json` (with ici_bench), or
`--mode gate:prefill_bench --gate-json @FILE`. CPU numbers are not TPU evidence.
"""
from __future__ import annotations

import dataclasses
import gc
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True
GATE = "prefill_bench"
ALLOWED_MODES = ("gate:prefill_bench", "gate:ladder")
SLOPE_MODES = ("loop", "pipelined")
PROFILE_MODULE_RE = "_prefill_body"         # production prefill[Cp] (jit of programs._prefill_body)

DEFAULTS: dict[str, Any] = {
    "cps": [256, 512, 1024], "starts": [0, 1024], "n_list": [1, 2, 4], "reps": 6, "warmups": 1,
    "slope_mode": "loop", "aa": True, "prod_call_arm": True, "prod_calls": 2, "spec_off_arm": True,
    "route_counts": True, "route_prompts": None, "bench_prompt": None,
    "profile": False, "profile_calls": 2, "profile_max_bytes": 500_000_000, "profile_total_max_bytes": 1_000_000_000,
    "profile_min_free_bytes": 4_000_000_000,
    "max_aa_spread": 0.05, "max_rel_iqr": 0.10, "min_r2": 0.99, "max_loadavg": 20.0, "max_prod_spread": 0.05,
    "a_frac_bar": 0.5, "t_min_cp_max_s": 0.25,
}
# pre-registered bars (notes/prefill-m0-handover.md (unpublished)): any value other than the default is recorded in
# `bars_overridden` and seals the run INVALID unless the gate spec says allow_bar_override "TINY" (gates.finish)
BAR_KEYS = ("max_aa_spread", "max_rel_iqr", "min_r2", "max_loadavg", "max_prod_spread", "a_frac_bar",
            "t_min_cp_max_s")


class BenchModeError(RuntimeError):
    """prefill_bench asked to run outside a bench mode (serve / production paths never lazy-compile its programs)."""


def _db():
    """scripts/tpu/decode_bench.py (same loader name as spec_verify_cost / the worker's gate import)."""
    name = "ergo_gate_decode_bench"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parent / "decode_bench.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ------------------------------------------------------------------------------------------------ spec / mode
def resolve_spec(raw: dict) -> dict:
    sp = dict(DEFAULTS)
    sp.update({k: v for k, v in (raw or {}).items() if k in DEFAULTS})
    sp["cps"] = [int(c) for c in sp["cps"]]
    sp["starts"] = [int(s) for s in sp["starts"]]
    sp["n_list"] = [int(n) for n in sp["n_list"]]
    if not sp["cps"] or len(set(sp["cps"])) != len(sp["cps"]) or any(c <= 0 or c % 8 for c in sp["cps"]):
        raise ValueError(f"cps {sp['cps']}: distinct positive multiples of 8")
    if not sp["starts"] or len(set(sp["starts"])) != len(sp["starts"]) or min(sp["starts"]) < 0 or sp["starts"][0]:
        raise ValueError(f"starts {sp['starts']}: distinct, >= 0, starts[0] == 0 (the validity-checked slope arms)")
    if len(sp["n_list"]) < 2 or sorted(set(sp["n_list"])) != sp["n_list"] or sp["n_list"][0] < 1:
        raise ValueError(f"n_list {sp['n_list']}: >= 2 distinct ascending counts >= 1 (a slope needs two points)")
    if sp["slope_mode"] not in SLOPE_MODES:
        raise ValueError(f"slope_mode {sp['slope_mode']!r} not in {SLOPE_MODES}")
    if int(sp["reps"]) < 2 or int(sp["warmups"]) < 0 or int(sp["prod_calls"]) < 1 or int(sp["profile_calls"]) < 1:
        raise ValueError("reps >= 2, warmups >= 0, prod_calls >= 1, profile_calls >= 1")
    return sp


def check_mode(mode: str | None) -> None:
    """Lazy gate-only compiles are a bench privilege: serve, bench (engine) and every other mode are refused."""
    if mode not in ALLOWED_MODES:
        raise BenchModeError(f"prefill_bench is bench-only: mode {mode!r} not in {list(ALLOWED_MODES)} (its gate-only "
                             "programs compile lazily; serve / production startup sets never do)")


def bench_prompt_list(ctx: dict, raw: dict, need: int) -> tuple[list[list[int]], str]:
    from ergo_tpu.runtime import gates
    for key in ("bench_prompts", "prefill_prompts"):
        if raw.get(key):
            return [[int(t) for t in p] for p in raw[key]], key
    V = ctx["cfg"].model.vocab_size
    return [gates.default_prompt(V, int(need), 2000)], "random"


def pick_prompt(prompts: list[list[int]], sp: dict) -> int:
    if sp["bench_prompt"] is not None:
        i = int(sp["bench_prompt"])
        if not 0 <= i < len(prompts):
            raise ValueError(f"bench_prompt {i} outside the {len(prompts)} prompts")
        return i
    return int(np.argmax([len(p) for p in prompts]))


def check_static(rt, raw: dict, sp: dict) -> None:
    """Checks that need only run.runtime + the gate spec (preflight, before the weight load)."""
    S, B = int(rt.max_seq), int(rt.batch_lanes)
    cp_prod = int(rt.prefill_chunks[0])
    if len(sp["starts"]) > B:
        raise ValueError(f"{len(sp['starts'])} starts need as many lanes, batch_lanes {B}")
    need = max(sp["starts"]) + max(sp["cps"])
    if need > S - 1:
        raise ValueError(f"max(starts) + max(cps) = {need} > max_seq - 1 = {S - 1}")
    if sp["prod_call_arm"] and sp["starts"][0] + cp_prod > S - 1:
        raise ValueError(f"prod arm: starts[0] + prefill_chunks[0] = {sp['starts'][0] + cp_prod} > max_seq - 1")
    if sp["profile"] and int(sp["profile_calls"]) * cp_prod > S - 1:
        raise ValueError(f"profile: {sp['profile_calls']} x {cp_prod} rows > max_seq - 1")
    prompts = raw.get("bench_prompts") or raw.get("prefill_prompts")
    if prompts:
        p = prompts[pick_prompt(prompts, sp)]
        want = max(need, int(sp["profile_calls"]) * cp_prod if sp["profile"] else 0,
                   sp["starts"][0] + cp_prod if sp["prod_call_arm"] else 0)
        if len(p) < want:
            raise ValueError(f"bench prompt has {len(p)} tokens, the arms need {want} (full chunks at every start)")
        if sp["route_prompts"] is not None:
            bad = [i for i in sp["route_prompts"] if not 0 <= int(i) < len(prompts)]
            if bad:
                raise ValueError(f"route_prompts {bad} outside the {len(prompts)} prompts")


def preflight(run: dict) -> None:
    """worker.gate_preflight / ladder.preflight: a bad spec or a serve / bench run stops BEFORE the weight load."""
    from ergo_tpu.runtime.worker import runtime_config
    run = run or {}
    if run.get("mode") in ("serve", "bench"):
        check_mode(run.get("mode"))
    raw = dict(run.get("gate") or {})
    check_static(runtime_config(run), raw, resolve_spec(raw))


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this step calls: the startup prefill chunk only (setup prefixes, prod arm, profile). The
    Cp arms are gate-only programs and never enter a startup set (production serve / gate sets unchanged)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    rt = cfg.runtime
    sp = resolve_spec(spec)
    keys = {("prefill", int(rt.prefill_chunks[0]))}
    for s in sp["starts"]:
        if s > 0:
            keys |= {("prefill", c) for c, _ in plan_prompt_chunks(s, rt)}
    return [list(k) for k in sorted(keys)]


# ------------------------------------------------------------------------------------------------ programs
def _specs(cfg):
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.config import CHIP
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.state import PrefillInput, SamplerConsts
    model, kvmod = pg.default_model(), pg.default_kv()
    w_specs = model.weight_specs(cfg)
    if pg.spec_on(cfg):
        from ergo_tpu.model.draft_weights import SpecWeights, draft_weight_specs
        w_specs = SpecWeights(target=w_specs, draft=draft_weight_specs(cfg))
    pin = PrefillInput(**{f.name: P() for f in dataclasses.fields(PrefillInput)})
    return model, w_specs, pg.state_specs(cfg, kvmod), pin, SamplerConsts(special_mask=P(CHIP))


def build_chunk_program(ctx: dict, cp: int, *, loop: bool = True, spec_off: bool = False):
    """GATE-ONLY prefill program at chunk `cp` (shape from the input): the production body, `n` times on device
    (loop) or once (pipelined). Wrapped in programs.Program (per-program memory admission + CC0 census incl. the KV
    copy check; rounding recorded, not asserted: a gate-only program). Never stored in ctx["programs"]."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.state import PrefillOutput
    cfg, mesh = ctx["cfg"], ctx["mesh"]
    if spec_off and not pg.spec_on(cfg):
        raise ValueError("spec_off program needs a spec launch (spec.enabled)")
    model, w_specs, s_specs, pin, c_specs = _specs(cfg)
    rep = P()
    out_specs = (s_specs, PrefillOutput(token=rep, finished=rep, finish_reason=rep, health=rep))
    cfg_b = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, enabled=False)) if spec_off else cfg

    def one(w, st, inp, consts):
        if spec_off:      # target weights, no draft-context update; the draft cache passes through untouched
            st2, o = pg._prefill_body(cfg_b, model, w.target, dataclasses.replace(st, dkv=()), inp, consts)
            return dataclasses.replace(st2, dkv=st.dkv), o
        return pg._prefill_body(cfg, model, w, st, inp, consts)

    if loop:
        def prefill_loop_body(w, st, inp, n, consts):
            o0 = PrefillOutput(token=jnp.int32(0), finished=jnp.bool_(False), finish_reason=jnp.int32(0),
                               health=jnp.bool_(True))

            def step(i, c):
                s, prev = c
                # barrier with the loop index: inp is not loop-invariant to XLA, so no embed / layer-0 work hoists
                inp_i, _ = lax.optimization_barrier((inp, i))
                s, o = one(w, s, inp_i, consts)
                return s, PrefillOutput(token=o.token.astype(jnp.int32), finished=o.finished.astype(jnp.bool_),
                                        finish_reason=o.finish_reason.astype(jnp.int32),
                                        health=prev.health & o.health.astype(jnp.bool_))
            return lax.fori_loop(0, n, step, (st, o0))
        fn = jax.jit(jax.shard_map(prefill_loop_body, mesh=mesh, in_specs=(w_specs, s_specs, pin, rep, c_specs),
                                   out_specs=out_specs, check_vma=False), donate_argnums=(1,))
    else:
        def prefill_chunk_body(w, st, inp, consts):
            return one(w, st, inp, consts)
        fn = jax.jit(jax.shard_map(prefill_chunk_body, mesh=mesh, in_specs=(w_specs, s_specs, pin, c_specs),
                                   out_specs=out_specs, check_vma=False), donate_argnums=(1,))
    name = f"prefill_{'loop' if loop else 'chunk'}_{int(cp)}{'_specoff' if spec_off else ''}"
    return pg.Program(name, fn, ctx["programs"].check_replicas.consts, cfg, ctx.get("receipt"), True,
                      rounding_kind=None)


def check_cps(cfg, cps) -> None:
    """Every Cp must pass the config's own prefill-chunk checks (Config.validate) as if it were a prefill chunk."""
    rt = dataclasses.replace(cfg.runtime, prefill_chunks=tuple(sorted(set(int(c) for c in cps))))
    dataclasses.replace(cfg, runtime=rt).validate()


# ------------------------------------------------------------------------------------------------ route passes
def taps_program(ctx: dict, cp: int):
    """GATE-ONLY route taps at (lane, start, n_valid): -> (state, {moe layer: int32 [cp, K] router top-k ids}).
    Writes the chunk's target KV rows (not the draft context). Spec-aware weights (gates.route_taps_program is not)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.compile import compile_program
    cfg, mesh = ctx["cfg"], ctx["mesh"]
    model, w_specs, s_specs, _pin, _c = _specs(cfg)
    on = pg.spec_on(cfg)

    def prefill_bench_taps(w, st, toks, lane, start, n_valid):
        wl = model.local_view(w.target if on else w)
        h = model.embed_prefill(cfg, wl, toks)
        rt: dict = {}
        kv, _ = model.decoder_layers_prefill(cfg, wl, pg._squeeze(st.kv), h, lane, start, n_valid, route_taps=rt)
        return dataclasses.replace(st, kv=pg._unsqueeze(kv)), {i: v["idx"].astype(jnp.int32) for i, v in rt.items()}

    fn = jax.jit(jax.shard_map(prefill_bench_taps, mesh=mesh, in_specs=(w_specs, s_specs, P(), P(), P(), P()),
                               out_specs=(s_specs, P()), check_vma=False), donate_argnums=(1,))
    ex = ctx["executor"]
    args = (ex.weights, ex.state, pg._sds(mesh, (int(cp),), np.int32), pg._sds(mesh, (), np.int32),
            pg._sds(mesh, (), np.int32), pg._sds(mesh, (), np.int32))
    return compile_program(f"prefill_bench_taps_{int(cp)}", fn, *args, cfg=cfg, receipts=ctx.get("receipt"))


def owner_rows(cfg, layer: int, idx: np.ndarray) -> np.ndarray:
    """Router ids [n, K] -> owning mesh expert row of each route (moe.py: physical slot // slots per row)."""
    from ergo_tpu import placement as xplace
    phys = xplace.phys_of_expert(cfg, layer)
    p = np.asarray(idx, np.int64) if phys is None else np.asarray(phys, np.int64)[np.asarray(idx, np.int64)]
    return p // int(xplace.slots_per_row(cfg, layer))


def route_passes(cfg, rows_by_prompt: list[dict[int, np.ndarray]], cps) -> dict:
    """Per Cp: windows [k Cp, (k+1) Cp) of every prompt's rows (last one partial) -> per MoE layer the number of
    windows with n_chunks = ceil(max_row n_own / route_chunk(Cp)) >= 2 and the max of max_row n_own / rc. Routing of
    a row depends on its prefix only, so the routes tapped at the production chunk serve every Cp (up to chunk-shape
    rounding: an estimate for Cp other than the tapped one)."""
    me = int(cfg.me)
    out = {}
    for cp in cps:
        rc = int(cfg.route_chunk(int(cp)))
        per_layer: dict[int, dict] = {}
        hist: dict[int, int] = {}
        n_win = 0
        for rows in rows_by_prompt:
            n_tok = min(len(a) for a in rows.values()) if rows else 0
            starts = list(range(0, n_tok, int(cp)))
            n_win += len(starts)
            for layer, idx in rows.items():
                own = owner_rows(cfg, layer, idx[:n_tok])
                d = per_layer.setdefault(int(layer), {"n2": 0, "max_ratio": 0.0, "max_own": 0})
                for s in starts:
                    cnt = np.bincount(own[s:s + int(cp)].reshape(-1), minlength=me)
                    mx = int(cnt.max())
                    nch = -(-mx // rc)
                    hist[nch] = hist.get(nch, 0) + 1
                    d["n2"] += int(nch >= 2)
                    d["max_ratio"] = max(d["max_ratio"], mx / rc)
                    d["max_own"] = max(d["max_own"], mx)
        out[str(int(cp))] = {"rc": rc, "windows_per_layer": n_win, "per_layer": {str(k): v for k, v in
                                                                                  sorted(per_layer.items())},
                             "layers_with_second_pass": sorted(k for k, v in per_layer.items() if v["n2"]),
                             "second_pass_windows": sum(v["n2"] for v in per_layer.values()),
                             "max_ratio": max((v["max_ratio"] for v in per_layer.values()), default=None),
                             "n_chunks_hist": {str(k): v for k, v in sorted(hist.items())}}
    return out


def route_counts(ctx: dict, prompts: list[list[int]], sel: list[int], cp: int, lane: int, cps) -> tuple[dict, list]:
    """Tap every selected prompt chunk by chunk (Cp = cp, sequential, in `lane`) -> (route_passes result, rows)."""
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.engine import plan_chunks
    ex, mesh, cfg = ctx["executor"], ctx["mesh"], ctx["cfg"]
    taps = taps_program(ctx, cp)
    rows_by_prompt = []
    for i in sel:
        p = prompts[i]
        acc: dict[int, list] = {}
        start = 0
        for c, nv in plan_chunks(len(p), [int(cp)]):
            toks = np.zeros((int(cp),), np.int32)
            toks[:nv] = p[start:start + nv]
            put = lambda x: pg._put_replicated(mesh, np.asarray(x, np.int32))  # noqa: E731
            ex.state, t = taps(ex.weights, ex.state, put(toks), put(lane), put(start), put(nv))
            for layer, a in t.items():
                acc.setdefault(int(layer), []).append(pg.read_replicated(a)[:nv])
            start += nv
        rows_by_prompt.append({k: np.concatenate(v, axis=0) for k, v in acc.items()})
    del taps
    return route_passes(cfg, rows_by_prompt, sorted(set(int(c) for c in cps))), [len(prompts[i]) for i in sel]


# ------------------------------------------------------------------------------------------------ arms / timing
def plan_arms(cfg, sp: dict) -> list[dict]:
    from ergo_tpu.runtime import programs as pg
    s0, cp_max = sp["starts"][0], max(sp["cps"])
    arms = []
    for li, s in enumerate(sp["starts"]):
        kind = "cp" if s == s0 else "ctx"        # s > 0: report-only context arm (prefix restored per sample)
        for cp in sp["cps"]:
            arms.append({"name": f"cp{cp}@{s}", "kind": kind, "cp": cp, "start": s, "lane": li, "spec_off": False})
    if sp["aa"]:
        arms.append({"name": f"cp{cp_max}@{s0}/aa", "kind": "aa", "cp": cp_max, "start": s0, "lane": 0,
                     "spec_off": False})
    if sp["spec_off_arm"] and pg.spec_on(cfg):
        arms.append({"name": f"cp{cp_max}@{s0}/specoff", "kind": "specoff", "cp": cp_max, "start": s0, "lane": 0,
                     "spec_off": True})
    if sp["prod_call_arm"]:
        cpp = int(cfg.runtime.prefill_chunks[0])
        arms.append({"name": f"prod{cpp}@{s0}/pipe", "kind": "prodpipe", "cp": cpp, "start": s0, "lane": 0,
                     "spec_off": False})
        arms.append({"name": f"prod{cpp}@{s0}", "kind": "prod", "cp": cpp, "start": s0, "lane": 0, "spec_off": False})
    for i, a in enumerate(arms):
        a.update(id=i, samples=[])
    return arms


def _input(ctx: dict, p: list[int], cp: int, start: int, lane: int):
    from ergo_tpu.runtime import programs as pg
    return pg.make_prefill_input(ctx["mesh"], cp=int(cp), lane=int(lane), tokens=p[start:start + int(cp)],
                                 start=int(start), n_valid=int(cp), finalize=False, max_new=2, temperature=0.0,
                                 top_p=1.0, seed=0, thinking_open=False)


def _run_arm(ctx: dict, arm: dict, prog, inp, n: int, n_arr, loop: bool) -> tuple[float, bool]:
    """One timed sample: (ms, health). prod: one call. loop: one call running n chunks on device; pipelined (and
    prodpipe): n calls back to back, one block."""
    import jax
    from ergo_tpu.runtime import programs as pg
    ex = ctx["executor"]
    t0 = time.perf_counter()
    if arm["kind"] == "prod":
        ex.state, out = prog(ex.weights, ex.state, inp)
    elif loop and arm["kind"] != "prodpipe":
        ex.state, out = prog(ex.weights, ex.state, inp, n_arr[n])
    else:
        outs = []
        for _ in range(n):
            ex.state, out = prog(ex.weights, ex.state, inp)
            outs.append(out.health)
        jax.block_until_ready(out)
        dt = (time.perf_counter() - t0) * 1e3
        return dt, all(bool(pg.read_replicated(h)) for h in outs)
    jax.block_until_ready(out)
    dt = (time.perf_counter() - t0) * 1e3
    return dt, bool(pg.read_replicated(out.health))


def kv_copy_count(hlo_text: str, state) -> int:
    """Compiled-HLO count of copy / transpose instructions producing a KV-cache shaped buffer (>= 1 MiB per device,
    as the CC0 kv_copy census check). A count in a while body executes once per iteration."""
    from ergo_tpu.runtime import hlo_checks as hc
    from ergo_tpu.runtime.programs import kv_protected_buffers
    prot = {hc._norm_shape(b) for b in kv_protected_buffers(state)}
    prot = {b for b in prot if hc._result_bytes(b) >= 1 << 20}
    n = 0
    for line in (hlo_text or "").splitlines():
        m = hc._INSTR_RE.match(line)
        if m and m.group(3) in ("copy", "transpose", "copy-start") and \
                {f"{dt}[{dims}]" for dt, dims in hc._SHAPE_RE.findall(m.group(2))} & prot:
            n += 1
    return n


def _hlo_text(prog) -> str | None:
    try:
        return prog.compiled.as_text() if getattr(prog, "compiled", None) is not None else None
    except Exception:  # noqa: BLE001
        return None


def _restore_prefix(ctx: dict, p: list[int], a: dict, log: dict) -> None:
    """Context arm: re-prefill the lane's prefix [0, start) (production programs, untimed) so the next chunk reads a
    pristine local ring window (positions derive from `start`; an earlier chunk at `start` overwrote them)."""
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import programs as pg
    out = gates._prefill(ctx, list(p[:a["start"]]), a["lane"], 2)
    log["health"].append(bool(pg.read_replicated(out.health)))


def compile_programs(ctx: dict, sp: dict, arms: list[dict], n_arr, log: dict) -> tuple[dict, dict]:
    """Explicit AOT compile of every gate-only program (largest Cp first), no execution. A compile error (admission,
    census, Mosaic, RESOURCE_EXHAUSTED: deterministic on every rank) is recorded; a refused loop program falls back to
    the pipelined one-chunk program. -> ({(cp, spec_off): (Program, loop) | Exception}, {program name: compile s})."""
    ex = ctx["executor"]
    loop = sp["slope_mode"] == "loop"
    keys = sorted({(a["cp"], a["spec_off"]) for a in arms if a["kind"] not in ("prod", "prodpipe")},
                  key=lambda k: (-k[0], k[1]))
    progs: dict[tuple, Any] = {}
    compile_s: dict[str, float] = {}
    n0 = sp["n_list"][0]
    for cp, so in keys:
        inp = next(a["input"] for a in arms if (a["cp"], a["spec_off"]) == (cp, so))
        for use_loop in ((True, False) if loop else (False,)):
            prog = build_chunk_program(ctx, cp, loop=use_loop, spec_off=so)
            args = (ex.weights, ex.state, inp, n_arr[n0]) if use_loop else (ex.weights, ex.state, inp)
            t0 = time.perf_counter()
            try:
                prog.compile(*args)
                progs[(cp, so)] = (prog, use_loop)
            except Exception as e:  # noqa: BLE001 - recorded per arm; the run FAILs (or falls back), never crashes
                progs[(cp, so)] = e
                log["compile_errors"][prog.name] = f"{type(e).__name__}: {e}"[:600]
            compile_s[prog.name] = round(time.perf_counter() - t0, 2)
            if not isinstance(progs[(cp, so)], Exception):
                break
    return progs, compile_s


def run_arms(ctx: dict, sp: dict, arms: list[dict], p: list[int], log: dict) -> dict:
    """Setup prefixes, compile (explicit, no execution), first call, warm up, then `reps` interleaved reps.
    -> {program name: compile s}. Also fills log["kv_copies"] and each arm's `slope_mode_used`."""
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import programs as pg
    mesh = ctx["mesh"]
    gates._reset(ctx["executor"])
    for li, s in enumerate(sp["starts"]):            # prefix [0, s) per start lane (production programs)
        if s > 0:
            out = gates._prefill(ctx, list(p[:s]), li, 2)
            log["health"].append(bool(pg.read_replicated(out.health)))
    n_arr = {n: pg._put_replicated(mesh, np.asarray(n, np.int32)) for n in sorted(set(sp["n_list"]) | {1})}
    for a in arms:
        a["input"] = _input(ctx, p, a["cp"], a["start"], a["lane"])
    progs, compile_s = compile_programs(ctx, sp, arms, n_arr, log)
    state = ctx["executor"].state
    for (cp, so), v in progs.items():
        if not isinstance(v, Exception):
            log["kv_copies"][v[0].name] = kv_copy_count(_hlo_text(v[0]) or "", state)
    live = []
    first_done: set = set()
    for a in arms:
        if a["kind"] in ("prod", "prodpipe"):
            a["prog"], a["loop"] = ctx["programs"].prefill[a["cp"]], False
            a["slope_mode_used"] = "single_call" if a["kind"] == "prod" else "pipelined"
            txt = _hlo_text(a["prog"])
            if txt is not None:
                log["kv_copies"].setdefault(f"prefill_{a['cp']}", kv_copy_count(txt, state))
            live.append(a)
            continue
        v = progs[(a["cp"], a["spec_off"])]
        if isinstance(v, Exception):
            a["error"] = f"compile failed: {type(v).__name__}: {v}"[:400]
            log["errors"].append(f"{a['name']}: {a['error']}")
            continue
        a["prog"], a["loop"] = v
        a["slope_mode_used"] = "loop" if a["loop"] else (
            "pipelined" if sp["slope_mode"] == "pipelined" else "pipelined_fallback")
        if a["loop"] != (sp["slope_mode"] == "loop"):
            log["warnings"].append(f"{a['name']}: loop program refused, measured with the pipelined fallback")
        if a["prog"].name not in first_done:         # first execution (untimed), on a starts[0] arm
            if a["kind"] == "ctx":
                _restore_prefix(ctx, p, a, log)
            log["health"].append(_run_arm(ctx, a, a["prog"], a["input"], 1, n_arr, a["loop"])[1])
            first_done.add(a["prog"].name)
        live.append(a)
    ns = sp["n_list"]

    def sample(a: dict, nrep: list[int]) -> dict:
        if a["kind"] == "prod":
            walls = []
            for _ in range(int(sp["prod_calls"])):
                dt, h = _run_arm(ctx, a, a["prog"], a["input"], 1, n_arr, False)
                walls.append(dt)
                log["health"].append(h)
            return {"wall_ms": walls}
        if a["kind"] == "ctx":
            _restore_prefix(ctx, p, a, log)
            dt, h = _run_arm(ctx, a, a["prog"], a["input"], 1, n_arr, a["loop"])
            log["health"].append(h)
            return {"t_ms": {"1": dt}, "t1_ms": dt}
        t = {}
        for n in nrep:
            dt, h = _run_arm(ctx, a, a["prog"], a["input"], n, n_arr, a["loop"])
            t[str(n)] = dt
            log["health"].append(h)
        f = _db().fit_line(ns, [t[str(n)] for n in ns])
        return {"t_ms": t, "slope_ms": f["slope"], "overhead_ms": f["intercept"]}

    for _ in range(int(sp["warmups"])):
        for a in live:
            sample(a, ns)
    for rep in range(int(sp["reps"])):
        k = rep % max(1, len(live))
        order = live[k:] + live[:k]
        nrep = ns if rep % 2 == 0 else list(reversed(ns))
        for a in order:
            a["samples"].append(dict(rep=rep, **sample(a, nrep)))
    for a in arms:
        a.pop("input", None)
        a.pop("prog", None)
        a.pop("loop", None)
    progs.clear()
    return compile_s


def arm_summary(a: dict, ns: list[int]) -> dict:
    if a["kind"] == "prod":
        w = [x for s in a["samples"] for x in s["wall_ms"]]
        return {"n_samples": len(a["samples"]), "wall_ms_median": float(np.median(w)) if w else None,
                "wall_ms_min": float(np.min(w)) if w else None}
    if a["kind"] == "ctx":
        t1 = np.asarray([s["t1_ms"] for s in a["samples"]], np.float64)
        if not len(t1):
            return {"n_samples": 0}
        q1, med, q3 = (float(x) for x in np.percentile(t1, [25, 50, 75]))
        return {"n_samples": len(t1), "t1_ms_median": med, "t1_rel_iqr": (q3 - q1) / med if med > 0 else None,
                "report_only": True}
    st = _db().arm_stats(a["samples"], ns)
    st.pop("lane_pos_mean", None)
    sl = [s["slope_ms"] for s in a["samples"]]
    if len(sl) >= 2:
        st["even_odd_spread"] = _db().rel_spread(float(np.median(sl[0::2])), float(np.median(sl[1::2])))
    return st


def context_estimates(arms: list[dict], sp: dict) -> None:
    """Context arms: device_est_ms = t1 median - overhead (fit intercept) of cp<Cp>@starts[0] (same program)."""
    for a in arms:
        if a["kind"] != "ctx":
            continue
        ref = next((b for b in arms if b["kind"] == "cp" and b["cp"] == a["cp"]), None)
        t1 = a["stats"].get("t1_ms_median")
        ov = ref["stats"].get("overhead_ms_median") if ref is not None else None
        a["stats"]["device_est_ms"] = t1 - ov if t1 is not None and ov is not None else None


# ------------------------------------------------------------------------------------------------ verdict / decision
def _slope(arms: list[dict], **match) -> float | None:
    a = next((x for x in arms if all(x.get(k) == v for k, v in match.items())), None)
    return None if a is None else a["stats"].get("slope_ms_median")


def evaluate(arms: list[dict], sp: dict, log: dict, cp_prod: int) -> tuple[dict, list[str]]:
    fails = list(log["errors"])
    db = _db()
    aa = None
    s0, cp_max = sp["starts"][0], max(sp["cps"])
    ref = next((a for a in arms if a["kind"] == "cp" and a["cp"] == cp_max), None)
    dup = next((a for a in arms if a["kind"] == "aa"), None)
    if ref is not None and dup is not None:
        aa = {"arms": [ref["name"], dup["name"]], "method": "same program, two interleaved arms",
              "spread": db.rel_spread(ref["stats"].get("slope_ms_median"), dup["stats"].get("slope_ms_median"))}
        if aa["spread"] is None or (sp["max_aa_spread"] is not None and aa["spread"] > float(sp["max_aa_spread"])):
            fails.append(f"A-vs-A spread {aa['spread']} > {sp['max_aa_spread']}")
    prod_check = None
    if sp["prod_call_arm"]:
        sl_loop, sl_prod = _slope(arms, kind="cp", cp=cp_prod), _slope(arms, kind="prodpipe")
        wall = next((a["stats"].get("wall_ms_median") for a in arms if a["kind"] == "prod"), None)
        rel = abs(sl_loop - sl_prod) / sl_prod if sl_loop is not None and sl_prod else None
        prod_check = {"loop_arm": f"cp{cp_prod}@{s0}", "loop_slope_ms": sl_loop, "prod_pipe_slope_ms": sl_prod,
                      "rel_diff": rel, "bar": sp["max_prod_spread"], "prod_wall_ms": wall,
                      "overhead_call_ms": max(0.0, wall - sl_prod) if wall is not None and sl_prod is not None
                      else None}
        if sp["max_prod_spread"] is not None and (rel is None or rel > float(sp["max_prod_spread"])):
            fails.append(f"loop vs production slope: |{sl_loop} - {sl_prod}| / prod = {rel} > {sp['max_prod_spread']}"
                         f" (cp{cp_prod} must be in cps)")
    for a in arms:
        st = a["stats"]
        if a["kind"] in ("prod", "ctx") or not st.get("n_samples"):
            continue
        ri = st.get("slope_rel_iqr")
        if sp["max_rel_iqr"] is not None and (ri is None or ri >= float(sp["max_rel_iqr"])):
            fails.append(f"{a['name']}: slope rel IQR {ri} >= {sp['max_rel_iqr']}")
        r2 = (st.get("fit") or {}).get("r2")
        if sp["min_r2"] is not None and (r2 is None or r2 < float(sp["min_r2"])):
            fails.append(f"{a['name']}: t(n) fit R^2 {r2} < {sp['min_r2']}")
    if not all(log["health"]):
        fails.append(f"health false on {log['health'].count(False)} of {len(log['health'])} calls")
    la = log["loadavg_timing_end"]
    if sp["max_loadavg"] is not None and la and la[0] >= float(sp["max_loadavg"]):
        fails.append(f"loadavg at the end of the timing window {la} >= {sp['max_loadavg']} on this rank (DR#20)")
    return {"aa": aa, "prod_check": prod_check}, fails


def split_rule(points_ms: list[tuple[int, float]], overhead_ms: float | None, a_bar: float, t_bar_s: float) -> dict:
    """R1 on CALL time (pre-registered): t_call(Cp) = device slope(Cp) + overhead_call (per-call host / dispatch cost,
    Cp-independent). Fit t_call = a_call + b Cp (least squares) and the two-point line through (Cp_min, Cp_max);
    both a / t_call(Cp_max) must fall on the same side of a_bar, else no pick. a/t >= a_bar -> packed_prefill;
    else t_call(Cp_min) <= t_bar_s -> cp<Cp_min>_bucket; else none_preregistered. Device-only values reported."""
    pts = sorted((int(c), float(t)) for c, t in points_ms)
    out: dict[str, Any] = {"pick": None}
    if len(pts) < 2:
        out["note"] = "fewer than 2 Cp points: no fit"
        return out
    db = _db()
    fd = db.fit_line([c for c, _ in pts], [t for _, t in pts])
    out["device"] = {"a_ms": fd["intercept"], "b_ms_per_row": fd["slope"], "r2": fd["r2"],
                     "a_over_t_max": fd["intercept"] / pts[-1][1] if pts[-1][1] else None,
                     "t_cp_min_s": pts[0][1] / 1e3}
    if overhead_ms is None:
        out["note"] = "no overhead_call (prod arms off or failed): no call-time pick"
        return out
    o = float(overhead_ms)
    call = [(c, t + o) for c, t in pts]
    f = db.fit_line([c for c, _ in call], [t for _, t in call])
    (c0, t0), (c1, t1) = call[0], call[-1]
    b2 = (t1 - t0) / (c1 - c0)
    a2 = t0 - b2 * c0
    frac, frac2 = f["intercept"] / t1, a2 / t1
    out.update(overhead_call_ms=o, call_points_ms={str(c): t for c, t in call},
               fit={"a_ms": f["intercept"], "b_ms_per_row": f["slope"], "r2": f["r2"]}, a_over_t_max=frac,
               a2_over_t_max=frac2, cp_max=c1, cp_min=c0, t_cp_min_s=t0 / 1e3,
               fit_two_point_agree=(frac >= a_bar) == (frac2 >= a_bar))
    if not out["fit_two_point_agree"]:
        out["note"] = (f"least-squares a/t {frac:.3f} and two-point a/t {frac2:.3f} on different sides of {a_bar}: "
                       "no pick")
    elif frac >= a_bar:
        out["pick"] = "packed_prefill"
    elif out["t_cp_min_s"] <= t_bar_s:
        out["pick"] = f"cp{c0}_bucket"
    else:
        out["pick"] = "none_preregistered"
    return out


def decide(arms: list[dict], sp: dict, valid: bool, overhead_ms: float | None) -> dict:
    """Pre-registered R1 (notes/prefill-m0-handover.md (unpublished); judge plan item 1 + item 3 precondition) over the starts[0]
    slope arms' median slopes plus overhead_call (split_rule). No pick unless the run is valid (PASS)."""
    s0 = sp["starts"][0]
    pts = sorted((a["cp"], a["stats"].get("slope_ms_median")) for a in arms
                 if a["kind"] == "cp" and a["stats"].get("slope_ms_median") is not None)
    out: dict[str, Any] = {"start": s0, "points_ms": {str(c): t for c, t in pts}, "a_frac_bar": sp["a_frac_bar"],
                           "t_min_cp_max_s": sp["t_min_cp_max_s"], "basis": "call = device slope + overhead_call"}
    sl_off, sl_on = _slope(arms, kind="specoff"), _slope(arms, kind="cp", cp=max(sp["cps"]))
    if sl_off is not None and sl_on is not None:
        out["spec_on_minus_off_ms"] = sl_on - sl_off
    r = split_rule(pts, overhead_ms, float(sp["a_frac_bar"]), float(sp["t_min_cp_max_s"]))
    pick = r.pop("pick")
    out.update(r)
    out["pick"] = pick if valid else None
    if not valid and "note" not in out:
        out["note"] = "run not valid: no pick (DR#1)"
    return out


# ------------------------------------------------------------------------------------------------ profile
def profile_chunks(ctx: dict, sp: dict, p: list[int], prof: dict, slope_ms) -> None:
    """Trace `profile_calls` consecutive full production chunks (lane 0, starts 0, Cp, 2 Cp, ...)."""
    import jax
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import programs as pg
    cp = int(ctx["cfg"].runtime.prefill_chunks[0])
    k = int(sp["profile_calls"])
    gates._reset(ctx["executor"])
    prog = ctx["programs"].prefill[cp]
    ins = [_input(ctx, p, cp, j * cp, 0) for j in range(k)]
    ex = ctx["executor"]

    def run_calls() -> bool:
        ok = True
        for inp in ins:
            ex.state, out = prog(ex.weights, ex.state, inp)
            jax.block_until_ready(out)
            ok &= bool(pg.read_replicated(out.health))
        return ok
    _db().trace_calls(ctx, sp, prof, f"prod{cp}", run_calls, {
        "cp": cp, "calls": k, "n_steps": 1, "steps": k, "lanes": cp, "tokens": k * cp, "slope_ms": slope_ms,
        "module_re": PROFILE_MODULE_RE})


# ------------------------------------------------------------------------------------------------ gate entry
def model_line_tags() -> dict:
    """The `# P<n>` line-tag map of THIS checkout's model source (xprof_collectives.line_tags) + its sha: stored in the
    result so `xprof_collectives --by-line` output can be checked against the launch commit (prefill_m0_decide R2)."""
    try:
        name = "ergo_perf_xprof_collectives"
        mod = sys.modules.get(name)
        if mod is None:
            path = Path(__file__).resolve().parents[1] / "perf" / "xprof_collectives.py"
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        tags = mod.tags_json(mod.line_tags())
        # p6_shape_rule: the launch commit carries the pre-registered P6 shape rule, so a shape-ruled R2 on this
        # run's trace is a decision, not post-hoc (prefill_m0_decide.rule_coll)
        return {"tags": tags, "sha": mod.tags_sha(tags), "p6_shape_rule": mod.P6_SHAPE_RULE}
    except Exception as e:  # noqa: BLE001 - R2 then reports "not evaluated"
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def _aux(log: dict, what: str, fn):
    """Run a report-only part (routes, profile, cleanup); an error is recorded, never a timing FAIL or a crash."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log["aux_errors"].append(f"{what}: {type(e).__name__}: {e}"[:600])
        return None


def prefill_bench(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates, observe
    check_mode(ctx.get("mode"))
    db = _db()
    raw = gates.gate_spec(ctx)
    sp = resolve_spec(raw)
    cfg = ctx["cfg"]
    rt = cfg.runtime
    check_static(rt, raw, sp)
    check_cps(cfg, sp["cps"])
    cp_prod = int(rt.prefill_chunks[0])
    need = max(max(sp["starts"]) + max(sp["cps"]), sp["starts"][0] + cp_prod,
               int(sp["profile_calls"]) * cp_prod if sp["profile"] else 0)
    prompts, src = bench_prompt_list(ctx, raw, need)
    bi = pick_prompt(prompts, sp)
    p = prompts[bi]
    if len(p) < need:
        raise ValueError(f"bench prompt has {len(p)} tokens, need {need}")
    prod_keys_before = sorted(ctx["programs"].prefill)
    overridden = [k for k in BAR_KEYS if sp[k] != DEFAULTS[k]]
    log = {"health": [], "errors": [], "warnings": [], "aux_errors": [], "compile_errors": {}, "kv_copies": {},
           "loadavg_start": db.loadavg(), "loadavg_timing_end": None, "loadavg_end": None,
           "profile": {"traces": [], "skipped": []}}
    t0 = time.perf_counter()
    arms = plan_arms(cfg, sp)
    compile_s = run_arms(ctx, sp, arms, p, log)
    log["loadavg_timing_end"] = db.loadavg()
    for a in arms:
        a["stats"] = arm_summary(a, sp["n_list"])
    context_estimates(arms, sp)
    observe.log("prefill_bench_arms", slopes={a["name"]: a["stats"].get("slope_ms_median",
                                                                        a["stats"].get("wall_ms_median",
                                                                                       a["stats"].get("t1_ms_median")))
                                              for a in arms})
    routes = None
    if sp["route_counts"]:
        sel = list(range(len(prompts))) if sp["route_prompts"] is None else [int(i) for i in sp["route_prompts"]]

        def _routes():
            gates._reset(ctx["executor"])
            rp, lens = route_counts(ctx, prompts, sel, cp_prod, 0, sp["cps"])
            return {"tapped_cp": cp_prod, "prompt_lens": lens, "by_cp": rp}
        routes = _aux(log, "route_counts", _routes)
    manifest = None
    if sp["profile"]:
        ref = [x for x in (_slope(arms, kind="cp", cp=cp_prod), _slope(arms, kind="prodpipe")) if x is not None]
        _aux(log, "profile", lambda: profile_chunks(ctx, sp, p, log["profile"], ref[-1] if ref else None))
        manifest = _aux(log, "write_manifest", lambda: db.write_manifest(ctx, log["profile"], GATE))
    log["loadavg_end"] = db.loadavg()
    _aux(log, "final reset", lambda: gates._reset(ctx["executor"]))
    gc.collect()
    summary, fails = evaluate(arms, sp, log, cp_prod)
    if sorted(ctx["programs"].prefill) != prod_keys_before:
        fails.append(f"production prefill programs changed {prod_keys_before} -> {sorted(ctx['programs'].prefill)}")
    over = [t["arm"] for t in log["profile"]["traces"] if t.get("over_cap")]
    profile_fails = [f"trace bytes over profile_max_bytes for {over} (DR#30)"] if over else []
    if sp["profile"] and manifest is None:
        profile_fails.append("no xprof manifest (see aux_errors / profile.skipped)")
    hbm: dict = {}
    try:
        import jax
        ms = jax.local_devices()[0].memory_stats() or {}
        hbm = {k: ms.get(k) for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit") if k in ms}
    except Exception:  # noqa: BLE001
        pass
    n_compared = sum(len(a["samples"]) for a in arms)
    res: dict[str, Any] = {
        "kind_note": "measurement: device ms per prefill chunk = in-program slope over n chunks (DR#18/#20); "
                     "prod = wall ms per production call incl. dispatch; prod/pipe = production per-chunk slope; "
                     "start > 0 arms: report-only one-chunk t1 after a prefix restore",
        "label": f"[M {db._backend()}] rank {ctx.get('rank', 0)}", "rank": ctx.get("rank", 0),
        "mode": ctx.get("mode"), "spec": dict(sp), "spec_on": bool(getattr(cfg.spec, "enabled", False)),
        "bars_overridden": overridden,
        "prompt": {"source": src, "index": bi, "len": len(p), "lens": [len(q) for q in prompts],
                   "sha": db.prompts_sha(prompts)},
        "arms": [{k: v for k, v in a.items() if k != "id"} for a in arms],
        "table": [{"arm": a["name"], "cp": a["cp"], "start": a["start"], "kind": a["kind"],
                   "slope_mode_used": a.get("slope_mode_used"),
                   "slope_ms": a["stats"].get("slope_ms_median"), "rel_iqr": a["stats"].get("slope_rel_iqr"),
                   "overhead_ms": a["stats"].get("overhead_ms_median"), "r2": (a["stats"].get("fit") or {}).get("r2"),
                   "wall_ms": a["stats"].get("wall_ms_median"), "t1_ms": a["stats"].get("t1_ms_median"),
                   "device_est_ms": a["stats"].get("device_est_ms"), "error": a.get("error")} for a in arms],
        "gate_only_compile_s": compile_s, "compile_errors": log["compile_errors"], "kv_copies": log["kv_copies"],
        "route_passes": routes, "health": all(log["health"]),
        "n_calls": len(log["health"]),
        "loadavg": {"start": log["loadavg_start"], "timing_end": log["loadavg_timing_end"], "end": log["loadavg_end"]},
        "seconds": time.perf_counter() - t0, "xprof_manifest": manifest, "profile": log["profile"],
        "profile_fail_reasons": profile_fails, "aux_errors": log["aux_errors"], "warnings": log["warnings"],
        "model_line_tags": model_line_tags(),
        "production_prefill_keys": prod_keys_before, "hbm_device0": hbm,
        "n_compared": n_compared, "n_expected": len(arms) * int(sp["reps"]), "fail_reasons": fails, "ok": not fails,
        **summary}
    oh = (summary.get("prod_check") or {}).get("overhead_call_ms")
    res["decision"] = decide(arms, sp, valid=not fails and n_compared == res["n_expected"], overhead_ms=oh)
    out = gates.finish(ctx, GATE, res, kind="meas")
    out["kind"] = "measurement"
    dec = out.get("decision")
    if isinstance(dec, dict) and out.get("status") != "PASS" and dec.get("pick") is not None:
        dec["pick"] = None                         # sealed INVALID / FAIL: never a pick (DR#1)
        dec["note"] = f"status {out.get('status')}: no pick (DR#1)"
    return out


def run_gate(ctx: dict) -> dict:
    return prefill_bench(ctx)


def main(argv: list[str] | None = None) -> int:
    print("prefill_bench needs the loaded model: `ergo launch --mode gate:ladder --gate-json "
          "@configs/ladder_prefill_m0.json` (see the module docstring)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
