"""PX0 decode slope bench (PLAN PX0 / P0a / P0b / P1 / P5 / P6; S0 = `prefix_lanes`, see spec_verify_cost.py).

In-program timing (DR#18, DR#20): every arm runs the production `decode[b]` program with `n_steps` = 4 and 16 (the
on-device while loop), timed host-side around the call + block; per rep slope = (t16 - t4) / 12 = device time per
decode step, per-call overhead = t4 - 4 * slope (dispatch, input upload, loop entry). 2 warmups per arm, `reps`
interleaved samples (arm order rotated per rep, n order reversed every other rep: A B A B, never all A then all B).

Arms (one lane setup each, interleaved inside the setup):
  b in `b_list`:   b lanes holding `bench_prompts` (cycled) -> decode bucket b (throughput shape)
  R in `R`:        verify shape = ONE lane's R consecutive tokens, proxied by R lanes holding `prompt[:n0 + r]`
                   (r = 0..R-1, n0 = len(prompt) - max(R)) -> decode bucket R (same rows, routing, per-row KV
                   reads and collectives as a verify of R rows; attention reads R lanes' KV, an upper bound)
  `variants`:      layout-neutral config overrides (e.g. {"decode_steps_per_call": 32}, {"chip_psum_impl": "hier"}),
                   built in-process with the SAME weights / state; [{}, {}] = A-vs-A (protocol: one in every launch).
                   Fail closed (DR#22): a non-empty variant equal to production is refused in preflight; one whose
                   lowered decode HLO equals production's at every bucket it runs is a no-op -> FAIL before timing;
                   chip_psum_impl "hier" must also show MORE all-reduces in the compiled decode (XLA can fold
                   psum(psum(x, F), E) into one all-reduce) -> else FAIL "folded". {"mxfp8_fused_epilogue": true}
                   (audit #5) must show the fused `relu2_mxfp8` up kernel in its Mosaic decode (and production
                   none) -> else FAIL; the census also records compiled fusion counts per bucket.

Lanes stay live: max_new = max_seq - len; a lane that stops (stop id) or a position budget that runs out re-prefills
the setup (deterministic on every rank: control flow reads only replicated program outputs, never timings). A sample
counts only when every lane ran exactly n steps and health is true; n_compared = valid samples, n_expected = arms x
variants x reps (fail closed: short count -> INVALID).

`profile: true` brackets `profile_calls` (2) calls per arm with jax.profiler into <run_dir>/xprof/<arm>/ and writes
<run_dir>/xprof_manifest-<gate>.json with the EXACT object paths (no recursive listing; DR#30: trace bytes capped per
arm AND in total (`profile_total_max_bytes`: no new trace once reached), free space (/dev/shm = host RAM) checked
before each arm). Default arms: `profile_arms` ["b1/v0", "b16/v0"]; any variant may be named (e.g. "b6/v2", traced
with that variant's programs); an empty list = every arm of variant 0. Breakdown:
`python scripts/perf/xprof_breakdown.py <manifest> --out results/perf/p0c.json`.

run.json `gate` keys (defaults): b_list [1, 16], R [4, 5, 6], n_pair [4, 16], reps 10, warmups 2, variants [{}, {}],
profile false, profile_calls 2, profile_arms ["b1/v0", "b16/v0"], profile_max_bytes 500 MB, profile_total_max_bytes
1 GB, profile_min_free_bytes 4 GB, bench_prompts (else prefill_prompts, else random `bench_prompt_len` 512),
max_aa_spread 0.05, max_rel_iqr 0.10, max_loadavg 20 (gated on the END sample: the start sample follows the startup
compile; both recorded), min_r2 none, max_setup_retries 4. `preflight(run)` checks all of this against run.runtime
before the weight load (worker + ladder). The result is `kind: "measurement"` (never satisfies a ladder `requires`).

Needs the model: `ergo launch --mode gate:decode_bench --allow-dirty --gate-json @scratch/perf_prompts.json`
(MEAS step of a ladder: may live-compile buckets / variants in gate mode). CPU numbers are not TPU evidence.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True

DEFAULTS: dict[str, Any] = {
    "b_list": [1, 16], "R": [4, 5, 6], "n_pair": [4, 16], "reps": 10, "warmups": 2, "variants": [{}, {}],
    "profile": False, "profile_calls": 2, "profile_arms": ["b1/v0", "b16/v0"], "profile_max_bytes": 500_000_000,
    "profile_total_max_bytes": 1_000_000_000, "profile_min_free_bytes": 4_000_000_000, "bench_prompt_len": 512,
    "max_aa_spread": 0.05, "max_rel_iqr": 0.10,
    "max_loadavg": 20.0, "min_r2": None, "max_setup_retries": 4, "noop_per_flag": False,
}
# RuntimeConfig / KernelConfig fields a variant may NOT change (they change weight / state layout or shapes)
LAYOUT_KEYS = frozenset({"mesh_shape", "batch_lanes", "max_seq", "shared_expert_layout", "num_layers_override",
                         "mxfp4_pack_tk", "hbm_usable_bytes", "hbm_headroom_bytes", "activation_reserve_bytes"})
BAR_KEYS = ("max_aa_spread", "max_rel_iqr", "min_r2", "max_loadavg")      # recorded as bars_vs_default when changed


# ------------------------------------------------------------------------------------------------ spec / config
def resolve_spec(spec: dict, defaults: dict | None = None) -> dict:
    out = dict(DEFAULTS if defaults is None else defaults)
    out.update({k: v for k, v in spec.items() if k in out})
    for k in ("b_list", "R", "n_pair"):
        out[k] = [int(x) for x in (out.get(k) or [])]
    out["variants"] = [dict(v or {}) for v in (out.get("variants") or [{}])]
    out["reps"], out["warmups"] = int(out["reps"]), int(out["warmups"])
    if len(out["n_pair"]) < 2 or len(set(out["n_pair"])) != len(out["n_pair"]):
        raise ValueError(f"n_pair needs >= 2 distinct step counts, got {out['n_pair']}")
    if out["reps"] < 1:
        raise ValueError("reps must be >= 1")
    return out


def variant_runtime(rt, overrides: dict):
    """RuntimeConfig `rt` with layout-neutral runtime / kernel overrides (`{"kernels": {...}}` or bare KernelConfig
    field names). Raises ValueError on an unknown key or a layout key (the variant must reuse the loaded weights and
    the state). Needs no model config (preflight)."""
    from ergo_tpu.config import KernelConfig, RuntimeConfig
    ov = dict(overrides or {})
    if not ov:
        return rt
    base = dataclasses.asdict(rt)
    kern = dict(base.pop("kernels"))
    kern_fields = {f.name for f in dataclasses.fields(KernelConfig)}
    kern.update(ov.pop("kernels", None) or {})
    for k in list(ov):
        if k not in base and k in kern_fields:
            kern[k] = ov.pop(k)
    unknown = sorted(set(ov) - set(base)) + sorted(set(kern) - kern_fields)
    if unknown:
        raise ValueError(f"variant keys unknown to RuntimeConfig / KernelConfig: {unknown}")
    base.update(ov)
    base["kernels"] = kern
    new = RuntimeConfig.from_json(base)

    def val(r, k):
        return getattr(r, k) if hasattr(r, k) else getattr(r.kernels, k, None)
    bad = sorted(k for k in LAYOUT_KEYS if val(rt, k) != val(new, k))
    if bad:
        raise ValueError(f"variant changes layout keys {bad}: not layout-neutral (needs its own launch)")
    return new


def apply_variant(cfg, overrides: dict):
    """cfg with variant_runtime(cfg.runtime, overrides)."""
    if not overrides:
        return cfg
    return dataclasses.replace(cfg, runtime=variant_runtime(cfg.runtime, overrides))


def check_variants_static(rt, variants: list[dict], n_max: int) -> list:
    """Preflight part (no devices): every variant resolves, is layout-neutral, is not the production runtime under
    another spelling (an A-vs-A that would read as "no gain", DR#22) and allows n_max steps per call."""
    out = []
    for i, v in enumerate(variants):
        rv = variant_runtime(rt, v)
        if v and rv == rt:
            raise ValueError(f"variant {i} {v} equals the production runtime: a no-op (use {{}} for A-vs-A)")
        for f in single_flags(v or {}):
            if variant_runtime(rt, f) == rt:
                raise ValueError(f"variant {i} {v}: key {f} equals the production value: a no-op inside the bundle")
        if n_max > rv.decode_steps_per_call:
            raise ValueError(f"variant {i}: n max {n_max} > decode_steps_per_call {rv.decode_steps_per_call}")
        out.append(rv)
    return out


def _check_layout(cfg, cfg_v) -> None:
    from ergo_tpu.runtime import programs as pg
    model, kvmod = pg.default_model(), pg.default_kv()
    if model.weight_specs(cfg) != model.weight_specs(cfg_v):
        raise ValueError("variant changes the weight specs (not layout-neutral)")
    if pg.state_specs(cfg, kvmod) != pg.state_specs(cfg_v, kvmod):
        raise ValueError("variant changes the state specs (not layout-neutral)")


def _lowered_decode_text(ctx: dict, cfg, progs, b: int) -> str:
    from ergo_tpu.runtime import programs as pg
    ex = ctx["executor"]
    inp = pg.abstract_decode_input(cfg, ctx["mesh"], int(b))
    return progs.decode[int(b)].lower(ex.weights, ex.state, inp).as_text()


def single_flags(v: dict) -> list[dict]:
    """The one-key parts of a multi-key variant (`noop_per_flag`); a one-key variant has none of its own."""
    return [{k: x} for k, x in v.items()] if len(v) > 1 else []


def variant_noops(ctx: dict, sp: dict, vprogs: list, buckets_of: dict[int, list[int]]) -> list[str]:
    """Fail reasons for non-empty variants whose lowered decode program equals production's at every bucket the
    variant runs (`buckets_of[variant]`): the bench would time A against A (DR#22). Lowering only (no compile).
    `noop_per_flag` (bundle variants, review of track bundle-cfg): every key of a multi-key variant must ALSO change
    the lowered decode on its own at one of those buckets (programs built for the single flag, lowered, not
    compiled), else a flag that is a silent no-op on this backend would ride on the others' change."""
    fails = []
    base_cfg, base_progs = ctx["cfg"], ctx["programs"]
    cache: dict[int, str] = {}

    def same_everywhere(cfg_v, progs_v, bs) -> bool:
        for b in bs:
            if b not in cache:
                cache[b] = _lowered_decode_text(ctx, base_cfg, base_progs, b)
            if _lowered_decode_text(ctx, cfg_v, progs_v, b) != cache[b]:
                return False
        return True

    for i, v in enumerate(sp["variants"]):
        if not v:
            continue
        bs = buckets_of.get(i, [])
        if same_everywhere(*vprogs[i], bs):
            fails.append(f"variant {i} {v}: lowered decode HLO identical to production at buckets {bs}: a no-op "
                         "(DR#22)")
            continue
        if sp.get("noop_per_flag"):
            for f in single_flags(v):
                if same_everywhere(*variant_programs(ctx, [f])[0], bs):
                    fails.append(f"variant {i} {v}: flag {f} alone leaves the lowered decode HLO identical to "
                                 f"production at buckets {bs}: a no-op inside the bundle (DR#22, noop_per_flag)")
    return fails


def _n_all_reduce(compiled) -> int | None:
    from ergo_tpu.runtime import hlo_checks
    if compiled is None:
        return None
    return sum(1 for x in hlo_checks.collective_summary(compiled.as_text() or "") if x["kind"] == "all-reduce")


FUSED_EPILOGUE_KERNEL = "relu2_mxfp8"     # kernel_name suffix of the fused up kernel (kernels/mxfp4/kernel.py)


def _n_fusions(compiled) -> int | None:
    if compiled is None:
        return None
    return len(re.findall(r"\bfusion\(", compiled.as_text() or ""))


def _epilogue_census(ctx: dict, cfg_v, progs_v, b: int) -> tuple[dict, str | None]:
    """mxfp8_fused_epilogue variant (audit 2026-12-03 #5): the fused up kernel must be in the variant's lowered decode
    and absent from production's (Mosaic only: interpret / XLA kernels carry no kernel name), plus the compiled fusion
    counts (the separate relu2 / qdq ops should be gone: fewer fusions; information, not a bar)."""
    base_cfg, base_progs = ctx["cfg"], ctx["programs"]
    row = {"fusions_production": _n_fusions(getattr(base_progs.decode[int(b)], "compiled", None)),
           "fusions_variant": _n_fusions(getattr(progs_v.decode[int(b)], "compiled", None))}
    k = cfg_v.runtime.kernels
    if k.moe != "pallas" or k.interpret:
        row["fused_kernel_check"] = "skipped (no Mosaic kernel names)"
        return row, None
    nv = _lowered_decode_text(ctx, cfg_v, progs_v, b).count(FUSED_EPILOGUE_KERNEL)
    nb = _lowered_decode_text(ctx, base_cfg, base_progs, b).count(FUSED_EPILOGUE_KERNEL)
    row.update(fused_kernels_production=nb, fused_kernels_variant=nv)
    if nv == 0 or nb != 0:
        return row, (f"decode[{b}]: fused-epilogue kernel '{FUSED_EPILOGUE_KERNEL}' in variant {nv}x, production "
                     f"{nb}x (want > 0 and 0)")
    return row, None


def _kv_reads(ctx: dict, compiled) -> dict | None:
    from ergo_tpu.runtime import hlo_checks
    from ergo_tpu.runtime import programs as pg
    if compiled is None:
        return None
    return hlo_checks.buffer_reads(compiled.as_text() or "", pg.kv_protected_buffers(ctx["executor"].state))


def _kv_take_census(ctx: dict, cfg_v, progs_v, b: int) -> tuple[dict, str | None]:
    """kv_take_fast variant (audit 2026-12-03 #7): gathers / dynamic-slices / copies whose operand is a KV-cache
    buffer in the COMPILED decode[b], production vs variant. b == batch_lanes: the variant must gather fewer KV rows
    (none at all without ring slack: the per-layer ring take is gone); b == 1: no KV gather in the variant (XLA may
    already have turned production's one-index gather into a dynamic-slice: recorded, no bar); other b: unchanged.
    UNINFORMATIVE, not FAIL (row `kv_take_check`): production decode[B] shows no KV gather at all (the shape match of
    hlo_checks.buffer_reads did not see the take on this backend, e.g. a bitcast / relayout view): "fewer than
    production" cannot be judged, so the census gives no evidence either way (variant_parity still gates)."""
    base_progs = ctx["programs"]
    p = _kv_reads(ctx, getattr(base_progs.decode[int(b)], "compiled", None))
    v = _kv_reads(ctx, getattr(progs_v.decode[int(b)], "compiled", None))
    row = {"kv_reads_production": p, "kv_reads_variant": v}
    if p is None or v is None:
        return row, f"decode[{b}]: no compiled program for the KV-read census"
    B = int(cfg_v.runtime.batch_lanes)
    from ergo_tpu.runtime import programs as pg
    q_rows = ("bf16", (B, int(cfg_v.q_per_chip), int(cfg_v.model.head_dim)))
    if q_rows in set(pg.kv_protected_buffers(ctx["executor"].state)):
        row["kv_take_check"] = "skipped (the permuted q rows have a KV buffer shape: census ambiguous)"
        return row, None
    pg_n, vg_n = p["gather"]["n"], v["gather"]["n"]
    if int(b) == B:
        if pg_n == 0:
            row["kv_take_check"] = (f"uninformative: production decode[{b}] has no compiled gather of a KV-buffer "
                                    f"shape (variant {vg_n}); the census cannot see the ring take here")
            return row, None
        if vg_n >= pg_n or (int(cfg_v.runtime.local_ring_slack) == 0 and vg_n != 0):
            return row, f"decode[{b}]: {vg_n} KV gathers in the variant vs production {pg_n} (want fewer; 0 w/o slack)"
    elif int(b) == 1:
        if vg_n != 0:
            return row, f"decode[{b}]: {vg_n} KV gathers in the variant (want 0: dynamic_slice)"
    elif p != v:
        return row, f"decode[{b}]: KV-read census changed at a bucket the flag must not touch ({p} vs {v})"
    row["kv_take_check"] = "pass"
    return row, None


def _kv_ring_shapes(ctx: dict, cfg) -> tuple[list, list]:
    """(protected KV buffers as the compile-time kv_copy check sees them, + the same with the ring dim set to the
    local window: the window-gathered [B, W, D] the dots read when the ring has slack)."""
    from ergo_tpu.runtime import programs as pg
    prot = list(pg.kv_protected_buffers(ctx["executor"].state))
    w = int(getattr(getattr(cfg, "model", None), "local_attention_window", 0) or 0)
    win = {(dt, s[:-2] + (w, s[-1])) for dt, s in prot if w and len(s) >= 3}
    return prot, sorted(set(prot) | win)


def _kv_readout(ctx: dict, cfg, compiled, b: int) -> dict | None:
    """The KV1 readout of one compiled decode[b]: "copies" (hlo_checks.buffer_copies: the exact kv_copy match),
    "layout" (hlo_checks.ring_layout_census over the KV buffers + window shapes: values in a non-native physical
    form, permuted dims and fusions included), "scores" (top-level f32 [b, W, m <= 64] values: the score buffer,
    layout + tiling as printed, so a lane-padded k_lhs dot output shows)."""
    from ergo_tpu.runtime import hlo_checks
    if compiled is None:
        return None
    text = compiled.as_text() or ""
    prot, ring = _kv_ring_shapes(ctx, cfg)
    w = int(getattr(getattr(cfg, "model", None), "local_attention_window", 0) or 0)
    scores = []
    for i in hlo_checks.hlo_instructions(text):
        m = hlo_checks._TYPED_RE.match(i["result"])
        if i["in_fusion"] or not m or m.group(1) != "f32" or i["op"] in hlo_checks._VIEW_OPS:
            continue
        d = [int(x) for x in m.group(2).split(",") if x]
        if len(d) != 3 or w not in d:
            continue
        d.remove(w)
        if int(b) in d:
            d.remove(int(b))
        if len(d) == 1 and d[0] <= 64:
            scores.append(f"{i['op']} {i['result'][:80]} @{i['where']}")
    from collections import Counter
    return {"copies": hlo_checks.buffer_copies(text, prot), "layout": hlo_checks.ring_layout_census(text, ring),
            "scores": dict(Counter(scores).most_common(4))}


def _form(x: dict) -> str:
    on = (x.get("op_name") or "").rsplit("/", 2)
    return (f"{x['op']} {x['result']} @{x.get('where')}{' fused' if x.get('in_fusion') else ''} "
            f"[{'/'.join(on[-2:])}] <- {x['operand_op']} {x['operand_type']} -> {','.join(x.get('consumers') or [])}")


def _copies_summary(c: list[dict]) -> dict:
    """n, n per "where" (entry = once per call, loop = once per decode step), the 4 most common forms ("op result
    @where [op_name tail: k vs v, dot vs gather] <- operand-op operand-type -> consumers", layouts as printed) and
    4 names."""
    from collections import Counter
    forms = Counter(_form(x) for x in c)
    return {"n": len(c), "where": dict(Counter(f"{x.get('where')}{'/fused' if x.get('in_fusion') else ''}"
                                               for x in c)),
            "forms": dict(forms.most_common(4)), "names": [x["name"] for x in c[:4]]}


def _kv_layout_census(ctx: dict, cfg_v, progs_v, b: int) -> tuple[dict, str | None]:
    """kernels.local_ring_k_lhs variant (KV1 layout, notes/kv1-layout-handover.md (unpublished)), read on the COMPILED decode[b]
    of production AND variant after the run (the launch may keep compile_census_skip ["kv_copy"]):
    - kv_copies_*: hlo_checks.buffer_copies, the very match of the compile-time check_no_weight_copies (same 1 MB
      floor; exact protected shapes, copy / transpose ops only);
    - kv_relayout_*: hlo_checks.ring_layout_census over the KV buffers + their window-gathered shapes: any value
      whose dims are a permutation of a ring shape held in a non-native physical form (H1 [B,D,W], H2 [W,B,D], a
      relayout done by a fusion / gather), split materialized vs in_fusion;
    - kv_scores_variant: the score buffer forms (lane padding of the k_lhs dot output).
    b == batch_lanes: "pass" only when the variant has no KV copy, no materialized and no in-fusion non-native ring
    value while production has at least one of them (FAIL: variant copies or materialized relayouts; "inconclusive"
    (not pass): only in-fusion relayouts left; "uninformative" (not pass): production has none either). Other b:
    recorded only."""
    base_progs = ctx["programs"]
    p = _kv_readout(ctx, ctx.get("cfg", cfg_v), getattr(base_progs.decode[int(b)], "compiled", None), b)
    v = _kv_readout(ctx, cfg_v, getattr(progs_v.decode[int(b)], "compiled", None), b)
    if p is None or v is None:
        return {}, f"decode[{b}]: no compiled program for the kv_copy census"
    row = {"kv_copies_production": _copies_summary(p["copies"]), "kv_copies_variant": _copies_summary(v["copies"]),
           "kv_native": v["layout"]["native"]}
    for k, r in (("production", p), ("variant", v)):
        row[f"kv_relayout_{k}"] = {"materialized": _copies_summary(r["layout"]["materialized"]),
                                   "in_fusion": _copies_summary(r["layout"]["in_fusion"])}
        row[f"kv_scores_{k}"] = r["scores"]
    if int(b) != int(cfg_v.runtime.batch_lanes):
        row["kv_copy_check"] = "recorded (no bar at this bucket)"
        return row, None
    vc, vm, vf = (len(v["copies"]), len(v["layout"]["materialized"]), len(v["layout"]["in_fusion"]))
    pn = len(p["copies"]) + len(p["layout"]["materialized"]) + len(p["layout"]["in_fusion"])
    if vc or vm:
        return row, (f"decode[{b}]: {vc} KV-buffer copies / transposes + {vm} materialized non-native ring values "
                     f"in the variant (kv_copy census not clean; production {len(p['copies'])} + "
                     f"{len(p['layout']['materialized'])})")
    if vf:
        row["kv_copy_check"] = (f"inconclusive: {vf} non-native ring values inside fusions in the variant "
                                f"(relayout moved into a fusion?)")
    elif not pn:
        row["kv_copy_check"] = (f"uninformative: production decode[{b}] has no KV-buffer copy / relayout either")
    else:
        row["kv_copy_check"] = "pass"
    return row, None


def variant_census(ctx: dict, sp: dict, vprogs: list, buckets_of: dict[int, list[int]]) -> tuple[list[dict], list[str]]:
    """After the run: compiled all-reduce count of decode[b] per variant vs production. chip_psum_impl "hier" must add
    all-reduces (2 per psum_chip); an equal count means XLA folded the two psums into one (review L4) -> FAIL.
    mxfp8_fused_epilogue on (production off): the fused up kernel must be in the variant's decode (_epilogue_census).
    kv_take_fast on (production off): the KV ring gathers must be gone at b = 1 and b = B (_kv_take_census).
    local_ring_k_lhs on (production off): no KV-buffer copy / relayout left in decode[B] (_kv_layout_census)."""
    rows, fails = [], []
    base_progs = ctx["programs"]
    for i, v in enumerate(sp["variants"]):
        if not v:
            continue
        cfg_v, progs_v = vprogs[i]
        for b in buckets_of.get(i, []):
            nb = _n_all_reduce(getattr(base_progs.decode[int(b)], "compiled", None))
            nv = _n_all_reduce(getattr(progs_v.decode[int(b)], "compiled", None))
            rows.append({"variant": i, "b": int(b), "all_reduce_production": nb, "all_reduce_variant": nv})
            if cfg_v.runtime.mxfp8_fused_epilogue and not ctx["cfg"].runtime.mxfp8_fused_epilogue:
                extra, why = _epilogue_census(ctx, cfg_v, progs_v, int(b))
                rows[-1].update(extra)
                if why:
                    fails.append(f"variant {i} {v} {why}")
            if cfg_v.runtime.kernels.kv_take_fast and not ctx["cfg"].runtime.kernels.kv_take_fast:
                extra, why = _kv_take_census(ctx, cfg_v, progs_v, int(b))
                rows[-1].update(extra)
                if why:
                    fails.append(f"variant {i} {v} {why}")
            if cfg_v.runtime.kernels.local_ring_k_lhs and not ctx["cfg"].runtime.kernels.local_ring_k_lhs:
                extra, why = _kv_layout_census(ctx, cfg_v, progs_v, int(b))
                rows[-1].update(extra)
                if why:
                    fails.append(f"variant {i} {v} {why}")
            impl_v, impl_p = cfg_v.runtime.chip_psum_impl, ctx["cfg"].runtime.chip_psum_impl
            if impl_v in ("hier", "hier_ob") and impl_p == "flat" and nb is not None and nv is not None and nv <= nb:
                fails.append(f"variant {i} {v} decode[{b}]: {nv} all-reduces vs production {nb}: hier was folded "
                             "into flat by XLA (a no-op; needs an optimization barrier between the two psums)")
            if impl_v == "rd" and impl_p == "flat" and nb is not None and nv is not None and nv >= nb:
                fails.append(f"variant {i} {v} decode[{b}]: {nv} all-reduces vs production {nb}: the recursive-"
                             "doubling psum did not replace the all-chip all-reduces")
    return rows, fails


_DOT_OR_CONV = re.compile(r"\s(dot|convolution)\(")


def rope_probe_needed(variants: list[dict]) -> bool:
    return any(bool(v.get("rope_roll")) for v in variants)


def rope_roll_probe(cfg, ts: list[int], *, seed: int = 0, impl=None) -> tuple[dict, list[str]]:
    """runtime.rope_roll on THIS backend (review glue2, finding 2), before any timing is read: the lane-table RoPE
    (layers.rope_lane_tables + rope_interleaved_lanes, or `impl(x_bf16, cos_t, sin_t, pos) -> f32` for the tests) is
    compiled standalone at the production shapes ([T, q_per_chip, D] and [T, 1, D] for each T, the real
    numerics.rope_table at max_seq) and checked against the production reshape form compiled the same way:
      - its optimized HLO has no dot / convolution: the constant-index lane gather was not rewritten into a one-hot
        dot (bf16 passes on an f32 table) -- the probe holds no other contraction, so any dot is the rope's;
      - f32 output and the bf16 rounding point bitwise equal (random bf16 values + specials, positions incl. clipped;
        a NaN matches any NaN: payloads are not a model output).
    Standalone only: fusion inside the full decode may still differ, which variant_parity (gating) covers."""
    import jax
    import jax.numpy as jnp
    from ergo_tpu import numerics
    from ergo_tpu.model import layers as L
    m, rt = cfg.model, cfg.runtime
    D, G = int(m.head_dim), int(cfg.q_per_chip)
    cos, sin = numerics.rope_table(int(rt.max_seq), D, m.rope_theta)
    dev = jax.local_devices()[0]
    c_t, s_t = jax.device_put(cos, dev), jax.device_put(sin, dev)

    def new(x, c, s, p):
        if impl is not None:
            y = impl(x, c, s, p)
        else:
            y = L.rope_interleaved_lanes(L.up(x), *L.rope_lane_tables(c, s, p))
        return y, y.astype(L.BF16)

    def old(x, c, s, p):
        y = L.rope_interleaved(L.up(x), jnp.take(c, p, axis=0, mode="clip"), jnp.take(s, p, axis=0, mode="clip"))
        return y, y.astype(L.BF16)

    rng = np.random.default_rng(seed)
    specials = np.array([0.0, -0.0, 1e-40, -1e-40, 3.0e38, -3.0e38, np.inf, -np.inf, np.nan, 1.0], np.float32)
    rows, fails = [], []
    jn, jo = jax.jit(new), jax.jit(old)
    for t in sorted({int(x) for x in ts}):
        for n in sorted({G, 1}):
            x = rng.standard_normal((t, n, D)).astype(np.float32) * 4.0
            x.reshape(-1)[: specials.size] = specials[: x.size]
            xb = jax.device_put(jnp.asarray(x, dtype=L.BF16), dev)
            p = rng.integers(0, int(rt.max_seq), size=t).astype(np.int32)
            p[-1] = int(rt.max_seq) + 7                                    # clipped, as mode="clip" production
            pd = jax.device_put(p, dev)
            hlo = jn.lower(xb, c_t, s_t, pd).compile().as_text()
            dots = sorted({mt.group(1) for mt in _DOT_OR_CONV.finditer(hlo)})
            yn, yo = (tuple(np.asarray(a) for a in f(xb, c_t, s_t, pd)) for f in (jn, jo))
            bad32, bad16 = (int(np.sum((a.view(u) != b.view(u)) & ~(np.isnan(a.astype(np.float32))
                                                                 & np.isnan(b.astype(np.float32)))))
                            for a, b, u in ((yn[0], yo[0], np.uint32), (yn[1], yo[1], np.uint16)))
            rows.append({"T": t, "heads": n, "D": D, "dot_or_conv": dots, "f32_mismatch": bad32,
                         "bf16_mismatch": bad16})
            if dots:
                fails.append(f"rope_roll probe T={t} heads={n}: the compiled lane-table RoPE contains {dots} (the "
                             "lane gather was rewritten into a contraction)")
            if bad32 or bad16:
                fails.append(f"rope_roll probe T={t} heads={n}: not bitwise vs the production RoPE on "
                             f"{jax.default_backend()} ({bad32} f32 / {bad16} bf16 elements differ)")
    return {"backend": jax.default_backend(), "rows": rows}, fails


def variant_programs(ctx: dict, variants: list[dict]) -> list[tuple[Any, Any]]:
    """[(cfg_v, programs_v)]: {} -> the production programs of ctx; else programs built in-process on cfg_v
    (identical {} entries share the production programs, which is what an A-vs-A needs)."""
    from ergo_tpu.runtime.programs import build_programs
    out = []
    n_dev = int(np.prod(ctx["mesh"].devices.shape))
    for v in variants:
        if not v:
            out.append((ctx["cfg"], ctx["programs"]))
            continue
        cfg_v = apply_variant(ctx["cfg"], v)
        cfg_v.validate(n_dev)
        _check_layout(ctx["cfg"], cfg_v)
        out.append((cfg_v, build_programs(cfg_v, ctx["mesh"], ctx.get("mask"), receipts=ctx.get("receipt"))))
    return out


def bench_prompts(ctx: dict, spec_raw: dict, default_len: int) -> tuple[list[list[int]], str]:
    from ergo_tpu.runtime import gates
    for key in ("bench_prompts", "prefill_prompts"):
        if spec_raw.get(key):
            return [[int(t) for t in p] for p in spec_raw[key]], key
    S = ctx["cfg"].runtime.max_seq
    V = ctx["cfg"].model.vocab_size
    return [gates.default_prompt(V, min(int(default_len), S // 2), 1000 + i) for i in range(4)], "random"


def prompts_sha(prompts: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()


def loadavg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (AttributeError, OSError):
        return None


# ------------------------------------------------------------------------------------------------ stats
def fit_line(xs, ys) -> dict:
    """Least squares y = a + b x -> {slope, intercept, r2} (r2 None with < 3 points or no y spread)."""
    x = np.asarray(xs, np.float64)
    y = np.asarray(ys, np.float64)
    A = np.stack([np.ones_like(x), x], 1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum((y - (a + b * x)) ** 2))
    r2 = None if len(x) < 3 or ss_tot <= 0 else 1.0 - ss_res / ss_tot
    return {"slope": float(b), "intercept": float(a), "r2": r2}


def arm_stats(samples: list[dict], n_list: list[int]) -> dict:
    """Per-rep slope / overhead (ms) + pooled fit over every (n, t) sample."""
    if not samples:
        return {"n_samples": 0}
    sl = np.asarray([s["slope_ms"] for s in samples])
    ov = np.asarray([s["overhead_ms"] for s in samples])
    q1, med, q3 = (float(x) for x in np.percentile(sl, [25, 50, 75]))
    xs = [n for s in samples for n in n_list]
    ys = [s["t_ms"][str(n)] for s in samples for n in n_list]
    fit = fit_line(xs, ys)
    return {"n_samples": len(samples), "slope_ms_median": med, "slope_ms_mean": float(sl.mean()),
            "slope_ms_iqr": q3 - q1, "slope_rel_iqr": (q3 - q1) / med if med > 0 else None,
            "overhead_ms_median": float(np.median(ov)),
            "lane_pos_mean": float(np.mean([s.get("lane_pos_mean", np.nan) for s in samples])),
            "fit": {"slope_ms": fit["slope"], "intercept_ms": fit["intercept"], "r2": fit["r2"]}}


def rel_spread(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or (a + b) <= 0:
        return None
    return abs(a - b) / ((a + b) / 2)


# ------------------------------------------------------------------------------------------------ device driving
def _decode(ctx: dict, cfg, progs, b: int, n: int, lanes: list[int]):
    """One production decode call (bucket b, `lanes`) on the executor's state; returns the output after blocking."""
    import jax
    from ergo_tpu.runtime import programs as pg
    ex = ctx["executor"]
    inp = pg.make_decode_input(ex.mesh, cfg, lanes=lanes, n_steps=int(n), cancel=())
    ex.state, out = progs.decode[int(b)](ex.weights, ex.state, inp)
    jax.block_until_ready(out)
    return out


class Setup:
    """One lane setup: lane i holds `lane_prompts[i]` truncated by `shift` tokens (shift grows after a lane stopped,
    so the greedy continuation changes deterministically on every rank)."""

    def __init__(self, ctx: dict, lane_prompts: list[list[int]]):
        self.ctx = ctx
        self.lane_prompts = lane_prompts
        self.shift = 0
        self.pos: list[int] = []
        self.prefills = 0

    def prefill(self) -> bool:
        from ergo_tpu.runtime import gates
        from ergo_tpu.runtime import programs as pg
        S = self.ctx["cfg"].runtime.max_seq
        gates._reset(self.ctx["executor"])
        self.pos, ok = [], True
        for lane, p in enumerate(self.lane_prompts):
            ids = list(p[: max(1, len(p) - self.shift)])
            out = gates._prefill(self.ctx, ids, lane, max(1, S - len(ids)))
            ok &= not bool(pg.read_replicated(out.finished)) and bool(pg.read_replicated(out.health))
            self.pos.append(len(ids))
        self.prefills += 1
        return ok

    def room(self) -> int:
        return self.ctx["cfg"].runtime.max_seq - 1 - max(self.pos)

    def advance(self, lanes: list[int], counts) -> None:
        for ln in lanes:
            self.pos[ln] += int(counts[ln])


def _timed_call(ctx, arm, cfg, progs, n, setup) -> tuple[float, bool, bool]:
    from ergo_tpu.runtime import programs as pg
    t0 = time.perf_counter()
    out = _decode(ctx, cfg, progs, arm["b"], n, arm["lanes"])
    dt = (time.perf_counter() - t0) * 1e3
    cnt = pg.read_replicated(out.counts)
    setup.advance(arm["lanes"], cnt)
    full = all(int(cnt[ln]) == int(n) for ln in arm["lanes"])
    return dt, full, bool(pg.read_replicated(out.health))


def run_group(ctx: dict, group: dict, vprogs: list, sp: dict, log: dict) -> None:
    """Warm up and time every arm of one lane setup, interleaved; samples go into arm["samples"]."""
    n_list = sp["n_pair"]
    arms = group["arms"]
    setup = Setup(ctx, group["lane_prompts"])
    per_rep = sum(n_list) * len(arms)
    in_row = 0                 # consecutive failed setups / reps (reset by every valid rep)

    def fresh(reason: str | None) -> None:
        """Re-prefill the setup; `reason` (a lane stopped / health false) shifts the prefixes by one more token."""
        nonlocal in_row
        while True:
            if reason is not None:
                in_row += 1
                setup.shift += 1
                log["setup_retries"] += 1
                log["retry_reasons"].append(f"{group['name']}: {reason}")
                if in_row > sp["max_setup_retries"]:
                    raise _GiveUp(f"group {group['name']}: {in_row - 1} re-prefills in a row without a valid rep "
                                  f"(last: {reason})")
            if setup.prefill():
                if setup.room() < per_rep:
                    raise ValueError(f"group {group['name']}: max_seq leaves {setup.room()} positions, one rep needs "
                                     f"{per_rep} (shorter prompts or fewer / smaller n_pair)")
                return
            reason = "a lane stopped at prefill"
    try:
        fresh(None)
        for _ in range(sp["warmups"]):
            if setup.room() < per_rep:
                fresh(None)
            for arm in arms:
                cfg, progs = vprogs[arm["variant"]]
                for n in n_list:
                    _, full, h = _timed_call(ctx, arm, cfg, progs, n, setup)
                    log["health"].append(h)
                    if not (full and h):
                        fresh("warmup: lane stopped" if h else "warmup: health false")
        rep = 0
        while rep < sp["reps"]:
            if setup.room() < per_rep:
                fresh(None)
            order = arms[rep % len(arms):] + arms[: rep % len(arms)]
            ns = n_list if rep % 2 == 0 else list(reversed(n_list))
            got: dict[int, dict] = {}
            pos0: dict[int, float] = {}
            stopped = sick = False
            for arm in order:
                cfg, progs = vprogs[arm["variant"]]
                pos0[arm["id"]] = float(np.mean([setup.pos[ln] for ln in arm["lanes"]]))   # KV length (review L12)
                t = {}
                for n in ns:
                    dt, full, h = _timed_call(ctx, arm, cfg, progs, n, setup)
                    log["health"].append(h)
                    stopped |= not full
                    sick |= not h
                    t[str(n)] = dt
                got[arm["id"]] = t
            if stopped or sick:
                log["invalid_samples"] += 1
                fresh("health false" if sick else "a lane stopped in a timed call")
                continue                  # the rep is redone on a fresh setup (same rep index)
            in_row = 0
            for arm in arms:
                t = got[arm["id"]]
                f = fit_line(n_list, [t[str(n)] for n in n_list])
                arm["samples"].append({"rep": rep, "t_ms": t, "slope_ms": f["slope"],
                                       "overhead_ms": f["intercept"], "lane_pos_mean": pos0[arm["id"]]})
            rep += 1
        if sp["profile"]:
            profile_group(ctx, group, vprogs, sp, setup, log)
    except _GiveUp as e:
        group["error"] = str(e)
    group["setup"] = {"shift": setup.shift, "prefills": setup.prefills}


class _GiveUp(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ profile
def _trace_files(d: Path) -> list[Path]:
    """Files of OUR local trace dir (just written; small tree). Never used on a bucket (no recursive ls there)."""
    return sorted(p for p in d.rglob("*") if p.is_file())


def profile_wanted(arm_name: str, variant: int, want) -> bool:
    """`profile_arms` set: exactly those arm names (any variant, e.g. "b6/v2"); unset / empty: every arm of variant 0."""
    return arm_name in want if want else variant == 0


def trace_calls(ctx: dict, sp: dict, prof: dict, arm_name: str, run_calls, meta: dict) -> None:
    """Bracket `run_calls()` (-> counts_ok) with jax.profiler into <run_dir>/xprof/<arm_name, / -> _>/ and record the
    trace's EXACT files in prof["traces"] (or why not in prof["skipped"]). DR#30: no trace below
    `profile_min_free_bytes` free or once `profile_total_max_bytes` were written; a trace over `profile_max_bytes` is
    flagged `over_cap` (the caller fails the run). SPMD: every rank runs the same calls whatever happens to its trace
    (only start / stop is per rank: a full disk or a profiler error on one host never changes its control flow).
    Shared by decode_bench / spec_verify_cost (profile_group) and spec_speed (its arms)."""
    import jax
    from ergo_tpu.runtime.worker import run_paths
    run = ctx["run"]
    run_dir = Path(run_paths(run)["run_dir"])
    total_cap = sp.get("profile_total_max_bytes")
    out_dir = run_dir / "xprof" / arm_name.replace("/", "_")
    free = shutil.disk_usage(run_dir if run_dir.exists() else run_dir.parent).free
    so_far = sum(t["bytes"] for t in prof["traces"])
    started, why = False, None
    if free < int(sp["profile_min_free_bytes"]):
        why = f"free disk {free} B < profile_min_free_bytes (DR#30)"
    elif total_cap is not None and so_far >= int(total_cap):
        why = f"trace bytes so far {so_far} >= profile_total_max_bytes {total_cap} (DR#30)"
    else:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            jax.profiler.start_trace(str(out_dir))
            started = True
        except Exception as e:  # noqa: BLE001  (a profiler failure never voids the timing numbers)
            why = f"profiler start error {e!r}"
    counts_ok = False
    try:
        counts_ok = bool(run_calls())
    finally:
        if started:
            try:
                jax.profiler.stop_trace()
            except Exception as e:  # noqa: BLE001
                why = f"profiler stop error {e!r}"
    if why is not None:
        prof["skipped"].append({"arm": arm_name, "reason": why})
        return
    files = []
    upload = ((run.get("artifacts") or {}).get("upload") or "").rstrip("/")
    for f in _trace_files(out_dir):
        rel = f.relative_to(run_dir).as_posix()
        files.append({"rel_path": rel, "bytes": f.stat().st_size,
                      "object": f"{upload}/{run['run_id']}/rank{ctx.get('rank', 0)}/{rel}" if upload else None})
    total = sum(x["bytes"] for x in files)
    prof["traces"].append(dict({"arm": arm_name}, **meta, counts_ok=counts_ok, files=files, bytes=total,
                               over_cap=total > int(sp["profile_max_bytes"])))


def profile_group(ctx, group, vprogs, sp, setup, log) -> None:
    prof = log["profile"]
    n_hi = max(sp["n_pair"])
    want = sp.get("profile_arms")
    for arm in group["arms"]:
        if not profile_wanted(arm["name"], arm["variant"], want):
            continue
        calls = int(sp["profile_calls"])
        if setup.room() < calls * n_hi:
            setup.prefill()
        cfg, progs = vprogs[arm["variant"]]

        def run_calls(arm=arm, cfg=cfg, progs=progs, calls=calls) -> bool:
            ok = True
            for _ in range(calls):
                _, full, h = _timed_call(ctx, arm, cfg, progs, n_hi, setup)
                ok &= full and h
            return ok

        st = arm.get("stats") or arm_stats(arm["samples"], sp["n_pair"])
        trace_calls(ctx, sp, prof, arm["name"], run_calls, {
            "b": arm["b"], "variant": arm["variant"], "lanes": len(arm["lanes"]), "calls": calls, "n_steps": n_hi,
            "steps": calls * n_hi, "tokens": calls * n_hi * len(arm["lanes"]),
            "slope_ms": st.get("slope_ms_median"), "module_re": "decode"})


def manifest_name(gate: str) -> str:
    """Per gate (a ladder that profiles decode_bench AND spec_verify_cost keeps both); collect.PROFILING_GATES."""
    return f"xprof_manifest-{gate}.json"


def write_manifest(ctx: dict, prof: dict, gate: str = "decode_bench") -> str | None:
    from ergo_tpu.runtime.worker import run_paths
    if not prof["traces"] and not prof["skipped"]:
        return None
    run = ctx["run"]
    path = Path(run_paths(run)["run_dir"]) / manifest_name(gate)
    path.parent.mkdir(parents=True, exist_ok=True)
    man = {"run_id": run.get("run_id"), "rank": ctx.get("rank", 0),
           "upload_root": ((run.get("artifacts") or {}).get("upload") or None), "backend": _backend(),
           "gate": gate, "traces": prof["traces"], "skipped": prof["skipped"],
           "warnings": [f"{t['arm']}: counts_ok false (a traced call was not full / healthy / consistent): its "
                        "per-step numbers are not valid (xprof_breakdown refuses it)"
                        for t in prof["traces"] if not t.get("counts_ok", True)],
           "how": "python scripts/perf/xprof_breakdown.py <this manifest> [--print-cp] --out OUT"}
    path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    return str(path)


def _backend() -> str:
    import jax
    return jax.default_backend()


# ------------------------------------------------------------------------------------------------ plans
def _arm(name, kind, b, lanes, variant, **extra) -> dict:
    return dict(name=name, kind=kind, b=int(b), lanes=list(lanes), variant=int(variant), samples=[], **extra)


def bench_groups(ctx: dict, sp: dict, prompts: list[list[int]]) -> list[dict]:
    """decode_bench plan: one group per b (b lanes, prompts cycled) and per R (prefix lanes of prompt 0)."""
    B = ctx["cfg"].runtime.batch_lanes
    nv = len(sp["variants"])
    groups = []
    for b in sp["b_list"]:
        if b > B:
            raise ValueError(f"b {b} > batch_lanes {B}")
        lp = [prompts[i % len(prompts)] for i in range(b)]
        groups.append({"name": f"b{b}", "lane_prompts": lp,
                       "arms": [_arm(f"b{b}/v{v}", "b", b, range(b), v) for v in range(nv)]})
    if sp["R"]:
        r_max = max(sp["R"])
        p = prompts[0]
        n0 = len(p) - r_max
        if n0 < 1:
            raise ValueError(f"prompt 0 has {len(p)} tokens, prefix lanes need > {r_max}")
        for R in sp["R"]:
            if R > B:
                raise ValueError(f"R {R} > batch_lanes {B}")
            lp = [p[: n0 + r + 1] for r in range(R)]
            groups.append({"name": f"R{R}", "lane_prompts": lp, "n0": n0,
                           "arms": [_arm(f"R{R}/v{v}", "R", R, range(R), v, n0=n0) for v in range(nv)]})
    k = 0
    for g in groups:
        for a in g["arms"]:
            a["id"] = k
            k += 1
    return groups


# ------------------------------------------------------------------------------------------------ verdict
def aa_pairs(variants: list[dict]) -> list[tuple[int, int]]:
    out = []
    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            if variants[i] == variants[j]:
                out.append((i, j))
    return out


def evaluate(groups: list[dict], sp: dict, log: dict, *, aa_groups=None, aa_fallback: bool = True
             ) -> tuple[dict, list[str]]:
    """A-vs-A, IQR, R^2, health, loadavg checks -> (summary, fail reasons)."""
    fails: list[str] = []
    aa: list[dict] = []
    pairs = aa_pairs(sp["variants"])
    for g in groups:
        if g.get("error"):
            fails.append(g["error"])
        by_v = {a["variant"]: a for a in g["arms"] if a["kind"] != "R1ref"}
        for i, j in pairs:
            if i in by_v and j in by_v:
                s = rel_spread(by_v[i]["stats"].get("slope_ms_median"), by_v[j]["stats"].get("slope_ms_median"))
                aa.append({"group": g["name"], "variants": [i, j], "method": "identical variants", "spread": s})
        if aa_fallback and not pairs and 0 in by_v and len(by_v[0]["samples"]) >= 2:   # even vs odd reps, variant 0
            sl = [s["slope_ms"] for s in by_v[0]["samples"]]
            aa.append({"group": g["name"], "variants": [0, 0], "method": "even vs odd reps",
                       "spread": rel_spread(float(np.median(sl[0::2])), float(np.median(sl[1::2])))})
    if aa_groups:
        aa.extend(aa_groups)
    for x in aa:
        if x["spread"] is None or x["spread"] > float(sp["max_aa_spread"]):
            fails.append(f"A-vs-A {x['group']} {x['method']}: spread {x['spread']} > {sp['max_aa_spread']}")
    for g in groups:
        for a in g["arms"]:
            st = a["stats"]
            if st.get("n_samples", 0) == 0:
                continue
            ri = st.get("slope_rel_iqr")
            if sp.get("max_rel_iqr") is not None and (ri is None or ri >= float(sp["max_rel_iqr"])):
                fails.append(f"{a['name']}: slope rel IQR {ri} >= {sp['max_rel_iqr']}")
            if sp.get("min_r2") is not None:
                r2 = st["fit"]["r2"]
                if r2 is None or r2 < float(sp["min_r2"]):
                    fails.append(f"{a['name']}: slope fit R^2 {r2} < {sp['min_r2']}")
    if not all(log["health"]):
        fails.append(f"health false on {log['health'].count(False)} of {len(log['health'])} calls")
    la = log["loadavg_end"]      # the start sample follows READY: the startup compile's threads inflate it (review L5)
    if sp.get("max_loadavg") is not None and la and la[0] >= float(sp["max_loadavg"]):
        fails.append(f"loadavg at end {la} >= {sp['max_loadavg']} on rank 0 (co-tenant load, DR#20; start "
                     f"{log['loadavg_start']})")
    return {"aa": aa, "max_aa_spread_seen": max((x["spread"] for x in aa if x["spread"] is not None), default=None)}, \
        fails


def run_bench(ctx: dict, name: str, groups: list[dict], sp: dict, *, n_expected: int, counted_kinds=("b", "R"),
              extra: dict | None = None, post=None, aa_fallback: bool = True, pre=None) -> dict:
    """Shared driver (decode_bench, spec_verify_cost): run the groups, compute stats, seal with gates.finish."""
    from ergo_tpu.runtime import gates, observe
    log = {"health": [], "setup_retries": 0, "retry_reasons": [], "invalid_samples": 0, "loadavg_start": loadavg(),
           "loadavg_end": None,
           "profile": {"traces": [], "skipped": []}}
    vprogs = variant_programs(ctx, sp["variants"])
    buckets_of: dict[int, list[int]] = {}
    for g in groups:
        for a in g["arms"]:
            buckets_of.setdefault(a["variant"], [])
            if a["b"] not in buckets_of[a["variant"]]:
                buckets_of[a["variant"]].append(a["b"])
    t0 = time.perf_counter()
    noop = variant_noops(ctx, sp, vprogs, buckets_of)     # before any timing: a no-op variant voids the run (DR#22)
    pre_out = None
    if not noop:
        pre_out = pre() if pre else None      # e.g. S0 route taps (before the groups: it overwrites lane 0's KV)
        for g in groups:
            run_group(ctx, g, vprogs, sp, log)
            for a in g["arms"]:
                a["stats"] = arm_stats(a["samples"], sp["n_pair"])
            observe.log("decode_bench_group", gate=name, group=g["name"],
                        slopes={a["name"]: a["stats"].get("slope_ms_median") for a in g["arms"]})
    else:
        for g in groups:
            for a in g["arms"]:
                a["stats"] = arm_stats(a["samples"], sp["n_pair"])
    log["loadavg_end"] = loadavg()
    gates._reset(ctx["executor"])
    summary, fails = evaluate(groups, sp, log, aa_groups=(post(groups) if post and not noop else None),
                              aa_fallback=aa_fallback)
    fails = noop + fails
    vcensus, vfails = variant_census(ctx, sp, vprogs, buckets_of) if not noop else ([], [])
    fails += vfails
    rprobe = None
    if not noop and rope_probe_needed(sp.get("variants", [])):
        ts = sorted({b for bs in buckets_of.values() for b in bs} | set(ctx["cfg"].runtime.prefill_chunks))
        try:
            rprobe, rfails = rope_roll_probe(ctx["cfg"], ts)
        except Exception as e:  # noqa: BLE001  (an unchecked rope_roll is a fail, never a silent pass)
            rprobe, rfails = {"error": repr(e)[:300]}, [f"rope_roll probe error: {e!r}"[:300]]
        fails += rfails
    hbm = hbm_after(ctx, vprogs)
    if hbm.get("error"):
        fails.append(hbm["error"])
    n_compared = sum(len(a["samples"]) for g in groups for a in g["arms"] if a["kind"] in counted_kinds)
    manifest = write_manifest(ctx, log["profile"], name) if sp["profile"] else None
    over = [t["arm"] for t in log["profile"]["traces"] if t["over_cap"]]
    if over:
        fails.append(f"trace bytes over profile_max_bytes for {over} (DR#30)")
    if sp["profile"] and sp.get("profile_arms"):
        names = {a["name"] for g in groups for a in g["arms"]}
        lost = [x for x in sp["profile_arms"] if x not in names]
        if lost:                          # a typo would silently capture nothing: the trace the ladder was for
            fails.append(f"profile_arms {lost} match no arm (arms: {sorted(names)})")
    res: dict[str, Any] = {
        "kind_note": "measurement: in-program slope (DR#18/#20); ms per decode step / per call",
        "label": f"[M {_backend()}] rank {ctx.get('rank', 0)}", "rank": ctx.get("rank", 0),
        "spec": {k: v for k, v in sp.items()}, "groups": [_group_out(g) for g in groups],
        "health": all(log["health"]), "n_calls": len(log["health"]), "setup_retries": log["setup_retries"],
        "retry_reasons": log["retry_reasons"][:50],
        "invalid_samples": log["invalid_samples"], "loadavg": [log["loadavg_start"], log["loadavg_end"]],
        "seconds": time.perf_counter() - t0, "xprof_manifest": manifest, "profile": log["profile"],
        "n_compared": n_compared, "n_expected": n_expected, "fail_reasons": fails, "ok": not fails,
        "variant_census": vcensus, "rope_roll_probe": rprobe, "hbm_after": hbm, "bars_vs_default": bars_vs_default(sp), **summary}
    if extra:
        res.update(extra(groups, pre_out) if callable(extra) else extra)
    out = gates.finish(ctx, name, res, kind="meas")
    out["kind"] = "measurement"           # never satisfies a ladder `requires` (ladder.py; review M4 / M1)
    return out


def bars_vs_default(sp: dict, defaults: dict | None = None) -> dict:
    d = DEFAULTS if defaults is None else defaults
    return {k: {"used": sp.get(k), "default": d.get(k)} for k in BAR_KEYS if k in sp and sp.get(k) != d.get(k)}


def hbm_after(ctx: dict, vprogs: list) -> dict:
    """MEAS live compiles are not sum-admitted at startup (review M3): the HBM SUM over every resident executable
    (production + variants + gate-only programs) after the step, plus device 0's memory_stats. Over budget -> a fail
    reason (the numbers were measured over budget: not trusted).
    The production programs (ctx["programs"]: startup decode, the prefill chunk the bench prefills through, score...)
    stay resident whether or not an arm is {} (review glue2: an all-non-empty A-vs-A left them out), so they are always
    counted, once, under prod/; every other arm's programs under v{i}/."""
    from ergo_tpu.runtime import compile as cmp
    from ergo_tpu.runtime import gates
    exes: dict = {}
    prod = ctx.get("programs")
    seen = set()
    for i, progs in [(None, prod)] + [(i, p) for i, (_, p) in enumerate(vprogs)]:
        if id(progs) in seen or progs is None or not hasattr(progs, "compiled_programs"):
            continue
        seen.add(id(progs))
        tag = "prod" if progs is prod else f"v{i}"
        for k, e in progs.compiled_programs().items():
            exes[f"{tag}/{k}"] = e
    for cp, (_, _, e) in getattr(gates, "_ROUTE_TAPS", {}).items():
        exes[f"route_taps_{cp}"] = e
    out: dict = {}
    try:
        out = dict(cmp.hbm_sum_admission(exes, ctx["cfg"]))
    except cmp.AdmissionError as e:
        out = {"error": f"HBM sum after the step: {e}"}
    except Exception as e:  # noqa: BLE001  (a missing memory_analysis never voids the numbers)
        out = {"available": False, "note": repr(e)[:200]}
    try:
        import jax
        ms = jax.local_devices()[0].memory_stats() or {}
        out["device0"] = {k: ms.get(k) for k in ("bytes_in_use", "peak_bytes_in_use", "largest_free_block_bytes",
                                                  "bytes_limit") if k in ms}
    except Exception:  # noqa: BLE001
        pass
    return out


def _group_out(g: dict) -> dict:
    return {"name": g["name"], "n0": g.get("n0"), "lane_prompt_lens": [len(p) for p in g["lane_prompts"]],
            "setup": g.get("setup"), "error": g.get("error"),
            "arms": [{k: v for k, v in a.items() if k != "id"} for a in g["arms"]]}


# ------------------------------------------------------------------------------------------------ gate entry
def decode_bench(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    raw = gates.gate_spec(ctx)
    sp = resolve_spec(raw)
    prompts, src = bench_prompts(ctx, raw, sp["bench_prompt_len"])
    check_variants_static(ctx["cfg"].runtime, sp["variants"], max(sp["n_pair"]))
    groups = bench_groups(ctx, sp, prompts)
    n_exp = sum(len(g["arms"]) for g in groups) * sp["reps"]
    def extra(gs, _pre):
        return {"prompts": {"source": src, "lens": [len(p) for p in prompts], "sha": prompts_sha(prompts)},
                "table": table(gs)}
    return run_bench(ctx, "decode_bench", groups, sp, n_expected=n_exp, extra=extra)


def table(groups: list[dict]) -> list[dict]:
    rows = []
    for g in groups:
        for a in g["arms"]:
            st = a.get("stats") or {}
            rows.append({"arm": a["name"], "b": a["b"], "lanes": len(a["lanes"]),
                         "slope_ms": st.get("slope_ms_median"), "rel_iqr": st.get("slope_rel_iqr"),
                         "overhead_ms": st.get("overhead_ms_median"), "r2": (st.get("fit") or {}).get("r2"),
                         "ms_per_token": (st["slope_ms_median"] / len(a["lanes"])
                                          if st.get("slope_ms_median") is not None else None)})
    return rows


def run_gate(ctx: dict) -> dict:
    return decode_bench(ctx)


def check_static(rt, spec: dict, sp: dict) -> None:
    """Every check that needs only run.runtime + the gate spec (preflight; review H1/L8): variants, n_pair vs
    decode_steps_per_call, b / R vs batch_lanes, prompt 0 longer than max(R), prompts within max_seq."""
    check_variants_static(rt, sp["variants"], max(sp["n_pair"]))
    for b in sp["b_list"] + sp["R"]:
        if not 1 <= b <= rt.batch_lanes:
            raise ValueError(f"lane count {b} outside [1, batch_lanes {rt.batch_lanes}]")
    prompts = spec.get("bench_prompts") or spec.get("prefill_prompts")
    if prompts:
        if sp["R"] and len(prompts[0]) <= max(sp["R"]):
            raise ValueError(f"prompt 0 has {len(prompts[0])} tokens, prefix lanes need > {max(sp['R'])}")
        if max(len(p) for p in prompts) >= rt.max_seq:
            raise ValueError(f"a prompt has >= max_seq {rt.max_seq} tokens")
    if sp["profile"] and sp.get("profile_arms") is not None and not isinstance(sp["profile_arms"], list):
        raise ValueError("profile_arms must be a list of arm names or null (= every variant-0 arm)")
    if sp["profile"] and sp.get("profile_arms"):
        nv = len(sp["variants"])
        names = {f"{k}{b}/v{v}" for k, bs in (("b", sp["b_list"]), ("R", sp["R"])) for b in bs for v in range(nv)}
        lost = [x for x in sp["profile_arms"] if x not in names]
        if lost:
            raise ValueError(f"profile_arms {lost} match no arm of this plan ({sorted(names)})")


def preflight(run: dict) -> None:
    """worker.gate_preflight / ladder.preflight: a bad spec stops the run BEFORE the weight load."""
    from ergo_tpu.runtime.worker import runtime_config
    spec = dict((run or {}).get("gate") or {})
    check_static(runtime_config(run or {}), spec, resolve_spec(spec))


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this bench runs (B5: AOT before READY when it is a gating step; as a MEAS step with
    `requires` it may live-compile): the prefill chunks of the prompts and decode[b] for every b and R."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    sp = resolve_spec(spec)
    rt = cfg.runtime
    keys: set[tuple] = {("decode", b) for b in sp["b_list"] + sp["R"]}
    lens = [len(p) for p in (spec.get("bench_prompts") or spec.get("prefill_prompts") or [])] \
        or [min(int(sp["bench_prompt_len"]), rt.max_seq // 2)]
    if sp["R"]:                                    # prefix lanes of prompt 0
        lens += list(range(max(1, lens[0] - max(sp["R"]) + 1), lens[0] + 1))
    for n in lens:
        keys |= {("prefill", c) for c, _ in plan_prompt_chunks(int(n), rt)}
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], k[1]))]


def main(argv: list[str] | None = None) -> int:
    print("decode_bench needs the loaded model: run it with `ergo launch --mode gate:decode_bench --gate-json @FILE` "
          "(see the module docstring for the gate keys)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
