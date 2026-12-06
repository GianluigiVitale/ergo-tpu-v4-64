"""S0 verify cost on real weights (PLAN S0, SPEC-DECODE §9 S0): thin wrapper over decode_bench in `prefix_lanes` mode.

Per prompt (3) and decode bucket R (1, 4, 5, 8, 9, 16): R lanes hold `prompt[:n0 + r]` (r = 0..R-1, n0 = len -
max(R)), the proxy of ONE lane verifying R consecutive tokens (same rows, routing, per-row KV reads and collectives
as a v1 verify; attention reads R lanes' KV, an upper bound until a shared-lane kernel exists). Each R arm is
interleaved with two R=1 arms on lane R-1 (A and A'); in-program least-squares slope over n_steps 4, 8, 16, 5 reps.
T(R) = slope of the R arm, T(1) = the interleaved R=1 slope, ratio T(R)/T(1) per prompt.

`route_taps` (default on): the gate-only route-taps program shared with PX2 router_stats (gates.route_taps_program:
ONE compile at the largest prefill chunk, never a production program; production HLO is unchanged) returns the top-k
expert ids of every MoE layer for the prompt's first chunk (prompts longer than it are cut); D(R) = distinct experts in
R consecutive rows (all windows), the busiest mesh row's distinct experts and max routes per owner row, mean / p95
per layer.

Pass (meas, fail closed): n_compared = n_prompts (planned, 3) x buckets x reps (R arms; fewer prompts found -> short
count -> INVALID); A-vs-A spread of the R=1 slope <= 3 % in
every group; slope fit R^2 >= 0.99 on every arm; health on every call. Then
`python scripts/spec_cost_model.py --in gate-spec_verify_cost.rank0.json` (K choice, DP7).

run.json `gate` keys (defaults): buckets [1,4,5,8,9,16], n_steps [4,8,16], reps 5, warmups 2, n_prompts 3,
verify_prompts (else prefill_prompts, else decode_prompts, else random 256), route_taps true, max_aa_spread 0.03,
min_r2 0.99, profile false. Each arm records lane_pos_mean (the R=1 refs advance faster than the R arm: KV length
drift, review L12). `preflight(run)` checks the spec against run.runtime before the weight load. The result is
`kind: "measurement"`.

`ergo launch --mode gate:spec_verify_cost --gate-json @scratch/gate_prompts_v2.json` (MEAS: may live-compile).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True

S0_DEFAULTS: dict[str, Any] = {
    "buckets": [1, 4, 5, 8, 9, 16], "n_steps": [4, 8, 16], "reps": 5, "warmups": 2, "n_prompts": 3,
    "route_taps": True, "max_aa_spread": 0.03, "min_r2": 0.99, "max_rel_iqr": None, "profile": False,
    "profile_calls": 2, "profile_arms": None, "profile_max_bytes": 500_000_000,
    "profile_min_free_bytes": 2_000_000_000, "max_loadavg": 20.0, "max_setup_retries": 4, "verify_prompt_len": 256,
}


def _db():
    """scripts/tpu/decode_bench.py (same loader as the worker's gate import: scripts/ is not a package)."""
    name = "ergo_gate_decode_bench"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parent / "decode_bench.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def resolve(raw: dict) -> dict:
    sp = dict(S0_DEFAULTS)
    sp.update({k: v for k, v in raw.items() if k in sp})
    sp["buckets"] = sorted({int(b) for b in sp["buckets"]})
    sp["n_steps"] = [int(n) for n in sp["n_steps"]]
    if 1 not in sp["buckets"]:
        raise ValueError("buckets must contain 1 (T(1) is the reference)")
    if len(sp["n_steps"]) < 2:
        raise ValueError("n_steps needs >= 2 distinct values")
    # decode_bench names: n_pair = n_steps; one variant (production programs)
    db = _db()
    out = db.resolve_spec({**{k: v for k, v in sp.items() if k in db.DEFAULTS}, "n_pair": sp["n_steps"],
                           "variants": [{}], "b_list": [], "R": sp["buckets"]})
    out.update(buckets=sp["buckets"], n_steps=sp["n_steps"], n_prompts=int(sp["n_prompts"]),
               route_taps=bool(sp["route_taps"]), verify_prompt_len=int(sp["verify_prompt_len"]))
    return out


def verify_prompts(ctx: dict, raw: dict, sp: dict) -> tuple[list[list[int]], str]:
    from ergo_tpu.runtime import gates
    for key in ("verify_prompts", "prefill_prompts", "decode_prompts"):
        if raw.get(key):
            return [[int(t) for t in p] for p in raw[key]][: sp["n_prompts"]], key
    rt, V = ctx["cfg"].runtime, ctx["cfg"].model.vocab_size
    n = min(sp["verify_prompt_len"], rt.max_seq // 2)
    return [gates.default_prompt(V, n, 2000 + i) for i in range(sp["n_prompts"])], "random"


def plan(ctx: dict, sp: dict, prompts: list[list[int]]) -> list[dict]:
    db = _db()
    B = ctx["cfg"].runtime.batch_lanes
    r_max = max(sp["buckets"])
    if r_max > B:
        raise ValueError(f"bucket {r_max} > batch_lanes {B}")
    groups, k = [], 0
    for pi, p in enumerate(prompts):
        n0 = len(p) - r_max
        if n0 < 1:
            raise ValueError(f"prompt {pi} has {len(p)} tokens, prefix lanes need > {r_max}")
        for R in sp["buckets"]:
            arms = [db._arm(f"p{pi}/R{R}", "R", R, range(R), 0, n0=n0, prompt=pi),
                    db._arm(f"p{pi}/R{R}/ref1a", "R1ref", 1, [R - 1], 0, prompt=pi),
                    db._arm(f"p{pi}/R{R}/ref1b", "R1ref", 1, [R - 1], 0, prompt=pi)]
            for a in arms:
                a["id"] = k
                k += 1
            groups.append({"name": f"p{pi}/R{R}", "prompt": pi, "R": R, "n0": n0,
                           "lane_prompts": [p[: n0 + r + 1] for r in range(R)], "arms": arms})
    return groups


def aa_groups(groups: list[dict]) -> list[dict]:
    db = _db()
    out = []
    for g in groups:
        a, b = (x["stats"].get("slope_ms_median") for x in g["arms"] if x["kind"] == "R1ref")
        out.append({"group": g["name"], "variants": [0, 0], "method": "R=1 A vs A' (interleaved)",
                    "spread": db.rel_spread(a, b)})
    return out


def cost_table(groups: list[dict], buckets: list[int]) -> dict:
    """T(R) per prompt and averaged: ms per decode step of the R arm, the interleaved R=1 slope, ratio."""
    per: dict[int, list[dict]] = {R: [] for R in buckets}
    for g in groups:
        arm = next(x for x in g["arms"] if x["kind"] == "R")
        refs = [s["slope_ms"] for x in g["arms"] if x["kind"] == "R1ref" for s in x["samples"]]
        t_r = arm["stats"].get("slope_ms_median")
        t_1 = float(np.median(refs)) if refs else None
        per[g["R"]].append({"prompt": g["prompt"], "n0": g["n0"], "T_R_ms": t_r, "T_1_ms": t_1,
                            "ratio": (t_r / t_1) if (t_r is not None and t_1) else None,
                            "overhead_ms": arm["stats"].get("overhead_ms_median"),
                            "r2": (arm["stats"].get("fit") or {}).get("r2")})
    T = {}
    for R, rows in per.items():
        ok = [r for r in rows if r["ratio"] is not None]
        T[str(R)] = {"T_R_ms_mean": float(np.mean([r["T_R_ms"] for r in ok])) if ok else None,
                     "ratio_mean": float(np.mean([r["ratio"] for r in ok])) if ok else None,
                     "per_prompt": rows}
    t1 = [r["T_1_ms"] for rows in per.values() for r in rows if r["T_1_ms"] is not None]
    return {"T_step_ms": float(np.median(t1)) if t1 else None, "T": T}


# ------------------------------------------------------------------------------------------------ route taps
def prefill_routes(ctx: dict, ids: list[int]) -> tuple[dict[int, np.ndarray], int]:
    """Prefill `ids` (lane 0, start 0, ONE chunk = the largest prefill chunk, ids truncated to it) through the shared
    gate-only taps program (gates.route_taps_call; one compile shared with router_stats, review M5) ->
    ({moe layer: int [n, K] expert ids}, n). Donates and returns the executor state (no KV copy; lane 0's KV is
    overwritten: call before the lane setups)."""
    from ergo_tpu.runtime import gates
    cp = max(ctx["cfg"].runtime.prefill_chunks)
    n = min(len(ids), cp)
    taps = gates.route_taps_call(ctx, list(ids[:n]), cp)
    return {i: a.astype(np.int64) for i, (a, _m) in taps.items()}, n


def window_stats(idx: np.ndarray, R: int, n_experts: int, me: int) -> dict:
    """idx int [n, K] -> over every window of R consecutive rows: distinct experts, the busiest mesh row's distinct
    experts (owner row = expert // (E / me)) and max routes landing on one owner row; mean / p95 each."""
    n = idx.shape[0]
    if n < R:
        return {"windows": 0}
    hit = np.zeros((n + 1, n_experts), np.int32)
    np.add.at(hit, (np.repeat(np.arange(1, n + 1), idx.shape[1]), idx.reshape(-1)), 1)
    cs = np.cumsum(hit, axis=0)
    cnt = cs[R:] - cs[:-R]                                            # [n - R + 1, E] routes per expert per window
    rows = cnt.reshape(cnt.shape[0], me, n_experts // me)
    distinct = (cnt > 0).sum(-1)
    row_distinct = (rows > 0).sum(-1).max(-1)
    row_routes = rows.sum(-1).max(-1)

    def mp(x):
        return {"mean": float(np.mean(x)), "p95": float(np.percentile(x, 95))}
    return {"windows": int(cnt.shape[0]), "distinct": mp(distinct), "row_distinct": mp(row_distinct),
            "row_routes_max": mp(row_routes)}


def route_stats(ctx: dict, prompts: list[list[int]], buckets: list[int]) -> dict:
    cfg = ctx["cfg"]
    E, me = cfg.model.num_experts, cfg.me
    per_prompt = []
    agg: dict[int, dict[int, list[dict]]] = {R: {} for R in buckets}
    for pi, p in enumerate(prompts):
        idx, n = prefill_routes(ctx, p)
        per_prompt.append({"prompt": pi, "rows": n, "layers": sorted(idx)})
        for R in buckets:
            for layer, a in idx.items():
                agg[R].setdefault(layer, []).append(window_stats(a, R, E, me))
    D: dict[str, Any] = {}
    for R in buckets:
        layers = {}
        for layer, lst in sorted(agg[R].items()):
            lst = [x for x in lst if x.get("windows")]
            if not lst:
                continue
            w = np.asarray([x["windows"] for x in lst], np.float64)
            layers[str(layer)] = {k: {s: float(np.average([x[k][s] for x in lst], weights=w)) for s in ("mean", "p95")}
                                  for k in ("distinct", "row_distinct", "row_routes_max")}
        mean = {k: {s: float(np.mean([v[k][s] for v in layers.values()])) for s in ("mean", "p95")}
                for k in ("distinct", "row_distinct", "row_routes_max")} if layers else None
        D[str(R)] = {"per_layer": layers, "mean_over_layers": mean}
    return {"label": "[M] teacher-forced prompt rows (first prefill chunk), not draft tokens", "experts": E,
            "mesh_rows": me, "prompts": per_prompt, "D": D}


# ------------------------------------------------------------------------------------------------ gate
def spec_verify_cost(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    db = _db()
    raw = gates.gate_spec(ctx)
    sp = resolve(raw)
    check_static(ctx["cfg"].runtime, raw, sp)
    prompts, src = verify_prompts(ctx, raw, sp)
    groups = plan(ctx, sp, prompts)
    n_exp = sp["n_prompts"] * len(sp["buckets"]) * sp["reps"]          # planned (review L1), not prompts found

    def pre():
        return route_stats(ctx, prompts, sp["buckets"]) if sp["route_taps"] else None

    def extra(gs, routes):
        return {"prompts": {"source": src, "lens": [len(p) for p in prompts], "sha": db.prompts_sha(prompts)},
                "verify_cost": cost_table(gs, sp["buckets"]), "routes": routes,
                "proxy": "prefix_lanes: R lanes holding prompt[:n0+r] in decode bucket R (SD §9 S0)"}
    return db.run_bench(ctx, "spec_verify_cost", groups, sp, n_expected=n_exp, counted_kinds=("R",), extra=extra,
                        post=aa_groups, aa_fallback=False, pre=pre)


def run_gate(ctx: dict) -> dict:
    return spec_verify_cost(ctx)


def check_static(rt, raw: dict, sp: dict) -> None:
    """run.runtime + spec checks (preflight, review H1): n_steps vs decode_steps_per_call, buckets vs batch_lanes,
    prompts long enough for the prefix lanes and enough of them."""
    if max(sp["n_steps"]) > rt.decode_steps_per_call:
        raise ValueError(f"n_steps max {max(sp['n_steps'])} > decode_steps_per_call {rt.decode_steps_per_call}")
    if max(sp["buckets"]) > rt.batch_lanes:
        raise ValueError(f"bucket {max(sp['buckets'])} > batch_lanes {rt.batch_lanes}")
    prompts = next((raw[k] for k in ("verify_prompts", "prefill_prompts", "decode_prompts") if raw.get(k)), None)
    if prompts:
        ps = prompts[: sp["n_prompts"]]
        if len(ps) < sp["n_prompts"]:
            raise ValueError(f"{len(ps)} prompts < n_prompts {sp['n_prompts']}")
        short = [i for i, p in enumerate(ps) if len(p) <= max(sp["buckets"])]
        if short:
            raise ValueError(f"prompts {short} have <= {max(sp['buckets'])} tokens (prefix lanes)")
        if max(len(p) for p in ps) >= rt.max_seq:
            raise ValueError(f"a prompt has >= max_seq {rt.max_seq} tokens")


def preflight(run: dict) -> None:
    """worker.gate_preflight / ladder.preflight (before the weight load); also imports decode_bench now (review L2)."""
    from ergo_tpu.runtime.worker import runtime_config
    raw = dict((run or {}).get("gate") or {})
    check_static(runtime_config(run or {}), raw, resolve(raw))


def startup_programs(cfg, spec: dict) -> list[list]:
    """decode[R] for every bucket + the prefill chunks of every prefix lane (the route-taps program is gate-only and
    live-compiles; as a MEAS step with `requires` all of this may live-compile)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    sp = resolve(spec)
    rt = cfg.runtime
    keys: set[tuple] = {("decode", b) for b in sp["buckets"]}
    prompts = next((spec[k] for k in ("verify_prompts", "prefill_prompts", "decode_prompts") if spec.get(k)), None)
    lens = [len(p) for p in prompts[: sp["n_prompts"]]] if prompts else [min(sp["verify_prompt_len"], rt.max_seq // 2)]
    r_max = max(sp["buckets"])
    for n in lens:
        for m in range(max(1, n - r_max + 1), n + 1):
            keys |= {("prefill", c) for c, _ in plan_prompt_chunks(m, rt)}
    return [list(k) for k in sorted(keys)]


def main(argv: list[str] | None = None) -> int:
    print("spec_verify_cost needs the loaded model: `ergo launch --mode gate:spec_verify_cost --gate-json @FILE`; "
          "then python scripts/spec_cost_model.py --in gate-spec_verify_cost.rank0.json", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
