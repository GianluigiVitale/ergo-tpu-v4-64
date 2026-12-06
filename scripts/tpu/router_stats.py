"""PX2 router statistics (PLAN PX2, BUNDLE-1 MEAS): the engine's REAL top-K expert ids of every MoE layer on real text,
for the mesh / expert-placement simulator (scripts/perf/mesh_sim.py; P2 step 1, DP5, P4) and S0's distinct-experts
count. A measurement (kind "measurement"), not a parity gate: nothing is judged against an oracle.

Per prompt (run.json `gate.router_prompts`, else `gate.bench_prompts` = scratch/perf_prompts.json, 16 x 500-1000,
else `gate.prefill_prompts` (prompts v2, BUNDLE-1); none of them -> the gate refuses in preflight (random tokens
only with the explicit `router_random_prompts: true`, recorded as prompt_key "random"):
  1. the prompt is cut to cp - n_new tokens (cp = the largest prefill chunk, 1024; n_new = `router_n_new`, 256) so
     that prompt + continuation is ONE chunk;
  2. greedy continuation of n_new tokens through the production prefill / decode programs (lanes 0..b-1);
  3. teacher-forced: prompt + continuation through ONE taps program (gates.route_taps_program, shared with S0
     spec_verify_cost: decoder_layers_prefill with forward.route_taps, the same routing math as moe.route; compiled
     once through compile_program, fixed cp, n_valid dynamic; state donated and returned, so no KV copy, DR#15 / L3
     attempt 2) -> top-K ids + the sel[K-1] - sel[K] margin (DR#9) per MoE layer and token.
Rank 0 writes <run_dir>/router_idx.npz:
  idx int16 [L_moe, T, K] (63 x T x 8 on Ergo), margin f16 [L_moe, T], layers [L_moe], seq / pos int32 [T],
  is_gen bool [T], num_experts, k, expert_params (= 2 H I), cp, n_new
and <run_dir>/router_summary.json (per-layer hottest-expert load, a quick identity-placement mesh_sim). Every rank
runs the same programs (SPMD); the gate JSON is gate-router_stats.rank<r>.json. n_compared = tokens captured,
n_expected = tokens planned = cut prompt + n_new per prompt, fewer only for a lane that ended on a stop id
(gates.expected_tokens, as L4; recorded as `eos_short`). Fail closed: a short capture is INVALID.

Commands:
  ergo launch --mode gate:router_stats --allow-dirty --gate-json @scratch/perf_prompts.json --run-id px2-<utc>
  (or as a ladder step: "steps": [..., "router_stats"], "requires": {"router_stats": "prefill_parity"})
  then: `ergo collect` copies rank 0's router_idx.npz + router_summary.json next to the gate JSON;
        python scripts/perf/mesh_sim.py results/<date>-<rung>/router_idx.npz
  python scripts/tpu/router_stats.py --summarize results/perf/router_idx.npz      (CPU: shape check + quick sim)
run.json `gate` keys: router_prompts | bench_prompts | prefill_prompts, router_random_prompts (false),
router_n_new (256), router_cp (largest prefill chunk), router_max_prompts (all), router_sim (true: quick sim in the
summary). Outputs go to the run dir only (uploaded with it).
Live compiles (gate mode, MEAS): the taps program (one full-model prefill-sized compile, shared with S0) + the decode
buckets if not in the startup set. KP: DR#7 (taps are diagnostic: route_taps is static None in production,
tests/model/test_route_taps.py),
DR#9, DR#21.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NEEDS_WEIGHTS = True
DEFAULT_N_NEW = 256
NPZ_NAME = "router_idx.npz"
SUMMARY_NAME = "router_summary.json"
PROMPT_KEYS = ("router_prompts", "bench_prompts", "prefill_prompts")


def mesh_sim():
    """scripts/perf/mesh_sim.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("ergo_mesh_sim", ROOT / "scripts" / "perf" / "mesh_sim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("ergo_mesh_sim", mod)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ------------------------------------------------------------------------------------------------ plan (pure)
def router_plan(cfg, spec: dict, prompts: list[list[int]] | None = None) -> dict:
    """-> {cp, n_new, max_prompt, b, prompts (cut)}; pure (no devices). prompts None: lengths only."""
    rt = cfg.runtime
    cp = int(spec.get("router_cp") or max(rt.prefill_chunks))
    if cp not in rt.prefill_chunks:
        raise ValueError(f"router_cp {cp} is not a prefill chunk {tuple(rt.prefill_chunks)}")
    n_new = int(spec.get("router_n_new", min(DEFAULT_N_NEW, cp // 4)))
    if not 0 <= n_new < cp:
        raise ValueError(f"router_n_new {n_new} must be in [0, cp={cp})")
    max_prompt = min(cp - n_new, rt.max_seq - n_new)
    if max_prompt < 1:
        raise ValueError(f"no room for a prompt: cp {cp}, n_new {n_new}, max_seq {rt.max_seq}")
    out = {"cp": cp, "n_new": n_new, "max_prompt": max_prompt, "b": max(rt.decode_lane_buckets)}
    if prompts is not None:
        lim = spec.get("router_max_prompts")
        ps = prompts[: int(lim)] if lim else prompts
        out["prompts"] = [list(p[:max_prompt]) for p in ps if len(p) > 0]
        if not out["prompts"]:
            raise ValueError("router_stats: no prompts")
    return out


def bucket_for(n: int, buckets) -> int:
    return min(b for b in buckets if b >= n)


def prompt_source(spec: dict) -> str:
    """The gate key the prompts come from; "random" only when explicitly allowed (H3: never silently)."""
    for k in PROMPT_KEYS:
        if spec.get(k):
            return k
    if spec.get("router_random_prompts"):
        return "random"
    raise ValueError(f"router_stats: no prompts in the gate spec ({' | '.join(PROMPT_KEYS)}); random tokens need "
                     "router_random_prompts: true")


def group_buckets(n_prompts: int, buckets) -> list[int]:
    """Decode buckets of the greedy groups (<= max bucket lanes each; the last group may be smaller)."""
    bmax = max(buckets)
    return sorted({bucket_for(min(bmax, n_prompts - g0), buckets) for g0 in range(0, n_prompts, bmax)})


def preflight(run: dict) -> None:
    """worker.gate_preflight (before the weight load): prompt source, router_cp / router_n_new vs run.runtime."""
    from ergo_tpu.runtime.worker import runtime_config
    spec = dict((run or {}).get("gate") or {})
    if "router_out" in spec:
        raise ValueError("router_out was removed: outputs go to the run dir (uploaded + collected)")
    prompt_source(spec)

    class _C:                                      # router_plan reads cfg.runtime only
        runtime = runtime_config(run or {})
    router_plan(_C, spec)
    if spec.get("router_sim", True):
        mesh_sim()                                 # import the helper now (B5 pins scripts/perf too; review L2)


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs of the greedy continuation (standalone gate:router_stats; as a ladder MEAS step it has
    `requires` and may live-compile). The taps program is not a production program (live-compiled, like L2's)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    p = router_plan(cfg, spec)
    if p["n_new"] == 0:
        return []
    keys = {("prefill", c) for n in range(1, p["max_prompt"] + 1) for c, _ in plan_prompt_chunks(n, cfg.runtime)}
    src = next((spec[k] for k in PROMPT_KEYS if spec.get(k)), None)
    n_prompts = len(src) if src else 4
    if spec.get("router_max_prompts"):
        n_prompts = min(n_prompts, int(spec["router_max_prompts"]))
    keys |= {("decode", b) for b in group_buckets(n_prompts, cfg.runtime.decode_lane_buckets)}
    return [list(k) for k in sorted(keys)]


# ------------------------------------------------------------------------------------------------ device
def greedy_continuations(ctx: dict, prompts: list[list[int]], n_new: int) -> tuple[list[list[int]], list[bool]]:
    from ergo_tpu.runtime import gates
    rt = ctx["cfg"].runtime
    bmax = max(rt.decode_lane_buckets)
    gens, health = [], []
    for g0 in range(0, len(prompts), bmax):
        grp = prompts[g0:g0 + bmax]
        toks, h = gates.greedy_lanes(ctx, grp, n_new, bucket_for(len(grp), rt.decode_lane_buckets))
        gens += [t[:n_new] for t in toks]
        health += h
    return gens, health


# ------------------------------------------------------------------------------------------------ outputs (pure)
def pack_routes(per_seq: list[dict], prompt_lens: list[int], *, layers: list[int], num_experts: int, k: int,
                expert_params: int, cp: int, n_new: int) -> dict:
    """[{layer: (idx [n, K], margin [n])}] per sequence -> the npz arrays."""
    idx = np.concatenate([np.stack([s[l][0] for l in layers]) for s in per_seq], axis=1)
    margin = np.concatenate([np.stack([s[l][1] for l in layers]) for s in per_seq], axis=1)
    lens = [len(s[layers[0]][0]) for s in per_seq]
    seq = np.concatenate([np.full(n, i, np.int32) for i, n in enumerate(lens)])
    pos = np.concatenate([np.arange(n, dtype=np.int32) for n in lens])
    is_gen = np.concatenate([np.arange(n) >= pl for n, pl in zip(lens, prompt_lens)])
    if idx.min() < 0 or idx.max() >= num_experts:
        raise ValueError(f"router ids outside [0, {num_experts})")
    return {"idx": idx.astype(np.int16), "margin": margin.astype(np.float16), "layers": np.asarray(layers, np.int32),
            "seq": seq, "pos": pos, "is_gen": is_gen, "num_experts": np.int32(num_experts), "k": np.int32(k),
            "expert_params": np.int64(expert_params), "cp": np.int32(cp), "n_new": np.int32(n_new)}


def summarize(arrays: dict, *, sim: bool = True, n_samples: int = 1000) -> dict:
    """Compact summary: shapes, per-layer hottest-expert load (max count / mean count), margins, quick sim."""
    idx = np.asarray(arrays["idx"]).astype(np.int64)
    L, T, K = idx.shape
    E = int(arrays["num_experts"])
    hot = []
    for li in range(L):
        c = np.bincount(idx[li].ravel(), minlength=E)
        hot.append(float(c.max() / max(c.mean(), 1e-9)))
    mg = np.asarray(arrays["margin"], np.float32)
    out = {"shape_idx": [L, T, K], "tokens": T, "sequences": int(len(np.unique(arrays["seq"]))),
           "generated_tokens": int(np.asarray(arrays["is_gen"]).sum()), "num_experts": E,
           "layers": [int(x) for x in np.asarray(arrays["layers"])],
           "hot_expert_ratio": {"mean": float(np.mean(hot)), "max": float(np.max(hot)),
                                "argmax_layer": int(np.asarray(arrays["layers"])[int(np.argmax(hot))])},
           "margin": {"p10": float(np.percentile(mg, 10)), "min": float(mg.min()),
                      "frac_below_1e-3": float((mg < 1e-3).mean())},
           "label": "[M] routing of the loaded engine on the recorded platform"}
    if sim:
        ms = mesh_sim()
        r = ms.normalize_routes(dict(arrays))
        res = ms.simulate(r, ms.DEFAULT_MESHES, ("b1", "b16", "r8"), n_samples=n_samples, seed=0)
        out["quick_sim_identity"] = {m: {a: {k: v[k] for k in ("mean", "p95") if k in v} for a, v in arms.items()}
                                     for m, arms in res.items()}
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ gate
def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime.worker import run_paths
    cfg = ctx["cfg"]
    spec = gates.gate_spec(ctx)
    t0 = time.perf_counter()
    key = prompt_source(spec)
    p0 = router_plan(cfg, spec)
    raw = gates.prompts_from_spec(ctx, key if key != "random" else "router_prompts", [p0["max_prompt"]] * 4,
                                  seed0=7000)
    p = router_plan(cfg, spec, raw)
    prompts, cp, n_new = p["prompts"], p["cp"], p["n_new"]
    m = cfg.model
    layers = [i for i in range(cfg.num_layers) if m.is_moe(i)]
    if not layers:
        raise ValueError("router_stats: no MoE layer loaded")
    timings: dict = {}
    if n_new > 0:
        t = time.perf_counter()
        gens, health = greedy_continuations(ctx, prompts, n_new)
        timings["greedy_s"] = time.perf_counter() - t
    else:
        gens, health = [[] for _ in prompts], []
    seqs = [list(pr) + list(g) for pr, g in zip(prompts, gens)]
    # planned tokens (L2): prompt + n_new per prompt, fewer only for a lane that ended on a stop id (as L4)
    want = [len(pr) + gates.expected_tokens(pr, g, n_new, cfg.runtime.max_seq) for pr, g in zip(prompts, gens)]
    expected = sum(want)
    eos_short = sum(len(pr) + n_new - w for pr, w in zip(prompts, want))
    gates._reset(ctx["executor"])
    t = time.perf_counter()
    per_seq = []
    for s in seqs:
        per_seq.append(gates.route_taps_call(ctx, s, cp))
        if len(per_seq) == 1:
            timings["taps_first_call_s"] = time.perf_counter() - t       # includes the live compile
    timings["taps_s"] = time.perf_counter() - t
    gates._reset(ctx["executor"])
    arrays = pack_routes(per_seq, [len(pr) for pr in prompts], layers=layers, num_experts=m.num_experts,
                         k=m.num_experts_per_tok, expert_params=2 * m.hidden_size * m.moe_intermediate_size,
                         cp=cp, n_new=n_new)
    captured = int(arrays["idx"].shape[1])
    res: dict = {"gate": "router_stats", "kind": "measurement", "n_compared": captured, "n_expected": expected,
                 "eos_short": eos_short, "health": bool(all(health)), "cp": cp, "n_new": n_new, "prompt_key": key,
                 "sequences": [{"prompt_len": len(pr), "gen_len": len(g)} for pr, g in zip(prompts, gens)],
                 "moe_layers": len(layers), "timings_s": timings}
    rank = int(ctx.get("rank", 0) or 0)
    if rank == 0:
        out_dir = Path(run_paths(ctx["run"])["run_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        npz = out_dir / NPZ_NAME
        np.savez_compressed(npz, **arrays)
        summ = summarize(arrays, sim=bool(spec.get("router_sim", True)))
        summ.update(cp=cp, n_new=n_new, health=res["health"], timings_s=timings)
        (out_dir / SUMMARY_NAME).write_text(json.dumps(summ, indent=1), encoding="utf-8")
        res.update(npz=str(npz), npz_sha256=_sha256(npz), npz_bytes=npz.stat().st_size, summary=summ)
    reasons = []
    if not res["health"]:
        reasons.append("greedy continuation health flag false")
    res["fail_reasons"] = reasons
    res["ok"] = not reasons
    res["seconds"] = time.perf_counter() - t0
    out = gates.finish(ctx, "router_stats", res, kind="meas")
    out["kind"] = "measurement"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summarize", metavar="NPZ", help="CPU: check a router_idx.npz and print its summary")
    ap.add_argument("--no-sim", action="store_true")
    args = ap.parse_args(argv)
    if not args.summarize:
        print("router_stats needs the loaded model: `ergo launch --mode gate:router_stats --gate-json @FILE` "
              "(or a ladder step); --summarize NPZ reads a result on CPU", file=sys.stderr)
        return 2
    with np.load(args.summarize, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    print(json.dumps(summarize(arrays, sim=not args.no_sim), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
