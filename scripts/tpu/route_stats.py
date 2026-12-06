"""Track expert-balance: per-layer per-expert(-row) routing counts of a REAL DECODE RUN (measurement, kind
"measurement"; nothing is judged against an oracle). Input of scripts/perf/make_placement.py / placement_sim.py.

Unlike router_stats (teacher-forced replay of prompt + continuation through a prefill-shaped taps program), this gate
records the router top-K ids at every decode step of the lanes that are actually co-scheduled in that step, through a
gate-only decode program (`programs._decode_body(route_log=True)`: the production decode loop + forward.route_tap of
every MoE layer, the same math as moe.route; production programs never trace it, DR#7). The recorded ids are LOGICAL
experts, whatever runtime.expert_placement is loaded; the summary scores them under the identity layout AND under the
loaded placement (so a placement launch measures its own busiest row on real decode).

Per group of <= b prompts (b = gate `route_b`, default the largest decode bucket): reset, prefill every prompt into its
lane (production prefill programs, startup set), then ceil((n_new - 1) / N) calls of `route_decode_b<b>` (N =
decode_steps_per_call), greedy. Each live (step, lane) pair is one routed token.
Rank 0 writes <run_dir>/route_stats.npz (router_idx.npz format + `step`):
  idx int16 [L_moe, T, K], layers [L_moe], seq / pos int32 [T] (prompt index / position of the fed token), is_gen [T]
  (all True), step int32 [T] (global decode step id: tokens with the same id were co-scheduled), lane int32 [T],
  num_experts, k, expert_params, b, n_new
and <run_dir>/route_stats.json: per-layer per-expert route counts [L_moe][E], per-layer per-row route share and the
busiest-row statistics of the exact decode steps (identity and loaded placement).
Every rank runs the same programs (SPMD). n_compared = captured (step, lane) pairs, n_expected = the decode counts
the program reports; a mismatch or a false health flag fails the measurement.

Held-out prompts (gate key `route_heldout_from` H, default none): prompts[H:] are the prompt-disjoint test set of
make_placement (npz `heldout_from` = H; H must be a multiple of b so no decode step mixes the two sets).
Prefill timing (gate key `route_prefill_reps` R, default 0 = off): after the decode groups, each prompt of
prompts[H:] is prefilled alone into lane 0 (production prefill programs, 1 untimed warmup pass + R passes; host wall
around the whole prefill up to a blocking read of its health) -> route_stats.json `prefill` (per-rep totals, median
total, max-min spread) [M]: the placement A/B prefill leg (a placement can raise the busiest prefill row and so
moe_prefill's n_chunks).

Commands (operator; exact, with the kv_copy census skip that decode_b16 still needs while KV1 is open,
notes/r1-tpu-results.md (unpublished); see notes/expert-balance-handover.md (unpublished)):
  bash scripts/ergo.sh launch --mode gate:ladder --verify standard --gate-json @configs/ladder_route_stats.json \
       --runtime-json '{"compile_census_skip":["kv_copy"]}' --run-id rsA-<utc>
  bash scripts/ergo.sh collect --run-id rsA-<utc> --rung rsA
  python scripts/perf/make_placement.py results/<date>-rsA/rank0/route_stats.npz --name rs1
gate keys: route_prompts | bench_prompts | prefill_prompts, route_n_new (256), route_b (max bucket),
route_max_prompts (all), route_sim (true), route_heldout_from (none), route_prefill_reps (0).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NEEDS_WEIGHTS = True
DEFAULT_N_NEW = 256
NPZ_NAME = "route_stats.npz"
SUMMARY_NAME = "route_stats.json"
PROMPT_KEYS = ("route_prompts", "bench_prompts", "prefill_prompts")
_PROGRAMS: dict = {}


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def placement_sim():
    return _load("ergo_placement_sim", "scripts/perf/placement_sim.py")


# ------------------------------------------------------------------------------------------------ plan (pure)
def prompt_source(spec: dict) -> str:
    for k in PROMPT_KEYS:
        if spec.get(k):
            return k
    raise ValueError(f"route_stats: no prompts in the gate spec ({' | '.join(PROMPT_KEYS)}); real text only")


def route_plan(cfg, spec: dict, prompts: list[list[int]] | None = None) -> dict:
    rt = cfg.runtime
    n_new = int(spec.get("route_n_new", DEFAULT_N_NEW))
    b = int(spec.get("route_b") or max(rt.decode_lane_buckets))
    if b not in rt.decode_lane_buckets:
        raise ValueError(f"route_b {b} is not a decode bucket {tuple(rt.decode_lane_buckets)}")
    if not 2 <= n_new < rt.max_seq:
        raise ValueError(f"route_n_new {n_new} must be in [2, max_seq)")
    max_prompt = rt.max_seq - n_new
    reps = int(spec.get("route_prefill_reps") or 0)
    if reps < 0:
        raise ValueError(f"route_prefill_reps {reps} < 0")
    h = spec.get("route_heldout_from")
    if h is not None:
        h = int(h)
        if h <= 0 or h % b:
            raise ValueError(f"route_heldout_from {h} must be a positive multiple of route_b {b} (whole decode groups)")
    out = {"n_new": n_new, "b": b, "max_prompt": max_prompt, "N": int(rt.decode_steps_per_call),
           "heldout_from": h, "prefill_reps": reps}
    if prompts is not None:
        lim = spec.get("route_max_prompts")
        ps = prompts[: int(lim)] if lim else prompts
        if h is not None and any(len(p) == 0 for p in ps):
            raise ValueError("route_stats: empty prompt (would shift the held-out index)")
        out["prompts"] = [list(p[:max_prompt]) for p in ps if len(p) > 0]
        if not out["prompts"]:
            raise ValueError("route_stats: no prompts")
        if h is not None and h >= len(out["prompts"]):
            raise ValueError(f"route_heldout_from {h} leaves no held-out prompt ({len(out['prompts'])} prompts)")
    return out


def preflight(run: dict) -> None:
    from ergo_tpu.runtime.worker import runtime_config
    spec = dict((run or {}).get("gate") or {})
    prompt_source(spec)

    class _C:
        runtime = runtime_config(run or {})
    key = prompt_source(spec)
    route_plan(_C, spec, [list(q) for q in spec[key]])


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production prefill programs of the prompts (the route decode program is gate-only, compiled in run_gate)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    p = route_plan(cfg, spec)
    src = next((spec[k] for k in PROMPT_KEYS if spec.get(k)), None) or []
    lens = {min(len(x), p["max_prompt"]) for x in src} or {p["max_prompt"]}
    return [list(k) for k in sorted({("prefill", c) for n in lens if n > 0
                                     for c, _ in plan_prompt_chunks(n, cfg.runtime)})]


# ------------------------------------------------------------------------------------------------ device
def route_decode_program(ctx: dict, b: int):
    """jit(shard_map(_decode_body(route_log=True))) (weights, state, DecodeInput) -> (state, DecodeOutput,
    ridx int32 [N, L_moe, b, K]); state donated. Compiled through programs.Program (admission + census + receipt)."""
    import jax
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.state import DecodeInput, DecodeOutput
    cfg, mesh, ex = ctx["cfg"], ctx["mesh"], ctx["executor"]
    hit = _PROGRAMS.get(b)
    if hit is not None and hit[0] is cfg and hit[1] is mesh:
        return hit[2]
    model, kvmod = pg.default_model(), pg.default_kv()
    if pg.spec_on(cfg):
        raise ValueError("route_stats: spec decoding weights are not supported (run with spec off)")
    consts = ex.programs.decode[b].consts
    s_specs = pg.state_specs(cfg, kvmod)
    rep = P()
    din = DecodeInput(n_steps=rep, cancel=rep, lanes=rep)
    from ergo_tpu.runtime.state import SamplerConsts
    from ergo_tpu.config import CHIP
    out_specs = (s_specs, DecodeOutput(tokens=rep, counts=rep, finished=rep, finish_reason=rep, health=rep), rep)
    body = functools.partial(pg._decode_body, cfg, model, b, route_log=True)
    fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(model.weight_specs(cfg), s_specs, din,
                                                           SamplerConsts(special_mask=P(CHIP))),
                               out_specs=out_specs, check_vma=False), donate_argnums=(1,))
    prog = pg.Program(f"route_decode_b{b}", fn, consts, cfg, ctx.get("receipt"))
    _PROGRAMS.clear()
    _PROGRAMS[b] = (cfg, mesh, prog)
    return prog


def decode_routes(ctx: dict, prompts: list[list[int]], n_new: int, b: int, step0: int = 0) -> dict:
    """One group (<= b prompts in lanes 0..): prefill, then route-logged greedy decode. -> per-token rows."""
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import programs as pg
    ex, cfg, mesh = ctx["executor"], ctx["cfg"], ctx["mesh"]
    rt = cfg.runtime
    assert len(prompts) <= b
    gates._reset(ex)
    health, done = [], []
    pos = []
    for lane, p in enumerate(prompts):
        out = gates._prefill(ctx, p, lane, int(min(n_new, rt.max_seq - len(p))))
        health.append(bool(pg.read_replicated(out.health)))
        done.append(bool(pg.read_replicated(out.finished)))
        pos.append(len(p))
    prog = route_decode_program(ctx, b)
    N = int(rt.decode_steps_per_call)
    n_calls = math.ceil(max(0, n_new - 1) / N)
    rows: dict = {"idx": [], "seq_lane": [], "pos": [], "step": []}
    expected = 0
    lanes = list(range(b))
    for call in range(n_calls):
        inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=N, cancel=[])
        ex.state, out, ridx = prog(ex.weights, ex.state, inp)
        tk = pg.read_replicated(out.tokens)                         # [B, N] (-1 = lane not live at that step)
        cnt = pg.read_replicated(out.counts)
        fin = pg.read_replicated(out.finished)
        ri = pg.read_replicated(ridx)                               # [N, L, b, K]
        health.append(bool(pg.read_replicated(out.health)))
        for lane in range(len(prompts)):
            if done[lane]:
                continue
            expected += int(cnt[lane])
            for s in range(N):
                if tk[lane, s] < 0:
                    continue
                rows["idx"].append(ri[s, :, lane, :])
                rows["seq_lane"].append(lane)
                rows["pos"].append(pos[lane])
                rows["step"].append(step0 + call * N + s)
                pos[lane] += 1
            done[lane] = bool(fin[lane])
    gates._reset(ex)
    return {"rows": rows, "health": health, "expected": expected, "steps": n_calls * N}


def prefill_times(ctx: dict, prompts: list[list[int]], reps: int) -> dict:
    """[M] host wall (ms) of the production prefill of each prompt alone in lane 0, up to a blocking read of its
    health; 1 untimed warmup pass, then `reps` passes (prompt order rotated per pass). Same control flow on every
    rank (timings are recorded, never branched on)."""
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import programs as pg
    ex, rt = ctx["executor"], ctx["cfg"].runtime
    t = np.zeros((reps, len(prompts)))
    health = []
    for r in range(-1, reps):
        order = list(range(len(prompts)))
        if r > 0:
            order = order[r % len(order):] + order[:r % len(order)]
        for i in order:
            p = prompts[i]
            gates._reset(ex)
            t0 = time.perf_counter()
            out = gates._prefill(ctx, p, 0, int(min(2, rt.max_seq - len(p))))
            health.append(bool(pg.read_replicated(out.health)))
            if r >= 0:
                t[r, i] = (time.perf_counter() - t0) * 1e3
    gates._reset(ex)
    return {"ms": t, "health": health}


def prefill_summary(ms: np.ndarray, lens: list[int]) -> dict:
    """per-rep totals over the prompts -> median total and max-min spread (the A/B prefill leg's noise)."""
    ms = np.asarray(ms, np.float64)
    tot = ms.sum(axis=1)
    return {"prompts": int(ms.shape[1]), "reps": int(ms.shape[0]), "prompt_lens": [int(x) for x in lens],
            "per_prompt_median_ms": np.round(np.median(ms, axis=0), 3).tolist(),
            "rep_totals_ms": np.round(tot, 3).tolist(), "total_ms": round(float(np.median(tot)), 3),
            "spread_ms": round(float(tot.max() - tot.min()), 3),
            "label": "[M] host wall around the production prefill (upload + dispatch + device), blocking health read"}


def placement_vs_identity(exact: dict) -> dict:
    """The GO leg on ONE routing: busiest row of the exact steps under identity vs the loaded placement."""
    out = {}
    for a, ri in (exact.get("identity") or {}).items():
        rp = (exact.get("loaded_placement") or {}).get(a)
        if rp is None or "busiest" not in ri or "busiest" not in rp:
            continue
        out[a] = {"identity_busiest": round(ri["busiest"], 4), "placement_busiest": round(rp["busiest"], 4),
                  "delta": round(rp["busiest"] - ri["busiest"], 4)}
    return out


# ------------------------------------------------------------------------------------------------ outputs (pure)
def pack(groups: list[dict], group_offsets: list[int], *, layers, num_experts: int, k: int, expert_params: int,
         b: int, n_new: int, heldout_from: int | None = None) -> dict:
    idx, seq, pos, step, lane = [], [], [], [], []
    for g, off in zip(groups, group_offsets):
        r = g["rows"]
        if r["idx"]:
            idx.append(np.stack(r["idx"], axis=1))                  # [L, n, K]
        seq += [off + x for x in r["seq_lane"]]
        lane += list(r["seq_lane"])
        pos += r["pos"]
        step += r["step"]
    L = len(layers)
    a = np.concatenate(idx, axis=1) if idx else np.zeros((L, 0, k), np.int32)
    if a.size and (a.min() < 0 or a.max() >= num_experts):
        raise ValueError(f"router ids outside [0, {num_experts})")
    T = a.shape[1]
    out = {"idx": a.astype(np.int16), "layers": np.asarray(layers, np.int32), "seq": np.asarray(seq, np.int32),
           "pos": np.asarray(pos, np.int32), "is_gen": np.ones(T, bool), "step": np.asarray(step, np.int32),
           "lane": np.asarray(lane, np.int32), "num_experts": np.int32(num_experts), "k": np.int32(k),
           "expert_params": np.int64(expert_params), "b": np.int32(b), "n_new": np.int32(n_new)}
    if heldout_from is not None:
        out["heldout_from"] = np.int32(heldout_from)
    return out


def summarize(arrays: dict, *, rows: int, placement_rows: dict | None = None, sim: bool = True,
              placement_replicas: tuple | None = None) -> dict:
    """Per-layer per-expert counts, per-row route share, exact-decode-step busiest rows (identity / placement).
    `placement_replicas` ({layer: {expert: [rows]}}, policy) (a v2 placement, track hot-expert-rep): the loaded
    placement is scored WITH its copies, by the engine's own copy choice (placement_sim.replicate_counts)."""
    idx = np.asarray(arrays["idx"]).astype(np.int64)
    L, T, K = idx.shape
    E = int(arrays["num_experts"])
    epr = E // rows
    layers = [int(x) for x in np.asarray(arrays["layers"])]
    counts = [np.bincount(idx[li].ravel(), minlength=E).astype(int) for li in range(L)]
    out: dict = {"tokens": int(T), "steps": int(len(np.unique(arrays["step"]))) if T else 0, "moe_layers": L,
                 "num_experts": E, "k": K, "rows": rows, "layers": layers,
                 "expert_counts": [c.tolist() for c in counts],
                 "row_share_identity": [np.round(np.bincount(np.arange(E) // epr, weights=c, minlength=rows)
                                                 / max(c.sum(), 1), 4).tolist() for c in counts],
                 "hot_expert_ratio": [round(float(c.max() / max(c.mean(), 1e-9)), 3) for c in counts],
                 "label": "[M] decode routing of the loaded engine (logical expert ids)"}
    if sim and T:
        ps = placement_sim()
        routes = ps.mesh_sim().normalize_routes(dict(arrays))
        routes["step"] = np.asarray(arrays["step"], np.int64)
        pl = {"identity": None}
        if placement_rows:
            pl["loaded_placement"] = placement_rows
        res = ps.evaluate(routes, pl, ["dec", "b1"], rows=rows, n_samples=10 ** 9, per_layer=True,
                          replicas={"loaded_placement": placement_replicas} if placement_replicas else None)
        out["exact_steps"] = res
        if placement_rows:
            out["placement_vs_identity"] = placement_vs_identity(res)
        out["wait_model"] = ps.wait_model({k: {"b16" if a == "dec" else a: v for a, v in r.items()}
                                           for k, r in res.items()},
                                          measured={a: w for a, w in ps.MEASURED_WAIT_MS.items()
                                                    if a == "b1" or int(arrays["b"]) == 16})
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ gate
def run_gate(ctx: dict) -> dict:
    from ergo_tpu import placement as xplace
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime.worker import run_paths
    cfg = ctx["cfg"]
    spec = gates.gate_spec(ctx)
    t0 = time.perf_counter()
    key = prompt_source(spec)
    p = route_plan(cfg, spec, [[int(t) for t in q] for q in spec[key]])
    prompts, n_new, b = p["prompts"], p["n_new"], p["b"]
    m = cfg.model
    layers = [i for i in range(cfg.num_layers) if m.is_moe(i)]
    if not layers:
        raise ValueError("route_stats: no MoE layer loaded")
    groups, offs, health, expected = [], [], [], 0
    t = time.perf_counter()
    for g0 in range(0, len(prompts), b):
        g = decode_routes(ctx, prompts[g0:g0 + b], n_new, b, step0=len(groups) * 100000)
        groups.append(g)
        offs.append(g0)
        health += g["health"]
        expected += g["expected"]
    timings = {"decode_s": time.perf_counter() - t}
    h = p["heldout_from"]
    pf = None
    if p["prefill_reps"]:
        t = time.perf_counter()
        timed = prompts[h or 0:]
        pt = prefill_times(ctx, timed, p["prefill_reps"])
        health += pt["health"]
        pf = prefill_summary(pt["ms"], [len(x) for x in timed])
        pf["first_prompt"] = int(h or 0)
        timings["prefill_s"] = time.perf_counter() - t
    arrays = pack(groups, offs, layers=layers, num_experts=m.num_experts, k=m.num_experts_per_tok,
                  expert_params=2 * m.hidden_size * m.moe_intermediate_size, b=b, n_new=n_new, heldout_from=h)
    captured = int(arrays["idx"].shape[1])
    pl = xplace.get(cfg)
    res: dict = {"gate": "route_stats", "kind": "measurement", "n_compared": captured, "n_expected": expected,
                 "health": bool(all(health)), "b": b, "n_new": n_new, "prompt_key": key, "n_prompts": len(prompts),
                 "moe_layers": len(layers), "timings_s": timings, "heldout_from": h, "prefill": pf,
                 "expert_placement": pl.summary() if pl is not None else None}
    rank = int(ctx.get("rank", 0) or 0)
    if rank == 0:
        out_dir = Path(run_paths(ctx["run"])["run_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        npz = out_dir / NPZ_NAME
        np.savez_compressed(npz, **arrays)
        prow, preps = None, None
        if pl is not None:
            ms = placement_sim().mesh_sim()
            prow = {x: ms.rows_from_slots(pl.slot_expert(x), cfg.me) for x in pl.slots}
            if pl.replicated_layers():
                preps = ({int(x): {int(e): list(rr) for e, rr in reps} for x, reps in pl.replicas.items()},
                         pl.replica_policy)
        summ = summarize(arrays, rows=cfg.me, placement_rows=prow, sim=bool(spec.get("route_sim", True)),
                         placement_replicas=preps)
        summ.update(b=b, n_new=n_new, health=res["health"], timings_s=timings, expert_placement=res["expert_placement"],
                    heldout_from=h, prefill=pf)
        (out_dir / SUMMARY_NAME).write_text(json.dumps(summ), encoding="utf-8")
        res.update(npz=str(npz), npz_sha256=_sha256(npz), npz_bytes=npz.stat().st_size,
                   summary={k: summ.get(k) for k in ("tokens", "steps", "wait_model", "placement_vs_identity",
                                                     "prefill")})
    reasons = []
    if not res["health"]:
        reasons.append("decode health flag false")
    if captured != expected:
        reasons.append(f"captured {captured} routed tokens != decode counts {expected}")
    res["fail_reasons"] = reasons
    res["ok"] = not reasons
    res["seconds"] = time.perf_counter() - t0
    out = gates.finish(ctx, "route_stats", res, kind="meas")
    out["kind"] = "measurement"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summarize", metavar="NPZ", help="CPU: summarize a route_stats.npz")
    ap.add_argument("--rows", type=int, default=8)
    args = ap.parse_args(argv)
    if not args.summarize:
        print("route_stats needs the loaded model: exact operator commands (with the kv_copy census skip) in this "
              "module's docstring and notes/expert-balance-handover.md (unpublished); --summarize NPZ reads a result on CPU",
              file=sys.stderr)
        return 2
    with np.load(args.summarize, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    s = summarize(arrays, rows=args.rows)
    s.pop("expert_counts", None)
    print(json.dumps(s, indent=1)[:20000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
