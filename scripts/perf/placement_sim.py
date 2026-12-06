"""Track expert-balance: per-layer per-expert-row load and the decode critical path (C2 straggler wait) under candidate
expert placements, from REAL routing (router_idx.npz of gate:router_stats or route_stats.npz of gate:route_stats).

Model (labels: [M] measured, [E] estimated, every assumption is listed in the output under "assumptions"):
  A1 [E] the C2 straggler wait is MoE expert-compute imbalance across the 8 expert rows. Support [M]: C1 (attention
     out, same chips, no expert work) waits 0.07 ms/step, C2 waits 2.48 (b1) / 6.98 (b16) ms/step
     (notes/audit/offline-xprof-load-2026-12-03.md (unpublished)); C2's last arrival moves over all 8 rows.
  A2 [E] a row's routed-expert time is linear in the DISTINCT experts it decodes in the step (weights read once per
     step, the MXFP4 decode is VPU-dequant bound: notes/r1-tpu-results.md (unpublished)); token count per expert is ignored.
  A3 [E] xprof "wait" = mean over chips of (last arrival - own arrival) = max_r t_r - mean_r t_r, so the imbalance
     metric per layer-step is I = max_r n_r - mean_r n_r (n_r = distinct experts of row r), and the wait saved by a
     placement is c x (I_identity - I_placement) summed over layers. mean_r n_r does not depend on the placement, so
     the saving equals the step-time saving.
  A4 [E] c (ms per expert of imbalance, per layer) is calibrated so the IDENTITY layout reproduces the measured wait
     of the same arm (b1: 2.48 ms, b16: 6.98 ms [M]); its implied us/Mweight is printed as a sanity check against the
     ~1.5-1.7 us/Mw device rate (audit B2) [E].
  A5 [E] the min-over-cores wire model behind the measured wait is unverified (the audit's caveat): if wire is
     under-estimated the wait, and every saving here, shrinks proportionally.
  A6 [E] the routing in the npz is representative of serving traffic (perf1: 16 bench prompts x 256 greedy tokens).
     make_placement bounds it with a prompt-disjoint held-out set (route_stats `route_heldout_from`: prompts from a
     different corpus, never seen by the search); serving traffic itself remains unmeasured.
Arms: b<n> = n tokens of n different sequences (one decode step at bucket n), r<R> = R consecutive tokens (spec verify),
dec = the exact co-scheduled decode steps of a route_stats run (npz key `step`).

Replication (track hot-expert-rep: implemented in the engine as a v2 placement file, ergo_tpu/placement.py +
moe.decode_slots; make_placement --replicas H writes one): the top-H hottest experts of a layer get a second copy on
another row; per step every route to a replicated expert goes to the copy whose row has the fewest distinct experts
so far (deterministic, computable on every chip from the replicated router output; `greedy` = in priority order,
`parallel` = all from the non-replicated counts). Extra HBM: every row stores X = max copies per row more expert
slots per layer (ceil(H/ME) when balanced), ~8.9 MB/chip per slot and layer on the real model.

  python scripts/perf/placement_sim.py NPZ [--placement FILE ...] [--no-search] [--replicate 0,4,8,16]
         [--measured-wait b1=2.48,b16=6.98] [--out FILE]
  python scripts/perf/placement_sim.py --synthetic [...]     (no npz: lognormal-popularity routing fitted to the perf1
         summary [M]: hot-expert ratio 13.6, identity busiest b1 2.57 / b16 13.8; the answer is then a PRIOR [E])
CPU only, numpy only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MEASURED_WAIT_MS = {"b1": 2.48, "b16": 6.98}       # [M] C2 wait per step, diag1-20261203-095705, all 64 core planes
MEASURED_STEP_MS = {"b1": 22.27, "b16": 56.6}      # [M] psl2b-20261203-123325 flat
N_MOE_REAL = 63                                     # MoE layers of Ergo (the measured wait covers all of them)
PERF1_SUMMARY = {"hot_expert_ratio": 13.6, "b1_busiest": 2.57, "b16_busiest": 13.8}     # [M] perf1 router_stats
ASSUMPTIONS = ["A1 C2 wait = MoE expert-compute imbalance over the expert rows [E]",
               "A2 row time linear in distinct experts per step [E]",
               "A3 wait = max_r t_r - mean_r t_r per layer-step [E]",
               "A4 c calibrated so identity reproduces the measured wait of the arm [E]",
               "A5 measured wait relies on the unverified min-over-cores wire model [E]",
               "A6 npz routing representative of serving traffic [E]"]


def mesh_sim():
    spec = importlib.util.spec_from_file_location("ergo_mesh_sim", ROOT / "scripts" / "perf" / "mesh_sim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("ergo_mesh_sim", mod)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ------------------------------------------------------------------------------------------------ data
def load(path) -> dict:
    """router_idx.npz / route_stats.npz -> mesh_sim routes dict (+ `step` [T] when present)."""
    ms = mesh_sim()
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    r = ms.normalize_routes(d)
    if "step" in d:
        r["step"] = np.asarray(d["step"], np.int64)
    if "heldout_from" in d:                         # route_stats: prompts seq >= heldout_from are the held-out set
        r["heldout_from"] = int(np.asarray(d["heldout_from"]))
    return r


def synthetic_routes(*, sigma: float = 1.3, n_seq: int = 16, n_tok: int = 768, layers: int = 8, E: int = 256,
                     K: int = 8, seed: int = 0) -> dict:
    """iid top-K routing with lognormal expert popularity per layer (no co-activation structure: a static placement
    can then only balance popularity mass). Experts are shuffled so hot experts land on random identity rows."""
    rng = np.random.default_rng(seed)
    T = n_seq * n_tok
    idx = np.empty((layers, T, K), np.int32)
    for li in range(layers):
        logp = sigma * rng.standard_normal(E)
        g = logp[None, :] - np.log(-np.log(rng.random((T, E))))
        idx[li] = np.argpartition(-g, K, axis=1)[:, :K]
    seq = np.repeat(np.arange(n_seq), n_tok)
    pos = np.tile(np.arange(n_tok), n_seq)
    return {"idx": idx, "seq": seq, "pos": pos, "is_gen": pos >= n_tok - 256, "layers": np.arange(1, layers + 1),
            "num_experts": E, "k": K, "expert_params": 2 * 8192 * 4096}


# ------------------------------------------------------------------------------------------------ samples / metric
def step_samples(routes: dict, mask=None) -> np.ndarray:
    """Exact decode steps (npz `step`): [n_steps, max lanes] token indices, -1 padded."""
    st = routes.get("step")
    if st is None:
        return np.zeros((0, 1), np.int64)
    ok = np.ones(len(st), bool) if mask is None else np.asarray(mask, bool)
    ok &= st >= 0
    ids = np.flatnonzero(ok)
    if not len(ids):
        return np.zeros((0, 1), np.int64)
    u, inv = np.unique(st[ids], return_inverse=True)
    m = np.bincount(inv).max()
    out = np.full((len(u), m), -1, np.int64)
    fill = np.zeros(len(u), np.int64)
    for t, s in zip(ids, inv):
        out[s, fill[s]] = t
        fill[s] += 1
    return out


def occupancy(idx_l: np.ndarray, samples: np.ndarray, E: int) -> np.ndarray:
    """bool [n, E]: expert used by any token of the sample (-1 = padding)."""
    n = samples.shape[0]
    occ = np.zeros((n, E), bool)
    if n == 0:
        return occ
    valid = samples >= 0
    e = idx_l[np.where(valid, samples, 0)]                          # [n, m, K]
    rows = np.broadcast_to(np.arange(n)[:, None, None], e.shape)
    v = np.broadcast_to(valid[..., None], e.shape)
    occ[rows[v], e[v]] = True
    return occ


def row_counts(occ: np.ndarray, row_of: np.ndarray, rows: int) -> np.ndarray:
    a = np.zeros((len(row_of), rows), np.int32)
    a[np.arange(len(row_of)), row_of] = 1
    return occ.astype(np.int32) @ a


def _copy_rows(r) -> list[int]:
    return [int(x) for x in r] if isinstance(r, (list, tuple, np.ndarray)) else [int(r)]


def replicate_counts(occ: np.ndarray, row_of: np.ndarray, rows: int, rep: dict, policy: str = "greedy"
                     ) -> np.ndarray:
    """rep {expert: extra row or [extra rows]} (dict order = priority, hottest first): every replicated expert used in
    a sample goes WHOLE to the copy whose row has the fewest distinct experts (ties -> primary, then listed order).
    "greedy": in priority order, after every non-replicated expert, each choice counted before the next; "parallel":
    all choose from the non-replicated counts. == the engine's moe.decode_slots (tests/model/test_expert_replicas.py)."""
    base = occ.copy()
    hot = list(rep)
    base[:, hot] = False
    cnt = row_counts(base, row_of, rows)
    ref = cnt.copy()
    ar = np.arange(occ.shape[0])
    for e in hot:
        cand = np.asarray([int(row_of[e])] + _copy_rows(rep[e]), np.int64)
        use = occ[:, e]
        pick = cand[np.argmin((cnt if policy == "greedy" else ref)[:, cand], axis=1)]       # first min
        cnt[ar[use], pick[use]] += 1
    return cnt


def replica_rows(mass: np.ndarray, row_of: np.ndarray, rows: int, h: int, strict: bool = True) -> dict:
    """h hot experts by mass get a second copy on the currently lightest other row, hottest first, at most
    ceil(h/rows) copies per row. strict (default; the engine pays X = max copies per row on EVERY row): an expert
    whose only free rows are its own primary row is skipped for the next hottest, so X == ceil(h/rows) exactly.
    strict=False (the original design estimate): such an expert exceeds the cap on the least loaded other row."""
    if h <= 0:
        return {}
    cap = math.ceil(h / rows)
    load = np.bincount(row_of, weights=mass, minlength=rows).astype(np.float64)
    extra = np.zeros(rows, np.int64)
    rep = {}
    for e in np.argsort(-mass, kind="stable"):
        if len(rep) >= h:
            break
        cand = [r for r in np.argsort(load, kind="stable") if r != row_of[e] and extra[r] < cap]
        if not cand and strict:
            continue
        cand = cand or [r for r in np.argsort(extra + load / (load.max() + 1e-30), kind="stable") if r != row_of[e]]
        r = int(cand[0])
        rep[int(e)] = r
        extra[r] += 1
        load[r] += mass[e] / 2
        load[row_of[e]] -= mass[e] / 2
    return rep


def imbalance(cnt: np.ndarray) -> dict:
    mx = cnt.max(1).astype(np.float64)
    mean = cnt.mean(1)
    return {"busiest": float(mx.mean()), "mean_row": float(mean.mean()), "imb": float((mx - mean).mean()),
            "busiest_p95": float(np.percentile(mx, 95)) if len(mx) else None}


def arm_samples(ms, routes, arms, mask, n_samples, seed, block=None) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for a in arms:
        if a == "dec":
            s = step_samples(routes, mask)
            if len(s) > n_samples:
                s = s[np.sort(rng.choice(len(s), n_samples, replace=False))]
            out[a] = s
        else:
            out[a] = ms.make_samples(routes["seq"], routes["pos"], np.ones(len(routes["seq"]), bool) if mask is None
                                     else mask, ms.parse_arm(a), n_samples, rng, block)
    return out


def evaluate(routes: dict, placements: dict, arms, *, rows: int = 8, mask=None, n_samples: int = 4000, seed: int = 0,
             replicate=(), mass_mask=None, per_layer: bool = False, replicas: dict | None = None,
             policy: str = "greedy") -> dict:
    """{placement name: {arm: {n, pool_tokens, imb, busiest, mean_row, per_layer?}}} + replication rows
    `<name>+rep<H>` (replica_rows on the mass_mask tokens, `policy`). `replicas` {name: ({layer: {expert: [rows]}},
    policy)}: explicit copies of placement `name` (a v2 placement file, make_placement --replicas).
    placements: {name: {layer: row_of [E]} or None (identity)}. `pool_tokens` = size of the token
    pool the samples were drawn from (mask.sum(), or every token without a mask); every sampled token is checked to
    lie in it (callers assert the pool is their held-out set)."""
    ms = mesh_sim()
    E = routes["num_experts"]
    T = routes["idx"].shape[1]
    pool = np.ones(T, bool) if mask is None else np.asarray(mask, bool)
    samples = arm_samples(ms, routes, arms, mask, n_samples, seed)
    for a, s in samples.items():
        used = np.asarray(s)[np.asarray(s) >= 0]
        if used.size and not pool[used].all():
            raise AssertionError(f"arm {a}: sampled tokens outside the evaluation mask")
    ident = np.arange(E) // (E // rows)
    mm = np.ones(routes["idx"].shape[1], bool) if mass_mask is None else np.asarray(mass_mask, bool)
    res: dict = {}
    names = [(n, p, 0) for n, p in placements.items()] + [(f"{n}+rep{h}", p, h) for n, p in placements.items()
                                                           for h in replicate if h > 0]
    for name, pl, h in names:
        res[name] = {}
        for a in arms:
            s = samples[a]
            if len(s) == 0:
                res[name][a] = {"n": 0, "pool_tokens": int(pool.sum())}
                continue
            imbs, busy, mean, per = [], [], [], []
            for li, layer in enumerate(routes["layers"]):
                ro = (pl or {}).get(int(layer))
                ro = ident if ro is None else np.asarray(ro)
                occ = occupancy(routes["idx"][li], s, E)
                exp_rep = (replicas or {}).get(name)
                if h:
                    mass = np.bincount(routes["idx"][li][mm].ravel(), minlength=E).astype(np.float64)
                    cnt = replicate_counts(occ, ro, rows, replica_rows(mass, ro, rows, h), policy)
                elif exp_rep is not None and exp_rep[0].get(int(layer)):
                    cnt = replicate_counts(occ, ro, rows, exp_rep[0][int(layer)], exp_rep[1])
                else:
                    cnt = row_counts(occ, ro, rows)
                st = imbalance(cnt)
                imbs.append(st["imb"])
                busy.append(st["busiest"])
                mean.append(st["mean_row"])
                if per_layer:
                    per.append({"layer": int(layer), **{k: round(v, 4) for k, v in st.items() if v is not None}})
            r = {"n": int(len(s)), "pool_tokens": int(pool.sum()), "imb_sum_layers": float(np.sum(imbs)),
                 "imb_per_layer": float(np.mean(imbs)), "busiest": float(np.mean(busy)), "mean_row": float(np.mean(mean))}
            if per_layer:
                r["per_layer"] = per
            res[name][a] = r
    return res


def wait_model(res: dict, *, measured=MEASURED_WAIT_MS, step=MEASURED_STEP_MS, n_moe: int = 63,
               expert_params: int = 2 * 8192 * 4096, mf: int = 4) -> dict:
    """Calibrate c per arm on identity (A4) and predict the wait / step of every placement [E]. The per-layer MEAN
    imbalance of the simulated layers is scaled to the model's n_moe layers (the measured wait covers all 63)."""
    out = {}
    ident = res.get("identity", {})
    for a, w_id in measured.items():
        base = ident.get(a, {})
        if not base.get("n"):
            continue
        per_layer_imb = base["imb_per_layer"]
        c = w_id / (per_layer_imb * n_moe) if per_layer_imb > 0 else float("nan")       # ms per expert-layer
        mw = expert_params / mf / 1e6
        out[a] = {"measured_wait_ms_identity": w_id, "c_ms_per_expert": c,
                  "implied_us_per_Mw": c * 1e3 / mw, "rows": {}}
        for name, arms in res.items():
            r = arms.get(a, {})
            if not r.get("n"):
                continue
            w = c * r["imb_per_layer"] * n_moe
            row = {"pred_wait_ms": round(w, 3), "saving_ms": round(w_id - w, 3),
                   "busiest": round(r["busiest"], 3), "imb_per_layer": round(r["imb_per_layer"], 4)}
            if a in step:
                row["pred_step_ms"] = round(step[a] - (w_id - w), 2)
                row["pred_step_gain_pct"] = round(100 * (w_id - w) / step[a], 2)
            out[a]["rows"][name] = row
    return out


# ------------------------------------------------------------------------------------------------ driver
def placement_rows(path, routes, rows) -> dict:
    from ergo_tpu.placement import load_placement
    pl = load_placement(path)
    ms = mesh_sim()
    return {int(x): ms.rows_from_slots(pl.slot_expert(x), rows) for x in pl.slots}


def placement_replicas(path) -> tuple[dict, str] | None:
    """A v2 placement file's copies as evaluate(replicas=...) wants them: ({layer: {expert: [extra rows]}}, policy),
    or None (no replicas)."""
    from ergo_tpu.placement import load_placement
    pl = load_placement(path)
    if not pl.replicated_layers():
        return None
    return ({int(x): {int(e): list(rr) for e, rr in reps} for x, reps in pl.replicas.items()}, pl.replica_policy)


def fit_synthetic_sigma(target_b16: float = PERF1_SUMMARY["b16_busiest"], seed: int = 0) -> float:
    """Pick the lognormal sigma whose identity b16 busiest is closest to the perf1 measurement (coarse grid)."""
    best, best_d = 1.3, 1e9
    for sg in (0.9, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7):
        r = synthetic_routes(sigma=sg, layers=2, n_tok=256, seed=seed)
        e = evaluate(r, {"identity": None}, ["b16"], n_samples=600, seed=seed)["identity"]["b16"]["busiest"]
        if abs(e - target_b16) < best_d:
            best, best_d = sg, abs(e - target_b16)
    return best


def run(routes: dict, *, placements_files=(), search: bool = True, rows: int = 8, arms=("b1", "b16"),
        replicate=(0, 4, 8, 16), iters: int = 3000, n_samples: int = 3000, seed: int = 0, per_layer: bool = False,
        measured=MEASURED_WAIT_MS, log=None, policy: str = "parallel") -> dict:
    ms = mesh_sim()
    t0 = time.perf_counter()
    placements: dict = {"identity": None}
    file_reps: dict = {}
    for f in placements_files:
        placements[Path(f).stem] = placement_rows(f, routes, rows)
        file_reps[Path(f).stem] = placement_replicas(f)
    train = ms.split_mask(routes["seq"], routes["pos"])
    info = {}
    if search:
        opt_arms = [a for a in arms if a != "dec"] or ["b1", "b16"]
        pl, inf = ms.search_perm(routes, (rows, 32 // rows if rows <= 32 else 1), opt_arms, iters=iters,
                                 n_samples=n_samples, seed=seed, log=log)
        placements["annealed"] = pl
        info = {"opt_arms": opt_arms, "iters": iters}
    # held-out evaluation: the search used the train half only
    test = ~train
    res = evaluate(routes, placements, list(arms), rows=rows, mask=test, n_samples=n_samples, seed=seed + 7,
                   replicate=[h for h in replicate if h], mass_mask=train, per_layer=per_layer,
                   replicas={k: v for k, v in file_reps.items() if v is not None}, policy=policy)
    return {"label": "[E] simulator on [M] routing (see assumptions)", "assumptions": ASSUMPTIONS,
            "tokens": int(routes["idx"].shape[1]), "moe_layers": int(len(routes["layers"])), "rows": rows,
            "eval": "held-out half (mesh_sim.split_mask complement); placement search and replica choice on the train "
                    "half", "search": info, "imbalance": res,
            "wait_model": wait_model(res, measured=measured, n_moe=N_MOE_REAL,
                                     expert_params=int(routes["expert_params"])),
            "seconds": round(time.perf_counter() - t0, 1)}


def _measured(s: str) -> dict:
    out = {}
    for part in s.split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz", nargs="?", help="router_idx.npz or route_stats.npz")
    ap.add_argument("--synthetic", action="store_true", help="no npz: lognormal popularity prior fitted to perf1 [E]")
    ap.add_argument("--placement", action="append", default=[], help="placement JSON to evaluate (repeatable)")
    ap.add_argument("--no-search", action="store_true", help="skip the annealed placement search")
    ap.add_argument("--arms", default="b1,b16", help="b<n> / r<R> / dec (exact decode steps of route_stats)")
    ap.add_argument("--replicate", default="0,4,8,16", help="hottest experts per layer given a 2nd row copy")
    ap.add_argument("--replica-policy", default="parallel", choices=("greedy", "parallel"),
                    help="copy choice of --replicate rows (moe.decode_slots); placement files carry their own")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--samples", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--measured-wait", default="b1=2.48,b16=6.98", help="[M] identity C2 wait ms/step per arm")
    ap.add_argument("--per-layer", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.synthetic:
        sg = fit_synthetic_sigma(seed=args.seed)
        routes = synthetic_routes(sigma=sg, seed=args.seed)
        src = f"synthetic lognormal sigma={sg} (fitted to perf1 b16 busiest {PERF1_SUMMARY['b16_busiest']} [M])"
    elif args.npz:
        routes = load(args.npz)
        src = str(args.npz)
    else:
        ap.error("give an npz or --synthetic")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    rep = [int(x) for x in args.replicate.split(",") if x.strip()]
    res = run(routes, placements_files=args.placement, search=not args.no_search, rows=args.rows, arms=arms,
              replicate=rep, iters=args.iters, n_samples=args.samples, seed=args.seed, per_layer=args.per_layer,
              measured=_measured(args.measured_wait), log=lambda s: print(s, file=sys.stderr),
              policy=args.replica_policy)
    res["source"] = src
    if args.synthetic:
        res["label"] = "[E] PRIOR: synthetic iid routing (no co-activation structure); real npz needed for [M] routing"
    for a, wm in res["wait_model"].items():
        print(f"{a}: identity wait {wm['measured_wait_ms_identity']} ms [M]; c = {wm['c_ms_per_expert'] * 1e3:.1f} "
              f"us/expert-layer (= {wm['implied_us_per_Mw']:.2f} us/Mw) [E]")
        for name, r in wm["rows"].items():
            print(f"   {name:22s} busiest {r['busiest']:6.2f}  wait {r['pred_wait_ms']:6.2f} ms  saving "
                  f"{r['saving_ms']:+6.2f} ms  step {r.get('pred_step_ms', '-')} ms [E]")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
