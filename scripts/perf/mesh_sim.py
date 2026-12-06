"""PLAN PX2 / P2 step 1 / DP5: expert-placement simulator on REAL routing (router_idx.npz of gate:router_stats).

Metric (decode reads each routed expert's weights once per step, whatever the number of tokens on it): for one step
= a set of tokens, per MoE layer the DISTINCT experts routed by those tokens are counted per mesh row (the EXPERT axis);
the busiest row's count is what the slowest chip decodes (DR#21: the C2 psum waits for it). Also reported: the
busiest row's ROUTES (token x expert pairs; prefill-like work) and the busiest chip's weights in Mw
(= busiest x expert_params / F).

Arms (all on the same tokens):
  b<n>   n tokens of n DIFFERENT sequences (one decode step at bucket b; b=1 = every single token)
  r<R>   R CONSECUTIVE tokens of ONE sequence (the spec-decode verify step R = K+1; plan-checks #8: correlated)
Meshes: (8,4) / (4,8) / (1,32) by default (rows = EXPERT axis; (1,32) = all experts on every chip: busiest = distinct).
Pools: "all" tokens and, when the npz marks generated tokens, "gen" (teacher-forced greedy continuations only).
Baseline: the same arms on synthetic iid uniform top-K routing (the PLAN [E] numbers: (8,4) b1 2.55, (1,32) b1 8).

Placement search (P4 input): per MoE layer a balanced permutation (E/rows experts per row) of the optimisation mesh,
annealed to minimise the weighted mean busiest row over `--opt-arms` on the TRAIN half (alternating 64-token blocks
of every sequence), scored on the other half. Pass (PLAN PX2): held-out within 10 % of train for every opt arm.
perm.json: per layer `slot_expert` (expert id stored at physical slot s; row = s // (E/rows)), identity -> range(E).
KP DR#9: a permutation changes the top-k tie order on device only if the selection order changes; any applied perm
needs an L3/L4 re-gate anyway.

  python scripts/perf/mesh_sim.py results/perf/router_idx.npz [--out-dir DIR] [--iters 3000] [--samples 4000]
  -> DIR/mesh_sim.json + DIR/perm.json (DIR defaults to the npz directory); exit 0 iff the held-out check passed
  AND the perm is not worse than identity on any held-out opt arm (perm.json "ok"; review L11).
CPU only, numpy only. Numbers are [M] routing / [E] timing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MESHES = ((8, 4), (4, 8), (1, 32))
DEFAULT_ARMS = ("b1", "b16", "r4", "r5", "r6", "r8")
DEFAULT_OPT_ARMS = ("b1", "b16", "r8")
DEFAULT_EXPERT_PARAMS = 2 * 8192 * 4096            # up [H, I] + down [I, H] of one Ergo expert (67.1 M weights)
HELDOUT_TOL = 0.10
SPLIT_BLOCK = 64


# ------------------------------------------------------------------------------------------------ data
def load_routes(path) -> dict:
    """router_idx.npz -> dict(idx int [L, T, K], seq [T], pos [T], is_gen [T] bool, layers [L], num_experts, k,
    expert_params). Missing optional keys get defaults (one sequence, positions 0..T-1, no generated tokens)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    return normalize_routes(d)


def normalize_routes(d: dict) -> dict:
    idx = np.asarray(d["idx"])
    if idx.ndim != 3:
        raise ValueError(f"idx must be [L, T, K], got shape {idx.shape}")
    L, T, K = idx.shape
    out = {"idx": idx.astype(np.int32, copy=False)}
    out["seq"] = np.asarray(d.get("seq", np.zeros(T)), np.int64)
    out["pos"] = np.asarray(d.get("pos", np.arange(T)), np.int64)
    out["is_gen"] = np.asarray(d.get("is_gen", np.zeros(T, bool)), bool)
    out["layers"] = np.asarray(d.get("layers", np.arange(L)), np.int64)
    ne = d.get("num_experts")
    out["num_experts"] = int(np.asarray(ne)) if ne is not None else int(idx.max()) + 1
    out["k"] = int(np.asarray(d.get("k", K)))
    ep = d.get("expert_params")
    out["expert_params"] = int(np.asarray(ep)) if ep is not None else DEFAULT_EXPERT_PARAMS
    for k in ("seq", "pos", "is_gen"):
        if out[k].shape != (T,):
            raise ValueError(f"{k} must have shape ({T},), got {out[k].shape}")
    if out["layers"].shape != (L,):
        raise ValueError(f"layers must have shape ({L},)")
    if idx.min() < 0 or idx.max() >= out["num_experts"]:
        raise ValueError(f"expert ids outside [0, {out['num_experts']})")
    return out


def parse_mesh(s: str) -> tuple[int, int]:
    p = s.lower().replace("x", ",").split(",")
    if len(p) != 2:
        raise ValueError(f"mesh {s!r}: want RxF or R,F")
    return int(p[0]), int(p[1])


def mesh_name(m) -> str:
    return f"{m[0]}x{m[1]}"


def parse_arm(a: str) -> tuple[str, int]:
    a = a.strip().lower()
    if len(a) < 2 or a[0] not in "br" or not a[1:].isdigit() or int(a[1:]) < 1:
        raise ValueError(f"arm {a!r}: want b<n> (n tokens of n sequences) or r<R> (R consecutive tokens)")
    return a[0], int(a[1:])


def split_mask(seq, pos, block: int = SPLIT_BLOCK) -> np.ndarray:
    """TRAIN mask: alternating `block`-token blocks of every sequence (offset by the sequence id), so both halves
    hold prompt and generated tokens of every sequence; consecutive windows never straddle the halves."""
    return ((np.asarray(pos) // block + np.asarray(seq)) % 2) == 0


# ------------------------------------------------------------------------------------------------ samples
def _order(seq, pos):
    return np.lexsort((pos, seq))


def make_samples(seq, pos, mask, arm: tuple[str, int], n: int, rng, block: int | None = None) -> np.ndarray:
    """Token-index samples [n_s, m] for one arm over the tokens where `mask` is True.
    b1: every eligible token (or n random ones); b<n>: n_s random steps of min(n, n_seq) tokens from distinct
    sequences; r<R>: windows of R consecutive positions of one sequence (all eligible, or n random), never crossing a
    `block` boundary when `block` is given (train/test split blocks). Empty array [0, m] when nothing is eligible."""
    kind, m = arm
    seq, pos, mask = np.asarray(seq), np.asarray(pos), np.asarray(mask, bool)
    elig = np.flatnonzero(mask)
    if kind == "b" and m == 1:
        pick = elig if len(elig) <= n else np.sort(rng.choice(elig, n, replace=False))
        return pick[:, None]
    if kind == "b":
        seqs = np.unique(seq[elig])
        m_eff = min(m, len(seqs))
        if m_eff == 0:
            return np.zeros((0, m), np.int64)
        by_seq = [elig[seq[elig] == s] for s in seqs]
        out = np.empty((n, m_eff), np.int64)
        for i in range(n):
            chosen = rng.choice(len(seqs), m_eff, replace=False)
            out[i] = [by_seq[c][rng.integers(len(by_seq[c]))] for c in chosen]
        return out
    o = _order(seq, pos)
    so, po, mo = seq[o], pos[o], mask[o]
    T = len(o)
    if T < m:
        return np.zeros((0, m), np.int64)
    starts = np.arange(T - m + 1)
    ok = (so[starts + m - 1] == so[starts]) & (po[starts + m - 1] - po[starts] == m - 1)
    cm = np.concatenate([[0], np.cumsum(~mo)])
    ok &= (cm[starts + m] - cm[starts]) == 0
    if block:
        ok &= (po[starts] // block) == (po[starts + m - 1] // block)
    st = starts[ok]
    if len(st) > n:
        st = np.sort(rng.choice(st, n, replace=False))
    return o[st[:, None] + np.arange(m)[None, :]]


# ------------------------------------------------------------------------------------------------ metric
def counts(idx_l: np.ndarray, samples: np.ndarray, num_experts: int) -> np.ndarray:
    """Routes per (sample, expert): int32 [n_s, E] (token x expert pairs of the sample's tokens)."""
    n = samples.shape[0]
    if n == 0:
        return np.zeros((0, num_experts), np.int32)
    e = idx_l[samples].reshape(n, -1)                                   # [n, m*K]
    flat = (np.arange(n)[:, None] * num_experts + e).ravel()
    return np.bincount(flat, minlength=n * num_experts).reshape(n, num_experts).astype(np.int32)


def row_matrix(row_of: np.ndarray, rows: int) -> np.ndarray:
    a = np.zeros((len(row_of), rows), np.int32)
    a[np.arange(len(row_of)), row_of] = 1
    return a


def busiest(cnt: np.ndarray, row_of: np.ndarray, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (busiest row's DISTINCT experts [n_s], busiest row's ROUTES [n_s])."""
    a = row_matrix(row_of, rows)
    return ((cnt > 0).astype(np.int32) @ a).max(1), (cnt @ a).max(1)


def identity_rows(num_experts: int, rows: int) -> np.ndarray:
    return np.arange(num_experts) // (num_experts // rows)


def rows_from_slots(slot_expert, rows: int) -> np.ndarray:
    """slot_expert[s] = expert at physical slot s -> row_of[expert]."""
    se = np.asarray(slot_expert)
    epr = len(se) // rows
    row_of = np.empty(len(se), np.int64)
    row_of[se] = np.arange(len(se)) // epr
    return row_of


def _stats(be: np.ndarray, br: np.ndarray, mw_per_expert: float) -> dict:
    if len(be) == 0:
        return {"n": 0}
    be64 = be.astype(np.float64)
    return {"n": int(len(be)), "mean": float(be64.mean()), "p50": float(np.percentile(be64, 50)),
            "p95": float(np.percentile(be64, 95)), "max": int(be.max()),
            "routes_mean": float(br.mean()), "routes_p95": float(np.percentile(br, 95)),
            "busiest_mw_mean": float(be64.mean() * mw_per_expert),
            "busiest_mw_p95": float(np.percentile(be64, 95) * mw_per_expert)}


def simulate(routes: dict, meshes, arms, *, mask=None, n_samples: int = 4000, seed: int = 0, row_of=None,
             block: int | None = None, per_layer: bool = False) -> dict:
    """{mesh: {arm: stats over (layer, sample) pairs}}. `row_of`: {mesh name: {layer: row_of [E]}} placement
    (default identity). Samples are drawn once per arm (shared by every layer and mesh)."""
    idx, E = routes["idx"], routes["num_experts"]
    T = idx.shape[1]
    mask = np.ones(T, bool) if mask is None else np.asarray(mask, bool)
    rng = np.random.default_rng(seed)
    samples = {a: make_samples(routes["seq"], routes["pos"], mask, parse_arm(a), n_samples, rng, block)
               for a in arms}
    out: dict = {}
    for mesh in meshes:
        rows, feat = mesh
        if E % rows:
            raise ValueError(f"{E} experts do not split over {rows} rows")
        mw = routes["expert_params"] / feat / 1e6
        res = {}
        for a in arms:
            s = samples[a]
            be_all, br_all, per = [], [], []
            for li, layer in enumerate(routes["layers"]):
                ro = (row_of or {}).get(mesh_name(mesh), {}).get(int(layer))
                ro = identity_rows(E, rows) if ro is None else ro
                be, br = busiest(counts(idx[li], s, E), ro, rows)
                be_all.append(be)
                br_all.append(br)
                if per_layer:
                    per.append(float(be.mean()) if len(be) else None)
            st = _stats(np.concatenate(be_all), np.concatenate(br_all), mw)
            st["tokens_per_step"] = int(s.shape[1]) if s.ndim == 2 else 0
            if per_layer:
                st["per_layer_mean"] = per
            res[a] = st
        out[mesh_name(mesh)] = res
    return out


def uniform_routes(like: dict, n_layers: int = 4, seed: int = 1) -> dict:
    """iid uniform top-K routing with the same tokens / sequences as `like` (the [E] baseline)."""
    rng = np.random.default_rng(seed)
    T, E, K = like["idx"].shape[1], like["num_experts"], like["k"]
    idx = np.stack([np.argpartition(rng.random((T, E)), K, axis=1)[:, :K] for _ in range(n_layers)])
    return dict(like, idx=idx.astype(np.int32), layers=np.arange(n_layers))


# ------------------------------------------------------------------------------------------------ placement search
def _arm_occ(routes, li, samples_by_arm) -> tuple[np.ndarray, np.ndarray]:
    """Stacked distinct-expert occupancy [N, E] int16 of every arm's samples + weights [N] (each arm sums to 1)."""
    occ, w = [], []
    E = routes["num_experts"]
    for s in samples_by_arm.values():
        if len(s) == 0:
            continue
        occ.append((counts(routes["idx"][li], s, E) > 0).astype(np.int16))
        w.append(np.full(len(s), 1.0 / len(s)))
    if not occ:
        raise ValueError("no training samples for the optimisation arms")
    return np.concatenate(occ), np.concatenate(w) / len(occ)


def _objective(occ, w, row_of, rows) -> float:
    return float(w @ (occ.astype(np.int32) @ row_matrix(row_of, rows)).max(1))


def snake_rows(occ, w, rows: int) -> np.ndarray:
    """Greedy start: experts by weighted frequency, dealt to rows in snake order (balanced)."""
    E = occ.shape[1]
    epr = E // rows
    freq = w @ occ
    order = np.argsort(-freq, kind="stable")
    row_of = np.empty(E, np.int64)
    for i, e in enumerate(order):
        rnd, j = divmod(i, rows)
        row_of[e] = j if rnd % 2 == 0 else rows - 1 - j
    assert np.all(np.bincount(row_of, minlength=rows) == epr)
    return row_of


def anneal_rows(occ: np.ndarray, w: np.ndarray, rows: int, iters: int, rng, init=None) -> tuple[np.ndarray, dict]:
    """Simulated annealing over balanced placements (pairwise swaps keep E/rows experts per row) minimising
    sum_s w_s * max_r |experts of sample s on row r|. -> (row_of [E], info)."""
    E = occ.shape[1]
    if rows == 1:
        return np.zeros(E, np.int64), {"start": "trivial", "obj0": None, "obj": None, "accepted": 0}
    starts = {"identity": identity_rows(E, rows), "snake": snake_rows(occ, w, rows)}
    if init is not None:
        starts["given"] = np.asarray(init, np.int64)
    objs = {k: _objective(occ, w, v, rows) for k, v in starts.items()}
    best0 = min(objs, key=objs.get)
    row_of = starts[best0].copy()
    O = occ.astype(np.int32)
    C = O @ row_matrix(row_of, rows)                                    # [N, rows]
    obj = float(w @ C.max(1))
    info = {"start": best0, "start_objs": objs, "obj0": obj}
    if iters <= 0:
        info.update(obj=obj, accepted=0, iters=0)
        return row_of, info

    def delta_of(a, b):
        ra, rb = row_of[a], row_of[b]
        d = O[:, b] - O[:, a]
        ca, cb = C[:, ra] + d, C[:, rb] - d
        keep = C.copy()
        keep[:, ra], keep[:, rb] = ca, cb
        return float(w @ keep.max(1)) - obj, ca, cb

    # temperature from the typical |delta| of random swaps
    probe = []
    for _ in range(min(200, iters)):
        a, b = rng.integers(E, size=2)
        if row_of[a] != row_of[b]:
            probe.append(abs(delta_of(a, b)[0]))
    t0 = max(float(np.mean(probe)) if probe else 0.0, 1e-9)
    t1 = t0 / 100.0
    best_obj, best_rows = obj, row_of.copy()
    acc = 0
    for it in range(iters):
        a, b = rng.integers(E, size=2)
        ra, rb = row_of[a], row_of[b]
        if ra == rb:
            continue
        dl, ca, cb = delta_of(a, b)
        t = t0 * (t1 / t0) ** (it / max(1, iters - 1))
        if dl <= 0 or rng.random() < math.exp(-dl / t):
            C[:, ra], C[:, rb] = ca, cb
            row_of[a], row_of[b] = rb, ra
            obj += dl
            acc += 1
            if obj < best_obj - 1e-12:
                best_obj, best_rows = obj, row_of.copy()
    info.update(obj=_objective(occ, w, best_rows, rows), accepted=acc, iters=iters, t0=t0)
    return best_rows, info


def slots_from_rows(row_of: np.ndarray, rows: int) -> list[int]:
    """row_of[expert] -> slot_expert (row-major, experts sorted inside a row: identity stays identity)."""
    return [int(e) for r in range(rows) for e in np.flatnonzero(np.asarray(row_of) == r)]


def search_perm(routes: dict, mesh, opt_arms, *, iters: int, n_samples: int, seed: int, block: int = SPLIT_BLOCK,
                log=None) -> tuple[dict, dict]:
    """Per layer annealed placement on the TRAIN half -> ({layer: row_of}, info per layer)."""
    rows = mesh[0]
    E = routes["num_experts"]
    if E % rows:
        raise ValueError(f"{E} experts do not split over {rows} rows")
    train = split_mask(routes["seq"], routes["pos"], block)
    rng = np.random.default_rng(seed)
    samp = {a: make_samples(routes["seq"], routes["pos"], train, parse_arm(a), n_samples, rng, block)
            for a in opt_arms}
    placement, infos = {}, {}
    t_start = time.perf_counter()
    for li, layer in enumerate(routes["layers"]):
        occ, w = _arm_occ(routes, li, samp)
        ro, info = anneal_rows(occ, w, rows, iters, np.random.default_rng(seed + 1000 + int(layer)))
        placement[int(layer)] = ro
        infos[int(layer)] = info
        if log is not None and (li % 8 == 0 or li == len(routes["layers"]) - 1):
            log(f"layer {int(layer)}: train obj {info['obj0']:.3f} -> {info['obj']:.3f} ({info['start']}) "
                f"[{time.perf_counter() - t_start:.1f} s]")
    return placement, infos


def heldout_check(train: dict, test: dict, arms, tol: float = HELDOUT_TOL) -> dict:
    rows = {}
    ok = True
    for a in arms:
        tr, te = train.get(a, {}).get("mean"), test.get(a, {}).get("mean")
        if tr is None or te is None or tr <= 0:
            rows[a] = {"train": tr, "test": te, "rel": None, "ok": False}
            ok = False
            continue
        rel = abs(te - tr) / tr
        rows[a] = {"train": tr, "test": te, "rel": rel, "ok": rel <= tol}
        ok &= rel <= tol
    return {"tol": tol, "arms": rows, "ok": bool(ok)}


# ------------------------------------------------------------------------------------------------ driver
def run(routes: dict, *, meshes=DEFAULT_MESHES, arms=DEFAULT_ARMS, opt_mesh=(8, 4), opt_arms=DEFAULT_OPT_ARMS,
        iters: int = 3000, n_samples: int = 4000, seed: int = 0, per_layer: bool = False,
        log=None) -> tuple[dict, dict]:
    """-> (mesh_sim summary, perm.json dict)."""
    t0 = time.perf_counter()
    T = routes["idx"].shape[1]
    pools = {"all": np.ones(T, bool)}
    if routes["is_gen"].any():
        pools["gen"] = routes["is_gen"].copy()
    summary: dict = {
        "tokens": int(T), "sequences": int(len(np.unique(routes["seq"]))),
        "generated_tokens": int(routes["is_gen"].sum()),
        "moe_layers": int(len(routes["layers"])), "num_experts": routes["num_experts"], "k": routes["k"],
        "expert_params": routes["expert_params"], "arms": list(arms), "meshes": [mesh_name(m) for m in meshes],
        "metric": "busiest EXPERT row: distinct routed experts (weights read once per step); routes = token x expert "
                  "pairs; Mw = busiest x expert_params / F",
        "label": "[M] routing from router_idx.npz; Mw -> time via a us/Mw rate is [E]",
        "identity": {}, "uniform_baseline": {}}
    for pool, m in pools.items():
        summary["identity"][pool] = simulate(routes, meshes, arms, mask=m, n_samples=n_samples, seed=seed,
                                             per_layer=per_layer)
    summary["uniform_baseline"] = simulate(uniform_routes(routes), meshes, arms, n_samples=n_samples, seed=seed)
    # placement search on the train half, scored on the held-out half
    train = split_mask(routes["seq"], routes["pos"])
    placement, infos = search_perm(routes, opt_mesh, opt_arms, iters=iters, n_samples=n_samples, seed=seed, log=log)
    key = mesh_name(opt_mesh)
    ro = {key: placement}
    split = {}
    for name, m in (("train", train), ("test", ~train)):
        split[name] = {
            "identity": simulate(routes, [opt_mesh], opt_arms, mask=m, n_samples=n_samples, seed=seed + 7,
                                 block=SPLIT_BLOCK)[key],
            "perm": simulate(routes, [opt_mesh], opt_arms, mask=m, n_samples=n_samples, seed=seed + 7,
                             block=SPLIT_BLOCK, row_of=ro)[key]}
    chk = heldout_check(split["train"]["perm"], split["test"]["perm"], opt_arms)
    gain = {a: {"identity_test": split["test"]["identity"][a].get("mean"),
                "perm_test": split["test"]["perm"][a].get("mean")} for a in opt_arms}
    for g in gain.values():
        it, pt = g["identity_test"], g["perm_test"]
        g["rel_gain"] = (it - pt) / it if it and pt is not None else None
    worse = [a for a, g in gain.items() if g["rel_gain"] is not None and g["rel_gain"] < 0]
    summary["perm_search"] = {"mesh": key, "opt_arms": list(opt_arms), "iters_per_layer": iters,
                              "objective": "mean over opt arms of the mean busiest row (equal arm weights)",
                              "split": f"alternating {SPLIT_BLOCK}-token blocks per sequence", **split,
                              "heldout_check": chk, "test_gain_vs_identity": gain,
                              "perm_worse_than_identity_on": worse}
    summary["ok"] = bool(chk["ok"] and not worse)      # review L11: a perm worse than identity is not ok
    summary["seconds"] = time.perf_counter() - t0
    rows = opt_mesh[0]
    perm = {"mesh": list(opt_mesh), "num_experts": routes["num_experts"],
            "experts_per_row": routes["num_experts"] // rows,
            "semantics": "layers[<layer>].slot_expert[s] = expert id at physical slot s; row = s // experts_per_row",
            "opt_arms": list(opt_arms), "heldout_ok": chk["ok"], "ok": summary["ok"], "test_gain_vs_identity": gain,
            "perm_worse_than_identity_on": worse,
            "note": "DR#9 / PLAN P4: applying a permutation needs the loader permutation + L3/L4 re-gate",
            "layers": {str(layer): {"slot_expert": slots_from_rows(placement[layer], rows),
                                    "train_obj_start": infos[layer]["obj0"], "train_obj": infos[layer]["obj"],
                                    "start": infos[layer]["start"]}
                       for layer in placement}}
    return summary, perm


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz", help="router_idx.npz from gate:router_stats")
    ap.add_argument("--out-dir", default=None, help="default: the npz directory")
    ap.add_argument("--meshes", default=" ".join(mesh_name(m) for m in DEFAULT_MESHES),
                    help="space separated RxF, e.g. '8x4 4x8 1x32'")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="comma separated b<n> / r<R>")
    ap.add_argument("--opt-mesh", default="8x4")
    ap.add_argument("--opt-arms", default=",".join(DEFAULT_OPT_ARMS))
    ap.add_argument("--iters", type=int, default=3000, help="annealing swaps per layer")
    ap.add_argument("--samples", type=int, default=4000, help="max samples per arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-layer", action="store_true", help="also per-layer means (identity placement)")
    args = ap.parse_args(argv)
    routes = load_routes(args.npz)
    meshes = [parse_mesh(s) for s in args.meshes.replace(",", " ").split()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    opt_arms = [a.strip() for a in args.opt_arms.split(",") if a.strip()]
    for a in list(arms) + list(opt_arms):
        parse_arm(a)
    summary, perm = run(routes, meshes=meshes, arms=arms, opt_mesh=parse_mesh(args.opt_mesh), opt_arms=opt_arms,
                        iters=args.iters, n_samples=args.samples, seed=args.seed, per_layer=args.per_layer,
                        log=lambda s: print(s, file=sys.stderr))
    summary["source"] = str(args.npz)
    out = Path(args.out_dir) if args.out_dir else Path(args.npz).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "mesh_sim.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "perm.json").write_text(json.dumps(perm), encoding="utf-8")
    for pool, res in summary["identity"].items():
        for mesh, arms_res in res.items():
            line = "  ".join(f"{a} {r['mean']:.2f}/{r['p95']:.0f}" for a, r in arms_res.items() if r.get("n"))
            print(f"[{pool}] {mesh}: busiest mean/p95  {line}")
    ps = summary["perm_search"]
    for a, g in ps["test_gain_vs_identity"].items():
        print(f"perm {ps['mesh']} {a}: test identity {g['identity_test']:.3f} -> perm {g['perm_test']:.3f} "
              f"(train/test rel {ps['heldout_check']['arms'][a]['rel']})")
    if ps["perm_worse_than_identity_on"]:
        print(f"perm is WORSE than identity on held-out arms {ps['perm_worse_than_identity_on']}: do not apply")
    print(f"held-out within {HELDOUT_TOL:.0%} and no arm worse: {summary['ok']}; "
          f"wrote {out / 'mesh_sim.json'} and {out / 'perm.json'}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
