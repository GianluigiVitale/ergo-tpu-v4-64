"""Track expert-balance: route_stats.npz (or router_idx.npz) -> a placement JSON for RuntimeConfig.expert_placement,
with the simulator's expected C2-wait reduction [E] recorded inside it.

Steps (CPU, numpy):
  0. split: PROMPT-DISJOINT when the npz has `heldout_from` (gate key route_heldout_from: prompts seq < h train,
     seq >= h are the held-out test set, never seen by the search; configs/ladder_route_stats.json = 16 bench +
     16 held-out prompts) or --heldout-from H; otherwise the old within-sequence split (route_stats: alternating
     8-step blocks; router_idx: alternating 64-token blocks), which is autocorrelated and only a fit check;
  1. per MoE layer, mesh_sim.search_perm: simulated annealing over balanced placements (E/ME experts per row)
     minimising the mean busiest row on the TRAIN half of the opt arms;
  2. placement_sim.evaluate on the HELD-OUT half only (build() asserts every arm's sample pool IS the held-out set):
     identity vs the annealed placement, arms b1 / b16 (+ `dec`, the exact co-scheduled decode steps, when the npz
     has `step`), and the wait model calibrated on the measured identity wait (assumptions A1-A6 in
     placement_sim.py; numbers are [E]); + `prefill`: MoE prefill chunk count n_chunks = ceil(max_row_load / rc)
     (moe.moe_prefill) over contiguous held-out windows, identity vs placement [E];
  3. decide: write the file only if the placement is not worse than identity on ANY held-out arm, needs no more
     prefill chunks than identity, and saves at least --min-saving-ms on the b16 (or dec) arm; else exit 1 and
     write nothing (--force writes anyway, marked ok=false).
Experts are sorted inside each row (loader reads stay as contiguous as possible: tests/model/test_expert_placement.py
real-plan test, +4 % read bytes for a random placement).

--replicas N (track hot-expert-rep, ergo_tpu/placement.py v2): after step 1, per layer the N hottest experts by TRAIN
routing mass get a copy on the lightest other row (placement_sim.replica_rows), hottest first; step 2 also scores
"placement_rep" (the engine's copy choice, --replica-policy) on the held-out tokens; step 3 then gates on
placement_rep and also requires it to be no worse than the placement alone on every arm and the replica slots to fit
the REAL config's HBM budget (hbm_check: Config.hbm_report "expert_replicas" + total + headroom <= usable; printed).
  python scripts/perf/make_placement.py results/<date>-rsA/rank0/route_stats.npz --name rs1r8 --replicas 8

  python scripts/perf/make_placement.py results/<date>-rsA/rank0/route_stats.npz --name rs1
  -> configs/placement/rs1.json (commit it; the pod stages the code tree). The B arm is a DIFFERENT ladder
  (L3/L4 re-gate, decode_bench on the held-out prompts first); exact command in notes/expert-balance-handover.md (unpublished):
  bash scripts/ergo.sh launch --mode gate:ladder --verify standard --gate-json @configs/ladder_placement_b.json \
       --runtime-json '{"expert_placement":"configs/placement/rs1.json","compile_census_skip":["kv_copy"]}' \
       --run-id rsB-<utc>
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


def placement_sim():
    spec = importlib.util.spec_from_file_location("ergo_placement_sim", ROOT / "scripts" / "perf" / "placement_sim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("ergo_placement_sim", mod)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def decide(eval_rows: dict, *, min_saving_ms: float, gate_arm: str, prefill: dict | None = None,
           hbm: dict | None = None) -> tuple[bool, list[str]]:
    """eval_rows = wait_model output {arm: {"rows": {name: {saving_ms, imb_per_layer}}}} + raw imbalance.
    prefill = prefill_chunks() output {name: {chunks, ...}} (None: not checked). With a "placement_rep" row
    (--replicas) the file written is placement + replicas: it must also be no worse than the placement alone on
    every held-out arm, fit the HBM budget (`hbm` = hbm_check()), and carry the gate-arm saving itself."""
    reasons = []
    if prefill is not None:
        pi, pp = prefill.get("identity"), prefill.get("placement")
        if pi is None or pp is None:
            reasons.append("prefill: placement / identity not evaluated")
        elif pp["chunks"] > pi["chunks"]:
            reasons.append(f"prefill: placement needs MORE MoE prefill chunks than identity on held-out windows "
                           f"({pp['chunks']} > {pi['chunks']}, cp {pp['cp']})")
    for arm, wm in eval_rows.items():
        r, i = wm["rows"].get("placement"), wm["rows"].get("identity")
        if r is None or i is None:
            reasons.append(f"{arm}: placement / identity not evaluated")
        elif r["imb_per_layer"] > i["imb_per_layer"] + 1e-9:          # raw imbalance: independent of calibration
            reasons.append(f"{arm}: placement WORSE than identity on held-out (imbalance {r['imb_per_layer']:.3f} > "
                           f"{i['imb_per_layer']:.3f} experts/layer)")
        elif not np.isfinite(r["saving_ms"]):
            reasons.append(f"{arm}: saving not finite (identity imbalance 0: the wait model cannot be calibrated)")
    final = "placement_rep" if any("placement_rep" in wm["rows"] for wm in eval_rows.values()) else "placement"
    if final == "placement_rep":            # replicas must not lose to the same placement without them on ANY arm
        for arm, wm in eval_rows.items():
            r, p = wm["rows"].get("placement_rep"), wm["rows"].get("placement")
            if r is None or p is None:
                reasons.append(f"{arm}: placement_rep / placement not evaluated")
            elif r["imb_per_layer"] > p["imb_per_layer"] + 1e-9:
                reasons.append(f"{arm}: replicas WORSE than the placement alone on held-out (imbalance "
                               f"{r['imb_per_layer']:.3f} > {p['imb_per_layer']:.3f} experts/layer)")
    if hbm is not None and not hbm["ok"]:
        reasons.append(f"HBM: {hbm['reason']}")
    g = eval_rows.get(gate_arm, {}).get("rows", {}).get(final)
    if g is None:
        reasons.append(f"gate arm {gate_arm} not evaluated")
    elif not (g["saving_ms"] >= min_saving_ms):
        reasons.append(f"{gate_arm}: {final} saving {g['saving_ms']:.3f} ms < {min_saving_ms} ms [E]")
    return not reasons, reasons


def choose_replicas(routes: dict, row_of_by_layer: dict, train, *, rows: int, n: int) -> dict:
    """{layer: {expert: [extra row]}}: per layer the n hottest experts by TRAIN routing mass get one copy on the
    lightest other row (placement_sim.replica_rows: ceil(n/rows) copies per row while possible), hottest first (the
    order is the engine's routing priority)."""
    if n <= 0:
        return {}
    ps = placement_sim()
    E = int(routes["num_experts"])
    ident = np.arange(E) // (E // rows)
    out = {}
    for li, layer in enumerate(routes["layers"]):
        ro = row_of_by_layer.get(int(layer))
        ro = ident if ro is None else np.asarray(ro)
        mass = np.bincount(np.asarray(routes["idx"][li])[np.asarray(train, bool)].ravel(),
                           minlength=E).astype(np.float64)
        out[int(layer)] = {int(e): [int(r)] for e, r in ps.replica_rows(mass, ro, rows, n).items()}
    return out


def hbm_check(replicas: dict, *, rows: int, runtime: dict | None = None, config_path=None) -> dict:
    """[E] per-chip HBM of the replica slots on the REAL model (Config.hbm_report "expert_replicas", the same
    formula the engine admits with): X_l = max copies per row of layer l, bytes = sum_l X_l x one expert slot; ok iff
    total + extra + headroom <= hbm_usable_bytes of the real config with `runtime` overrides (Config.validate's rule)."""
    from ergo_tpu.config import Config
    from ergo_tpu.placement import expert_slot_bytes
    path = Path(config_path) if config_path else ROOT / "fixtures" / "tokenizer" / "config.json"
    cfg = Config.load(path, **(runtime or {}))
    rep0 = cfg.hbm_report()
    xs = {x: int(np.bincount([r for rr in reps.values() for r in rr], minlength=rows).max()) if reps else 0
          for x, reps in replicas.items()}
    per_slot = expert_slot_bytes(cfg)
    extra = int(sum(xs.values()) * per_slot)
    total = rep0["total"] + extra
    limit = cfg.runtime.hbm_usable_bytes - cfg.runtime.hbm_headroom_bytes
    ok = total <= limit
    return {"ok": bool(ok), "extra_bytes_per_chip": extra, "extra_slots": int(sum(xs.values())),
            "max_extra_slots_per_layer": int(max(xs.values(), default=0)), "slot_bytes": int(per_slot),
            "total_bytes": int(total), "limit_bytes": int(limit), "config": str(path), "label": "E",
            "reason": "" if ok else (f"total {total / 1e9:.2f} GB/chip with replicas (+{extra / 1e9:.2f}) > usable "
                                     f"{cfg.runtime.hbm_usable_bytes / 1e9:.2f} - headroom "
                                     f"{cfg.runtime.hbm_headroom_bytes / 1e9:.2f} GB")}


def train_mask(routes: dict, block_steps: int = 8, heldout_from: int | None = None) -> np.ndarray:
    """TRAIN mask. `heldout_from` (argument, else npz `heldout_from`): prompt-disjoint, seq < h train, seq >= h test
    (every co-scheduled step must be wholly one side: ValueError otherwise; both sides non-empty). Else route_stats
    (npz `step`): alternating blocks of `block_steps` decode steps, so every co-scheduled step is wholly train or
    wholly test; else mesh_sim.split_mask (alternating 64-token blocks per sequence)."""
    h = heldout_from if heldout_from is not None else routes.get("heldout_from")
    if h is not None:
        seq = np.asarray(routes["seq"], np.int64)
        tr = seq < int(h)
        if tr.all() or not tr.any():
            raise ValueError(f"heldout_from {h}: the train or the held-out prompt set is empty "
                             f"(seq {int(seq.min())}..{int(seq.max())})")
        if "step" in routes:
            st = np.asarray(routes["step"], np.int64)
            mixed = np.setdiff1d(np.intersect1d(st[tr], st[~tr]), [-1])
            if len(mixed):
                raise ValueError(f"heldout_from {h}: {len(mixed)} decode steps mix train and held-out prompts "
                                 "(h must be a multiple of route_b)")
        return tr
    if "step" in routes:
        st = np.asarray(routes["step"], np.int64)
        return (st // block_steps) % 2 == 0
    return placement_sim().mesh_sim().split_mask(routes["seq"], routes["pos"])


def search(routes: dict, rows: int, opt_arms, train, *, iters: int, n_samples: int, seed: int, log=None) -> dict:
    """mesh_sim's per-layer annealing (balanced swaps, E/rows experts per row) on the TRAIN samples of `opt_arms`
    (b<n>, r<R>, or `dec` = exact decode steps), equal weight per arm -> {layer: row_of}."""
    ps = placement_sim()
    ms = ps.mesh_sim()
    samp = ps.arm_samples(ms, routes, list(opt_arms), train, n_samples, seed, ms.SPLIT_BLOCK)
    out = {}
    t0 = time.perf_counter()
    for li, layer in enumerate(routes["layers"]):
        occ, w = [], []
        for s in samp.values():
            if len(s):
                occ.append(ps.occupancy(routes["idx"][li], s, routes["num_experts"]).astype(np.int16))
                w.append(np.full(len(s), 1.0 / len(s)))
        if not occ:
            raise ValueError("no training samples")
        occ_a, w_a = np.concatenate(occ), np.concatenate(w) / len(occ)
        ro, info = ms.anneal_rows(occ_a, w_a, rows, iters, np.random.default_rng(seed + 1000 + int(layer)))
        out[int(layer)] = ro
        if log is not None and (li % 8 == 0 or li == len(routes["layers"]) - 1):
            log(f"layer {int(layer)}: train obj {info['obj0']:.3f} -> {info['obj']:.3f} ({info['start']}) "
                f"[{time.perf_counter() - t0:.1f} s]")
    return out


def prefill_chunks(routes: dict, placements: dict, mask, *, rows: int, pm: int = 32, cp_max: int = 1024) -> dict:
    """[E] MoE prefill cost proxy (moe.moe_prefill): per contiguous window of cp tokens of one sequence (cp = the
    largest power of two <= min(cp_max, shortest masked sequence)), per layer, n_chunks = ceil(max_r n_r / rc),
    n_r = routes of the window owned by row r, rc = Config.route_chunk(cp) = min(round_up(ceil(2 cp K / ME), pm),
    round_up(cp K, pm)). -> {name: {chunks (sum over windows x layers), windows, cp, max_row_over_rc}}."""
    idx = np.asarray(routes["idx"])
    E, K = int(routes["num_experts"]), idx.shape[2]
    m = np.asarray(mask, bool)
    seq, pos = np.asarray(routes["seq"]), np.asarray(routes["pos"])
    per_seq = []
    for q in np.unique(seq[m]):
        t = np.flatnonzero(m & (seq == q))
        per_seq.append(t[np.argsort(pos[t], kind="stable")])
    if not per_seq:
        return {}
    cp = 1 << int(np.floor(np.log2(max(1, min(cp_max, min(len(t) for t in per_seq))))))
    rup = lambda x, a: -(-x // a) * a                                       # noqa: E731
    rc = min(rup(-(-2 * cp * K // rows), pm), rup(cp * K, pm))
    wins = [t[i:i + cp] for t in per_seq for i in range(0, len(t) - cp + 1, cp)]
    ident = np.arange(E) // (E // rows)
    out = {}
    for name, pl in placements.items():
        tot, worst = 0, 0.0
        for li, layer in enumerate(routes["layers"]):
            ro = (pl or {}).get(int(layer))
            ro = ident if ro is None else np.asarray(ro)
            for w in wins:
                n_r = np.bincount(ro[idx[li][w].ravel()], minlength=rows)
                tot += int(-(-int(n_r.max()) // rc))
                worst = max(worst, float(n_r.max() / rc))
        out[name] = {"chunks": tot, "windows": len(wins), "layers": int(len(routes["layers"])), "cp": cp, "rc": rc,
                     "max_row_over_rc": round(worst, 4)}
    return out


def build(routes: dict, *, rows: int = 8, opt_arms=("b1", "b16"), iters: int = 3000, n_samples: int = 3000,
          seed: int = 0, log=None, placement: dict | None = None, heldout_from: int | None = None,
          prefill_pm: int = 32, replicas: int = 0, replica_policy: str = "parallel") -> tuple[dict, dict]:
    """-> ({layer: slot_expert}, evaluation on the held-out half: imbalance + wait_model [E] + prefill chunks).
    `placement` ({layer: row_of}) skips the search and only evaluates (tests: an adversarial placement must be
    rejected). Fails closed (AssertionError) unless every evaluated arm drew its samples from exactly the held-out
    tokens (~train)."""
    ps = placement_sim()
    ms = ps.mesh_sim()
    E = routes["num_experts"]
    train = train_mask(routes, heldout_from=heldout_from)
    test = ~train
    arms = list(opt_arms) + (["dec"] if "step" in routes and "dec" not in opt_arms else [])
    pl = placement if placement is not None else search(routes, rows, arms, train, iters=iters, n_samples=n_samples,
                                                        seed=seed, log=log)
    reps = choose_replicas(routes, pl, train, rows=rows, n=replicas)       # TRAIN mass only (held-out stays unseen)
    names = {"identity": None, "placement": pl, **({"placement_rep": pl} if reps else {})}
    res = ps.evaluate(routes, names, arms, rows=rows, mask=test, n_samples=n_samples, seed=seed + 7,
                      replicas={"placement_rep": (reps, replica_policy)} if reps else None)
    n_test = int(test.sum())
    for name, per_arm in res.items():                   # the decision is scored on held-out tokens only
        for a, r in per_arm.items():
            if r.get("pool_tokens") != n_test:
                raise AssertionError(f"{name}/{a}: evaluated on a pool of {r.get('pool_tokens')} tokens, "
                                     f"held-out set has {n_test}")
    pf = prefill_chunks(routes, {"identity": None, "placement": pl}, test, rows=rows, pm=prefill_pm)
    measured = dict(ps.MEASURED_WAIT_MS)
    wm_in = {k: dict(v) for k, v in res.items()}
    if "dec" in arms:                       # exact decode steps (b16 bucket) calibrate on the b16 measurement
        for k in wm_in:
            wm_in[k]["b16_dec"] = wm_in[k]["dec"]
        measured["b16_dec"] = measured["b16"]
    wm = ps.wait_model(wm_in, measured=measured, n_moe=ps.N_MOE_REAL, expert_params=int(routes["expert_params"]))
    slots = {int(x): ms.slots_from_rows(ro, rows) for x, ro in pl.items()}
    for se in slots.values():
        assert sorted(se) == list(range(E))
    split = ("prompts" if (heldout_from is not None or routes.get("heldout_from") is not None)
             else "steps" if "step" in routes else "blocks")
    return slots, {"imbalance": res, "wait_model": wm, "prefill": pf, "train_tokens": int(train.sum()),
                   "replicas": reps, "replica_policy": replica_policy,
                   "test_tokens": n_test, "arms": arms, "split": split,
                   "train_seqs": sorted({int(x) for x in np.asarray(routes["seq"])[train]}),
                   "test_seqs": sorted({int(x) for x in np.asarray(routes["seq"])[test]})}


def main(argv=None) -> int:
    from ergo_tpu.placement import write_placement
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz", help="route_stats.npz (gate:route_stats) or router_idx.npz (gate:router_stats)")
    ap.add_argument("--name", required=True, help="placement name -> configs/placement/<name>.json")
    ap.add_argument("--out", default=None, help="explicit output path (default configs/placement/<name>.json)")
    ap.add_argument("--rows", type=int, default=8, help="expert rows of the mesh (8 for (8,4))")
    ap.add_argument("--opt-arms", default="b1,b16")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--samples", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-saving-ms", type=float, default=0.3, help="[E] b16 (dec) wait saving required to write")
    ap.add_argument("--force", action="store_true", help="write even when the decision fails (ok=false)")
    ap.add_argument("--heldout-from", type=int, default=None,
                    help="prompt-disjoint split: seq >= H held out (default: the npz `heldout_from`, else the "
                         "within-sequence split)")
    ap.add_argument("--prefill-pm", type=int, default=32, help="KernelConfig.moe_prefill_pm (prefill chunk check)")
    ap.add_argument("--replicas", type=int, default=0,
                    help="hot-expert replication: the N hottest experts per layer (train mass) get a copy on another "
                         "row (v2 file; HBM checked against the real config's budget)")
    ap.add_argument("--replica-policy", default="parallel", choices=("greedy", "parallel"),
                    help="engine copy choice per step (ergo_tpu/placement.py)")
    ap.add_argument("--runtime-json", default="{}",
                    help="runtime overrides of the real config for the HBM check (e.g. spec / batch_lanes of the run)")
    ap.add_argument("--hf-config", default=None, help="real HF config.json (default fixtures/tokenizer/config.json)")
    args = ap.parse_args(argv)
    ps = placement_sim()
    t0 = time.perf_counter()
    routes = ps.load(args.npz)
    opt = [a.strip() for a in args.opt_arms.split(",") if a.strip()]
    slots, ev = build(routes, rows=args.rows, opt_arms=opt, iters=args.iters, n_samples=args.samples, seed=args.seed,
                      log=lambda s: print(s, file=sys.stderr), heldout_from=args.heldout_from,
                      prefill_pm=args.prefill_pm, replicas=args.replicas, replica_policy=args.replica_policy)
    hbm = None
    if ev["replicas"]:
        hbm = hbm_check(ev["replicas"], rows=args.rows, runtime=json.loads(args.runtime_json),
                        config_path=args.hf_config)
        print(f"hbm: replicas +{hbm['extra_bytes_per_chip'] / 1e9:.3f} GB/chip ({hbm['extra_slots']} extra slots, "
              f"max {hbm['max_extra_slots_per_layer']}/row/layer, {hbm['slot_bytes'] / 1e6:.2f} MB each) -> total "
              f"{hbm['total_bytes'] / 1e9:.2f} GB vs limit {hbm['limit_bytes'] / 1e9:.2f} GB: "
              f"{'OK' if hbm['ok'] else 'OVER BUDGET'} [E]")
    gate_arm = "b16_dec" if "b16_dec" in ev["wait_model"] else "b16"
    ok, reasons = decide(ev["wait_model"], min_saving_ms=args.min_saving_ms, gate_arm=gate_arm, prefill=ev["prefill"],
                         hbm=hbm)
    print(f"split: {ev['split']} (train seqs {len(ev['train_seqs'])}, held-out seqs {len(ev['test_seqs'])}, "
          f"held-out tokens {ev['test_tokens']})" + ("" if ev["split"] == "prompts" else
                                                     "  WARNING: not prompt-disjoint (fit check only)"))
    for name, r in ev["prefill"].items():
        print(f"prefill  {name:10s} chunks {r['chunks']} over {r['windows']} windows x {r['layers']} layers "
              f"(cp {r['cp']}, max row/rc {r['max_row_over_rc']}) [E, held-out]")
    for arm, wm in ev["wait_model"].items():
        for name, r in wm["rows"].items():
            print(f"{arm:8s} {name:13s} busiest {r['busiest']:6.2f}  wait {r['pred_wait_ms']:6.2f} ms  saving "
                  f"{r['saving_ms']:+6.2f} ms  step {r.get('pred_step_ms', '-')} ms [E, held-out]")
    print("decision:", "OK" if ok else "REJECT: " + "; ".join(reasons))
    if not ok and not args.force:
        return 1
    raw = Path(args.npz).read_bytes()
    out = Path(args.out) if args.out else ROOT / "configs" / "placement" / f"{args.name}.json"
    rows_e = int(routes["num_experts"]) // args.rows
    write_placement(out, slots, num_experts=int(routes["num_experts"]), experts_per_row=rows_e,
                    mesh=[args.rows, max(1, 32 // args.rows)], name=args.name, ok=bool(ok), reasons=reasons,
                    source={"npz": str(args.npz), "sha256": hashlib.sha256(raw).hexdigest(),
                            "tokens": int(routes["idx"].shape[1]), "moe_layers": int(len(routes["layers"]))},
                    expected=ev["wait_model"], assumptions=ps.ASSUMPTIONS,
                    label="[E] simulator on [M] routing; held-out half; see assumptions",
                    search={"opt_arms": opt, "iters": args.iters, "seed": args.seed, "split": ev["split"],
                            "train_seqs": ev["train_seqs"], "test_seqs": ev["test_seqs"]},
                    prefill=ev["prefill"],
                    replicas_by_layer=ev["replicas"] or None, replica_policy=ev["replica_policy"],
                    **({"replicas_n": args.replicas, "hbm": hbm} if ev["replicas"] else {}),
                    seconds=round(time.perf_counter() - t0, 1))
    print(f"wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
