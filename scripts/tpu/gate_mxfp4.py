"""MXFP4 kernel exactness gates (DESIGN §5.3) for every candidate config; --cpu-smoke runs interpret mode. Owner: group C.

Gates per config (m, K, N, tk, tn, grid order, shared_lhs, zero_inactive):
  identity : one-hot lhs rows (row i selects K row k_i) -> bf16 output == dequantized weight rows, bit for bit
             (f32 compare; -0 == +0), 3 active groups of a G_cap=4 call, REPEATED until the chosen K rows cover every
             row offset of the tk tile (every piece q, word row r and half h of K row q*tk/4 + 2r + h, i.e. every
             scale group), walking a different tk tile per call; plus the piece-boundary rows (first / last of every
             tk/4 piece) as extra calls. Fails closed if the covered (piece, word row, half) count != tk.
             zero_inactive=True: the never-visited group 3 must be exact 0;
  random   : random lhs: error vs an f64 reference normalised by sum|x*w| <= max(2 x the XLA fallback's own error,
             floor) (ulp-vs-XLA kept as info: TPU accumulation orders differ), and max err / max |ref| < 1e-2
             (active groups; inactive == 0 only when zeroed);
  empty    : num_groups == 0 -> zero_inactive=True: every output element exactly 0 (forced step + aliased zeros,
             LESSONS P0 #1); zero_inactive=False (production, moe.py): group 0 (the forced step) exactly 0.
Both zero_inactive variants are gated by default (`--zero-inactive both|true|false`); False is the one moe.py runs.
Real-bytes gate (--real-shard FILE): layer-1 experts (default 0,137,200) of `layers.1.feed_forward.{up,down}_proj`
from a local safetensors shard through `repack_device` (up: tk_up, N-split chip slices; down: tk_down, K-split chip
slices) + identity kernel == `dequant_np` of the checkpoint bytes == the field-wise reference.

One-line commands:
  python scripts/tpu/gate_mxfp4.py --cpu-smoke                       # CPU, interpret mode, tiny shapes
  python scripts/tpu/gate_mxfp4.py --out results/$(date +%F)-L1/gate_mxfp4.json   # TPU, every production config
  python scripts/tpu/gate_mxfp4.py --shard 2/5 --out OUT/gate_mxfp4.shard2.json  # MX1: items i with i % 5 == 2
  python scripts/tpu/gate_mxfp4.py --merge OUT/gate_mxfp4.shard*.json --out OUT/gate_mxfp4.json   # 0 iff 100/100
Sharding (MX1, PLAN §2): the work items are the (config, zero_inactive) report entries in the unsharded order; item i
runs in shard K/N iff i % N == K. Every random input is seeded by the item's config index and every container by its
(K, N, tk) (not by which config created it first), so a sharded entry is identical to the unsharded one. `--merge`
fails unless the shards are one complete K = 0..N-1 set covering every item exactly once.
  python scripts/tpu/gate_mxfp4.py --real-shard /dev/shm/ergo/cache/model-00003-of-00065.safetensors --out ...
Exit code 0 iff every gate passed. Results are [M] on the platform recorded in the JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

CONTAINER_SEED = 20261203                 # containers are seeded by (CONTAINER_SEED, K, N, tk): shard-independent
BUG_FACTOR = 4.0                          # PLAN MX1 fallback: kernel error > 4x the bound -> kernel bug, isolate
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _jax():
    import jax
    import jax.numpy as jnp
    return jax, jnp


def random_container(rng: np.random.Generator, e: int, k: int, n: int, tk: int, lo: int = 99, hi: int = 126):
    """Random packed container (every int32 word is a valid fp4_bf16 word) with scale bytes in [lo, hi]."""
    data = rng.integers(-2**31, 2**31, (e, k // 8, n), dtype=np.int64).astype(np.int32)
    sb = rng.integers(lo, hi + 1, (e, k // tk, tk // 128, n, 4), dtype=np.uint32)
    scale = (sb[..., 0] | sb[..., 1] << 8 | sb[..., 2] << 16 | sb[..., 3] << 24).view(np.int32)
    return data, scale


def bf16_ulp(x: np.ndarray) -> np.ndarray:
    ax = np.maximum(np.abs(x.astype(np.float32)), np.float32(2.0 ** -126))
    return np.exp2(np.floor(np.log2(ax)) - 7).astype(np.float32)


def identity_row_sets(k: int, tk: int, m: int, ng: int, rng: np.random.Generator) -> tuple[list[np.ndarray], dict]:
    """K-row sets for the identity calls: each call holds ng groups x m rows. The walk covers every offset of the tk
    tile (piece q = o // (tk/4), word row r = (o % (tk/4)) // 2, half h = o % 2) in a different tk tile per call;
    then the piece-boundary rows (first and last row of every tk/4 piece over all of K) as extra calls.
    -> (list of [ng, m] row arrays, coverage dict)."""
    per_call = ng * m
    n_tiles = k // tk
    offs = rng.permutation(tk)
    calls = []
    for c0 in range(0, tk, per_call):
        o = offs[c0:c0 + per_call]
        if o.size < per_call:                                   # pad with random offsets (already covered)
            o = np.concatenate([o, rng.choice(np.setdiff1d(np.arange(tk), o), per_call - o.size, replace=False)])
        tile = (c0 // per_call) % n_tiles
        calls.append((tile * tk + o).reshape(ng, m))
    piece = tk // 4
    special = np.unique(np.concatenate([np.arange(0, k, piece), np.arange(piece - 1, k, piece)]))
    for c0 in range(0, special.size, per_call):
        sp = special[c0:c0 + per_call]
        if sp.size < per_call:
            fill = np.setdiff1d(np.arange(k), sp)
            sp = np.concatenate([sp, rng.choice(fill, per_call - sp.size, replace=False)])
        calls.append(rng.permutation(sp).reshape(ng, m))
    rows = np.concatenate([c.reshape(-1) for c in calls])
    o = rows % tk
    pairs = {(int(x) // piece, (int(x) % piece) // 2, int(x) % 2) for x in o}
    cov = dict(calls=len(calls), covered_piece_wordrow_half=len(pairs), expected=tk,
               boundary_rows=int(special.size), boundary_covered=bool(np.isin(special, rows).all()))
    return calls, cov


def candidate_configs(cpu_smoke: bool, all_m: bool) -> list[dict]:
    from ergo_tpu.kernels.mxfp4.configs import TILES
    if cpu_smoke:
        base = [dict(m=8, k=512, n=256, tk=512, tn=128), dict(m=32, k=128, n=512, tk=128, tn=128),
                dict(m=8, k=1024, n=256, tk=256, tn=128)]
    else:
        base = [dict(m=m, k=k, n=n, tk=tk, tn=tn) for (m, k, n), (tk, tn, _) in sorted(TILES.items())
                if all_m or m in (8, 16, 32)]
    out = []
    for c in base:
        for go in ("n_first", "group_first"):
            for shared in ((False, True) if c["m"] <= 16 or cpu_smoke else (False,)):
                out.append(dict(c, grid_order=go, shared_lhs=shared))
    return out


def gate_config(c: dict, *, e_loc: int, interpret: bool, seed: int, containers: dict,
                zero_inactive: bool = True) -> dict:
    jax, jnp = _jax()
    from ergo_tpu.kernels.mxfp4.configs import vmem_estimate
    from ergo_tpu.kernels.mxfp4.format import dequant_np
    from ergo_tpu.kernels.mxfp4.kernel import mxfp4_group_matmul
    from ergo_tpu.kernels.mxfp4.panels import GroupMeta
    from ergo_tpu.kernels.mxfp4.xla import mxfp4_group_matmul_xla

    m, k, n, tk, tn = c["m"], c["k"], c["n"], c["tk"], c["tn"]
    go, shared = c["grid_order"], c["shared_lhs"]
    rng = np.random.default_rng(seed)
    key = (k, n, tk)
    if key not in containers:
        d, s = random_container(np.random.default_rng([CONTAINER_SEED, k, n, tk]), e_loc, k, n, tk)
        containers[key] = (d, s, jax.device_put(d), jax.device_put(s))
    d_np, s_np, d, s = containers[key]
    experts = [0, e_loc - 1, e_loc // 2, 1 % e_loc]
    g_cap, ng = 4, 3
    deq = dequant_np(d_np[experts[:ng]], s_np[experts[:ng]], tk=tk)          # [3, K, N] f32
    meta = GroupMeta(expert=jnp.asarray(experts, jnp.int32), num_groups=jnp.int32(ng))
    zi = bool(zero_inactive)
    res = dict(c, zero_inactive=zi, vmem_estimate=vmem_estimate(m, tk, tn, 4), ok=True, gates={})
    act = slice(0, ng)                       # groups whose values are defined in both variants

    def call(lhs, meta, out_dtype, xla=False):
        if xla:
            return mxfp4_group_matmul_xla(lhs, d, s, meta, tk=tk, out_dtype=out_dtype, shared_lhs=shared)
        return mxfp4_group_matmul(lhs, d, s, meta, m=m, tk=tk, tn=tn, out_dtype=out_dtype, shared_lhs=shared,
                                  grid_order=go, interpret=interpret, zero_inactive=zi)

    # identity: repeated calls whose rows cover every (piece, word row, half) of the tk tile + piece boundaries.
    # shared_lhs: every group gets the same rows, so the coverage walk advances m rows per call instead of ng*m
    sets, cov = identity_row_sets(k, tk, m, 1 if shared else ng, rng)
    mism, inactive_bad = 0, 0
    for rs in sets:
        rows = [rs[0]] * g_cap if shared else list(rs) + [rng.choice(k, m, replace=False)] * (g_cap - ng)
        onehot = np.zeros((g_cap, m, k), np.float32)
        for g in range(g_cap):
            onehot[g, np.arange(m), rows[g]] = 1
        lhs = jnp.asarray(onehot[0] if shared else onehot, jnp.bfloat16)
        out = np.asarray(jax.block_until_ready(call(lhs, meta, jnp.bfloat16)).astype(jnp.float32))
        mism += int(sum(int(np.sum(out[g] != deq[g][rows[g]])) for g in range(ng)))
        if zi:
            inactive_bad += int(np.sum(out[ng:] != 0))
    cov_ok = cov["covered_piece_wordrow_half"] == tk and cov["boundary_covered"]
    res["gates"]["identity"] = dict(ok=bool(mism == 0 and inactive_bad == 0 and cov_ok), mismatches=mism,
                                    inactive_nonzero=inactive_bad, coverage=cov)

    # random vs XLA fallback and numpy f32
    x = rng.standard_normal((m, k) if shared else (g_cap, m, k)).astype(np.float32)
    lhs = jnp.asarray(x, jnp.bfloat16)
    xb = np.asarray(lhs.astype(jnp.float32))
    xb = np.broadcast_to(xb, (g_cap, m, k)) if shared else xb
    rand = {}
    # f64 reference and the forward-error scale sum_k |x_k * w_k| per output element. On TPU the kernel (tk-chunked
    # f32 accumulation) and XLA's dot accumulate in different orders, so "<= 1 bf16 ulp of the result vs XLA" fails on
    # cancellation-heavy outputs (measured 2026-12-02: 1.5-16 ulp and 5e33 ulp on a near-zero element, with the same
    # error vs f64 as passing configs). Criterion: kernel error vs f64, normalised by that scale, is at most 2x XLA's
    # own normalised error (or a floor: 2^-20 f32 accumulation, 2^-8 bf16 output rounding). The exact identity gate
    # above is what proves the decode / packing bit for bit.
    ref = np.einsum("gmk,gkn->gmn", xb[:ng].astype(np.float64), deq.astype(np.float64))
    scale = np.einsum("gmk,gkn->gmn", np.abs(xb[:ng]).astype(np.float64), np.abs(deq).astype(np.float64))
    scale = np.maximum(scale, 1e-30)
    for name, od, floor in (("f32", jnp.float32, 2.0 ** -20), ("bf16", jnp.bfloat16, 2.0 ** -8)):
        a = np.asarray(call(lhs, meta, od).astype(jnp.float32))
        b = np.asarray(call(lhs, meta, od, xla=True).astype(jnp.float32))
        ulp = bf16_ulp(b[act])
        rel = float(np.abs(a[act] - ref).max() / max(np.abs(ref).max(), 1e-30))
        d_ulp = float(np.max(np.abs(a[act] - b[act]) / ulp))
        e_k = float(np.max(np.abs(a[act] - ref) / scale))
        e_x = float(np.max(np.abs(b[act] - ref) / scale))
        inactive_ok = bool(np.all(a[ng:] == 0)) if zi else True      # undefined when not zeroed
        bound = max(2.0 * e_x, floor)
        rand[name] = dict(max_ulp_vs_xla=d_ulp, bitwise_vs_xla=bool(np.array_equal(a[act], b[act])),
                          rel_err_vs_np=rel, norm_err_kernel=e_k, norm_err_xla=e_x, bound=bound,
                          bound_ratio=float(e_k / bound),
                          ok=bool(e_k <= bound and rel < 1e-2 and inactive_ok))
    worst = max(v["bound_ratio"] for v in rand.values())
    res["gates"]["random"] = dict(ok=all(v["ok"] for v in rand.values()), max_bound_ratio=worst,
                                  kernel_bug_suspect=bool(worst > BUG_FACTOR), **rand)

    # empty: num_groups == 0
    meta0 = GroupMeta(expert=jnp.asarray(experts, jnp.int32), num_groups=jnp.int32(0))
    z = np.asarray(call(lhs, meta0, jnp.float32))
    zc = z if zi else z[:1]                  # zero_inactive=False: only the forced step's group 0 is defined
    res["gates"]["empty"] = dict(ok=bool(np.all(zc == 0)), nonzero=int(np.sum(zc != 0)),
                                 checked="all groups" if zi else "group 0 (forced step)")
    res["ok"] = all(g["ok"] for g in res["gates"].values())
    return res


def real_bytes_gate(path: str, *, experts: list[int], tk_up: int, mf: int, interpret: bool, m: int = 64) -> dict:
    """Layer-1 routed experts from a local safetensors shard: repack_device + identity kernel == dequant_np of the
    checkpoint bytes, for every chip slice (up: N-split, tk_up; down: K-split, tk_down = min(tk_up, I/mf))."""
    jax, jnp = _jax()
    from safetensors import safe_open

    from ergo_tpu.kernels.mxfp4.format import check_scale_range, dequant_np, repack_device, repack_np
    from ergo_tpu.kernels.mxfp4.kernel import mxfp4_group_matmul
    from ergo_tpu.kernels.mxfp4.panels import GroupMeta

    out = dict(path=path, experts=experts, ok=True, parts={})
    with safe_open(path, framework="numpy") as f:
        def take(name):
            sl = f.get_slice(name)
            return np.stack([np.asarray(sl[e]) for e in experts]).view(np.uint8)
        tensors = {p: (take(f"layers.1.feed_forward.{p}_proj"), take(f"layers.1.feed_forward.{p}_proj_scale"))
                   for p in ("up", "down")}
    rng = np.random.default_rng(0)
    for proj, (w, s) in tensors.items():
        e, n, k2 = w.shape
        k = 2 * k2
        lo, hi = check_scale_range(s)
        ref = np.empty((e, n, k), np.float32)                       # field-wise reference [E, N, K]
        ref[:, :, 0::2] = E2M1[w & 15]
        ref[:, :, 1::2] = E2M1[w >> 4]
        ref = (ref * np.repeat(np.exp2(s.astype(np.float32) - 127), 32, axis=2)).transpose(0, 2, 1)
        if proj == "up":     # N-split: chip f gets rows (N) [f*I_f, (f+1)*I_f), all K, tk_up
            i_f, tk = n // mf, tk_up
            slices = [(w[:, f * i_f:(f + 1) * i_f], s[:, f * i_f:(f + 1) * i_f], ref[:, :, f * i_f:(f + 1) * i_f])
                      for f in range(mf)]
        else:                # K-split: chip f gets K byte columns [f*I_f/2, ...), tk_down
            i_f = k // mf
            tk = min(tk_up, i_f)
            slices = [(w[:, :, f * i_f // 2:(f + 1) * i_f // 2], s[:, :, f * i_f // 32:(f + 1) * i_f // 32],
                       ref[:, f * i_f:(f + 1) * i_f]) for f in range(mf)]
        ok = True
        for f, (ws, ss, rs) in enumerate(slices):
            d_np, s_np = repack_np(ws, ss, tk=tk)
            d_dev, s_dev = repack_device(jnp.asarray(ws), jnp.asarray(ss), tk=tk)
            same = np.array_equal(np.asarray(d_dev), d_np) and np.array_equal(np.asarray(s_dev), s_np)
            deq_ok = np.array_equal(dequant_np(d_np, s_np, tk=tk), rs)
            kk, nn = rs.shape[1], rs.shape[2]
            tn = 512 if nn % 512 == 0 else 128
            rows = rng.choice(kk, min(m, kk), replace=False)
            mm = (rows.size + 7) // 8 * 8
            onehot = np.zeros((e, mm, kk), np.float32)
            onehot[:, np.arange(rows.size), rows] = 1
            meta = GroupMeta(expert=jnp.arange(e, dtype=jnp.int32), num_groups=jnp.int32(e))
            o = mxfp4_group_matmul(jnp.asarray(onehot, jnp.bfloat16), d_dev, s_dev, meta, m=mm, tk=tk, tn=tn,
                                   out_dtype=jnp.bfloat16, interpret=interpret)
            o = np.asarray(o.astype(jnp.float32))
            kern_ok = all(np.array_equal(o[g, :rows.size], rs[g][rows]) for g in range(e))
            ok &= bool(same and deq_ok and kern_ok)
            out["parts"][f"{proj}_f{f}"] = dict(repack_device_eq_np=bool(same), dequant_eq_ref=bool(deq_ok),
                                                kernel_identity=bool(kern_ok), tk=tk, scale_range=[lo, hi])
        out["ok"] &= ok
    return out


def parse_shard(text: str | None) -> tuple[int, int] | None:
    """'K/N' -> (K, N) with 0 <= K < N."""
    if not text:
        return None
    try:
        k, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise SystemExit(f"--shard wants K/N, got {text!r}")
    if not (n >= 1 and 0 <= k < n):
        raise SystemExit(f"--shard {text}: need 0 <= K < N")
    return k, n


def work_items(cfgs: list[dict], variants) -> list[tuple[int, int, dict, bool]]:
    """(item index, config index, config, zero_inactive) in the unsharded report order."""
    out = []
    for i, c in enumerate(cfgs):
        for zi in variants:
            out.append((len(out), i, c, zi))
    return out


def merge_reports(reports: list[dict]) -> dict:
    """One report from a complete shard set (every K of one N, every item exactly once, same total)."""
    problems = []
    shards = [r.get("shard") for r in reports]
    if any(s is None for s in shards):
        problems.append("a report has no shard info (not produced with --shard)")
        shards = [s for s in shards if s]
    ns = {s["n"] for s in shards}
    totals = {s["total_items"] for s in shards}
    ks = sorted(s["k"] for s in shards)
    if len(ns) != 1 or len(totals) != 1:
        problems.append(f"mixed shard sets: n={sorted(ns)} total_items={sorted(totals)}")
    elif ks != list(range(next(iter(ns)))):
        problems.append(f"shards K={ks} != 0..{next(iter(ns)) - 1}")
    configs = sorted((c for r in reports for c in r.get("configs", [])), key=lambda c: c.get("index", -1))
    idx = [c.get("index") for c in configs]
    total = next(iter(totals)) if len(totals) == 1 else None
    if total is not None and idx != list(range(total)):
        dup = sorted({i for i in idx if idx.count(i) > 1})
        problems.append(f"items: {len(idx)} of {total} (duplicates {dup[:10]}, missing "
                        f"{sorted(set(range(total)) - set(idx))[:10]})")
    meta = {k: sorted({str(r.get(k)) for r in reports}) for k in ("platform", "jax", "interpret")}
    if len(meta["platform"]) > 1 or len(meta["interpret"]) > 1:
        problems.append(f"shards ran on different platforms / modes: {meta}")
    rb = [r["real_bytes"] for r in reports if "real_bytes" in r]
    failed = [c["index"] for c in configs if not c.get("ok")]
    suspects = [c["index"] for c in configs if c.get("gates", {}).get("random", {}).get("kernel_bug_suspect")]
    ok = not problems and not failed and all(x["ok"] for x in rb)
    out = dict(gate="mxfp4", merged_from=len(reports), shard_n=next(iter(ns)) if len(ns) == 1 else None,
               platform=meta["platform"][0] if len(meta["platform"]) == 1 else meta["platform"],
               interpret=reports[0].get("interpret") if reports else None, jax=meta["jax"],
               zero_inactive=reports[0].get("zero_inactive") if reports else None, configs=configs,
               passed=sum(1 for c in configs if c.get("ok")), total_items=total, failed_items=failed,
               kernel_bug_suspects=suspects, problems=problems,
               seconds_per_shard=[r.get("seconds") for r in reports], ok=bool(ok))
    if rb:
        out["real_bytes"] = rb
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="CPU interpret mode, tiny shapes")
    ap.add_argument("--all-m", action="store_true", help="also prefill pm 64/128 configs")
    ap.add_argument("--e-loc", type=int, default=None, help="experts in the container (default 32; smoke 4)")
    ap.add_argument("--real-shard", default=None, help="local safetensors file holding layers.1.feed_forward.*")
    ap.add_argument("--experts", default="0,137,200")
    ap.add_argument("--tk-up", type=int, default=1024)
    ap.add_argument("--mf", type=int, default=4, help="feature-axis size used to slice the real bytes")
    ap.add_argument("--max-configs", type=int, default=0)
    ap.add_argument("--zero-inactive", choices=("both", "true", "false"), default="both",
                    help="kernel variant(s) to gate; false is the production one (moe.py)")
    ap.add_argument("--shard", default=None, help="K/N: run only work items i with i %% N == K (MX1)")
    ap.add_argument("--merge", nargs="+", default=None, metavar="SHARD_JSON",
                    help="merge a complete set of --shard reports into --out (no gate runs)")
    ap.add_argument("--out", default=None, help="write the JSON result here")
    args = ap.parse_args(argv)
    if args.merge:
        rep = merge_reports([json.loads(Path(f).read_text(encoding="utf-8")) for f in args.merge])
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"gate_mxfp4 merge: {'PASS' if rep['ok'] else 'FAIL'} {rep['passed']}/{rep['total_items']} items "
              f"from {rep['merged_from']} shards; failed {rep['failed_items'][:10]}; "
              f"kernel-bug suspects {rep['kernel_bug_suspects'][:10]}; problems {rep['problems']}")
        return 0 if rep["ok"] else 1
    shard = parse_shard(args.shard)
    if args.cpu_smoke:
        import os
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    jax, _ = _jax()
    interpret = args.cpu_smoke or jax.default_backend() != "tpu"
    e_loc = args.e_loc or (4 if args.cpu_smoke else 32)
    t0 = time.time()
    report = dict(gate="mxfp4", platform=jax.default_backend(), interpret=interpret, jax=jax.__version__,
                  devices=str(jax.devices()[0]), configs=[], ok=True)
    containers: dict = {}
    cfgs = candidate_configs(args.cpu_smoke, args.all_m)
    if args.max_configs:
        cfgs = cfgs[:args.max_configs]
    variants = {"both": (False, True), "true": (True,), "false": (False,)}[args.zero_inactive]
    report["zero_inactive"] = list(variants)
    items = work_items(cfgs, variants)
    mine = [it for it in items if shard is None or it[0] % shard[1] == shard[0]]
    if shard is not None:
        report["shard"] = dict(k=shard[0], n=shard[1], total_items=len(items), items=[it[0] for it in mine])
    for j, i, c, zi in mine:
        r = gate_config(c, e_loc=e_loc, interpret=interpret, seed=i, containers=containers, zero_inactive=zi)
        r["index"] = j
        report["configs"].append(r)
        report["ok"] &= r["ok"]
        cv = r["gates"]["identity"]["coverage"]
        print(f"{'PASS' if r['ok'] else 'FAIL'} #{j} m={c['m']} K={c['k']} N={c['n']} tk={c['tk']} tn={c['tn']} "
              f"{c['grid_order']} shared={c['shared_lhs']} zero_inactive={zi} "
              f"vmem~{r['vmem_estimate'] / 2**20:.2f}MiB ulp={r['gates']['random']['f32']['max_ulp_vs_xla']:.2f} "
              f"bound_ratio={r['gates']['random']['max_bound_ratio']:.3g} "
              f"identity rows {cv['covered_piece_wordrow_half']}/{cv['expected']} in {cv['calls']} calls",
              flush=True)
    if args.real_shard:
        rb = real_bytes_gate(args.real_shard, experts=[int(x) for x in args.experts.split(",")], tk_up=args.tk_up,
                             mf=args.mf, interpret=interpret)
        report["real_bytes"] = rb
        report["ok"] &= rb["ok"]
        print(f"{'PASS' if rb['ok'] else 'FAIL'} real bytes {args.real_shard}", flush=True)
    report["seconds"] = round(time.time() - t0, 2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"gate_mxfp4: {'PASS' if report['ok'] else 'FAIL'} ({len(report['configs'])} configs"
          f"{'' if shard is None else f' = shard {shard[0]}/{shard[1]} of {len(items)}'}, "
          f"{report['seconds']} s, platform {report['platform']}, interpret {interpret})")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
