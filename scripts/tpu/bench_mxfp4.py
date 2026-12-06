"""MXFP4 kernel tile sweep + microbench (DESIGN §9.2 L1). Owner: group C.

For every candidate (shape, tk, tn, grid order, m) on one chip with E_loc = 32 experts: µs per `mxfp4_group_matmul`
call (median of --reps after --warmup, block_until_ready), the VMEM estimate, and optionally the XLA fallback for
comparison. Shapes: (8,4) up K 8192 x N 1024 / down K 1024 x N 8192; (4,8) up N 512 / down K 512; (32,1) up N 4096 /
down K 4096. Groups: decode m 8 (b=1: 8 slots) and 16 (b=16: 32 slots); prefill pm 32/64/128 (panel capacity of a
2048-route chunk = 95 for pm 32, all active by default, --active-frac to thin out).
Megacore check: --profile DIR captures a jax.profiler trace of each config's timed loop; open it in xprof and confirm
both TensorCores run the kernel (the parallel N axis must have an even extent >= 2; flagged per config as
`parallel_extent`).

One-line commands:
  python scripts/tpu/bench_mxfp4.py --cpu-smoke                     # CPU interpret, tiny shapes (not a perf number)
  python scripts/tpu/bench_mxfp4.py --out results/$(date +%F)-L1/bench_mxfp4.json [--xla] [--profile DIR]
Numbers are [M] on the platform recorded in the JSON (CPU interpret numbers are not performance numbers).

Tile choice (`selection` in the JSON, `select_tiles`): tk is the container packing tile, one value for every m, with
tk_down = min(tk, I_f); the sweep therefore picks ONE tk per mesh (weighted sum of up + down us over every m,
`--m-weights`), then the best (tn, grid order) per key at that tk. `selection[<mesh>].tiles` is a TILES dict
("m,K,N" -> [tk, tn, grid_order]) valid together with `mxfp4_pack_tk`; per-(shape, m) winners with different tk are not
reported because they cannot be configured.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SHAPES = {   # name: (K_loc, N_loc, tk candidates)
    "up_8x4": (8192, 1024, (1024, 2048)),
    "down_8x4": (1024, 8192, (512, 1024)),
    "up_4x8": (8192, 512, (1024,)),
    "down_4x8": (512, 8192, (512,)),
    "up_32x1": (8192, 4096, (1024, 2048)),
    "down_32x1": (4096, 8192, (1024, 2048)),
}
SMOKE_SHAPES = {"up_tiny": (512, 256, (512,)), "down_tiny": (128, 512, (128,))}


def g_cap_for(m: int) -> int:
    return {8: 8, 16: 32}.get(m, 95)


def candidates(args) -> list[dict]:
    shapes = SMOKE_SHAPES if args.cpu_smoke else SHAPES
    ms = (8, 32) if args.cpu_smoke else tuple(int(x) for x in args.m.split(","))
    tns = (128,) if args.cpu_smoke else tuple(int(x) for x in args.tn.split(","))
    out = []
    for name, (k, n, tks) in shapes.items():
        if args.shapes and name not in args.shapes.split(","):
            continue
        for tk in tks:
            for tn in tns:
                if n % tn:
                    continue
                for go in ("n_first", "group_first"):
                    for m in ms:
                        out.append(dict(shape=name, k=k, n=n, tk=tk, tn=tn, grid_order=go, m=m,
                                        shared_lhs=name.startswith("up") and m <= 16))
    return out


def bench_one(c: dict, *, e_loc: int, reps: int, warmup: int, interpret: bool, active_frac: float, xla: bool,
              profile: str | None, zero_inactive: bool = False) -> dict:
    """`zero_inactive=False` (default) is the production pallas_call (moe.py): no aliased G_cap x m x N zero buffer /
    memset; True times the zeroed variant (adds the memset to every call)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from ergo_tpu.kernels.mxfp4.configs import check_tiles, vmem_estimate
    from ergo_tpu.kernels.mxfp4.kernel import mxfp4_group_matmul
    from ergo_tpu.kernels.mxfp4.panels import GroupMeta
    from ergo_tpu.kernels.mxfp4.xla import mxfp4_group_matmul_xla

    k, n, tk, tn, m, go, shared = c["k"], c["n"], c["tk"], c["tn"], c["m"], c["grid_order"], c["shared_lhs"]
    up = c["shape"].startswith("up")
    out_dtype = jnp.bfloat16 if up else jnp.float32
    g_cap = g_cap_for(m)
    ng = max(1, int(round(g_cap * active_frac)))
    key = jax.random.key(0)
    k1, k2, k3 = jax.random.split(key, 3)
    data = jax.random.bits(k1, (e_loc, k // 8, n), jnp.uint32).view(jnp.int32)
    sb = jax.random.randint(k2, (e_loc, k // tk, tk // 128, n, 4), 99, 127, jnp.int32)
    scale = sb[..., 0] | (sb[..., 1] << 8) | (sb[..., 2] << 16) | (sb[..., 3] << 24)
    lhs = jax.random.normal(k3, (m, k) if shared else (g_cap, m, k), jnp.float32).astype(jnp.bfloat16)
    expert = jnp.asarray(np.random.default_rng(0).permutation(e_loc)[:g_cap] % e_loc, jnp.int32)
    if g_cap > e_loc:
        expert = jnp.arange(g_cap, dtype=jnp.int32) % e_loc
    meta = GroupMeta(expert=expert, num_groups=jnp.int32(ng))
    try:
        check_tiles(m, k, n, tk, tn, go, out_bytes=jnp.dtype(out_dtype).itemsize)
        rule = "production"
    except ValueError as err:
        rule = f"untested: {err}"
    res = dict(c, zero_inactive=bool(zero_inactive), g_cap=g_cap, active_groups=ng, vmem_estimate=vmem_estimate(m, tk, tn, jnp.dtype(out_dtype).itemsize),
               parallel_extent=(n // tn), tile_rule=rule, weights_per_call=ng * k * n)

    def timed(fn, label):
        f = jax.jit(fn)
        try:
            for _ in range(warmup):
                jax.block_until_ready(f(lhs, data, scale, meta))
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                jax.block_until_ready(f(lhs, data, scale, meta))
                ts.append((time.perf_counter() - t0) * 1e6)
            if profile:
                d = Path(profile) / f"{c['shape']}_m{m}_tk{tk}_tn{tn}_{go}_zi{int(zero_inactive)}_{label}"
                with jax.profiler.trace(str(d)):
                    for _ in range(min(reps, 10)):
                        jax.block_until_ready(f(lhs, data, scale, meta))
            med = statistics.median(ts)
            return dict(us_median=round(med, 2), us_min=round(min(ts), 2),
                        us_per_m_weights=round(med / (ng * k * n / 1e6), 3))
        except Exception as err:  # noqa: BLE001 - record Mosaic/VMEM failures per config and continue the sweep
            return dict(error=f"{type(err).__name__}: {str(err)[:300]}")

    res["pallas"] = timed(lambda x, d, s, mt: mxfp4_group_matmul(
        x, d, s, mt, m=m, tk=tk, tn=tn, out_dtype=out_dtype, shared_lhs=shared, grid_order=go,
        interpret=interpret, zero_inactive=zero_inactive), "pallas")
    if xla:
        res["xla"] = timed(lambda x, d, s, mt: mxfp4_group_matmul_xla(
            x, d, s, mt, tk=tk, out_dtype=out_dtype, shared_lhs=shared), "xla")
    return res


def parse_m_weights(text: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for item in (text or "").split(","):
        if item.strip():
            m, w = item.split(":")
            out[int(m)] = float(w)
    return out


def _pair_of(shape: str) -> tuple[str, str]:
    """'up_8x4' -> ('8x4', 'up')."""
    proj, _, mesh = shape.partition("_")
    return mesh, proj


def select_tiles(results: list[dict], *, m_weights: dict[int, float] | None = None) -> dict:
    """Joint tile choice (review fix): tk is ONE packing knob per container (`KernelConfig.mxfp4_pack_tk`; tk_up = tk,
    tk_down = min(tk, I_f) = min(tk, K_down)), so it cannot be picked per (shape, m). Per mesh pair (up_X, down_X) and
    per candidate packing tk: for every measured m, the fastest production up config with tk_up and down config with
    tk_down (any tn / grid order); a tk is feasible only if every (m, up/down) key has one. Score = sum over m of
    weight(m) * (up us + down us). The best feasible tk wins and its per-key (tn, grid_order) form a TILES table that
    `configs.gated_tile` accepts with that container tk.

    Returns {pair: {"mxfp4_pack_tk", "tk_up", "tk_down", "score_us", "candidates": {tk: score | reason},
    "tiles": {"m,K,N": [tk, tn, grid_order]}, "us": {"m,K,N": us}}} (pairs with no feasible tk: {"error": ...})."""
    m_weights = m_weights or {}
    ok = [r for r in results          # the tile table is chosen from the production variant only
          if "us_median" in r.get("pallas", {}) and r.get("tile_rule") == "production" and not r.get("zero_inactive")]
    pairs: dict[str, dict[str, list[dict]]] = {}
    for r in results:
        mesh, proj = _pair_of(r["shape"])
        pairs.setdefault(mesh, {"up": [], "down": [], "all": []})["all"].append(r)
    for r in ok:
        mesh, proj = _pair_of(r["shape"])
        pairs[mesh][proj].append(r)
    out: dict = {}
    for mesh, d in sorted(pairs.items()):
        ms = sorted({r["m"] for r in d["all"]})
        ups = {r["tk"] for r in d["all"] if _pair_of(r["shape"])[1] == "up"}
        k_down = next((r["k"] for r in d["all"] if _pair_of(r["shape"])[1] == "down"), None)
        cands: dict = {}
        best = None
        for tk in sorted(ups):
            tk_down = min(tk, k_down) if k_down else None
            tiles, us, missing, score = {}, {}, [], 0.0
            for m in ms:
                for proj, tkp in (("up", tk), ("down", tk_down)):
                    if tkp is None:
                        continue
                    rows = [r for r in d[proj] if r["m"] == m and r["tk"] == tkp]
                    if not rows:
                        missing.append(f"{proj} m={m} tk={tkp}")
                        continue
                    r = min(rows, key=lambda x: x["pallas"]["us_median"])
                    key = f"{m},{r['k']},{r['n']}"
                    tiles[key] = [tkp, r["tn"], r["grid_order"]]
                    us[key] = r["pallas"]["us_median"]
                    score += float(m_weights.get(m, 1.0)) * r["pallas"]["us_median"]
            if missing:
                cands[tk] = "infeasible: no production measurement for " + ", ".join(missing)
                continue
            cands[tk] = round(score, 2)
            if best is None or score < best[0]:
                best = (score, tk, tk_down, tiles, us)
        if best is None:
            out[mesh] = {"error": "no packing tk has a production measurement for every (m, up/down) key",
                         "candidates": cands}
            continue
        score, tk, tk_down, tiles, us = best
        out[mesh] = {"mxfp4_pack_tk": tk, "tk_up": tk, "tk_down": tk_down, "score_us": round(score, 2),
                     "m_weights": {m: float(m_weights.get(m, 1.0)) for m in ms}, "candidates": cands,
                     "tiles": tiles, "us": us}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--shapes", default="", help="comma list of shape names (default all)")
    ap.add_argument("--m", default="8,16,32,64,128")
    ap.add_argument("--tn", default="512,1024")
    ap.add_argument("--e-loc", type=int, default=None)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--active-frac", type=float, default=1.0)
    ap.add_argument("--xla", action="store_true", help="also time the XLA fallback")
    ap.add_argument("--profile", default=None, help="capture a jax.profiler trace per config under this dir")
    ap.add_argument("--max-configs", type=int, default=0)
    ap.add_argument("--zero-inactive", choices=("false", "true", "both"), default="false",
                    help="kernel variant to time (false = production, moe.py; tiles are picked from false only)")
    ap.add_argument("--m-weights", default="",
                    help="m:weight list for the joint tk choice, e.g. '8:4,16:2,32:1' (expected share of calls; "
                         "default 1 for every m)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        import os
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    interpret = args.cpu_smoke or jax.default_backend() != "tpu"
    e_loc = args.e_loc or (4 if args.cpu_smoke else 32)
    reps = args.reps or (2 if args.cpu_smoke else 50)
    warmup = 1 if args.cpu_smoke else args.warmup
    cands = candidates(args)
    if args.max_configs:
        cands = cands[:args.max_configs]
    report = dict(bench="mxfp4", platform=jax.default_backend(), interpret=interpret, jax=jax.__version__,
                  devices=str(jax.devices()[0]), label="[M]" if not interpret else "cpu-interpret (not perf)",
                  e_loc=e_loc, reps=reps, results=[])
    variants = {"false": (False,), "true": (True,), "both": (False, True)}[args.zero_inactive]
    report["zero_inactive"] = list(variants)
    runs = [(c, zi) for c in cands for zi in variants]
    for c, zi in runs:
        r = bench_one(c, e_loc=e_loc, reps=reps, warmup=warmup, interpret=interpret, active_frac=args.active_frac,
                      xla=args.xla, profile=args.profile, zero_inactive=zi)
        report["results"].append(r)
        p = r["pallas"]
        print(f"{c['shape']:>10} m={c['m']:<3} tk={c['tk']:<4} tn={c['tn']:<4} {c['grid_order']:<11} zi={int(zi)} "
              f"G={r['active_groups']:<3} vmem~{r['vmem_estimate'] / 2**20:5.2f}MiB par={r['parallel_extent']:<2} "
              + (f"{p['us_median']:9.1f} us ({p['us_per_m_weights']} us/Mw)" if "us_median" in p else p["error"]),
              flush=True)
    report["selection"] = select_tiles(report["results"], m_weights=parse_m_weights(args.m_weights))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"bench_mxfp4: {len(report['results'])} configs, platform {report['platform']} {report['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
