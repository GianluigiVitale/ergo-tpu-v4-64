"""PX1 collective latency bench (PLAN §2 PX1; DESIGN §9.2): per-collective latency of the decode collectives on the
32-chip mesh, by in-program slope, plus the one cross-host ppermute that is the P7 kill gate. Owner: group F.

Method (DR#18, DR#20): for every arm and f32 payload one jit(shard_map) program runs a chain of L dependent collectives
(a tiny scale-and-add between them, so XLA can neither fuse nor drop them), for L = 10 and L = 50. Per rep:
slope = (t50 - t10) / 40 = device time of one collective (dispatch, launch and host sync cancel). Reps interleave every
arm in a rotating order (drift hits all arms alike). Two separately compiled copies of the flat arm give the A-vs-A
spread (the noise floor). Each arm's compiled HLO collective census is recorded (a "hier" chain that XLA folded back
into one all-reduce is not a hier measurement: DR#22, PB dead-ends/libtpu-flags-to-change-mxu-order.md).

Arms (per-chip payload x = f32[n], n = bytes/4):
  flat             psum over (EXPERT, FEATURE)                     = layers.psum_chip(x, "flat") (production)
  flat_aa          the same program compiled again (A-vs-A)
  hier             psum over FEATURE then over EXPERT               = layers.psum_chip(x, "hier") (PX1 candidate)
  feature          psum over FEATURE only (intra-host at (8,4); reference)
  expert           psum over EXPERT only (across hosts; reference)
  all_gather       all_gather over all chips of x[:n/C] -> f32[n] (the decode all-gather shape class)
  scatter_combine  psum_scatter over all chips + all_gather over all chips (an all-reduce as RS+AG; candidate)
  ppermute         collective_permute e -> e+1 along EXPERT at 32 KB (cross-host at (8,4)): P7 kill gate
Sizes (bytes per chip, f32): 4K, 32K (C1 [1, H]), 288K (C2 [1, K+1, H]), 512K (C1 b=16), 1M, 4.6M (C2 b=16).

Verdict (PLAN PX1 pass, per launch; the "in 2 launches" half is the operator's): a candidate arm WINS at a size iff
median(flat) - median(arm) >= 5 us AND >= 2 x A-vs-A spread AND its HLO census is as intended; reported at every size,
`wins_at_gate_sizes` looks at 32K and 288K. P7 (DP6): ppermute median <= 25 us -> `p7_alive`.

Weight-free. Pod: `ergo launch --mode gate:ici_bench --allow-dirty --run-id px1-<utc>` (gate spec keys: sizes, chains,
reps, warmup, arms, ppermute_bytes); flag arms: add `--runtime-json '{"libtpu_init_args":["<flag>=true"]}'`.
One host / CPU:  python scripts/tpu/ici_bench.py [--mesh 8,4] [--sizes 4096,32768] [--reps 5] [--out result.json]
Result: kind "measurement", ok iff every arm ran and flat's census is one all-reduce per link; sealed with
gates.finish (contract sha, n_compared = (arm, size) rows with a slope vs n_expected planned: a missing arm is
INVALID; followers adopt rank 0's verdict). An arm survives only if it compiled + warmed up on every rank (collective
agreement). Numbers are [M] on the recorded platform; CPU numbers mean nothing.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = False

KB = 1024
DEFAULT_SIZES = (4 * KB, 32 * KB, 288 * KB, 512 * KB, 1024 * KB, 4608 * KB)
DEFAULT_CHAINS = (10, 50)
ARMS = ("flat", "flat_aa", "hier", "feature", "expert", "all_gather", "scatter_combine")
CANDIDATES = ("hier", "scatter_combine")          # compute the same all-chip sum as flat: may replace it
REDUCING = ("flat", "flat_aa", "hier", "scatter_combine")   # every chip ends with the same all-chip sum
GATE_SIZES = (32 * KB, 288 * KB)                  # PLAN PX1 pass sizes
WIN_MARGIN_US = 5.0
WIN_SPREAD_FACTOR = 2.0
PPERMUTE_BYTES = 32 * KB
P7_KILL_US = 25.0                                 # DP6: no winner and ppermute <= 25 us -> P7 go/no-go
DEFAULT_REPS = 20
DEFAULT_WARMUP = 3
SPEC_KEYS = ("sizes", "chains", "reps", "warmup", "arms", "ppermute_bytes")

_HLO_OPS = {"all-reduce": r"all-reduce(?:-start)?", "all-gather": r"all-gather(?:-start)?",
            "reduce-scatter": r"reduce-scatter", "collective-permute": r"collective-permute(?:-start)?"}


# ----------------------------------------------------------------------------------------------------------- programs
def collective(arm: str, x, *, me: int, mf: int):
    """One collective of `arm` on the per-chip block x f32[n] -> f32[n] (inside shard_map over (EXPERT, FEATURE))."""
    from jax import lax

    from ergo_tpu.config import CHIP, EXPERT, FEATURE
    from ergo_tpu.model.layers import psum_chip
    c = me * mf
    if arm in ("flat", "flat_aa"):
        return psum_chip(x, "flat")
    if arm == "hier":
        return psum_chip(x, "hier")
    if arm == "feature":
        return lax.psum(x, FEATURE)
    if arm == "expert":
        return lax.psum(x, EXPERT)
    if arm == "all_gather":
        return lax.all_gather(x[: x.shape[0] // c], CHIP, axis=0, tiled=True)
    if arm == "scatter_combine":
        return lax.all_gather(lax.psum_scatter(x, CHIP, scatter_dimension=0, tiled=True), CHIP, axis=0, tiled=True)
    if arm == "ppermute":
        return lax.ppermute(x, EXPERT, perm=[(e, (e + 1) % me) for e in range(me)])
    raise ValueError(f"unknown arm {arm!r}; known {ARMS + ('ppermute',)}")


def participants(arm: str, me: int, mf: int) -> int:
    return {"feature": mf, "expert": me, "all_gather": 1, "ppermute": 1}.get(arm, me * mf)


def build(mesh, arm: str, chain: int):
    """jit(shard_map) of `chain` dependent collectives: x_{k+1} = s * coll(x_k) + x_{k-1} / 4, s = 1 / (2 * fan-in)
    (bounded values; the add makes every link depend on the previous one)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from ergo_tpu.config import CHIP
    me, mf = int(mesh.shape["expert"]), int(mesh.shape["feature"])
    s = 0.5 / participants(arm, me, mf)

    def body(x):
        prev = x
        for _ in range(chain):
            y = collective(arm, x, me=me, mf=mf)
            x, prev = y * jnp.float32(s) + prev * jnp.float32(0.25), x
        return x

    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=P(CHIP), out_specs=P(CHIP), check_vma=False))


def single(mesh, arm: str):
    """jit(shard_map) of ONE collective (no chain): its output blocks are the per-chip copies of the result."""
    import jax
    from jax.sharding import PartitionSpec as P

    from ergo_tpu.config import CHIP
    me, mf = int(mesh.shape["expert"]), int(mesh.shape["feature"])
    return jax.jit(jax.shard_map(lambda x: collective(arm, x, me=me, mf=mf), mesh=mesh, in_specs=P(CHIP),
                                 out_specs=P(CHIP), check_vma=False))


def hlo_census(text: str) -> dict[str, int]:
    """Collective ops in compiled HLO text (sync op or async -start; `-done` halves are not counted)."""
    return {k: len(re.findall(r"\s" + pat + r"\(", text)) for k, pat in _HLO_OPS.items()}


def check_census(arm: str, cen: dict, chain: int, flat_cen: dict | None) -> tuple[bool, str]:
    """flat/flat_aa/feature/expert: exactly `chain` all-reduces; hier: 2x the flat count (not folded back into one
    all-reduce); ppermute: `chain` collective-permutes; all_gather / scatter_combine: census reported only (XLA may
    lower them to other collectives per backend)."""
    ar = cen.get("all-reduce", 0)
    if arm in ("flat", "flat_aa", "feature", "expert"):
        return ar == chain, f"all-reduce {ar} (want {chain})"
    if arm == "hier":
        want = 2 * (flat_cen or {}).get("all-reduce", chain)
        return ar == want, f"all-reduce {ar} (want {want} = 2 x flat)"
    if arm == "ppermute":
        cp = cen.get("collective-permute", 0)
        return cp == chain, f"collective-permute {cp} (want {chain})"
    return True, "report only"


# ----------------------------------------------------------------------------------------------------------- timing
def _pct(xs: list[float], q: float) -> float:
    import numpy as np
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def _time_call(f, x) -> float:
    t = time.perf_counter()
    f(x).block_until_ready()
    return time.perf_counter() - t


def summarize(samples_us: list[float]) -> dict:
    """median / p10 / p90 of per-rep slopes, and the half spread |median(even reps) - median(odd reps)|."""
    import numpy as np
    s = list(samples_us)
    half = (abs(float(np.median(s[0::2])) - float(np.median(s[1::2]))) if len(s) >= 2 else None)
    return {"median_us": float(np.median(s)), "p10_us": _pct(s, 10), "p90_us": _pct(s, 90),
            "min_us": float(min(s)), "max_us": float(max(s)), "half_spread_us": half, "n": len(s)}


def make_input(mesh, n: int, seed: int = 0):
    import jax
    import numpy as np
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from ergo_tpu.config import CHIP
    c = mesh.devices.size

    def cb(idx):
        start = idx[0].start or 0
        return np.random.default_rng(seed + start // n).standard_normal(n).astype(np.float32)
    return jax.make_array_from_callback((c * n,), NamedSharding(mesh, P(CHIP)), cb)


def replicas_equal_local(y) -> bool:
    """Every addressable chip block of y bitwise equal (all-chip reductions leave one value everywhere)."""
    import numpy as np
    blocks = [np.asarray(s.data).view(np.uint32) for s in y.addressable_shards]
    return all(np.array_equal(b, blocks[0]) for b in blocks)


def cross_host_pairs(mesh) -> dict:
    """ppermute e -> e+1 along EXPERT: how many (src, dst) chip pairs cross a process boundary."""
    grid = mesh.devices
    me, mf = grid.shape
    tot = cross = 0
    for e in range(me):
        for f in range(mf):
            a, b = grid[e, f], grid[(e + 1) % me, f]
            tot += 1
            cross += int(getattr(a, "process_index", 0) != getattr(b, "process_index", 0))
    return {"pairs": tot, "cross_process_pairs": cross, "all_cross_host": tot > 0 and cross == tot}


_AGREE: dict = {}


def all_ranks_ok(mesh, ok: bool) -> bool:
    """Collective agreement (review M3): psum over all chips of each process's failure flag. An arm survives only if
    it compiled and warmed up on EVERY rank, so all ranks keep running the same collective sequence (a failure on
    one host used to drop the arm there only -> diverging SPMD streams -> hang). A failure INSIDE a collective that
    other ranks already entered still hangs until the abort / timeout: that is the worker's abort path."""
    import jax
    import numpy as np
    from jax import lax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from ergo_tpu.config import CHIP
    c = int(mesh.devices.size)
    f = _AGREE.get(id(mesh))
    if f is None or f[0] is not mesh:
        fn = jax.jit(jax.shard_map(lambda v: lax.psum(v, CHIP), mesh=mesh, in_specs=P(CHIP), out_specs=P(CHIP),
                                   check_vma=False))
        _AGREE[id(mesh)] = f = (mesh, fn)
    x = jax.make_array_from_callback((c,), NamedSharding(mesh, P(CHIP)),
                                     lambda idx: np.full((1,), 0 if ok else 1, np.int32))
    return int(np.asarray(f[1](x).addressable_shards[0].data)[0]) == 0


def measure(mesh, arms: list[str], n: int, chains: tuple[int, int], reps: int, warmup: int, log=print) -> dict:
    """Compile every (arm, chain), check the census, agree across ranks that the arm is alive, then `reps`
    interleaved rounds (arm order rotated, short / long order alternated per rep, review L3) -> {arm: row}."""
    import numpy as np
    lo, hi = chains
    x = make_input(mesh, n)
    progs: dict[str, dict] = {}
    rows: dict[str, dict] = {}
    flat_cen = None
    for arm in arms:
        row: dict = {"arm": arm, "bytes": n * 4, "chains": [lo, hi]}
        rows[arm] = row
        try:
            fs = {}
            for L in (lo, hi):
                comp = build(mesh, arm, L).lower(x).compile()
                fs[L] = comp
                if L == lo:
                    cen = hlo_census(comp.as_text() or "")
                    row["hlo"] = cen
                    if arm == "flat":
                        flat_cen = cen
                    ok, why = check_census(arm, cen, L, flat_cen)
                    row["hlo_ok"], row["hlo_note"] = bool(ok), why
            progs[arm] = fs
            for _ in range(max(1, warmup)):
                for L in (lo, hi):
                    fs[L](x).block_until_ready()
        except Exception as e:  # noqa: BLE001  (one arm failing must not hide the others)
            row["error"] = repr(e)[:400]
            log(f"[ici_bench] {arm} {n * 4} B: ERROR {row['error']}")
        if not all_ranks_ok(mesh, arm in progs):       # same decision on every rank
            if arm in progs:
                del progs[arm]
                row["error"] = "dropped: compile / warmup failed on another rank"
                log(f"[ici_bench] {arm} {n * 4} B: {row['error']}")
    live = [a for a in arms if a in progs]
    slopes: dict[str, list[float]] = {a: [] for a in live}
    t_lo: dict[str, list[float]] = {a: [] for a in live}
    t_hi: dict[str, list[float]] = {a: [] for a in live}
    for r in range(reps):
        k = r % max(1, len(live))
        for arm in live[k:] + live[:k]:                       # rotating order
            fs = progs[arm]
            if r % 2 == 0:
                a = _time_call(fs[lo], x)
                b = _time_call(fs[hi], x)
            else:
                b = _time_call(fs[hi], x)
                a = _time_call(fs[lo], x)
            t_lo[arm].append(a)
            t_hi[arm].append(b)
            slopes[arm].append((b - a) / (hi - lo) * 1e6)
    for arm in live:
        row = rows[arm]
        row.update(summarize(slopes[arm]))
        row["t_short_ms_median"] = float(np.median(t_lo[arm])) * 1e3
        row["t_long_ms_median"] = float(np.median(t_hi[arm])) * 1e3
        row["overhead_ms_median"] = row["t_short_ms_median"] - lo * row["median_us"] / 1e3
        if arm in REDUCING:
            row["replicas_equal_local"] = replicas_equal_local(single(mesh, arm)(x))
    return rows


def verdict(by_size: dict[int, dict[str, dict]]) -> dict:
    """Per size: A-vs-A spread and every candidate's gain over flat; `wins` per PLAN PX1 bars."""
    out = {"rule": f"gain = median(flat) - median(arm) >= {WIN_MARGIN_US} us AND >= {WIN_SPREAD_FACTOR} x A-vs-A "
                   f"spread AND hlo_ok; gate sizes {list(GATE_SIZES)} bytes", "sizes": {}, "winners": []}
    for size, rows in sorted(by_size.items()):
        fl, aa = rows.get("flat") or {}, rows.get("flat_aa") or {}
        if "median_us" not in fl:
            out["sizes"][str(size)] = {"error": "flat not measured"}
            continue
        spread = abs(fl["median_us"] - aa["median_us"]) if "median_us" in aa else None
        entry: dict = {"flat_median_us": fl["median_us"], "aa_spread_us": spread, "arms": {}}
        for arm in CANDIDATES:
            r = rows.get(arm) or {}
            if "median_us" not in r:
                continue
            gain = fl["median_us"] - r["median_us"]
            win = (spread is not None and gain >= WIN_MARGIN_US and gain >= WIN_SPREAD_FACTOR * spread
                   and r.get("hlo_ok", False) and r.get("replicas_equal_local", True))
            entry["arms"][arm] = {"median_us": r["median_us"], "gain_us": gain, "wins": bool(win)}
            if win:
                out["winners"].append({"arm": arm, "bytes": size, "gain_us": gain})
        out["sizes"][str(size)] = entry
    out["wins_at_gate_sizes"] = sorted({w["arm"] for w in out["winners"] if w["bytes"] in GATE_SIZES})
    return out


# ----------------------------------------------------------------------------------------------------------- gate
def bench_spec(spec: dict | None) -> dict:
    spec = dict(spec or {})
    bad = sorted(set(spec) - set(SPEC_KEYS))
    if bad:
        raise ValueError(f"ici_bench spec: unknown key(s) {bad}; known {list(SPEC_KEYS)}")
    sizes = [int(s) for s in spec.get("sizes") or DEFAULT_SIZES]
    chains = tuple(int(c) for c in spec.get("chains") or DEFAULT_CHAINS)
    if len(chains) != 2 or not 1 <= chains[0] < chains[1]:
        raise ValueError(f"ici_bench chains {chains}: want two lengths, short < long")
    arms = list(spec.get("arms") or ARMS)
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"ici_bench arm {a!r}; known {list(ARMS)}")
    if "flat" not in arms:
        arms.insert(0, "flat")                # the reference of every verdict
    arms = ["flat"] + [a for a in arms if a != "flat"]
    pp = spec.get("ppermute_bytes", PPERMUTE_BYTES)
    return {"sizes": sizes, "chains": chains, "arms": arms, "reps": int(spec.get("reps", DEFAULT_REPS)),
            "warmup": int(spec.get("warmup", DEFAULT_WARMUP)), "ppermute_bytes": None if pp is None else int(pp)}


def preflight(run: dict) -> None:
    """worker.gate_preflight: a bad spec stops the run before distributed init."""
    bench_spec((run or {}).get("gate"))


def _env(ctx: dict | None) -> dict:
    import jax
    cfg = (ctx or {}).get("cfg")
    rt = getattr(cfg, "runtime", None)
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return {"platform": jax.devices()[0].platform, "device_kind": getattr(jax.devices()[0], "device_kind", None),
            "jax": jax.__version__, "hostname": platform.node(), "process_index": jax.process_index(),
            "process_count": jax.process_count(), "loadavg": list(load) if load else None,
            "libtpu_init_args": list(getattr(rt, "libtpu_init_args", ()) or ()),
            "xla_flags": list(getattr(rt, "xla_flags", ()) or ()),
            "env_LIBTPU_INIT_ARGS": os.environ.get("LIBTPU_INIT_ARGS"), "env_XLA_FLAGS": os.environ.get("XLA_FLAGS")}


def ici_bench(ctx: dict | None, *, mesh=None, spec: dict | None = None, log=print) -> dict:
    if mesh is None:
        mesh = ctx["mesh"]
    if spec is None:
        spec = ((ctx or {}).get("run") or {}).get("gate")
    sp = bench_spec(spec)
    me, mf = int(mesh.shape["expert"]), int(mesh.shape["feature"])
    c = me * mf
    t0 = time.perf_counter()
    res: dict = {"gate": "ici_bench", "kind": "measurement", "rank": (ctx or {}).get("rank", 0),
                 "mesh": [me, mf], "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sp.items()},
                 "env": _env(ctx), "label": "[M] per-collective device time = in-program slope (t_long - t_short) / "
                 "(L_long - L_short); wall clock per call incl. dispatch is NOT the number", "sizes": {}}
    by_size: dict[int, dict[str, dict]] = {}
    errors = []
    for size in sp["sizes"]:
        n = -(-max(1, size // 4) // c) * c                   # whole blocks for the all-chip scatter / gather
        rows = measure(mesh, sp["arms"], n, sp["chains"], sp["reps"], sp["warmup"], log=log)
        by_size[size] = rows
        res["sizes"][str(size)] = rows
        errors += [f"{a}@{size}: {r['error']}" for a, r in rows.items() if "error" in r]
        fl = rows.get("flat", {})
        log(f"[ici_bench] {size} B: " + ", ".join(f"{a} {r['median_us']:.1f} us" for a, r in rows.items()
                                                    if "median_us" in r)
            + (f" (flat hlo {fl.get('hlo')})" if fl else ""))
    pp = None
    if sp["ppermute_bytes"] and me > 1:
        n = max(1, sp["ppermute_bytes"] // 4)
        pp = measure(mesh, ["ppermute"], n, sp["chains"], sp["reps"], sp["warmup"], log=log)["ppermute"]
        pp.update(cross_host_pairs(mesh))
        if "median_us" in pp:
            pp["p7_kill_threshold_us"] = P7_KILL_US
            pp["p7_alive"] = bool(pp["median_us"] <= P7_KILL_US)
        else:
            errors.append(f"ppermute: {pp.get('error')}")
    res["ppermute"] = pp
    res["verdict"] = verdict(by_size)
    flat_bad = [f"flat@{s}: {r['flat'].get('hlo_note')}" for s, r in by_size.items()
                if "flat" in r and r["flat"].get("hlo_ok") is False]
    res["errors"] = errors + flat_bad
    # fail-closed counts (review M2): every planned (arm, size) row (+ the ppermute) must have produced a slope
    res["n_expected"] = len(sp["arms"]) * len(sp["sizes"]) + (1 if (sp["ppermute_bytes"] and me > 1) else 0)
    res["n_compared"] = sum(1 for rows in by_size.values() for r in rows.values() if "median_us" in r) \
        + (1 if pp and "median_us" in pp else 0)
    res["ok"] = not res["errors"]
    res["wall_s"] = time.perf_counter() - t0
    res["notes"] = ("hier census: XLA may fold psum(psum(x, F), E) into one all-reduce (hlo_ok False, fail closed); "
                    "the model path folds the same way, so a hier P1 needs an optimization barrier between the two "
                    "psums (decode_bench's variant_census checks the compiled decode)")
    from ergo_tpu.runtime import gates
    out = gates.finish(ctx, "ici_bench", res, kind="meas")   # contract sha; followers adopt rank 0's verdict
    out["kind"] = "measurement"
    return out


def run_gate(ctx: dict) -> dict:
    """`ergo launch --mode gate:ici_bench`: every rank runs the same program sequence; each writes its own result."""
    return ici_bench(ctx)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", default=None, help="expert,feature (default: n/4,4 over this process's devices)")
    ap.add_argument("--sizes", default=None, help="payload bytes per chip, comma separated")
    ap.add_argument("--chains", default=None, help="short,long chain lengths (default 10,50)")
    ap.add_argument("--arms", default=None, help=f"comma separated subset of {','.join(ARMS)}")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS)
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    ap.add_argument("--ppermute-bytes", type=int, default=PPERMUTE_BYTES, help="0 = skip the P7 ppermute")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from ergo_tpu.runtime import gates
    shape = tuple(int(x) for x in args.mesh.replace("x", ",").split(",")) if args.mesh else None
    spec = {"reps": args.reps, "warmup": args.warmup, "ppermute_bytes": args.ppermute_bytes or None}
    if args.sizes:
        spec["sizes"] = [int(x) for x in args.sizes.split(",")]
    if args.chains:
        spec["chains"] = [int(x) for x in args.chains.split(",")]
    if args.arms:
        spec["arms"] = args.arms.split(",")
    res = ici_bench(None, mesh=gates.standalone_mesh(shape), spec=spec)
    gates.write_result(args.out, res)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
