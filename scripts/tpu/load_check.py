"""Load only: GB/s per host, manifest, device checksum (DESIGN §9.2 L3). Owner: group E.

Runs `load_weights` (no model compile) on every host of the slice, the same code path as the server, and writes one
JSON report per rank: wall time, bytes read, GB/s, per-phase seconds, plan summary, shm-cache stats, repack memory
admission, device-checksum count, crc32 manifest. Results are [M] on the platform recorded in the JSON.

One-line commands:
  python scripts/tpu/load_check.py --cpu-smoke                                   # CPU, 32 fake devices, A's TINY
  python scripts/tpu/load_check.py --plan-only --out results/$(date +%F)-L3      # real headers -> per-host plan [E]
  python scripts/tpu/load_check.py --run /dev/shm/ergo/run.json --out /dev/shm/ergo/runs/<id>/load   # every host
  ... --layers 2                (num_layers_override: quick bring-up)
  ... --shm-cache /dev/shm/ergo/cache  --golden-manifest results/<date>-L3/load_manifest.rank<r>.json
  python scripts/tpu/load_check.py --plan-only --mesh 4x8                         # bytes/host for a mesh (PX3)
  ... --plan-only --mesh 1x32 --allow-untested-tiles --runtime-json '{"kernels":{"moe_tn":128}}'   # (1,32) only so
  python scripts/tpu/load_check.py --cpu-smoke --sweep '[{"reads_only":true},{"prefetch_groups":1}]'

Gate entry point (PLAN LD0/LD1): `ergo launch --mode gate:load_check --gate-json '{"sweep":[{...}, ...]}'`.
NEEDS_WEIGHTS = False: the worker skips its own load and compile; `run_gate(ctx)` runs one `load_weights` per sweep
entry (keys: the load knobs threads / max_inflight_gb / max_inflight_bytes / prefetch_groups / reads_only / read_procs /
local_checks / check_window / host_threads (audit #6, notes/load-path-handover.md (unpublished)), plus
verify / shm_cache / shm_cache_reserve_gb), on top of run.json `model` (the `ergo launch` load flags), deletes the
weights between configs, puts a barrier between configs (all ranks start each config together), writes
load_report.rank<r>.<i>.json per config and the compact rows into the receipt (`load_sweep`, read by `ergo collect`).
The gate result is a measurement: status PASS iff every config loaded with its checks (a load error raises, and the
worker's error path aborts the slice). Numbers are [M] on the recorded platform.
The source defaults to gs://YOUR_BUCKET/models/Ergo-mxfp4/ (the only allowed bucket prefix; never listed).
Exit code 0 iff the load and every check passed.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GCS_DEFAULT = "gs://YOUR_BUCKET/models/Ergo-mxfp4/"
NEEDS_WEIGHTS = False                      # worker: no model load / compile; the gate does its own loads
SWEEP_MODEL_KEYS = ("verify", "shm_cache", "shm_cache_reserve_gb")   # sweep keys besides the load knobs
SWEEP_ROW_KEYS = ("config", "entry", "wall_s", "gb_per_s", "read_bytes", "read_s", "read_wait_s", "convert_s",
                  "check_s", "device_put_s", "repack_s", "device_checks", "groups_from_cache", "slowest_read_wait_group",
                  "shm_cache", "knobs", "source_stats", "hbm_after_load", "hbm_in_load_max_bytes")


def parse_mesh(s: str) -> tuple[int, int]:
    """'8,4' or '4x8' -> (8, 4) / (4, 8)."""
    parts = s.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"mesh {s!r}: want E,F or ExF")
    return int(parts[0]), int(parts[1])


def _merge_entry(entry: dict, model: dict) -> dict:
    """One sweep entry on top of run.json `model` (JAX-free; unknown keys raise ValueError)."""
    from ergo_tpu.loader.knobs import LOAD_KNOBS
    if not isinstance(entry, dict):
        raise ValueError(f"sweep entry {entry!r} is not an object")
    bad = sorted(set(entry) - set(LOAD_KNOBS) - set(SWEEP_MODEL_KEYS))
    if bad:
        raise ValueError(f"sweep entry has unknown key(s) {bad}; known: {sorted(LOAD_KNOBS) + list(SWEEP_MODEL_KEYS)}")
    m = dict(model or {})
    knobs = dict(m.get("load") or {})
    if "max_inflight_gb" in entry:
        knobs.pop("max_inflight_bytes", None)
    if "max_inflight_bytes" in entry:
        knobs.pop("max_inflight_gb", None)
    knobs.update({k: v for k, v in entry.items() if k in LOAD_KNOBS})
    m["load"] = knobs
    for k in SWEEP_MODEL_KEYS:
        if k in entry:
            m[k] = entry[k]
    if m.get("verify", "standard") not in ("none", "standard", "full"):
        raise ValueError(f"sweep verify {m.get('verify')!r}")
    return m


def sweep_model(entry: dict, model: dict) -> dict:
    """One sweep entry on top of run.json `model` -> the `model` dict for load_call_kwargs (unknown keys raise)."""
    from ergo_tpu.loader.load import load_kwargs
    m = _merge_entry(entry, model)
    load_kwargs(m["load"])              # validate now (before any read)
    check_sweep_entry(entry, model)     # + the cross-knob rules of load_weights
    return m


def check_sweep_entry(entry: dict, model: dict) -> None:
    """JAX-free: unknown keys, types, verify level and the cross-knob rules (loader.knobs) of one merged entry."""
    from ergo_tpu.loader.knobs import knob_problems
    m = _merge_entry(entry, model)
    bad = knob_problems(m["load"])
    if bad:
        raise ValueError(f"sweep entry {json.dumps(entry, sort_keys=True)}: {'; '.join(bad)}")


def check_sweep(run: dict) -> None:
    """Every sweep entry before any load, JAX-free (`ergo launch --mode gate:load_check` incl. --dry-run, and the
    worker preflight): a typo or a bad combination in a LATE entry must not cost the pod time of the earlier ones."""
    m = run.get("model") or {}
    for i, e in enumerate(gate_sweep(run)):
        try:
            check_sweep_entry(e, m)
        except ValueError as exc:
            raise ValueError(f"gate.sweep[{i}]: {exc}") from exc


def gate_sweep(run: dict) -> list[dict]:
    sweep = (run.get("gate") or {}).get("sweep")
    if sweep is None:
        return [{}]
    if not isinstance(sweep, list) or not sweep:
        raise ValueError("gate.sweep must be a non-empty list of knob objects")
    return sweep


def preflight(run: dict) -> None:
    """worker.gate_preflight: a bad sweep stops the run before distributed init."""
    check_sweep(run)
    m = run.get("model") or {}
    for e in gate_sweep(run):
        sweep_model(e, m)


def _delete_tree(tree) -> None:
    import jax
    for leaf in jax.tree_util.tree_leaves(tree):
        try:
            leaf.delete()
        except Exception:  # noqa: BLE001  (already deleted / not an array)
            pass


def run_sweep(cfg, mesh, source, sweep: list[dict], *, model: dict, out_dir: Path, rank: int, barrier=None,
              host_of=None, log=print) -> list[dict]:
    """One load per sweep entry; returns compact rows (SWEEP_ROW_KEYS); full reports -> load_report.rank<r>.<i>.json."""
    import gc

    import jax

    from ergo_tpu.loader.load import load_call_kwargs, load_report_summary, load_weights
    from ergo_tpu.runtime import observe
    rows = []
    kws = [load_call_kwargs(sweep_model(entry, model), out_dir, rank, allow_reads_only=True) for entry in sweep]
    for i, (entry, kw) in enumerate(zip(sweep, kws)):          # every entry validated above, before the first load
        if barrier is not None:
            barrier(f"load_check_{i}")
        rep: dict = {}
        hbm_groups: list[int] = []
        w = load_weights(cfg, mesh, source, **kw, report=rep, host_of=host_of,
                         progress=lambda _row: hbm_groups.append(_hbm_in_use()))
        if w is not None:
            jax.block_until_ready(w)
        row = load_report_summary(rep, hbm=observe.hbm_snapshot())
        # in-load HBM (audit #6 review): max over the group boundaries of max-over-local-chips bytes_in_use. The
        # after-load snapshot cannot show it (peak_bytes_in_use is the lifetime peak of the process, set by earlier
        # configs); a boundary sample is not the true intra-group peak, but it sees the queued device work of the
        # groups a check_window lets a host run ahead.
        row["hbm_in_load_max_bytes"] = max(hbm_groups) if hbm_groups else None
        row.update({"config": i, "entry": dict(entry)})
        _write(out_dir, f"load_report.rank{rank}.{i}.json", row)
        if w is not None:
            _delete_tree(w)
        del w
        gc.collect()
        rows.append({k: row.get(k) for k in SWEEP_ROW_KEYS})
        log(f"[M] rank {rank} config {i} {json.dumps(entry, sort_keys=True)}: {row.get('read_bytes', 0) / 1e9:.3f} GB "
            f"in {row.get('wall_s', 0):.1f} s = {row.get('gb_per_s', 0):.3f} GB/s (read wait "
            f"{row.get('read_wait_s', 0):.1f} s, convert {row.get('convert_s', 0):.1f} s, device_put "
            f"{row.get('device_put_s', 0):.1f} s, repack {row.get('repack_s', 0):.1f} s, check "
            f"{row.get('check_s') or 0:.1f} s)")
    return rows


def _hbm_in_use() -> int:
    """Max bytes_in_use over this host's devices now (0 where the backend reports no memory stats, e.g. CPU)."""
    import jax
    try:
        return max(int((d.memory_stats() or {}).get("bytes_in_use", 0)) for d in jax.local_devices())
    except Exception:  # noqa: BLE001  (observability must never break a load)
        return 0


def run_gate(ctx: dict) -> dict:
    """`--mode gate:load_check`: the sweep of run.json `gate.sweep` (default one config = the launch flags)."""
    from ergo_tpu.runtime.worker import run_paths
    run = ctx["run"]
    out_dir = Path(run_paths(run)["run_dir"])
    barrier = None
    if int(ctx.get("num_processes") or 1) > 1:
        from jax.experimental import multihost_utils

        def barrier(name):
            multihost_utils.sync_global_devices(name)
    rows = run_sweep(ctx["cfg"], ctx["mesh"], ctx["source"], gate_sweep(run), model=run.get("model") or {},
                     out_dir=out_dir, rank=int(ctx["rank"]), barrier=barrier)
    rec = ctx.get("receipt")
    if rec is not None:
        rec.set("load_sweep", rows)
        rec.write()
    return {"gate": "load_check", "kind": "measurement", "status": "PASS", "ok": True, "rank": ctx["rank"],
            "configs": rows, "n_configs": len(rows), "label": "[M] per-rank load; GB/s = read bytes / wall"}


def _cfg_dict(source, path: str | None) -> dict:
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    n = source.size("config.json")
    return json.loads(source.read("config.json", 0, n).decode("utf-8"))


def _write(out: Path | None, name: str, obj: dict) -> None:
    txt = json.dumps(obj, indent=1, default=str)
    if out is None:
        print(txt)
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(txt, encoding="utf-8")
    print(f"wrote {out / name}")


def plan_only(args) -> int:
    """Per-host plans from the real headers without devices. Host h owns mesh positions c in [4h, 4h+4) of the
    BRIEF device order (key (y//2, z, y%2, x): the 4 chips of a host are consecutive)."""
    from ergo_tpu.config import Config
    from ergo_tpu.loader.layout import build_layout
    from ergo_tpu.loader.plan import plan_host, plan_summary
    from ergo_tpu.loader.safetensors_index import read_index
    from ergo_tpu.loader.source import open_byte_source
    from ergo_tpu.loader.verify import check_header
    src = open_byte_source(args.source)
    over = {"mesh_shape": tuple(args.mesh)}
    if args.layers:
        over["num_layers_override"] = args.layers
    over.update(runtime_overrides(args))
    cfg = Config.load(_cfg_dict(src, args.config), **over)
    try:                                      # PX3: the mesh must be a legal production config (or explicitly untested)
        cfg.validate()
    except ValueError as e:
        print(f"[plan-only] mesh {tuple(args.mesh)}: {e}. A mesh outside the production tile rules (e.g. 1x32: "
              f"K/chip = I/32 = 128 < 512, PB kernels-pallas-mosaic/004) needs --allow-untested-tiles plus legal tiles "
              f"via --runtime-json (e.g. '{{\"kernels\": {{\"moe_tn\": 128}}}}'); never in a default command.")
        return 2
    t0 = time.perf_counter()
    infos = read_index(src, cache_dir=args.header_cache)
    check_header(cfg, infos)
    lay = build_layout(cfg)
    me, mf = cfg.me, cfg.mf
    hosts = cfg.chips // 4 if cfg.chips >= 4 else 1
    rep = cfg.hbm_report()
    res = {"label": "[E] plan from real headers", "mesh": list(cfg.runtime.mesh_shape), "tensors": len(infos),
           "header_s": time.perf_counter() - t0, "num_layers": cfg.num_layers,
           "allow_untested_tiles": cfg.runtime.kernels.allow_untested_tiles,
           "tiles": {"tk_up": cfg.tk_up, "tk_down": cfg.tk_down, "moe_tn": cfg.runtime.kernels.moe_tn},
           "hbm_total_bytes": rep["total"], "hbm_headroom_bytes": rep["headroom"], "hosts": []}
    for h in range(hosts):
        chips = {(c // mf, c % mf): c for c in range(4 * h, min(4 * h + 4, me * mf))}
        s = plan_summary(plan_host(cfg, infos, lay, chips, rank=h))
        s.pop("per_file", None)
        res["hosts"].append(s)
        print(f"[E] host {h}: read {s['read_bytes'] / 1e9:.2f} GB (experts {s['expert_bytes'] / 1e9:.2f}, "
              f"amplification {s['amplification']:.3f}), {s['reads']} reads; at 1.2 GB/s/host [M u5]: "
              f"{s['read_bytes'] / 1.2e9:.0f} s [E]")
    per_host = [h["read_bytes"] for h in res["hosts"]]
    res["bytes_per_host"] = per_host
    res["bytes_per_host_max"] = max(per_host)
    res["bytes_per_host_mean"] = sum(per_host) / len(per_host)
    res["bytes_total"] = sum(per_host)
    print(f"[E] mesh {tuple(cfg.runtime.mesh_shape)}: bytes/host max {max(per_host) / 1e9:.2f} GB, mean "
          f"{res['bytes_per_host_mean'] / 1e9:.2f} GB, total {res['bytes_total'] / 1e9:.2f} GB over {len(per_host)} "
          f"hosts; slowest host at 1.2 GB/s [M u5]: {max(per_host) / 1.2e9:.0f} s [E]; HBM/chip "
          f"{rep['total'] / 1e9:.2f} GB (headroom {rep['headroom'] / 1e9:.2f} GB)")
    _write(args.out, "load_plan.json", res)
    return 0


def runtime_overrides(args) -> dict:
    """--runtime-json (a JSON object or a file holding one) + --allow-untested-tiles -> Config.load overrides."""
    over: dict = {}
    rj = getattr(args, "runtime_json", None)
    if rj:
        over = json.loads(rj if rj.lstrip().startswith("{") else Path(rj).read_text(encoding="utf-8"))
    if getattr(args, "allow_untested_tiles", False):
        over["kernels"] = dict(over.get("kernels") or {}, allow_untested_tiles=True)
    return over


def run_load(args) -> int:
    import jax

    from ergo_tpu.config import Config
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import open_byte_source
    from ergo_tpu.loader.verify import device_checksums
    from ergo_tpu.runtime.mesh import build_mesh
    rank = 0
    if args.run or int(os.environ.get("ERGO_NUM_PROCESSES", "1")) > 1:
        from ergo_tpu.runtime import distributed
        run = distributed.load_run(args.run) if args.run else {}
        rank = distributed.initialize(run).rank
    src = open_byte_source(args.source)
    over = {"mesh_shape": tuple(args.mesh)}
    if args.layers:
        over["num_layers_override"] = args.layers
    over.update(runtime_overrides(args))
    cfg = Config.load(_cfg_dict(src, args.config), **over)
    mesh_kw = {}
    if args.cpu_smoke:
        mesh_kw = {"coords_fn": lambda d: (d.id % 2, 2 * (d.id // 16) + (d.id // 2) % 2, (d.id // 4) % 4),
                   "host_fn": lambda d: d.id // 4}
    mesh = build_mesh(cfg, **mesh_kw)
    rep: dict = {}
    t0 = time.perf_counter()
    w = load_weights(cfg, mesh, src, verify=args.verify, shm_cache=args.shm_cache, threads=args.threads,
                     max_inflight_bytes=args.max_inflight_gb << 30, manifest_dir=args.out,
                     golden_manifest=args.golden_manifest, header_cache_dir=args.header_cache, report=rep,
                     prefetch_groups=args.prefetch_groups, reads_only=args.reads_only)
    jax.block_until_ready(w)
    wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    sums = device_checksums(w, mesh) if w is not None else {}
    rep.update({
        "label": f"[M] {jax.devices()[0].platform}", "rank": rank, "process_index": jax.process_index(),
        "hostname": platform.node(), "jax": jax.__version__, "source": str(src), "mesh": list(cfg.runtime.mesh_shape),
        "num_layers": cfg.num_layers, "wall_total_s": wall, "checksum_s": time.perf_counter() - t1,
        "leaf_checksums": len(sums),
        "device_checksum_sha": __import__("hashlib").sha256(
            json.dumps({k: sorted((str(c), v) for c, v in d.items()) for k, d in sorted(sums.items())}
                       ).encode()).hexdigest()[:16],
    })
    if args.weight_checksum != "off" and w is not None:
        from ergo_tpu.loader import weight_checksum as wcm
        gd = args.weight_golden_dir or (args.out or Path(".")) / wcm.GOLDEN_SUBDIR
        rep["weight_checksum"] = wcm.check_weights(w, cfg, mesh, src, rank=rank, mode=args.weight_checksum,
                                                   golden_dir=gd, meta={"verify": args.verify, "tool": "load_check"})
    if args.cpu_smoke:
        rep["label"] = "[M, CPU smoke] not a pod number"
    print(f"{rep['label']} rank {rank}: {rep['read_bytes'] / 1e9:.3f} GB in {wall:.1f} s = "
          f"{rep['read_bytes'] / wall / 1e9:.3f} GB/s (read {rep['read_s']:.1f} s, convert {rep['convert_s']:.1f} s, "
          f"device_put {rep['device_put_s']:.1f} s, repack {rep['repack_s']:.1f} s)")
    _write(args.out, f"load_report.rank{rank}.json", rep)
    if args.sweep:
        del w
        sweep = json.loads(Path(args.sweep[1:]).read_text(encoding="utf-8") if args.sweep.startswith("@")
                           else args.sweep)
        model = {"verify": args.verify, "shm_cache": str(args.shm_cache) if args.shm_cache else None}
        out = args.out or Path(tempfile.mkdtemp(prefix="ergo-load-sweep-"))
        rows = run_sweep(cfg, mesh, src, sweep, model=model, out_dir=out, rank=rank)
        _write(args.out, f"load_sweep.rank{rank}.json", {"label": rep["label"], "rows": rows})
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=GCS_DEFAULT, help="gs://YOUR_BUCKET/models/Ergo-mxfp4/ | local:/dir")
    ap.add_argument("--config", help="HF config.json (default: config.json of the source)")
    ap.add_argument("--mesh", default="8,4", type=parse_mesh, help="E,F or ExF (8,4 | 4x8 | 32x1)")
    ap.add_argument("--layers", type=int, default=None, help="num_layers_override")
    ap.add_argument("--runtime-json", help="extra RuntimeConfig overrides (JSON object, or a file holding one)")
    ap.add_argument("--allow-untested-tiles", action="store_true",
                    help="kernels.allow_untested_tiles (meshes outside the production tile rules, e.g. 1x32; PX3)")
    ap.add_argument("--verify", default="standard", choices=["none", "standard", "full"])
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--max-inflight-gb", type=int, default=8)
    ap.add_argument("--prefetch-groups", type=int, default=2)
    ap.add_argument("--reads-only", action="store_true", help="ranged reads only (no convert / device_put)")
    ap.add_argument("--sweep", default=None, help="after the load: a sweep (JSON list or @file) as in gate.sweep")
    ap.add_argument("--shm-cache", type=Path, default=None)
    ap.add_argument("--header-cache", type=Path, default=None)
    ap.add_argument("--golden-manifest", type=Path, default=None)
    ap.add_argument("--weight-checksum", default="off", choices=["off", "auto", "require", "write"],
                    help="serve-checksum (ergo_tpu/loader/weight_checksum.py) after the load: the same golden files "
                         "and key the serve worker uses (write = baseline them from this load)")
    ap.add_argument("--weight-golden-dir", type=Path, default=None, help="default <out>/weight_golden")
    ap.add_argument("--run", help="run.json from the launcher (multi-host init)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--cpu-smoke", action="store_true", help="32 fake CPU devices + A's TINY checkpoint")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                                   " --xla_force_host_platform_device_count=32").strip()
        from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
        from ergo_tpu.synthetic.make_ckpt import make_checkpoint
        tmp = Path(tempfile.mkdtemp(prefix="ergo-load-smoke-"))
        d = make_checkpoint(tmp / "tiny", TINY, seed=0)
        args.source = f"local:{d}"
        args.mesh = tuple(TINY_RUNTIME["mesh_shape"])
        rt = {k: v for k, v in TINY_RUNTIME.items() if k != "mesh_shape"}
        rt_path = tmp / "runtime.json"
        rt_path.write_text(json.dumps(rt))
        args.runtime_json = args.runtime_json or str(rt_path)
    try:
        return plan_only(args) if args.plan_only else run_load(args)
    finally:
        if args.cpu_smoke:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
