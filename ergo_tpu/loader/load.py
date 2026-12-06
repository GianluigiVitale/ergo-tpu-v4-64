"""load_weights / load_from_state_dict (group E, DESIGN §7.3). Experts: raw u8 to device, then a jitted, memory-admitted
shard_map(repack_device) chunked over experts. Must run before init_state.

Pipeline per layer group (globals first, then layers 0..L-1; the next group's ranged reads are in flight while the
current one is converted):
  plan (local chips only) -> thread-pool ranged reads into per-block u8 buffers (byte budget `max_inflight_bytes`)
  -> checks on the raw bytes (finite / scale range / crc32 manifest) -> host transform (§3.2) -> device_put per
  local device -> jax.make_array_from_single_device_arrays -> post-load device checksum per chip -> experts:
  shard_map(repack_device) -> PackedMxfp4; raw expert arrays deleted.
`load_from_state_dict` runs the same select / transform / assemble / repack code from an in-memory dict.
"""
from __future__ import annotations

import bisect
import collections
import concurrent.futures as cf
import dataclasses
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

import numpy as np

from ergo_tpu.config import EXPERT, FEATURE, Config
from ergo_tpu.kernels.mxfp4 import format as mxf
from ergo_tpu.loader import convert, knobs as knobs_mod, verify as vf
from ergo_tpu.loader.layout import GLOBAL_GROUP, Layout, Leaf, build_layout, partition_spec
from ergo_tpu.loader.plan import ChipBlock, HostPlan, Segment, host_chips, plan_host, plan_sha, plan_summary, \
    unique_parts
from ergo_tpu.loader.safetensors_index import read_index, read_index_json, index_sha
from ergo_tpu.loader.shm_cache import ShmCache

VerifyLevel = Literal["none", "standard", "full"]
REPACK_TEMP_LIMIT = 1 << 30          # memory admission of the repack program (DESIGN §7.3)
log = logging.getLogger(__name__)

Chip = tuple[int, int]


class LoadError(RuntimeError):
    pass


# run.json `model.load` knobs (PLAN LD0; `ergo launch --load-json`): key -> type. `max_inflight_gb` is the CLI spelling
# of `max_inflight_bytes`. Defined in the JAX-free loader.knobs (names, limits, cross-knob rules) and mirrored by
# ergo_tpu.cli.LOAD_KNOBS (a test keeps them equal).
# audit #6 load-path knobs (all off by default = the behaviour before them; notes/load-path-handover.md):
#   read_procs   N reader PROCESSES (loader.read_procs) do the ranged reads instead of the in-process threads;
#   local_checks per-chip device checksums as host-local single-device programs, fetched once per group (no
#                global-mesh program + blocking fetch per leaf, the cross-host lock-step of the device stage);
#   check_window with local_checks: groups whose checks may be outstanding (1 = resolved at the end of their own
#                group). The pending entries hold no raw buffers (repack still deletes them right after its dispatch;
#                PjRt frees them when the queued bitsum / repack finish); the HBM cost of k > 1 is the device work of
#                up to k groups still queued when the host moves on (loader.knobs.MAX_CHECK_WINDOW);
#   host_threads threads for the host-side per-block work (finite / scale checks, crc32 manifest, transforms, host
#                bitsums); values are identical, only the work is spread over threads.
LOAD_KNOBS = knobs_mod.LOAD_KNOBS
MAX_CHECK_WINDOW = knobs_mod.MAX_CHECK_WINDOW
MAX_HOST_THREADS = knobs_mod.MAX_HOST_THREADS


def load_kwargs(knobs: Mapping[str, Any] | None) -> dict:
    """run.json `model.load` -> load_weights kwargs. Unknown keys or bad values raise (fail closed: a typo in a
    sweep must not silently measure the default config)."""
    knobs = dict(knobs or {})
    if "max_inflight_gb" in knobs and "max_inflight_bytes" in knobs:
        raise LoadError("give max_inflight_gb or max_inflight_bytes, not both")
    out: dict = {}
    for k, v in knobs.items():
        if k not in LOAD_KNOBS:
            raise LoadError(f"unknown load knob {k!r} (known: {sorted(LOAD_KNOBS)})")
        t = LOAD_KNOBS[k]
        if t is bool:
            if not isinstance(v, bool):
                raise LoadError(f"load knob {k}={v!r} must be true/false")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise LoadError(f"load knob {k}={v!r} must be a positive number")
        if k == "max_inflight_gb":
            out["max_inflight_bytes"] = int(float(v) * (1 << 30))
        else:
            out[k] = t(v)
    return out


def load_call_kwargs(m: dict, run_dir: Path, rank: int, *, allow_reads_only: bool = False) -> dict:
    """run.json `model` -> load_weights kwargs (PLAN LD0): verify, shm cache (+ reserve), golden manifest (`{rank}`
    in the path is replaced by the rank), manifest dir, rank, and the `model.load` knobs (threads, max_inflight_gb,
    prefetch_groups, reads_only; unknown keys raise before any read)."""
    kw = {"verify": m.get("verify") or "standard",
          "shm_cache": Path(m["shm_cache"]) if m.get("shm_cache") else None,
          "manifest_dir": run_dir, "rank": rank, **load_kwargs(m.get("load"))}
    if kw.get("reads_only") and not allow_reads_only:
        raise LoadError("model.load.reads_only loads no weights: only gate:load_check (a sweep entry) may use it")
    if m.get("shm_cache_reserve_gb") is not None:
        kw["shm_reserve_bytes"] = int(float(m["shm_cache_reserve_gb"]) * 1e9)     # GB, as the preflight need
    if m.get("golden_manifest"):
        kw["golden_manifest"] = Path(str(m["golden_manifest"]).replace("{rank}", str(int(rank))))
    return kw


def load_report_summary(rep: dict, *, hbm: dict | None = None) -> dict:
    """The receipt's `load` entry: per-phase seconds, bytes, per-host GB/s, knobs, per-group rows, HBM after load."""
    keys = ("rank", "wall_s", "plan_s", "read_bytes", "read_s", "read_wait_s", "gb_per_s", "convert_s",
            "device_put_s", "repack_s", "check_s", "device_checks", "manifest_blocks", "groups_from_cache",
            "slowest_read_wait_group", "shm_cache", "source_stats", "knobs", "repack_temp_bytes", "groups")
    out = {k: rep.get(k) for k in keys if k in rep}
    for k, v in list(out.items()):
        if isinstance(v, float):
            out[k] = round(v, 4)
    if "groups" in out:
        out["groups"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()}
                         for g in out["groups"]]
    out["hbm_after_load"] = hbm
    out["label"] = "M"
    return out


# ------------------------------------------------------------------------------------------------------ reading
class _ByteBudget:
    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self.used = 0
        self.cv = threading.Condition()

    def acquire(self, n: int) -> int:
        n = min(n, self.limit)
        with self.cv:
            while self.used + n > self.limit:
                self.cv.wait()
            self.used += n
        return n

    def release(self, n: int) -> None:
        with self.cv:
            self.used -= n
            self.cv.notify_all()


def _copy_overlap(lo: int, data: np.ndarray, seg: Segment, dst: np.ndarray) -> int:
    """Copy the part of `seg` inside the read [lo, lo+len(data)) into `dst`; returns bytes copied."""
    hi = lo + data.size
    L = seg.length
    if seg.count == 1:
        a, b = max(lo, seg.offset), min(hi, seg.offset + L)
        if a >= b:
            return 0
        d0 = seg.dst_offset + (a - seg.offset)
        dst[d0:d0 + (b - a)] = data[a - lo:b - lo]
        return b - a
    off, st, n = seg.offset, seg.stride, seg.count
    i_min = max(0, (lo - off - L) // st + 1)
    i_max = min(n - 1, (hi - 1 - off) // st)
    if i_min > i_max:
        return 0
    copied = 0
    # rows fully inside the read
    f0 = max(i_min, -(-(lo - off) // st))
    f1 = min(i_max, (hi - L - off) // st)
    if f0 <= f1:
        k = f1 - f0 + 1
        start = off + f0 * st - lo
        src = np.lib.stride_tricks.as_strided(data[start:], shape=(k, L), strides=(st, 1), writeable=False)
        d0 = seg.dst_offset + f0 * L
        dst[d0:d0 + k * L].reshape(k, L)[...] = src
        copied += k * L
    for i in range(i_min, i_max + 1):           # partial rows at the read boundaries (at most 2)
        if f0 <= i <= f1:
            continue
        r0 = off + i * st
        a, b = max(lo, r0), min(hi, r0 + L)
        if a < b:
            d0 = seg.dst_offset + i * L + (a - r0)
            dst[d0:d0 + (b - a)] = data[a - lo:b - lo]
            copied += b - a
    return copied


class _GroupRead:
    """Ranged reads of one layer group in flight; `result()` -> {parts: u8 buffer}."""

    def __init__(self, plan: HostPlan, group: int, source, ex: cf.Executor, budget: _ByteBudget,
                 cache: ShmCache | None, stats: dict) -> None:
        self.group = group
        self.uniq = unique_parts(plan, group)                 # parts -> first block
        self.cache = cache
        self.stats = stats
        self.from_cache = False
        self.t0 = time.perf_counter()
        if cache is not None:
            got = cache.get(group)
            if got is not None and all(_block_key(b) in got for b in self.uniq.values()):
                self.bufs = {p: got[_block_key(b)] for p, b in self.uniq.items()}
                self.futures = []
                self.from_cache = True
                return
        self.bufs = {p: np.empty(b.nbytes, np.uint8) for p, b in self.uniq.items()}
        self.copied = collections.Counter()
        self.lock = threading.Lock()
        segs_by_file: dict[str, list[tuple[int, int, Segment, tuple]]] = collections.defaultdict(list)
        for p in self.uniq:
            for s in p:
                segs_by_file[s.file].append((s.offset, s.end, s, p))
        for v in segs_by_file.values():
            v.sort(key=lambda t: t[0])
        starts = {f: [t[0] for t in v] for f, v in segs_by_file.items()}

        def do_read(r) -> int:
            got = budget.acquire(r.length)
            try:
                data = np.frombuffer(source.read(r.file, r.offset, r.length), dtype=np.uint8)
                if data.size != r.length:
                    raise LoadError(f"short read {r.file}@{r.offset}: {data.size} of {r.length} B")
                cand = segs_by_file[r.file][:bisect.bisect_left(starts[r.file], r.offset + r.length)]
                local = collections.Counter()
                for s0, s1, seg, p in cand:
                    if s1 > r.offset:
                        local[p] += _copy_overlap(r.offset, data, seg, self.bufs[p])
                with self.lock:
                    self.copied.update(local)
            finally:
                budget.release(got)
            return r.length

        self.futures = [ex.submit(do_read, r) for r in plan.reads if r.group == group]

    def result(self) -> dict[tuple, np.ndarray]:
        nbytes = 0
        for fu in self.futures:
            nbytes += fu.result()
        if not self.from_cache:
            for p, b in self.uniq.items():
                if self.copied[p] != b.nbytes:
                    raise LoadError(f"{b.target} chip {b.chip}: {self.copied[p]} of {b.nbytes} B read")
            if self.cache is not None:
                self.cache.put(self.group, {_block_key(b): self.bufs[p] for p, b in self.uniq.items()})
        self.stats["read_bytes"] += nbytes
        self.stats["read_s"] += time.perf_counter() - self.t0
        return self.bufs


def _block_key(b: ChipBlock) -> str:
    return f"{b.target}|{b.chip[0]},{b.chip[1]}"


# -------------------------------------------------------------------------------------------- host-side arrays
def _transform(leaf: Leaf, buf: np.ndarray, shape) -> np.ndarray:
    return convert.apply_transform(leaf, convert.view_block(buf, leaf.src_dtype, shape))


def host_group_arrays(layout: Layout, plan: HostPlan, group: int, bufs: Mapping[tuple, np.ndarray], *,
                      verify: VerifyLevel = "standard", manifest: list | None = None,
                      pool: cf.Executor | None = None) -> dict[tuple[str, Chip], np.ndarray]:
    """Raw block buffers of one group -> {(target, chip): device-local host array} (+ checks, manifest rows).
    `pool` (load knob host_threads): the checks, crc32s and transforms run in the pool; their results are consumed
    in the serial path's block order, so the values, the manifest rows and the first error raised are the same."""
    out: dict[tuple[str, Chip], np.ndarray] = {}
    done: dict[tuple[str, int], np.ndarray] = {}      # (target, id(buf)) -> transformed (replicated: once per host)
    checked: set[int] = set()
    blocks = [b for b in plan.blocks if b.group == group]
    f_check: dict[int, cf.Future] = {}
    f_crc: dict[int, cf.Future] = {}
    f_tx: dict[tuple[str, int], cf.Future] = {}
    if pool is not None:
        for b in blocks:
            leaf, buf = layout.by_target[b.target], bufs[b.parts]
            i = id(buf)
            if verify != "none" and i not in f_check:
                f_check[i] = pool.submit(vf.check_block, leaf.source, leaf.src_dtype, buf)
            if manifest is not None and i not in f_crc:
                f_crc[i] = pool.submit(vf.crc32, buf)
            if (b.target, i) not in f_tx:
                f_tx[(b.target, i)] = pool.submit(_transform, leaf, buf, layout.select(leaf, b.chip).shape)
    for b in blocks:
        leaf = layout.by_target[b.target]
        buf = bufs[b.parts]
        if verify != "none" and id(buf) not in checked:
            if pool is not None:
                f_check[id(buf)].result()
            else:
                vf.check_block(leaf.source, leaf.src_dtype, buf)
            checked.add(id(buf))
        if manifest is not None:
            crc = f_crc[id(buf)].result() if pool is not None else vf.crc32(buf)
            manifest.append({"target": b.target, "chip": list(b.chip), "device_id": b.device_id,
                             "nbytes": int(b.nbytes), "crc32": crc})
        key = (b.target, id(buf))
        arr = done.get(key)
        if arr is None:
            if pool is not None:
                arr = f_tx[key].result()
            else:
                sel = layout.select(leaf, b.chip)
                arr = convert.apply_transform(leaf, convert.view_block(buf, leaf.src_dtype, sel.shape))
            done[key] = arr
        out[(b.target, b.chip)] = arr
    return out


def state_group_arrays(layout: Layout, group: int, state: Mapping[str, Any], chips) -> dict[tuple[str, Chip], np.ndarray]:
    out: dict[tuple[str, Chip], np.ndarray] = {}
    for leaf in layout.leaves_of_group(group):
        if leaf.source is None:
            continue
        src = np.asarray(state[leaf.source])
        exp_dt = convert.BF16 if leaf.src_dtype == "BF16" else np.dtype({"U8": np.uint8, "F32": np.float32}[
            leaf.src_dtype])
        if src.dtype != exp_dt or tuple(src.shape) != tuple(leaf.src_shape):
            raise LoadError(f"{leaf.source}: state {src.dtype}{list(src.shape)} != {leaf.src_dtype}"
                            f"{list(leaf.src_shape)}")
        cache: dict[Any, np.ndarray] = {}
        for chip in chips:
            sel = layout.select(leaf, chip)
            k = (sel.rows, sel.col0, sel.col1)
            if k not in cache:
                cache[k] = convert.apply_transform(leaf, convert.select_np(src, sel))
            out[(leaf.target, chip)] = cache[k]
    return out


# ----------------------------------------------------------------------------------------------- device side
def _named(mesh, leaf_spec) -> Any:
    from jax.sharding import NamedSharding
    return NamedSharding(mesh, partition_spec(leaf_spec))


def assemble_group(cfg: Config, mesh, layout: Layout, group: int, arrays: Mapping[tuple[str, Chip], np.ndarray],
                   *, check: bool = True, stats: dict | None = None, pending: list | None = None,
                   pool: cf.Executor | None = None) -> dict[str, Any]:
    """{(target, chip): host array} -> {target: global jax.Array} for the leaves of one group (raw experts incl.).
    Uses only the chips present in `arrays` (the local devices of this process).

    `pending` (load knob local_checks): instead of one global-mesh checksum program per leaf with a blocking fetch,
    the leaf's addressable shards are summed per chip by ONE host-local program over this process's devices
    (vf.local_bitsums) and appended to `pending` as (target, [(chip, host bitsum)...], device vector);
    `resolve_checks(pending)` compares them (fail closed). `pool`
    (host_threads, with `pending` only): the host bitsums of the group are computed in the pool."""
    import jax
    devs = mesh.devices
    local = sorted({chip for (_, chip) in arrays}) or [
        (e, f) for e in range(devs.shape[0]) for f in range(devs.shape[1])
        if devs[e, f].process_index == jax.process_index()]
    res: dict[str, Any] = {}
    pos = vf.mesh_positions(mesh) if (check and pending is not None) else None
    hsum: dict[int, int] = {}
    if pos is not None and pool is not None:          # all host bitsums of the group at once, in the pool
        uniq = {id(a): a for a in arrays.values()}
        hsum = dict(zip(uniq, vf.host_bitsums(list(uniq.values()), pool)))
    for leaf in layout.leaves_of_group(group):
        if leaf.source is None:
            host = convert.derived_array(leaf, cfg)
            per_chip = {chip: host for chip in local}
        else:
            per_chip = {chip: a for (t, chip), a in arrays.items() if t == leaf.target}
        if not per_chip:
            raise LoadError(f"no local blocks for {leaf.target}")
        shards = [jax.device_put(a, devs[chip]) for chip, a in sorted(per_chip.items())]
        gshape = leaf.global_shape
        arr = jax.make_array_from_single_device_arrays(gshape, _named(mesh, leaf.spec), shards)
        if pos is not None:
            on_dev = {pos[sh.device.id]: sh.data for sh in arr.addressable_shards}
            if set(on_dev) != set(per_chip):
                raise LoadError(f"device checksum: {leaf.target} shards on chips {sorted(on_dev)} != host blocks "
                                f"{sorted(per_chip)}")
            want = []
            for chip, a in sorted(per_chip.items()):
                if id(a) not in hsum:
                    hsum[id(a)] = vf.host_bitsum(a)
                want.append((chip, hsum[id(a)]))
            pending.append((leaf.target, want, vf.local_bitsums([on_dev[c] for c, _ in want])))
        elif check:
            sums = vf.chip_bitsums(arr, mesh)
            for chip, a in per_chip.items():
                want = vf.host_bitsum(a)
                if sums.get(chip) != want:
                    raise LoadError(f"device checksum mismatch {leaf.target} chip {chip}: "
                                    f"{sums.get(chip)} != host {want}")
            if stats is not None:
                stats["device_checks"] += len(per_chip)
        res[leaf.target] = arr
    return res


def resolve_checks(pending: list, stats: dict | None = None) -> None:
    """Fetch the device bitsums queued by assemble_group(pending=...) — entries (target, [(chip, host bitsum)...],
    device vector in the same chip order) — in one transfer and compare each chip with its host bitsum; any
    mismatch or missing value raises LoadError (the same message as the global per-leaf check)."""
    import jax
    if not pending:
        return
    vals = jax.device_get([p[2] for p in pending])
    n = 0
    for (target, want, _), v in zip(pending, vals, strict=True):
        got = np.asarray(v).reshape(-1)
        if got.size != len(want):
            raise LoadError(f"device checksum {target}: {got.size} device values for {len(want)} chips")
        for (chip, w), g in zip(want, got.tolist(), strict=True):
            if int(g) != w:
                raise LoadError(f"device checksum mismatch {target} chip {chip}: {int(g)} != host {w}")
        n += len(want)
    if stats is not None:
        stats["device_checks"] += n


_REPACK_CACHE: dict = {}


def prog_specs(which: str):
    """PartitionSpecs of the packed leaves, spelled exactly as model.weights.weight_specs (DESIGN §2.3)."""
    from jax.sharding import PartitionSpec as P
    if which == "up":
        return P(EXPERT, None, FEATURE), P(EXPERT, None, None, FEATURE)
    return P(EXPERT, FEATURE, None), P(EXPERT, FEATURE, None, None)


def _with_spec(mesh, arr, spec):
    """Zero-copy re-wrap of a jit output so its sharding spec is spelled exactly `spec` (jit drops trailing None)."""
    import jax
    from jax.sharding import NamedSharding
    if arr.sharding.spec == spec:
        return arr
    return jax.make_array_from_single_device_arrays(arr.shape, NamedSharding(mesh, spec),
                                                    [s.data for s in arr.addressable_shards])


def _repack_program(cfg: Config, mesh, which: str, raw_w, raw_s, stats: dict | None):
    import jax
    from jax.sharding import PartitionSpec as P
    tk = cfg.tk_up if which == "up" else cfg.tk_down
    fn = mxf.repack_device
    key = (id(mesh), which, raw_w.shape, raw_s.shape, tk, id(fn))
    hit = _REPACK_CACHE.get(key)
    if hit is not None:
        return hit
    out_specs = prog_specs(which)

    def body(w, s):
        return fn(w, s, tk=tk)

    sm = jax.shard_map(body, mesh=mesh, in_specs=(raw_w.sharding.spec, raw_s.sharding.spec),
                       out_specs=out_specs, check_vma=False)
    compiled = jax.jit(sm).lower(raw_w, raw_s).compile()
    temp = None
    try:
        ma = compiled.memory_analysis()
        temp = getattr(ma, "temp_size_in_bytes", None) if ma is not None else None
    except Exception:  # noqa: BLE001 - some backends do not implement it
        temp = None
    if temp is not None and temp > REPACK_TEMP_LIMIT:
        raise LoadError(f"repack program ({which}) needs {temp / 1e9:.2f} GB temp > admission limit "
                        f"{REPACK_TEMP_LIMIT / 1e9:.2f} GB")
    if stats is not None:
        stats.setdefault("repack_temp_bytes", {})[which] = temp
    _REPACK_CACHE[key] = compiled
    return compiled


def repack_layer(cfg: Config, mesh, x: int, arrs: dict[str, Any], *, stats: dict | None = None,
                 host: Mapping[tuple[str, Chip], np.ndarray] | None = None) -> dict[str, Any]:
    """Replace layers.x.ffn.{up,down}.raw_* by PackedMxfp4 leaves `layers.x.ffn.{up,down}`. With `host` (full verify)
    every local chip's packed block is compared with repack_np of its host block."""
    m = cfg.model
    for which, k, n, tk in (("up", m.hidden_size, m.moe_intermediate_size, cfg.tk_up),
                            ("down", m.moe_intermediate_size, m.hidden_size, cfg.tk_down)):
        tw, ts = f"layers.{x}.ffn.{which}.raw_weight", f"layers.{x}.ffn.{which}.raw_scale"
        raw_w, raw_s = arrs.pop(tw), arrs.pop(ts)
        prog = _repack_program(cfg, mesh, which, raw_w, raw_s, stats)
        data, scale = prog(raw_w, raw_s)
        sp_d, sp_s = prog_specs(which)
        data, scale = _with_spec(mesh, data, sp_d), _with_spec(mesh, scale, sp_s)
        if host is not None:
            _check_packed(mesh, data, scale, host, tw, ts, tk)
        raw_w.delete()
        raw_s.delete()
        arrs[f"layers.{x}.ffn.{which}"] = mxf.PackedMxfp4(data=data, scale=scale, k=k, n=n, tk=tk)
    return arrs


def _check_packed(mesh, data, scale, host, tw, ts, tk) -> None:
    devs = mesh.devices
    pos = {devs[e, f].id: (e, f) for e in range(devs.shape[0]) for f in range(devs.shape[1])}
    dsh = {pos[s.device.id]: s for s in data.addressable_shards}
    ssh = {pos[s.device.id]: s for s in scale.addressable_shards}
    for (t, chip), w in host.items():
        if t != tw:
            continue
        d_np, s_np = mxf.repack_np(w, host[(ts, chip)], tk=tk)
        if not (np.array_equal(np.asarray(dsh[chip].data), d_np) and np.array_equal(np.asarray(ssh[chip].data), s_np)):
            raise LoadError(f"{tw}: device repack of chip {chip} != repack_np")


def build_weights(cfg: Config, arrs: Mapping[str, Any]):
    """{target: global array / PackedMxfp4} -> ErgoWeights."""
    from ergo_tpu.model import weights as W
    layers = []
    for x in range(cfg.num_layers):
        def a(n, _x=x):
            return arrs[f"layers.{_x}.{n}"]
        attn = W.AttnWeights(wqkv=a("attn.wqkv"), wo=a("attn.wo"), q_norm=a("attn.q_norm"), k_norm=a("attn.k_norm"))
        norms = W.BlockNorms(**{fl.name: a("norms." + fl.name) for fl in dataclasses.fields(W.BlockNorms)})
        if cfg.model.is_moe(x):
            ffn = W.MoEWeights(gate_kernel=a("ffn.gate_kernel"), router_bias=a("ffn.router_bias"), up=a("ffn.up"),
                               down=a("ffn.down"), expert_norm=a("ffn.expert_norm"), shared_up=a("ffn.shared_up"),
                               shared_down=a("ffn.shared_down"), shared_norm=a("ffn.shared_norm"))
        else:
            ffn = W.DenseFFN(up=a("ffn.up"), down=a("ffn.down"))
        layers.append(W.LayerWeights(attn=attn, norms=norms, ffn=ffn))
    return W.ErgoWeights(embed=arrs["embed"], layers=tuple(layers), final_norm=arrs["final_norm"],
                         lm_head=arrs["lm_head"], rope_cos=arrs["rope_cos"], rope_sin=arrs["rope_sin"])


def _check_mesh(cfg: Config, mesh) -> None:
    if tuple(mesh.axis_names) != (EXPERT, FEATURE) or tuple(mesh.devices.shape) != tuple(cfg.runtime.mesh_shape):
        raise LoadError(f"mesh {dict(zip(mesh.axis_names, mesh.devices.shape))} != cfg mesh_shape "
                        f"{cfg.runtime.mesh_shape} on ({EXPERT}, {FEATURE})")


_DIGEST_CACHE: dict = {}


def _slot_digests(mesh, arr) -> np.ndarray:
    """Raw u8 expert leaf (slot axis 0 of every local block) -> uint32 [ME, MF, slots/row, 2] per-slot digests of
    every chip (wrapping u32 sum, and sum weighted by (i mod 65521) + 1), all-gathered so every host sees all
    chips. Integer sums: exact and order-independent."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    key = (id(mesh), arr.shape, str(arr.dtype), arr.sharding.spec)
    prog = _DIGEST_CACHE.get(key)
    if prog is None:
        def body(a):
            x = a.reshape(a.shape[0], -1).astype(jnp.uint32)
            w = (jnp.arange(x.shape[1], dtype=jnp.uint32) % jnp.uint32(65521)) + jnp.uint32(1)
            d = jnp.stack([jnp.sum(x, axis=1, dtype=jnp.uint32), jnp.sum(x * w[None, :], axis=1, dtype=jnp.uint32)],
                          axis=1)                                                   # [slots, 2]
            return lax.all_gather(lax.all_gather(d, FEATURE), EXPERT)              # [ME, MF, slots, 2]
        prog = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(arr.sharding.spec,), out_specs=P(),
                                     check_vma=False))
        _DIGEST_CACHE[key] = prog
    return np.asarray(prog(arr).addressable_shards[0].data)


def check_expert_copies(cfg, mesh, g: int, arrs: Mapping[str, Any], *, host=None, stats=None) -> dict:
    """Hot-expert replicas (ergo_tpu/placement.py): every copy slot of layer g must hold the SAME raw bytes as its
    primary slot, for all 4 raw expert leaves and every feature chip. Device digests over all chips always (multi-host:
    the copies of one expert live on different hosts); sha256 of the host blocks where the primary and the copy chip
    are both local (`host` = {(target, chip): block}). Fail closed (LoadError). -> {"digest": n, "sha256": n}."""
    import hashlib
    from ergo_tpu import placement as xplace
    pl = xplace.get(cfg)
    cps = pl.copies(g) if pl is not None else ()
    n = {"digest": 0, "sha256": 0}
    if not cps:
        return n
    spr = pl.slots_per_row(g)
    for which in ("up", "down"):
        for kind in ("raw_weight", "raw_scale"):
            t = f"layers.{g}.ffn.{which}.{kind}"
            d = _slot_digests(mesh, arrs[t])
            for e, slots, _ in cps:
                p = slots[0]
                for s in slots[1:]:
                    if not np.array_equal(d[s // spr, :, s % spr], d[p // spr, :, p % spr]):
                        raise LoadError(f"{t}: replica slot {s} of expert {e} != its primary slot {p} (device digest)")
                    n["digest"] += 1
            if not host:
                continue
            sha = {}
            for e, slots, _ in cps:
                p = slots[0]
                for s in slots[1:]:
                    for f in range(cfg.mf):
                        cp, cs = (p // spr, f), (s // spr, f)
                        if (t, cp) not in host or (t, cs) not in host:
                            continue
                        for c, j in ((cp, p % spr), (cs, s % spr)):
                            if (c, j) not in sha:
                                sha[(c, j)] = hashlib.sha256(np.ascontiguousarray(host[(t, c)][j])).hexdigest()
                        if sha[(cs, s % spr)] != sha[(cp, p % spr)]:
                            raise LoadError(f"{t}: chip {cs} replica slot {s} of expert {e} sha256 != primary slot "
                                            f"{p} on chip {cp}")
                        n["sha256"] += 1
    if stats is not None:
        stats["replica_digest_checks"] += n["digest"]
        stats["replica_sha256_checks"] += n["sha256"]
    return n


def _finish_group(cfg, mesh, g, arrs_g, all_arrs, stats, host=None, copies_host=None) -> None:
    if g != GLOBAL_GROUP and cfg.model.is_moe(g):
        if cfg.runtime.expert_placement:
            check_expert_copies(cfg, mesh, g, arrs_g, host=copies_host, stats=stats)
        t0 = time.perf_counter()
        repack_layer(cfg, mesh, g, arrs_g, stats=stats, host=host)
        stats["repack_s"] += time.perf_counter() - t0
    all_arrs.update(arrs_g)


def _fill_report(report, plan, chips, r, stats, rows, cache, source_stats, manifest, t_start, t_plan, t_end, *,
                 knobs) -> None:
    summ = plan_summary(plan)
    summ.pop("per_file", None)
    wall = t_end - t_start
    slow = max(rows, key=lambda x: x["read_wait_s"]) if rows else None
    report.update({
        "rank": r, "chips": sorted(chips), "wall_s": wall, "plan_s": t_plan - t_start,
        "read_bytes": int(stats["read_bytes"]), "read_s": stats["read_s"], "read_wait_s": stats["read_wait_s"],
        "gb_per_s": stats["read_bytes"] / wall / 1e9 if wall > 0 else 0.0,
        "convert_s": stats["convert_s"], "device_put_s": stats["device_put_s"], "repack_s": stats["repack_s"],
        **({"check_s": stats["check_s"]} if knobs.get("local_checks") else {}),
        "device_checks": int(stats["device_checks"]), "plan": summ,
        "repack_temp_bytes": dict(stats.get("repack_temp_bytes", {})),
        "shm_cache": dict(cache.stats) if cache is not None else None,
        "source_stats": dict(source_stats),
        "manifest_blocks": len(manifest) if manifest is not None else 0,
        "knobs": dict(knobs), "groups": [dict(x) for x in rows],
        "groups_from_cache": sum(1 for x in rows if x["from_cache"]),
        "slowest_read_wait_group": None if slow is None else {"group": slow["group"],
                                                             "read_wait_s": slow["read_wait_s"]},
        "label": "M",
    })


# ---------------------------------------------------------------------------------------------------- public
def load_weights(cfg: Config, mesh, source, *, verify: VerifyLevel = "standard", shm_cache: Path | None = None,
                 threads: int = 32, max_inflight_bytes: int = 8 << 30, manifest_dir: Path | None = None,
                 golden_manifest: Path | None = None, header_cache_dir: Path | None = None,
                 report: dict | None = None, host_of: Callable | None = None, rank: int | None = None,
                 shm_reserve_bytes: int | None = None, prefetch_groups: int = 2, reads_only: bool = False,
                 progress: Callable[[dict], None] | None = None, read_procs: int = 0, local_checks: bool = False,
                 check_window: int = 1, host_threads: int = 0, read_procs_factory: dict | None = None):
    """-> ErgoWeights placed per model.weights.weight_specs(cfg). Reads only the byte ranges of this process's chips.

    `report` (optional dict) is filled with timings, bytes, GB/s, plan summary, cache and check stats.
    `rank` labels the manifest (`load_manifest.rank<r>.json`) and the shm-cache path (default jax.process_index());
    the chips loaded are always the devices of this process, unless a test passes `host_of(device) -> host` to
    select the chips with `host_of(d) == rank`.

    LD0 knobs: `prefetch_groups` = layer groups whose ranged reads are in flight while the loop waits for one (the
    group waited on included): 1 = no overlap, 2 = one group read ahead (the behaviour before the knob). `reads_only`
    (bench, LD1): only the ranged reads, no checks / convert / device_put / repack / shm cache / manifest; returns
    None. `progress(row)` is called once per group with {group, bytes, read_wait_s, read_span_s, convert_s,
    device_put_s, repack_s, from_cache} (+ check_s with local_checks); the same rows go to `report["groups"]`.

    Audit #6 knobs (default off = the behaviour before them; see LOAD_KNOBS): `read_procs`, `local_checks`,
    `check_window`, `host_threads`. `read_procs_factory` (tests only): {"factory": "module:fn", "factory_kwargs":
    {...}} to re-create a test GCS client inside the reader processes."""
    import jax
    t_start = time.perf_counter()
    _check_mesh(cfg, mesh)
    read_procs, check_window, host_threads = int(read_procs or 0), int(check_window), int(host_threads or 0)
    bad = knobs_mod.combination_problems(threads=threads, read_procs=read_procs, local_checks=local_checks,
                                         check_window=check_window, host_threads=host_threads)
    if bad:
        raise LoadError("; ".join(bad))
    stats = collections.Counter()
    infos = read_index(source, cache_dir=header_cache_dir)
    if verify != "none":
        vf.check_header(cfg, infos)
    layout = build_layout(cfg)
    r = jax.process_index() if rank is None else int(rank)
    # local chips = devices of THIS process; `rank` (the worker number) only labels manifests / cache paths.
    chips = host_chips(mesh) if host_of is None else host_chips(mesh, host_of=host_of, rank=r)
    plan = plan_host(cfg, infos, layout, chips, rank=r)
    t_plan = time.perf_counter()
    cache = None
    if shm_cache is not None and not reads_only:
        _, raw_idx = read_index_json(source)
        kw = {} if shm_reserve_bytes is None else {"reserve_bytes": int(shm_reserve_bytes)}
        cache = ShmCache(shm_cache, index_sha(raw_idx), plan_sha(plan), r, **kw)
    manifest: list | None = [] if (not reads_only and (manifest_dir is not None or golden_manifest is not None)) \
        else None
    budget = _ByteBudget(max_inflight_bytes)
    all_arrs: dict[str, Any] = {}
    groups = list(layout.groups)
    rows: list[dict] = []
    pf = max(1, int(prefetch_groups))
    local = bool(local_checks) and verify != "none"
    knobs = {"threads": threads, "max_inflight_bytes": int(max_inflight_bytes), "prefetch_groups": pf,
             "reads_only": bool(reads_only), "verify": verify, "read_procs": read_procs,
             "local_checks": bool(local_checks), "check_window": check_window, "host_threads": host_threads}
    rsrc = source
    if read_procs:
        from ergo_tpu.loader.read_procs import ProcReadSource
        rsrc = ProcReadSource(source, read_procs, **(read_procs_factory or {}))
    hpool = cf.ThreadPoolExecutor(host_threads, thread_name_prefix="ergo-host") if host_threads else None
    checks: collections.deque = collections.deque()      # local_checks: per-group pending device checksums
    try:
        with cf.ThreadPoolExecutor(max(1, threads), thread_name_prefix="ergo-read") as ex:
            start = lambda g: _GroupRead(plan, g, rsrc, ex, budget, cache, stats)   # noqa: E731
            inflight: collections.deque = collections.deque()
            todo = iter(groups)
            for g in groups:
                while len(inflight) < pf:                       # keep `pf` groups' reads in flight
                    nx = next(todo, None)
                    if nx is None:
                        break
                    inflight.append(start(nx))
                pending = inflight.popleft()
                b0 = stats["read_bytes"]
                t0 = time.perf_counter()
                bufs = pending.result()
                t1 = time.perf_counter()
                row = {"group": g, "bytes": int(stats["read_bytes"] - b0), "read_wait_s": t1 - t0,
                       "read_span_s": t1 - pending.t0, "from_cache": bool(pending.from_cache),
                       "convert_s": 0.0, "device_put_s": 0.0, "repack_s": 0.0}
                if local:
                    row["check_s"] = 0.0
                stats["read_wait_s"] += t1 - t0
                if not reads_only:
                    host = host_group_arrays(layout, plan, g, bufs, verify=verify, manifest=manifest, pool=hpool)
                    t2 = time.perf_counter()
                    row["convert_s"] = t2 - t1
                    stats["convert_s"] += t2 - t1
                    queued: list | None = [] if local else None
                    arrs_g = assemble_group(cfg, mesh, layout, g, host, check=verify != "none", stats=stats,
                                            pending=queued, pool=hpool)
                    t3 = time.perf_counter()
                    row["device_put_s"] = t3 - t2
                    stats["device_put_s"] += t3 - t2
                    rp0 = stats["repack_s"]
                    _finish_group(cfg, mesh, g, arrs_g, all_arrs, stats, host if verify == "full" else None,
                                  copies_host=host)
                    row["repack_s"] = stats["repack_s"] - rp0
                    if local:
                        t4 = time.perf_counter()
                        checks.append(queued)
                        last = g == groups[-1]               # the final drain is part of the last group's row
                        while len(checks) >= check_window or (last and checks):   # window 1: this group's, now
                            resolve_checks(checks.popleft(), stats)
                        row["check_s"] = time.perf_counter() - t4
                        stats["check_s"] += row["check_s"]
                    del host
                del bufs
                rows.append(row)
                if progress is not None:
                    progress(dict(row))
        if checks:                         # never reached (the last group drains); kept fail-closed before returning
            t4 = time.perf_counter()
            while checks:
                resolve_checks(checks.popleft(), stats)
            stats["check_s"] += time.perf_counter() - t4
    finally:
        if hpool is not None:
            hpool.shutdown(wait=True, cancel_futures=True)
        if rsrc is not source:
            src_stats = {**dict(getattr(source, "stats", {}) or {}), "procs": dict(rsrc.stats)}
            rsrc.close()
    if rsrc is source:
        src_stats = dict(getattr(source, "stats", {}) or {})
    if reads_only:
        t_end = time.perf_counter()
        if report is not None:
            _fill_report(report, plan, chips, r, stats, rows, cache, src_stats, manifest, t_start, t_plan, t_end,
                         knobs=knobs)
        return None
    weights = build_weights(cfg, all_arrs)
    jax.block_until_ready(weights)
    t_end = time.perf_counter()
    if manifest is not None:
        if manifest_dir is not None:
            vf.write_manifest(Path(manifest_dir) / f"load_manifest.rank{r}.json", manifest)
        if golden_manifest is not None:
            bad = vf.compare_manifest(manifest, Path(golden_manifest))
            if bad:
                raise LoadError(f"{len(bad)} blocks differ from the golden manifest, e.g. {bad[:3]}")
    if report is not None:
        _fill_report(report, plan, chips, r, stats, rows, cache, src_stats, manifest, t_start, t_plan, t_end,
                     knobs=knobs)
    return weights


def load_from_state_dict(cfg: Config, mesh, state: dict, *, check: bool = False):
    """Tests: same layout code from an in-memory {name: np.ndarray} dict (all chips of addressable devices)."""
    import jax
    _check_mesh(cfg, mesh)
    layout = build_layout(cfg)
    chips = sorted(host_chips(mesh, host_of=lambda d: d.process_index, rank=jax.process_index()))
    all_arrs: dict[str, Any] = {}
    stats = collections.Counter()
    for g in layout.groups:
        host = state_group_arrays(layout, g, state, chips)
        arrs_g = assemble_group(cfg, mesh, layout, g, host, check=check, stats=stats)
        _finish_group(cfg, mesh, g, arrs_g, all_arrs, stats, copies_host=host)
    return build_weights(cfg, all_arrs)


__all__ = ["load_weights", "load_from_state_dict", "load_kwargs", "load_call_kwargs", "load_report_summary",
           "LOAD_KNOBS", "VerifyLevel", "LoadError", "host_group_arrays",
           "state_group_arrays", "assemble_group", "repack_layer", "build_weights", "REPACK_TEMP_LIMIT",
           "resolve_checks", "MAX_CHECK_WINDOW", "MAX_HOST_THREADS"]
