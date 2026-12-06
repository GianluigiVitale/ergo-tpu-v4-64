"""Layer-streamed oracle for the real checkpoint (group A, MODULES A): loads one layer at a time from a TensorSource,
dequantizes only routed experts (one at a time); never holds all weights in RAM.

It runs exactly `naive.layer_forward` (same code as `naive.forward_logits`), so on a checkpoint that fits in RAM the
two agree bitwise (tested). The source is anything with the `loader.source.TensorSource` protocol
(`get(name, index=())` with leading-dim slices); `LocalStateSource` adapts an in-memory state dict.

`prefill_many` (PLAN B4) is the batch form used by the host-CPU precompute (scripts/oracle_precompute.py, B6): many
(prompt, mode) jobs walk the layers together (layer-major), so every layer's weights are read ONCE (16 read threads,
next layer prefetched) and every routed expert is dequantized once and fed to all jobs; after every layer the hidden
state of every job is checkpointed (`<ckpt_dir>/L<i>.npz` + progress.json) and a killed run resumes from the last
full layer. Each job's logits are bitwise equal to `prefill_logits` of the same (ids, mode) (tested).

Real-model estimate [E] (H 8192, 64 layers, prompt T <= 64 tokens, one TPU-host CPU, numpy/torch f32):
  RAM: one layer's non-expert tensors as f32 (wqkv 0.34 GB + wo 0.27 + shared 2 x 0.27 + expert norms 0.008
  + layer-0 dense 2 x 1.07) <= ~2.5 GB, plus one expert pair dequantized (2 x 134 MB f32), plus the head streamed in
  16384-row chunks (0.5 GB f32) and the T embedding rows: peak ~3-4 GB.
  Time: dominated by reading + dequantizing the routed experts. T = 32 tokens x 8 routes touch ~150 of 256 experts per
  layer -> ~3.8 GB of MXFP4 bytes and ~10 G dequantized weights per layer; at ~1 GB/s reads and ~0.5-1 G weights/s
  numpy dequant that is ~15-25 s/layer -> ~15-30 min for 63 MoE layers. Fewer tokens touch fewer experts.
  prefill_many [E]: + raw MXFP4 bytes of two layers (~2 x 9 GB) + the dequantized experts of one layer kept as bf16
  (exact; <= `dequant_cache_gb`, default 48) + every job's hidden state (~0.3 GB for the B3 prompt set).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Callable

import ml_dtypes
import numpy as np

from ergo_tpu.reference import naive

PERTURB_VERSION = 1          # changes to `perturb_bf16_ulp` must bump this (it is part of the cache key)
_BF16 = np.dtype(ml_dtypes.bfloat16)


class LocalStateSource:
    """TensorSource stand-in over an in-memory state dict (until/besides group E's sources): `info(name)` gives
    (dtype, shape), `get(name, index)` slices the array (leading dims) and counts the bytes served."""

    def __init__(self, state: dict[str, np.ndarray]) -> None:
        self.state = state
        self.bytes_read = 0
        self.reads: list[tuple[str, tuple]] = []

    def names(self) -> list[str]:
        return sorted(self.state)

    def info(self, name: str) -> dict:
        a = self.state[name]
        return {"name": name, "dtype": str(a.dtype), "shape": tuple(a.shape)}

    def get(self, name: str, index: tuple[slice, ...] = ()) -> np.ndarray:
        a = self.state[name][index] if index else self.state[name]
        self.bytes_read += a.nbytes
        self.reads.append((name, index))
        return np.array(a)


# ------------------------------------------------------------------------------------------------ perturbation (B6)
def perturb_bf16_ulp(h, seed: int):
    """engine-pert (PLAN B6): every element of the layer-0 input moved by one bf16 ulp of its magnitude,
    ulp(x) = 2^(e - 8) for |x| = m 2^e, m in [0.5, 1) (zero: 2^-133, the smallest bf16 subnormal), up or down with a
    random sign from `np.random.default_rng(seed)`; computed in f64, rounded to f32. For bf16 inputs this is the
    neighbouring bf16 value (one step of the mantissa). The embedding is F32 in the checkpoint. -> f32 torch tensor."""
    import torch
    x = h.numpy() if hasattr(h, "numpy") else np.asarray(h)
    x = np.asarray(x, np.float32)
    _, e = np.frexp(np.abs(x).astype(np.float64))
    ulp = np.where(x == 0, 2.0 ** -133, np.ldexp(1.0, e - 8))
    sign = np.random.default_rng(int(seed)).choice(np.array([-1.0, 1.0]), size=x.shape)
    sign = np.where(x == 0, 1.0, sign)
    out = (x.astype(np.float64) + np.copysign(ulp, x.astype(np.float64)) * sign).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(out))


# ------------------------------------------------------------------------------------------------ batch jobs (B4)
@dataclass(frozen=True)
class Job:
    """One (prompt, mode) oracle pass of `prefill_many`. `taps`: keep the per-layer residual taps (h_out, xf, idx)
    of this job (the layer prompt); `perturb_seed`: engine-pert (±1 bf16 ulp on the layer-0 input)."""
    name: str
    ids: tuple[int, ...]
    mode: str = "engine"
    mxfp8_act: bool = True
    perturb_seed: int | None = None
    taps: bool = False

    def spec(self) -> dict:
        d = asdict(self)
        d["ids_sha"] = hashlib.sha256(json.dumps([int(i) for i in self.ids]).encode()).hexdigest()
        d.pop("ids")
        return d


def _bf16_exact(a: np.ndarray) -> bool:
    return a.dtype == np.float32 and np.array_equal(a.astype(_BF16).astype(np.float32), a)


class _MemoAccess(naive.WeightAccess):
    """WeightAccess for `prefill_many`: whole tensors and row ranges are read once (prefetched by a thread pool) and
    memoized until `drop(prefix)`; dequantized experts are memoized per layer (bf16 when exact, which MXFP4 values
    are; else f32) within `dequant_budget` bytes and always returned as f32 (bitwise the same as uncached)."""

    def __init__(self, source: Any, pool: ThreadPoolExecutor | None, dequant_budget: int) -> None:
        super().__init__(self._get_whole, self._get_range)
        self.source = source
        self.pool = pool
        self._memo: dict[tuple, Future | np.ndarray] = {}
        self._deq: dict[tuple, np.ndarray] = {}
        self._deq_bytes = 0
        self.budget = int(dequant_budget)
        self.dequantized = 0          # expert matrices dequantized (cache misses)
        self.bytes_read = 0
        self.read_s = 0.0
        self._lock = threading.Lock()
        self._deq_pool: ThreadPoolExecutor | None = None
        self.store_f32 = False

    def _read(self, name: str, index: tuple) -> np.ndarray:
        t0 = time.perf_counter()
        a = self.source.get(name, index) if index else self.source.get(name)
        self.read_s += time.perf_counter() - t0
        self.bytes_read += int(getattr(a, "nbytes", 0))
        return a

    def _fetch(self, key: tuple) -> np.ndarray:
        v = self._memo.get(key)
        if v is None:
            name, *rng = key
            v = self._read(name, (slice(rng[0], rng[1]),) if rng else ())
            self._memo[key] = v
        elif isinstance(v, Future):
            v = v.result()
            self._memo[key] = v
        return v

    def _get_whole(self, name: str) -> np.ndarray:
        return naive._as_np(self._fetch((name,)))

    def _get_range(self, name: str, a: int, b: int) -> np.ndarray:
        return naive._as_np(self._fetch((name, int(a), int(b))))

    def prefetch(self, keys: list[tuple]) -> None:
        for key in keys:
            if key in self._memo:
                continue
            if self.pool is None:
                continue
            name, *rng = key
            self._memo[key] = self.pool.submit(self._read, name, (slice(rng[0], rng[1]),) if rng else ())

    def _dequant_store(self, layer: int, which: str, e: int) -> np.ndarray:
        """Worker-thread body of `prefetch_experts`: the same dequant + bf16 store as the serial path (bitwise)."""
        p = f"layers.{layer}.feed_forward.{which}"
        w = naive.WeightAccess.expert(self, layer, which, e)
        for key in ((p, e, e + 1), (p + "_scale", e, e + 1)):
            self._memo.pop(key, None)
        with self._lock:
            self.dequantized += 1
        if self.store_f32:                 # B6a: no bf16 round trip (the per-call bf16->f32 cast dominated a layer)
            w = np.ascontiguousarray(w, dtype=np.float32)
            w.setflags(write=False)        # shared by every job: callers copy (naive._t32) and must not write
            return w
        return w.astype(_BF16) if _bf16_exact(w) else w

    def prefetch_experts(self, layer: int, n_experts: int, threads: int = 16, est_bytes: int = 0) -> int:
        """B6a speed-up (2026-12-03): dequantize every routed expert of `layer` in parallel (numpy releases the GIL) so
        the main thread only does the math. Within `dequant_budget` (bf16 store: 2 B/weight); returns #submitted.
        Values are identical to the serial path (same function, same bytes)."""
        if self._deq_pool is None:
            self._deq_pool = ThreadPoolExecutor(max_workers=max(1, int(threads)), thread_name_prefix="dequant")
        n = 0
        room = self.budget - self._deq_bytes
        for which in ("up_proj", "down_proj"):
            for e in range(int(n_experts)):
                k = (layer, which, e)
                if k in self._deq:
                    continue
                if est_bytes and (n + 1) * est_bytes > room:    # rest stays on the serial path
                    return n
                self._deq[k] = self._deq_pool.submit(self._dequant_store, layer, which, e)
                n += 1
        return n

    def expert(self, layer: int, which: str, e: int) -> np.ndarray:
        k = (layer, which, int(e))
        got = self._deq.get(k)
        if isinstance(got, Future):
            fut = got
            got = fut.result()
            with self._lock:                    # jobs run in parallel threads (prefill_many job_threads)
                if self._deq.get(k) is fut:
                    self._deq[k] = got
                    self._deq_bytes += got.nbytes
        if got is None:
            p = f"layers.{layer}.feed_forward.{which}"
            w = super().expert(layer, which, e)
            for key in ((p, e, e + 1), (p + "_scale", e, e + 1)):     # raw bytes are not needed again
                self._memo.pop(key, None)
            self.dequantized += 1
            store = w.astype(_BF16) if _bf16_exact(w) else w
            if self._deq_bytes + store.nbytes <= self.budget:
                self._deq[k] = store
                self._deq_bytes += store.nbytes
            return w
        return got if got.dtype == np.float32 else got.astype(np.float32)

    def drop(self, prefix: str) -> None:
        for key in [k for k in self._memo if k[0].startswith(prefix)]:
            v = self._memo.pop(key)
            if isinstance(v, Future):
                v.cancel()
        if prefix.startswith("layers."):
            for v in self._deq.values():
                if isinstance(v, Future):
                    v.cancel()
            self._deq.clear()
            self._deq_bytes = 0


def _layer_keys(source: Any, cfg: dict, layer: int) -> list[tuple]:
    """Every read layer `layer` needs: its non-expert tensors whole, each routed expert's rows (MoE)."""
    names_fn = getattr(source, "names", None)
    if not callable(names_fn):
        return []
    p = f"layers.{layer}."
    ex = (p + "feed_forward.up_proj", p + "feed_forward.down_proj")
    ex = ex + tuple(x + "_scale" for x in ex)
    keys: list[tuple] = [(n,) for n in names_fn() if n.startswith(p) and n not in ex]
    if naive._is_moe(cfg, layer):
        for e in range(int(cfg["num_experts"])):
            keys += [(n, e, e + 1) for n in ex]
    return keys


def router_margins(taps: dict, bias: np.ndarray, k: int) -> np.ndarray:
    """DR#9: per token, sel[k-1] - sel[k] of the selection scores sel = sigmoid(router logits) + bias (f64, sorted
    descending): the margin by which the k-th expert beat the (k+1)-th. -> f32 [T] (NaN without router logits)."""
    lg = taps.get("logits_router")
    if lg is None:
        return None
    lg = np.asarray(lg.numpy() if hasattr(lg, "numpy") else lg, np.float64)
    sel = 1.0 / (1.0 + np.exp(-lg)) + np.asarray(bias, np.float64)
    s = -np.sort(-sel, axis=-1)
    if s.shape[-1] <= k:
        return np.full(s.shape[0], np.inf, np.float32)
    return (s[:, k - 1] - s[:, k]).astype(np.float32)


def _np32(t) -> np.ndarray:
    return np.asarray(t.numpy() if hasattr(t, "numpy") else t, np.float32)


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class StreamOracle:
    def __init__(self, source: Any, cfg: dict, *, mode: str = "engine", mxfp8_act: bool = True,
                 shared_expert_layout: str = "in_out", round_route_weights_bf16: bool = False,
                 head_row_chunk: int = 16384) -> None:
        self.source = source
        self.cfg = cfg
        self.mode = mode
        self.kw = dict(mode=mode, mxfp8_act=mxfp8_act, shared_expert_layout=shared_expert_layout,
                       round_route_weights_bf16=round_route_weights_bf16)
        self.head_row_chunk = head_row_chunk

    def _access(self) -> naive.WeightAccess:
        return naive.WeightAccess.from_source(self.source)

    def _run(self, ids, layers_wanted: set[int], last_layer: int | None = None):
        """-> (h after `last_layer` (default: all layers), {layer: {"h_in", "h_out", **taps}} for wanted layers)."""
        ids = [int(i) for i in ids]
        n_layers = self.cfg["num_hidden_layers"]
        last = n_layers - 1 if last_layer is None else last_layer
        h = naive.embed(self.cfg, self._access(), ids)
        pos = np.arange(len(ids))
        out: dict[int, dict] = {}
        for layer in range(last + 1):
            h_in = h
            h, taps = naive.layer_forward(self.cfg, self._access(), layer, h, pos, **self.kw)
            if layer in layers_wanted:
                out[layer] = dict(taps, h_in=h_in, h_out=h)
        return h, out

    def prefill_logits(self, ids) -> Any:
        """-> f32 [T, V] (torch tensor); the LM head is read in `head_row_chunk`-row chunks."""
        h, _ = self._run(ids, set())
        return naive.final_logits(self.cfg, self._access(), h, mode=self.mode,
                                  row_chunk=min(self.head_row_chunk, self.cfg["vocab_size"]))

    def residual_taps(self, ids, layers) -> dict:
        """{layer: {"h_in", "h_out", <TAP_NAMES of that layer>}} (torch tensors); runs layers 0..max(layers)."""
        layers = sorted(set(int(x) for x in layers))
        _, out = self._run(ids, set(layers), last_layer=layers[-1])
        return out

    def router_stats(self, ids, layers) -> dict:
        """Per-layer expert selection counts (L2 load-balance histogram): {layer: int64 [E]} for MoE layers."""
        taps = self.residual_taps(ids, layers)
        e = self.cfg["num_experts"]
        return {layer: np.bincount(t["idx"].numpy().reshape(-1), minlength=e).astype(np.int64)
                for layer, t in taps.items() if "idx" in t}

    # -------------------------------------------------------------------------------------------- batch (B4)
    def run_key(self) -> str:
        """Identity of a `prefill_many` checkpoint directory: config + the oracle options shared by all jobs."""
        kw = {k: v for k, v in self.kw.items() if k != "mode"}
        blob = json.dumps({"cfg": self.cfg, "kw": kw, "perturb": PERTURB_VERSION}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def _job_kw(self, job: Job) -> dict:
        return dict(self.kw, mode=job.mode, mxfp8_act=bool(job.mxfp8_act))

    def prefill_many(self, jobs: list[Job], *, ckpt_dir: str | os.PathLike | None = None, threads: int = 16,
                     on_job: Callable[[Job, dict], None] | None = None,
                     on_layer: Callable[[int, dict], None] | None = None, keep_ckpts: int = 2,
                     dequant_cache_gb: float = 48.0, prefetch: bool = True, log: Callable[[str], None] | None = None,
                     store_f32: bool = False, job_threads: int = 1) -> dict[str, dict]:
        """Layer-major pass of many jobs (module docstring). Per job -> {"logits": f32 np [T, V], "router_margin":
        f32 [L, T] (NaN rows on dense layers), "taps": {layer: {"h_in", "h_out", "xf", "idx"?}} (only for jobs with
        `taps`; from disk when `ckpt_dir` is set)}. With `on_job` each result is handed over as soon as its head is
        done and not kept (returns {}). `on_layer(layer, info)` runs after each layer's checkpoint (tests kill a run
        there). Resume: a `ckpt_dir` with progress.json of the same `run_key` whose stored jobs include every
        requested job (same spec) restarts after its last full layer; otherwise the directory is started over."""
        import torch
        names = [j.name for j in jobs]
        if len(set(names)) != len(names):
            raise ValueError("prefill_many: job names must be unique")
        say = log or (lambda s: None)
        cfg = self.cfg
        n_layers = int(cfg["num_hidden_layers"])
        kt = int(cfg.get("num_experts_per_tok", 0) or 0)
        ck = Path(ckpt_dir) if ckpt_dir is not None else None
        h: dict[str, Any] = {}
        margins: dict[str, list] = {j.name: [] for j in jobs}
        mem_taps: dict[str, dict] = {j.name: {} for j in jobs if j.taps}
        start = 0
        stats = {"resumed_from": None, "layers": [], "bytes_read": 0, "read_s": 0.0, "dequantized": 0}
        if ck is not None:
            ck.mkdir(parents=True, exist_ok=True)
            start = self._resume(ck, jobs, h, margins, stats, say)
        pool = ThreadPoolExecutor(max_workers=max(1, int(threads))) if prefetch else None
        acc = _MemoAccess(self.source, pool, int(dequant_cache_gb * 1e9))
        acc.store_f32 = bool(store_f32)
        job_pool = (ThreadPoolExecutor(max_workers=min(len(jobs), int(job_threads)), thread_name_prefix="job")
                    if job_threads and int(job_threads) > 1 and len(jobs) > 1 else None)
        try:
            if start == 0:
                for j in jobs:
                    e = naive.embed(cfg, acc, list(j.ids))
                    h[j.name] = perturb_bf16_ulp(e, j.perturb_seed) if j.perturb_seed is not None else e
                    if j.taps:
                        self._save_tap(ck, mem_taps, j, "embed", {"h": _np32(h[j.name])})
                acc.drop("tok_embeddings")
            if prefetch and start < n_layers:
                acc.prefetch(_layer_keys(self.source, cfg, start))
            for layer in range(start, n_layers):
                t0 = time.perf_counter()
                if prefetch and layer + 1 < n_layers:
                    acc.prefetch(_layer_keys(self.source, cfg, layer + 1))
                if prefetch and naive._is_moe(cfg, layer):
                    acc.prefetch_experts(layer, int(cfg["num_experts"]), threads=threads,
                                         est_bytes=(4 if acc.store_f32 else 2) * int(cfg["hidden_size"])
                                         * int(cfg["moe_intermediate_size"]))
                bias = None

                def _fwd(j, layer=layer):
                    return naive.layer_forward(cfg, acc, layer, h[j.name], np.arange(len(j.ids)), **self._job_kw(j))

                if job_pool is not None:        # jobs are independent: same math per job, results bitwise equal
                    done = list(job_pool.map(_fwd, jobs))
                else:
                    done = [_fwd(j) for j in jobs]
                for j, (h_new, taps) in zip(jobs, done):
                    if "logits_router" in taps:
                        if bias is None:
                            bias = acc.np(f"layers.{layer}.feed_forward.router_bias")
                        margins[j.name].append(router_margins(taps, bias, kt))
                    else:
                        margins[j.name].append(np.full(len(j.ids), np.nan, np.float32))
                    if j.taps:
                        t = {"h_out": _np32(h_new), "xf": _np32(taps["xf"])}
                        if "idx" in taps:
                            t["idx"] = np.asarray(taps["idx"].numpy() if hasattr(taps["idx"], "numpy")
                                                  else taps["idx"], np.int32)
                        self._save_tap(ck, mem_taps, j, layer, t)
                    h[j.name] = h_new
                acc.drop(f"layers.{layer}.")
                if ck is not None:
                    self._checkpoint(ck, layer, jobs, h, margins, keep_ckpts)
                dt = time.perf_counter() - t0
                stats["layers"].append({"layer": layer, "s": round(dt, 3)})
                say(f"layer {layer} done in {dt:.1f} s (read {acc.bytes_read / 1e9:.2f} GB)")
                if on_layer is not None:
                    on_layer(layer, {"s": dt, "bytes_read": acc.bytes_read})
            out: dict[str, dict] = {}
            vsz = int(cfg["vocab_size"])
            for j in jobs:
                lg = naive.final_logits(cfg, acc, h[j.name], mode=j.mode, row_chunk=min(self.head_row_chunk, vsz))
                res = {"logits": lg.numpy() if isinstance(lg, torch.Tensor) else np.asarray(lg, np.float32),
                       "router_margin": np.stack(margins[j.name]) if margins[j.name] else
                       np.zeros((0, len(j.ids)), np.float32),
                       "taps": self._load_taps(ck, mem_taps, j, n_layers) if j.taps else None}
                if on_job is not None:
                    on_job(j, res)
                else:
                    out[j.name] = res
            acc.drop("output.weight")
            stats.update(bytes_read=acc.bytes_read, read_s=round(acc.read_s, 3), dequantized=acc.dequantized)
            self.last_stats = stats
            if ck is not None:
                p = json.loads((ck / "progress.json").read_text(encoding="utf-8"))
                p["done"] = True
                (ck / "progress.json").write_text(json.dumps(p), encoding="utf-8")
            return out
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            if job_pool is not None:
                job_pool.shutdown(wait=True)
            if acc._deq_pool is not None:
                acc._deq_pool.shutdown(wait=False, cancel_futures=True)

    # ---- checkpoint helpers
    def _resume(self, ck: Path, jobs: list[Job], h: dict, margins: dict, stats: dict, say) -> int:
        import torch
        pf = ck / "progress.json"
        if not pf.exists():
            return 0
        try:
            p = json.loads(pf.read_text(encoding="utf-8"))
        except ValueError:
            p = {}
        stored = {d["name"]: d for d in p.get("jobs", [])}
        ok = p.get("run_key") == self.run_key() and all(stored.get(j.name) == j.spec() for j in jobs)
        last = p.get("layer")
        f = ck / f"L{last:03d}.npz" if isinstance(last, int) else None
        if not ok or f is None or not f.exists():
            say(f"checkpoint {ck} does not match this run: starting over")
            shutil.rmtree(ck)
            ck.mkdir(parents=True)
            return 0
        with np.load(f) as z:
            for j in jobs:
                h[j.name] = torch.from_numpy(np.array(z[f"h__{j.name}"]))
                m = np.array(z[f"m__{j.name}"])
                margins[j.name] = [m[i] for i in range(m.shape[0])]
        stats["resumed_from"] = last
        say(f"resuming after layer {last} from {f}")
        return last + 1

    def _checkpoint(self, ck: Path, layer: int, jobs: list[Job], h: dict, margins: dict, keep: int) -> None:
        arrays = {}
        for j in jobs:
            arrays[f"h__{j.name}"] = _np32(h[j.name])
            arrays[f"m__{j.name}"] = np.stack(margins[j.name]).astype(np.float32)
        _atomic_savez(ck / f"L{layer:03d}.npz", **arrays)
        prog = {"run_key": self.run_key(), "layer": layer, "jobs": [j.spec() for j in jobs], "t": time.time()}
        tmp = ck / "progress.json.tmp"
        tmp.write_text(json.dumps(prog), encoding="utf-8")
        os.replace(tmp, ck / "progress.json")
        for old in sorted(ck.glob("L*.npz"))[:-max(1, int(keep))]:
            old.unlink()

    @staticmethod
    def _save_tap(ck: Path | None, mem: dict, job: Job, layer, t: dict) -> None:
        if ck is None:
            mem.setdefault(job.name, {})[layer] = t
            return
        d = ck / "taps" / job.name
        d.mkdir(parents=True, exist_ok=True)
        _atomic_savez(d / (f"{layer}.npz" if layer == "embed" else f"L{layer:03d}.npz"), **t)

    @staticmethod
    def _load_taps(ck: Path | None, mem: dict, job: Job, n_layers: int) -> "TapReader":
        return TapReader(ck / "taps" / job.name if ck is not None else None, mem.get(job.name, {}), n_layers)


class TapReader(Mapping):
    """{layer: {"h_in", "h_out", "xf", "idx"?}} of one job, read lazily (one layer at a time) from the checkpoint
    directory, or from memory. h_in of layer 0 is the (possibly perturbed) embedding, else h_out of layer - 1."""

    def __init__(self, d: Path | None, mem: dict, n_layers: int) -> None:
        self.d, self.mem, self.n = d, mem, n_layers

    def _raw(self, layer) -> dict:
        if self.d is None:
            return self.mem[layer]
        f = self.d / ("embed.npz" if layer == "embed" else f"L{layer:03d}.npz")
        with np.load(f) as z:
            return {k: np.array(z[k]) for k in z.files}

    def __getitem__(self, layer: int) -> dict:
        layer = int(layer)
        if not 0 <= layer < self.n:
            raise KeyError(layer)
        t = dict(self._raw(layer))
        t["h_in"] = self._raw("embed")["h"] if layer == 0 else self._raw(layer - 1)["h_out"]
        return t

    def __iter__(self):
        return iter(range(self.n))

    def __len__(self) -> int:
        return self.n
