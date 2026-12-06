"""AOT compile with persistent cache, memory admission, HLO admission and lazy compilation (group F, DESIGN §6.2).

- `configure_compile_cache(dir)`: persistent JAX compilation cache (default `/dev/shm/ergo/jax-cache`), min compile
  time 0, and (multi-host) every process writes its own entries: JAX only writes from process 0, but each host has its
  own /dev/shm, so the writer gate is lifted (LESSONS 3.13).
  The cache DIR is keyed by the launcher (`{root}/jax-cache-<key12>`, launch.py CC0); `jax_explain_cache_misses` is
  on, so every persistent-cache miss logs its module name and key (DR#24, PB xla-002/003).
- `install_compile_watch()`: counts backend compiles and cache hits, globally and per compiling thread (so
  `compile_program` records hits / misses per program); any compile after `mark_ready()` is a live compile
  (LESSONS 3.3, DR#15): logged with alarm=True and, with `mark_ready(fail_on_live_compile=True)` (serve mode without
  `runtime.allow_live_compile`), recorded as a failure (`live_compile_failure()`) and reported to `on_live_compile`
  so the engine fails closed (/health 503).
- `compile_program(...)`: lower -> compile -> memory admission (args + outputs + temp - alias <= usable - headroom,
  temp <= activation reserve) -> HLO admission (f32-dot lint, optional collective table, protected buffer copies,
  CC0 census: f32 reducers, no all-gather >= 4 MiB, rounding-op counts, donated state aliased) -> fatal compile-log
  scan ('Involuntary full rematerialization') -> receipt entry with compile seconds, cache hit/miss and census.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Mapping

from ergo_tpu.runtime import hlo_checks, observe

DEFAULT_CACHE_DIR = "/dev/shm/ergo/jax-cache"
LOG_SCAN_CAP_BYTES = 32 << 20             # per log file, newest bytes written during one compile

_watch = {"installed": False, "ready": False, "compiles": 0, "live_compiles": 0, "cache_hits": 0,
          "fail_on_live_compile": False, "failed": None}
_watch_lock = threading.Lock()
_on_live_compile = None                   # callback(reason) set by mark_ready (engine.fail -> /health 503)
_tls = threading.local()                  # per compiling thread: hits / compiles / miss keys (JAX fires the
                                          # monitoring events and the miss log in the thread that compiles)
_MISS_PREFIX = "PERSISTENT COMPILATION CACHE MISS"


class AdmissionError(RuntimeError):
    """A program was refused (memory or HLO admission)."""


def configure_compile_cache(cache_dir: str | None = None, *, all_hosts_write: bool = True,
                            explain_misses: bool = True) -> str | None:
    """Enable the persistent compile cache. `cache_dir=None` uses $JAX_COMPILATION_CACHE_DIR or the default; ""
    disables it (`--dump-hlo` launches: a cache hit produces no dump, DR#11). `explain_misses`: turn on
    `jax_explain_cache_misses` (each miss logs module + key at WARNING; the key lands in the program's receipt)."""
    import jax

    if cache_dir is None:
        cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", DEFAULT_CACHE_DIR)
    if not cache_dir:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    if explain_misses:
        jax.config.update("jax_explain_cache_misses", True)
        _install_miss_log_handler()
    if all_hosts_write:
        _patch_cache_write_all_processes()
    return cache_dir


class _MissKeyHandler(logging.Handler):
    """Collects 'PERSISTENT COMPILATION CACHE MISS for <module> with key <key>' per compiling thread."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:  # pragma: no cover
            return
        if msg.startswith(_MISS_PREFIX):
            keys = getattr(_tls, "miss_keys", None)
            if keys is not None:
                keys.append(msg[len(_MISS_PREFIX):].strip()[:240])


def _install_miss_log_handler() -> None:
    lg = logging.getLogger("jax._src.compiler")
    if not any(isinstance(h, _MissKeyHandler) for h in lg.handlers):
        lg.addHandler(_MissKeyHandler(level=logging.WARNING))


def _patch_cache_write_all_processes() -> None:
    try:
        from jax._src import compiler, distributed
    except Exception:  # pragma: no cover
        return
    orig = getattr(compiler, "_cache_write", None)
    if orig is None or getattr(orig, "_ergo_patched", False):
        return

    def _cache_write(*args, **kwargs):
        gs = distributed.global_state
        saved = getattr(gs, "process_id", 0)
        try:
            gs.process_id = 0          # per-host cache dir: every process writes its own copy
            return orig(*args, **kwargs)
        finally:
            gs.process_id = saved

    _cache_write._ergo_patched = True  # type: ignore[attr-defined]
    compiler._cache_write = _cache_write


def install_compile_watch(metrics: observe.Metrics | None = None) -> None:
    """Listen to JAX monitoring events: backend compiles and persistent-cache hits."""
    import jax

    metrics = metrics or observe.METRICS
    with _watch_lock:
        if _watch["installed"]:
            return
        _watch["installed"] = True

    def on_duration(event: str, duration: float, **kw) -> None:
        if event.endswith("backend_compile_duration"):
            _tls.compiles = getattr(_tls, "compiles", 0) + 1     # compile_or_get_cached: hits included
            reason = None
            with _watch_lock:
                _watch["compiles"] += 1
                live = _watch["ready"]
                if live:
                    _watch["live_compiles"] += 1
                    if _watch["fail_on_live_compile"] and _watch["failed"] is None:
                        reason = (f"live compile after ready ({round(duration, 3)} s; serve mode, "
                                  "runtime.allow_live_compile is off)")
                        _watch["failed"] = reason
                cb = _on_live_compile
            metrics.inc("ergo_backend_compiles_total")
            if live:
                metrics.inc("ergo_live_compiles_total")
                observe.log("live_compile", seconds=round(duration, 3), alarm=True, fatal=reason is not None)
            if reason is not None and cb is not None:
                try:
                    cb(reason)
                except Exception as e:  # pragma: no cover - the callback must not break JAX's compile path
                    observe.log("live_compile_callback_error", error=repr(e), alarm=True)

    def on_event(event: str, **kw) -> None:
        if event == "/jax/compilation_cache/cache_hits":
            _tls.hits = getattr(_tls, "hits", 0) + 1
            with _watch_lock:
                _watch["cache_hits"] += 1
            metrics.inc("ergo_compile_cache_hits_total")

    jax.monitoring.register_event_duration_secs_listener(on_duration)
    jax.monitoring.register_event_listener(on_event)


def mark_ready(*, fail_on_live_compile: bool = False, on_live_compile=None) -> None:
    """After this every backend compile is a live compile. `fail_on_live_compile` (serve mode unless
    `runtime.allow_live_compile`, PLAN CC0): the first one records a failure and calls `on_live_compile(reason)`."""
    global _on_live_compile
    with _watch_lock:
        _watch["ready"] = True
        _watch["fail_on_live_compile"] = bool(fail_on_live_compile)
        _on_live_compile = on_live_compile


def live_compile_failure() -> str | None:
    """The fail-closed reason recorded by a live compile after `mark_ready(fail_on_live_compile=True)`, else None."""
    with _watch_lock:
        return _watch["failed"]


def _reset_watch_for_tests() -> None:
    global _on_live_compile
    with _watch_lock:
        _watch.update(ready=False, fail_on_live_compile=False, failed=None, compiles=0, live_compiles=0, cache_hits=0)
        _on_live_compile = None


def watch_state() -> dict:
    with _watch_lock:
        return dict(_watch)


def memory_admission(stats, cfg) -> dict:
    """args + outputs + temp - alias <= usable - headroom; temp <= activation reserve. Returns the numbers."""
    rt = cfg.runtime
    if stats is None:
        return {"available": False}
    arg = int(stats.argument_size_in_bytes)
    out = int(stats.output_size_in_bytes)
    tmp = int(stats.temp_size_in_bytes)
    alias = int(stats.alias_size_in_bytes)
    total = arg + out + tmp - alias
    budget = rt.hbm_usable_bytes - rt.hbm_headroom_bytes
    info = {"available": True, "argument": arg, "output": out, "temp": tmp, "alias": alias, "total": total,
            "budget": budget}
    if total > budget:
        raise AdmissionError(f"memory admission: {total} B > usable - headroom {budget} B ({info})")
    if tmp > rt.activation_reserve_bytes:
        raise AdmissionError(f"memory admission: temp {tmp} B > activation reserve {rt.activation_reserve_bytes} B")
    return info


def hbm_sum_admission(compiled: Mapping[str, Any], cfg) -> dict:
    """HBM SUM over every resident program (PLAN B5 / §5 DR#6): the programs share the weights + state buffers and run
    one at a time, but every executable's code stays resident. Estimate [E]: max(args + outputs - alias) + max(temp)
    + sum(generated code) <= usable - headroom, else AdmissionError (fail closed before READY)."""
    rows = {}
    for name, exe in compiled.items():
        try:
            st = exe.memory_analysis()
        except Exception:  # pragma: no cover - backend without memory stats
            st = None
        if st is None:
            continue
        rows[name] = {"io": int(st.argument_size_in_bytes) + int(st.output_size_in_bytes)
                      - int(st.alias_size_in_bytes),
                      "temp": int(st.temp_size_in_bytes),
                      "code": int(getattr(st, "generated_code_size_in_bytes", 0) or 0)}
    if not rows:
        return {"available": False, "programs": sorted(compiled)}
    io, tmp = max(r["io"] for r in rows.values()), max(r["temp"] for r in rows.values())
    code = sum(r["code"] for r in rows.values())
    rt = cfg.runtime
    budget = rt.hbm_usable_bytes - rt.hbm_headroom_bytes
    info = {"available": True, "programs": sorted(rows), "io_max": io, "temp_max": tmp, "code_sum": code,
            "total": io + tmp + code, "budget": budget, "label": "E"}
    if info["total"] > budget:
        raise AdmissionError(f"HBM sum admission: {info['total']} B > usable - headroom {budget} B over "
                             f"{len(rows)} resident programs ({info})")
    return info


def _log_sources() -> list[str]:
    """Files this process's compiler messages land in: stderr when it is a regular file (the worker's rank log via
    the tmux wrapper's redirect) and libtpu's glog files for this pid under $TPU_LOG_DIR."""
    out = []
    try:
        p = os.path.realpath(os.readlink("/proc/self/fd/2"))
        if os.path.isfile(p):
            out.append(p)
    except OSError:
        pass
    d = os.environ.get("TPU_LOG_DIR")
    if d and os.path.isdir(d):
        pid = str(os.getpid())
        for f in sorted(os.listdir(d)):
            if f.endswith("." + pid) or f".{pid}." in f:
                out.append(os.path.join(d, f))
    return out


def _log_sizes() -> dict[str, int]:
    sizes = {}
    for f in _log_sources():
        try:
            sizes[f] = os.path.getsize(f)
        except OSError:
            pass
    return sizes


def _log_text_since(before: dict[str, int], cap: int = LOG_SCAN_CAP_BYTES) -> str:
    parts = []
    for f in _log_sources():
        try:
            end = os.path.getsize(f)
            start = before.get(f, 0)
            if end <= start:
                continue
            start = max(start, end - cap)
            with open(f, "rb") as fh:
                fh.seek(start)
                parts.append(fh.read(end - start).decode("utf-8", "replace"))
        except OSError:
            continue
    return "\n".join(parts)


def _per_device_bytes(x) -> int:
    shape = tuple(getattr(x, "shape", ()) or ())
    dtype = getattr(x, "dtype", None)
    if dtype is None:
        return 0
    sh = getattr(x, "sharding", None)
    if sh is not None and hasattr(sh, "shard_shape"):
        try:
            shape = tuple(sh.shard_shape(shape))
        except Exception:  # pragma: no cover - e.g. a sharding that cannot split this shape
            pass
    n = 1
    for d in shape:
        n *= int(d)
    import numpy as np
    return n * np.dtype(dtype).itemsize


def _donated_leaves(args, idx) -> list:
    import jax
    return [leaf for i in idx for leaf in jax.tree_util.tree_leaves(args[i])]


def _lowered_rounding(name: str, spec: Mapping, lowered_text: str | None, text: str) -> dict:
    """audit 2026-12-03 #13: the lowered `stablehlo.reduce_precision` count vs the program's pin
    (programs.rounding_spec: {"key", "expected", "assert", "why"}), plus the COMPILED `reduce-precision` count vs the
    lowered one: XLA may fuse / duplicate a rounding (compiled >= lowered on every CPU program, measured 2026-12-03) but
    must not drop one (PB compiler-xla-compile/007: XLA:TPU folded plain convert pairs; `compiled_ok` False = the
    optimizer elided a rounding the lowered program had). Asserted pin: a different lowered count or compiled < lowered
    raises (DR#10). Record-only: observed always recorded, a pin mismatch or compiled < lowered is logged with
    alarm=True."""
    n = hlo_checks.count_lowered_rounding(lowered_text or "")
    exp = spec.get("expected")
    compiled = hlo_checks.count_ops(text, ("reduce-precision",))["reduce-precision"]
    out = {"key": list(spec.get("key") or ()), "lowered": n, "expected": exp, "asserted": bool(spec.get("assert")),
           "why": spec.get("why"), "compiled": compiled, "compiled_ok": compiled >= n,
           "match": None if exp is None else n == int(exp)}
    if exp is not None and n != int(exp):
        if out["asserted"]:
            raise hlo_checks.HloAdmissionError(f"rounding census failed: {n} lowered reduce_precision ops, pinned "
                                               f"{exp} for {out['key']} (a rounding point was lost or added, DR#10)")
        observe.log("rounding_census_mismatch", program=name, alarm=True, **out)
    if not out["compiled_ok"]:
        if out["asserted"] and exp is not None:
            raise hlo_checks.HloAdmissionError(f"rounding census failed: {compiled} compiled reduce-precision ops < "
                                               f"{n} lowered for {out['key']} (the optimizer dropped a rounding, DR#10)")
        observe.log("rounding_census_compiled_drop", program=name, alarm=True, **out)
    return out


def _check_census(name: str, census: Mapping, text: str, summary: list[dict], args, stats,
                  lowered_text: str | None = None) -> dict:
    """CC0 census assertions; `census` keys (all optional; the f32-reducer and all-gather rules are on by default
    once a census is given): collectives (= expected_collectives), reducer_f32 (bool, default True),
    max_all_gather_bytes (default 4 MiB, None = off), rounding (a programs.rounding_spec dict {"key", "expected",
    "assert", "why"} checked on the LOWERED text, or {op: n | (lo, hi) | {min, max}} on the compiled text),
    donated_args (positional indices of `args` that must be aliased: KV state, DR#6)."""
    info = {}
    rnd = census.get("rounding")
    rounding_asserted = bool(rnd)
    if census.get("collectives") is not None:
        hlo_checks.check_collectives(summary, census["collectives"])
    if census.get("reducer_f32", True):
        hlo_checks.check_reducer_dtypes(summary)
    mag = census.get("max_all_gather_bytes", hlo_checks.MAX_ALL_GATHER_BYTES)
    if mag is not None:
        hlo_checks.check_all_gather_bytes(summary, int(mag))
    if isinstance(rnd, Mapping) and "expected" in rnd:
        info["rounding"] = _lowered_rounding(name, rnd, lowered_text, text)
        rounding_asserted = info["rounding"]["asserted"] and info["rounding"]["expected"] is not None
    elif rnd:
        hlo_checks.check_op_counts(hlo_checks.count_ops(text, tuple(rnd)), rnd)
    if census.get("donated_args"):
        leaves = _donated_leaves(args, census["donated_args"])
        need = sum(_per_device_bytes(x) for x in leaves)
        alias = None if stats is None else int(stats.alias_size_in_bytes)
        n_alias = len(hlo_checks.aliased_params(text)) if "input_output_alias" in text else None
        hlo_checks.check_donation(alias, need, n_aliased=n_alias, n_donated=len(leaves))
        info["donated"] = {"leaves": len(leaves), "bytes": need, "alias_bytes": alias}
    info["asserted"] = sorted(k for k in ("collectives", "donated_args") if census.get(k)) + (
        ["rounding"] if rounding_asserted else []) + (
        ["reducer_f32"] if census.get("reducer_f32", True) else []) + (["max_all_gather_bytes"] if mag else [])
    return info


def compile_program(name: str, fn, *args, cfg, receipts=None, expected_collectives: Mapping | None = None,
                    protected_buffers=(), lint_dots: bool = True, admit_memory: bool = True,
                    census: Mapping | None = None, scan_compile_log: bool = True) -> Any:
    """lower(...).compile(); memory_analysis admission (args + outputs + temp - alias <= usable - headroom);
    hlo_checks admission; records compile time, cache hit/miss and the observed census in the run receipt.
    Returns the compiled executable.

    `fn` is a jitted function; `args` are concrete arrays or `jax.ShapeDtypeStruct`s with shardings.
    `census` (PLAN CC0, every startup program): see `_check_census`; `expected_collectives` is the same as
    `census["collectives"]` (kept for existing callers). `scan_compile_log`: 'Involuntary full rematerialization' in
    this process's compile log during the compile -> AdmissionError (DR#15; with parallel compiles a concurrent
    program's line can be attributed here too, which only fails closed earlier)."""
    t0 = time.perf_counter()
    lowered = fn.lower(*args)
    t1 = time.perf_counter()
    want_rounding = census is not None and isinstance(census.get("rounding"), Mapping)
    ltext = lowered.as_text() if (lint_dots or want_rounding) else None
    if lint_dots:
        try:
            hlo_checks.check_dot_precision(ltext)
        except hlo_checks.HloAdmissionError as e:
            raise AdmissionError(f"{name}: {e}") from e
    log_before = _log_sizes() if scan_compile_log else {}
    h0, c0 = getattr(_tls, "hits", 0), getattr(_tls, "compiles", 0)
    _tls.miss_keys = []
    try:
        compiled = lowered.compile()
        miss_keys = list(_tls.miss_keys)
    finally:
        _tls.miss_keys = None
    t2 = time.perf_counter()
    hits, compiles = getattr(_tls, "hits", 0) - h0, getattr(_tls, "compiles", 0) - c0
    try:
        stats = compiled.memory_analysis()
    except Exception:  # pragma: no cover - backend without memory stats
        stats = None
    mem = memory_admission(stats, cfg) if admit_memory else {"available": stats is not None}
    text = compiled.as_text() or ""
    summary = hlo_checks.collective_summary(text)
    observed = hlo_checks.census(text, summary)
    try:
        if scan_compile_log:
            hlo_checks.check_compile_log(_log_text_since(log_before))
        if expected_collectives is not None:
            hlo_checks.check_collectives(summary, expected_collectives)
        if census is not None:
            observed.update(_check_census(name, census, text, summary, args, stats, lowered_text=ltext))
        if protected_buffers:
            hlo_checks.check_no_weight_copies(text, protected_buffers)
    except hlo_checks.HloAdmissionError as e:
        # S3: the observed collective counts go to the log AND the receipt, so a fail-closed census can be turned
        # into a `spec.collective_table` override from the receipt (scripts/spec_census_table.py) without a re-run
        seen = hlo_checks.summarize(summary)
        observe.log("census_failed", program=name, error=str(e)[:500], collectives=seen, alarm=True)
        if receipts is not None:
            receipts.add_program(name, {"census_failed": str(e)[:2000], "collectives": seen,
                                        "compile_s": round(time.perf_counter() - t1, 4), "label": "M"})
            try:
                receipts.write()
            except Exception:  # noqa: BLE001 - never mask the admission error
                pass
        raise AdmissionError(f"{name}: {e}") from e
    # JAX's backend_compile_duration event wraps compile_or_get_cached: it fires for hits too
    cache = {"hits": hits, "misses": max(compiles - hits, 0), "miss_keys": miss_keys[:4],
             "watch": watch_state()["installed"]}
    info = {"lower_s": round(t1 - t0, 4), "compile_s": round(t2 - t1, 4), "memory": mem,
            "collectives": hlo_checks.summarize(summary), "census": observed, "cache": cache, "label": "M"}
    observe.log("compiled", program=name, **info)
    if receipts is not None:
        receipts.add_program(name, info)
    return compiled
