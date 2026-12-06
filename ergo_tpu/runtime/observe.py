"""Observability (group F, BRIEF): structured JSON logs per host, run receipts, phase timers, metrics registry
(Prometheus text for /metrics), optional jax.profiler capture. Artifacts under /dev/shm/ergo/runs/<run_id>/.

Imports no JAX at module level. Every log line is one JSON object: {"ts", "event", "rank", "run_id", ...fields}.
Performance numbers in receipts carry a label ("M" measured / "E" estimate / "U" untested) where they are claims.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, TextIO

_lock = threading.RLock()        # reentrant: the worker's SIGTERM handler logs from the main thread
_ctx: dict[str, Any] = {"rank": None, "run_id": None}
_sinks: list[TextIO] = []


def configure(*, rank: int | None = None, run_id: str | None = None, log_path: str | Path | None = None,
              stream: TextIO | None = None) -> None:
    """Set the per-process context and sinks (stdout by default; plus a JSONL file when `log_path` is given)."""
    with _lock:
        if rank is not None:
            _ctx["rank"] = rank
        if run_id is not None:
            _ctx["run_id"] = run_id
        _sinks.clear()
        _sinks.append(stream or sys.stdout)
        if log_path is not None:
            p = Path(log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            _sinks.append(open(p, "a", encoding="utf-8", buffering=1))


def _json_default(o: Any):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:  # pragma: no cover
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def log(event: str, **fields) -> None:
    rec = {"ts": round(time.time(), 6), "event": event, **{k: v for k, v in _ctx.items() if v is not None}, **fields}
    line = json.dumps(rec, default=_json_default, separators=(",", ":"))
    with _lock:
        sinks = _sinks or [sys.stdout]
        for s in sinks:
            try:
                s.write(line + "\n")
                s.flush()
            except Exception:  # pragma: no cover - never let logging kill the engine
                pass


class PhaseTimer:
    """Context manager: `with PhaseTimer("load", receipt=r): ...` logs `phase` and records seconds in the receipt."""

    def __init__(self, name: str, *, receipt: "Receipt | None" = None, metrics: "Metrics | None" = None,
                 quiet: bool = False) -> None:
        self.name = name
        self.receipt = receipt
        self.metrics = metrics
        self.quiet = quiet
        self.t0 = 0.0
        self.seconds: float | None = None

    def __enter__(self) -> "PhaseTimer":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.seconds = time.perf_counter() - self.t0
        if self.receipt is not None:
            self.receipt.add_timing(self.name, self.seconds)
        if self.metrics is not None:
            self.metrics.observe("ergo_phase_seconds", self.seconds, phase=self.name)
        if not self.quiet:
            log("phase", phase=self.name, seconds=round(self.seconds, 6), ok=exc_type is None, label="M",
                hbm=hbm_snapshot())


def hbm_snapshot() -> dict:
    """Live HBM of this host's devices (max over local chips) + the live jax arrays held by Python. Never raises.
    Added after L3 (2026-12-03) OOMed with ~7-8 GB/chip unaccounted and no per-phase memory in the logs."""
    try:
        import jax
        stats = [d.memory_stats() or {} for d in jax.local_devices()]
        out = {k: max(int(s.get(k, 0)) for s in stats)
               for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit", "largest_free_block_bytes")}
        out["min_bytes_in_use"] = min(int(s.get("bytes_in_use", 0)) for s in stats)
        arrs = jax.live_arrays()
        dev0 = jax.local_devices()[0]
        per = 0
        for a in arrs:
            try:
                for sh in a.addressable_shards:
                    if sh.device == dev0:
                        per += sh.data.nbytes
            except Exception:
                pass
        out["live_arrays"] = len(arrs)
        out["live_array_bytes_dev0"] = per
        return out
    except Exception as e:                      # observability must never break a run
        return {"error": repr(e)[:200]}


class Metrics:
    """Tiny thread-safe registry: counters, gauges and summaries (sum + count), rendered as Prometheus text."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple, float] = {}
        self._gauges: dict[tuple, float] = {}
        self._sums: dict[tuple, list[float]] = {}

    @staticmethod
    def _key(name: str, labels: dict) -> tuple:
        return (name, tuple(sorted(labels.items())))

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            k = self._key(name, labels)
            self._counters[k] = self._counters.get(k, 0.0) + value

    def set(self, name: str, value: float, **labels) -> None:
        with self._lock:
            self._gauges[self._key(name, labels)] = float(value)

    def observe(self, name: str, value: float, **labels) -> None:
        with self._lock:
            e = self._sums.setdefault(self._key(name, labels), [0.0, 0.0])
            e[0] += value
            e[1] += 1

    def get(self, name: str, **labels) -> float | None:
        k = self._key(name, labels)
        with self._lock:
            if k in self._counters:
                return self._counters[k]
            if k in self._gauges:
                return self._gauges[k]
            if k in self._sums:
                return self._sums[k][0]
        return None

    @staticmethod
    def _fmt(name: str, labels: tuple) -> str:
        if not labels:
            return name
        inner = ",".join(f'{k}="{str(v).replace(chr(34), chr(39))}"' for k, v in labels)
        return f"{name}{{{inner}}}"

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            seen: set[str] = set()
            for kind, table in (("counter", self._counters), ("gauge", self._gauges)):
                for (name, labels), v in sorted(table.items()):
                    if name not in seen:
                        lines.append(f"# TYPE {name} {kind}")
                        seen.add(name)
                    lines.append(f"{self._fmt(name, labels)} {v:g}")
            for (name, labels), (s, n) in sorted(self._sums.items()):
                if name not in seen:
                    lines.append(f"# TYPE {name} summary")
                    seen.add(name)
                lines.append(f"{self._fmt(name + '_sum', labels)} {s:g}")
                lines.append(f"{self._fmt(name + '_count', labels)} {n:g}")
        return "\n".join(lines) + "\n"


METRICS = Metrics()     # process-wide registry served at /metrics

# SPEC-DECODE §7 metrics (runtime/engine.py `_spec_account`), exported at /metrics with the rest
SPEC_METRICS = ("ergo_spec_calls_total", "ergo_spec_rounds_total", "ergo_spec_drafted_tokens_total",
                "ergo_spec_accepted_tokens_total", "ergo_spec_emitted_per_round", "ergo_spec_accept_by_position",
                "ergo_spec_round_seconds", "ergo_spec_call_seconds", "ergo_spec_tokens_per_second",
                "ergo_spec_mode_switches_total", "ergo_spec_backoff_total", "ergo_spec_acceptance_collapse_total",
                "ergo_spec_residual_fallback_total")


def spec_stats_summary(stats) -> dict:
    """One lane's spec_stats row (int [K+1], histogram of tau = accepted drafts per round) -> {"rounds", "drafted",
    "accepted", "L" (= accepted / rounds + 1, the acceptance length), "emitted_hist" {n: rounds emitting n tokens before
    any stop cut}, "accept_by_position" [K] (rounds whose draft k was accepted)}."""
    import numpy as _np
    st = _np.asarray(stats, _np.int64).reshape(-1)
    k = st.shape[0] - 1
    rounds = int(st.sum())
    acc = int((_np.arange(k + 1) * st).sum())
    by_pos = [int(st[j:].sum()) for j in range(1, k + 1)]
    return {"rounds": rounds, "drafted": rounds * k, "accepted": acc, "L": (acc / rounds + 1.0) if rounds else None,
            "emitted_hist": {t + 1: int(st[t]) for t in range(k + 1) if st[t]}, "accept_by_position": by_pos}


class Receipt:
    """Run receipt (config, commit, versions, env, timings, HBM report, compile times, HLO admission summary)."""

    def __init__(self, run_id: str, rank: int, root: str | Path | None = None) -> None:
        self.run_id = run_id
        self.rank = rank
        self.root = Path(root) if root is not None else None
        self.data: dict[str, Any] = {"run_id": run_id, "rank": rank, "started": time.time(), "timings": {},
                                     "programs": {}, "env": env_fingerprint()}
        # the startup compile thread (audit #8) adds programs while the main thread may write the receipt
        self._lock = threading.RLock()

    def add_timing(self, name: str, seconds: float) -> None:
        with self._lock:
            self.data["timings"][name] = round(seconds, 6)

    def add_program(self, name: str, info: dict) -> None:
        with self._lock:
            self.data["programs"][name] = info

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self.data[key] = value

    def write(self) -> Path | None:
        if self.root is None:
            return None
        with self._lock:
            text = json.dumps(self.data, default=_json_default, indent=1)
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.root / f"receipt.rank{self.rank}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
        return p


def env_fingerprint() -> dict[str, str]:
    """Effective environment relevant to the run (LESSONS 3.7): ERGO_*, XLA_*, LIBTPU_*, JAX_*, TPU_*, CLOUD_TPU_*,
    MEGASCALE_* and TMPDIR with values, plus `_names`: the names of every variable the process inherited."""
    keep = ("ERGO_", "XLA_", "LIBTPU_", "JAX_", "TPU_", "CLOUD_TPU_", "MEGASCALE_")
    env = {k: v for k, v in os.environ.items() if k.startswith(keep) or k == "TMPDIR"}
    env["_names"] = ",".join(sorted(os.environ))      # every inherited variable NAME (values only for the above)
    return dict(sorted(env.items()))


@contextlib.contextmanager
def maybe_profile(out_dir: str | Path | None):
    """`--profile`: capture a jax.profiler (xprof) trace into out_dir; no-op when out_dir is None."""
    if out_dir is None:
        yield
        return
    import jax
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    jax.profiler.start_trace(str(out_dir))
    try:
        yield
    finally:
        jax.profiler.stop_trace()
        log("profile_written", path=str(out_dir))
