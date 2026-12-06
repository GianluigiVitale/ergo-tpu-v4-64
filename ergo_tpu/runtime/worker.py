"""Per-host main (group F, DESIGN §8): distributed init -> build_mesh -> load_weights -> AOT compile (startup set)
-> init_state -> rank 0: engine + HTTP server; others: follow. Modes serve | gate:<name> | bench.

    python -u -m ergo_tpu.runtime.worker --run /dev/shm/ergo/runs/<run_id>/run.json [--mode serve|bench|gate:<n>]

run.json (written by the launcher, `ergo_tpu.launcher.launch.make_run`):
  run_id, commit, mode, num_processes, coordinator,
  model:   {source: "gs://..."|"local:/dir", config: optional path (default: <source>/config.json),
            tokenizer_dir, verify, shm_cache, layers}
  runtime: RuntimeConfig overrides (JSON; tuples as lists)
  server:  {host, port, api_key_file}
  paths:   {root, run_dir, compile_cache}
  bench:   {prompt_len, max_new_tokens, concurrency, requests, temperature}
  artifacts: {upload: "gs://YOUR_BUCKET/ergo-tpu/runs/" | null}  (absent/null: no upload; local runs, tests)

At exit every rank copies its run dir (receipt, logs, preflight report, load manifest, bench/gate JSON) to
<upload>/<run_id>/rank<N>/ (best effort, bucket-guarded, `gcloud storage cp`; /dev/shm is volatile). Under `ergo launch`
(`ERGO_ARTIFACTS_UPLOAD=wrapper`) the tmux shell wrapper does it with `--upload-only` AFTER this process exited, so the
upload also happens after SIGKILL or a JAX coordination-service quick exit; the in-process upload is then skipped.

Signals (review fix): SIGTERM / SIGHUP raise `WorkerTerminated` in the main thread (once; ignored during teardown), so
`ergo stop` and earlyoom (SIGTERM first) run the normal error path: abort key for the peers, engine.stop() on rank 0
(publishes `shutdown`), final receipt. uvicorn captures SIGTERM while serving, shuts down within
`server.graceful_shutdown_s` (default 10 s, open SSE streams included) and re-raises the signal to this handler.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

from ergo_tpu.runtime import observe

DEFAULT_ROOT = "/dev/shm/ergo"
ARTIFACTS_ALLOWED_PREFIX = "gs://YOUR_BUCKET/ergo-tpu/runs/"
UPLOAD_TIMEOUT_S = 600.0


class GateUnavailable(RuntimeError):
    pass


class WorkerTerminated(RuntimeError):
    """SIGTERM / SIGHUP turned into an exception in the main thread (normal error path: abort key, receipt)."""


class ApiKeyError(RuntimeError):
    pass


_SIGNAL_STATE = {"raised": False, "teardown": False}
GRACEFUL_SHUTDOWN_S = 10


def _on_terminate(signum, frame):  # noqa: ARG001
    observe.log("signal", signum=int(signum), teardown=_SIGNAL_STATE["teardown"], repeated=_SIGNAL_STATE["raised"])
    if _SIGNAL_STATE["raised"] or _SIGNAL_STATE["teardown"]:
        return                        # one exception only; never interrupt the receipt / upload in `finally`
    _SIGNAL_STATE["raised"] = True
    raise WorkerTerminated(f"signal {int(signum)}")


def install_signal_handlers() -> list[int]:
    """SIGTERM (+ SIGHUP where it exists) -> WorkerTerminated. Main thread only (Python rule). Returns the signals."""
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread():
        return []
    sigs = [signal.SIGTERM] + ([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])
    for sg in sigs:
        signal.signal(sg, _on_terminate)
    _SIGNAL_STATE.update(raised=False, teardown=False)
    return [int(x) for x in sigs]


def gate_path(name: str) -> Path:
    import re
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise GateUnavailable(f"bad gate name {name!r}")
    return Path(__file__).resolve().parents[2] / "scripts" / "tpu" / f"{name}.py"


def load_gate(name: str):
    """Import scripts/tpu/<name>.py and check it defines `run_gate(ctx)`. Called BEFORE distributed init / the
    weight load, so `--mode gate:<x>` with a missing or unimplemented gate fails in seconds, not after a 94 GB load."""
    import importlib.util
    path = gate_path(name)
    if not path.is_file():
        raise GateUnavailable(f"no gate script {path}")
    spec = importlib.util.spec_from_file_location(f"ergo_gate_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    if not callable(getattr(mod, "run_gate", None)):
        raise GateUnavailable(f"gate {name!r} ({path.name}) has no run_gate(ctx): it cannot run under "
                              "`ergo launch --mode gate:<name>`")
    return mod


def gate_preflight(mod, run: dict) -> None:
    """The gate module's own fail-fast check (e.g. gate:ladder imports every step module), before any load."""
    fn = getattr(mod, "preflight", None)
    if callable(fn):
        try:
            fn(run)
        except GateUnavailable:
            raise
        except Exception as e:  # noqa: BLE001  (a bad gate spec must stop the run before the 94 GB load)
            raise GateUnavailable(f"gate preflight failed: {e}") from e


def gate_startup_keys(mod, cfg, run: dict) -> list[list]:
    """[kind, arg] program keys the gate needs (`startup_programs(cfg, gate_spec)` of the gate module, B5)."""
    fn = getattr(mod, "startup_programs", None) if mod is not None else None
    return [list(k) for k in fn(cfg, dict(run.get("gate") or {}))] if callable(fn) else []


def compile_programs(programs, weights, state, keys, cfg, mesh) -> list[str]:
    """AOT-compile production programs by key (prefill / decode / score [arg] = chunk or bucket; check_replicas) with
    abstract inputs, like compile_startup, so the gate never live-compiles them. Returns the program names.
    Admission is per program (compile_program); the worker then checks the HBM SUM (compile.hbm_sum_admission)."""
    import numpy as np
    from ergo_tpu.runtime import programs as pg
    done = []
    for kind, arg in keys:
        if kind == "prefill":
            programs.prefill[int(arg)].compile(weights, state, pg.abstract_prefill_input(cfg, mesh, int(arg)))
        elif kind == "decode":
            programs.decode[int(arg)].compile(weights, state, pg.abstract_decode_input(cfg, mesh, int(arg)))
        elif kind == "score":
            programs.score[int(arg)].compile(weights, state, pg.abstract_prefill_input(cfg, mesh, int(arg)),
                                             pg._sds(mesh, (int(arg),), np.int32))
        elif kind == "spec_decode":
            programs.spec_decode[int(arg)].compile(weights, state, pg.abstract_spec_input(cfg, mesh, int(arg)))
        elif kind == "check_replicas":
            programs.check_replicas.compile(weights, state)
        else:
            raise ValueError(f"unknown program kind {kind!r}")
        done.append(kind if arg is None else f"{kind}_{arg}")
    return done


def resolve_preset(run: dict, preset: str | None, mode: str) -> dict:
    """run with `preset` (worker --preset) or its recorded `runtime_preset` (launch --preset) applied to
    run.runtime and checked against `mode`: e.g. serve-buckets in a gate:* mode raises ValueError (the correctness
    startup set stays the RuntimeConfig default, DR#6). Two different presets raise too."""
    from ergo_tpu.config import apply_runtime_preset
    have = run.get("runtime_preset")
    if preset is not None and have is not None and preset != have:
        raise ValueError(f"--preset {preset!r} != run.json runtime_preset {have!r}")
    name = preset or have
    if name is None:
        return run
    return dict(run, runtime=apply_runtime_preset(run.get("runtime"), name, mode), runtime_preset=name)


def _program_by_key(programs, kind: str, arg):
    if kind == "check_replicas":
        return programs.check_replicas
    return {"prefill": programs.prefill, "decode": programs.decode, "score": programs.score}[kind][int(arg)]


def _layout_mismatches(compiled, weights, state, name: str, limit: int = 4) -> list[str]:
    """Input layouts the executable expects for (weights, state) vs the concrete arrays' layouts (the dead end of
    PB dummy-input-precompile: an executable built for other layouts). Unknown / unavailable -> []."""
    import jax
    try:
        fmts = compiled.input_formats[0]
        conc = jax.tree_util.tree_leaves((weights, state))
        exp = jax.tree_util.tree_leaves((fmts[0], fmts[1]), is_leaf=lambda x: x is None or hasattr(x, "layout"))
    except Exception:  # noqa: BLE001 - backend / version without formats: the aval + sharding check still ran
        return []
    if len(exp) != len(conc):
        return []
    out = []
    for i, (f, x) in enumerate(zip(exp, conc)):
        lay = getattr(f, "layout", None)
        if lay is None or not hasattr(lay, "major_to_minor"):
            continue                      # pruned argument or an AUTO / default layout spec
        try:
            got = x.format.layout
        except Exception:  # noqa: BLE001
            continue
        if got is not None and got != lay:
            out.append(f"{name} arg leaf {i}: layout {got} != compiled {lay}")
            if len(out) >= limit:
                break
    return out


class HostMemoryError(RuntimeError):
    """Host RAM fell under the floor while the startup compile overlapped the load (DONT-REPEAT #8)."""


def _self_rss_gb(path: str = "/proc/self/status") -> float | None:
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return round(int(ln.split()[1]) * 1024 / 1e9, 2)
    except Exception:  # noqa: BLE001 - not Linux / unreadable
        return None
    return None


class HostMemWatch:
    """DONT-REPEAT #8 guard for `runtime.aot_compile_during_load` (an XLA compile overlapping the weight load):
    samples MemAvailable (/proc/meminfo) and this process's RSS every `period_s` in a daemon thread. MemAvailable <
    `floor_frac` * MemTotal trips it once (alarm row `aot_mem_low`); the main thread then raises HostMemoryError at
    its next `check()` (each load group, the join loop), so the worker exits (worker_error) before the host freezes.
    `aot_mem` rows every ~30 s; `stop()` returns the summary for the receipt (min MemAvailable, max RSS) [M].
    Unreadable /proc (CPU tests on Windows) -> samples None, never trips."""

    def __init__(self, floor_frac: float, period_s: float = 2.0, *, reader=None, rss_reader=None) -> None:
        import threading
        if reader is None:
            from ergo_tpu.launcher.remote.preflight import meminfo as reader
        self.floor_frac, self.period_s = float(floor_frac), max(0.01, float(period_s))
        self._read, self._rss = reader, (rss_reader or _self_rss_gb)
        self.samples = 0
        self.mem_total_gb: float | None = None
        self.min_avail_gb: float | None = None
        self.max_rss_gb: float | None = None
        self.tripped: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ergo-aot-mem-watch", daemon=True)

    def sample(self) -> None:
        mi, rss = self._read(), self._rss()
        self.samples += 1
        if rss is not None:
            self.max_rss_gb = rss if self.max_rss_gb is None else max(self.max_rss_gb, rss)
        if not mi:
            return
        avail, total = float(mi["mem_available_gb"]), float(mi["mem_total_gb"])
        self.mem_total_gb = total
        self.min_avail_gb = avail if self.min_avail_gb is None else min(self.min_avail_gb, avail)
        floor = self.floor_frac * total
        if self.tripped is None and avail < floor:
            self.tripped = (f"host MemAvailable {avail} GB < {self.floor_frac:.0%} of MemTotal {total} GB "
                            f"({floor:.1f} GB) while the startup compile overlaps the load (DONT-REPEAT #8)")
            observe.log("aot_mem_low", alarm=True, fatal=True, mem_available_gb=avail, mem_total_gb=total,
                        rss_gb=rss, msg=self.tripped)

    def _run(self) -> None:
        every = max(1, int(round(30.0 / self.period_s)))
        while not self._stop.is_set():
            try:
                self.sample()
            except Exception as e:  # noqa: BLE001 - the watch must never break the run
                observe.log("aot_mem_watch_error", error=repr(e)[:200])
            if self.samples % every == 1:
                observe.log("aot_mem", **self.summary())
            self._stop.wait(self.period_s)

    def start(self) -> "HostMemWatch":
        self._thread.start()
        return self

    def check(self) -> None:
        if self.tripped is not None:
            raise HostMemoryError(self.tripped)

    def summary(self) -> dict:
        return {"samples": self.samples, "mem_total_gb": self.mem_total_gb, "mem_available_min_gb": self.min_avail_gb,
                "rss_max_gb": self.max_rss_gb, "floor_frac": self.floor_frac, "tripped": self.tripped, "label": "M"}

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(5.0)
        return self.summary()


def aot_mem_preflight(cfg, reader=None) -> dict | None:
    """`aot_compile_during_load` start rule (DONT-REPEAT #8): MemAvailable < `runtime.aot_min_mem_available_gb` ->
    {reason...} (the worker compiles serially after the load instead); readable and enough, or unreadable -> None."""
    if reader is None:
        from ergo_tpu.launcher.remote.preflight import meminfo as reader
    mi = reader()
    need = float(cfg.runtime.aot_min_mem_available_gb)
    if mi and float(mi["mem_available_gb"]) < need:
        return {"reason": f"MemAvailable {mi['mem_available_gb']} GB < aot_min_mem_available_gb {need} GB: "
                          "serial compile after the load", "meminfo": mi}
    return None


def aot_load_hbm_note(bg, hbm: dict | None, cfg) -> dict:
    """The load's HBM snapshot includes the AOT executables (code) compiled so far: label it, and alarm when the
    load peak left less than `hbm_headroom_bytes` free (the load peak is otherwise not admitted) [M]/[E]."""
    hs = bg.hbm_sum or {}
    out = {"compile_running_during_load": True, "compile_done_at_snapshot": bg.done(),
           "code_sum_bytes": hs.get("code_sum"), "hbm_sum_total": hs.get("total"),
           "weights_total_est": int(cfg.hbm_report()["weights_total"]), "label": "E"}
    try:
        peak, limit = int(hbm["peak_bytes_in_use"]), int(hbm["bytes_limit"])
    except Exception:  # noqa: BLE001 - snapshot error / CPU without memory stats
        return out
    if limit > 0:
        out["peak_free_bytes"] = limit - peak
        if limit - peak < cfg.runtime.hbm_headroom_bytes:
            out["low_headroom"] = True
            observe.log("aot_load_hbm_low", alarm=True, peak_bytes_in_use=peak, bytes_limit=limit,
                        headroom_bytes=cfg.runtime.hbm_headroom_bytes, code_sum_bytes=hs.get("code_sum"))
    return out


class BackgroundStartupCompile:
    """Audit 2026-12-03 #8 (`runtime.aot_compile_during_load`): compile the startup set (+ the gate / serve keys) from
    ABSTRACT weights and state in a background thread while the main thread loads the weights. Each program still
    goes through compile.compile_program (memory + HLO admission, census, receipt) and keeps its executable in
    `Program.compiled`, which is the one every later call runs (a Compiled never recompiles).
    `join(weights, state)` (main thread, after the load): waits, re-raises a compile / admission error (the worker
    then reports worker_error, as with the serial compile), and checks the concrete trees against the abstract specs
    (shape, dtype, weak type, sharding, compiled input layouts). Any mismatch -> the executables are discarded and the
    caller compiles the old way (`used` False, alarm logged); an AOT executable would refuse those arguments."""

    def __init__(self, programs, cfg, mesh, weights_abs, state_abs, keys) -> None:
        import threading
        self.programs, self.cfg, self.mesh = programs, cfg, mesh
        self.weights_abs, self.state_abs = weights_abs, state_abs
        self.keys = [list(k) for k in keys]
        self.names: list[str] = []
        self.error: BaseException | None = None
        self.seconds: float | None = None
        self.hbm_sum: dict | None = None
        self._t0 = 0.0
        self._thread = threading.Thread(target=self._run, name="ergo-aot-startup-compile", daemon=True)

    def start(self) -> "BackgroundStartupCompile":
        self._t0 = time.perf_counter()
        observe.log("aot_compile_start", programs=[f"{k}_{a}" if a is not None else k for k, a in self.keys])
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            self.names = compile_programs(self.programs, self.weights_abs, self.state_abs, self.keys, self.cfg,
                                          self.mesh)
            # these executables sit in HBM during the rest of the load: admit the resident set now (fail closed;
            # the load aborts at its next group via raise_if_failed) instead of only after the load
            from ergo_tpu.runtime.compile import hbm_sum_admission
            exes = {}
            for kind, arg in self.keys:
                p = _program_by_key(self.programs, kind, arg)
                if p.compiled is not None:
                    exes[p.name] = p.compiled
            self.hbm_sum = hbm_sum_admission(exes, self.cfg)
        except BaseException as e:  # noqa: BLE001 - re-raised in the main thread by join()
            self.error = e
            observe.log("aot_compile_failed", error=repr(e)[:800], alarm=True)
        finally:
            self.seconds = time.perf_counter() - self._t0
            observe.log("aot_compile_done", seconds=round(self.seconds, 3), ok=self.error is None, label="M")

    def done(self) -> bool:
        return not self._thread.is_alive()

    def raise_if_failed(self) -> None:
        """Main thread, between load groups: a finished-and-failed compile / admission aborts the load early."""
        if self.error is not None and not self._thread.is_alive():
            raise self.error

    def discard(self) -> None:
        for kind, arg in self.keys:
            _program_by_key(self.programs, kind, arg).compiled = None

    def join(self, weights, state, timeout_s: float | None = None, check=None) -> dict:
        """`check()` (e.g. HostMemWatch.check) runs about once a second while the thread is still compiling."""
        from ergo_tpu.runtime import programs as pg
        t0 = time.perf_counter()
        busy = self._thread.is_alive()
        while self._thread.is_alive():
            left = None if timeout_s is None else timeout_s - (time.perf_counter() - t0)
            if left is not None and left <= 0:
                break
            self._thread.join(1.0 if left is None else min(1.0, left))
            if check is not None:
                check()
        if self._thread.is_alive():
            raise TimeoutError(f"startup compile thread still running after {timeout_s} s")
        if check is not None:
            check()
        wait = time.perf_counter() - t0
        if self.error is not None:
            raise self.error
        missing = [f"{k}_{a}" for k, a in self.keys if _program_by_key(self.programs, k, a).compiled is None]
        if missing:
            raise RuntimeError(f"startup compile thread finished without executables for {missing}")
        mism = (pg.abstract_mismatches(self.weights_abs, weights, "weights")
                + pg.abstract_mismatches(self.state_abs, state, "state"))
        if not mism:
            for kind, arg in self.keys:
                p = _program_by_key(self.programs, kind, arg)
                mism += _layout_mismatches(p.compiled, weights, state, p.name)
        info = {"used": not mism, "programs": list(self.names), "compile_s": round(self.seconds or 0.0, 3),
                "join_wait_s": round(wait, 3), "compile_outlived_load": busy, "label": "M"}
        if self.hbm_sum is not None:
            info["hbm_sum_in_thread"] = {k: v for k, v in self.hbm_sum.items() if k != "programs"}
        if mism:
            info["mismatches"] = mism[:8]
            self.discard()
            observe.log("aot_mismatch", alarm=True, mismatches=mism[:8],
                        msg="abstract startup compile does not match the loaded trees: compiling serially")
        return info


def fail_on_live_compile(mode: str, cfg) -> bool:
    """PLAN CC0 / audit B3: serve mode fails closed on a compile after READY unless `runtime.allow_live_compile`."""
    return mode == "serve" and not bool(getattr(cfg.runtime, "allow_live_compile", False))


class LiveCompileGuard:
    """`on_live_compile` callback for compile.mark_ready: fails the engine closed (/health 503) once one is attached;
    a live compile before that (between READY and the engine start) is replayed by `attach`."""

    def __init__(self) -> None:
        self.engine = None
        self.reason: str | None = None

    def __call__(self, reason: str) -> None:
        self.reason = self.reason or reason
        if self.engine is not None:
            self.engine.fail(reason)

    def attach(self, engine) -> None:
        self.engine = engine
        if self.reason is not None:
            engine.fail(self.reason)


def serve_startup_keys(cfg) -> list[list]:
    """Programs serve can dispatch beyond compile_startup (every prefill chunk), compiled before READY when live
    compiles are fatal."""
    return [["prefill", int(cp)] for cp in cfg.runtime.prefill_chunks[1:]]


def startup_extra_keys(mode: str, cfg, gate_keys: list[list]) -> list[list]:
    """Programs compiled before READY beyond compile_startup: the gate's keys, plus in serve mode every configured
    prefill chunk (track serve-policy (3)). Serve used to add them only when live compiles were fatal; with
    runtime.allow_live_compile the other chunks compiled lazily after READY, outside the HBM sum admission (a long
    prompt then paid a 70-190 s compile [E] and could OOM). Now serve compiles them at startup either way and the
    HBM sum admission (hbm_sum_admission over compiled_programs) covers them."""
    extra = list(gate_keys)
    if mode == "serve":
        extra += [k for k in serve_startup_keys(cfg) if k not in extra]
    return extra


def flight_recorder_file(cfg, run_dir) -> str | None:
    """runtime.flight_recorder_path resolved for this run: a relative path lands in the run dir (uploaded with the
    other artifacts); None when unset."""
    p = getattr(cfg.runtime, "flight_recorder_path", None)
    if not p:
        return None
    return str(p) if Path(p).is_absolute() else str(Path(run_dir) / p)


def check_serve_aot(mode: str, cfg, keys: list[list]) -> None:
    """Serve-mode AOT guard (track serve-policy (3)): refuse to start serve when a configured prefill chunk is not in
    the startup compile set `keys` ([kind, arg] lists), since that chunk would compile live after READY without HBM
    admission. Raises ValueError (before the weight load)."""
    if mode != "serve":
        return
    have = {int(a) for k, a in keys if k == "prefill"}
    missing = [int(cp) for cp in cfg.runtime.prefill_chunks if int(cp) not in have]
    if missing:
        raise ValueError(f"serve: prefill chunks {missing} of runtime.prefill_chunks "
                         f"{list(cfg.runtime.prefill_chunks)} are not compiled at startup (AOT guard: every served "
                         "chunk must be compiled and HBM-admitted before READY)")


def upload_run_dir(run: dict, run_dir: Path, rank: int, *, runner=None, timeout_s: float = UPLOAD_TIMEOUT_S) -> dict:
    """Best effort: copy every entry of `run_dir` to <artifacts.upload>/<run_id>/rank<rank>/ with `gcloud storage cp`
    (no shell, no listing). Never raises; returns a status dict. The destination must stay under
    ARTIFACTS_ALLOWED_PREFIX (bucket guard)."""
    import subprocess
    dest_root = ((run.get("artifacts") or {}).get("upload") or "").strip()
    if not dest_root:
        return {"uploaded": False, "reason": "artifacts.upload not set"}
    if not dest_root.endswith("/"):
        dest_root += "/"
    if not dest_root.startswith(ARTIFACTS_ALLOWED_PREFIX) or ".." in dest_root:
        return {"uploaded": False, "reason": f"refused: {dest_root!r} outside {ARTIFACTS_ALLOWED_PREFIX}"}
    dest = f"{dest_root}{run['run_id']}/rank{rank}/"
    try:
        entries = sorted(str(p) for p in Path(run_dir).iterdir())
    except OSError as e:
        return {"uploaded": False, "dest": dest, "reason": f"run dir unreadable: {e!r}"}
    if not entries:
        return {"uploaded": False, "dest": dest, "reason": "run dir empty"}
    argv = ["gcloud", "storage", "cp", "--recursive", *entries, dest]
    runner = runner or subprocess.run
    t0 = time.perf_counter()
    try:
        r = runner(argv, capture_output=True, text=True, timeout=timeout_s)
        ok = r.returncode == 0
        out = {"uploaded": ok, "dest": dest, "files": len(entries), "seconds": time.perf_counter() - t0}
        if not ok:
            out["reason"] = f"gcloud exit {r.returncode}: {(r.stderr or '')[-400:]}"
        return out
    except Exception as e:  # noqa: BLE001  (no gcloud, timeout: never mask the run's own result)
        return {"uploaded": False, "dest": dest, "reason": repr(e)}


def _proc_start_ticks(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            data = f.read()
        return int(data.rsplit(")", 1)[1].split()[19])
    except Exception:
        return None


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except Exception:
        return None


def write_pid_file(run_dir: Path, rank: int) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    p = run_dir / f"rank{rank}.pid.json"
    pid = os.getpid()
    p.write_text(json.dumps({"pid": pid, "boot_id": _boot_id(), "start_ticks": _proc_start_ticks(pid),
                             "rank": rank, "time": time.time()}), encoding="utf-8")
    return p


def run_paths(run: dict) -> dict:
    paths = dict(run.get("paths") or {})
    root = paths.get("root", DEFAULT_ROOT)
    paths.setdefault("root", root)
    paths.setdefault("run_dir", f"{root}/runs/{run['run_id']}")
    paths.setdefault("compile_cache", f"{root}/jax-cache")
    return paths


def runtime_config(run: dict):
    """RuntimeConfig of run.json alone (no model config / byte source): the same merge as build_config. For gate
    preflight checks before the weight load (batch_lanes, decode_steps_per_call, prefill_chunks, ...)."""
    import dataclasses

    from ergo_tpu.config import RuntimeConfig, apply_spec_bundle_pin
    base = dataclasses.asdict(RuntimeConfig())
    kern = dict(base.pop("kernels"))
    rt = dict(run.get("runtime") or {})
    kern.update(rt.pop("kernels", None) or {})
    base.update(rt)
    base["kernels"] = kern
    if (run.get("model") or {}).get("layers") is not None:
        base["num_layers_override"] = int(run["model"]["layers"])
    if (run.get("spec") or {}).get("enabled") and "local_ring_slack" not in rt:
        base["local_ring_slack"] = 128              # as build_config (SPEC-DECODE §7)
    base.update(apply_spec_bundle_pin(rt, run.get("spec")))     # as build_config (config.SPEC_BUNDLE_PIN)
    return RuntimeConfig.from_json(base)


def _read_json(source, name: str) -> dict:
    n = source.size(name)
    return json.loads(source.read(name, 0, n).decode("utf-8"))


def build_config(run: dict, byte_source=None, draft_source=None):
    """Config from run.json: the HF config (explicit path, inline dict, or <source>/config.json) + runtime overrides
    + `spec` (SPEC-DECODE §7; when enabled, the draft config.json is read from `draft_source`)."""
    from ergo_tpu.config import Config, apply_spec_bundle_pin
    m = run.get("model") or {}
    spec = dict(run.get("spec") or {})
    hf = m.get("config")
    if hf is None:
        if byte_source is None:
            raise ValueError("run.model.config missing and no byte source to read config.json from")
        n = byte_source.size("config.json")
        hf = json.loads(byte_source.read("config.json", 0, n).decode("utf-8"))
    rt = dict(run.get("runtime") or {})
    if m.get("layers") is not None:
        rt["num_layers_override"] = int(m["layers"])
    if not spec.get("enabled"):
        return Config.load(hf, spec=spec or None, **rt)
    if draft_source is None:
        raise ValueError("spec.enabled needs the draft source (run.model.draft_source)")
    rt.setdefault("local_ring_slack", 128)
    rt = apply_spec_bundle_pin(rt, spec)            # spec pin (config.SPEC_BUNDLE_PIN; lifted = empty)
    return Config.load(hf, spec=spec, draft_hf_config=_read_json(draft_source, "config.json"), **rt)


def _api_key(path: str | None) -> str | None:
    """The API key from `path`, created atomically (tmp file + os.replace) when missing. No path configured -> None
    (auth off, logged by the caller). An existing EMPTY / whitespace-only file is an error (review fix: it used to
    turn auth off silently; a crash between create and write, or a `touch`, left one)."""
    if not path:
        return None
    p = Path(path)
    if p.exists():
        key = p.read_text(encoding="utf-8").strip()
        if not key:
            raise ApiKeyError(f"api key file {p} exists but is empty: refusing to serve without auth (delete it to "
                              "regenerate, or write a key into it)")
        return key
    p.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()
    observe.log("api_key_created", path=str(p))   # never log the key itself
    return key


def bench_engine(engine, spec: dict | None, *, vocab_size: int) -> dict:
    """In-process decode/prefill benchmark through the engine (labels: M = measured on this run)."""
    import numpy as np
    spec = dict(spec or {})
    plen = int(spec.get("prompt_len", 64))
    gen = int(spec.get("max_new_tokens", 64))
    conc = int(spec.get("concurrency", 1))
    nreq = int(spec.get("requests", conc))
    temp = float(spec.get("temperature", 0.0))
    rng = np.random.default_rng(int(spec.get("seed", 0)))
    from ergo_tpu.runtime.engine_api import GenerationRequest
    lo = 300 if vocab_size > 1000 else 12
    prompts = [tuple(int(t) for t in rng.integers(lo, vocab_size, plen)) for _ in range(nreq)]
    t0 = time.perf_counter()
    results = []
    pending = list(enumerate(prompts))
    active = []
    while pending or active:
        while pending and len(active) < conc:
            i, p = pending.pop(0)
            h = engine.submit(GenerationRequest(f"bench-{i}", p, gen, temperature=temp, top_p=1.0, seed=i))
            active.append((time.perf_counter(), h))
        ts, h = active.pop(0)
        n, first = 0, None
        for ev in h.events():
            if ev.token_ids and first is None:
                first = time.perf_counter()
            n += len(ev.token_ids)
        results.append({"tokens": n, "ttft_s": (first - ts) if first else None, "total_s": time.perf_counter() - ts})
    wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in results)
    out = {"label": "M", "prompt_len": plen, "max_new_tokens": gen, "concurrency": conc, "requests": nreq,
           "wall_s": wall, "completion_tokens": toks, "tok_per_s_total": toks / wall if wall else None,
           "ttft_s_mean": float(np.mean([r["ttft_s"] for r in results if r["ttft_s"] is not None] or [0])),
           "per_request": results, "engine": engine.health()}
    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    if ttfts:
        out["ttft_s_p50"], out["ttft_s_p90"] = (float(np.percentile(ttfts, q)) for q in (50, 90))
    fl = list(getattr(engine, "flight", ()) or ())
    if fl:     # track serve-policy (4): per-op call summary from the flight-recorder ring (the last ring entries)
        summ = {}
        for op in sorted({r["op"] for r in fl}):
            rs = [r for r in fl if r["op"] == op]
            n_key = "n_rounds" if op == "spec_decode" else "n_steps"
            summ[op] = {"calls": len(rs), "wall_ms_mean": float(np.mean([r["wall_ms"] for r in rs])),
                        "call_ms_mean": float(np.mean([r.get("call_ms", r["wall_ms"]) for r in rs])),
                        "n_mean": float(np.mean([r[n_key] for r in rs])),
                        "tokens_mean": float(np.mean([r["tokens"] for r in rs]))}
        out["flight_summary"] = summ
    return out


# run.json "control" (all seconds): startup barrier, follower command wait before the leader-staleness check, leader /
# follower heartbeat staleness, the engine's per-dispatch watchdog, followers' wait for rank 0's special-id list
# jax_heartbeat_timeout_s: the JAX coordination service's heartbeat timeout (default 100 s in jax). When a peer stops
# heartbeating for that long the service terminates EVERY surviving process (C++ quick exit, no Python teardown), so it
# must exceed the ControlChannel thresholds or the fail-closed / leader_dead paths never run (review fix; checked in
# distributed.initialize). channel_get_timeout_s: per-call blocking wait of a follower for the next command (short, so a
# SIGTERM handler runs within seconds while idle).
CONTROL_DEFAULTS = {"startup_barrier_s": 1800.0, "follow_timeout_s": 120.0, "leader_stale_s": 120.0,
                    "follower_stale_s": 120.0, "dispatch_deadline_s": 900.0, "special_ids_timeout_s": 3600.0,
                    "jax_heartbeat_timeout_s": 600.0, "channel_get_timeout_s": 5.0}


def load_tokenizer(tdir: str):
    """ErgoTokenizer from `tdir`; a clear error (not a bare file-not-found deep in `tokenizers`) when it is missing."""
    p = Path(tdir)
    if not (p / "tokenizer.json").is_file():
        raise FileNotFoundError(f"tokenizer_dir {tdir!r} has no tokenizer.json (stage it with `ergo launch` / "
                                "`ergo stage-tokenizer`, or pass --tokenizer-dir)")
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    return ErgoTokenizer.from_dir(str(p))


def read_preflight_report(run_dir: Path, rank: int) -> dict | None:
    """The launcher's per-host preflight report (<run_dir>/preflight.rank<N>.json) for the run receipt."""
    p = Path(run_dir) / f"preflight.rank{rank}.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def mask_from_ids(ids, vocab_size: int):
    import numpy as np
    mask = np.zeros(vocab_size, np.bool_)
    mask[np.asarray(ids, np.int64)] = True
    return mask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ergo_tpu.runtime.worker")
    ap.add_argument("--run", required=True, help="run.json")
    ap.add_argument("--mode", default=None, help="serve | bench | gate:<name> (default: run.json mode)")
    ap.add_argument("--profile", default=None, help="capture an xprof trace of the bench/gate into this dir")
    ap.add_argument("--preset", default=None,
                    help="runtime preset (config.RUNTIME_PRESETS) merged into run.json runtime; single-process use")
    ap.add_argument("--upload-only", action="store_true",
                    help="only copy this rank's run dir to artifacts.upload (the launcher's wrapper, after the worker)")
    args = ap.parse_args(argv)

    from ergo_tpu.runtime import distributed
    run = distributed.load_run(args.run)
    if args.upload_only:
        return upload_only(run)
    mode = args.mode or run.get("mode", "serve")
    run = resolve_preset(run, args.preset, mode)       # fail fast: a serve preset never runs in a gate mode (DR#6)
    gate_mod = load_gate(mode.split(":", 1)[1]) if mode.startswith("gate:") else None   # fail fast, before the load
    if gate_mod is not None:
        gate_preflight(gate_mod, run)
    paths = run_paths(run)
    run_dir = Path(paths["run_dir"])
    info = distributed.resolve_rank_info(run)
    observe.configure(rank=info.rank, run_id=run["run_id"], log_path=run_dir / f"rank{info.rank}.jsonl")
    write_pid_file(run_dir, info.rank)
    sigs = install_signal_handlers()
    receipt = observe.Receipt(run["run_id"], info.rank, run_dir)
    receipt.set("run", run)
    receipt.set("mode", mode)
    receipt.set("preflight", read_preflight_report(run_dir, info.rank))
    observe.log("worker_start", mode=mode, coordinator=info.coordinator, num_processes=info.num_processes,
                commit=run.get("commit"), argv=sys.argv, signal_handlers=sigs)
    ctl = {**CONTROL_DEFAULTS, **(run.get("control") or {})}
    try:
        receipt.set("control", ctl)
        with observe.PhaseTimer("distributed_init", receipt=receipt):
            info = distributed.initialize(run, control=ctl)
        from ergo_tpu.runtime.compile import configure_compile_cache, install_compile_watch, mark_ready
        receipt.set("compile_cache", configure_compile_cache(paths.get("compile_cache")))
        install_compile_watch()

        import jax
        import numpy as np
        from ergo_tpu.loader.source import open_byte_source
        from ergo_tpu.runtime.mesh import build_mesh, describe_mesh
        receipt.set("versions", {"jax": jax.__version__, "python": sys.version.split()[0]})
        m = run.get("model") or {}
        source = open_byte_source(m["source"])
        draft_source = open_byte_source(m["draft_source"]) if (run.get("spec") or {}).get("enabled") else None
        cfg = build_config(run, source, draft_source)
        n_dev = len(jax.devices())
        cfg.validate(n_dev)
        receipt.set("hbm_report", cfg.hbm_report())
        receipt.set("devices", {"global": n_dev, "local": len(jax.local_devices()), "backend": jax.default_backend(),
                                "process_index": jax.process_index()})
        mesh = build_mesh(cfg)
        receipt.set("mesh", describe_mesh(mesh))

        channel = None
        if info.num_processes > 1:
            channel = distributed.ControlChannel(distributed.JaxKVStore(), run["run_id"], info.rank,
                                                 num_processes=info.num_processes,
                                                 get_timeout_s=float(ctl["channel_get_timeout_s"]),
                                                 leader_stale_s=float(ctl["leader_stale_s"])).start_heartbeat()

        # tokenizer: rank 0 only (followers get the special-id list through the KV store); a missing directory fails
        # rank 0 HERE, before the load, and the abort key releases the followers
        tokenizer = None
        tdir = m.get("tokenizer_dir")
        if tdir and info.rank == 0:
            tokenizer = load_tokenizer(tdir)
        from ergo_tpu.runtime.engine import Engine, Executor, special_mask_from_tokenizer
        mask = special_mask_from_tokenizer(tokenizer, cfg.model.vocab_size)
        if channel is not None:
            ids = channel.share_special_ids(None if mask is None else [int(i) for i in np.flatnonzero(mask)],
                                            timeout_s=float(ctl["special_ids_timeout_s"]))
            mask = None if ids is None else mask_from_ids(ids, cfg.model.vocab_size)
        if mask is None:
            observe.log("warning", msg="no tokenizer: strict-thinking special mask is empty")
        gate_ctx = dict(cfg=cfg, mesh=mesh, weights=None, programs=None, executor=None, rank=info.rank, run=run,
                        receipt=receipt, source=source, tokenizer=tokenizer, mask=mask,
                        num_processes=info.num_processes, channel=channel, mode=mode)   # mode: bench-only gates
        if gate_mod is not None and not getattr(gate_mod, "NEEDS_WEIGHTS", True):
            # weight-free gates (rounding, replica): no load, no compile of the model programs
            return _run_gate(mode.split(":", 1)[1], gate_ctx, mod=gate_mod)

        from ergo_tpu.loader.load import load_call_kwargs, load_report_summary, load_weights
        from ergo_tpu.loader.weight_checksum import resolve as resolve_weight_checksum
        from ergo_tpu.runtime import programs as pg
        wcs = resolve_weight_checksum(mode, m, paths)     # fail closed on a bad mode BEFORE the load
        if wcs["mode"] != "off":
            receipt.set("weight_checksum", {**wcs, "status": "pending"})
        fatal_live = fail_on_live_compile(mode, cfg)
        extra = startup_extra_keys(mode, cfg, gate_startup_keys(gate_mod, cfg, run))
        check_serve_aot(mode, cfg, pg.startup_program_keys(cfg) + extra)   # serve: every prefill chunk is AOT
        bg = memw = None
        aot_on = bool(getattr(cfg.runtime, "aot_compile_during_load", False))
        if aot_on and cfg.spec.enabled:   # the abstract specs cover the target only (no draft weights, no dkv)
            receipt.set("aot_skipped", {"reason": "spec enabled"})
            observe.log("aot_skipped", alarm=True, reason="spec enabled")
            aot_on = False
        receipt.set("aot_compile_during_load", aot_on)
        if aot_on:
            skip = aot_mem_preflight(cfg)
            if skip is not None:
                receipt.set("aot_skipped", skip)
                observe.log("aot_skipped", alarm=True, **skip)
                aot_on = False
        if aot_on:     # audit #8: the startup compile runs from abstract specs while the weights load
            memw = HostMemWatch(cfg.runtime.aot_mem_floor_frac, cfg.runtime.aot_mem_sample_s).start()
            programs = pg.build_programs(cfg, mesh, mask, receipts=receipt)
            w_abs, st_abs = pg.abstract_weights_state(cfg, mesh)
            bg = BackgroundStartupCompile(programs, cfg, mesh, w_abs, st_abs,
                                          pg.startup_program_keys(cfg) + extra).start()

        def _on_load_group(row: dict) -> None:
            observe.log("load_group", **row)
            if memw is not None:
                memw.check()          # host RAM under the floor -> abort the load (worker_error), DONT-REPEAT #8
            if bg is not None:
                bg.raise_if_failed()  # compile / HBM admission already failed: do not finish a doomed load

        def _stop_memw() -> dict:
            host_mem = memw.stop()
            receipt.set("aot_host_mem", host_mem)
            observe.log("aot_mem", final=True, **host_mem)
            return host_mem

        load_rep: dict = {}
        try:
            with observe.PhaseTimer("load", receipt=receipt):
                weights = load_weights(cfg, mesh, source, **load_call_kwargs(m, run_dir, info.rank),
                                       report=load_rep, progress=_on_load_group)
        except BaseException:
            if memw is not None:
                _stop_memw()
            raise
        receipt.set("load", load_report_summary(load_rep, hbm=observe.hbm_snapshot()))
        if bg is not None:    # executables (all or some) were resident in HBM during the load: not comparable
            receipt.data["load"]["aot"] = aot_load_hbm_note(bg, receipt.data["load"].get("hbm_after_load"), cfg)
        observe.log("load_report", **{k: v for k, v in receipt.data["load"].items() if k != "groups"})
        if cfg.spec.enabled:                # SPEC-DECODE §1 / §7: the sharded DSpark draft, sha pinned (DR#2)
            from ergo_tpu.loader.draft import DRAFT_REVISION, DRAFT_SHA256, load_draft_weights
            from ergo_tpu.model.draft_weights import SpecWeights
            from ergo_tpu.runtime.programs import spec_collective_table
            d_rep: dict = {}
            with observe.PhaseTimer("load_draft", receipt=receipt):
                draft_w = load_draft_weights(cfg, mesh, draft_source, verify=m.get("verify") or "standard",
                                             expect_sha256=m.get("draft_sha256", DRAFT_SHA256), report=d_rep)
            weights = SpecWeights(target=weights, draft=draft_w)
            receipt.set("spec", {"config": cfg.spec.to_json(), "local_ring_slack": cfg.runtime.local_ring_slack,
                                 "draft_source": m["draft_source"], "draft_revision": DRAFT_REVISION,
                                 "draft_sha256": d_rep.get("sha256"), "draft_load_s": d_rep.get("wall_s"),
                                 "draft_read_bytes": d_rep.get("read_bytes"),
                                 "collective_table": spec_collective_table(cfg)})
            observe.log("spec_draft_loaded", **{k: v for k, v in receipt.data["spec"].items() if k != "config"})
        if wcs["mode"] != "off":     # serve-checksum: the resident target (+ draft) vs the golden, before READY
            from ergo_tpu.loader import weight_checksum as wcm
            draft_pin = None
            if cfg.spec.enabled:
                from ergo_tpu.loader.draft import DRAFT_REVISION, DRAFT_SHA256
                draft_pin = {"revision": DRAFT_REVISION, "sha256": m.get("draft_sha256", DRAFT_SHA256)}
            with observe.PhaseTimer("weight_checksum", receipt=receipt):
                try:
                    wrep = wcm.check_weights(weights, cfg, mesh, source, rank=info.rank, mode=wcs["mode"],
                                             golden_dir=wcs["golden_dir"], draft=draft_pin,
                                             ckpt_sha=m.get("ckpt_sha"),
                                             meta={"run_id": run["run_id"], "commit": run.get("commit"),
                                                   "verify": m.get("verify") or "standard"})
                except wcm.WeightChecksumError as e:
                    st = "mismatch" if "differ" in str(e) else "refused"     # require + no golden: refused
                    receipt.set("weight_checksum", {**wcs, "status": st, "error": str(e)})
                    observe.log("weight_checksum", alarm=True, status=st, error=str(e))
                    raise
                except Exception as e:      # require / write: a failed check fails closed (auto returns "error")
                    msg = f"{type(e).__name__}: {e}"[:500]
                    receipt.set("weight_checksum", {**wcs, "status": "error", "error": msg})
                    observe.log("weight_checksum", alarm=True, status="error", error=msg)
                    raise
            receipt.set("weight_checksum", wrep)
            observe.log("weight_checksum", alarm=wrep.get("status") in ("no_golden", "error"),
                        **{k: v for k, v in wrep.items() if k != "examples"})
        if bg is None:      # with aot on, `programs` (built before the load) holds the AOT executables: keep it
            programs = pg.build_programs(cfg, mesh, mask, receipts=receipt)
        with observe.PhaseTimer("init_state", receipt=receipt):
            state = programs.init_state()
        with observe.PhaseTimer("compile_startup", receipt=receipt):
            aot = None
            if bg is not None:   # a compile / admission error is raised here, after the load (-> worker_error)
                try:
                    aot = bg.join(weights, state, check=memw.check)
                finally:
                    host_mem = _stop_memw()
                aot["host_mem"] = host_mem
                receipt.set("aot_load", aot)
                observe.log("aot_load", **{k: v for k, v in aot.items() if k != "programs"})
            if aot is not None and aot["used"]:
                if extra:
                    receipt.set("gate_startup_programs", aot["programs"][len(pg.startup_program_keys(cfg)):])
            else:
                programs.compile_startup(weights, state)
                if extra:      # B5: the programs this gate (bundle) runs, compiled before READY (DR#6, DR#15)
                    receipt.set("gate_startup_programs", compile_programs(programs, weights, state, extra, cfg, mesh))
            from ergo_tpu.runtime.compile import hbm_sum_admission
            hsum = hbm_sum_admission(programs.compiled_programs(), cfg)   # B5: resident set fits, else fail closed
            receipt.set("hbm_sum", hsum)
            observe.log("hbm_sum", **{k: v for k, v in hsum.items() if k != "programs"})
        from ergo_tpu.runtime.compile import watch_state
        ws = watch_state()     # live_compiles only counts after mark_ready: the evidence is compile_watch_at_exit
        receipt.set("compile_watch_at_ready", {k: ws[k] for k in ("compiles", "cache_hits")})
        live_guard = LiveCompileGuard()
        receipt.set("fail_on_live_compile", fatal_live)
        mark_ready(fail_on_live_compile=fatal_live, on_live_compile=live_guard if fatal_live else None)
        receipt.write()
        if channel is not None:
            channel.mark_ready()
            if info.rank == 0:      # startup barrier: every rank loaded + compiled, nobody aborted
                with observe.PhaseTimer("startup_barrier", receipt=receipt):
                    channel.wait_ready(float(ctl["startup_barrier_s"]))
        executor = Executor(cfg, mesh, programs, weights, state)
        del state      # the executor owns the state (no stray reference keeping a donated / reset state alive)

        if mode.startswith("gate:"):
            return _run_gate(mode.split(":", 1)[1], dict(gate_ctx, weights=weights, programs=programs,
                                                          executor=executor), mod=gate_mod)
        if info.rank != 0:
            n = channel.follow(executor, timeout_s=float(ctl["follow_timeout_s"]))
            observe.log("follower_done", commands=n)
            return 0
        engine = Engine(cfg, programs, weights, channel, tokenizer=tokenizer, mesh=mesh, executor=executor,
                        dispatch_deadline_s=float(ctl["dispatch_deadline_s"]),
                        follower_stale_s=float(ctl["follower_stale_s"]),
                        flight_path=flight_recorder_file(cfg, run_dir)).start()
        live_guard.attach(engine)
        try:
            if mode == "bench":
                with observe.maybe_profile(args.profile):
                    res = bench_engine(engine, run.get("bench"), vocab_size=cfg.model.vocab_size)
                (run_dir / "bench.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
                observe.log("bench_done", **{k: v for k, v in res.items() if k != "per_request"})
                return 0
            srv = run.get("server") or {}
            from ergo_tpu.serving.openai_server import create_app
            import uvicorn
            key = _api_key(srv.get("api_key_file"))
            app = create_app(engine, tokenizer, api_key=key, metrics=observe.METRICS)
            grace = int(srv.get("graceful_shutdown_s", GRACEFUL_SHUTDOWN_S))
            observe.log("server_start", host=srv.get("host", "127.0.0.1"), port=int(srv.get("port", 8000)),
                        auth="on" if key else "off", graceful_shutdown_s=grace)
            uvicorn.run(app, host=srv.get("host", "127.0.0.1"), port=int(srv.get("port", 8000)), log_level="warning",
                        timeout_graceful_shutdown=grace)
            return 0
        finally:
            engine.stop()
    except Exception as e:
        observe.log("worker_error", error=repr(e), hbm=observe.hbm_snapshot())
        try:
            if info.num_processes > 1:
                distributed.ControlChannel(distributed.JaxKVStore(), run["run_id"], info.rank).abort(repr(e))
        except Exception:
            pass
        raise
    finally:
        _SIGNAL_STATE["teardown"] = True
        try:   # compiles after READY (bench first calls / serve); the receipt evidence for "no live compile"
            from ergo_tpu.runtime.compile import watch_state
            ws = watch_state()
            receipt.set("compile_watch_at_exit", {k: ws[k] for k in ("ready", "compiles", "cache_hits",
                                                                      "live_compiles")})
        except Exception:  # noqa: BLE001 - never break the receipt write
            pass
        receipt.write()
        if os.environ.get("ERGO_ARTIFACTS_UPLOAD") == "wrapper":
            observe.log("artifacts_upload", deferred="launcher wrapper (--upload-only after exit)")
        else:
            up = upload_run_dir(run, run_dir, info.rank)
            observe.log("artifacts_upload", **up)


def upload_only(run: dict) -> int:
    """`--upload-only`: copy this rank's run dir (rank from ERGO_PROCESS_ID / hostname) and exit 0 (best effort).
    Ignores SIGHUP (and so do its gcloud children), so `tmux kill-session` at the end of `ergo stop` cannot cut it."""
    import signal
    from ergo_tpu.runtime import distributed
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    info = distributed.resolve_rank_info(run)
    run_dir = Path(run_paths(run)["run_dir"])
    observe.configure(rank=info.rank, run_id=run["run_id"], log_path=run_dir / f"rank{info.rank}.jsonl")
    up = upload_run_dir(run, run_dir, info.rank)
    observe.log("artifacts_upload", by="wrapper", **up)
    return 0


GATE_EXIT = {"PASS": 0, "FAIL": 1, "INVALID": 3}


def gate_exit_code(res) -> int:
    """docs/GATES.md §2: PASS 0, FAIL 1, INVALID 3. A sealed result carries `status`. Review fix (review:0 #6): an
    unsealed result (no status) is INVALID (3) whatever its `ok`, as in ladder's `status_of`; only a declared
    `kind == "measurement"` result maps ok true -> 0, false -> 1."""
    if isinstance(res, dict) and res.get("status") in GATE_EXIT:
        return GATE_EXIT[res["status"]]
    if isinstance(res, dict) and res.get("kind") == "measurement":
        ok = res.get("ok")
        return 0 if ok is True else (1 if ok is False else 3)
    return 3


def _run_gate(name: str, ctx: dict, mod=None) -> int:
    """scripts/tpu/<name>.py must define `run_gate(ctx) -> dict`; the result is written to the run dir."""
    mod = mod or load_gate(name)
    res = mod.run_gate(ctx)
    run_dir = Path(run_paths(ctx["run"])["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"gate-{name}.rank{ctx['rank']}.json").write_text(json.dumps(res, indent=1, default=str),
                                                                 encoding="utf-8")
    code = gate_exit_code(res)
    status = {v: k for k, v in GATE_EXIT.items()}[code]
    observe.log("gate_done", gate=name, ok=code == 0, status=status,
                contract_sha=res.get("contract_sha") if isinstance(res, dict) else None)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
