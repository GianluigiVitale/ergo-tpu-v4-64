"""Ranged reads from a pool of reader PROCESSES (audit #6 / PLAN LD1 reader fix; `model.load.read_procs`).

Why: the in-process reader (`GcsSource.read` = `blob.download_as_bytes` from 32 Python threads of one process) gated
every full load: the critical host read continuously at ~0.18 GB/s (perf1 r1 430 s read_wait of 533 s wall, diag1 r5
392 of 493 s, kv1 r2 390 of 494 s) [M], about one `gcloud storage cat` stream on this pod (182 MB/s), while 16 parallel
ranged-read PROCESSES on one host reached 1.23 GB/s (PB hardware/v4-64-pod.md §9) [M]. A per-process limit (GIL,
8 KB download chunks) and a shared GCS/network cap both fit the load logs; this reader is the arm that tells them apart
(the LD1 `reads_only` sweep in notes/load-path-handover.md) and, under the per-process hypothesis, the fix.

Design (fail closed, no new dependency):
* N worker processes `python -m ergo_tpu.loader.read_procs --worker <spec>`; each owns its own source object (its
  own GCS client) and serves ONE ranged read at a time, so N = the number of concurrent streams (the §9 shape);
* protocol on the worker's stdin/stdout pipes: request = one JSON line {file, offset, length[, gen, size]}; reply =
  one JSON line {ok, n, retries} followed by exactly n raw bytes, or {ok: false, err}. The parent reads the bytes with
  `readinto` straight into the returned buffer (no extra copy beyond today's);
* GCS generation pin: the parent pins (size, generation) once per object (`GcsSource.metadata`) and sends them with
  every request; the worker reads exactly that generation (a replaced object fails NotFound, as in-process);
* every failure (worker error, short reply, worker death, a read slower than `read_timeout_s`) raises SourceError and
  aborts the load; there is no silent retry at this level (GcsSource retries transient errors inside the worker);
* the worker imports no JAX (it must never touch the TPU) and redirects its fd 1 to stderr so a stray print cannot
  corrupt the protocol; a watcher thread blocks on the worker's stdin and exits the process (os._exit) on EOF,
  so a dead parent (its pipe end closed by the OS) leaves no orphan reader, even one blocked inside a read;
* host RAM: each worker holds at most one read (<= plan.MAX_READ = 64 MiB, x2 inside download_as_bytes); the parent's
  `_ByteBudget` still bounds the bytes in flight (DONT-REPEAT #8).
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from ergo_tpu.loader.knobs import MAX_READ_PROCS
from ergo_tpu.loader.source import GcsSource, LocalFileSource, SourceError, _check_rel

_F_SETPIPE_SZ = 1031                 # Linux fcntl: grow the pipe to 1 MiB (fewer wakeups per 64 MiB read)


def worker_spec(base, *, factory: str | None = None, factory_kwargs: dict | None = None) -> dict:
    """Picklable description of `base` that a worker process re-creates. A GcsSource built with an injected client
    (tests) needs `factory` = "module:callable" returning a client (called with `factory_kwargs`)."""
    if isinstance(base, LocalFileSource):
        return {"kind": "local", "root": str(base.root)}
    if isinstance(base, GcsSource):
        injected = base._client is not None or base._factory is not None
        if injected and factory is None:
            raise SourceError("read_procs: a GcsSource with an injected client cannot be re-created in a reader "
                              "process (pass factory=)")
        return {"kind": "gcs", "url": base.url, "retries": base.retries, "backoff_s": base.backoff_s,
                "factory": factory, "factory_kwargs": dict(factory_kwargs or {})}
    raise SourceError(f"read_procs: unsupported byte source {base!r} (local or GCS only)")


def _make_source(spec: dict):
    if spec["kind"] == "local":
        return LocalFileSource(spec["root"])
    if spec["kind"] == "gcs":
        client = None
        if spec.get("factory"):
            import importlib
            mod, _, attr = spec["factory"].partition(":")
            client = getattr(importlib.import_module(mod), attr)(**spec.get("factory_kwargs") or {})
        return GcsSource(spec["url"], retries=spec["retries"], backoff_s=spec["backoff_s"], client=client)
    raise SourceError(f"unknown worker source kind {spec.get('kind')!r}")


# ------------------------------------------------------------------------------------------------ worker side
def _write_all(out, data) -> None:
    mv = memoryview(data)
    while mv.nbytes:
        n = out.write(mv)
        if n is None or n <= 0:
            raise OSError("reader worker: pipe write failed")
        mv = mv[n:]


def _watch_stdin(inp, lines: queue.Queue) -> None:
    """Requests from the parent; on EOF (parent closed stdin, or died and the OS closed its pipe end) the worker exits
    at once, even while its main thread is blocked inside a read (no orphan reader outlives its parent)."""
    try:
        for line in iter(inp.readline, b""):
            lines.put(line)
    finally:
        os._exit(0)


def worker_main(spec_json: str) -> int:
    out = os.fdopen(os.dup(1), "wb", buffering=0)     # protocol channel = the original stdout
    os.dup2(2, 1)                                      # anything printed later goes to stderr, not into the protocol
    sys.stdout = sys.stderr
    spec = json.loads(spec_json)
    src = _make_source(spec)
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=_watch_stdin, args=(sys.stdin.buffer, lines), daemon=True,
                     name="stdin-watch").start()
    while True:
        req = json.loads(lines.get())
        if req.get("op") == "ping":
            _write_all(out, (json.dumps({"ok": True, "pid": os.getpid(), "n": 0,
                                         "jax": any(m in sys.modules for m in ("jax", "jaxlib"))}) + "\n").encode())
            continue
        try:
            f = _check_rel(req["file"])
            if spec["kind"] == "gcs":
                with src._lock:                        # the parent's pin: read exactly that generation
                    src._meta.setdefault(f, {"size": int(req["size"]), "generation": int(req["gen"]),
                                             "crc32c": None})
                if src._meta[f]["generation"] != int(req["gen"]):
                    raise SourceError(f"{f}: generation pin changed within one load")
            data = src.read(f, int(req["offset"]), int(req["length"]))   # the parent checks the length
            hdr = {"ok": True, "n": len(data), "retries": int(getattr(src, "stats", {}).get("retries", 0))}
            _write_all(out, (json.dumps(hdr) + "\n").encode())
            _write_all(out, data)
        except Exception as exc:  # noqa: BLE001 - reported to the parent, which fails the load
            msg = f"{type(exc).__name__}: {exc}"[:2000]
            retries = int(getattr(src, "stats", {}).get("retries", 0))     # this worker's retries still count
            _write_all(out, (json.dumps({"ok": False, "n": 0, "err": msg, "retries": retries}) + "\n").encode())


# ------------------------------------------------------------------------------------------------ parent side
class _Worker:
    def __init__(self, spec: dict, env: dict) -> None:
        self.proc = subprocess.Popen([sys.executable, "-m", "ergo_tpu.loader.read_procs", "--worker",
                                      json.dumps(spec)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, bufsize=0, env=env)
        self.retries = 0
        if sys.platform.startswith("linux"):
            try:
                import fcntl
                fcntl.fcntl(self.proc.stdout.fileno(), _F_SETPIPE_SZ, 1 << 20)
            except OSError:
                pass

    def call(self, req: dict, *, timeout_s: float) -> tuple[dict, bytearray | None]:
        timer = threading.Timer(timeout_s, self.kill)    # a hung read kills the worker -> EOF -> SourceError
        timer.daemon = True
        timer.start()
        try:
            self.proc.stdin.write((json.dumps(req) + "\n").encode())
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line.endswith(b"\n"):
                raise SourceError(f"reader process {self.proc.pid} died (exit {self.proc.poll()}) during {req}")
            hdr = json.loads(line)
            self.retries = int(hdr.get("retries", self.retries))
            if not hdr.get("ok"):
                raise SourceError(f"reader process: {hdr.get('err')}")
            n = int(hdr["n"])
            buf = bytearray(n)
            mv, got = memoryview(buf), 0
            while got < n:
                k = self.proc.stdout.readinto(mv[got:])
                if not k:
                    raise SourceError(f"reader process {self.proc.pid} closed its pipe after {got} of {n} B")
                got += k
            return hdr, buf
        except (OSError, ValueError) as exc:
            raise SourceError(f"reader process {self.proc.pid}: {type(exc).__name__}: {exc}") from exc
        finally:
            timer.cancel()

    def kill(self) -> None:
        try:
            self.proc.kill()
        except OSError:
            pass

    def close(self, timeout_s: float = 5.0) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.kill()
            self.proc.wait(timeout=timeout_s)
        try:
            self.proc.stdout.close()
        except OSError:
            pass


class ProcReadSource:
    """ByteSource whose `read` runs in one of `procs` reader processes (started lazily, at most `procs` in flight).
    Thread-safe; `size` / `metadata` go to `base` (the parent's pins). `close()` stops every worker."""

    def __init__(self, base, procs: int, *, read_timeout_s: float = 900.0, factory: str | None = None,
                 factory_kwargs: dict | None = None) -> None:
        procs = int(procs)
        if not 1 <= procs <= MAX_READ_PROCS:
            raise SourceError(f"read_procs={procs} outside [1, {MAX_READ_PROCS}]")
        self.base = base
        self.procs = procs
        self.read_timeout_s = float(read_timeout_s)
        self.spec = worker_spec(base, factory=factory, factory_kwargs=factory_kwargs)
        root = str(Path(__file__).resolve().parents[2])           # the ergo_tpu checkout, for `-m` in the worker
        env = dict(os.environ)
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._env = env
        self._idle: queue.LifoQueue = queue.LifoQueue()
        self._workers: list[_Worker] = []
        self._lock = threading.Lock()
        self._closed = False
        self._retired_retries = 0                  # GCS retries of workers dropped after a failure (still counted)
        self.stats = {"reads": 0, "bytes": 0, "retries": 0, "read_procs": procs, "procs_started": 0}

    def __repr__(self) -> str:
        return f"ProcReadSource({self.base!r}, procs={self.procs})"

    def size(self, file: str) -> int:
        return self.base.size(file)

    def _acquire(self) -> _Worker:
        """An idle worker, or a new one while fewer than `procs` are alive. Waits in short slices: a worker dropped
        after a failure is replaced by the next waiter instead of leaving it blocked forever."""
        while True:
            try:
                return self._idle.get_nowait()
            except queue.Empty:
                pass
            with self._lock:
                if self._closed:
                    raise SourceError("ProcReadSource is closed")
                if len(self._workers) < self.procs:
                    w = _Worker(self.spec, self._env)
                    self._workers.append(w)
                    self.stats["procs_started"] += 1
                    return w
            try:
                return self._idle.get(timeout=0.2)
            except queue.Empty:
                continue

    def read(self, file: str, offset: int, length: int) -> bytearray:
        if offset < 0 or length < 0:
            raise SourceError(f"bad range {offset}+{length} in {file}")
        if length == 0:
            return bytearray()
        f = _check_rel(file)
        req: dict[str, Any] = {"file": f, "offset": int(offset), "length": int(length)}
        if isinstance(self.base, GcsSource):
            m = self.base.metadata(f)                 # pinned once in the parent
            if offset + length > m["size"]:
                raise SourceError(f"range {offset}+{length} beyond end of {f} ({m['size']} B)")
            req.update(gen=int(m["generation"]), size=int(m["size"]))
        w = self._acquire()
        try:
            _, buf = w.call(req, timeout_s=self.read_timeout_s)
        except BaseException:
            w.kill()                                   # never reuse a worker in an unknown protocol state
            with self._lock:
                if w in self._workers:
                    self._workers.remove(w)
                    self._retired_retries += w.retries
                self.stats["retries"] = self._retired_retries + sum(x.retries for x in self._workers)
            raise
        if len(buf) != length:
            self._idle.put(w)
            raise SourceError(f"short read {f}@{offset}: {len(buf)} of {length} B")
        with self._lock:
            self.stats["reads"] += 1
            self.stats["bytes"] += length
            self.stats["retries"] = self._retired_retries + sum(x.retries for x in self._workers)
        self._idle.put(w)
        return buf

    def ping(self) -> list[dict]:
        """Start every worker and return its {pid, jax} (tests: the worker must not import JAX)."""
        got = [self._acquire() for _ in range(self.procs)]
        try:
            return [w.call({"op": "ping"}, timeout_s=60.0)[0] for w in got]
        finally:
            for w in got:
                self._idle.put(w)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            ws, self._workers = list(self._workers), []
        for w in ws:
            w.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["ProcReadSource", "worker_spec", "worker_main", "MAX_READ_PROCS"]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        raise SystemExit(worker_main(sys.argv[2]))
    raise SystemExit("usage: python -m ergo_tpu.loader.read_procs --worker '<spec json>'")
