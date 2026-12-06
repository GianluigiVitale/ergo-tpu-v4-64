"""jax.distributed init with explicit coordinator/process_id, rank detection, and the KV-store ControlChannel
(group F, DESIGN §6.5). "Rank 0" duties go to worker 0 by worker number, not jax.process_index().

Control channel protocol (keys under `ergo/<run_id>/`):
  cmd/<seq>     JSON+zlib command published by rank 0 BEFORE it executes it; followers block on it (60 s timeout,
                looping until the leader is proven dead: `leader_dead`); rank 0 deletes cmd/<seq-64>, but never a command a
                follower has not acknowledged yet (needs `num_processes`; without it nothing is deleted).
  ack/<rank>    last sequence number executed by a follower (written every ACK_EVERY commands).
  hb/<rank>     heartbeat (unix time as text), every `heartbeat_s` seconds (background thread per rank once
                `start_heartbeat()` ran, so liveness = process alive; plus heartbeats in the loops).
  ready/<rank>  set after load + compile; rank 0 waits for every rank (`wait_ready`) before serving.
  special       rank 0's sampler special-id list (`share_special_ids`): followers do not load the tokenizer.
  abort         set by any rank that hits an unrecoverable host-local error (LESSONS 3.5: peers never see a
                host-local exception); followers check it while waiting and exit.
Liveness probes (heartbeat age, abort, ready, ack) are NON-blocking reads (`try_get`: the coordination service's
`key_value_try_get_bytes`; NOT_FOUND = missing). A probe that errors (RPC deadline, coordinator busy) is "unknown",
never "missing" or "stale": a 1 ms blocking get used to time out on keys that existed (review fix, measured 43/2000
misses over loopback), which let an idle follower declare a live leader dead.
Commands: {"op": "prefill", "cp": 1024, "input": {...}}, {"op": "decode", "b": 16, "n_steps": 16, "lanes": [...],
"cancel": [...]}, {"op": "score", ...}, {"op": "shutdown"}.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import socket
import threading
import time
import zlib
from typing import Any, Callable, Protocol

HOSTNAME_RANK_RE = re.compile(r"-w-?(\d+)$")
DEFAULT_COORDINATOR = "YOUR_W0_INTERNAL_IP:8476"   # ERGO_COORDINATOR wins


@dataclasses.dataclass(frozen=True)
class RankInfo:
    rank: int             # worker number (hostname -w-N or ERGO_PROCESS_ID)
    num_processes: int
    coordinator: str


def detect_rank(env: dict | None = None, hostname: str | None = None) -> int:
    """ERGO_PROCESS_ID wins; else the hostname suffix `-w-N` (TPU VM worker number). Never jax.process_index()."""
    env = os.environ if env is None else env
    v = env.get("ERGO_PROCESS_ID")
    if v not in (None, ""):
        return int(v)
    hostname = hostname if hostname is not None else socket.gethostname()
    m = HOSTNAME_RANK_RE.search(hostname.strip())
    if not m:
        raise RuntimeError(f"cannot determine rank: ERGO_PROCESS_ID unset and hostname {hostname!r} has no -w-N")
    return int(m.group(1))


def resolve_rank_info(run: dict | None, env: dict | None = None, hostname: str | None = None) -> RankInfo:
    env = os.environ if env is None else env
    run = run or {}
    rank = detect_rank(env, hostname)
    nproc = int(env.get("ERGO_NUM_PROCESSES") or run.get("num_processes") or 1)
    coord = env.get("ERGO_COORDINATOR") or run.get("coordinator") or DEFAULT_COORDINATOR
    if not 0 <= rank < nproc:
        raise RuntimeError(f"rank {rank} outside [0, {nproc})")
    return RankInfo(rank=rank, num_processes=nproc, coordinator=coord)


# single-host / partial-slice TPU variables (single-host sessions, per-host microbench lanes); any of them in a
# multi-process launch gives a partial topology and the ~15 min "failed to join a slice" hang (LESSONS 3.12)
PARTIAL_SLICE_ENV_RE = re.compile(r"^(TPU_PROCESS_\w*|TPU_\w*BOUNDS|TPU_VISIBLE_\w*|TPU_WORKER_\w*|TPU_MESH_CONTROLLER_\w*|"
                                  r"TPU_SKIP_MDS_QUERY|TPU_ACCELERATOR_TYPE|TPU_TOPOLOGY\w*|CLOUD_TPU_TASK_ID)$")
JAX_HEARTBEAT_TIMEOUT_S = 600.0     # jax default 100 s (< the 120 s ControlChannel thresholds: review fix)


def partial_slice_env(env: dict | None = None) -> list[str]:
    env = os.environ if env is None else env
    return sorted(k for k, v in env.items() if v not in (None, "") and PARTIAL_SLICE_ENV_RE.match(k))


def jax_heartbeat_timeout(control: dict | None) -> int:
    """The coordination-service heartbeat timeout for this run. The JAX service, not the ControlChannel, is the final
    liveness authority: when a task stops heartbeating for this long it terminates EVERY surviving process (quick
    exit, no Python except/finally). It must therefore exceed the time the ControlChannel needs to notice a dead peer
    (follower: follow_timeout_s, then leader_stale_s; rank 0: follower_stale_s x stale_confirm), else the documented
    fail-closed / leader_dead paths never run. Requires >= 2 x max(those) + 60 s."""
    c = dict(control or {})
    hb = float(c.get("jax_heartbeat_timeout_s", JAX_HEARTBEAT_TIMEOUT_S))
    need = 2.0 * max(float(c.get(k, 120.0)) for k in ("follow_timeout_s", "leader_stale_s", "follower_stale_s")) + 60.0
    if hb < need:
        raise ValueError(f"control.jax_heartbeat_timeout_s={hb:g} < {need:g} (2 x the largest ControlChannel threshold "
                         "+ 60 s): the JAX service would kill every rank before the engine's liveness logic runs")
    return int(hb)


def initialize(run, control: dict | None = None) -> RankInfo:
    """Explicit `jax.distributed.initialize(coordinator, num_processes, process_id, heartbeat_timeout_seconds)`
    (auto-detect failed on the pod, M1). Single-process runs (num_processes == 1) skip the coordination service.
    Refuses every partial-slice / single-host TPU env var on a multi-process launch (LESSONS 3.12)."""
    info = resolve_rank_info(run)
    if info.num_processes > 1:
        bad = partial_slice_env()
        if bad:
            raise RuntimeError(f"{bad} set: a full-slice launch must not inherit single-host / partial-slice TPU "
                               "variables (launch with a clean environment)")
        hb = jax_heartbeat_timeout(control if control is not None else (run or {}).get("control"))
        import jax
        jax.distributed.initialize(coordinator_address=info.coordinator, num_processes=info.num_processes,
                                   process_id=info.rank, heartbeat_timeout_seconds=hb)
    return info


def load_run(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ stores
class KVStore(Protocol):
    def set(self, key: str, value: bytes) -> None: ...
    def get(self, key: str, timeout_s: float) -> bytes: ...     # raises TimeoutError
    def delete(self, key: str) -> None: ...
    # optional: def try_get(self, key: str) -> bytes | None   (non-blocking; None = key does not exist)


class ProbeError(RuntimeError):
    """A liveness probe could not tell whether the key exists (RPC error / deadline): the reading is unknown."""


PROBE_TIMEOUT_S = 2.0      # blocking-get fallback for stores without try_get (never 1 ms: the RPC itself takes longer)


class JaxKVStore:
    """The JAX coordination-service key-value store (available after jax.distributed.initialize)."""

    def __init__(self, client=None) -> None:
        if client is None:
            from jax._src.distributed import global_state
            client = global_state.client
        if client is None:
            raise RuntimeError("jax.distributed is not initialized (no coordination client)")
        self.client = client

    def set(self, key: str, value: bytes) -> None:
        try:
            self.client.key_value_set_bytes(key, value, allow_overwrite=True)
        except TypeError:   # older signature
            self.client.key_value_set_bytes(key, value)

    def get(self, key: str, timeout_s: float) -> bytes:
        try:
            return self.client.blocking_key_value_get_bytes(key, int(timeout_s * 1000))
        except Exception as e:  # XlaRuntimeError DEADLINE_EXCEEDED
            if "DEADLINE" in str(e).upper() or "TIMEOUT" in str(e).upper():
                raise TimeoutError(key) from e
            raise

    def try_get(self, key: str) -> bytes | None:
        """Non-blocking read: the value, or None when the key does not exist (NOT_FOUND). Any other error raises
        ProbeError (unknown)."""
        fn = getattr(self.client, "key_value_try_get_bytes", None)
        if fn is None:                       # very old jaxlib: blocking get with a real timeout
            try:
                return self.get(key, PROBE_TIMEOUT_S)
            except TimeoutError:
                return None
        try:
            return fn(key)
        except Exception as e:
            msg = str(e).upper()
            if "NOT_FOUND" in msg or "NOT FOUND" in msg:
                return None
            raise ProbeError(f"{key}: {e}") from e

    def delete(self, key: str) -> None:
        try:
            self.client.key_value_delete(key)
        except Exception:
            pass


class InMemoryStore:
    """Thread-safe in-process store (tests, single-host runs)."""

    def __init__(self) -> None:
        self._d: dict[str, bytes] = {}
        self._cv = threading.Condition()

    def set(self, key: str, value: bytes) -> None:
        with self._cv:
            self._d[key] = bytes(value)
            self._cv.notify_all()

    def get(self, key: str, timeout_s: float) -> bytes:
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while key not in self._d:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(key)
                self._cv.wait(left)
            return self._d[key]

    def try_get(self, key: str) -> bytes | None:
        with self._cv:
            return self._d.get(key)

    def delete(self, key: str) -> None:
        with self._cv:
            self._d.pop(key, None)

    def keys(self) -> list[str]:
        with self._cv:
            return sorted(self._d)


def encode_command(cmd: dict) -> bytes:
    return zlib.compress(json.dumps(cmd, separators=(",", ":")).encode("utf-8"), 1)


def decode_command(raw: bytes) -> dict:
    return json.loads(zlib.decompress(raw).decode("utf-8"))


class ChannelAborted(RuntimeError):
    pass


class ControlChannel:
    """Commands keyed ergo/<run_id>/cmd/<seq> (JSON+zlib); rank 0 publishes, ranks 1-7 follow; heartbeats."""

    KEEP = 64
    ACK_EVERY = 8

    def __init__(self, store, run_id: str, rank: int, *, get_timeout_s: float = 60.0, heartbeat_s: float = 10.0,
                 leader_stale_s: float = 600.0, num_processes: int | None = None, stale_confirm: int = 2,
                 probe_retries: int = 3, probe_gap_s: float = 0.2) -> None:
        """`stale_confirm`: consecutive stale heartbeat readings (real timestamps) before a follower counts as stale.
        `probe_retries` / `probe_gap_s`: a follower declares the leader dead only after this many readings in a row
        that are all known (not probe errors) and stale or missing."""
        self.num_processes = num_processes
        self.stale_confirm = max(1, int(stale_confirm))
        self.probe_retries = max(1, int(probe_retries))
        self.probe_gap_s = probe_gap_s
        self._stale_streak: dict[int, int] = {}
        self._ack_seen: dict[int, int] = {}
        self._deleted_upto = -1
        self._min_ack = -1
        self.store = store
        self.run_id = run_id
        self.rank = rank
        self.get_timeout_s = get_timeout_s
        self.heartbeat_s = heartbeat_s
        self.leader_stale_s = leader_stale_s
        self.prefix = f"ergo/{run_id}"
        self.seq = 0
        self._last_hb = 0.0
        self._send_lock = threading.Lock()
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None

    def _k(self, *parts) -> str:
        return "/".join((self.prefix,) + tuple(str(p) for p in parts))

    # ---- leader
    def publish(self, seq: int, command: dict) -> None:
        if self.rank != 0:
            raise RuntimeError("only rank 0 publishes commands")
        self.store.set(self._k("cmd", seq), encode_command(command))
        self._gc(seq)
        self.heartbeat()

    # ---- probes (non-blocking; ProbeError = unknown)
    def _probe(self, key: str) -> bytes | None:
        """Value of `key`, None when it does not exist; raises ProbeError when the store cannot tell."""
        try_get = getattr(self.store, "try_get", None)
        try:
            if try_get is not None:
                return try_get(key)
            try:
                return self.store.get(key, PROBE_TIMEOUT_S)
            except TimeoutError:
                return None
        except ProbeError:
            raise
        except Exception as e:
            raise ProbeError(f"{key}: {e!r}") from e

    def _acked(self) -> int:
        """Slowest follower's acknowledged seq. A probe error keeps that rank's last known value (never resets to -1,
        which would stall the command GC)."""
        lo = None
        for r in range(1, self.num_processes or 1):
            try:
                raw = self._probe(self._k("ack", r))
                if raw is not None:
                    self._ack_seen[r] = int(raw.decode())
            except (ProbeError, ValueError):
                pass
            v = self._ack_seen.get(r, -1)
            lo = v if lo is None else min(lo, v)
        return -1 if lo is None else lo

    def _gc(self, seq: int) -> None:
        """Delete cmd/<= seq-KEEP, only below the slowest follower's acknowledgement."""
        if self.num_processes is None:
            return
        target = seq - self.KEEP
        while self._deleted_upto < target:
            nxt = self._deleted_upto + 1
            if nxt > self._min_ack:
                self._min_ack = self._acked()
                if nxt > self._min_ack:
                    return
            self.store.delete(self._k("cmd", nxt))
            self._deleted_upto = nxt

    def send(self, command: dict) -> int:
        """Publish the next command; returns its sequence number. Serialized: two threads never share a seq."""
        with self._send_lock:
            s = self.seq
            self.publish(s, command)
            self.seq += 1
            return s

    # ---- everyone
    def heartbeat(self, force: bool = False) -> None:
        now = time.time()
        if force or now - self._last_hb >= self.heartbeat_s:
            self._last_hb = now
            self.store.set(self._k("hb", self.rank), repr(now).encode())

    def start_heartbeat(self) -> "ControlChannel":
        """Background daemon thread: heartbeat every `heartbeat_s` until `stop_heartbeat()` / process exit."""
        if self._hb_thread is None:
            def run():
                while not self._hb_stop.is_set():
                    try:
                        self.heartbeat(force=True)
                    except Exception:
                        pass
                    self._hb_stop.wait(self.heartbeat_s)
            self._hb_thread = threading.Thread(target=run, name=f"ergo-hb-{self.rank}", daemon=True)
            self._hb_thread.start()
        return self

    def stop_heartbeat(self) -> None:
        self._hb_stop.set()

    def age(self, rank: int) -> float | None:
        """Seconds since rank's last heartbeat (None: never seen). Raises ProbeError when the reading is unknown."""
        raw = self._probe(self._k("hb", rank))
        if raw is None:
            return None
        try:
            return time.time() - float(raw.decode())
        except ValueError as e:
            raise ProbeError(f"bad heartbeat value for rank {rank}: {raw!r}") from e

    def stale_followers(self, stale_s: float, *, missing_is_stale: bool = False) -> dict[int, float | None]:
        """{rank: age} of followers whose heartbeat is older than `stale_s` (or missing, with `missing_is_stale`;
        by default a follower that never heartbeated is left to the startup barrier). A follower is reported only
        after `stale_confirm` stale readings in a row; an unknown reading (probe error) neither counts nor resets."""
        out = {}
        for r in range(1, self.num_processes or 1):
            try:
                a = self.age(r)
            except ProbeError:
                continue
            if (a is None and missing_is_stale) or (a is not None and a > stale_s):
                self._stale_streak[r] = self._stale_streak.get(r, 0) + 1
                if self._stale_streak[r] >= self.stale_confirm:
                    out[r] = a
            else:
                self._stale_streak[r] = 0
        return out

    def mark_ready(self) -> None:
        self.store.set(self._k("ready", self.rank), repr(time.time()).encode())

    def wait_ready(self, timeout_s: float, poll_s: float = 2.0) -> None:
        """Rank 0 startup barrier: every rank wrote ready/<rank>. Raises ChannelAborted on abort, TimeoutError after
        `timeout_s` (lists the missing ranks)."""
        deadline = time.monotonic() + timeout_s
        missing = list(range(self.num_processes or 1))
        while True:
            ab = self.aborted()
            if ab is not None:
                raise ChannelAborted(str(ab))
            missing = [r for r in missing if not self._has(self._k("ready", r))]
            if not missing:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"startup barrier: ranks {missing} not ready after {timeout_s:.0f} s")
            self.heartbeat()
            time.sleep(poll_s)

    def _has(self, key: str) -> bool:
        """Key exists. Unknown (probe error) reads as not-yet: callers poll again."""
        try:
            return self._probe(key) is not None
        except ProbeError:
            return False

    def share_special_ids(self, ids: list[int] | None, timeout_s: float = 3600.0,
                          poll_s: float = 5.0) -> list[int] | None:
        """Rank 0 publishes its sampler special-id list (None = no tokenizer); followers block for it (checking the
        abort key). Followers then never need the tokenizer files."""
        key = self._k("special")
        if self.rank == 0:
            self.store.set(key, json.dumps(ids).encode())
            return ids
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                return json.loads(self.store.get(key, poll_s).decode())
            except TimeoutError:
                ab = self.aborted()
                if ab is not None:
                    raise ChannelAborted(str(ab))
                if time.monotonic() >= deadline:
                    raise

    def abort(self, reason: str) -> None:
        self.store.set(self._k("abort"), json.dumps({"rank": self.rank, "reason": reason}).encode())

    def aborted(self) -> dict | None:
        """The abort record, or None. An unknown reading returns None; every caller polls again (non-blocking
        try_get does not miss existing keys the way the old 1 ms blocking get did)."""
        try:
            raw = self._probe(self._k("abort"))
        except ProbeError:
            return None
        return None if raw is None else json.loads(raw)

    def leader_age(self) -> float | None:
        """Leader heartbeat age; None when missing or unknown (informational; `leader_dead` decides)."""
        try:
            return self.age(0)
        except ProbeError:
            return None

    def leader_dead(self) -> bool:
        """True only after `probe_retries` readings in a row that are all KNOWN and stale (> leader_stale_s) or
        missing. Any fresh or unknown reading means "not proven dead"."""
        for i in range(self.probe_retries):
            if i:
                time.sleep(self.probe_gap_s)
            try:
                a = self.age(0)
            except ProbeError:
                return False
            if a is not None and a <= self.leader_stale_s:
                return False
        return True

    def get(self, seq: int, timeout_s: float = 60.0) -> dict:
        """Block for command `seq`; loops on per-call timeouts while the leader is alive; raises TimeoutError after
        `timeout_s` without any progress and a stale leader heartbeat, ChannelAborted on abort."""
        start = time.monotonic()
        while True:
            try:
                raw = self.store.get(self._k("cmd", seq), min(timeout_s, self.get_timeout_s))
                return decode_command(raw)
            except TimeoutError:
                ab = self.aborted()
                if ab is not None:
                    raise ChannelAborted(str(ab))
                self.heartbeat()
                if time.monotonic() - start >= timeout_s and self.leader_dead():
                    raise

    def follow(self, executor: Callable[[dict], Any] | Any, *, timeout_s: float | None = None) -> int:
        """Follower loop: execute commands in order until `shutdown`. Returns the number of commands executed.
        `executor` is a callable or an object with `.run(cmd)`."""
        run = executor if callable(executor) else executor.run
        n = 0
        seq = 0
        while True:
            cmd = self.get(seq, timeout_s if timeout_s is not None else 1e18)
            seq += 1
            if cmd.get("op") == "shutdown":
                return n
            try:
                run(cmd)
            except Exception as e:
                self.abort(f"rank {self.rank} failed on seq {seq - 1}: {e!r}")
                raise
            n += 1
            if n % self.ACK_EVERY == 0:
                self.store.set(self._k("ack", self.rank), str(seq - 1).encode())
            self.heartbeat()
