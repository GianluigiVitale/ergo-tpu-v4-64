"""Engine (group F, DESIGN §6.5): lane scheduler, pipelined rank-0 command loop (dispatch call k+1 before reading
call k), bucket choice, strict thinking from the prompt, streaming TokenEvents, fail-closed on health == False.

Pieces:
- `Executor` (every rank): turns a command dict into host input arrays (identical on every host: built from the
  payload) and runs the program on the local state. Followers run `ControlChannel.follow(executor)`.
- `Engine` (rank 0, `EngineClient`): FIFO queue -> free lane -> prefill chunks (one command each; plan_prompt_chunks:
  full chunks of the largest runtime.prefill_chunks size, then the cost-minimal cover of the tail, track CP) -> lane
  live; then
  `decode[b](n_steps)` calls while any lane is live (b = smallest bucket >= live lanes, `lanes` = live lanes then
  free lanes). Every command is published on the control channel BEFORE rank 0 executes it. With `pipelined=True`
  the outputs of decode call k are read after call k+1 has been dispatched; each output carries the lane ->
  request snapshot taken at dispatch time, so a lane freed in call k and re-assigned later never receives stale
  tokens.
- `Engine.generate(prompt_ids, params)`: synchronous helper used by the CLI and bench.
- Speculative decoding (SPEC-DECODE §4, §7; cfg.spec.enabled): while <= spec.max_lanes lanes are live, all of them
  greedy (unless spec.sampling: S4 block verification serves sampling lanes too) and none in back-off, the engine
  dispatches `{"op": "spec_decode", "b",
  "n_rounds", "lanes", "cancel"}` instead of decode[b] (the mode switch is per call). Per lane an EMA of L =
  accepted drafts + 1 per round (from spec_stats) is compared with spec.break_even_at(ctx): below it the lane is put
  in back-off for spec.backoff_calls calls (ordinary decode), then spec is probed again. Under 0.5 accepted drafts
  per round over 64 rounds: `spec_acceptance_collapse` (a wiring-bug signature). Every spec output is self-checked
  (fail closed): counts <= rounds x (K+1), ids in vocab, -1 exactly past counts, spec_stats consistent with counts.
  K by context (spec.k_by_ctx, track spec-k-ctx): the call runs the spec program of K = spec.k_at(max position of its
  live lanes at dispatch) and the command carries "k" (absent without a table: the launch K, commands unchanged). With
  pipelining the previous call is still in flight at dispatch, so the position used is an upper bound
  (_ctx_bound: + that call's per-lane maximum, n_steps or n_rounds x (K+1)): K never lags the real position; it can
  switch up to one call early when the in-flight call emitted fewer tokens than its maximum. A
  lane crossing a ctx_max mid-generation switches K at its next call (same KV / draft ring: both are K-independent,
  sized by local_ring_slack / draft_ring_slack >= every served K). The EMA of L is per lane across K switches and is
  compared with the break-even of the call's context.
  Several live lanes (spec.lane_buckets with b > 1, spec.max_lanes, spec.k_by_lanes, track multilane-spec): up to
  max_lanes live greedy lanes run ONE spec_decode[b] call (b = smallest spec lane bucket >= live) at K =
  spec.k_call(b, ctx_max) = min(k_at(largest live context), k_cap(b)), e.g. 2 lanes x K3 = 8 verify rows; more live
  lanes, a sampling lane (spec.sampling off) or a lane in back-off -> the ordinary decode[b] for all of them. Lanes
  join (prefill) and leave (finish / cancel) between calls; a lane that finishes inside a call stays a dead row of it.
- Queue-aware call length (track serve-policy, runtime.call_len_table, default () = fixed): while a request is queued
  or a lane is free, a call runs n_steps / n_rounds from the table instead of decode_steps_per_call /
  spec.rounds_per_call, so a waiting request is admitted after a short call. Both are runtime inputs (no recompile).
  With several K or a break_even table, spec calls (and decode calls while a lane is in back-off) stay full length
  ("spec_guard"): K, the EMA and the back-off act per call, so short calls there would change the tokens.
- Flight recorder (track serve-policy): one host-only record per decode / spec_decode call in `Engine.flight` (bounded
  ring, runtime.flight_recorder_ring) and, with runtime.flight_recorder_path, one JSON line per call in that file.
- Interleaved prefill admission (track LC3+, runtime.prefill_interleave, default off = the scheduler above): `_admit`
  reserves a free lane per queued request (FIFO) with a resumable `_PrefillJob` (chunk plan, next chunk k). The lane
  is in neither `lanes` (not live on the host) nor the free list; on device it stays live=False until its finalize
  chunk (prefill only sets pos / live / sampler state when finalize), and decode / spec_decode write KV and DSpark
  context only where live (forward decode: write = live by default, forward.py; verify rows valid = live & pos < S;
  context_update_decode gets live / valid), so a decode call that carries the reserved lane as a padding lane leaves its partial KV as is.
  Between two decode calls at most runtime.prefill_budget_chunks chunks run (no budget while no lane is live),
  chosen fewest-remaining-chunks first; while a job whose request has waited >= runtime.prefill_aging_s since submit
  exists, every other pick is the oldest such job (no starvation, and short requests behind an aged long prompt are
  not held for all of its chunks). A cancel during prefill drops the job and frees the lane. Pipelined: before the
  finalize chunk's blocking first-token read, the in-flight decode call is read first, so a live lane's tokens are
  never held behind that read (inter-token gap <= one chunk + one call). Same commands, same shapes: only their order
  changes (0 new compiles).
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import os
import queue
import threading
import time
from collections import deque
from typing import Any, Iterator

import numpy as np

from ergo_tpu.config import CTRL, RuntimeConfig
from ergo_tpu.runtime import observe
from ergo_tpu.runtime.engine_api import EngineClient, GenerationRequest, RequestHandle, TokenEvent

REASONS = {1: "stop", 2: "length", 3: "cancelled"}


OP_LOG_MAX = 4096                 # Engine.op_log entries kept (debug / tests)


class QueueFull(RuntimeError):
    pass


class EngineUnavailable(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ executor
class Executor:
    """Runs control-channel commands on this host's devices (all ranks)."""

    def __init__(self, cfg, mesh, programs, weights, state=None) -> None:
        self.cfg = cfg
        self.mesh = mesh
        self.programs = programs
        self.weights = weights
        self.state = state if state is not None else programs.init_state()

    def run(self, cmd: dict):
        from ergo_tpu.runtime import programs as pg
        op = cmd["op"]
        if op == "prefill":
            inp = pg.make_prefill_input(self.mesh, cp=int(cmd["cp"]), **cmd["input"])
            self.state, out = self.programs.prefill[int(cmd["cp"])](self.weights, self.state, inp)
            return out
        if op == "decode":
            inp = pg.make_decode_input(self.mesh, self.cfg, lanes=cmd["lanes"], n_steps=int(cmd["n_steps"]),
                                       cancel=cmd.get("cancel") or ())
            self.state, out = self.programs.decode[int(cmd["b"])](self.weights, self.state, inp)
            return out
        if op == "spec_decode":
            inp = pg.make_spec_decode_input(self.mesh, self.cfg, lanes=cmd["lanes"], n_rounds=int(cmd["n_rounds"]),
                                            cancel=cmd.get("cancel") or ())
            prog = self.programs.spec_program(cmd.get("k"), int(cmd["b"]))     # "k": spec.k_by_ctx (absent: spec.k)
            self.state, out = prog(self.weights, self.state, inp)
            return out
        if op == "score":
            inp, tg = pg.make_prefill_input(self.mesh, cp=int(cmd["cp"]), targets=cmd["targets"], **cmd["input"])
            self.state, out = self.programs.score[int(cmd["cp"])](self.weights, self.state, inp, tg)
            return out
        if op == "check_replicas":
            self.state, chk = self.programs.check_replicas(self.weights, self.state)
            return chk
        if op == "reset":
            # Free the old state BEFORE allocating the new one: `self.state = init_state()` kept both alive and the
            # real model (weights 20.6 GB + state 4.5 GB per chip) OOMed in L3 (2026-12-03, 30.8 MB free).
            import jax
            old, self.state = self.state, None
            for x in jax.tree.leaves(old):
                if isinstance(x, jax.Array) and not x.is_deleted():
                    x.delete()
            del old
            self.state = self.programs.init_state()
            return None
        if op == "noop":
            return None
        raise ValueError(f"unknown command {op!r}")


# ------------------------------------------------------------------------------------------------ handles
class _Handle:
    def __init__(self, request: GenerationRequest, engine: "Engine") -> None:
        self.request = request
        self._engine = engine
        self._q: queue.Queue[TokenEvent] = queue.Queue()
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.lane: int | None = None
        self.generated = 0
        self.t_submit = time.perf_counter()
        self.t_first: float | None = None

    def _put(self, ev: TokenEvent) -> None:
        if self.done.is_set():
            return
        if ev.token_ids and self.t_first is None:
            self.t_first = time.perf_counter()
        self._q.put(ev)
        if ev.finished:
            self.done.set()

    def events(self) -> Iterator[TokenEvent]:
        while True:
            ev = self._q.get()
            yield ev
            if ev.finished:
                return

    def cancel(self) -> None:
        self.cancelled.set()
        self._engine._wake()


@dataclasses.dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None


@dataclasses.dataclass
class GenerateResult:
    tokens: list[int]
    finish_reason: str | None
    prompt_tokens: int
    error: str | None = None
    ttft_s: float | None = None
    total_s: float | None = None


@dataclasses.dataclass
class _Pending:
    out: Any
    snapshot: dict[int, _Handle]     # lane -> handle at dispatch time
    t_dispatch: float
    b: int
    op: str = "decode"               # "decode" | "spec_decode"
    ctx: dict | None = None          # spec: lane -> position at dispatch (break-even bucket)
    k: int | None = None             # spec: K of the program run (spec.k_at(max ctx); spec.k without a table)
    max_new: int = 0                 # upper bound of tokens per lane this call can emit (n_steps; n_rounds x (K+1))
    rec: dict | None = None          # flight-recorder record (dispatch-time fields; completed when the output is read)


@dataclasses.dataclass
class _PrefillJob:
    """Resumable prefill of one request on a reserved lane (track LC3+)."""
    h: _Handle
    lane: int
    base: dict                       # prefill input fields shared by every chunk (lane, sampler params, seed, ...)
    chunks: list[tuple[int, int]]    # plan_prompt_chunks(len(prompt), runtime): [(Cp, n_valid)]
    k: int = 0                       # next chunk to run
    start: int = 0                   # its first prompt position
    t0: float | None = None          # perf_counter at the dispatch of chunk 0

    @property
    def remaining(self) -> int:
        return len(self.chunks) - self.k


def _host_pos(h) -> int | None:
    """Host-known position of a lane's request (prompt + tokens read so far); None if the handle has no request."""
    req = getattr(h, "request", None)
    if req is None:
        return None
    return len(req.prompt_ids) + int(getattr(h, "generated", 0))


def choose_bucket(buckets, n_live: int) -> int:
    """Smallest compiled decode bucket >= n_live (audit #1: (1,5,8,16) runs 2-5 live lanes in decode[5])."""
    if n_live < 1:
        raise ValueError(f"no live lanes ({n_live})")
    for b in sorted(buckets):
        if b >= n_live:
            return b
    raise ValueError(f"{n_live} live lanes exceed the largest bucket {max(buckets)}")


# Track CP (prefill chunk buckets): per-call cost model of a prefill[Cp] call, ms = fixed + per_row * Cp. Pod fit of
# run pm0 (results/2026-12-04-pm0/m0.json, 2026-12-04): call times 198.51 / 312.01 / 550.80 ms at Cp 256 / 512 / 1024
# (device + 10.6 ms dispatch overhead), LS fit a 79.12 ms + 0.4598 ms/row, R^2 0.99985; a chunk starting at 1024 costs
# the same as one at 0. Single source: the RuntimeConfig default (runtime.prefill_chunk_cost_ms overrides it).
DEFAULT_PREFILL_CHUNK_COST_MS = tuple(RuntimeConfig.prefill_chunk_cost_ms)


@functools.lru_cache(maxsize=256)
def _tail_plan(r: int, cs: tuple[int, ...], fixed: float, per_row: float) -> tuple[int, ...]:
    """Cost-minimal multiset of chunk sizes (from `cs`) whose sum covers r > 0 tokens, largest first. Exact DP over
    1..r; ties -> fewer chunks, then larger chunks first (deterministic)."""
    best: list[tuple] = [(0.0, 0, ())]          # best[x] = (cost, n_chunks, -sorted chunk tuple) covering x tokens
    for x in range(1, r + 1):
        cand = []
        for c in cs:
            cst, n, neg = best[max(0, x - c)]
            cand.append((round(cst + fixed + per_row * c, 9), n + 1, tuple(sorted(neg + (-c,)))))
        best.append(min(cand))
    return tuple(-c for c in best[r][2])


def plan_chunks(n: int, chunks, cost=None) -> list[tuple[int, int]]:
    """Prompt of n tokens -> [(Cp, n_valid)]. Bulk: full chunks of the largest size while >= that many tokens are left.
    Tail (the r < max(chunks) tokens left): the cost-minimal set of chunks covering r under the per-call cost model
    `cost` = (fixed_ms, ms_per_row) (default DEFAULT_PREFILL_CHUNK_COST_MS), largest first; every chunk but the last
    is full, the last holds the remainder. One chunk size -> today's plan; with an affine cost of positive intercept
    one bigger chunk always beats several smaller ones whose sizes sum to it, and a tail is split only when the split
    is cheaper (pm0 cost: 2 x 256 (394 ms) beats one 1024 (550 ms) for a 257..512 tail; 3 x 256 does not)."""
    cs = tuple(sorted({int(c) for c in chunks}))
    if not cs or cs[0] <= 0:
        raise ValueError(f"prefill chunks {chunks!r}: need at least one positive size")
    fixed, per_row = (DEFAULT_PREFILL_CHUNK_COST_MS if cost is None else (float(cost[0]), float(cost[1])))
    if not (fixed > 0 and per_row > 0):     # per_row 0: every one-chunk cover ties -> the largest wins (review nit)
        raise ValueError(f"prefill chunk cost {cost!r}: need fixed_ms > 0 and ms_per_row > 0")
    out: list[tuple[int, int]] = []
    left = int(n)
    while left >= cs[-1]:
        out.append((cs[-1], cs[-1]))
        left -= cs[-1]
    if left > 0:
        tail = (min(c for c in cs if c >= left),) if len(cs) == 1 else _tail_plan(left, cs, fixed, per_row)
        for c in tail[:-1]:
            out.append((c, c))
            left -= c
        assert 0 < left <= tail[-1], (n, chunks, tail)
        out.append((tail[-1], left))
    return out


def plan_prompt_chunks(n: int, rt) -> list[tuple[int, int]]:
    """plan_chunks under a runtime config: rt.prefill_chunks and rt.prefill_chunk_cost_ms (default cost if absent).
    Every chunk plan (engine, gates, gate startup keys, benches) goes through here so they agree on the programs."""
    return plan_chunks(n, rt.prefill_chunks, getattr(rt, "prefill_chunk_cost_ms", None))


# ------------------------------------------------------------------------------------------------ engine
class Engine(EngineClient):
    def __init__(self, cfg, programs, weights, channel, *, tokenizer=None, mesh=None, executor: Executor | None = None,
                 state=None, pipelined: bool = True, max_queue: int = 256, model_id: str = "amazon-ergo",
                 n_steps: int | None = None, metrics: observe.Metrics | None = None,
                 dispatch_deadline_s: float | None = 900.0, peer_check_s: float = 5.0,
                 follower_stale_s: float = 120.0, stop_join_s: float = 60.0,
                 flight_path: str | None = None) -> None:
        """`dispatch_deadline_s`: a watchdog fails the engine closed (ready=false, every request errored) when one
        dispatch + result read takes longer (a collective with a dead peer never returns). `peer_check_s`: how often
        the abort key and follower heartbeats are checked (watchdog thread and idle loop); a follower heartbeat
        older than `follower_stale_s` (or missing) fails the engine closed too. `flight_path`: flight-recorder file
        (default runtime.flight_recorder_path; the worker resolves a relative path under the run dir)."""
        self.cfg = cfg
        self.channel = channel
        self.tokenizer = tokenizer
        self.mesh = mesh if mesh is not None else getattr(programs, "mesh", None)
        self.executor = executor or Executor(cfg, self.mesh, programs, weights, state)
        self.pipelined = pipelined
        self.max_queue = max_queue
        self.model_id = model_id
        self.n_steps = n_steps or cfg.runtime.decode_steps_per_call
        self.metrics = metrics or observe.METRICS
        B = cfg.runtime.batch_lanes
        self.lanes: list[_Handle | None] = [None] * B
        self._queue: deque[_Handle] = deque()
        self._cv = threading.Condition()
        self._pending: _Pending | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._failed: str | None = None
        self._ids = itertools.count()
        self.calls = {"prefill": 0, "decode": 0, "spec_decode": 0}
        # DR#23: effective bucket and live vs padded lanes per decode call ({b: [calls, live lanes, padded lanes]})
        self.bucket_calls: dict[int, list[int]] = {}
        sp = getattr(cfg, "spec", None)
        self.spec = sp if (sp is not None and sp.enabled and getattr(programs, "spec_decode", None) is not None) \
            else None
        self._spec_ema: list[float | None] = [None] * B      # per lane EMA of L (accepted + 1 per round)
        self._spec_backoff = [0] * B                          # ordinary calls left before spec is probed again
        self._spec_window = [[0, 0] for _ in range(B)]        # [rounds, accepted] since the last collapse check
        self._last_op: str | None = None
        # (op, live lanes) of the last OP_LOG_MAX decode-type calls (tests / debug); bounded: a serve process runs for
        # days (S2 review: an unbounded list grew ~10-20 MB/day)
        self.op_log: deque[tuple[str, int]] = deque(maxlen=OP_LOG_MAX)
        self.spec_k_log: deque[tuple[int, int]] = deque(maxlen=OP_LOG_MAX)   # (max live ctx, K) per spec call
        self.dispatch_deadline_s = dispatch_deadline_s
        self.peer_check_s = peer_check_s
        self.follower_stale_s = follower_stale_s
        self.stop_join_s = stop_join_s
        self._busy_since: float | None = None      # monotonic start of the in-flight dispatch / result read
        self._inflight: _Handle | None = None      # request being prefilled (not yet in a lane / the queue)
        self._last_peer_check = 0.0
        self._watchdog: threading.Thread | None = None
        self._fail_lock = threading.Lock()
        rt = cfg.runtime
        self.call_len_table = tuple(getattr(rt, "call_len_table", ()) or ())
        self.call_len_log: deque[tuple[str, int, str]] = deque(maxlen=OP_LOG_MAX)   # (op, n_steps|n_rounds, reason)
        # flight recorder (host only): bounded ring + optional JSON-lines file
        self.flight: deque[dict] = deque(maxlen=int(getattr(rt, "flight_recorder_ring", 1024)))
        self._flight_path: str | None = flight_path or getattr(rt, "flight_recorder_path", None)
        self._flight_file = None
        self._flight_seq = itertools.count()
        self._last_read_t: float | None = None   # perf_counter when the previous call's output read finished
        # track LC3+: interleaved prefill admission (host only; off = every admitted request prefilled to the end)
        self.prefill_interleave = bool(getattr(rt, "prefill_interleave", False))
        self.prefill_budget = int(getattr(rt, "prefill_budget_chunks", 1))
        self.prefill_aging_s = float(getattr(rt, "prefill_aging_s", 5.0))
        self._jobs: dict[int, _PrefillJob] = {}     # reserved lane -> unfinished prefill job
        self._aged_turn = True                       # aging alternation: next pick with an aged job present is it
        self._step_chunks = 0                        # prefill chunks dispatched in this step (flight field `chunks`)
        # (lane, chunk index, chunks in its plan, a lane was live) per interleaved chunk (tests / debug)
        self.prefill_log: deque[tuple[int, int, int, bool]] = deque(maxlen=OP_LOG_MAX)

    # ---- EngineClient
    def submit(self, request: GenerationRequest) -> RequestHandle:
        if self._failed:
            raise EngineUnavailable(f"engine failed closed: {self._failed}")
        n = len(request.prompt_ids)
        S = self.cfg.runtime.max_seq
        if n < 1:
            raise ValueError("empty prompt")
        if n >= S:
            raise ValueError(f"prompt of {n} tokens does not fit max_seq {S}")
        if request.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        h = _Handle(request, self)
        with self._cv:
            # re-check under _cv: _fail sets _failed before it drains the queue under _cv, so a handle appended here
            # is either drained by _fail or refused (review fix: no request queued after the drain)
            if self._failed:
                raise EngineUnavailable(f"engine failed closed: {self._failed}")
            self._purge_cancelled_locked()
            if len(self._queue) >= self.max_queue:
                raise QueueFull(f"queue full ({self.max_queue})")
            self._queue.append(h)
            self._cv.notify_all()
        self.metrics.inc("ergo_requests_total")
        return h

    def health(self) -> dict:
        live = sum(h is not None for h in self.lanes)
        jobs = list(self._jobs.values())
        return {"ready": self._failed is None and (self._thread is None or self._thread.is_alive()),
                "lanes_busy": live + len(jobs), "lanes_live": live, "lanes_total": len(self.lanes),
                "queued": len(self._queue), "prefilling": len(jobs), "prefill_interleave": self.prefill_interleave,
                "prefill_jobs": [{"lane": j.lane, "chunks_done": j.k, "chunks": len(j.chunks)} for j in jobs],
                "failed": self._failed, "calls": dict(self.calls),
                "decode_buckets": {str(b): {"calls": c, "live_lanes": lv, "padded_lanes": pd}
                                   for b, (c, lv, pd) in sorted(self.bucket_calls.items())}}

    def model_info(self) -> dict:
        rt = self.cfg.runtime
        return {"id": self.model_id, "max_seq": rt.max_seq, "batch_lanes": rt.batch_lanes,
                "vocab_size": self.cfg.model.vocab_size, "mesh_shape": list(rt.mesh_shape)}

    # ---- sync helper
    def generate(self, prompt_ids, params: SamplingParams | dict | None = None, **kw) -> GenerateResult:
        if params is None:
            params = SamplingParams(**kw)
        elif isinstance(params, dict):
            params = SamplingParams(**{**params, **kw})
        req = GenerationRequest(request_id=f"gen-{next(self._ids)}", prompt_ids=tuple(int(t) for t in prompt_ids),
                                max_new_tokens=params.max_new_tokens, temperature=params.temperature,
                                top_p=params.top_p, seed=params.seed)
        h = self.submit(req)
        if self._thread is None:
            while not h.done.is_set():
                if not self.step():
                    self._drain()
        toks: list[int] = []
        last = None
        for ev in h.events():
            toks.extend(ev.token_ids)
            last = ev
        return GenerateResult(tokens=toks, finish_reason=last.finish_reason if last else None, prompt_tokens=len(req.prompt_ids),
                              error=last.error if last else None,
                              ttft_s=(h.t_first - h.t_submit) if h.t_first else None,
                              total_s=time.perf_counter() - h.t_submit)

    # ---- thread
    def start(self) -> "Engine":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="ergo-engine", daemon=True)
            self._thread.start()
        if self._watchdog is None and (self.dispatch_deadline_s or self.channel is not None):
            self._watchdog = threading.Thread(target=self._watch, name="ergo-engine-watchdog", daemon=True)
            self._watchdog.start()
        return self

    def stop(self, *, shutdown_followers: bool = True) -> None:
        """Stop the engine thread, then tell the followers. `shutdown` is published only once the engine thread has
        exited (one command publisher at a time); if it does not exit within `stop_join_s` (a hung collective), the
        abort key is written instead, so followers waiting on the channel exit."""
        self._stop.set()
        self._wake()
        stuck = False
        if self._thread is not None:
            self._thread.join(timeout=self.stop_join_s)
            stuck = self._thread.is_alive()
            if not stuck:
                self._thread = None
        if not stuck:              # the engine thread (the only recorder writer) has exited
            try:
                self._close_flight()
            except Exception:  # noqa: BLE001  (never let the recorder block a stop)
                pass
        if self.channel is None or not shutdown_followers:
            return
        if stuck:
            observe.log("engine_stop_timeout", join_s=self.stop_join_s)
            try:
                self.channel.abort(f"rank 0 engine thread did not stop within {self.stop_join_s:.0f} s")
            except Exception:
                pass
            return
        self.channel.send({"op": "shutdown"})

    # ---- liveness (watchdog thread + idle loop)
    def _check_peers(self, force: bool = False) -> bool:
        """Abort key / follower heartbeats, at most every peer_check_s. False (and the engine failed closed) if a peer
        is gone."""
        if self.channel is None or self._failed:
            return self._failed is None
        now = time.monotonic()
        if not force and now - self._last_peer_check < self.peer_check_s:
            return True
        self._last_peer_check = now
        ab = self.channel.aborted()
        if ab is not None:
            self._fail(f"peer aborted: {ab}")
            return False
        stale = self.channel.stale_followers(self.follower_stale_s) if self.channel.num_processes else {}
        if stale:
            self._fail(f"follower heartbeat stale (> {self.follower_stale_s:.0f} s): {stale}")
            return False
        return True

    def _watch(self) -> None:
        tick = max(0.05, min(1.0, self.peer_check_s / 2))
        while not self._stop.wait(tick):
            if self._failed:
                return
            t0 = self._busy_since
            if self.dispatch_deadline_s and t0 is not None and time.monotonic() - t0 > self.dispatch_deadline_s:
                if self.channel is not None:      # abort key first: followers (and observers) see it no later
                    try:                            # than the errored requests
                        self.channel.abort("rank 0 dispatch watchdog fired")
                    except Exception:
                        pass
                self._fail(f"dispatch watchdog: no result after {self.dispatch_deadline_s:.0f} s "
                           "(collective with a dead peer?)")
                return
            try:
                self._check_peers()
            except Exception as e:  # noqa: BLE001  (a KV-store error is not a peer failure)
                observe.log("warning", msg=f"peer check failed: {e!r}")

    def _wake(self) -> None:
        with self._cv:
            self._cv.notify_all()

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                if not self.step():
                    if self._pending is not None:
                        self._drain()
                        continue
                    with self._cv:
                        if not self._queue and not self._stop.is_set():
                            self._cv.wait(timeout=1.0)
                    if self.channel is not None:
                        self.channel.heartbeat()
                        self._check_peers()
            self._drain()
            self._abandon_jobs("engine stopped during prefill")
        except Exception as e:  # fail closed
            self._fail(f"engine loop crashed: {e!r}")
            observe.log("engine_crash", error=repr(e))
            if self.channel is not None:
                try:
                    self.channel.abort(repr(e))
                except Exception:
                    pass
            raise

    # ---- scheduling
    def _dispatch(self, cmd: dict):
        if self._failed:
            raise EngineUnavailable(f"engine failed closed: {self._failed}")
        if self.channel is not None and not self._check_peers():
            raise EngineUnavailable(f"engine failed closed: {self._failed}")
        self._busy_since = time.monotonic()
        if self.channel is not None:
            self.channel.send(cmd)
        return self.executor.run(cmd)

    def _read(self, x):
        """read_replicated under the dispatch watchdog (the deadline runs from the dispatch)."""
        from ergo_tpu.runtime.programs import read_replicated
        if self._busy_since is None:
            self._busy_since = time.monotonic()
        return read_replicated(x)

    def _free_lanes(self) -> list[int]:
        return [i for i, h in enumerate(self.lanes) if h is None and i not in self._jobs]

    def _ctx_bound(self, lane: int) -> int:
        """Upper bound of the lane's position when the next call starts on device. With pipelining the previous call
        (self._pending) is still in flight and h.generated does not count its tokens yet, so add its per-lane maximum
        (n_steps, or n_rounds x (K+1)) when this lane is in it, capped at the lane's last position (prompt + max_new as
        _prefill caps it). Exact when that call emitted its maximum (full acceptance); never below the real position."""
        h = self.lanes[lane]
        n = len(h.request.prompt_ids)
        pos = n + h.generated
        p = self._pending
        if p is not None and p.snapshot.get(lane) is h:
            pos += p.max_new
        return min(pos, n + int(min(h.request.max_new_tokens, self.cfg.runtime.max_seq - n)))

    def _spec_mode(self, live: list[int]) -> tuple[bool, str]:
        """(use spec_decode for this call?, reason). The ordinary decode is always correct; spec only when it can
        help: few live lanes, greedy (or any lane when spec.sampling: S4 block verification), no lane in back-off."""
        sp = self.spec
        if sp is None:
            return False, "disabled"
        if len(live) > sp.max_lanes:
            return False, "lanes"
        if not getattr(sp, "sampling", False) and any(float(self.lanes[i].request.temperature) > 0.0 for i in live):
            return False, "sampling"
        if any(self._spec_backoff[i] > 0 for i in live):
            return False, "backoff"
        return True, "ok"

    def _call_len(self, use_spec: bool, n_live: int) -> tuple[int, str]:
        """(n_rounds if use_spec else n_steps, reason) of the next call (track serve-policy). The first row of
        runtime.call_len_table whose condition holds gives a short call (capped at the full length); no row / no
        table -> the full call (decode_steps_per_call or the Engine's n_steps; spec.rounds_per_call), reason "full".

        Split guard (review fix): with a call-granular spec policy (`_spec_split_dependent`: several K in
        spec.k_by_ctx, or a break_even table with back-off) a matching row still gives the FULL call, reason
        "spec_guard", for every spec call (K is picked once per call from the call's ctx bound, which includes the
        pending call's n_rounds x (K+1); the EMA / back-off is updated once per call) and for every decode call while a
        live lane is in back-off (back-off counts calls). Short calls would move the K switch, the EMA crossing and the
        back-off span, so sampled tokens (and, on TPU, greedy tokens through verify-KV rounding) would depend on the
        split. Ordinary decode calls with no lane in back-off stay short."""
        full = int(self.spec.rounds_per_call) if use_spec else int(self.n_steps)
        if self.call_len_table:
            # a racy read is fine: a hint for the length of ONE call. LC3+: an unfinished prefill job is queued work
            queued = len(self._queue) + len(self._jobs)
            for cond, n_steps, n_rounds in self.call_len_table:
                if (cond == "queued" and queued > 0) or (cond == "free_lane" and n_live < len(self.lanes)):
                    if self._spec_split_dependent() and (use_spec or any(
                            self._spec_backoff[i] > 0 for i, h in enumerate(self.lanes) if h is not None)):
                        return full, "spec_guard"
                    return max(1, min(full, int(n_rounds if use_spec else n_steps))), cond
        return full, "full"

    def _spec_split_dependent(self) -> bool:
        """True when the spec policy acts per call: several K (spec.k_by_ctx) or auto-off (break_even + back-off)."""
        sp = self.spec
        return sp is not None and (len(sp.all_ks()) > 1 or (bool(sp.break_even) and int(sp.backoff_calls) > 0))

    def step(self) -> bool:
        """One scheduler iteration: admit queued requests (prefill), then one decode (or spec_decode) call. True if
        work was done."""
        if self._failed:
            return False
        self._step_chunks = 0
        did = self._admit()
        live = [i for i, h in enumerate(self.lanes) if h is not None]
        if not live:
            return did
        cancel = [i for i in live if self.lanes[i].cancelled.is_set()]
        use_spec, why = self._spec_mode(live)
        n_call, len_why = self._call_len(use_spec, len(live))
        k_call = None
        if use_spec:
            b = choose_bucket(self.spec.lane_buckets, len(live))
            lanes = live + [i for i in range(len(self.lanes)) if i not in live][: b - len(live)]
            cmd = {"op": "spec_decode", "b": b, "n_rounds": n_call, "lanes": lanes, "cancel": cancel}
            ctx_max = max(self._ctx_bound(i) for i in live)
            k_call = int(self.spec.k)
            if self.spec.k_by_ctx or getattr(self.spec, "k_by_lanes", ()):
                # K by context (the largest live context picks K), capped per lane bucket (k_by_lanes: 2 lanes x K3)
                k_call = self.spec.k_call(b, ctx_max)
                cmd["k"] = k_call
            self.spec_k_log.append((ctx_max, k_call))
        else:
            b = choose_bucket(self.cfg.runtime.decode_lane_buckets, len(live))
            lanes = live + [i for i in range(len(self.lanes)) if i not in live][: b - len(live)]
            cmd = {"op": "decode", "b": b, "n_steps": n_call, "lanes": lanes, "cancel": cancel}
            if self.spec is not None:
                for i in live:          # back-off counts ordinary calls
                    if self._spec_backoff[i] > 0:
                        self._spec_backoff[i] -= 1
        op = cmd["op"]
        if self.spec is not None and self._last_op is not None and op != self._last_op:
            self.metrics.inc("ergo_spec_mode_switches_total", reason=why if op == "decode" else "spec_on")
        self._last_op = op
        self.op_log.append((op, len(live)))
        self.call_len_log.append((op, n_call, len_why))
        snapshot = {i: self.lanes[i] for i in live}
        rec = None
        if self._flight_on():
            try:
                rec = self._flight_begin(cmd, live, snapshot, k_call, len_why)
            except Exception as e:  # noqa: BLE001  (the recorder never fails a dispatch)
                observe.log("warning", msg=f"flight recorder record skipped: {e!r}")
        # spec only: position at dispatch per lane (the ordinary decode never reads it)
        h0 = {i: (h.request.prompt_ids, h.generated) for i, h in snapshot.items()} if op == "spec_decode" else {}
        t0 = time.perf_counter()
        try:
            out = self._dispatch(cmd)
        except EngineUnavailable:
            return False                    # failed closed (peer gone); _fail already errored every request
        self.calls[op] += 1
        acc = self.bucket_calls.setdefault(b, [0, 0, 0])
        acc[0] += 1
        acc[1] += len(live)
        acc[2] += b - len(live)
        self.metrics.inc("ergo_decode_padded_lanes_total", b - len(live), b=b)
        ctx = {i: len(p) + g for i, (p, g) in h0.items()} if op == "spec_decode" else None
        max_new = int(cmd["n_rounds"]) * (k_call + 1) if op == "spec_decode" else int(cmd["n_steps"])
        pend = _Pending(out, snapshot, t0, b, op, ctx, k_call, max_new, rec)
        if k_call is not None and (self.spec.k_by_ctx or getattr(self.spec, "k_by_lanes", ())):
            self.metrics.inc("ergo_spec_calls_by_k_total", k=k_call)
        if self.pipelined:
            prev, self._pending = self._pending, pend
            if prev is not None:
                self._process_decode(prev)
        else:
            self._process_decode(pend)
        return True

    def _drain(self) -> None:
        prev, self._pending = self._pending, None
        if prev is not None:
            self._process_decode(prev)

    def _purge_cancelled_locked(self) -> None:
        """Drop cancelled handles from the queue (caller holds _cv) and finish them with 'cancelled', so dead entries
        never count against max_queue while every lane is busy."""
        if not any(h.cancelled.is_set() for h in self._queue):
            return
        keep: deque[_Handle] = deque()
        for h in self._queue:
            if h.cancelled.is_set():
                h._put(TokenEvent(h.request.request_id, (), True, "cancelled", len(h.request.prompt_ids), 0))
            else:
                keep.append(h)
        self._queue = keep

    def _admit(self) -> bool:
        if self.prefill_interleave:
            return self._admit_interleaved()
        did = False
        while True:
            with self._cv:
                self._purge_cancelled_locked()
                if not self._queue:
                    return did
                free = self._free_lanes()
                if not free:
                    return did
                h = self._queue.popleft()
            if h.cancelled.is_set():
                h._put(TokenEvent(h.request.request_id, (), True, "cancelled", len(h.request.prompt_ids), 0))
                continue
            self._inflight = h
            try:
                self._prefill(h, free[0])
            except EngineUnavailable as e:
                h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), 0,
                                  error=str(e)))
                return did
            except BaseException as e:
                # review fix: any other prefill error (device OOM, lazy-compile AdmissionError, host input error)
                # propagates to _loop -> _fail, which no longer sees this request (_inflight is cleared below), so
                # finish it here first; the client must never wait forever
                h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), 0,
                                  error=f"prefill failed: {e!r}"))
                raise
            finally:
                self._inflight = None
            did = True
            if self._failed or self._stop.is_set():
                return did

    # ---- LC3+: bounded, interleaved prefill admission
    def _now(self) -> float:
        return time.perf_counter()          # same clock as _Handle.t_submit (tests patch it)

    def _reserve_lanes(self) -> None:
        """Drop cancelled prefill jobs (the lane is free again), then give queued requests a free lane each (FIFO)
        and a prefill job. Host only: nothing is dispatched."""
        for lane, job in list(self._jobs.items()):
            if job.h.cancelled.is_set():
                self._jobs.pop(lane, None)
                job.h._put(TokenEvent(job.h.request.request_id, (), True, "cancelled",
                                      len(job.h.request.prompt_ids), 0))
                self.metrics.inc("ergo_prefill_cancelled_total")
        while True:
            with self._cv:
                self._purge_cancelled_locked()
                if not self._queue:
                    break
                free = self._free_lanes()
                if not free:
                    break
                h = self._queue.popleft()
                if self._failed:        # _fail drained the queue meanwhile: finish h, never orphan it
                    h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), 0,
                                      error=self._failed))
                    break
                base, chunks = self._prefill_plan(h, free[0])
                self._jobs[free[0]] = _PrefillJob(h, free[0], base, chunks)
        self.metrics.set("ergo_prefill_jobs", len(self._jobs))

    def _pick_job(self) -> _PrefillJob:
        """Next job to advance: fewest remaining chunks first (ties: submit order, then lane); while a request has
        waited >= prefill_aging_s since submit, every other pick is the oldest such request (no starvation: an aged job
        gets at least every second chunk; and requests behind it are not held for all of its chunks)."""
        now = self._now()
        jobs = list(self._jobs.values())
        aged = [j for j in jobs if now - j.h.t_submit >= self.prefill_aging_s]
        if not aged:
            self._aged_turn = True
        elif self._aged_turn:
            self._aged_turn = False
            return min(aged, key=lambda j: (j.h.t_submit, j.lane))
        else:
            self._aged_turn = True
        return min(jobs, key=lambda j: (j.remaining, j.h.t_submit, j.lane))

    def _admit_interleaved(self) -> bool:
        """Run at most prefill_budget_chunks prefill chunks before the next decode call; no budget while no lane is
        live (nothing would stall). The budget is checked per chunk, so a lane that goes live mid-loop starts it."""
        did = False
        n = 0
        while not (self._failed or self._stop.is_set()):
            self._reserve_lanes()
            if not self._jobs:
                break
            decoding = any(h is not None for h in self.lanes)
            if decoding and n >= self.prefill_budget:
                break
            if not self._run_chunk(self._pick_job(), decoding):
                break
            n += 1
            did = True
        if self._failed:        # a watchdog _fail may race a job insert: error what is left (a repeat end is a no-op)
            self._abandon_jobs(self._failed)
        return did

    def _run_chunk(self, job: _PrefillJob, decoding: bool) -> bool:
        """Dispatch the job's next chunk; on its last chunk read the first token and make the lane live. False if
        the engine failed closed (the request is errored)."""
        h = job.h
        cp, nv = job.chunks[job.k]
        last = job.k == len(job.chunks) - 1
        if job.t0 is None:
            job.t0 = time.perf_counter()
        inp = dict(job.base, tokens=list(h.request.prompt_ids[job.start:job.start + nv]), start=job.start,
                   n_valid=nv, finalize=last)
        try:
            out = self._dispatch({"op": "prefill", "cp": cp, "input": inp})
            self.calls["prefill"] += 1
            self._step_chunks += 1
            job.k += 1
            job.start += nv
            self.prefill_log.append((job.lane, job.k - 1, len(job.chunks), decoding))
            if decoding:
                self.metrics.inc("ergo_prefill_interleaved_chunks_total")
            if last:
                # _inflight first, then pop: a watchdog _fail in between must still see h (a repeat end is a no-op)
                self._inflight = h          # _fail (watchdog) errors it while the first-token read blocks
                self._jobs.pop(job.lane, None)      # pop: a watchdog _fail may have cleared the jobs meanwhile
                if self.pipelined and self._pending is not None:
                    # read the in-flight decode call before blocking on the first token: the live lanes' tokens of
                    # that call are delivered now, not after this chunk (gap <= one chunk + one call)
                    self._drain()
                self._prefill_finish(h, job.lane, out, job.t0)
        except EngineUnavailable as e:
            self._jobs.pop(job.lane, None)
            h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), 0, error=str(e)))
            return False
        except BaseException as e:
            # as _admit: finish the request before the error reaches _loop -> _fail (which errors the other jobs)
            self._jobs.pop(job.lane, None)
            h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), 0,
                              error=f"prefill failed: {e!r}"))
            raise
        finally:
            self._inflight = None
            self.metrics.set("ergo_prefill_jobs", len(self._jobs))
        return True

    def _abandon_jobs(self, why: str) -> None:
        """Error every unfinished prefill job (engine stop / fail closed): no client waits on a reserved lane."""
        jobs, self._jobs = list(self._jobs.values()), {}
        for j in jobs:
            j.h._put(TokenEvent(j.h.request.request_id, (), True, "error", len(j.h.request.prompt_ids), 0, error=why))

    # ---- prefill (shared by both schedulers)
    def _prefill_plan(self, h: _Handle, lane: int) -> tuple[dict, list[tuple[int, int]]]:
        """(input fields shared by every chunk, chunk plan) of the request on `lane`."""
        req = h.request
        ids = req.prompt_ids
        n = len(ids)
        rt = self.cfg.runtime
        max_new = int(min(req.max_new_tokens, rt.max_seq - n))
        seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "little")
        base = dict(lane=lane, max_new=max_new, temperature=float(req.temperature), top_p=float(req.top_p),
                    seed=int(seed) & 0xFFFFFFFF, thinking_open=bool(ids[-1] == CTRL["ctrl1"]))
        return base, plan_prompt_chunks(n, rt)

    def _prefill(self, h: _Handle, lane: int) -> None:
        """Whole prompt, chunk after chunk (the pre-LC3 scheduler)."""
        base, chunks = self._prefill_plan(h, lane)
        ids = list(h.request.prompt_ids)
        t0 = time.perf_counter()
        start = 0
        out = None
        for k, (cp, nv) in enumerate(chunks):
            inp = dict(base, tokens=ids[start:start + nv], start=start, n_valid=nv, finalize=k == len(chunks) - 1)
            out = self._dispatch({"op": "prefill", "cp": cp, "input": inp})
            self.calls["prefill"] += 1
            self._step_chunks += 1
            start += nv
        self._prefill_finish(h, lane, out, t0)

    def _prefill_finish(self, h: _Handle, lane: int, out, t0: float) -> None:
        """Read the finalize chunk's output; first token to the client, lane live unless already finished.
        ergo_prefill_seconds: first chunk dispatch -> this read (LC3+: includes the interleaved decode calls)."""
        req = h.request
        n = len(req.prompt_ids)
        tok = int(self._read(out.token))
        fin = bool(self._read(out.finished))
        reason = int(self._read(out.finish_reason))
        healthy = bool(self._read(out.health))
        self._busy_since = None
        if self._failed:          # the watchdog fired while we were blocked; the request is already errored
            return
        dt = time.perf_counter() - t0
        self.metrics.observe("ergo_prefill_seconds", dt)
        self.metrics.inc("ergo_prefill_tokens_total", n)
        if not healthy:
            h._put(TokenEvent(req.request_id, (), True, "error", n, 0, error="replica health check failed"))
            self._fail("health flag false after prefill")
            return
        h.lane = lane
        h.generated = 1
        if self.spec is not None:           # a new request on this lane: fresh acceptance statistics
            self._spec_ema[lane], self._spec_backoff[lane], self._spec_window[lane] = None, 0, [0, 0]
        self.metrics.inc("ergo_generated_tokens_total")
        if fin:
            h._put(TokenEvent(req.request_id, (tok,), True, REASONS.get(reason, "stop"), n, 1))
        else:
            self.lanes[lane] = h
            h._put(TokenEvent(req.request_id, (tok,), False, None, n, 1))

    def _spec_check(self, tokens, counts, stats, rounds: int, k: int | None = None) -> str | None:
        """Fail-closed self-check of one spec_decode output (§7) of a program at K = k (None: spec.k); None = OK."""
        K = int(self.spec.k if k is None else k)
        V = int(self.cfg.model.vocab_size)
        if stats.ndim != 2 or stats.shape[1] != K + 1:
            return f"spec_stats shape {tuple(stats.shape)} != (b, K+1 = {K + 1}): program / K mismatch"
        if not 0 <= rounds <= int(self.spec.rounds_per_call):
            return f"rounds {rounds} outside [0, {self.spec.rounds_per_call}]"
        if (counts < 0).any() or (counts > rounds * (K + 1)).any():
            return f"counts {counts.tolist()} > rounds {rounds} x (K+1)"
        for lane in range(tokens.shape[0]):
            c = int(counts[lane])
            row = tokens[lane]
            if ((row[:c] < 0) | (row[:c] >= V)).any() or (row[c:] != -1).any():
                return f"lane {lane}: ids outside [0, V) within counts or not -1 past counts"
            st = stats[lane]
            n_r = int(st.sum())
            if (st < 0).any() or n_r > rounds or c < n_r or c > int(((np.arange(K + 1) + 1) * st).sum()):
                return f"lane {lane}: spec_stats {st.tolist()} inconsistent with counts {c} / rounds {rounds}"
        return None

    def _spec_account(self, p: _Pending, counts, stats, rounds: int) -> None:
        """Metrics (§7) + per-lane EMA auto-off and the acceptance-collapse alarm (§4)."""
        sp = self.spec
        dt = time.perf_counter() - p.t_dispatch
        m = self.metrics
        m.inc("ergo_spec_calls_total")
        if rounds:
            m.observe("ergo_spec_round_seconds", dt / rounds)
        for lane in p.snapshot:
            s = observe.spec_stats_summary(stats[lane])
            n_r, acc = s["rounds"], s["accepted"]
            if n_r == 0:
                continue
            m.inc("ergo_spec_rounds_total", n_r)
            m.inc("ergo_spec_drafted_tokens_total", s["drafted"])
            m.inc("ergo_spec_accepted_tokens_total", acc)
            for n_em, cnt in s["emitted_hist"].items():
                m.inc("ergo_spec_emitted_per_round", cnt, emitted=n_em)
            for k, cnt in enumerate(s["accept_by_position"], start=1):
                if cnt:
                    m.inc("ergo_spec_accept_by_position", cnt, k=k)
            L = s["L"]
            a = float(sp.ema_alpha)
            e = self._spec_ema[lane]
            e = L if e is None else a * L + (1 - a) * e
            self._spec_ema[lane] = e
            be = sp.break_even_at((p.ctx or {}).get(lane, 0), p.b)     # the call's lane bucket table
            if be > 0 and e < be and sp.backoff_calls > 0:
                self._spec_backoff[lane] = int(sp.backoff_calls)
                self._spec_ema[lane] = None         # the probe after the back-off starts a fresh EMA
                m.inc("ergo_spec_backoff_total")
            w = self._spec_window[lane]
            w[0] += n_r
            w[1] += acc
            if w[0] >= 64:
                if w[1] / w[0] < 0.5:
                    m.inc("ergo_spec_acceptance_collapse_total")
                    observe.log("spec_acceptance_collapse", lane=lane, rounds=w[0], accepted=w[1])
                self._spec_window[lane] = [0, 0]
        n_tok = int(counts.sum())
        if dt > 0:
            m.set("ergo_spec_tokens_per_second", n_tok / dt)

    def _process_decode(self, p: _Pending) -> None:
        tokens = self._read(p.out.tokens)
        counts = self._read(p.out.counts)
        finished = self._read(p.out.finished)
        reasons = self._read(p.out.finish_reason)
        healthy = bool(self._read(p.out.health))
        spec = p.op == "spec_decode"
        if spec:
            stats = self._read(p.out.spec_stats)
            rounds = int(self._read(p.out.rounds))
            # S4 §6: correction drawn from P because rho_tau = 0 (expected 0). Read BEFORE the watchdog clock is
            # cleared: _read re-arms _busy_since when it is None, and an armed clock on an idle engine fails it closed
            # dispatch_deadline_s later (incident chat-s-20261206).
            fb = getattr(p.out, "residual_fallback", None)
            n_fb = int(self._read(fb).sum()) if fb is not None else 0
        self._busy_since = None
        if self._failed:
            return
        t_read = time.perf_counter()
        dt = t_read - p.t_dispatch
        # per-call time: from when this call could start running (its dispatch, or the end of the previous call's
        # read, whichever is later) to the end of its read. With pipelining call N is dispatched while N-1 runs and
        # read after N+1 is dispatched, so dispatch-to-read (dt) spans about two calls; this interval does not.
        prev_read, self._last_read_t = self._last_read_t, t_read
        call_dt = t_read - max(p.t_dispatch, prev_read if prev_read is not None else p.t_dispatch)
        n_tok = int(counts.sum())
        if p.rec is not None:
            self._flight_end(p.rec, dt, n_tok, rounds if spec else None, healthy, call_dt)
        self.metrics.observe("ergo_spec_call_seconds" if spec else "ergo_decode_call_seconds", dt, b=p.b)
        self.metrics.inc("ergo_generated_tokens_total", n_tok)
        if not healthy:
            self._fail(f"health flag false after {p.op}")
            return
        if spec:
            bad = self._spec_check(tokens, counts, stats, rounds, p.k)
            if bad is not None:
                self._fail(f"spec_decode self-check failed: {bad}")
                return
            self._spec_account(p, counts, stats, rounds)
            if n_fb:
                self.metrics.inc("ergo_spec_residual_fallback_total", n_fb)
                observe.log("spec_residual_fallback", count=n_fb)
        for lane, h in p.snapshot.items():
            if self.lanes[lane] is not h:
                continue          # request already finished/failed; stale output
            c = int(counts[lane])
            toks = tuple(int(t) for t in tokens[lane, :c])
            h.generated += c
            fin = bool(finished[lane])
            if fin:
                self.lanes[lane] = None
                h._put(TokenEvent(h.request.request_id, toks, True, REASONS.get(int(reasons[lane]), "stop"),
                                  len(h.request.prompt_ids), h.generated))
            elif toks:
                h._put(TokenEvent(h.request.request_id, toks, False, None, len(h.request.prompt_ids), h.generated))

    # ---- flight recorder (host only, never inside jit)
    def _flight_on(self) -> bool:
        return bool(self.flight.maxlen) or bool(self._flight_path)

    def _flight_begin(self, cmd: dict, live: list[int], snapshot: dict, k_call: int | None, why: str) -> dict:
        from ergo_tpu.runtime.compile import watch_state
        spec = cmd["op"] == "spec_decode"
        return {"seq": next(self._flight_seq), "t": round(time.time(), 6), "op": cmd["op"], "b": int(cmd["b"]),
                "live": len(live), "lanes": list(live), "k": k_call,
                "n_steps": None if spec else int(cmd["n_steps"]), "n_rounds": int(cmd["n_rounds"]) if spec else None,
                "len_reason": why,
                # host-known position per live lane at dispatch (prompt + tokens read so far; with pipelining the
                # in-flight previous call is not counted yet)
                "pos": [_host_pos(snapshot[i]) for i in live],
                "queued": len(self._queue), "prefilling": len(self._jobs),
                # prefill chunks dispatched in this step before this call (0: call_ms is the call alone)
                "chunks": int(self._step_chunks),
                "compiles": int(watch_state().get("compiles", 0)),
                "pipelined": bool(self.pipelined)}

    def _flight_end(self, rec: dict, dt: float, n_tok: int, rounds: int | None, healthy: bool,
                    call_dt: float | None = None) -> None:
        """`wall_ms`: dispatch-to-read latency (pipelined: about two calls' device time plus the predecessor's tail).
        `call_ms`: read end minus max(dispatch, previous read end), the per-call time to fit a + n x step on."""
        rec["wall_ms"] = round(dt * 1e3, 3)
        rec["call_ms"] = round((dt if call_dt is None else call_dt) * 1e3, 3)
        rec["tokens"] = n_tok
        if rounds is not None:
            rec["rounds"] = rounds
        rec["healthy"] = healthy
        self.flight.append(rec)
        if self._flight_path:
            try:
                if self._flight_file is None:
                    self._flight_file = open(self._flight_path, "a", encoding="utf-8")  # noqa: SIM115
                self._flight_file.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self._flight_file.flush()
            except OSError as e:     # the recorder never fails the engine: log once and stop writing the file
                observe.log("warning", msg=f"flight recorder file disabled: {e!r}")
                self._flight_path = None

    def _close_flight(self) -> None:
        f, self._flight_file = self._flight_file, None
        if f is not None:
            f.close()

    def fail(self, why: str) -> None:
        """Fail closed from outside the engine (e.g. a live compile after READY in serve mode, compile.mark_ready)."""
        self._fail(why)

    def _fail(self, why: str) -> None:
        with self._fail_lock:
            if self._failed:
                return
            self._failed = why
        h = self._inflight
        if h is not None:
            h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), 0, error=why))
        self._abandon_jobs(why)
        observe.log("engine_failed_closed", reason=why)
        for i, h in enumerate(self.lanes):
            if h is not None:
                h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), h.generated,
                                  error=why))
                self.lanes[i] = None
        with self._cv:
            while self._queue:
                h = self._queue.popleft()
                h._put(TokenEvent(h.request.request_id, (), True, "error", len(h.request.prompt_ids), 0, error=why))


def special_mask_from_tokenizer(tokenizer, vocab_size: int) -> np.ndarray | None:
    """G's `ErgoTokenizer.sampler_special_mask(V)` (special ids minus ctrl2), or None when unavailable."""
    if tokenizer is None:
        return None
    fn = getattr(tokenizer, "sampler_special_mask", None)
    return None if fn is None else np.asarray(fn(vocab_size), np.bool_)
