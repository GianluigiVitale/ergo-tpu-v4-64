"""Track LC3+ (runtime.prefill_interleave): bounded, interleaved prefill admission. Stub model, real programs and
sampler on 32 fake CPU devices, the engine driven step by step (deterministic command order).

- sequential single requests: tokens byte-identical to the pre-LC3 scheduler (and to the stub reference);
- concurrency: every request == its solo output, pipelined or not, budget 1 / 2;
- inter-token gap: between two decode calls of a live lane at most prefill_budget_chunks prefill chunks run (the old
  scheduler runs the whole multi-chunk prompt there: the check discriminates);
- no budget while no lane is live; fewest remaining chunks first; aging cap (no starvation);
- cancel mid-prefill frees the lane, drops the job, the lane's next request is exact;
- gate_cache_write style: a prefill chunk writes only its lane's KV rows, a decode call never writes the KV rows of a
  lane that is mid-prefill (it rides as a padding lane, live=False on device);
- 0 compiles after warm-up (same command shapes as the old scheduler); lowered programs unchanged by the flags.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import pytest

from ergo_tpu.runtime import observe
from ergo_tpu.runtime.engine import Engine
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.runtime import stub_model as stub


def prompt(n, off=20):
    return [(off + 7 * i) % 500 + 12 for i in range(n)]


def ref_greedy(host, ids, n):
    toks = list(ids)
    for _ in range(n):
        toks.append(int(np.argmax(stub.np_logits(host, toks))))
    return toks[len(ids):]


def with_rt(cfg, **rt):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, **rt))


@pytest.fixture()
def make(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights

    def mk(interleave=True, pipelined=False, **rt):
        # Cp 32 only (programs have prefill[32]): a 120-token prompt is 4 chunks with max_seq 128
        ecfg = with_rt(cfg, prefill_interleave=interleave, prefill_chunks=rt.pop("prefill_chunks", (32,)), **rt)
        return Engine(ecfg, programs, w, None, mesh=mesh, metrics=observe.Metrics(), pipelined=pipelined)
    return mk


def spy(eng, kv_hash=False):
    """Log every command with the host view at dispatch (live lanes, reserved lanes); optionally a per-lane hash of
    the stub KV ([C, B, S, H]) after the command (entry 0 of `hashes` = before the first command)."""
    log, hashes = [], []
    run = eng.executor.run

    def lane_hashes():
        kv = np.asarray(eng.executor.state.kv.local_k[0])
        return [hashlib.sha256(np.ascontiguousarray(kv[:, i]).tobytes()).hexdigest() for i in range(kv.shape[1])]

    if kv_hash:
        hashes.append(lane_hashes())

    def f(cmd):
        rec = {"op": cmd["op"], "live": [i for i, h in enumerate(eng.lanes) if h is not None], "jobs": sorted(eng._jobs)}
        if cmd["op"] == "prefill":
            rec.update(lane=int(cmd["input"]["lane"]), cp=int(cmd["cp"]), finalize=bool(cmd["input"]["finalize"]))
        else:
            rec.update(b=int(cmd["b"]), lanes=list(cmd["lanes"]))
        log.append(rec)
        out = run(cmd)
        rec["out"] = id(out)
        if kv_hash:
            hashes.append(lane_hashes())
        return out
    eng.executor.run = f
    return log, hashes


def submit(eng, rid, ids, n, **kw):
    return eng.submit(GenerationRequest(rid, tuple(ids), n, temperature=kw.pop("temperature", 0.0), **kw))


def drive(eng, hs, max_steps=3000):
    for _ in range(max_steps):
        if all(h.done.is_set() for h in hs):
            break
        if not eng.step():
            eng._drain()
    eng._drain()
    assert all(h.done.is_set() for h in hs)


def collect(h):
    toks, last = [], None
    while not h._q.empty():
        ev = h._q.get()
        toks.extend(ev.token_ids)
        last = ev
    assert last is not None and last.finished
    return toks, last


def solo(make, ids, n):
    eng = make(interleave=False)
    h = submit(eng, "solo", ids, n)
    drive(eng, [h])
    return collect(h)[0]


def max_gap(log, lane):
    """Most prefill chunks dispatched between two consecutive decode calls in which `lane` is live (device-time gap
    of that lane's tokens, in prefill chunks)."""
    gap, cur, seen = 0, 0, False
    for r in log:
        if r["op"] == "prefill":
            cur += 1
        elif lane in r["live"]:
            if seen:
                gap = max(gap, cur)
            seen, cur = True, 0
    return gap


REQS = [(prompt(120, 3), 5, 0.0, None), (prompt(10, 1), 40, 0.0, None), (prompt(70, 9), 9, 0.9, 7),
        (prompt(33, 5), 13, 0.0, None), (prompt(1, 2), 6, 1.0, 11)]


def test_config_defaults_and_validation(cfg):
    rt = cfg.runtime
    assert rt.prefill_interleave is False and rt.prefill_budget_chunks == 1 and rt.prefill_aging_s == 5.0
    with pytest.raises(ValueError, match="prefill_budget_chunks"):
        with_rt(cfg, prefill_budget_chunks=0).validate(device_count=32)
    with pytest.raises(ValueError, match="prefill_aging_s"):
        with_rt(cfg, prefill_aging_s=0.0).validate(device_count=32)
    from ergo_tpu.config import RuntimeConfig
    back = RuntimeConfig.from_json(with_rt(cfg, prefill_interleave=True, prefill_budget_chunks=2).runtime.to_json())
    assert back.prefill_interleave is True and back.prefill_budget_chunks == 2


@pytest.mark.parametrize("pipelined", [False, True])
def test_sequential_requests_byte_identical_to_old_scheduler(make, stub_weights, pipelined):
    _, host = stub_weights
    outs = {}
    for interleave in (False, True):
        eng = make(interleave=interleave, pipelined=pipelined)
        got = []
        for i, (ids, n, t, seed) in enumerate(REQS):
            h = submit(eng, f"s{i}", ids, n, temperature=t, top_p=0.95 if t else 1.0, seed=seed)
            drive(eng, [h])
            toks, last = collect(h)
            got.append((toks, last.finish_reason, last.completion_tokens))
        outs[interleave] = got
        assert not eng._jobs and eng.health()["prefilling"] == 0
    assert outs[True] == outs[False]
    for (ids, n, t, _), (toks, _, _) in zip(REQS, outs[True]):
        if t == 0.0:
            assert toks == ref_greedy(host, ids, min(n, 128 - len(ids)))[: len(toks)]


@pytest.mark.parametrize("pipelined,budget", [(False, 1), (True, 1), (True, 2)])
def test_concurrent_requests_equal_solo(make, pipelined, budget):
    solo = []
    for i, (ids, n, t, seed) in enumerate(REQS):
        eng = make(interleave=False)
        h = submit(eng, f"x{i}", ids, n, temperature=t, top_p=0.95 if t else 1.0, seed=seed)
        drive(eng, [h])
        solo.append(collect(h)[0])
    eng = make(pipelined=pipelined, prefill_budget_chunks=budget)
    hs = [submit(eng, f"c{i}", ids, n, temperature=t, top_p=0.95 if t else 1.0, seed=seed)
          for i, (ids, n, t, seed) in enumerate(REQS)]          # 5 requests > 4 lanes: one waits in the queue
    drive(eng, hs)
    assert [collect(h)[0] for h in hs] == solo
    assert eng.health()["lanes_busy"] == 0 and eng.health()["prefilling"] == 0


@pytest.mark.parametrize("pipelined", [False, True])
def test_inter_token_gap_bounded_by_one_chunk(make, stub_weights, pipelined):
    """A decodes; B (120 tokens = 4 chunks of 32) arrives: old scheduler -> A waits 4 chunks between two decode calls;
    LC3+ budget 1 -> at most 1 chunk (budget 2 -> 2); every output identical across schedulers and == reference."""
    _, host = stub_weights
    a, b = prompt(10, 1), prompt(120, 3)
    res = {}
    for interleave, budget in ((False, 1), (True, 1), (True, 2)):
        eng = make(interleave=interleave, pipelined=pipelined, prefill_budget_chunks=budget)
        log, _ = spy(eng)
        ha = submit(eng, "A", a, 60)
        eng.step()
        eng.step()
        assert eng.lanes.count(None) == 3                   # A is live
        hb = submit(eng, "B", b, 5)
        drive(eng, [ha, hb])
        lane_a = next(r["live"][0] for r in log if r["op"] == "decode")
        res[(interleave, budget)] = (max_gap(log, lane_a), collect(ha)[0], collect(hb)[0])
        if interleave:
            inter = [r for r in log if r["op"] == "prefill" and r["live"]]
            assert len(inter) == 4 and eng.metrics.get("ergo_prefill_interleaved_chunks_total") == 4
    assert res[(False, 1)][0] == 4
    assert res[(True, 1)][0] == 1 and res[(True, 2)][0] == 2
    assert res[(True, 1)][1:] == res[(True, 2)][1:] == res[(False, 1)][1:]
    assert res[(True, 1)][1] == solo(make, a, 60) and res[(True, 1)][2] == solo(make, b, 5)
    assert res[(True, 1)][2] == ref_greedy(host, b, 5)[: len(res[(True, 1)][2])]


def test_no_budget_while_idle_and_fewest_chunks_first(make):
    """Idle engine, burst of long (4 chunks), mid (2), short (1) submitted in that order: the short one is prefilled
    first; while no lane is live there is no budget (the first step runs exactly the short job, which goes live,
    then the budget of 1 applies); then mid, then long."""
    eng = make(prefill_aging_s=1e9)          # ordering only (a slow CPU host must not age the jobs)
    log, _ = spy(eng)
    hs = [submit(eng, "long", prompt(120, 3), 4), submit(eng, "mid", prompt(50, 4), 4),
          submit(eng, "short", prompt(20, 5), 30)]
    eng.step()
    pre = [r for r in log if r["op"] == "prefill"]
    assert len(pre) == 1 and pre[0]["finalize"] and log[-1]["op"] == "decode"
    assert eng.health()["prefilling"] == 2 and eng.health()["lanes_busy"] == 3 and eng.health()["lanes_live"] == 1
    drive(eng, hs)
    fin_order = [r["lane"] for r in log if r["op"] == "prefill" and r["finalize"]]
    lanes = {rid: lane for rid, lane in zip(("long", "mid", "short"), (0, 1, 2))}     # FIFO lane reservation
    assert fin_order == [lanes["short"], lanes["mid"], lanes["long"]]
    # at most one chunk between consecutive decode calls once a lane is live
    assert max_gap(log, lanes["short"]) <= 1


def test_no_budget_when_nothing_decodes(make):
    """One long prompt on an idle engine: all its chunks run back to back in one step (nothing stalls)."""
    eng = make()
    log, _ = spy(eng)
    h = submit(eng, "L", prompt(120, 3), 3)
    eng.step()
    assert [r["op"] for r in log] == ["prefill"] * 4 + ["decode"]
    drive(eng, [h])


def test_aging_cap_prevents_starvation(make):
    """Budget 1, A decoding, a long job and a stream of 1-chunk requests (one new per step, finishing at prefill):
    fewest-first alone starves the long job; with the aging cap it finishes within aging + its chunks steps."""
    def run(aging_s):
        # 1-step decode calls while work is queued: A outlives the 29 steps
        eng = make(prefill_aging_s=aging_s, call_len_table=(("queued", 1, 1),))
        clock = [0.0]
        eng._now = lambda: clock[0]
        ha = submit(eng, "A", prompt(10, 1), 117)
        ha.t_submit = 0.0
        eng.step()
        hl = submit(eng, "long", prompt(120, 3), 2)
        hl.t_submit = clock[0]
        shorts, done_at = [], None
        for step in range(1, 30):
            clock[0] = float(step)
            hs = submit(eng, f"s{step}", prompt(5, step), 1)        # max_new 1: finishes at its prefill
            hs.t_submit = clock[0]
            shorts.append(hs)
            eng.step()
            if done_at is None and hl.lane is not None:
                done_at = step
        return done_at, eng
    starved, _ = run(1e9)
    assert starved is None                                          # never prefilled to the end in 29 steps
    done_at, eng = run(5.0)
    # waits until aged (5 s = 5 steps), then gets every other chunk (alternation with fewest-first): 4 chunks -> live
    # by step 5 + 2 * 4 - 2 = 11
    assert done_at is not None and done_at <= 5 + 2 * 4 - 2, done_at
    # review fix (aging no longer strict FIFO): once aged, the long job and the 1-chunk requests alternate, so a short
    # request behind the aged long prompt waits one chunk, not all its remaining chunks
    picks = [(lane, n) for lane, _, n, _ in eng.prefill_log]
    first_long = next(i for i, (_, n) in enumerate(picks) if n == 4)
    seq = [n == 4 for _, n in picks[first_long:first_long + 6]]
    # long, short, long, short, long, then long again: its last chunk ties the shorts on fewest remaining (1) and
    # wins on submit order
    assert seq == [True, False, True, False, True, True], picks


@pytest.mark.parametrize("pipelined", [False, True])
def test_cancel_mid_prefill_frees_the_lane(make, pipelined):
    eng = make(pipelined=pipelined)
    log, _ = spy(eng)
    ha = submit(eng, "A", prompt(10, 1), 80)
    eng.step()
    hb = submit(eng, "B", prompt(120, 3), 5)
    eng.step()
    eng.step()
    lane_b = next(iter(eng._jobs))
    assert eng._jobs[lane_b].k == 2 and eng.health()["prefill_jobs"] == [{"lane": lane_b, "chunks_done": 2,
                                                                          "chunks": 4}]
    hb.cancel()
    n_pre = eng.calls["prefill"]
    eng.step()
    toks, last = collect(hb)
    assert last.finish_reason == "cancelled" and toks == [] and last.completion_tokens == 0
    assert not eng._jobs and lane_b in eng._free_lanes() and eng.calls["prefill"] == n_pre
    assert eng.metrics.get("ergo_prefill_cancelled_total") == 1
    # the freed lane (partial KV of B) serves the next request exactly
    hc = submit(eng, "C", prompt(40, 6), 12)
    drive(eng, [ha, hc])
    assert [r["lane"] for r in log if r["op"] == "prefill"][-1] == lane_b
    assert collect(hc)[0] == solo(make, prompt(40, 6), 12)
    assert collect(ha)[0] == solo(make, prompt(10, 1), 80)


def test_stop_and_fail_error_unfinished_jobs(make):
    eng = make()
    submit(eng, "A", prompt(10, 1), 80)
    eng.step()
    hb = submit(eng, "B", prompt(120, 3), 5)
    eng.step()
    assert eng._jobs
    eng._fail("test failure")
    toks, last = collect(hb)
    assert last.finish_reason == "error" and last.error == "test failure" and not eng._jobs


@pytest.mark.parametrize("pipelined", [False, True])
def test_kv_rows_of_other_lanes_untouched(make, pipelined):
    """gate_cache_write style on the engine: two lanes decode (decode[4]: the reserved lane rides as a padding lane)
    while a 4-chunk prompt is admitted. A prefill chunk changes only its own lane's KV rows; a decode call never
    changes the rows of a lane that is mid-prefill (nor of any non-live lane)."""
    eng = make(pipelined=pipelined)
    log, hashes = spy(eng, kv_hash=True)
    ha = submit(eng, "A", prompt(10, 1), 60)
    hc = submit(eng, "C", prompt(12, 4), 60)
    eng.step()
    eng.step()
    hb = submit(eng, "B", prompt(120, 3), 5)
    drive(eng, [ha, hb, hc])
    padded_mid_prefill = 0
    for i, r in enumerate(log):
        before, after = hashes[i], hashes[i + 1]
        changed = {lane for lane in range(len(before)) if before[lane] != after[lane]}
        if r["op"] == "prefill":
            assert changed == {r["lane"]}, (i, r, changed)            # its own rows (the hash sees the write)
        else:
            assert not (changed & set(r["jobs"])), (i, r, changed)
            assert changed <= set(r["live"]), (i, r, changed)
            padded_mid_prefill += bool(set(r["jobs"]) & set(r["lanes"]))
    assert padded_mid_prefill >= 3                 # the reserved lane was in decode[4]'s lanes during its prefill
    assert all(len(collect(h)[0]) > 0 for h in (ha, hb, hc))


def test_zero_compiles_after_warmup(make):
    """Same command shapes as the old scheduler: after the old scheduler ran the workload, LC3+ compiles nothing."""
    from ergo_tpu.runtime import compile as cmp
    cmp.install_compile_watch()
    try:
        # engines (and their initial state: the stub's init_kv jits a fresh lambda) are built before the count
        engs = [make(interleave=False), make(pipelined=False), make(pipelined=True)]
        for k, eng in enumerate(engs):
            hs = [submit(eng, f"w{i}", ids, n, temperature=t, seed=seed) for i, (ids, n, t, seed) in enumerate(REQS)]
            drive(eng, hs)
            if k == 0:
                cmp._reset_watch_for_tests()
        assert cmp.watch_state()["compiles"] == 0
    finally:
        cmp._reset_watch_for_tests()


def test_flags_leave_the_lowered_programs_identical(cfg, mesh):
    from ergo_tpu.runtime import programs as pg
    on = with_rt(cfg, prefill_interleave=True, prefill_budget_chunks=3, prefill_aging_s=1.5)
    for kind, arg in (("decode", 1), ("decode", 4), ("prefill", 32)):
        assert pg.lowered_program_text(cfg, mesh, kind, arg) == pg.lowered_program_text(on, mesh, kind, arg), kind


def test_queued_call_len_counts_prefill_jobs(make):
    """runtime.call_len_table 'queued': an unfinished prefill job is queued work (short calls while it is admitted)."""
    eng = make(call_len_table=(("queued", 2, 1),))
    submit(eng, "A", prompt(10, 1), 60)
    eng.step()
    hb = submit(eng, "B", prompt(120, 3), 5)
    eng.step()
    assert eng._jobs and not eng._queue
    assert eng.call_len_log[-1] == ("decode", 2, "queued")
    drive(eng, [hb])
    assert eng.call_len_log[-1][2] == "full"


def emission_gaps(eng, log, lane_of):
    """Device work between consecutive token deliveries to the request on `lane_of()`: a read of a command's output
    completes once every earlier dispatched command has run, so a delivery happens at device position
    max(positions read so far). Returns [(prefill chunks, decode calls)] in the window (prev delivery, this one]."""
    pos, marks = [-1], []

    def at(out):
        return next(i for i in range(len(log) - 1, -1, -1) if log[i].get("out") == id(out))
    proc, fin = eng._process_decode, eng._prefill_finish

    def process(p):
        pos[0] = max(pos[0], at(p.out))
        lane = lane_of()
        h = eng.lanes[lane] if lane is not None else None
        n0 = h._q.qsize() if h is not None else None
        proc(p)
        if h is not None and h._q.qsize() > n0:
            marks.append(pos[0])

    def finish(h, lane, out, t0):
        pos[0] = max(pos[0], at(out))
        return fin(h, lane, out, t0)
    eng._process_decode, eng._prefill_finish = process, finish

    def drain():
        prev, eng._pending = eng._pending, None
        if prev is not None:
            process(prev)
    eng._drain = drain

    def gaps():
        out = []
        for a, b in zip(marks, marks[1:]):
            win = log[a + 1:b + 1]
            out.append((sum(r["op"] == "prefill" for r in win), sum(r["op"] != "prefill" for r in win)))
        return out
    return gaps


@pytest.mark.parametrize("pipelined", [False, True])
def test_delivered_token_gap_one_chunk_one_call(make, pipelined):
    """Review fix (LC3 bar 'max inter-token gap <= one chunk + one call', measured where the client sees it: token
    DELIVERY, not dispatch). A decodes; B (4 chunks) and C (2 chunks) arrive. Pipelined, the finalize chunk's blocking
    first-token read used to come before the read of the in-flight decode call, so A's tokens of that call waited for
    the previous step's chunk + call + the finalize chunk (2 chunks). Now every delivery window holds <= 1 chunk and
    <= 1 decode call (the in-flight call is read before the blocking first-token read)."""
    # 1-step decode calls while prefill work is queued: A (<= 118 tokens at max_seq 128) outlives the 6 chunks
    eng = make(pipelined=pipelined, prefill_aging_s=1e9, call_len_table=(("queued", 1, 1),))
    log, _ = spy(eng)
    ha = submit(eng, "A", prompt(10, 1), 100)
    eng.step()
    lane_a = ha.lane
    assert lane_a is not None
    gaps = emission_gaps(eng, log, lambda: lane_a if eng.lanes[lane_a] is ha else None)
    eng.step()
    eng.step()
    hb = submit(eng, "B", prompt(120, 3), 5)
    hc = submit(eng, "C", prompt(50, 4), 5)
    drive(eng, [ha, hb, hc])
    g = gaps()
    assert sum(c for c, _ in g) == 6                      # all 6 chunks ran while A was delivering tokens
    assert max(c for c, _ in g) == 1 and max(d for _, d in g) == 1, g
    assert collect(ha)[0] == solo(make, prompt(10, 1), 100)
    assert collect(hb)[0] == solo(make, prompt(120, 3), 5) and collect(hc)[0] == solo(make, prompt(50, 4), 5)


def test_fail_between_finalize_pop_and_inflight_still_ends_the_request(make):
    """Review fix: a watchdog _fail landing right after the finalize chunk's job is popped must still end the request
    (it is _inflight before the pop)."""
    eng = make()
    submit(eng, "A", prompt(10, 1), 80)
    eng.step()
    hb = submit(eng, "B", prompt(20, 3), 5)            # 1 chunk: the next chunk is its finalize

    class FailOnPop(dict):
        def pop(self, k, *d):
            v = super().pop(k, *d)
            eng._fail("watchdog")                       # after the pop, before the first-token read
            return v
    eng._reserve_lanes()
    eng._jobs = FailOnPop(eng._jobs)
    eng.step()
    toks, last = collect(hb)
    assert last.finished and last.finish_reason == "error" and last.error == "watchdog"


def test_fail_racing_job_insert_still_ends_the_request(make):
    """Review fix: a watchdog _fail that runs while a queued request is being turned into a job (after it left the
    queue, before the job is in _jobs) must not orphan it."""
    eng = make()
    submit(eng, "A", prompt(10, 1), 80)
    eng.step()
    hb = submit(eng, "B", prompt(120, 3), 5)
    plan = eng._prefill_plan

    def racing_plan(h, lane):
        eng._fail("watchdog")                           # _fail: queue drained, jobs abandoned; h is in neither
        return plan(h, lane)
    eng._prefill_plan = racing_plan
    eng._reserve_lanes()                                # the job lands in _jobs after _fail abandoned the jobs
    eng._admit_interleaved()                            # exits on _failed: must error what is left
    toks, last = collect(hb)
    assert last.finished and last.finish_reason == "error" and last.error == "watchdog" and not eng._jobs


def test_flight_record_counts_chunks_before_the_call(make):
    """Flight field `chunks` = prefill chunks dispatched in the step before the call (0: call_ms is the call alone;
    the LC3 bar takes the call time from those records)."""
    eng = make()
    submit(eng, "A", prompt(10, 1), 60)
    eng.step()
    hb = submit(eng, "B", prompt(120, 3), 5)
    eng.step()
    drive(eng, [hb])
    recs = list(eng.flight)
    assert recs[0]["chunks"] == 1                        # A's own (only) chunk ran in the first step
    assert [r["chunks"] for r in recs[1:5]] == [1, 1, 1, 1] and all(r["chunks"] == 0 for r in recs[5:])
