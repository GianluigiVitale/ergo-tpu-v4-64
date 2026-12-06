"""Engine (DESIGN §6.5) with the stub model: generate == programs, batched == solo, pipelined == unpipelined, cancel,
fail-closed health, multi-host command replay through the control channel."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from ergo_tpu.runtime import distributed as dist
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine, EngineUnavailable, Executor, SamplingParams, choose_bucket, plan_chunks
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.runtime import stub_model as stub


def prompt(n, off=20):
    return [(off + 7 * i) % 500 + 12 for i in range(n)]


def ref_greedy(host, ids, n):
    toks = list(ids)
    for _ in range(n):
        toks.append(int(np.argmax(stub.np_logits(host, toks))))
    return toks[len(ids):]


def test_helpers():
    assert choose_bucket((1, 4), 1) == 1 and choose_bucket((1, 4), 2) == 4
    with pytest.raises(ValueError):
        choose_bucket((1, 4), 5)
    assert plan_chunks(50, (32, 64)) == [(64, 50)]
    assert plan_chunks(64, (32, 64)) == [(64, 64)]
    assert plan_chunks(100, (32, 64)) == [(64, 64), (64, 36)]
    assert plan_chunks(70, (32, 64)) == [(64, 64), (32, 6)]


@pytest.fixture()
def engine_factory(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights

    made = []

    def make(**kw):
        e = Engine(cfg, programs, w, None, mesh=mesh, **kw)
        made.append(e)
        return e
    yield make
    for e in made:          # never leave an engine thread running (a live JAX thread blocks interpreter exit)
        e.stop()


def test_generate_matches_reference(engine_factory, stub_weights):
    _, host = stub_weights
    eng = engine_factory(pipelined=False)
    ids = prompt(40)
    r = eng.generate(ids, SamplingParams(max_new_tokens=12, temperature=0.0))
    assert r.finish_reason == "length" and len(r.tokens) == 12
    assert r.tokens == ref_greedy(host, ids, 12)
    assert eng.health()["ready"]


def test_concurrent_equals_solo_and_pipelined_equals_unpipelined(engine_factory):
    reqs = [(prompt(20, 1), 9), (prompt(70, 2), 17), (prompt(33, 5), 5)]
    solo = [engine_factory(pipelined=False).generate(p, max_new_tokens=n).tokens for p, n in reqs]
    for pipelined in (False, True):
        eng = engine_factory(pipelined=pipelined).start()
        hs = [eng.submit(GenerationRequest(f"r{i}", tuple(p), n, temperature=0.0)) for i, (p, n) in enumerate(reqs)]
        outs = []
        for h in hs:
            toks, last = [], None
            for ev in h.events():
                toks.extend(ev.token_ids)
                last = ev
            assert last.finished and last.finish_reason == "length" and last.completion_tokens == len(toks)
            outs.append(toks)
        eng.stop()
        assert outs == solo, pipelined


def test_more_requests_than_lanes_and_sampling_seeds(engine_factory):
    eng = engine_factory().start()
    hs = [eng.submit(GenerationRequest(f"s{i}", tuple(prompt(10 + i, i)), 6, temperature=0.9, top_p=0.95, seed=7))
          for i in range(7)]
    outs = [[t for ev in h.events() for t in ev.token_ids] for h in hs]
    eng.stop()
    assert all(len(o) == 6 for o in outs)
    eng2 = engine_factory().start()           # same seed + prompt -> same tokens
    again = [t for ev in eng2.submit(GenerationRequest("x", tuple(prompt(10, 0)), 6, temperature=0.9, top_p=0.95,
                                                       seed=7)).events() for t in ev.token_ids]
    eng2.stop()
    assert again == outs[0]


def test_cancel_and_limits(engine_factory, cfg):
    eng = engine_factory().start()
    h = eng.submit(GenerationRequest("c", tuple(prompt(10)), 100))
    h.cancel()          # right after submit: the TINY model emits a stop id at token 11, so a cancel sent after the
    evs = list(h.events())   # first event can lose the race to that stop on a loaded host (full suite, -n 24)
    eng.stop()
    assert evs[-1].finished and evs[-1].finish_reason == "cancelled"
    assert sum(len(e.token_ids) for e in evs) < 100
    with pytest.raises(ValueError):
        eng.submit(GenerationRequest("big", tuple(range(cfg.runtime.max_seq)), 4))
    with pytest.raises(ValueError):
        eng.submit(GenerationRequest("empty", (), 4))
    # max_new is clamped to the room left in the lane
    r = engine_factory(pipelined=False).generate(prompt(cfg.runtime.max_seq - 3, off=1), max_new_tokens=50)
    assert (len(r.tokens) == 3 and r.finish_reason == "length") or (len(r.tokens) <= 3 and r.finish_reason == "stop")


def test_fail_closed_on_health(cfg, mesh, stub_weights):
    w, _ = stub_weights
    bad = pg.build_programs(cfg, mesh, None, model=stub, kv=stub, perturb_chip=3)
    eng = Engine(cfg, bad, w, None, mesh=mesh)
    r = eng.generate(prompt(10), max_new_tokens=4)
    assert r.finish_reason == "error" and r.error
    assert not eng.health()["ready"]
    with pytest.raises(EngineUnavailable):
        eng.submit(GenerationRequest("z", (5, 6), 2))


def test_fail_closed_on_same_nan_on_all_chips(cfg, mesh, stub_weights):
    """Audit 2026-12-03 #3: a NaN identical on every chip in the decode hidden (prefill clean) takes the decode
    health error path, although all replicas agree."""
    from tests.runtime.conftest import poisoned_stub
    w, _ = stub_weights
    model = poisoned_stub(np.nan)
    model.gather_row = stub.gather_row                  # prefill clean: the failure is the decode value check
    eng = Engine(cfg, pg.build_programs(cfg, mesh, None, model=model, kv=stub), w, None, mesh=mesh)
    r = eng.generate(prompt(10), max_new_tokens=4)
    assert r.finish_reason == "error" and r.error
    assert not eng.health()["ready"] and "after decode" in eng.health()["failed"]


def test_followers_replay_commands(cfg, mesh, stub_weights, programs):
    """Rank 0 publishes every command before executing it; a follower executor replaying the channel computes
    identical outputs (here on the same CPU devices with its own state)."""
    w, _ = stub_weights
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "e2e", 0, num_processes=2)
    follower_tokens = []
    ex = Executor(cfg, mesh, programs, w)

    def run(cmd):
        out = ex.run(cmd)
        if cmd["op"] == "decode":
            follower_tokens.append(pg.read_replicated(out.tokens))

    t = threading.Thread(target=lambda: dist.ControlChannel(store, "e2e", 1, get_timeout_s=0.2).follow(run),
                         daemon=True)
    t.start()
    eng = Engine(cfg, programs, w, leader, mesh=mesh, pipelined=False)
    leader_tokens = []
    orig = eng._process_decode

    def spy(p):
        leader_tokens.append(pg.read_replicated(p.out.tokens))
        orig(p)
    eng._process_decode = spy
    r = eng.generate(prompt(25), max_new_tokens=10)
    eng.stop()                               # publishes shutdown
    t.join(timeout=60)
    assert not t.is_alive() and len(r.tokens) == 10
    assert len(follower_tokens) == len(leader_tokens) > 0
    for a, b in zip(follower_tokens, leader_tokens):
        assert (a == b).all()


# ------------------------------------------------------------------------------------------------ liveness (review)
def _wait(cond, timeout=20.0):
    import time
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            return False
        time.sleep(0.02)
    return True


def test_leader_fails_closed_on_follower_abort(cfg, mesh, stub_weights, programs):
    """Review fix: rank 0 reads the abort key (idle loop + watchdog); a follower abort turns /health ready=false and
    errors queued requests instead of entering a collective with a dead peer."""
    w, _ = stub_weights
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "ab", 0, num_processes=2)
    eng = Engine(cfg, programs, w, leader, mesh=mesh, peer_check_s=0.05).start()
    try:
        assert eng.health()["ready"]
        dist.ControlChannel(store, "ab", 1).abort("rank 1 LoadError: checksum mismatch")
        assert _wait(lambda: not eng.health()["ready"])
        assert "peer aborted" in eng.health()["failed"]
        with pytest.raises(EngineUnavailable):
            eng.submit(GenerationRequest("x", (5, 6), 2))
        assert not [k for k in store.keys() if "/cmd/" in k]           # nothing was dispatched
    finally:
        eng.stop(shutdown_followers=False)


def test_leader_fails_closed_on_stale_follower_heartbeat(cfg, mesh, stub_weights, programs):
    import time
    w, _ = stub_weights
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "hb", 0, num_processes=2)
    store.set("ergo/hb/hb/1", repr(time.time() - 1000).encode())        # follower last seen 1000 s ago
    eng = Engine(cfg, programs, w, leader, mesh=mesh, peer_check_s=0.05, follower_stale_s=30).start()
    try:
        assert _wait(lambda: not eng.health()["ready"]) and "stale" in eng.health()["failed"]
    finally:
        eng.stop(shutdown_followers=False)


def test_dispatch_watchdog_fails_closed_on_hung_read(cfg, mesh, stub_weights, programs, monkeypatch):
    """A result read that never returns (collective with a dead peer) trips the watchdog: ready=false, the request
    gets an error, the abort key is set for the followers."""
    w, _ = stub_weights
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "wd", 0, num_processes=2)
    release = threading.Event()
    real = pg.read_replicated

    def hung(x):
        release.wait(30)
        return real(x)
    monkeypatch.setattr(pg, "read_replicated", hung)
    eng = Engine(cfg, programs, w, leader, mesh=mesh, dispatch_deadline_s=0.3, peer_check_s=0.05).start()
    try:
        h = eng.submit(GenerationRequest("r", tuple(prompt(10)), 4))
        evs = list(h.events())
        assert evs[-1].finish_reason == "error" and "watchdog" in evs[-1].error
        assert not eng.health()["ready"] and leader.aborted() is not None
    finally:
        release.set()
        eng.stop(shutdown_followers=False)


def test_stop_never_races_the_engine_thread_on_the_channel(cfg, mesh, stub_weights, programs, monkeypatch):
    """Review fix: if the engine thread does not exit within stop_join_s, stop() writes the abort key instead of
    publishing `shutdown` concurrently (no duplicate sequence numbers); send() itself is serialized."""
    w, _ = stub_weights
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "st", 0, num_processes=2)
    release = threading.Event()
    real = pg.read_replicated
    monkeypatch.setattr(pg, "read_replicated", lambda x: (release.wait(30), real(x))[1])
    eng = Engine(cfg, programs, w, leader, mesh=mesh, dispatch_deadline_s=None, stop_join_s=0.3).start()
    eng.submit(GenerationRequest("r", tuple(prompt(10)), 4))
    assert _wait(lambda: any("/cmd/" in k for k in store.keys()))
    n_cmds = len([k for k in store.keys() if "/cmd/" in k])
    eng.stop()
    assert leader.aborted() is not None and "did not stop" in leader.aborted()["reason"]
    assert len([k for k in store.keys() if "/cmd/" in k]) == n_cmds         # no shutdown published
    release.set()
    # send() is serialized: concurrent senders never share a sequence number
    ch = dist.ControlChannel(dist.InMemoryStore(), "lk", 0)
    seqs = []
    ts = [threading.Thread(target=lambda: seqs.extend(ch.send({"op": "x"}) for _ in range(50))) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(seqs) == list(range(200))


# ------------------------------------------------------------------------------------------------ request lifecycle (review)
class _PrefillRaises:
    def run(self, cmd):
        if cmd["op"] == "prefill":
            raise RuntimeError("RESOURCE_EXHAUSTED: fake device OOM")
        return None


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_prefill_error_finishes_the_request(cfg, mesh, stub_weights, programs):
    """Review fix: an exception other than EngineUnavailable during prefill used to clear _inflight before _fail ran,
    so the popped request never got a final event and its client hung forever."""
    w, _ = stub_weights
    eng = Engine(cfg, programs, w, None, mesh=mesh, executor=_PrefillRaises(), dispatch_deadline_s=None).start()
    try:
        h = eng.submit(GenerationRequest("oom", tuple(prompt(10)), 4))
        assert h.done.wait(20), "request never finished"
        evs = list(h.events())
        assert evs[-1].finished and evs[-1].finish_reason == "error" and "RESOURCE_EXHAUSTED" in evs[-1].error
        assert _wait(lambda: not eng.health()["ready"]) and "crashed" in eng.health()["failed"]
    finally:
        eng.stop(shutdown_followers=False)


def test_cancelled_queued_requests_do_not_hold_queue_slots(cfg, mesh, stub_weights, programs):
    """Review fix: cancelled handles are purged (and finished 'cancelled') on submit and in _admit even when no lane
    is free, so they never count against max_queue."""
    w, _ = stub_weights
    eng = Engine(cfg, programs, w, None, mesh=mesh, max_queue=3)
    busy = object()
    eng.lanes = [busy] * len(eng.lanes)          # every lane busy with a long generation
    hs = [eng.submit(GenerationRequest(f"q{i}", (5, 6), 2)) for i in range(3)]
    for h in hs:
        h.cancel()
    h4 = eng.submit(GenerationRequest("live", (5, 6), 2))          # used to raise QueueFull
    assert all(h.done.is_set() and list(h.events())[-1].finish_reason == "cancelled" for h in hs)
    assert eng.health()["queued"] == 1
    h4.cancel()
    assert eng._admit() is False and eng.health()["queued"] == 0 and h4.done.is_set()


def test_submit_rechecks_failed_under_the_queue_lock(cfg, mesh, stub_weights, programs):
    """Review fix: _fail running between submit's first check and the append must not leave a queued handle that
    nobody will ever finish."""
    w, _ = stub_weights
    eng = Engine(cfg, programs, w, None, mesh=mesh)
    real_cfg = eng.cfg

    class FailMidSubmit:
        def __getattr__(self, k):
            if k == "runtime":
                eng._fail("watchdog fired mid-submit")
            return getattr(real_cfg, k)
    eng.cfg = FailMidSubmit()
    with pytest.raises(EngineUnavailable):
        eng.submit(GenerationRequest("late", (5, 6), 2))
    assert eng.health()["queued"] == 0
