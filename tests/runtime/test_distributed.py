"""Rank detection and the control channel protocol with a fake KV store and 8 threads as ranks (DESIGN §6.5)."""
from __future__ import annotations

import threading

import pytest

from ergo_tpu.runtime import distributed as dist


def test_detect_rank():
    assert dist.detect_rank({"ERGO_PROCESS_ID": "5"}, "whatever") == 5
    assert dist.detect_rank({}, "t1v-n-1234abcd-w-7") == 7
    with pytest.raises(RuntimeError):
        dist.detect_rank({}, "my-laptop")
    ri = dist.resolve_rank_info({"num_processes": 8, "coordinator": "10.0.0.1:1"}, {"ERGO_PROCESS_ID": "3"})
    assert ri == dist.RankInfo(3, 8, "10.0.0.1:1")
    ri = dist.resolve_rank_info({}, {"ERGO_PROCESS_ID": "0", "ERGO_NUM_PROCESSES": "8"})
    assert ri.coordinator == dist.DEFAULT_COORDINATOR
    with pytest.raises(RuntimeError):
        dist.resolve_rank_info({"num_processes": 2}, {"ERGO_PROCESS_ID": "4"})


def test_command_codec_roundtrip():
    cmd = {"op": "decode", "b": 16, "n_steps": 16, "lanes": list(range(16)), "cancel": [3]}
    assert dist.decode_command(dist.encode_command(cmd)) == cmd


def test_channel_order_with_8_ranks_and_shutdown():
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "run1", 0, num_processes=8)
    seen = {r: [] for r in range(1, 8)}
    counts = {}

    def follower(r):
        ch = dist.ControlChannel(store, "run1", r, get_timeout_s=0.2)
        counts[r] = ch.follow(lambda cmd, r=r: seen[r].append(cmd["i"]))

    ts = [threading.Thread(target=follower, args=(r,), daemon=True) for r in range(1, 8)]
    for t in ts:
        t.start()
    for i in range(100):
        leader.send({"op": "noop", "i": i})
    leader.send({"op": "shutdown"})
    for t in ts:
        t.join(timeout=30)
        assert not t.is_alive()
    for r in range(1, 8):
        assert seen[r] == list(range(100)) and counts[r] == 100
    # rank 0 garbage-collects acknowledged commands only
    leader.send({"op": "noop", "i": -1})
    cmds = [k for k in store.keys() if "/cmd/" in k]
    assert len(cmds) <= dist.ControlChannel.KEEP + dist.ControlChannel.ACK_EVERY + 2
    with pytest.raises(RuntimeError):
        dist.ControlChannel(store, "run1", 1).publish(0, {"op": "noop"})


def test_channel_timeout_and_abort():
    store = dist.InMemoryStore()
    ch = dist.ControlChannel(store, "run2", 1, get_timeout_s=0.05, leader_stale_s=0.0)
    with pytest.raises(TimeoutError):
        ch.get(0, timeout_s=0.1)
    dist.ControlChannel(store, "run2", 0).abort("boom")
    with pytest.raises(dist.ChannelAborted):
        ch.get(0, timeout_s=0.1)


def test_follower_failure_sets_abort():
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "run3", 0)
    leader.send({"op": "noop"})

    def bad(cmd):
        raise ValueError("host-local failure")

    with pytest.raises(ValueError):
        dist.ControlChannel(store, "run3", 2).follow(bad)
    assert leader.aborted()["rank"] == 2


def test_leader_never_deletes_unacknowledged_commands():
    store = dist.InMemoryStore()
    leader = dist.ControlChannel(store, "run4", 0, num_processes=2)
    for i in range(200):                     # follower has not started: nothing may be deleted
        leader.send({"op": "noop", "i": i})
    assert len([k for k in store.keys() if "/cmd/" in k]) == 200
    seen = []
    t = threading.Thread(target=lambda: dist.ControlChannel(store, "run4", 1).follow(lambda c: seen.append(c["i"])),
                         daemon=True)
    t.start()
    leader.send({"op": "shutdown"})
    t.join(timeout=30)
    assert seen == list(range(200))


def test_startup_barrier_special_ids_and_finite_follow_timeout():
    """Review fixes: rank 0's startup barrier (ready keys, abort-aware, timeout), special ids shared from rank 0
    (followers never load the tokenizer), and followers with a finite timeout exit when the leader is gone."""
    import threading
    import time
    import pytest
    from ergo_tpu.runtime import distributed as dist
    st = dist.InMemoryStore()
    lead = dist.ControlChannel(st, "b", 0, num_processes=3)
    f1, f2 = (dist.ControlChannel(st, "b", r, num_processes=3) for r in (1, 2))
    lead.mark_ready(), f1.mark_ready()
    with pytest.raises(TimeoutError, match=r"\[2\]"):
        lead.wait_ready(0.05, poll_s=0.01)
    f2.mark_ready()
    lead.wait_ready(1.0, poll_s=0.01)
    got = []
    t = threading.Thread(target=lambda: got.append(f1.share_special_ids(None, timeout_s=5, poll_s=0.02)))
    t.start()
    lead.share_special_ids([3, 7, 11])
    t.join(5)
    assert got == [[3, 7, 11]]
    st2 = dist.InMemoryStore()
    l2 = dist.ControlChannel(st2, "c", 0, num_processes=2)
    dist.ControlChannel(st2, "c", 1).abort("rank 1 failed")
    with pytest.raises(dist.ChannelAborted):
        l2.wait_ready(1.0, poll_s=0.01)
    with pytest.raises(dist.ChannelAborted):
        dist.ControlChannel(st2, "c", 1).share_special_ids(None, timeout_s=1, poll_s=0.01)
    # follower: leader heartbeat stale -> a finite follow timeout ends the wait
    st3 = dist.InMemoryStore()
    st3.set("ergo/d/hb/0", repr(time.time() - 1000).encode())
    fol = dist.ControlChannel(st3, "d", 1, get_timeout_s=0.05, leader_stale_s=30)
    with pytest.raises(TimeoutError):
        fol.follow(lambda c: None, timeout_s=0.1)
    # the heartbeat thread keeps a rank fresh without any command traffic
    hb = dist.ControlChannel(st3, "d", 0, heartbeat_s=0.02).start_heartbeat()
    time.sleep(0.1)
    assert hb.age(0) is not None and hb.age(0) < 1.0
    hb.stop_heartbeat()


# ------------------------------------------------------------------------------------------------ flaky probes (review)
class _ShortGetsFail(dist.InMemoryStore):
    """Old failure mode: a short blocking get (the 1 ms probe) times out at random even when the key exists."""

    def __init__(self, p: float, seed: int = 0) -> None:
        import random
        super().__init__()
        self._rng = random.Random(seed)
        self._p = p

    def get(self, key, timeout_s):
        if timeout_s < 1.0 and self._rng.random() < self._p:
            raise TimeoutError(key)
        return super().get(key, timeout_s)


class _NoTryGet:
    """Same flaky store without try_get (probes fall back to a blocking get with a real timeout)."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def set(self, k, v):
        self.inner.set(k, v)

    def get(self, k, t):
        return self.inner.get(k, t)

    def delete(self, k):
        self.inner.delete(k)


class _FlakyTryGet(dist.InMemoryStore):
    """try_get raises (RPC deadline / coordinator busy) at random: the reading is unknown."""

    def __init__(self, p: float, seed: int = 1) -> None:
        import random
        super().__init__()
        self._rng = random.Random(seed)
        self._p = p

    def try_get(self, key):
        if self._rng.random() < self._p:
            raise RuntimeError("DEADLINE_EXCEEDED: GetKeyValue() timed out")
        return super().try_get(key)


def test_liveness_probes_survive_flaky_short_gets():
    """Review fix: probes never use a 1 ms blocking get; a probe error is 'unknown', never 'missing' or 'stale'. An
    idle follower with a fresh leader never times out, a fresh follower is never reported stale, the abort key is
    seen, and the ack GC never regresses to -1."""
    import time
    for store in (_NoTryGet(_ShortGetsFail(0.5)), _FlakyTryGet(0.5)):
        lead = dist.ControlChannel(store, "fl", 0, num_processes=3, leader_stale_s=30, probe_gap_s=0.0)
        f1 = dist.ControlChannel(store, "fl", 1, num_processes=3, get_timeout_s=0.001, leader_stale_s=30,
                                 probe_gap_s=0.0)
        lead.heartbeat(force=True), f1.heartbeat(force=True)
        dist.ControlChannel(store, "fl", 2).heartbeat(force=True)
        for _ in range(300):
            assert not f1.leader_dead()
            assert lead.stale_followers(30.0, missing_is_stale=True) == {}
        # an idle follower with a finite follow timeout keeps waiting while the leader is fresh
        t0 = time.monotonic()
        with pytest.raises(dist.ChannelAborted):
            def abort_later():
                time.sleep(0.3)
                lead.abort("test over")
            threading.Thread(target=abort_later, daemon=True).start()
            f1.follow(lambda c: None, timeout_s=0.01)
        assert time.monotonic() - t0 >= 0.25
        rec = None
        for _ in range(100):                    # unknown readings return None (flaky store): poll for up to ~5 s
            rec = lead.aborted()
            if rec is not None:
                break
            time.sleep(0.05)
        assert rec is not None and rec["reason"] == "test over"
        # ack cache: a known ack is kept through probe errors
        store.set("ergo/fl/ack/1", b"40"), store.set("ergo/fl/ack/2", b"41")
        seen = [lead._acked() for _ in range(100)]
        assert max(seen) == 40 and seen[-1] == 40 and seen.index(40) < 20 and all(v in (-1, 40) for v in seen)
        assert all(v == 40 for v in seen[seen.index(40):])
    # a really stale follower is still reported (after stale_confirm known readings), and a dead leader still ends
    # a finite follow
    st = _FlakyTryGet(0.3, seed=5)
    st.set("ergo/z/hb/1", repr(time.time() - 1000).encode())
    lead = dist.ControlChannel(st, "z", 0, num_processes=2)
    got = {}
    for _ in range(50):
        got = lead.stale_followers(30.0)
        if got:
            break
    assert list(got) == [1]
    st.set("ergo/z/hb/0", repr(time.time() - 1000).encode())
    fol = dist.ControlChannel(st, "z", 1, get_timeout_s=0.01, leader_stale_s=30, probe_gap_s=0.0)
    with pytest.raises(TimeoutError):
        fol.follow(lambda c: None, timeout_s=0.02)


def test_jax_kv_store_try_get_maps_not_found_and_errors():
    class FakeClient:
        def key_value_try_get_bytes(self, key):
            if key == "there":
                return b"v"
            if key == "missing":
                raise RuntimeError("NOT_FOUND: Config key missing not found.")
            raise RuntimeError("DEADLINE_EXCEEDED: TryGetKeyValue timed out")
    s = dist.JaxKVStore(FakeClient())
    assert s.try_get("there") == b"v" and s.try_get("missing") is None
    with pytest.raises(dist.ProbeError):
        s.try_get("slow")
    ch = dist.ControlChannel(s, "x", 1)
    assert ch._has("there") is True and ch._has("slow") is False
