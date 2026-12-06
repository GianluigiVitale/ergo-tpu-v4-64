"""Track serve-policy (spec off, stub model, real programs and sampler on 32 fake CPU devices):

(1) queue-aware call length (runtime.call_len_table): tokens are bitwise identical across call splits (fixed full calls,
    the table's short calls, random per-call lengths), greedy and sampled, one lane and several, pipelined or not;
    the default config keeps the fixed decode_steps_per_call calls; config validation / preset.
(3) serve-mode AOT guard: serve compiles every prefill chunk at startup (also with allow_live_compile) and refuses a
    startup set that misses one.
(4) flight recorder: one host-only record per decode call in a bounded ring and, optionally, a JSON-lines file; the
    executables are unchanged (lowered HLO identical with the serve-policy fields set).
"""
from __future__ import annotations

import dataclasses
import json
import time

import numpy as np
import pytest

from ergo_tpu.config import apply_runtime_preset
from ergo_tpu.runtime import observe
from ergo_tpu.runtime import worker
from ergo_tpu.runtime.engine import Engine
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.runtime.conftest import tiny_cfg


def prompt(n, off=20):
    return [(off + 7 * i) % 500 + 12 for i in range(n)]


def with_rt(cfg, **rt):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, **rt))


class RandomSplitEngine(Engine):
    """Every call gets a random length in [1, full] (the hardest split pattern)."""

    def __init__(self, *a, split_seed=0, **kw):
        super().__init__(*a, **kw)
        self._rng = np.random.default_rng(split_seed)

    def _call_len(self, use_spec, n_live):
        full, _ = super()._call_len(use_spec, n_live)
        return int(self._rng.integers(1, full + 1)), "random"


# requests: (prompt, max_new, temperature, top_p, seed)
SOLO = {"greedy": (prompt(21, 3), 29, 0.0, 1.0, None),
        "sampled": (prompt(37, 8), 29, 0.9, 0.95, 3)}           # seed 3: "stop" at token 22 (mid call)
MULTI = [(prompt(20, 1), 23, 0.0, 1.0, None), (prompt(45, 2), 31, 0.8, 0.9, 5),
         (prompt(33, 5), 13, 1.0, 1.0, 7), (prompt(9, 6), 27, 0.0, 1.0, None)]


def run_engine(eng, reqs):
    hs = [eng.submit(GenerationRequest(f"r{i}", tuple(p), n, temperature=t, top_p=tp, seed=s))
          for i, (p, n, t, tp, s) in enumerate(reqs)]
    for _ in range(2000):
        if all(h.done.is_set() for h in hs):
            break
        if not eng.step():
            eng._drain()
    eng._drain()
    out = []
    for h in hs:
        toks, last = [], None
        while not h._q.empty():
            ev = h._q.get()
            toks.extend(ev.token_ids)
            last = ev
        assert last is not None and last.finished and last.error is None, last
        out.append((toks, last.finish_reason))
    return out


@pytest.fixture()
def make(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights

    def mk(cls=Engine, ecfg=None, **kw):
        return cls(ecfg or cfg, programs, w, None, mesh=mesh, metrics=observe.Metrics(), **kw)
    return mk


@pytest.mark.parametrize("case", ["greedy", "sampled", "multi"])
@pytest.mark.parametrize("pipelined", [False, True])
def test_tokens_identical_across_call_splits(make, cfg, case, pipelined):
    reqs = MULTI if case == "multi" else [SOLO[case]]
    ref_eng = make(pipelined=pipelined)
    ref = run_engine(ref_eng, reqs)
    assert {n for _, n, _ in ref_eng.call_len_log} == {cfg.runtime.decode_steps_per_call}     # default: fixed
    assert all(1 <= len(t) <= r[1] for (t, _), r in zip(ref, reqs))
    assert max(len(t) for t, _ in ref) > 2 * cfg.runtime.decode_steps_per_call     # several calls per request
    short = make(ecfg=with_rt(cfg, call_len_table=(("queued", 2, 1), ("free_lane", 3, 1))), pipelined=pipelined)
    got = run_engine(short, reqs)
    assert got == ref
    lens = {(n, why) for _, n, why in short.call_len_log}
    assert (3, "free_lane") in lens, lens               # short calls were really sent
    assert short.calls["decode"] > ref_eng.calls["decode"]
    for seed in (1, 2):
        rnd = make(RandomSplitEngine, split_seed=seed, pipelined=pipelined)
        assert run_engine(rnd, reqs) == ref, seed
        assert len({n for _, n, _ in rnd.call_len_log}) > 1


def test_queued_condition_and_full_calls_when_busy(make, cfg):
    """batch_lanes 4: 6 requests -> 2 queued while 4 lanes run ("queued" rows), then free lanes ("free_lane"); a table
    with only "queued" sends full calls once nothing waits and every free lane is fine."""
    reqs = [(prompt(10 + i, i), 7 + i, 0.0, 1.0, None) for i in range(6)]
    ref = run_engine(make(pipelined=True), reqs)
    eng = make(ecfg=with_rt(cfg, call_len_table=(("queued", 2, 1),)), pipelined=True)
    assert run_engine(eng, reqs) == ref
    whys = [why for _, _, why in eng.call_len_log]
    assert "queued" in whys and "full" in whys
    assert all(n == 2 for _, n, why in eng.call_len_log if why == "queued")
    assert all(n == cfg.runtime.decode_steps_per_call for _, n, why in eng.call_len_log if why == "full")


def test_call_len_config_validation_and_preset():
    assert tiny_cfg().runtime.call_len_table == ()
    with pytest.raises(ValueError, match="call_len_table"):
        tiny_cfg(call_len_table=(("always", 2, 1),)).validate(device_count=32)
    with pytest.raises(ValueError, match="call_len_table"):
        tiny_cfg(call_len_table=(("queued", 9, 1),)).validate(device_count=32)   # > decode_steps_per_call 8
    with pytest.raises(ValueError, match="call_len_table"):
        tiny_cfg(call_len_table=(("queued", 2, 0),)).validate(device_count=32)
    with pytest.raises(ValueError, match="flight_recorder_ring"):
        tiny_cfg(flight_recorder_ring=-1).validate(device_count=32)
    rt = apply_runtime_preset({}, "serve-short-calls", "serve")
    assert rt["call_len_table"] == [("queued", 4, 2), ("free_lane", 4, 2)]
    c = tiny_cfg(**json.loads(json.dumps(rt)))          # run.json round trip: lists -> tuples
    assert c.runtime.call_len_table == (("queued", 4, 2), ("free_lane", 4, 2))
    c.validate(device_count=32)
    assert apply_runtime_preset({"call_len_table": [["queued", 4, 2], ["free_lane", 4, 2]]}, "serve-short-calls",
                                "serve")["call_len_table"]
    with pytest.raises(ValueError, match="contradicts"):
        apply_runtime_preset({"call_len_table": [["queued", 2, 2]]}, "serve-short-calls", "serve")
    with pytest.raises(ValueError, match="modes"):
        apply_runtime_preset({}, "serve-short-calls", "gate:ladder")


# ------------------------------------------------------------------------------------------------ flight recorder
def test_flight_recorder_ring_and_file(make, cfg, tmp_path):
    path = tmp_path / "flight.jsonl"
    eng = make(ecfg=with_rt(cfg, flight_recorder_path=str(path), flight_recorder_ring=3), pipelined=True)
    out = run_engine(eng, MULTI)
    n_calls = eng.calls["decode"]
    assert n_calls > 3 and len(eng.flight) == 3                         # bounded ring
    eng.stop()
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == n_calls and [r["seq"] for r in rows] == list(range(n_calls))
    assert list(eng.flight) == rows[-3:]
    keys = {"seq", "t", "op", "b", "live", "lanes", "k", "n_steps", "n_rounds", "len_reason", "pos", "queued",
            "compiles", "wall_ms", "call_ms", "tokens", "healthy", "pipelined"}
    for r in rows:
        assert keys <= set(r), set(r) ^ keys
        assert r["op"] == "decode" and r["n_steps"] == cfg.runtime.decode_steps_per_call and r["n_rounds"] is None
        assert r["b"] in cfg.runtime.decode_lane_buckets and 1 <= r["live"] <= r["b"] and len(r["pos"]) == r["live"]
        assert r["wall_ms"] >= 0 and r["healthy"] is True and r["k"] is None
    assert sum(r["tokens"] for r in rows) == sum(len(t) - 1 for t, _ in out)      # the prefill emits token 1
    assert rows[0]["live"] == 4 and rows[0]["b"] == 4 and rows[-1]["live"] >= 1


class SlowDevice(Engine):
    """A device that takes DEV_S per decode call, queued in order (a call starts when the previous one is done)."""
    DEV_S = 0.12

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._dev_free = 0.0
        self._done_at: dict[int, float] = {}

    def _dispatch(self, cmd):
        out = super()._dispatch(cmd)
        if cmd["op"] == "decode":
            self._dev_free = max(time.perf_counter(), self._dev_free) + self.DEV_S
            self._done_at[id(out)] = self._dev_free
        return out

    def _process_decode(self, p):
        done = self._done_at.pop(id(p.out), None)
        if done is not None:
            time.sleep(max(0.0, done - time.perf_counter()))
        super()._process_decode(p)


@pytest.mark.parametrize("pipelined", [True, False])
def test_flight_recorder_call_ms_is_the_per_call_time(make, cfg, pipelined):
    """Review fix (serve-policy, finding 2): pipelined, call N is dispatched while N-1 runs and read after N+1 is
    dispatched, so dispatch-to-read (wall_ms) spans ~2 device calls. call_ms (read end - max(dispatch, previous read
    end)) is the per-call time the a + n x step fit needs; not pipelined, both are the same."""
    eng = make(SlowDevice, ecfg=with_rt(cfg, call_len_table=(("free_lane", 1, 1),)), pipelined=pipelined)
    run_engine(eng, [SOLO["greedy"]])
    rows = list(eng.flight)[2:-1]                     # steady state: skip the pipeline fill and the drain
    assert len(rows) >= 8
    d = SlowDevice.DEV_S * 1e3
    call = float(np.median([r["call_ms"] for r in rows]))
    wall = float(np.median([r["wall_ms"] for r in rows]))
    assert 0.8 * d <= call <= 1.4 * d, (call, wall)
    if pipelined:
        assert wall >= 1.7 * d, (call, wall)
    else:
        assert all(r["call_ms"] == r["wall_ms"] for r in rows)


def test_flight_recorder_off_keeps_nothing(make, cfg):
    eng = make(ecfg=with_rt(cfg, flight_recorder_ring=0), pipelined=False)
    run_engine(eng, [SOLO["greedy"]])
    assert len(eng.flight) == 0 and eng.calls["decode"] > 0


def test_serve_policy_fields_leave_the_lowered_programs_identical(cfg, mesh):
    """(1) and (4) are host-only: the lowered decode / prefill text is identical with the table and the recorder set
    (the golden production HLO test pins the default config; this pins the new fields)."""
    from ergo_tpu.runtime import programs as pg
    on = with_rt(cfg, call_len_table=(("queued", 2, 1), ("free_lane", 3, 1)), flight_recorder_ring=7,
                 flight_recorder_path="x.jsonl")
    for kind, arg in (("decode", 1), ("decode", 4), ("prefill", 32)):
        assert pg.lowered_program_text(cfg, mesh, kind, arg) == pg.lowered_program_text(on, mesh, kind, arg), kind


# ------------------------------------------------------------------------------------------------ serve AOT guard
def test_serve_compiles_every_prefill_chunk_at_startup():
    for allow in (False, True):
        c = tiny_cfg(allow_live_compile=allow)
        from ergo_tpu.runtime import programs as pg
        keys = pg.startup_program_keys(c) + worker.startup_extra_keys("serve", c, [])
        assert {a for k, a in keys if k == "prefill"} == set(c.runtime.prefill_chunks), allow
        worker.check_serve_aot("serve", c, keys)
    c = tiny_cfg()
    assert worker.startup_extra_keys("bench", c, []) == []
    assert worker.startup_extra_keys("serve", c, [["prefill", 64]]) == [["prefill", 64]]     # no duplicate


def test_serve_aot_guard_refuses_a_missing_chunk():
    c = tiny_cfg(allow_live_compile=True)
    from ergo_tpu.runtime import programs as pg
    with pytest.raises(ValueError, match=r"prefill chunks \[64\]"):
        worker.check_serve_aot("serve", c, pg.startup_program_keys(c))
    worker.check_serve_aot("bench", c, pg.startup_program_keys(c))          # only serve is guarded


def test_worker_flight_file_and_bench_summary(make, cfg, tmp_path):
    assert worker.flight_recorder_file(cfg, tmp_path) is None
    rel = with_rt(cfg, flight_recorder_path="flight.jsonl")
    assert worker.flight_recorder_file(rel, tmp_path) == str(tmp_path / "flight.jsonl")
    absp = str(tmp_path / "abs.jsonl")
    assert worker.flight_recorder_file(with_rt(cfg, flight_recorder_path=absp), "/elsewhere") == absp
    eng = make(ecfg=with_rt(cfg, call_len_table=(("free_lane", 2, 1),)),
               flight_path=worker.flight_recorder_file(rel, tmp_path)).start()
    try:
        res = worker.bench_engine(eng, {"prompt_len": 12, "max_new_tokens": 9, "concurrency": 2, "requests": 3},
                                  vocab_size=cfg.model.vocab_size)
    finally:
        eng.stop()
    s = res["flight_summary"]["decode"]
    assert s["calls"] >= 4 and s["n_mean"] == 2.0 and s["wall_ms_mean"] > 0
    assert 0 < s["call_ms_mean"] <= s["wall_ms_mean"]
    assert res["ttft_s_p50"] <= res["ttft_s_p90"]
    rows = (tmp_path / "flight.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(eng.flight) >= s["calls"]          # the engine may drain one more call after the bench
