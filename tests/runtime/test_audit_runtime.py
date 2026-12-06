"""Audit 2026-12-03 runtime fixes with the stub model: B3 (serve fails closed on a live compile after READY; a serve
smoke run makes 0 live compiles), L5 (init_state builds no jit per reset), L7 (reset frees the old state;
check_replicas returns the state unchanged), A7 (every Program compiles with the CC0 census)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.runtime import compile as cmp
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime import worker
from ergo_tpu.runtime.engine import Engine, Executor, SamplingParams
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.runtime import stub_model as stub
from tests.runtime.conftest import tiny_cfg


def prompt(n, off=20):
    return [(off + 7 * i) % 500 + 12 for i in range(n)]


def _host(state):
    return [np.asarray(x) for x in jax.tree.leaves(state)]


def _compiles():
    return cmp.watch_state()["compiles"]


# ------------------------------------------------------------------------------------------------ L5 / L7 reset
def test_init_state_builds_no_jit_per_reset(cfg, mesh, programs):
    cmp.install_compile_watch()
    programs.init_state()                      # warm: the one state jit compiles here (startup, before READY)
    n0 = _compiles()
    for _ in range(3):
        st = programs.init_state()
    assert _compiles() == n0, "init_state compiled again (a live compile on every reset after READY)"
    assert all(not x.is_deleted() for x in jax.tree.leaves(st))
    assert all(not np.asarray(x).any() for x in jax.tree.leaves(st))


def test_reset_frees_the_old_state_first(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights
    ex = Executor(cfg, mesh, programs, w)
    ex.run({"op": "prefill", "cp": 32, "input": dict(lane=0, tokens=prompt(20), start=0, n_valid=20, finalize=True,
                                                     max_new=8, temperature=0.0, top_p=1.0, seed=0,
                                                     thinking_open=False)})
    old = jax.tree.leaves(ex.state)            # (the prefill donated the first state)
    assert np.asarray(ex.state.live).any()
    ex.run({"op": "reset"})
    assert all(x.is_deleted() for x in old), "reset kept the old state alive (7b981bb: L3 OOM)"
    new = jax.tree.leaves(ex.state)
    assert all(not x.is_deleted() for x in new) and not np.asarray(ex.state.live).any()


def test_check_replicas_returns_the_state_unchanged(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights
    st = programs.init_state()
    inp = pg.make_prefill_input(mesh, cp=32, lane=1, tokens=prompt(25), start=0, n_valid=25, finalize=True,
                                max_new=8, temperature=0.0, top_p=1.0, seed=3, thinking_open=False)
    st, _ = programs.prefill[32](w, st, inp)
    before = _host(st)
    st2, chk = programs.check_replicas(w, st)
    chk = np.asarray(chk)
    assert (chk == chk[0]).all()
    for a, b in zip(before, _host(st2)):
        np.testing.assert_array_equal(a, b)
    # and decode continues from it exactly as from the pre-check state
    d = pg.make_decode_input(mesh, cfg, lanes=[1], n_steps=4)
    _, o = programs.decode[1](w, st2, d)
    assert np.asarray(o.counts)[1] == 4


# ------------------------------------------------------------------------------------------------ A7 census wiring
def test_program_compile_runs_the_census(mesh, stub_weights, monkeypatch):
    w, _ = stub_weights
    cfg = tiny_cfg()
    st0 = pg.build_programs(cfg, mesh, None, model=stub, kv=stub).init_state()
    din = pg.abstract_decode_input(cfg, mesh, 1)

    class Rec:
        rows = {}

        def add_program(self, name, info):
            self.rows[name] = info
    rec = Rec()
    good = pg.build_programs(cfg, mesh, None, model=stub, kv=stub, receipts=rec)
    good.decode[1].compile(w, st0, din)
    asserted = rec.rows["decode_b1"]["census"]["asserted"]
    assert {"reducer_f32", "donated_args", "max_all_gather_bytes"} <= set(asserted)
    assert rec.rows["decode_b1"]["census"]["donated"]["leaves"] == len(jax.tree.leaves(st0))

    # a bf16 reducer (DR#19) refuses the program. CPU XLA upcasts bf16 collectives to f32, so the mutant is the
    # reducer check itself (test_compile_cc0 covers its parsing on mutated HLO text)
    from ergo_tpu.runtime import hlo_checks

    def bf16_found(summary):
        raise hlo_checks.HloAdmissionError("1 non-f32 floating reducer(s): all-reduce bf16 (mutant)")
    monkeypatch.setattr(hlo_checks, "check_reducer_dtypes", bf16_found)
    bad = pg.build_programs(cfg, mesh, None, model=stub, kv=stub)
    with pytest.raises(cmp.AdmissionError, match="non-f32 floating reducer"):
        bad.decode[1].compile(w, st0, din)
    off_cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, compile_census=False))
    pg.build_programs(off_cfg, mesh, None, model=stub, kv=stub).decode[1].compile(w, st0, din)   # escape hatch
    # review-prod MED 1: the narrow hatch skips ONLY the reducer check (donation / KV-copy checks stay on)
    skip_cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, compile_census_skip=("reducer_f32",)))
    pg.build_programs(skip_cfg, mesh, None, model=stub, kv=stub).decode[1].compile(w, st0, din)
    c, kv_on = pg.program_census(pg.PROGRAM_CENSUS, ("reducer_f32",))
    assert c["reducer_f32"] is False and c["donated_args"] == (1,) and kv_on
    c, kv_on = pg.program_census(pg.PROGRAM_CENSUS, ("kv_copy", "donated_args", "max_all_gather_bytes"))
    assert c["reducer_f32"] and "donated_args" not in c and c["max_all_gather_bytes"] is None and not kv_on
    with pytest.raises(ValueError, match="compile_census_skip"):
        pg.program_census(pg.PROGRAM_CENSUS, ("reducer",))


def test_kv_protected_buffers_are_per_device_cache_shapes(cfg, programs):
    st = programs.init_state()
    prot = pg.kv_protected_buffers(st)
    B, S, H = cfg.runtime.batch_lanes, cfg.runtime.max_seq, cfg.model.hidden_size
    assert ("f32", (1, B, S, H)) in prot and ("f32", (B, S, H)) in prot


# ------------------------------------------------------------------------------------------------ B3 serve smoke
def test_fail_on_live_compile_policy():
    cfg = tiny_cfg()
    assert worker.fail_on_live_compile("serve", cfg)
    assert not worker.fail_on_live_compile("bench", cfg)
    assert not worker.fail_on_live_compile("gate:ladder", cfg)
    assert not worker.fail_on_live_compile("serve", tiny_cfg(allow_live_compile=True))
    assert worker.serve_startup_keys(cfg) == [["prefill", 64]]


def test_serve_smoke_zero_live_compiles_then_fail_closed(mesh, stub_weights):
    """Worker startup order (compile_startup + serve keys, HBM sum, init_state, mark_ready fatal), then a serve load:
    solo + batched requests, both prefill chunks, both decode buckets, a reset -> 0 live compiles, engine ready. A
    forced compile afterwards fails the engine closed (/health ready false, new requests refused)."""
    w, host = stub_weights
    cfg = tiny_cfg()
    progs = pg.build_programs(cfg, mesh, None, model=stub, kv=stub)
    cmp.install_compile_watch()
    try:
        state = progs.init_state()
        progs.compile_startup(w, state)
        assert worker.fail_on_live_compile("serve", cfg)
        worker.compile_programs(progs, w, state, worker.serve_startup_keys(cfg), cfg, mesh)
        cmp.hbm_sum_admission(progs.compiled_programs(), cfg)
        guard = worker.LiveCompileGuard()
        cmp.mark_ready(fail_on_live_compile=True, on_live_compile=guard)
        live0 = cmp.watch_state()["live_compiles"]
        ex = Executor(cfg, mesh, progs, w, state)
        del state
        eng = Engine(cfg, progs, w, None, mesh=mesh, executor=ex).start()
        guard.attach(eng)
        try:
            r = eng.generate(prompt(40), SamplingParams(max_new_tokens=10, temperature=0.0))   # chunk 64, b=1
            assert r.finish_reason == "length" and len(r.tokens) == 10
            hs = [eng.submit(GenerationRequest(f"s{i}", tuple(prompt(n, i)), 6, temperature=0.8, top_p=0.9, seed=i))
                  for i, n in enumerate((20, 70, 33))]                                       # chunks 32 + 64, b=4
            for h in hs:
                evs = list(h.events())
                assert evs[-1].finish_reason in ("length", "stop"), evs[-1]
            ex.run({"op": "reset"})                                                           # L5: no compile
            r = eng.generate(prompt(12, 5), SamplingParams(max_new_tokens=4, temperature=0.0))
            assert len(r.tokens) == 4
            assert cmp.watch_state()["live_compiles"] - live0 == 0, "serve made a live compile"
            assert cmp.live_compile_failure() is None and eng.health()["ready"]

            jax.jit(lambda x: x * 3 + 1)(jnp.arange(7.0)).block_until_ready()                # a live compile
            assert cmp.live_compile_failure() is not None
            hl = eng.health()
            assert not hl["ready"] and "live compile" in hl["failed"]
            with pytest.raises(Exception, match="failed closed"):
                eng.submit(GenerationRequest("late", tuple(prompt(5)), 2, temperature=0.0))
        finally:
            eng.stop()
    finally:
        cmp._reset_watch_for_tests()
