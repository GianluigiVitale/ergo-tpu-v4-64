"""Audit 2026-12-03 #8 (`runtime.aot_compile_during_load`): the startup set compiles from abstract specs in a background
thread during the weight load. Stub-model tests (fast) prove: the executables compiled in the thread are the ones
called, byte-identical to the serial concrete compile, with no compile at the first call; memory admission still
refuses; an injected compile error is re-raised by join; a spec mismatch discards and falls back. The TINY real-model
worker tests (slow) run worker.main end to end (bench and serve): load_weights output == abstract_weights_state, 0
compiles after READY (receipt compile_watch_at_exit), an injected compile error -> worker_error, and the DONT-REPEAT #8
host-RAM guards (MemAvailable preflight -> serial compile; floor during the load -> worker_error)."""
from __future__ import annotations

import json
import re
import threading

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from ergo_tpu.runtime import compile as cmp
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime import worker
from ergo_tpu.runtime.engine import Executor
from tests.runtime import stub_model as stub
from tests.runtime.conftest import tiny_cfg


def prompt(n, off=20):
    return [(off + 7 * i) % 500 + 12 for i in range(n)]


def _prefill(ex, cp, n, lane=0):
    return ex.run({"op": "prefill", "cp": cp, "input": dict(lane=lane, tokens=prompt(n), start=0, n_valid=n,
                                                            finalize=True, max_new=8, temperature=0.0, top_p=1.0,
                                                            seed=0, thinking_open=False)})


def _hlo(exe) -> str:
    """Optimized HLO text without debug info (source file / stack-frame tables and per-op metadata differ only
    because the compile is called from a different Python frame)."""
    out, skip = [], False
    for ln in exe.as_text().splitlines():
        if ln in ("FileNames", "FunctionNames", "FileLocations", "StackFrames"):
            skip = True
            continue
        if skip and (ln == "" or ln[0].isdigit()):
            continue
        skip = False
        out.append(re.sub(r", metadata=\{[^{}]*\}", "", ln))
    assert len(out) > 20
    return "\n".join(out)


def _bg(cfg, mesh, w, keys=None, **kw):
    progs = pg.build_programs(cfg, mesh, None, model=stub, kv=stub)
    st_abs = pg.abstract_like(progs.init_state())
    keys = pg.startup_program_keys(cfg) + worker.serve_startup_keys(cfg) if keys is None else keys
    bg = worker.BackgroundStartupCompile(progs, cfg, mesh, kw.pop("w_abs", pg.abstract_like(w)), st_abs, keys)
    return progs, bg


@pytest.fixture
def clean_watch():
    cmp.install_compile_watch()
    cmp._reset_watch_for_tests()
    yield
    cmp._reset_watch_for_tests()


def test_flag_default_and_startup_keys():
    cfg = tiny_cfg()
    assert cfg.runtime.aot_compile_during_load is False          # opt-in until a TPU A/B (DONT-REPEAT #8)
    assert tiny_cfg(aot_compile_during_load=True).runtime.aot_compile_during_load is True
    assert (cfg.runtime.aot_min_mem_available_gb, cfg.runtime.aot_mem_floor_frac) == (120.0, 0.15)
    assert pg.startup_program_keys(cfg) == [["decode", 1], ["decode", 4], ["prefill", 32]]


def test_background_compile_is_what_runs_identical_hlo_no_first_call_compile(mesh, stub_weights, clean_watch):
    w, _ = stub_weights
    cfg = tiny_cfg()
    progs, bg = _bg(cfg, mesh, w)
    main_tid = threading.get_ident()
    bg.start()
    state = progs.init_state()                  # the "load" side runs meanwhile in the main thread
    info = bg.join(w, state)
    assert threading.get_ident() == main_tid and bg.done()
    assert info["used"] and "mismatches" not in info, info
    assert info["programs"] == ["decode_1", "decode_4", "prefill_32", "prefill_64"]
    exes = {n: e for n, e in progs.compiled_programs().items()}
    assert sorted(exes) == ["decode_b1", "decode_b4", "prefill_32", "prefill_64"]

    # same program as the serial (concrete-argument) compile of today
    ref = pg.build_programs(cfg, mesh, None, model=stub, kv=stub)
    st2 = ref.init_state()
    ref.compile_startup(w, st2)
    worker.compile_programs(ref, w, st2, worker.serve_startup_keys(cfg), cfg, mesh)
    for name, exe in ref.compiled_programs().items():   # incl. the HloModule entry_computation_layout header
        assert _hlo(exes[name]) == _hlo(exe), f"{name}: abstract compile differs from the concrete one"

    # first calls: the background executables run, nothing compiles (fatal live-compile mode)
    cmp.mark_ready(fail_on_live_compile=True)
    live0, c0 = cmp.watch_state()["live_compiles"], cmp.watch_state()["compiles"]
    ex = Executor(cfg, mesh, progs, w, state)
    del state
    _prefill(ex, 32, 20)
    _prefill(ex, 64, 50, lane=1)
    ex.run({"op": "decode", "b": 1, "lanes": [0], "n_steps": 3})
    ex.run({"op": "decode", "b": 4, "lanes": [0, 1, 2, 3], "n_steps": 3})
    ws = cmp.watch_state()
    assert ws["live_compiles"] - live0 == 0 and ws["compiles"] - c0 == 0, ws
    assert cmp.live_compile_failure() is None
    assert all(progs.compiled_programs()[n] is e for n, e in exes.items()), "an executable was replaced"


def test_memory_admission_still_enforced_in_the_thread(mesh, stub_weights, clean_watch):
    w, _ = stub_weights
    cfg = tiny_cfg(hbm_usable_bytes=10_000, hbm_headroom_bytes=0)
    progs, bg = _bg(cfg, mesh, w)
    bg.start()
    state = progs.init_state()
    with pytest.raises(cmp.AdmissionError, match="memory admission"):
        bg.join(w, state)
    assert isinstance(bg.error, cmp.AdmissionError)


def test_injected_compile_error_is_reraised_by_join(mesh, stub_weights, clean_watch, monkeypatch):
    w, _ = stub_weights
    cfg = tiny_cfg()
    real = cmp.compile_program

    def boom(name, *a, **k):
        if name == "decode_b4":
            raise RuntimeError("injected XLA compile failure")
        return real(name, *a, **k)

    monkeypatch.setattr(cmp, "compile_program", boom)
    progs, bg = _bg(cfg, mesh, w)
    bg.start()
    state = progs.init_state()
    with pytest.raises(RuntimeError, match="injected XLA compile failure"):
        bg.join(w, state)


def test_spec_mismatch_discards_and_the_serial_compile_takes_over(mesh, stub_weights, clean_watch):
    w, _ = stub_weights
    cfg = tiny_cfg()
    w_abs = pg.abstract_like(w)
    bad = jax.ShapeDtypeStruct(w_abs.mix.shape, w_abs.mix.dtype, sharding=NamedSharding(mesh, P("expert")))
    w_abs = type(w_abs)(embed=w_abs.embed, mix=bad, lm_head=w_abs.lm_head)
    progs, bg = _bg(cfg, mesh, w, w_abs=w_abs)
    bg.start()
    state = progs.init_state()
    info = bg.join(w, state)
    assert not info["used"] and any(".mix" in m and "sharding" in m for m in info["mismatches"]), info
    assert progs.compiled_programs() == {}
    progs.compile_startup(w, state)            # the worker's fallback path
    assert sorted(progs.compiled_programs()) == ["decode_b1", "decode_b4", "prefill_32"]


def test_hbm_sum_admitted_in_the_thread_and_load_aborts_early(mesh, stub_weights, clean_watch, monkeypatch):
    w, _ = stub_weights
    cfg = tiny_cfg()
    progs, bg = _bg(cfg, mesh, w)
    bg.start()
    state = progs.init_state()
    info = bg.join(w, state)
    hs = info["hbm_sum_in_thread"]
    assert hs["available"] is True and hs["code_sum"] >= 0 and hs["total"] <= hs["budget"], hs

    def refuse(compiled, cfg):
        raise cmp.AdmissionError("HBM sum admission: injected")

    monkeypatch.setattr(cmp, "hbm_sum_admission", refuse)
    progs, bg = _bg(cfg, mesh, w)
    bg.start()
    bg._thread.join()
    with pytest.raises(cmp.AdmissionError, match="injected"):
        bg.raise_if_failed()                  # what the worker's per-group load callback calls
    with pytest.raises(cmp.AdmissionError, match="injected"):
        bg.join(w, progs.init_state())


def test_join_runs_check_while_the_thread_compiles(mesh, stub_weights, clean_watch, monkeypatch):
    w, _ = stub_weights
    cfg = tiny_cfg()
    gate = threading.Event()
    real = cmp.compile_program

    def slow(name, *a, **k):
        gate.wait(20)
        return real(name, *a, **k)

    monkeypatch.setattr(cmp, "compile_program", slow)
    progs, bg = _bg(cfg, mesh, w, keys=[["decode", 1]])
    bg.start()
    calls = []

    def check():
        calls.append(1)
        raise worker.HostMemoryError("injected low RAM")

    with pytest.raises(worker.HostMemoryError):
        bg.join(w, progs.init_state(), check=check)
    assert calls == [1] and not bg.done()
    gate.set()
    bg._thread.join(60)


def _mi(avail, total=400.0):
    return {"mem_total_gb": total, "mem_available_gb": avail}


def test_host_mem_watch_trips_below_floor_and_check_raises():
    seq = iter([_mi(300.0), _mi(100.0), _mi(50.0), _mi(250.0)])
    mw = worker.HostMemWatch(0.15, reader=lambda: next(seq), rss_reader=lambda: 12.5)
    mw.sample()
    mw.sample()
    mw.check()                                    # 100 GB > 15% of 400 GB = 60 GB
    mw.sample()                                   # 50 GB < 60 GB -> tripped
    with pytest.raises(worker.HostMemoryError, match="MemAvailable 50.0 GB"):
        mw.check()
    mw.sample()
    s = mw.summary()
    assert s["mem_available_min_gb"] == 50.0 and s["rss_max_gb"] == 12.5 and s["samples"] == 4
    assert "50.0 GB" in s["tripped"]                # the first trip is kept


def test_host_mem_watch_unreadable_never_trips_and_thread_samples():
    mw = worker.HostMemWatch(0.15, period_s=0.01, reader=lambda: None, rss_reader=lambda: None).start()
    deadline = __import__("time").time() + 10
    while mw.samples < 3 and __import__("time").time() < deadline:
        threading.Event().wait(0.01)
    s = mw.stop()
    mw.check()
    assert s["samples"] >= 3 and s["mem_available_min_gb"] is None and s["tripped"] is None


def test_aot_mem_preflight_rule():
    cfg = tiny_cfg(aot_compile_during_load=True)
    skip = worker.aot_mem_preflight(cfg, reader=lambda: _mi(100.0))
    assert skip is not None and "100.0 GB < aot_min_mem_available_gb 120.0" in skip["reason"]
    assert worker.aot_mem_preflight(cfg, reader=lambda: _mi(200.0)) is None
    assert worker.aot_mem_preflight(cfg, reader=lambda: None) is None      # unreadable (not Linux): no rule


def test_aot_load_hbm_note_labels_and_alarms():
    class FakeBg:
        hbm_sum = {"code_sum": 1000, "total": 5000}

        def done(self):
            return True

    cfg = tiny_cfg(hbm_headroom_bytes=4_000)
    ok = worker.aot_load_hbm_note(FakeBg(), {"peak_bytes_in_use": 10_000, "bytes_limit": 20_000}, cfg)
    assert ok["compile_running_during_load"] and ok["code_sum_bytes"] == 1000 and ok["peak_free_bytes"] == 10_000
    assert "low_headroom" not in ok and ok["weights_total_est"] > 0
    low = worker.aot_load_hbm_note(FakeBg(), {"peak_bytes_in_use": 17_000, "bytes_limit": 20_000}, cfg)
    assert low["low_headroom"] is True
    assert "peak_free_bytes" not in worker.aot_load_hbm_note(FakeBg(), {"error": "x"}, cfg)


def test_reset_watch_clears_counters():
    cmp.install_compile_watch()
    with cmp._watch_lock:
        cmp._watch.update(compiles=3, live_compiles=2, cache_hits=1)
    cmp._reset_watch_for_tests()
    ws = cmp.watch_state()
    assert (ws["compiles"], ws["live_compiles"], ws["cache_hits"], ws["ready"]) == (0, 0, 0, False)


def test_abstract_mismatches_reports_shape_dtype_and_structure(mesh, stub_weights):
    w, _ = stub_weights
    a = pg.abstract_like(w)
    assert pg.abstract_mismatches(a, w, "w") == []
    a2 = type(a)(embed=a.embed, mix=jax.ShapeDtypeStruct((3, 3), np.float32, sharding=a.mix.sharding),
                 lm_head=jax.ShapeDtypeStruct(a.lm_head.shape, np.int32, sharding=a.lm_head.sharding))
    m = pg.abstract_mismatches(a2, w, "w")
    assert len(m) == 2 and "w.mix" in m[0] and "int32" in m[1]
    assert "tree structure" in pg.abstract_mismatches((a.embed,), w, "w")[0]


# ------------------------------------------------------------------------------------------------ real model, TINY
@pytest.mark.slow
def test_real_tiny_compile_during_load_identical_and_no_first_call_compile(tmp_path, clean_watch):
    from ergo_tpu.config import Config
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh

    cfg_d = dict(TINY, num_hidden_layers=2, shared_intermediate_size=TINY["hidden_size"])
    ck = make_checkpoint(tmp_path / "ck", cfg_d, seed=0, profile="stable")
    cfg = Config.load(cfg_d, **dict(TINY_RUNTIME, kernels=kernels("xla")))
    mesh = fake_mesh(cfg)
    progs = pg.build_programs(cfg, mesh, None)
    w_abs, st_abs = pg.abstract_weights_state(cfg, mesh)
    bg = worker.BackgroundStartupCompile(progs, cfg, mesh, w_abs, st_abs, pg.startup_program_keys(cfg)).start()
    w = load_weights(cfg, mesh, LocalFileSource(ck))            # concurrent with the compile thread
    state = progs.init_state()
    info = bg.join(w, state)
    assert info["used"] and "mismatches" not in info, info      # load_weights / init_state == the abstract specs
    exes = progs.compiled_programs()

    ref = pg.build_programs(cfg, mesh, None)
    st_ref = ref.init_state()
    ref.compile_startup(w, st_ref)
    for name, exe in ref.compiled_programs().items():
        assert _hlo(exes[name]) == _hlo(exe), f"{name}: abstract compile differs from the concrete one"

    cmp.mark_ready(fail_on_live_compile=True)
    c0 = cmp.watch_state()["compiles"]
    outs = []
    for p, st in ((progs, state), (ref, st_ref)):
        ex = Executor(cfg, mesh, p, w, st)
        _prefill(ex, 32, 20)
        outs.append(np.asarray(ex.run({"op": "decode", "b": 1, "lanes": [0], "n_steps": 4}).tokens))
    assert cmp.watch_state()["compiles"] == c0 and cmp.live_compile_failure() is None
    np.testing.assert_array_equal(outs[0], outs[1])
    assert all(progs.compiled_programs()[n] is e for n, e in exes.items())


# ------------------------------------------------------------------------------------------------ worker, TINY
def _worker_run(tmp_path, monkeypatch, *, aot: bool, run_id: str, mode: str = "bench", prompt_len: int = 20):
    from ergo_tpu.runtime import mesh as mesh_mod
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh

    cfg_d = dict(TINY, num_hidden_layers=2, shared_intermediate_size=TINY["hidden_size"])
    ck = tmp_path / "ckpt"
    if not ck.exists():
        make_checkpoint(ck, cfg_d, seed=0, profile="stable")
    rt = dict(TINY_RUNTIME, kernels=kernels("xla"), aot_compile_during_load=aot)
    rt = {k: list(v) if isinstance(v, tuple) else v for k, v in rt.items()}
    run_dir = tmp_path / run_id
    run = {"run_id": run_id, "mode": mode, "num_processes": 1,
           "model": {"source": f"local:{ck}", "config": cfg_d, "verify": "standard"},
           "runtime": rt, "paths": {"root": str(tmp_path), "run_dir": str(run_dir), "compile_cache": ""},
           "bench": {"prompt_len": prompt_len, "max_new_tokens": 6, "concurrency": 2, "requests": 2, "seed": 3}}
    p = tmp_path / f"{run_id}.json"
    p.write_text(json.dumps(run), encoding="utf-8")
    monkeypatch.setenv("ERGO_PROCESS_ID", "0")
    monkeypatch.delenv("ERGO_ARTIFACTS_UPLOAD", raising=False)
    mesh = fake_mesh(tiny_cfg())                    # same (8,4) mesh shape for the 2-layer TINY config
    monkeypatch.setattr(mesh_mod, "build_mesh", lambda cfg, *a, **k: mesh)
    monkeypatch.setattr(worker, "install_signal_handlers", lambda: [])
    cmp.install_compile_watch()
    cmp._reset_watch_for_tests()
    try:
        rc = worker.main(["--run", str(p)])
    finally:
        live = cmp.watch_state()["live_compiles"]
        cmp._reset_watch_for_tests()
    rec = json.loads((run_dir / "receipt.rank0.json").read_text(encoding="utf-8"))
    return rc, rec, live, run_dir


def _bench_tokens(run_dir):
    res = json.loads((run_dir / "bench.json").read_text(encoding="utf-8"))
    return res, [r["tokens"] for r in res["per_request"]]


@pytest.mark.slow
def test_worker_tiny_aot_during_load_matches_serial(tmp_path, monkeypatch):
    rc, rec, live, rd = _worker_run(tmp_path, monkeypatch, aot=True, run_id="aot-on")
    assert rc == 0
    aot = rec["aot_load"]
    assert rec["aot_compile_during_load"] is True
    assert aot["used"] is True and "mismatches" not in aot, aot          # load_weights == abstract specs
    assert aot["programs"] == ["decode_1", "decode_4", "prefill_32"]
    assert rec["compile_watch_at_ready"]["compiles"] > 0
    assert rec["compile_watch_at_exit"]["ready"] is True
    assert rec["compile_watch_at_exit"]["live_compiles"] == live == 0, "the bench (first calls) compiled after READY"
    assert aot["host_mem"]["samples"] >= 1 and rec["aot_host_mem"]["tripped"] is None
    assert aot["hbm_sum_in_thread"]["available"] is True
    assert rec["load"]["aot"]["compile_running_during_load"] is True
    assert {"decode_b1", "decode_b4", "prefill_32"} <= set(rec["programs"])
    assert rec["hbm_sum"]["available"] is True
    on_res, on_tok = _bench_tokens(rd)

    rc, rec_off, live_off, rd_off = _worker_run(tmp_path, monkeypatch, aot=False, run_id="aot-off")
    assert rc == 0 and "aot_load" not in rec_off and rec_off["aot_compile_during_load"] is False
    assert "aot" not in rec_off["load"] and "aot_host_mem" not in rec_off
    assert live_off == 0 == rec_off["compile_watch_at_exit"]["live_compiles"]
    off_res, off_tok = _bench_tokens(rd_off)
    assert on_tok == off_tok == [6, 6]
    for k in ("decode_b1", "decode_b4", "prefill_32"):
        assert rec["programs"][k]["memory"] == rec_off["programs"][k]["memory"]
        assert rec["programs"][k]["census"] == rec_off["programs"][k]["census"]


@pytest.mark.slow
def test_worker_tiny_injected_compile_error_is_worker_error_after_load(tmp_path, monkeypatch):
    real = cmp.compile_program

    def boom(name, *a, **k):
        if name == "prefill_32":
            raise RuntimeError("injected XLA compile failure")
        return real(name, *a, **k)

    monkeypatch.setattr(cmp, "compile_program", boom)
    with pytest.raises(RuntimeError, match="injected XLA compile failure"):
        _worker_run(tmp_path, monkeypatch, aot=True, run_id="aot-err")
    rows = [json.loads(x) for x in (tmp_path / "aot-err" / "rank0.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]
    ev = [r.get("event") for r in rows]
    i_fail, i_err = ev.index("aot_compile_failed"), ev.index("worker_error")
    assert "injected XLA compile failure" in rows[i_err]["error"]
    assert i_fail < i_err, ev    # after the load, or earlier: a load group after the failure aborts the load
    if "load_report" not in ev:
        assert "load_group" in ev[i_fail:i_err], ev


@pytest.mark.slow
def test_worker_tiny_compile_watch_at_exit_counts_a_bench_live_compile(tmp_path, monkeypatch):
    """The receipt evidence for "no live compile" is compile_watch_at_exit (counted after READY): a bench prompt that
    needs the non-startup prefill_64 chunk (bench mode: not fatal) shows up there and as a live_compile row."""
    rc, rec, live, rd = _worker_run(tmp_path, monkeypatch, aot=True, run_id="aot-live", prompt_len=50)
    assert rc == 0 and rec["aot_load"]["used"] is True
    assert live >= 1 and rec["compile_watch_at_exit"]["live_compiles"] == live, rec["compile_watch_at_exit"]
    ev = [json.loads(x).get("event") for x in (rd / "rank0.jsonl").read_text(encoding="utf-8").splitlines()
          if x.strip()]
    assert "live_compile" in ev


@pytest.mark.slow
def test_worker_tiny_serve_mode_compiles_serve_keys_in_the_thread(tmp_path, monkeypatch):
    """serve: fatal live compile -> serve_startup_keys join the background set, and the receipt's
    gate_startup_programs is the slice after the startup keys (uvicorn / the HTTP app are stubbed)."""
    import sys
    import types
    from ergo_tpu.serving import openai_server
    served = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: served.append(kw)))
    monkeypatch.setattr(openai_server, "create_app", lambda engine, tok, **kw: "app")
    rc, rec, live, _ = _worker_run(tmp_path, monkeypatch, aot=True, run_id="aot-serve", mode="serve")
    assert rc == 0 and served, "uvicorn.run was not reached"
    assert rec["fail_on_live_compile"] is True
    aot = rec["aot_load"]
    assert aot["used"] is True and aot["programs"] == ["decode_1", "decode_4", "prefill_32", "prefill_64"], aot
    assert rec["gate_startup_programs"] == ["prefill_64"]
    assert {"decode_b1", "decode_b4", "prefill_32", "prefill_64"} <= set(rec["programs"])
    assert live == 0 and rec["compile_watch_at_exit"]["ready"] is True


@pytest.mark.slow
def test_worker_tiny_low_mem_preflight_falls_back_to_serial(tmp_path, monkeypatch):
    from ergo_tpu.launcher.remote import preflight
    monkeypatch.setattr(preflight, "meminfo", lambda *a, **k: _mi(50.0))
    rc, rec, live, _ = _worker_run(tmp_path, monkeypatch, aot=True, run_id="aot-lowpre")
    assert rc == 0 and "aot_load" not in rec and "50.0 GB" in rec["aot_skipped"]["reason"]
    assert {"decode_b1", "decode_b4", "prefill_32"} <= set(rec["programs"]) and live == 0


@pytest.mark.slow
def test_worker_tiny_ram_floor_during_load_is_worker_error(tmp_path, monkeypatch):
    from ergo_tpu.launcher.remote import preflight
    seq = iter([_mi(300.0)])                      # the preflight passes, then MemAvailable is under 15 %
    monkeypatch.setattr(preflight, "meminfo", lambda *a, **k: next(seq, _mi(40.0)))
    with pytest.raises(worker.HostMemoryError, match="MemAvailable 40.0 GB"):
        _worker_run(tmp_path, monkeypatch, aot=True, run_id="aot-lowram")
    rd = tmp_path / "aot-lowram"
    rows = [json.loads(x) for x in (rd / "rank0.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ev = [r.get("event") for r in rows]
    assert "aot_mem_low" in ev and "worker_error" in ev and "load_report" not in ev, ev
    rec = json.loads((rd / "receipt.rank0.json").read_text(encoding="utf-8"))
    assert rec["aot_host_mem"]["tripped"] and rec["aot_host_mem"]["mem_available_min_gb"] == 40.0
