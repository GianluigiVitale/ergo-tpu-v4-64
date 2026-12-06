"""Review fixes (round 3): SIGTERM / SIGHUP run the worker's error path (abort key, final receipt), the JAX
coordination heartbeat outlives the ControlChannel thresholds, partial-slice TPU env vars are refused, and an empty
API-key file no longer turns auth off."""
from __future__ import annotations

import json
import os
import signal

import pytest

from ergo_tpu.runtime import distributed, observe, worker


# ------------------------------------------------------------------------------------------------ API key
def test_empty_api_key_file_refuses_instead_of_disabling_auth(tmp_path):
    p = tmp_path / "state" / "api-key"
    p.parent.mkdir()
    for content in ("", "  \n"):
        p.write_text(content, encoding="utf-8")
        with pytest.raises(worker.ApiKeyError, match="empty"):
            worker._api_key(str(p))
    p.unlink()
    key = worker._api_key(str(p))                                  # created atomically: never a partial file
    assert key and p.read_text(encoding="utf-8") == key and len(key) >= 32
    assert sorted(x.name for x in p.parent.iterdir()) == ["api-key"]   # no tmp left behind
    assert worker._api_key(str(p)) == key
    assert worker._api_key(None) is None


def test_server_start_logs_auth_state():
    src = open(worker.__file__, encoding="utf-8").read()
    assert 'auth="on" if key else "off"' in src and "timeout_graceful_shutdown=grace" in src


# ------------------------------------------------------------------------------------------------ signals
@pytest.fixture
def restore_signals():
    sigs = [signal.SIGTERM] + ([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])
    old = {s: signal.getsignal(s) for s in sigs}
    yield
    for s, h in old.items():
        signal.signal(s, h)
    worker._SIGNAL_STATE.update(raised=False, teardown=False)


def test_sigterm_runs_the_error_path_with_receipt(tmp_path, monkeypatch, restore_signals):
    """A SIGTERM (ergo stop, earlyoom) during distributed init: WorkerTerminated -> worker_error logged, abort key
    attempted for multi-process runs, final receipt written in `finally`; a second signal during teardown is
    ignored."""
    aborts = []

    def init(run, control=None):
        signal.raise_signal(signal.SIGTERM)
        raise AssertionError("not reached")

    class FakeChannel:
        def __init__(self, store, run_id, rank, **kw):
            pass

        def abort(self, reason):
            aborts.append(reason)

    monkeypatch.setattr(distributed, "initialize", init)
    monkeypatch.setattr(distributed, "JaxKVStore", lambda: None)
    monkeypatch.setattr(distributed, "ControlChannel", FakeChannel)
    monkeypatch.setenv("ERGO_PROCESS_ID", "1")
    monkeypatch.setenv("ERGO_ARTIFACTS_UPLOAD", "wrapper")
    run = {"run_id": "sig1", "mode": "serve", "num_processes": 2, "paths": {"root": str(tmp_path)}}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(run), encoding="utf-8")
    try:
        with pytest.raises(worker.WorkerTerminated):
            worker.main(["--run", str(p)])
    finally:
        observe.configure()
    rd = tmp_path / "runs" / "sig1"
    assert (rd / "receipt.rank1.json").exists() or any(rd.glob("receipt*.json"))
    events = [json.loads(x)["event"] for x in (rd / "rank1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "signal" in events and "worker_error" in events and "artifacts_upload" in events
    assert aborts and "WorkerTerminated" in aborts[0]
    assert worker._SIGNAL_STATE["teardown"]
    signal.raise_signal(signal.SIGTERM)                 # during / after teardown: logged, never raised again


def test_upload_only_mode(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "upload_run_dir", lambda run, d, rank: calls.append((d, rank)) or {"uploaded": True})
    monkeypatch.setenv("ERGO_PROCESS_ID", "5")
    run = {"run_id": "u1", "num_processes": 8, "paths": {"root": str(tmp_path)}}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(run), encoding="utf-8")
    old = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else None
    try:
        assert worker.main(["--run", str(p), "--upload-only"]) == 0
    finally:
        observe.configure()
        if old is not None:
            signal.signal(signal.SIGHUP, old)
    assert calls == [(tmp_path / "runs" / "u1", 5)]


# ------------------------------------------------------------------------------------------------ distributed
def test_jax_heartbeat_outlives_the_control_channel(monkeypatch):
    """jax's default heartbeat_timeout_seconds=100 < the 120 s ControlChannel thresholds: the service killed every
    survivor (no Python teardown) before the fail-closed / leader_dead paths could run."""
    import jax
    got = {}
    monkeypatch.setattr(jax.distributed, "initialize", lambda **kw: got.update(kw))
    for k in list(os.environ):
        if distributed.PARTIAL_SLICE_ENV_RE.match(k):
            monkeypatch.delenv(k)
    monkeypatch.setenv("ERGO_PROCESS_ID", "3")
    run = {"run_id": "h", "num_processes": 8, "coordinator": "10.0.0.1:1"}
    distributed.initialize(run, control=dict(worker.CONTROL_DEFAULTS))
    assert got["heartbeat_timeout_seconds"] == 600 and got["process_id"] == 3
    hb = got["heartbeat_timeout_seconds"]
    c = worker.CONTROL_DEFAULTS
    assert hb > 2 * max(c["follow_timeout_s"], c["leader_stale_s"], c["follower_stale_s"])
    with pytest.raises(ValueError, match="jax_heartbeat_timeout_s"):
        distributed.initialize(run, control=dict(worker.CONTROL_DEFAULTS, leader_stale_s=400.0))
    with pytest.raises(ValueError):
        distributed.initialize(run, control=dict(worker.CONTROL_DEFAULTS, jax_heartbeat_timeout_s=100.0))


@pytest.mark.parametrize("var", ["TPU_CHIPS_PER_PROCESS_BOUNDS", "TPU_HOST_BOUNDS", "TPU_CHIPS_PER_HOST_BOUNDS",
                                 "TPU_VISIBLE_DEVICES", "TPU_VISIBLE_CHIPS", "TPU_PROCESS_PORT",
                                 "TPU_MESH_CONTROLLER_PORT", "TPU_WORKER_HOSTNAMES", "TPU_SKIP_MDS_QUERY",
                                 "TPU_ACCELERATOR_TYPE", "TPU_PROCESS_BOUNDS"])
def test_partial_slice_env_refused_on_multi_process(monkeypatch, var):
    import jax
    monkeypatch.setattr(jax.distributed, "initialize", lambda **kw: None)
    for k in list(os.environ):
        if distributed.PARTIAL_SLICE_ENV_RE.match(k):
            monkeypatch.delenv(k)
    monkeypatch.setenv("ERGO_PROCESS_ID", "0")
    monkeypatch.setenv(var, "1")
    with pytest.raises(RuntimeError, match=var):
        distributed.initialize({"num_processes": 8})
    distributed.initialize({"num_processes": 1})                    # single process: allowed (local tests)
    monkeypatch.delenv(var)
    monkeypatch.setenv("TPU_LOG_DIR", "/dev/shm/ergo/tpu_logs")       # ours: allowed
    distributed.initialize({"num_processes": 8})
