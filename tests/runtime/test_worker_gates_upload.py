"""Review fixes in the worker: `--mode gate:<x>` fails before distributed init / the weight load when the gate script
has no run_gate(ctx); run artifacts are copied to gs://YOUR_BUCKET/ergo-tpu/runs/<run_id>/rank<N>/ (best effort,
bucket-guarded)."""
from __future__ import annotations

import json
import types

import pytest

from ergo_tpu.runtime import worker


def test_gate_without_run_gate_fails_before_any_load(tmp_path, monkeypatch):
    from ergo_tpu.runtime import distributed
    called = []
    monkeypatch.setattr(distributed, "initialize", lambda run: called.append("init"))
    run = {"run_id": "g1", "mode": "gate:layer_bench", "paths": {"root": str(tmp_path)}}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(worker.GateUnavailable, match="no run_gate"):
        worker.main(["--run", str(p)])
    with pytest.raises(worker.GateUnavailable, match="no gate script"):
        worker.main(["--run", str(p), "--mode", "gate:does_not_exist"])
    with pytest.raises(worker.GateUnavailable, match="bad gate name"):
        worker.load_gate("../x")
    assert called == [] and not (tmp_path / "runs").exists()
    for name in ("rounding_gate", "replica_gate", "layer_parity", "prefill_parity", "decode_parity"):
        assert callable(worker.load_gate(name).run_gate)


def test_run_dir_uploaded_to_the_allowed_prefix(tmp_path):
    d = tmp_path / "run"
    (d / "sub").mkdir(parents=True)
    (d / "receipt.rank3.json").write_text("{}")
    (d / "sub" / "trace.pb").write_text("x")
    calls = []

    def ok_runner(argv, **kw):
        calls.append((argv, kw))
        return types.SimpleNamespace(returncode=0, stderr="")
    from ergo_tpu.launcher.launch import make_run
    run = make_run(commit="abc", run_id="r42")
    assert run["artifacts"]["upload"] == "gs://YOUR_BUCKET/ergo-tpu/runs/"
    r = worker.upload_run_dir(run, d, 3, runner=ok_runner)
    assert r["uploaded"] and r["dest"] == "gs://YOUR_BUCKET/ergo-tpu/runs/r42/rank3/"
    argv, kw = calls[0]
    assert argv[:4] == ["gcloud", "storage", "cp", "--recursive"] and argv[-1] == r["dest"]
    assert sorted(argv[4:-1]) == sorted([str(d / "receipt.rank3.json"), str(d / "sub")])
    assert kw["timeout"] > 0 and "shell" not in kw
    # bucket guard, disabled upload, failures never raise
    assert not worker.upload_run_dir(dict(run, artifacts={"upload": "gs://other-bucket/x/"}), d, 0,
                                      runner=ok_runner)["uploaded"]
    assert "refused" in worker.upload_run_dir(dict(run, artifacts={"upload": "gs://YOUR_BUCKET/models/"}), d, 0,
                                              runner=ok_runner)["reason"]
    assert worker.upload_run_dir({"run_id": "x"}, d, 0, runner=ok_runner)["reason"] == "artifacts.upload not set"

    def boom(argv, **kw):
        raise FileNotFoundError("gcloud")
    assert not worker.upload_run_dir(run, d, 0, runner=boom)["uploaded"]
    bad = worker.upload_run_dir(run, d, 0, runner=lambda a, **k: types.SimpleNamespace(returncode=1, stderr="denied"))
    assert not bad["uploaded"] and "denied" in bad["reason"]
    assert len(calls) == 1
