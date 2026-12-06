"""SPEC-DECODE §7 / §9 S2: the launcher's `--spec-json` (cli.py) -> run.json `spec` (launcher/launch.py) -> the worker
Config (runtime/worker.build_config: SpecConfig + the draft config.json from the draft source, local_ring_slack 128
unless set). Spec off: run.json carries an empty `spec` and no draft source, and the Config is the spec-off one."""
from __future__ import annotations

import json

import pytest

from ergo_tpu import cli
from ergo_tpu.config import SpecConfig
from ergo_tpu.launcher import launch
from ergo_tpu.runtime import worker

BASE = ["launch", "--dry-run", "--no-stage", "--tokenizer-dir", "/dev/shm/ergo/tokenizer/x", "--commit", "abc123"]


def _dry_run_json(capsys, *extra) -> dict:
    assert cli.main([*BASE, *extra]) == 0
    out = capsys.readouterr().out
    return json.loads(out.split("run.json:\n", 1)[1])


def test_spec_off_by_default(capsys):
    run = _dry_run_json(capsys)
    assert run["spec"] == {} and run["model"]["draft_source"] is None
    assert "local_ring_slack" not in run["runtime"]


def test_spec_json_flag(capsys, tmp_path):
    run = _dry_run_json(capsys, "--spec-json", '{"enabled": true, "k": 5}')
    assert run["spec"] == {"enabled": True, "k": 5}
    assert run["runtime"]["local_ring_slack"] == launch.SPEC_LOCAL_RING_SLACK == 128
    assert run["model"]["draft_source"] == launch.DEFAULT_DRAFT_SOURCE
    f = tmp_path / "spec.json"
    f.write_text('{"enabled": true, "k": 3, "block_causal": false}', encoding="utf-8")
    run = _dry_run_json(capsys, "--spec-json", f"@{f}", "--runtime-json", '{"local_ring_slack": 16}',
                        "--draft-source", "local:/dev/shm/ergo/dspark")
    assert run["spec"]["k"] == 3 and run["spec"]["block_causal"] is False
    assert run["runtime"]["local_ring_slack"] == 16 and run["model"]["draft_source"] == "local:/dev/shm/ergo/dspark"


@pytest.mark.parametrize("bad", ['{"enabled": true, "kk": 4}', '[1, 2]'])
def test_bad_spec_json_exits_before_launch(bad, capsys):
    with pytest.raises(SystemExit):
        cli.main([*BASE, "--spec-json", bad])


def test_worker_build_config_with_spec(tmp_path):
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import draft_config_dict
    (tmp_path / "config.json").write_text(json.dumps(draft_config_dict(TINY)), encoding="utf-8")
    rt = {k: (list(v) if isinstance(v, tuple) else v) for k, v in TINY_RUNTIME.items()}
    run = launch.make_run(commit="abc", config=dict(TINY), runtime=rt, spec={"enabled": True, "k": 4},
                          draft_source=f"local:{tmp_path}")
    cfg = worker.build_config(run, None, LocalFileSource(tmp_path))
    assert cfg.spec == SpecConfig(enabled=True, k=4)
    assert cfg.draft is not None and cfg.runtime.local_ring_slack == 128
    assert worker.runtime_config(run).local_ring_slack == 128
    off = launch.make_run(commit="abc", config=dict(TINY), runtime=rt)
    cfg0 = worker.build_config(off, None)
    assert not cfg0.spec.enabled and cfg0.draft is None and cfg0.runtime.local_ring_slack == 0
    with pytest.raises(ValueError, match="draft source"):
        worker.build_config(run, None, None)
