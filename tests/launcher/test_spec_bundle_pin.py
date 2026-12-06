"""config.SPEC_BUNDLE_PIN, LIFTED (2026-12-04). Spec launches pinned the four glue-bundle flags false after the
spec-path parity FAIL (svp-20261204-061009). The pre-registered lift rule (notes/mxfp8-rs1-handover.md) was met:
hop-20261204-110505 passed the merged CPU-oracle decode_parity check, and the spec-only variant parity passed greedy
(svo-20261204-123107) and sampled (svos-20261204-124803). The pin is now empty, so spec and spec-off launches both get
the RuntimeConfig defaults (bundle ON, rope_roll ON) unless run.json `runtime` sets a key. The merge machinery
(apply_spec_bundle_pin; explicit values win) stays as a no-op for any future spec-only pin. The old pinned programs
stay pinned as the historical `spec_pin_sha256` constant of tests/spec/hlo_golden.py spec_pin_config (GLUE_OFF)."""
from __future__ import annotations

import json

import pytest

from ergo_tpu import cli
from ergo_tpu import config
from ergo_tpu.config import SPEC_BUNDLE_PIN, RuntimeConfig, apply_spec_bundle_pin
from ergo_tpu.launcher import launch
from ergo_tpu.runtime import worker

BASE = ["launch", "--dry-run", "--no-stage", "--tokenizer-dir", "/dev/shm/ergo/tokenizer/x", "--commit", "abc123"]
FLAGS = ("mxfp8_input_kernel", "moe_row_gather", "sampler_one_sort", "plan_slots_kernel")


def _dry_run_json(capsys, *extra) -> dict:
    assert cli.main([*BASE, *extra]) == 0
    return json.loads(capsys.readouterr().out.split("run.json:\n", 1)[1])


def test_pin_lifted_and_defaults_on():
    assert SPEC_BUNDLE_PIN == {}
    assert not hasattr(config, "SPEC_ROPE_ROLL_PIN") and not hasattr(config, "SPEC_RUNTIME_PIN")
    rc = RuntimeConfig()
    assert all(getattr(rc, k) is True for k in FLAGS) and rc.rope_roll is True


def test_apply_spec_bundle_pin_is_a_noop_and_explicit_values_pass_through():
    assert apply_spec_bundle_pin(None, {"enabled": True}) == {}
    assert apply_spec_bundle_pin({"a": 1}, None) == {"a": 1}
    rt = {"moe_row_gather": False, "rope_roll": False}
    out = apply_spec_bundle_pin(rt, {"enabled": True})
    assert out == rt and out is not rt                         # a copy, explicit values kept


@pytest.mark.parametrize("extra", [(), ("--mode", "gate:ladder"), ("--mode", "serve", "--preset", "serve-spec-2lane")])
def test_spec_launch_run_json_carries_no_bundle_keys(capsys, extra):
    run = _dry_run_json(capsys, "--spec-json", '{"enabled": true, "k": 4}', *extra)
    assert not set(FLAGS) & set(run["runtime"]) and "rope_roll" not in run["runtime"]
    assert run["runtime"]["local_ring_slack"] == 128 and run["runtime"]["expert_placement"] == cli.PRODUCTION_PLACEMENT


def test_spec_launch_explicit_flags_kept(capsys):
    """The old path stays reachable on a spec launch by explicit runtime values (e.g. a re-run of specv2old)."""
    run = _dry_run_json(capsys, "--spec-json", '{"enabled": true, "k": 4}', "--runtime-json",
                        '{"mxfp8_input_kernel": false, "plan_slots_kernel": false}')
    assert {k: run["runtime"][k] for k in ("mxfp8_input_kernel", "plan_slots_kernel")} == dict.fromkeys(
        ("mxfp8_input_kernel", "plan_slots_kernel"), False)
    assert not {"moe_row_gather", "sampler_one_sort"} & set(run["runtime"])


def test_worker_config_of_a_spec_run_is_the_production_default(tmp_path):
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import draft_config_dict
    (tmp_path / "config.json").write_text(json.dumps(draft_config_dict(TINY)), encoding="utf-8")
    rt = {k: (list(v) if isinstance(v, tuple) else v) for k, v in TINY_RUNTIME.items()}
    run = launch.make_run(commit="abc", config=dict(TINY), runtime=rt, spec={"enabled": True, "k": 4},
                          draft_source=f"local:{tmp_path}")
    assert not set(FLAGS) & set(run["runtime"])
    cfg = worker.build_config(run, None, LocalFileSource(tmp_path))
    assert {k: getattr(cfg.runtime, k) for k in (*FLAGS, "rope_roll")} == dict.fromkeys((*FLAGS, "rope_roll"), True)
    assert {k: getattr(worker.runtime_config(run), k) for k in FLAGS} == dict.fromkeys(FLAGS, True)
    run["runtime"]["moe_row_gather"] = False                   # explicit value still wins in the worker merge
    assert worker.build_config(run, None, LocalFileSource(tmp_path)).runtime.moe_row_gather is False
