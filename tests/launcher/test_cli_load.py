"""PLAN LD0 launch flags (--verify, --shm-cache, --shm-cache-reserve-gb, --golden-manifest, --load-json) -> run.json
`model`, shown by `ergo launch --dry-run`; `collect` / `shm-clean` subcommands wired (fakes only, never ssh/gcloud)."""
from __future__ import annotations

import json

import pytest

from ergo_tpu import cli

BASE = ["launch", "--dry-run", "--no-stage", "--tokenizer-dir", "/dev/shm/ergo/tokenizer/x", "--commit", "abc123"]


def _dry_run_json(capsys, *extra) -> dict:
    assert cli.main([*BASE, *extra]) == 0
    out = capsys.readouterr().out
    return json.loads(out.split("run.json:\n", 1)[1])


def test_defaults_unchanged(capsys):
    m = _dry_run_json(capsys)["model"]
    assert m["verify"] == "standard" and m["shm_cache"] is None and m["shm_cache_need_gb"] == 0.0
    assert "golden_manifest" not in m and "shm_cache_reserve_gb" not in m
    # no --load-json: the LD2-confirmed production load (knobs.PRODUCTION_LOAD)
    from ergo_tpu.loader.knobs import PRODUCTION_LOAD, knob_problems
    assert m["load"] == PRODUCTION_LOAD and not knob_problems(PRODUCTION_LOAD)


def test_explicit_empty_load_json_is_the_legacy_path(capsys):
    m = _dry_run_json(capsys, "--load-json", "{}")["model"]
    assert "load" not in m


def test_production_placement_default(capsys):
    """rs1 GO (2026-12-04): launch writes cli.PRODUCTION_PLACEMENT unless expert_placement is named; null = identity;
    load_check and a non-production mesh keep identity."""
    from pathlib import Path
    assert (Path(cli.__file__).resolve().parents[1] / cli.PRODUCTION_PLACEMENT).is_file()
    assert _dry_run_json(capsys)["runtime"]["expert_placement"] == cli.PRODUCTION_PLACEMENT
    rt = _dry_run_json(capsys, "--runtime-json", '{"expert_placement": null}')["runtime"]
    assert rt["expert_placement"] is None
    rt = _dry_run_json(capsys, "--runtime-json", '{"expert_placement": "configs/placement/rs1r8.json"}')["runtime"]
    assert rt["expert_placement"] == "configs/placement/rs1r8.json"
    assert "expert_placement" not in _dry_run_json(capsys, "--mode", "gate:load_check")["runtime"]


def test_new_keys_in_dry_run(capsys, tmp_path):
    f = tmp_path / "load.json"
    f.write_text('{"threads": 128, "reads_only": true}', encoding="utf-8")
    run = _dry_run_json(capsys, "--mode", "gate:load_check", "--verify", "full", "--shm-cache", "/dev/shm/ergo/cache",
                        "--shm-cache-reserve-gb", "20", "--golden-manifest",
                        "/dev/shm/ergo/golden/load_manifest.rank{rank}.json", "--load-json", f"@{f}",
                        "--gate-json", '{"sweep":[{"threads":64},{"reads_only":true}]}')
    m = run["model"]
    assert m["verify"] == "full" and m["shm_cache"] == "/dev/shm/ergo/cache"
    assert m["shm_cache_reserve_gb"] == 20.0 and m["shm_cache_need_gb"] == cli.SHM_CACHE_PAYLOAD_GB + 20.0
    assert m["golden_manifest"].endswith("load_manifest.rank{rank}.json")
    assert m["load"] == {"threads": 128, "reads_only": True}
    assert run["gate"]["sweep"][1] == {"reads_only": True} and run["mode"] == "gate:load_check"


def test_shm_cache_without_reserve_uses_launcher_default(capsys):
    from ergo_tpu.launcher.launch import SHM_CACHE_NEED_GB
    m = _dry_run_json(capsys, "--shm-cache", "/dev/shm/ergo/cache", "--load-json", '{"max_inflight_gb": 16}')["model"]
    assert m["shm_cache_need_gb"] == SHM_CACHE_NEED_GB and m["load"] == {"max_inflight_gb": 16}


@pytest.mark.parametrize("extra", [
    ["--load-json", '{"thread": 64}'],
    ["--load-json", '{"threads": 0}'],
    ["--load-json", '{"reads_only": "yes"}'],
    ["--load-json", '{"reads_only": true}'],                # only with --mode gate:load_check
    ["--load-json", '{"max_inflight_gb": 4, "max_inflight_bytes": 4}'],
    ["--load-json", '[1, 2]'],
    ["--shm-cache", "/tmp/cache"],
    ["--shm-cache", "/dev/shm/ergo/../../etc"],
    ["--shm-cache-reserve-gb", "20"],                       # needs --shm-cache
    ["--verify", "fast"],
])
def test_bad_load_flags_exit_before_launch(extra, capsys):
    with pytest.raises(SystemExit):
        cli.main([*BASE, *extra])


def test_parse_load_knobs_unit():
    assert cli.parse_load_knobs(None) == {}
    assert cli.parse_load_knobs('{"prefetch_groups": 3}') == {"prefetch_groups": 3}


def test_collect_and_shm_clean_wired(monkeypatch, capsys, tmp_path):
    from ergo_tpu.launcher import collect
    seen = {}

    def fake_collect(run_id, rung, **kw):
        seen["collect"] = (run_id, rung, kw)
        return {"dest": str(tmp_path), "copied": 3, "missing": [], "summary": {"verdict": "PASS", "diffs": []}}

    def fake_clean(hosts, **kw):
        seen["clean"] = (len(hosts), kw)
        return {"ok": True, "lines": ["rank 0: delete 0"]}
    monkeypatch.setattr(collect, "collect", fake_collect)
    monkeypatch.setattr(collect, "shm_clean", fake_clean)
    assert cli.main(["collect", "--run-id", "r1", "--rung", "L3", "--out-root", str(tmp_path), "--date",
                     "2026-12-03", "--load-reports"]) == 0
    rid, rung, kw = seen["collect"]
    assert (rid, rung, kw["date"], kw["load_reports"], kw["xprof"]) == ("r1", "L3", "2026-12-03", True, True)
    assert "verdict=PASS" in capsys.readouterr().out
    assert cli.main(["shm-clean", "--keep", "r9", "--keep-runs", "3"]) == 0
    n, kw = seen["clean"]
    assert n == 8 and kw == {"keep_runs": 3, "keep_src": 2, "keep": ["r9"], "execute": False}


@pytest.mark.parametrize("gate", ['{"sweep":[{"read_procs":16,"threads":8},{"reads_only":true}]}',
                                  '{"sweep":[{"reads_only":true},{"readprocs":3}]}',
                                  '{"sweep":[{},{"check_window":2}]}'])
def test_load_check_sweep_refused_by_dry_run(gate, capsys):
    """audit #6 review: every sweep entry (merged with --load-json) is checked on the operator machine."""
    with pytest.raises(SystemExit, match="--gate-json"):
        cli.main([*BASE, "--mode", "gate:load_check", "--layers", "8", "--gate-json", gate])


def test_load_json_combination_refused():
    with pytest.raises(SystemExit, match="threads >= read_procs"):
        cli.parse_load_knobs('{"read_procs": 16, "threads": 8}')
    assert cli.parse_load_knobs('{"read_procs": 16, "threads": 32}') == {"read_procs": 16, "threads": 32}
