"""PLAN B5: `--mode gate:ladder` runs several gates after ONE load (scripts/tpu/ladder.py + runtime/worker.py).

Fast tests use fake step modules (monkeypatched gate path) for the bundle semantics: per-step files, `_reset`
between steps, continue after FAIL / INVALID, `requires` blocked by INVALID (INVALID != pass), exception handling
(rank 0 releases the followers, remaining steps NOT_RUN), fail-fast preflight, startup set, exit codes. The slow test
runs the real gates on the TINY model with a failing step and an INVALID step blocking `requires`, and checks that
the startup set leaves no live compile in the gating steps.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from ergo_tpu.runtime import gates as G
from ergo_tpu.runtime import worker

FAKE = '''
NEEDS_WEIGHTS = True
NAME = {name!r}
STATUS = {status!r}
PROGS = {progs!r}


def run_gate(ctx):
    from ergo_tpu.runtime import gates
    ctx["trace"].append((NAME, dict(ctx["run"]["gate"])))
    if STATUS == "RAISE":
        raise RuntimeError("boom in " + NAME)
    if STATUS == "COMPILE":
        ctx["programs"].score[32].compiled = object()
    if STATUS == "UNSEALED":
        return {{"ok": True}}
    if STATUS == "MEAS":
        return {{"gate": NAME, "kind": "measurement", "status": "PASS", "ok": True}}
    if STATUS in ("DEFERRED", "DEFERRED_BAD", "DEFERRED_CTL"):   # INVALID only by deferred oracle requests
        return gates.finish(ctx, NAME, {{"ok": True, "n_compared": 1, "n_expected": 2,
                                        "control": {{"ok": STATUS == "DEFERRED_CTL"}},
                                        "invalid_reasons": ["prompt len 9: oracle deferred: 9-token prefill"],
                                        "deferred": {{"n_deferred": 1, "provisional_ok": STATUS != "DEFERRED_BAD"}}}})
    ok = {{"PASS": True, "FAIL": False, "INVALID": None, "COMPILE": True}}[STATUS]
    return gates.finish(ctx, NAME, {{"ok": ok, "n_compared": 2, "n_expected": 2, "control": {{"ok": False}}}})


def startup_programs(cfg, spec):
    return PROGS
'''


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    d = tmp_path / "gates"
    d.mkdir()
    spec = {"s_pass": ("PASS", [["score", 32]]), "s_fail": ("FAIL", [["decode", 1], ["score", 32]]),
            "s_invalid": ("INVALID", [["check_replicas", None]]), "s_req_pass": ("PASS", [["score", 999]]),
            "s_req_invalid": ("PASS", []), "s_req_fail": ("PASS", []), "s_raise": ("RAISE", []),
            "s_after": ("PASS", []), "s_compile": ("COMPILE", []), "s_unsealed": ("UNSEALED", []),
            "s_meas": ("MEAS", []), "s_deferred": ("DEFERRED", []), "s_deferred_bad": ("DEFERRED_BAD", []),
            "s_deferred_ctl": ("DEFERRED_CTL", []), "s_after2": ("PASS", [])}
    for name, (st, progs) in spec.items():
        (d / f"{name}.py").write_text(FAKE.format(name=name, status=st, progs=progs), encoding="utf-8")
    real = worker.gate_path

    def gate_path(name):
        p = d / f"{name}.py"
        return p if p.is_file() else real(name)
    monkeypatch.setattr(worker, "gate_path", gate_path)
    return d


class FakeExecutor:
    def __init__(self):
        self.resets = 0

    def run(self, cmd):
        assert cmd == {"op": "reset"}
        self.resets += 1


def _ctx(tmp_path, gate, **kw):
    run = {"run_id": "lad", "paths": {"run_dir": str(tmp_path / "run")}, "gate": gate}
    return dict({"run": run, "rank": 0, "num_processes": 1, "channel": None, "executor": FakeExecutor(),
                 "programs": None, "trace": []}, **kw)


def _read(tmp_path, name, rank=0):
    return json.loads((tmp_path / "run" / f"gate-{name}.rank{rank}.json").read_text(encoding="utf-8"))


def test_bundle_statuses_requires_and_files(tmp_path, fakes):
    lad = worker.load_gate("ladder")
    gate = {"steps": ["s_pass", "s_fail", "s_invalid", "s_req_pass", "s_req_invalid", "s_req_fail"],
            "requires": {"s_req_pass": "s_pass", "s_req_invalid": "s_invalid", "s_req_fail": "s_fail"},
            "step_overrides": {"s_fail": {"n_new": 7}}, "shared_key": 1}
    ctx = _ctx(tmp_path, gate)
    code = worker._run_gate("ladder", ctx, mod=lad)
    summ = _read(tmp_path, "ladder")
    st = {s["step"]: s["status"] for s in summ["steps"]}
    assert st == {"s_pass": "PASS", "s_fail": "FAIL", "s_invalid": "INVALID", "s_req_pass": "PASS",
                  "s_req_invalid": "SKIPPED", "s_req_fail": "SKIPPED"}
    assert summ["status"] == "FAIL" and summ["ok"] is False and code == 1
    assert summ["contract_sha"] == G.contract_info()["sha"]
    # one result file per step (incl. SKIPPED), executor reset before every step that ran, specs merged per step
    for s in gate["steps"]:
        assert _read(tmp_path, s)["status"] == st[s]
    assert ctx["executor"].resets == 4
    names = [n for n, _ in ctx["trace"]]
    assert names == ["s_pass", "s_fail", "s_invalid", "s_req_pass"]
    specs = dict(ctx["trace"])
    assert specs["s_fail"]["n_new"] == 7 and "n_new" not in specs["s_pass"] and specs["s_pass"]["shared_key"] == 1
    assert all(k not in specs["s_pass"] for k in ("steps", "requires", "step_overrides"))
    # INVALID without any FAIL -> bundle INVALID (exit 3); all PASS -> PASS (exit 0)
    gate2 = {"steps": ["s_pass", "s_invalid", "s_req_invalid"], "requires": {"s_req_invalid": "s_invalid"}}
    assert worker._run_gate("ladder", _ctx(tmp_path, gate2), mod=lad) == 3
    assert _read(tmp_path, "ladder")["status"] == "INVALID"
    assert worker._run_gate("ladder", _ctx(tmp_path, {"steps": ["s_pass", "s_req_pass"],
                                                       "requires": {"s_req_pass": "s_pass"}}), mod=lad) == 0
    # a step whose result is not sealed by gates.finish counts as INVALID
    assert worker._run_gate("ladder", _ctx(tmp_path, {"steps": ["s_pass", "s_unsealed"]}), mod=lad) == 3


class FakeStore:
    def __init__(self):
        self.d = {}

    def set(self, k, v):
        self.d[k] = v


class FakeChannel:
    def __init__(self):
        self.store = FakeStore()

    def _k(self, *a):
        return "/".join(a)


def test_step_exception_releases_followers_and_stops(tmp_path, fakes):
    lad = worker.load_gate("ladder")
    ch = FakeChannel()
    ctx = _ctx(tmp_path, {"steps": ["s_pass", "s_raise", "s_after"]}, channel=ch, num_processes=8)
    with pytest.raises(RuntimeError, match="boom in s_raise"):
        lad.run_gate(ctx)
    # rank 0 published an INVALID verdict for the raising step (followers in finish() are released)
    v = json.loads(ch.store.d["gate/s_raise"])
    assert v["status"] == "INVALID" and v["ok"] is None
    summ = _read(tmp_path, "ladder")
    assert [s["status"] for s in summ["steps"]] == ["PASS", "INVALID", "NOT_RUN"] and summ["status"] == "INVALID"
    assert "boom" in _read(tmp_path, "s_raise")["error"]
    assert [n for n, _ in ctx["trace"]] == ["s_pass", "s_raise"]


def test_spec_errors_fail_fast_before_any_load(tmp_path, fakes, monkeypatch):
    lad = worker.load_gate("ladder")
    bad = [({}, "empty"), ({"steps": ["a", "a"]}, "duplicates"), ({"steps": ["ladder"]}, "itself"),
           ({"steps": ["s_pass", "s_fail"], "requires": {"s_pass": "s_fail"}}, "EARLIER"),
           ({"steps": ["s_pass"], "requires": {"x": "s_pass"}}, "not a step"),
           ({"steps": ["s_pass"], "step_overrides": {"x": {}}}, "unknown steps")]
    for spec, msg in bad:
        with pytest.raises(ValueError, match=msg):
            lad.check_spec(spec)
    with pytest.raises(worker.GateUnavailable, match="no gate script"):
        worker.gate_preflight(lad, {"run_id": "x", "gate": {"steps": ["s_pass", "does_not_exist"]}})
    with pytest.raises(worker.GateUnavailable, match="preflight failed"):
        worker.gate_preflight(lad, {"run_id": "x", "gate": {"steps": []}})
    # through worker.main: refused before distributed init / any load
    from ergo_tpu.runtime import distributed
    called = []
    monkeypatch.setattr(distributed, "initialize", lambda *a, **k: called.append("init"))
    run = {"run_id": "g2", "mode": "gate:ladder", "paths": {"root": str(tmp_path)},
           "gate": {"steps": ["prefill_parity", "nope_gate"]}}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(worker.GateUnavailable, match="nope_gate"):
        worker.main(["--run", str(p)])
    assert called == [] and not (tmp_path / "runs").exists()


def test_startup_set_is_the_gating_steps_programs(fakes):
    lad = worker.load_gate("ladder")
    spec = {"steps": ["s_pass", "s_fail", "s_invalid", "s_req_pass"], "requires": {"s_req_pass": "s_pass"}}
    keys = lad.startup_programs(None, spec)
    # s_req_pass (MEAS, has `requires`) contributes nothing: its programs may live-compile after the gate passed
    assert keys == [["check_replicas", None], ["decode", 1], ["score", 32]]
    run = {"run_id": "x", "gate": spec}
    assert worker.gate_startup_keys(lad, None, run) == keys
    assert worker.gate_startup_keys(None, None, run) == []
    assert worker.gate_startup_keys(types.SimpleNamespace(), None, run) == []


def test_live_compile_in_a_gating_step_is_reported(tmp_path, fakes):
    lad = worker.load_gate("ladder")
    progs = types.SimpleNamespace(prefill={}, decode={}, score={32: types.SimpleNamespace(compiled=None)},
                                  check_replicas=types.SimpleNamespace(compiled=object()))
    r = lad.run_gate(_ctx(tmp_path, {"steps": ["s_compile", "s_pass"]}, programs=progs))
    assert r["live_compiles_in_gating_steps"] == ["s_compile:score_32"]
    assert r["steps"][0]["live_compiled"] == ["score_32"] and r["steps"][1]["live_compiled"] == []
    # review:0 #4: the live-compiling gating step is INVALID (it would otherwise PASS), so the bundle is INVALID
    assert r["steps"][0]["status"] == "INVALID" and r["steps"][1]["status"] == "PASS" and r["status"] == "INVALID"
    s0 = _read(tmp_path, "s_compile")
    assert s0["status"] == "INVALID" and any("live compile" in x for x in s0["invalid_reasons"])


def test_measurement_never_satisfies_requires(tmp_path, fakes):
    """review:0 #7: a `kind: measurement` result (load_check style: status PASS, no counts) cannot unlock a step."""
    lad = worker.load_gate("ladder")
    r = lad.run_gate(_ctx(tmp_path, {"steps": ["s_meas", "s_after"], "requires": {"s_after": "s_meas"}}))
    assert r["steps"][1]["status"] == "SKIPPED" and "measurement" in r["steps"][1]["reason"]


def test_gate_exit_codes():
    assert worker.gate_exit_code({"status": "PASS", "ok": True}) == 0
    assert worker.gate_exit_code({"status": "FAIL", "ok": False}) == 1
    assert worker.gate_exit_code({"status": "INVALID", "ok": None}) == 3
    # review:0 #6: an unsealed result is INVALID whatever its ok; only a declared measurement goes by ok
    assert worker.gate_exit_code({"ok": True}) == 3 and worker.gate_exit_code({"ok": False}) == 3
    assert worker.gate_exit_code({"kind": "measurement", "ok": True}) == 0
    assert worker.gate_exit_code({"kind": "measurement", "ok": False}) == 1
    assert worker.gate_exit_code({}) == 3 and worker.gate_exit_code(None) == 3


def test_real_steps_have_startup_programs_and_the_ladder_loads():
    for name in ("prefill_parity", "decode_parity", "layer_parity"):
        assert callable(worker.load_gate(name).startup_programs)
    lad = worker.load_gate("ladder")
    assert lad.NEEDS_WEIGHTS and callable(lad.preflight) and callable(lad.startup_programs)


# ------------------------------------------------------------------------------------------------ TINY end to end
from tests.integration.test_gates import stack  # noqa: E402,F401  (module-scoped TINY stack fixture)


@pytest.mark.slow
def test_ladder_tiny_failing_and_invalid_steps_one_load(stack, tmp_path):  # noqa: F811
    from ergo_tpu.runtime.engine import Executor
    from ergo_tpu.runtime.programs import build_programs
    ctx0, _ = stack
    cfg, mesh, w = ctx0["cfg"], ctx0["mesh"], ctx0["weights"]
    progs = build_programs(cfg, mesh, ctx0["mask"])          # fresh: nothing compiled yet
    ex = Executor(cfg, mesh, progs, w)
    spec = dict(ctx0["run"]["gate"], allow_bar_override="TINY",
                steps=["prefill_parity", "decode_parity", "layer_parity", "rounding_gate"],
                requires={"rounding_gate": "layer_parity"},
                step_overrides={
                    # FAIL: decode == re-prefill / batched == solo with a 0-nat gap allowed (v1) and a re-prefill
                    # judge share bar above 1 (v2.3 share rule, v2.4 off-rate key nulled) (TINY-only override)
                    "decode_parity": {"bars_override": {"decode_reprefill_gap": 0.0, "batched_solo_gap": 0.0,
                                                        "reprefill_top1": 1.01, "reprefill_off_rate": None}},
                    # INVALID: oracle cache configured but empty -> miss, no inline fallback
                    "layer_parity": {"oracle_cache": str(tmp_path / "no-oracle-cache")}})
    run = dict(ctx0["run"], run_id="lad-tiny", gate=spec, paths={"run_dir": str(tmp_path / "run")})
    lad = worker.load_gate("ladder")
    worker.gate_preflight(lad, run)
    keys = worker.gate_startup_keys(lad, cfg, run)
    assert ["check_replicas", None] in keys and ["score", 64] in keys and ["decode", 4] in keys
    progs.compile_startup(w, ex.state)
    names = worker.compile_programs(progs, w, ex.state, keys, cfg, mesh)
    assert "check_replicas" in names and "score_64" in names
    code = worker._run_gate("ladder", dict(ctx0, run=run, programs=progs, executor=ex), mod=lad)
    summ = _read(tmp_path, "ladder")
    st = {s["step"]: s["status"] for s in summ["steps"]}
    print("\n[ladder]", st, summ["live_compiles_in_gating_steps"])
    assert st == {"prefill_parity": "PASS", "decode_parity": "FAIL", "layer_parity": "INVALID",
                  "rounding_gate": "SKIPPED"}
    assert summ["status"] == "FAIL" and code == 1
    assert any("miss" in x for x in _read(tmp_path, "layer_parity")["invalid_reasons"])
    # the startup set covered every production program of the gating steps: no live compile mid-gate
    assert summ["live_compiles_in_gating_steps"] == []
    pp = _read(tmp_path, "prefill_parity")
    assert pp["n_compared"] == pp["n_expected"] and pp["control"]["ok"] is False and pp["contract_sha"]
    assert Path(tmp_path / "run" / "gate-rounding_gate.rank0.json").is_file()


def test_requires_deferred_provisional_is_opt_in(tmp_path, fakes):
    """Audit A3 / plan-decisions-7: a required step INVALID only by deferred oracle requests blocks `requires` by
    default (PLAN v3.1: MEAS only after an in-launch L3 PASS); with gate.requires_deferred "provisional" the dependent
    runs and is labelled PROVISIONAL; a deferred step whose device-side checks failed never unlocks it."""
    lad = worker.load_gate("ladder")
    gate = {"steps": ["s_deferred", "s_after"], "requires": {"s_after": "s_deferred"}}
    r = lad.run_gate(_ctx(tmp_path, gate))
    assert [s["status"] for s in r["steps"]] == ["INVALID", "SKIPPED"] and "provisional_steps" not in r
    r = lad.run_gate(_ctx(tmp_path, dict(gate, requires_deferred="provisional")))
    # review-fixes MED 2: the provisional dependent ran and PASSED, but is sealed INVALID (never a PASS on disk)
    assert [s["status"] for s in r["steps"]] == ["INVALID", "INVALID"] and r["status"] == "INVALID"
    assert r["provisional_steps"] == ["s_after"] and r["steps"][1]["provisional"]["requires"] == "s_deferred"
    after = _read(tmp_path, "s_after")
    assert after["provisional"]["requires_status"] == "INVALID" and after["provisional_status"] == "PASS"
    assert after["status"] == "INVALID" and after["ok"] is None
    assert any(x.startswith("provisional on s_deferred") for x in after["invalid_reasons"])
    # ... and the provisional note propagates to a dependent of the dependent
    chain = {"steps": ["s_deferred", "s_after", "s_after2"], "requires": {"s_after": "s_deferred",
                                                                         "s_after2": "s_after"},
             "requires_deferred": "provisional"}
    r = lad.run_gate(_ctx(tmp_path, chain))
    assert [s["status"] for s in r["steps"]] == ["INVALID", "INVALID", "INVALID"]
    assert r["provisional_steps"] == ["s_after", "s_after2"]
    assert _read(tmp_path, "s_after2")["provisional"]["requires"] == "s_after"
    # review-fixes MED 1: allowlist; a passing shifted control (control ok=True) is not deferral-only -> blocks
    ctl = {"steps": ["s_deferred_ctl", "s_after"], "requires": {"s_after": "s_deferred_ctl"},
           "requires_deferred": "provisional"}
    r = lad.run_gate(_ctx(tmp_path, ctl))
    assert [s["status"] for s in r["steps"]] == ["INVALID", "SKIPPED"]
    bad = {"steps": ["s_deferred_bad", "s_after"], "requires": {"s_after": "s_deferred_bad"},
           "requires_deferred": "provisional"}
    r = lad.run_gate(_ctx(tmp_path, bad))
    assert [s["status"] for s in r["steps"]] == ["INVALID", "SKIPPED"]
    with pytest.raises(ValueError, match="requires_deferred"):
        lad.check_spec(dict(gate, requires_deferred="yes"))


def test_provisional_ok_is_an_allowlist():
    """review-fixes MED 1: only deferral reasons (deferred prompt, the short count, an undecided control) qualify."""
    lad = worker.load_gate("ladder")
    base = {"status": "INVALID", "deferred": {"provisional_ok": True}}
    ok = ["prompt len 9: oracle deferred: 9-token prefill (see oracle_todo.json)", "n_compared 1 != n_expected 2",
          "must-FAIL control did not fail (control ok=None): the gate cannot discriminate"]
    assert lad.provisional_ok(dict(base, invalid_reasons=ok))
    assert not lad.provisional_ok(dict(base, invalid_reasons=ok[1:]))          # nothing actually deferred
    for bad in ("must-FAIL control did not fail (control ok=True): the gate cannot discriminate", "ok is null",
                "taps invalid at layer 3", "prompt len 9: oracle cache miss", "some future reason"):
        assert not lad.provisional_ok(dict(base, invalid_reasons=ok + [bad])), bad
    assert not lad.provisional_ok(dict(base, invalid_reasons=ok, deferred={"provisional_ok": False}))
    assert not lad.provisional_ok(dict(base, status="PASS", invalid_reasons=[]))


def test_ladder_b1_spec_defers_the_oracle_and_keeps_requires_blocking():
    """Audit A3: the W4 bundle runs L3 / L4 with gate.oracle "defer" + the B6a cache (L4 writes oracle_todo.json
    instead of going INVALID with nothing to resume); every step sees the same oracle keys; `requires` stays blocking
    (PLAN v3.1) and the spec passes the ladder preflight."""
    lad = worker.load_gate("ladder")
    # review-fixes MED 5: the W4 bundle spec is TRACKED (configs/), not in the gitignored scratch/
    g = json.loads((Path(__file__).resolve().parents[2] / "configs" / "ladder_b1.json").read_text(encoding="utf-8"))
    steps, req = lad.check_spec(g)
    assert g["oracle"] == "defer" and g["oracle_cache"].startswith("gs://") and g.get("requires_deferred") is None
    assert g["pert_prompts"] == [65, 987] and g["_lengths"]["prefill_prompts"] == [65, 987, 1030, 2100, 70]
    for s in steps:
        assert G.oracle_mode({"run": {"gate": lad.step_spec(g, s)}}) == "defer"
    assert set(req) == {"decode_bench", "router_stats", "spec_verify_cost"}
    lad.preflight({"run_id": "x", "gate": g})
