"""PLAN PX1: scripts/tpu/ici_bench.py on 32 CPU devices (the numbers mean nothing on CPU; the structure, the HLO
census, the verdict rule and the gate wiring are what is tested)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.runtime import gates

REPO = Path(__file__).resolve().parents[2]


def _mod():
    spec = importlib.util.spec_from_file_location("ergo_ici_bench_t", REPO / "scripts" / "tpu" / "ici_bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ib():
    return _mod()


@pytest.fixture(scope="module")
def result(ib):
    spec = {"sizes": [4096, 32768], "chains": [2, 4], "reps": 3, "warmup": 1}
    return ib.ici_bench(None, mesh=gates.standalone_mesh((8, 4)), spec=spec, log=lambda *_: None)


def test_defaults_match_plan(ib):
    assert ib.NEEDS_WEIGHTS is False and callable(ib.run_gate)
    assert ib.DEFAULT_CHAINS == (10, 50)
    assert ib.DEFAULT_SIZES == (4096, 32768, 294912, 524288, 1048576, 4718592)     # 4K 32K 288K 512K 1M 4.6M
    assert set(ib.ARMS) == {"flat", "flat_aa", "hier", "feature", "expert", "all_gather", "scatter_combine"}
    assert ib.PPERMUTE_BYTES == 32 * 1024 and ib.P7_KILL_US == 25.0
    assert ib.GATE_SIZES == (32768, 294912) and ib.WIN_MARGIN_US == 5.0 and ib.WIN_SPREAD_FACTOR == 2.0


def test_result_structure_and_census(ib, result):
    assert result["kind"] == "measurement" and result["ok"] is True and result["status"] == "PASS"
    assert result["mesh"] == [8, 4] and not result["errors"]
    json.dumps(result)                                          # serializable as the worker writes it
    for size in ("4096", "32768"):
        rows = result["sizes"][size]
        assert list(rows) == ["flat", "flat_aa", "hier", "feature", "expert", "all_gather", "scatter_combine"]
        for arm, r in rows.items():
            assert r["n"] == 3 and r["p10_us"] <= r["median_us"] <= r["p90_us"], arm
            assert r["bytes"] == int(size) and r["chains"] == [2, 4]
            assert r["hlo_ok"] is True, (arm, r["hlo_note"])
        assert rows["flat"]["hlo"]["all-reduce"] == 2 and rows["hier"]["hlo"]["all-reduce"] == 4
        assert rows["all_gather"]["hlo"]["all-gather"] == 2
        for arm in ("flat", "flat_aa", "hier", "scatter_combine"):
            assert rows[arm]["replicas_equal_local"] is True, arm
    pp = result["ppermute"]
    assert pp["bytes"] == 32768 and pp["hlo"]["collective-permute"] == 2 and pp["hlo_ok"]
    assert pp["pairs"] == 32 and pp["cross_process_pairs"] == 0          # one CPU process: nothing crosses a host
    assert pp["p7_kill_threshold_us"] == 25.0 and isinstance(pp["p7_alive"], bool)
    v = result["verdict"]
    assert set(v["sizes"]) == {"4096", "32768"} and "wins_at_gate_sizes" in v
    assert set(v["sizes"]["32768"]["arms"]) == {"hier", "scatter_combine"}
    assert result["env"]["platform"] == "cpu"


def test_chain_is_numerically_the_same_sum(ib):
    """The chained programs of flat and hier compute the same values (f32 order only): the bench compares like
    with like."""
    mesh = gates.standalone_mesh((8, 4))
    x = ib.make_input(mesh, 1024)
    a = np.asarray(ib.build(mesh, "flat", 5)(x))
    b = np.asarray(ib.build(mesh, "hier", 5)(x))
    c = np.asarray(ib.build(mesh, "scatter_combine", 5)(x))
    assert np.isfinite(a).all() and np.abs(a).max() < 1e3
    np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(c, a, rtol=1e-5, atol=1e-5)


def _rows(flat, aa, hier, hier_ok=True):
    mk = lambda m, ok=True: {"median_us": m, "hlo_ok": ok, "replicas_equal_local": True}  # noqa: E731
    return {"flat": mk(flat), "flat_aa": mk(aa), "hier": mk(hier, hier_ok)}


def test_verdict_rule(ib):
    v = ib.verdict({32768: _rows(60.0, 61.0, 50.0),        # gain 10 >= 5 and >= 2 x 1: win
                    294912: _rows(60.0, 56.0, 54.0),       # gain 6 >= 5 but < 2 x 4: no
                    4096: _rows(60.0, 60.5, 56.0),         # gain 4 < 5: no
                    524288: _rows(80.0, 80.0, 60.0, hier_ok=False)})   # census broken (folded): never a win
    assert v["sizes"]["32768"]["arms"]["hier"]["wins"] is True
    assert v["sizes"]["294912"]["arms"]["hier"]["wins"] is False
    assert v["sizes"]["4096"]["arms"]["hier"]["wins"] is False
    assert v["sizes"]["524288"]["arms"]["hier"]["wins"] is False
    assert v["wins_at_gate_sizes"] == ["hier"]
    assert [w["bytes"] for w in v["winners"]] == [32768]


def test_census_counter_on_tpu_style_text(ib):
    txt = ("%all-reduce-start.1 = f32[8]{0} all-reduce-start(f32[8]{0} %p), channel_id=1\n"
           "%all-reduce-done.1 = f32[8]{0} all-reduce-done(f32[8]{0} %all-reduce-start.1)\n"
           "%ag = f32[32]{0} all-gather(f32[8]{0} %x), channel_id=2\n"
           "%cp = f32[8]{0} collective-permute-start(f32[8]{0} %y), channel_id=3\n")
    assert ib.hlo_census(txt) == {"all-reduce": 1, "all-gather": 1, "reduce-scatter": 0, "collective-permute": 1}


def test_spec_validation_and_preflight(ib):
    sp = ib.bench_spec({"arms": ["hier"]})
    assert sp["arms"] == ["flat", "hier"] and sp["chains"] == (10, 50)       # flat always measured first
    with pytest.raises(ValueError, match="unknown key"):
        ib.preflight({"gate": {"size": [1]}})
    with pytest.raises(ValueError, match="arm"):
        ib.bench_spec({"arms": ["ring"]})
    with pytest.raises(ValueError, match="chains"):
        ib.bench_spec({"chains": [50, 10]})
    ib.preflight({"gate": None})


def test_registered_as_weight_free_gate(tmp_path, ib):
    from ergo_tpu.runtime import worker
    mod = worker.load_gate("ici_bench")
    assert mod.NEEDS_WEIGHTS is False
    worker.gate_preflight(mod, {"gate": {"reps": 2}})
    with pytest.raises(worker.GateUnavailable):
        worker.gate_preflight(mod, {"gate": {"arms": ["nope"]}})
    run = {"run_id": "t-ici", "paths": {"root": str(tmp_path), "run_dir": str(tmp_path / "run")},
           "gate": {"sizes": [4096], "chains": [1, 2], "reps": 2, "warmup": 1, "arms": ["flat", "hier"],
                    "ppermute_bytes": 4096}}
    ctx = {"run": run, "rank": 0, "mesh": gates.standalone_mesh((8, 4)), "cfg": None}
    code = worker._run_gate("ici_bench", ctx, mod=mod)
    assert code == 0
    res = json.loads((tmp_path / "run" / "gate-ici_bench.rank0.json").read_text(encoding="utf-8"))
    assert res["status"] == "PASS" and list(res["sizes"]["4096"]) == ["flat", "hier"]
    assert res["ppermute"]["bytes"] == 4096
