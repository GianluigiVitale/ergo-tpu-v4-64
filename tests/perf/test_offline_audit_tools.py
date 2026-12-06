"""Audit 2026-12-03 items #2 / #6 offline tools: scripts/perf/xprof_collectives.py (C1/C2 split, wire = min over
all cores, wait = rest) and scripts/perf/load_breakdown.py (per-rank load stages, critical rank, lockstep)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "perf" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def xc():
    return _load("ergo_xprof_collectives_t", "xprof_collectives.py")


@pytest.fixture(scope="module")
def lb():
    return _load("ergo_load_breakdown_t", "load_breakdown.py")


STACK = "/x/ergo_tpu/model/layers.py:177:8\n/x/ergo_tpu/model/{}:10:4\n/x/ergo_tpu/model/forward.py:140:2"


def test_classify_by_source_stack_and_shape(xc):
    st = {"hlo_category": "all-reduce", "source": "/x/ergo_tpu/model/layers.py:177",
          "shape_with_layout": "f32[1,8192]{1,0:T(1,128)S(3)}"}
    assert xc.shape_of("psum.1", st) == "f32[1,8192]"
    assert xc.classify("psum.1", {**st, "source_stack": STACK.format("attention.py")}) == "C1"
    assert xc.classify("psum.2", {**st, "source_stack": STACK.format("moe.py")}) == "C2"
    assert xc.classify("psum.3", {**st, "source_stack": "/x/ergo_tpu/model/forward.py:47:11"}) == "embed"
    assert xc.classify("psum.7", {**st, "source_stack": STACK.format("dense.py")}) == "dense_ffn"
    # no stack: fall back on the shape (3-D f32 [b, K+1, H] is the MoE combine)
    assert xc.classify("psum.4", st, "f32[16,9,8192]") == "C2"
    assert xc.classify("psum.5", st, "f32[16,8192]") == "C1_or_embed"
    assert xc.classify("all-gather.6", {"source": "/x/ergo_tpu/runtime/sampler.py:85"}) == "sampler"
    assert xc.is_collective("psum.1", st) and not xc.is_collective("fusion.3", {"hlo_category": "loop fusion"})


def _ext(durs_by_core: dict[str, list[list[tuple[str, str, int]]]]):
    return {"cores": {c: {"windows_ps": [1_000_000_000] * len(ex),
                          "execs": [[[n, cls, None, d] for n, cls, d in rows] for rows in ex]}
                      for c, ex in durs_by_core.items()}}


def test_combine_wire_is_min_over_all_hosts(xc):
    # 2 hosts x 2 cores, 1 execution, 2 steps: C1 psum.1 twice, C2 psum.2 twice. Host h1 core 0 is the straggler of
    # C2 (shortest op); host 0 alone would see no wait at all on C2.
    us = 1_000_000  # ps
    h0 = _ext({"/device:TPU:0": [[("psum.1", "C1", 50 * us), ("psum.2", "C2", 300 * us)] * 2],
               "/device:TPU:1": [[("psum.1", "C1", 52 * us), ("psum.2", "C2", 300 * us)] * 2]})
    h1 = _ext({"/device:TPU:0": [[("psum.1", "C1", 50 * us), ("psum.2", "C2", 40 * us)] * 2],
               "/device:TPU:1": [[("psum.1", "C1", 50 * us), ("psum.2", "C2", 100 * us)] * 2]})
    r = xc.combine([h0, h1], steps=2, host_names=["w-0", "w-1"])
    c1, c2 = r["classes"]["C1"], r["classes"]["C2"]
    assert r["n_cores"] == 4 and r["incomplete_instances"] == 0
    assert c1["per_step"] == 1 and c2["per_step"] == 1
    assert c1["wire_ms_per_step"] == pytest.approx(0.050)
    assert c1["wait_ms_per_step"] == pytest.approx(0.0005)          # (0+2+0+0)/4 us
    assert c2["wire_ms_per_step"] == pytest.approx(0.040)
    assert c2["op_ms_per_step"] == pytest.approx((300 + 300 + 40 + 100) / 4 / 1000)
    assert c2["wait_ms_per_step"] == pytest.approx((260 + 260 + 0 + 60) / 4 / 1000)
    assert c2["straggler_host_counts"] == {"w-1": 2}
    # host 0 alone: wire would be 300 us and wait 0 (the audit's "8.98 ms wire / 0.07 ms wait" failure mode)
    r0 = xc.combine([h0], steps=2, host_names=["w-0"])
    assert r0["classes"]["C2"]["wait_ms_per_step"] == pytest.approx(0.0)
    assert r0["classes"]["C2"]["wire_ms_per_step"] == pytest.approx(0.300)


def test_combine_aligns_on_last_executions(xc):
    us = 1_000_000
    a = _ext({"/device:TPU:0": [[("psum.1", "C1", 999 * us)], [("psum.1", "C1", 10 * us)]]})   # extra warm exec
    b = _ext({"/device:TPU:0": [[("psum.1", "C1", 30 * us)]]})
    r = xc.combine([a, b], steps=1)
    assert r["executions_per_core"] == 1 and r["executions_seen"] == [1, 2]
    assert r["classes"]["C1"]["wire_ms_per_step"] == pytest.approx(0.010)


def _jsonl(path: Path, rank: int, rows: list[dict], wall: float):
    lines = [{"ts": 1.0, "event": "worker_start", "rank": rank, "run_id": "t"}]
    lines += [{"event": "load_group", "rank": rank, "run_id": "t", **r} for r in rows]
    lines.append({"event": "load_report", "rank": rank, "run_id": "t", "wall_s": wall, "knobs": {"verify": "standard"}})
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n", encoding="utf-8")


def test_load_breakdown_critical_rank_and_lockstep(lb, tmp_path):
    # rank 1 is read-bound (read_wait 9 s/group); ranks 0/2 wait the same time inside device_put (lockstep)
    for r in range(3):
        rows = []
        for g in range(4):
            slow = r == 1
            rows.append({"ts": 100.0 + 10 * g + 0.01 * r, "group": g, "bytes": 1_000_000_000,
                         "read_wait_s": 9.0 if slow else 0.2, "read_span_s": 9.5, "convert_s": 0.5,
                         "device_put_s": 0.5 if slow else 9.3, "repack_s": 0.0, "from_cache": False})
        _jsonl(tmp_path / f"rank{r}.jsonl", r, rows, wall=40.0)
    res = lb.summarize([lb.read_rank(p) for p in lb._inputs([str(tmp_path)])])
    assert res["critical_rank"] == 1
    assert res["intrinsic_device_put_s"] == pytest.approx(2.0)
    assert res["lockstep_device_wait_s"]["median_other_ranks"] == pytest.approx(35.2)
    assert res["group_ts_spread_s"]["max"] == pytest.approx(0.02)
    assert res["groups_where_rank_has_max_read_wait"] == {1: 4}
    assert res["per_rank"][0]["unaccounted_s"] == pytest.approx(40 - 0.8 - 2 - 37.2)
    assert lb.main([str(tmp_path), "--out", str(tmp_path / "o.json")]) == 0
    assert json.loads((tmp_path / "o.json").read_text())["critical_rank"] == 1


def test_combine_rejects_duplicate_host_labels(xc):
    us = 1_000_000
    a = _ext({"/device:TPU:0": [[("psum.2", "C2", 300 * us)]]})
    b = _ext({"/device:TPU:0": [[("psum.2", "C2", 40 * us)]]})
    with pytest.raises(ValueError, match="duplicate core"):
        xc.combine([a, b], steps=1, host_names=["b1.xplane", "b1.xplane"])
    with pytest.raises(ValueError, match="host names"):
        xc.combine([a, b], steps=1, host_names=["w-0"])


def test_main_disambiguates_same_stem_inputs(xc, tmp_path, capsys):
    # review repro: hostA/b1... and hostB/b1... both got label "b1.xplane.pb.coll-decode" -> host A was dropped,
    # "1 cores ... wait 0.000"; now both hosts count and C2 wait is (260 + 0) / 2 us
    us = 1_000_000
    paths = []
    for h, d in (("hostA", 300), ("hostB", 40)):
        f = tmp_path / h / "b1.xplane.pb.coll-decode.json"
        f.parent.mkdir()
        f.write_text(json.dumps(_ext({"/device:TPU:0": [[("psum.2", "C2", d * us)]]})), encoding="utf-8")
        paths.append(str(f))
    out = tmp_path / "o.json"
    assert xc.main(paths + ["--steps", "1", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["n_cores"] == 2
    assert r["classes"]["C2"]["wait_ms_per_step"] == pytest.approx(0.130)
    assert xc.main([paths[0], paths[0], "--steps", "1"]) == 2       # the same file twice: error, not 2x cores
    assert xc.host_labels([str(tmp_path / "rank3" / "x.json"), str(tmp_path / "rank4" / "x.json")]) == \
        ["rank3", "rank4"]


def test_load_breakdown_partial_log_single_rank(lb, tmp_path, capsys):
    # an aborted load: one rank, one load_group row, no load_report / phase=load -> no wall; must not crash
    row = {"ts": 5.0, "event": "load_group", "rank": 0, "run_id": "t", "group": 0, "bytes": 2_000_000_000,
           "read_wait_s": 3.0, "read_span_s": 3.5, "convert_s": 0.4, "device_put_s": 0.6, "repack_s": 0.0}
    (tmp_path / "rank0.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    res = lb.summarize([lb.read_rank(p) for p in lb._inputs([str(tmp_path)])])
    assert res["per_rank"][0]["wall_s"] is None and res["per_rank"][0]["unaccounted_s"] is None
    assert res["critical_read_GBps"] is None and res["aggregate_read_GBps"] is None
    assert res["lockstep_device_wait_s"]["median_other_ranks"] is None
    assert lb.main([str(tmp_path)]) == 0
    assert "critical rank 0" in capsys.readouterr().out


def test_load_breakdown_aggregate_rate(lb, tmp_path):
    for r in range(2):
        _jsonl(tmp_path / f"rank{r}.jsonl", r, [{"ts": 1.0, "group": 0, "bytes": 3_000_000_000, "read_wait_s": 1.0,
                                                  "read_span_s": 1.0, "convert_s": 0.0, "device_put_s": 0.0,
                                                  "repack_s": 0.0}], wall=10.0 + r)
    res = lb.summarize([lb.read_rank(p) for p in lb._inputs([str(tmp_path)])])
    assert res["aggregate_read_GBps"] == pytest.approx(6.0 / 11.0)
