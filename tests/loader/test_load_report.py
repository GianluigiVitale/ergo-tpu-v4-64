"""PLAN LD0: load knobs (prefetch_groups, reads_only, run.json model.load), per-group report rows + progress callback,
the worker's load kwargs / receipt summary, and scripts/tpu/load_check.py's gate entry point (CPU, 32 devices)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from ergo_tpu.loader import load as L
from ergo_tpu.loader.layout import build_layout
from ergo_tpu.loader.source import LocalFileSource
from tests.loader.conftest import make_cfg, make_mesh

REPO = Path(__file__).resolve().parents[2]


def _load_check():
    spec = importlib.util.spec_from_file_location("ergo_load_check_t", REPO / "scripts" / "tpu" / "load_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bits(tree) -> dict:
    return {jax.tree_util.keystr(p): np.asarray(v).view(np.uint8).tobytes()
            for p, v in jax.tree_util.tree_flatten_with_path(tree)[0]}


@pytest.fixture(scope="module")
def base(tiny_ckpt):
    d, _ = tiny_ckpt
    cfg, mesh = make_cfg((8, 4)), make_mesh((8, 4))
    rep, rows = {}, []
    w = L.load_weights(cfg, mesh, LocalFileSource(d), report=rep, progress=rows.append)
    return cfg, mesh, d, w, rep, rows


# ------------------------------------------------------------------------------------------------ knobs
def test_load_kwargs_conversions_and_fail_closed():
    assert L.load_kwargs(None) == {}
    kw = L.load_kwargs({"threads": 64, "max_inflight_gb": 16, "prefetch_groups": 3, "reads_only": True})
    assert kw == {"threads": 64, "max_inflight_bytes": 16 << 30, "prefetch_groups": 3, "reads_only": True}
    assert L.load_kwargs({"max_inflight_gb": 0.5}) == {"max_inflight_bytes": 1 << 29}
    for bad in ({"thread": 8}, {"threads": 0}, {"threads": -1}, {"threads": "8"}, {"reads_only": 1},
                {"threads": True}, {"max_inflight_gb": 1, "max_inflight_bytes": 1 << 30}):
        with pytest.raises(L.LoadError):
            L.load_kwargs(bad)


def test_cli_and_loader_knob_lists_agree():
    from ergo_tpu import cli
    assert cli.LOAD_KNOBS == L.LOAD_KNOBS


def test_load_call_kwargs_from_run_model(tmp_path):
    kw = L.load_call_kwargs({"verify": None, "shm_cache": None}, tmp_path, 3)
    assert kw == {"verify": "standard", "shm_cache": None, "manifest_dir": tmp_path, "rank": 3}
    m = {"verify": "full", "shm_cache": "/dev/shm/ergo/cache", "shm_cache_reserve_gb": 20,
         "golden_manifest": "/g/load_manifest.rank{rank}.json", "load": {"threads": 64, "max_inflight_gb": 2}}
    kw = L.load_call_kwargs(m, tmp_path, 5)
    assert kw["verify"] == "full" and kw["shm_cache"] == Path("/dev/shm/ergo/cache")
    assert kw["shm_reserve_bytes"] == 20 * 10**9 and kw["golden_manifest"] == Path("/g/load_manifest.rank5.json")
    assert kw["threads"] == 64 and kw["max_inflight_bytes"] == 2 << 30 and kw["rank"] == 5
    with pytest.raises(L.LoadError):
        L.load_call_kwargs({"load": {"treads": 4}}, tmp_path, 0)
    with pytest.raises(L.LoadError):                    # the worker's own load must produce weights
        L.load_call_kwargs({"load": {"reads_only": True}}, tmp_path, 0)
    assert L.load_call_kwargs({"load": {"reads_only": True}}, tmp_path, 0, allow_reads_only=True)["reads_only"]


# ------------------------------------------------------------------------------------------------ report
def test_report_has_per_group_rows_and_knobs(base):
    cfg, _, _, _, rep, rows = base
    groups = list(build_layout(cfg).groups)
    assert [r["group"] for r in rep["groups"]] == groups
    assert rows == rep["groups"]                                       # progress == report rows
    assert sum(r["bytes"] for r in rep["groups"]) == rep["read_bytes"] > 0
    for r in rep["groups"]:
        assert set(r) == {"group", "bytes", "read_wait_s", "read_span_s", "from_cache", "convert_s",
                          "device_put_s", "repack_s"}
        assert min(r["read_wait_s"], r["read_span_s"], r["convert_s"], r["device_put_s"], r["repack_s"]) >= 0
    assert rep["knobs"] == {"threads": 32, "max_inflight_bytes": 8 << 30, "prefetch_groups": 2,
                            "reads_only": False, "verify": "standard", "read_procs": 0, "local_checks": False,
                            "check_window": 1, "host_threads": 0}
    assert rep["read_wait_s"] == pytest.approx(sum(r["read_wait_s"] for r in rep["groups"]))
    assert rep["repack_s"] == pytest.approx(sum(r["repack_s"] for r in rep["groups"]))
    assert rep["slowest_read_wait_group"]["group"] in groups and rep["groups_from_cache"] == 0
    assert rep["label"] == "M"


@pytest.mark.parametrize("pf", [1, 3, 50])
def test_prefetch_groups_same_weights(base, pf):
    cfg, mesh, d, w0, rep0, _ = base
    rep = {}
    w = L.load_weights(cfg, mesh, LocalFileSource(d), prefetch_groups=pf, threads=4, report=rep)
    assert _bits(w) == _bits(w0)
    assert rep["knobs"]["prefetch_groups"] == pf and rep["read_bytes"] == rep0["read_bytes"]


def test_prefetch_depth_bounds_groups_in_flight(base, monkeypatch):
    """prefetch_groups=k: at most k groups started and not yet consumed (k=1: strictly serial)."""
    cfg, mesh, d, _, _, _ = base
    for k in (1, 2, 3):
        started, consumed, peak = [], [], [0]
        orig_init, orig_res = L._GroupRead.__init__, L._GroupRead.result

        def init(self, *a, **kw):
            orig_init(self, *a, **kw)
            started.append(self.group)
            peak[0] = max(peak[0], len(started) - len(consumed))

        def res(self):
            out = orig_res(self)
            consumed.append(self.group)
            return out
        monkeypatch.setattr(L._GroupRead, "__init__", init)
        monkeypatch.setattr(L._GroupRead, "result", res)
        L.load_weights(make_cfg((8, 4), num_layers_override=3), mesh, LocalFileSource(d), prefetch_groups=k)
        monkeypatch.undo()
        assert peak[0] == k, (k, peak[0])
        assert started == consumed


def test_reads_only_returns_none_and_skips_device_work(base, tmp_path):
    cfg, mesh, d, _, rep0, _ = base
    rep, rows = {}, []
    out = L.load_weights(cfg, mesh, LocalFileSource(d), reads_only=True, report=rep, progress=rows.append,
                         manifest_dir=tmp_path, shm_cache=tmp_path / "cache")
    assert out is None
    assert rep["read_bytes"] == rep0["read_bytes"] and rep["knobs"]["reads_only"] is True
    assert rep["convert_s"] == rep["device_put_s"] == rep["repack_s"] == 0 and rep["device_checks"] == 0
    assert rep["shm_cache"] is None and rep["manifest_blocks"] == 0
    assert not list(tmp_path.iterdir())                       # no manifest, no cache dir
    assert len(rows) == len(rep["groups"]) and all(r["convert_s"] == 0 for r in rows)


def test_report_summary_for_receipt(base):
    rep = base[4]
    s = L.load_report_summary(rep, hbm={"bytes_limit": 10, "bytes_in_use": 4})
    assert s["hbm_after_load"] == {"bytes_limit": 10, "bytes_in_use": 4} and s["label"] == "M"
    for k in ("wall_s", "gb_per_s", "read_s", "read_wait_s", "convert_s", "device_put_s", "repack_s", "knobs",
              "groups", "read_bytes"):
        assert k in s, k
    assert "plan" not in s and "chips" not in s                # receipt stays small
    assert s["wall_s"] == round(rep["wall_s"], 4)
    json.dumps(s)


# ------------------------------------------------------------------------------------------------ load_check gate
def test_load_check_parse_mesh_and_sweep_validation():
    lc = _load_check()
    assert lc.parse_mesh("4x8") == (4, 8) and lc.parse_mesh("8,4") == (8, 4) and lc.parse_mesh("32X1") == (32, 1)
    assert lc.NEEDS_WEIGHTS is False and callable(lc.run_gate)
    m = lc.sweep_model({"threads": 8, "verify": "full"}, {"verify": "standard", "load": {"max_inflight_gb": 4}})
    assert m["verify"] == "full" and m["load"] == {"max_inflight_gb": 4, "threads": 8}
    m = lc.sweep_model({"max_inflight_bytes": 1 << 30}, {"load": {"max_inflight_gb": 4}})
    assert m["load"] == {"max_inflight_bytes": 1 << 30}
    for bad in ({"thread": 1}, {"verify": "fast"}, {"threads": 0}, "x"):
        with pytest.raises((ValueError, L.LoadError)):
            lc.sweep_model(bad, {})
    lc.preflight({"model": {}, "gate": {"sweep": [{"reads_only": True}, {}]}})
    lc.preflight({"model": {}})                                   # no gate spec: one config
    for g in ({"sweep": []}, {"sweep": {"threads": 1}}, {"sweep": [{"nope": 1}]}):
        with pytest.raises((ValueError, L.LoadError)):
            lc.preflight({"model": {}, "gate": g})


def test_worker_gate_preflight_rejects_bad_sweep():
    from ergo_tpu.runtime import worker
    mod = worker.load_gate("load_check")
    assert getattr(mod, "NEEDS_WEIGHTS", True) is False
    with pytest.raises(worker.GateUnavailable):
        worker.gate_preflight(mod, {"model": {}, "gate": {"sweep": [{"bogus": 1}]}})


class _Receipt:
    def __init__(self):
        self.data, self.writes = {}, 0

    def set(self, k, v):
        self.data[k] = v

    def write(self):
        self.writes += 1


def test_load_check_run_gate_sweep(tiny_ckpt, tmp_path):
    lc = _load_check()
    d, _ = tiny_ckpt
    cfg, mesh = make_cfg((8, 4), num_layers_override=2), make_mesh((8, 4))
    run = {"run_id": "t", "paths": {"root": str(tmp_path), "run_dir": str(tmp_path / "run")},
           "model": {"verify": "standard", "load": {"threads": 8}},
           "gate": {"sweep": [{"reads_only": True}, {"prefetch_groups": 1, "verify": "full"}]}}
    rec = _Receipt()
    res = lc.run_gate({"cfg": cfg, "mesh": mesh, "source": LocalFileSource(d), "rank": 0, "run": run,
                       "receipt": rec, "num_processes": 1})
    assert res["status"] == "PASS" and res["ok"] is True and res["n_configs"] == 2
    rows = rec.data["load_sweep"]
    assert rec.writes == 1 and [r["config"] for r in rows] == [0, 1]
    assert rows[0]["knobs"]["reads_only"] is True and rows[0]["knobs"]["threads"] == 8
    assert rows[1]["knobs"] == {"threads": 8, "max_inflight_bytes": 8 << 30, "prefetch_groups": 1,
                                "reads_only": False, "verify": "full", "read_procs": 0, "local_checks": False,
                                "check_window": 1, "host_threads": 0}
    assert rows[0]["read_bytes"] == rows[1]["read_bytes"] > 0 and rows[1]["device_checks"] > 0
    for i in (0, 1):
        full = json.loads((tmp_path / "run" / f"load_report.rank0.{i}.json").read_text(encoding="utf-8"))
        assert full["config"] == i and len(full["groups"]) == len(list(build_layout(cfg).groups))
    from ergo_tpu.runtime.worker import gate_exit_code
    assert gate_exit_code(res) == 0


def test_load_check_whole_sweep_validated_before_the_first_load(tiny_ckpt, tmp_path):
    """audit #6 review: a typo or a bad knob combination in a LATE entry fails before ANY read (JAX-free check_sweep
    for the CLI / worker preflight, and run_sweep validates every entry before config 0 starts)."""
    lc = _load_check()
    d, _ = tiny_ckpt
    for bad in ({"readprocs": 3}, {"read_procs": 16, "threads": 8}, {"check_window": 2}, {"host_threads": 65},
                {"verify": "fast"}):
        with pytest.raises(ValueError, match=r"gate.sweep\[1\]"):
            lc.check_sweep({"model": {}, "gate": {"sweep": [{"reads_only": True}, bad]}})
    with pytest.raises(ValueError, match="threads >= read_procs"):        # merged with run.json model.load
        lc.check_sweep({"model": {"load": {"threads": 4}}, "gate": {"sweep": [{"read_procs": 8}]}})
    lc.check_sweep({"model": {"load": {"threads": 32}}, "gate": {"sweep": [{"read_procs": 16}]}})

    class NoRead(LocalFileSource):
        def read(self, *a):
            raise AssertionError("config 0 read before the late entry was validated")
    for bad in ({"readprocs": 3}, {"read_procs": 16, "threads": 8}):
        with pytest.raises((ValueError, L.LoadError)):
            lc.run_sweep(make_cfg((8, 4), num_layers_override=1), make_mesh((8, 4)), NoRead(d), [{}, bad],
                         model={}, out_dir=tmp_path, rank=0)


def test_load_check_rows_carry_in_load_hbm(tiny_ckpt, tmp_path):
    lc = _load_check()
    d, _ = tiny_ckpt
    rows = lc.run_sweep(make_cfg((8, 4), num_layers_override=1), make_mesh((8, 4)), LocalFileSource(d),
                        [{"reads_only": True}, {}], model={}, out_dir=tmp_path, rank=0)
    assert all(isinstance(r["hbm_in_load_max_bytes"], int) for r in rows)   # 0 on CPU (no memory stats)
