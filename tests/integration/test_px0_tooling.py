"""PLAN PX0 / S0 measurement tooling on CPU: scripts/tpu/decode_bench.py (b arms, R prefix-lane arms, A-vs-A variants,
profile + xprof_manifest.json), scripts/tpu/spec_verify_cost.py (S0 prefix_lanes + route taps), the xprof breakdown
parser (a real CPU trace and a synthetic TPU XSpace) and scripts/spec_cost_model.py. TINY at (8,4) on 32 CPU devices
through the production programs exactly as the worker calls run_gate(ctx). CPU numbers are not TPU evidence: the
timing thresholds are relaxed here, the counting / sealing / control flow is what is tested."""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
LOOSE = {"max_aa_spread": 1e9, "max_rel_iqr": None, "max_loadavg": 1e9}


def _script(rel: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _xb():
    return _script("scripts/perf/xprof_breakdown.py", "px0_xprof_breakdown")


def _cm():
    return _script("scripts/spec_cost_model.py", "px0_spec_cost_model")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from ergo_tpu.config import Config
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.reference.naive import default_special_ids
    from ergo_tpu.runtime.engine import Executor
    from ergo_tpu.runtime.programs import build_programs
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh
    cfg_d = dict(TINY, num_hidden_layers=4)
    ckpt = make_checkpoint(tmp_path_factory.mktemp("px0_ckpt"), cfg_d, seed=0, profile="stable")
    # production side of the variant tests = the unfused epilogue (default ON since 2026-12-03; the FUSED variant
    # below must differ from production)
    cfg = Config.load(cfg_d, **dict(TINY_RUNTIME, kernels=kernels("xla"), mxfp8_fused_epilogue=False))
    assert cfg.runtime.mesh_shape == (8, 4) and cfg.chips == 32
    mesh = fake_mesh(cfg)
    src = LocalFileSource(ckpt)
    w = load_weights(cfg, mesh, src)
    special = np.zeros(cfg.model.vocab_size, bool)
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    ex = Executor(cfg, mesh, progs, w)
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1, receipt=None,
                source=src, tokenizer=None, mask=special, channel=None, cfg_d=cfg_d)


def _ctx(tiny, tmp_path, gate, run_id):
    run = {"run_id": run_id, "model": {"config": tiny["cfg_d"]}, "gate": gate,
           "paths": {"run_dir": str(tmp_path / run_id)},
           "artifacts": {"upload": "gs://YOUR_BUCKET/ergo-tpu/runs"}}
    return dict({k: v for k, v in tiny.items() if k != "cfg_d"}, run=run)


# ------------------------------------------------------------------------------------------------ registration / spec
def test_gates_registered_and_startup_programs():
    from ergo_tpu.config import Config
    from ergo_tpu.runtime.worker import load_gate
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    cfg = Config.load(dict(TINY), **TINY_RUNTIME)
    for name in ("decode_bench", "spec_verify_cost"):
        mod = load_gate(name)
        assert callable(mod.run_gate) and mod.NEEDS_WEIGHTS is True
    keys = load_gate("decode_bench").startup_programs(cfg, {"b_list": [1, 4], "R": [2, 3], "n_pair": [2, 6]})
    assert ["decode", 1] in keys and ["decode", 3] in keys and any(k[0] == "prefill" for k in keys)
    keys = load_gate("spec_verify_cost").startup_programs(cfg, {"buckets": [1, 2, 4], "n_steps": [2, 4]})
    assert {tuple(k) for k in keys if k[0] == "decode"} == {("decode", 1), ("decode", 2), ("decode", 4)}
    # the PLAN W4 bundle spec (ladder_b1 keys) resolves for both MEAS steps
    from ergo_tpu.runtime.worker import load_gate as lg
    lad = lg("ladder")
    steps, req = lad.check_spec({"steps": ["prefill_parity", "decode_bench", "spec_verify_cost"],
                                 "requires": {"decode_bench": "prefill_parity", "spec_verify_cost": "prefill_parity"}})
    assert req["spec_verify_cost"] == "prefill_parity"


def test_variant_overrides_are_layout_neutral_only():
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    db = _script("scripts/tpu/decode_bench.py", "ergo_gate_decode_bench")
    cfg = Config.load(dict(TINY), **TINY_RUNTIME)
    assert db.apply_variant(cfg, {}) is cfg
    v = db.apply_variant(cfg, {"moe_decode_scatter_min_lanes": 4, "kernels": {"attn_decode_block_kv": 64}})
    assert v.runtime.moe_decode_scatter_min_lanes == 4 and v.runtime.kernels.attn_decode_block_kv == 64
    assert db.apply_variant(cfg, {"moe_tn": 256}).runtime.kernels.moe_tn == 256      # bare kernel field
    with pytest.raises(ValueError, match="layout"):
        db.apply_variant(cfg, {"batch_lanes": 8})
    with pytest.raises(ValueError, match="layout"):
        db.apply_variant(cfg, {"kernels": {"mxfp4_pack_tk": 1024}})
    with pytest.raises(ValueError, match="unknown"):
        db.apply_variant(cfg, {"no_such_knob": 1})
    f = db.fit_line([4, 8, 16, 4, 8, 16], [5.0, 9.0, 17.0, 5.0, 9.0, 17.0])
    assert abs(f["slope"] - 1.0) < 1e-9 and abs(f["intercept"] - 1.0) < 1e-9 and abs(f["r2"] - 1.0) < 1e-12
    with pytest.raises(ValueError):
        db.resolve_spec({"n_pair": [4]})


# ------------------------------------------------------------------------------------------------ decode_bench
@pytest.mark.slow
def test_decode_bench_tiny_8x4_profile_and_breakdown(tiny, tmp_path):
    from ergo_tpu.runtime.worker import load_gate
    gate = dict(LOOSE, b_list=[1, 4], R=[2, 3], n_pair=[2, 6], reps=3, warmups=1, variants=[{}, {}],
                profile=True, profile_calls=2, profile_arms=None, profile_min_free_bytes=0, bench_prompt_len=24)
    res = load_gate("decode_bench").run_gate(_ctx(tiny, tmp_path, gate, "px0-db"))
    assert res["status"] == "PASS", (res["status"], res.get("invalid_reasons"), res.get("fail_reasons"))
    assert res["n_compared"] == res["n_expected"] == 4 * 2 * 3
    assert res["health"] and res["contract_sha"] and res["prompts"]["source"] == "random"
    assert res["kind"] == "measurement" and res["status"] == "PASS"     # never satisfies a ladder `requires`
    assert Path(res["xprof_manifest"]).name == "xprof_manifest-decode_bench.json"
    assert res["hbm_after"].get("error") is None
    names = [r["arm"] for r in res["table"]]
    assert names == ["b1/v0", "b1/v1", "b4/v0", "b4/v1", "R2/v0", "R2/v1", "R3/v0", "R3/v1"]
    for g in res["groups"]:
        for a in g["arms"]:
            assert len(a["samples"]) == 3 and a["stats"]["slope_ms_median"] is not None
            assert all(set(s["t_ms"]) == {"2", "6"} for s in a["samples"])
    r3 = next(g for g in res["groups"] if g["name"] == "R3")
    assert r3["lane_prompt_lens"] == [22, 23, 24] and r3["n0"] == 21
    assert {x["method"] for x in res["aa"]} == {"identical variants"} and len(res["aa"]) == 4
    # profile: one trace per arm of variant 0, exact object paths, manifest next to the run files
    man_path = Path(res["xprof_manifest"])
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert [t["arm"] for t in man["traces"]] == ["b1/v0", "b4/v0", "R2/v0", "R3/v0"]
    for t in man["traces"]:
        assert t["steps"] == 12 and t["tokens"] == 12 * t["lanes"] and t["counts_ok"]
        pb = [f for f in t["files"] if f["rel_path"].endswith(".xplane.pb")]
        assert pb and pb[0]["object"].startswith("gs://YOUR_BUCKET/ergo-tpu/runs/px0-db/rank0/xprof/")
        assert (man_path.parent / pb[0]["rel_path"]).is_file()
    # P0c parser on the CPU traces of this run
    xb = _xb()
    out = tmp_path / "p0c.json"
    rc = xb.main([str(man_path), "--out", str(out)])
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0, rep
    by = {e["arm"]: e for e in rep["entries"]}
    e = by["rank0/b4/v0"]
    assert e["backend"] == "cpu" and e["n_cores"] == 32 and e["executions_per_core"] == 2
    assert e["steps_per_execution"] == 6 and e["lanes"] == 4
    assert set(e["per_step_ms"]) == set(xb.CATEGORIES) and e["sum_per_step_ms"] > 0
    assert e["per_step_ms"]["all-reduce"] > 0 and e["collectives"]["per_step"] > 0
    assert abs(e["sum_per_step_ms"] - e["module_ms_per_step"]) < 1e-6 + 0.05 * e["module_ms_per_step"]
    assert e["slope_ms"] is not None and e["coverage"] is not None
    cp = []
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        xb.main([str(man_path), "--print-cp"])
    cp = buf.getvalue().split("\n")
    assert any(x.startswith("gcloud storage cp gs://YOUR_BUCKET/ergo-tpu/runs/px0-db/rank0/xprof/") for x in cp)


@pytest.mark.slow
def test_decode_bench_profiles_a_named_non_default_variant(tiny, tmp_path):
    """profile_arms may name a variant arm (track bundle-cfg: "b6/v0" + "b6/v2"; TINY has 4 lanes -> b3): that arm is
    traced with ITS variant's programs into xprof/b3_v2/; a name matching no arm is refused at preflight and, if it
    reaches the run, is a fail reason (a typo must not silently trace nothing)."""
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    var = {"moe_decode_scatter_min_lanes": 2}
    gate = dict(LOOSE, b_list=[3], R=[], n_pair=[2, 4], reps=2, warmups=1, variants=[{}, {}, var],
                profile=True, profile_calls=1, profile_arms=["b3/v0", "b3/v2"], profile_min_free_bytes=0,
                bench_prompt_len=20)
    res = db.run_gate(_ctx(tiny, tmp_path, gate, "px0-pv"))
    assert res["status"] == "PASS", (res.get("invalid_reasons"), res.get("fail_reasons"))
    man = json.loads(Path(res["xprof_manifest"]).read_text(encoding="utf-8"))
    assert [(t["arm"], t["variant"]) for t in man["traces"]] == [("b3/v0", 0), ("b3/v2", 2)] and not man["skipped"]
    for t in man["traces"]:
        assert t["counts_ok"] and t["steps"] == 4 and t["lanes"] == 3
        assert all(f["rel_path"].startswith(f"xprof/{t['arm'].replace('/', '_')}/") for f in t["files"])
    rt = tiny["cfg"].runtime
    with pytest.raises(ValueError, match="profile_arms"):
        db.check_static(rt, gate, db.resolve_spec(dict(gate, profile_arms=["b6/v2"])))
    db.check_static(rt, gate, db.resolve_spec(dict(gate, profile=False, profile_arms=["b6/v2"])))   # profile off


@pytest.mark.slow
def test_decode_bench_counts_fail_closed_and_real_variant(tiny, tmp_path):
    """A layout-neutral variant with a different program (scatter combine) runs in-process on the same weights; the
    A-vs-A fallback (even vs odd reps) is recorded; an impossible threshold FAILS (never PASS)."""
    from ergo_tpu.runtime.worker import load_gate
    gate = dict(LOOSE, b_list=[4], R=[], n_pair=[2, 4], reps=2, warmups=1,
                variants=[{}, {"moe_decode_scatter_min_lanes": 4}], bench_prompt_len=20, max_rel_iqr=-1.0)
    res = load_gate("decode_bench").run_gate(_ctx(tiny, tmp_path, gate, "px0-var"))
    assert res["n_compared"] == res["n_expected"] == 2 * 2
    assert res["status"] == "FAIL" and any("rel IQR" in r for r in res["fail_reasons"])
    assert {x["method"] for x in res["aa"]} == {"even vs odd reps"}
    with pytest.raises(ValueError, match="decode_steps_per_call"):
        load_gate("decode_bench").run_gate(_ctx(tiny, tmp_path, dict(gate, n_pair=[2, 64]), "px0-bad"))


# ------------------------------------------------------------------------------------------------ S0
@pytest.mark.slow
def test_spec_verify_cost_tiny_8x4_and_cost_model(tiny, tmp_path):
    from ergo_tpu.runtime.worker import load_gate
    gate = dict(LOOSE, buckets=[1, 2, 4], n_steps=[2, 4, 6], reps=2, warmups=1, n_prompts=2, verify_prompt_len=24,
                min_r2=None)
    res = load_gate("spec_verify_cost").run_gate(_ctx(tiny, tmp_path, gate, "px0-s0"))
    assert res["status"] == "PASS", (res["status"], res.get("invalid_reasons"), res.get("fail_reasons"))
    assert res["kind"] == "measurement"
    from ergo_tpu.runtime import gates as G
    assert list(G._ROUTE_TAPS) == [max(tiny["cfg"].runtime.prefill_chunks)]     # the shared taps program (M5)
    assert res["n_compared"] == res["n_expected"] == 2 * 3 * 2
    assert len(res["aa"]) == 6 and all(x["method"].startswith("R=1") for x in res["aa"])
    vc = res["verify_cost"]
    assert vc["T_step_ms"] > 0 and set(vc["T"]) == {"1", "2", "4"}
    assert all(len(v["per_prompt"]) == 2 for v in vc["T"].values())
    g = next(x for x in res["groups"] if x["name"] == "p0/R4")
    assert g["n0"] == 20 and len(g["lane_prompt_lens"]) == 4
    rt = res["routes"]
    assert rt["experts"] == 32 and rt["mesh_rows"] == 8
    D4 = rt["D"]["4"]
    assert set(D4["per_layer"]) == {"1", "2", "3"}          # the MoE layers of the 4-layer TINY
    m = D4["mean_over_layers"]
    K = tiny["cfg"].model.num_experts_per_tok
    assert K <= m["distinct"]["mean"] <= 4 * K and 1 <= m["row_distinct"]["mean"] <= 4
    assert rt["D"]["1"]["mean_over_layers"]["distinct"]["mean"] == K
    out = _cm().run(res)
    assert out["source"] == "spec_verify_cost" and out["model"]["best_K"] is not None
    assert out["T_ms"]["1"] == vc["T"]["1"]["T_R_ms_mean"]


def test_window_stats_against_brute_force():
    svc = _script("scripts/tpu/spec_verify_cost.py", "px0_spec_verify_cost")
    rng = np.random.default_rng(0)
    E, me, K, n = 32, 8, 4, 40
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(n)])
    for R in (1, 3, 5):
        st = svc.window_stats(idx, R, E, me)
        d, rd, rr = [], [], []
        for s in range(n - R + 1):
            w = idx[s:s + R].reshape(-1)
            d.append(len(set(w.tolist())))
            rows = w // (E // me)
            rd.append(max(len({e for e in set(w.tolist()) if e // (E // me) == r}) for r in range(me)))
            rr.append(int(np.bincount(rows, minlength=me).max()))
        assert st["windows"] == n - R + 1
        assert abs(st["distinct"]["mean"] - np.mean(d)) < 1e-9
        assert abs(st["row_distinct"]["mean"] - np.mean(rd)) < 1e-9
        assert abs(st["row_routes_max"]["p95"] - np.percentile(rr, 95)) < 1e-9


def test_cost_model_formula_and_dp7_flags():
    cm = _cm()
    assert abs(cm.accept_len(4, 0.72) - (1 - 0.72 ** 5) / 0.28) < 1e-12 and cm.accept_len(3, 1.0) == 4
    res = {"status": "PASS", "verify_cost": {"T_step_ms": 20.0, "T": {
        "1": {"T_R_ms_mean": 20.0, "per_prompt": [{"prompt": 0, "n0": 50, "ratio": 1.0}]},
        "4": {"T_R_ms_mean": 28.0, "per_prompt": [{"prompt": 0, "n0": 50, "ratio": 1.4}]},
        "5": {"T_R_ms_mean": 30.0, "per_prompt": [{"prompt": 0, "n0": 50, "ratio": 1.5}]},
        "8": {"T_R_ms_mean": 36.0, "per_prompt": [{"prompt": 0, "n0": 50, "ratio": 1.8}]}}},
        "routes": {"D": {"5": {"mean_over_layers": {"row_distinct": {"mean": 4.2, "p95": 6}}}}}}
    out = cm.run(res, alpha=0.72, t_draft=1.8)
    rows = {r["K"]: r for r in out["model"]["rows"]}
    assert rows[4]["T_R_label"] == "M" and rows[5]["T_R_label"] == "E-interp" and rows[8]["T_R_label"] == "E-extrap"
    assert abs(rows[4]["tok_s"] - 1000 * cm.accept_len(4, 0.72) / (30.0 + 1.8)) < 1e-9
    assert abs(rows[4]["speedup"] - cm.accept_len(4, 0.72) * 20 / 31.8) < 1e-12
    assert out["model"]["best_K"] == max(rows.values(), key=lambda r: r["tok_s"])["K"]
    flags = " ".join(out["dp7"]["flags"])
    assert "initial K = 4" in flags and "try K 5-7" in flags and out["dp7"]["T5_over_T1"] == 1.5
    assert "| K | R |" in cm.markdown(out)


# ------------------------------------------------------------------------------------------------ parser (TPU shape)
def _vint(x: int) -> bytes:
    x &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        out.append(b | (0x80 if x else 0))
        if not x:
            return bytes(out)


def _f(num: int, val) -> bytes:
    if isinstance(val, int):
        return _vint(num << 3) + _vint(val)
    if isinstance(val, str):
        val = val.encode()
    return _vint(num << 3 | 2) + _vint(len(val)) + val


def _tpu_plane(name: str, ar_ns: int) -> bytes:
    """XLA Modules: one decode execution [0, 1000) ns; XLA Ops: while [0, 950) containing fusion, all-reduce (core
    dependent duration), the MXFP4 kernel, a KV copy, the attention kernel; 50 ns idle at the end."""
    md = {1: ("jit__decode_body", {}), 2: ("while.1", {"hlo_category": "while"}),
          3: ("fusion.7", {"hlo_category": "loop fusion"}), 4: ("all-reduce.3", {"hlo_category": "all-reduce"}),
          5: ("mxfp4_group_m8_k512_n128_tk512_tn128_g4_ek", {"hlo_category": "custom-call"}),
          6: ("dynamic-update-slice.2", {"hlo_category": "data formatting"}),
          7: ("custom-call.9", {"hlo_category": "custom-call", "source": "ergo_tpu/kernels/attention/decode.py:143"}),
          8: ("all-gather.1", {"hlo_category": "all-gather"})}
    stat_names = {1: "hlo_category", 2: "source"}
    plane = _f(2, name)
    for sid, sn in stat_names.items():
        plane += _f(5, _f(1, sid) + _f(2, _f(1, sid) + _f(2, sn)))
    for mid, (nm, st) in md.items():
        stats = b"".join(_f(5, _f(1, {v: k for k, v in stat_names.items()}[k]) + _f(5, v)) for k, v in st.items())
        plane += _f(4, _f(1, mid) + _f(2, _f(1, mid) + _f(2, nm) + stats))

    def ev(mid, off_ns, dur_ns):
        return _f(4, _f(1, mid) + _f(2, off_ns * 1000) + _f(3, dur_ns * 1000))
    mods = _f(2, "XLA Modules") + _f(3, 0) + ev(1, 0, 1000)
    ops = _f(2, "XLA Ops") + _f(3, 0) + ev(2, 0, 950) + ev(3, 10, 90) + ev(4, 100, ar_ns) + ev(5, 300, 200) \
        + ev(6, 500, 50) + ev(7, 550, 100) + ev(8, 650, 50) + ev(3, 700, 250)
    plane += _f(3, mods) + _f(3, ops)
    return plane


def test_parser_tpu_shaped_xspace(tmp_path):
    xb = _xb()
    space = _f(1, _f(2, "/host:CPU")) + _f(1, _tpu_plane("/device:TPU:0", 200)) \
        + _f(1, _tpu_plane("/device:TPU:1", 120)) + _f(4, "w0")
    p = tmp_path / "w0.xplane.pb"
    p.write_bytes(space)
    r = xb.breakdown([p], module_re="decode", steps=2, lanes=1, slope_ms=0.0005)
    assert r["backend"] == "tpu" and r["n_cores"] == 2 and r["executions_per_core"] == 1
    c0 = r["slowest_core"]
    assert c0["core"] == "/device:TPU:0"
    ms = 1e-6 / 2                                  # ns -> ms per step (2 steps per execution)
    want = {"glue": 340, "all-reduce": 200, "MXFP4": 200, "copy": 50, "attention": 100, "all-gather": 50,
            "control": 950 - 340 - 200 - 200 - 50 - 100 - 50, "gap": 50}
    for k, v in want.items():
        assert abs(c0["per_step_ms"][k] - v * ms) < 1e-12, (k, c0["per_step_ms"][k], v * ms)
    # wire = the fastest core's all-reduce (120 ns), wait = 80 ns on core 0, 0 on core 1 (mean 40)
    assert abs(r["collectives"]["wait_ms_per_step"] - 40 * ms) < 1e-12
    assert r["collectives"]["per_step"] == 1.0                     # 2 collectives / 2 steps
    assert abs(sum(r["per_step_ms"].values()) - 1000 * ms) < 1e-12
    assert r["coverage_ok"] is True
    assert xb.categorize("all-reduce-start.3") == "all-reduce" and xb.categorize("copy.4") == "copy"
    assert xb.categorize("fusion.1", "loop fusion", "ergo_tpu/kernels/mxfp4/kernel.py:171") == "MXFP4"
    # negative int64 / double stat decoding
    st = _f(1, 9) + _f(4, -5)
    assert xb._stat(st, {9: "x"}) == ("x", -5)
    st = _f(1, 9) + _vint(2 << 3 | 1) + struct.pack("<d", 2.5)
    assert xb._stat(st, {9: "y"}) == ("y", 2.5)


# ------------------------------------------------------------------------------------------------ day-1 fixes
@pytest.mark.slow
def test_decode_bench_noop_variant_guard_and_hier_is_real(tiny):
    """DR#22 guard: a variant whose lowered decode equals production at every bucket it runs is a no-op (here the
    scatter combine at b=1 < moe_decode_scatter_min_lanes); chip_psum_impl "hier" (now wired into the 6 model call
    sites) changes the lowered decode, so it is NOT a no-op."""
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    variants = [{}, {"moe_decode_scatter_min_lanes": 4}, {"chip_psum_impl": "hier"}]
    sp = db.resolve_spec({"variants": variants})
    vprogs = db.variant_programs(tiny, sp["variants"])
    fails = db.variant_noops(tiny, sp, vprogs, {1: [1], 2: [1]})
    assert len(fails) == 1 and fails[0].startswith("variant 1") and "no-op" in fails[0]
    # the hier decode really lowers to more all-reduces (FEATURE then EXPERT per psum_chip)
    base = db._lowered_decode_text(tiny, tiny["cfg"], tiny["programs"], 1)
    hier = db._lowered_decode_text(tiny, vprogs[2][0], vprogs[2][1], 1)
    assert hier.count("all_reduce") > base.count("all_reduce")


def test_decode_bench_static_checks_refuse_noop_and_bad_specs():
    from ergo_tpu.config import RuntimeConfig
    from ergo_tpu.runtime.worker import load_gate
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    db = load_gate("decode_bench")
    rt = RuntimeConfig.from_json(dict(TINY_RUNTIME))
    with pytest.raises(ValueError, match="no-op"):
        db.check_variants_static(rt, [{}, {"chip_psum_impl": "flat"}], 4)
    assert db.check_variants_static(rt, [{}, {"chip_psum_impl": "hier"}], 4)[1].chip_psum_impl == "hier"
    run = {"runtime": dict(TINY_RUNTIME)}
    db.preflight(dict(run, gate={"b_list": [1], "R": [2], "n_pair": [2, 4]}))
    for bad in ({"n_pair": [4, 64]}, {"b_list": [99]}, {"R": [3], "bench_prompts": [[5, 6, 7]]},
                {"variants": [{}, {"batch_lanes": 2}]}, {"variants": [{}, {"no_such": 1}]}):
        with pytest.raises(ValueError):
            db.preflight(dict(run, gate=bad))
    assert db.bars_vs_default(db.resolve_spec({"max_aa_spread": 0.5}))["max_aa_spread"]["used"] == 0.5
    svc = load_gate("spec_verify_cost")
    svc.preflight(dict(run, gate={"buckets": [1, 2], "n_steps": [2, 4]}))
    for bad in ({"buckets": [1, 99]}, {"n_steps": [4, 64]}, {"n_prompts": 3, "prefill_prompts": [[1] * 20] * 2},
                {"buckets": [1, 4], "prefill_prompts": [[1] * 3] * 3}):
        with pytest.raises(ValueError):
            svc.preflight(dict(run, gate=bad))


def test_ladder_preflight_runs_step_preflights():
    from ergo_tpu.runtime.worker import GateUnavailable, gate_preflight, load_gate
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    lad = load_gate("ladder")
    good = {"steps": ["prefill_parity", "decode_bench"], "requires": {"decode_bench": "prefill_parity"},
            "step_overrides": {"decode_bench": {"b_list": [1], "R": [], "n_pair": [2, 4]}}}
    run = {"runtime": dict(TINY_RUNTIME), "gate": good}
    gate_preflight(lad, run)
    bad = dict(good, step_overrides={"decode_bench": {"n_pair": [4, 999]}})
    with pytest.raises(GateUnavailable, match="decode_bench"):
        gate_preflight(lad, dict(run, gate=bad))


def test_cost_model_refuses_non_pass_input(tmp_path):
    cm = _cm()
    res = {"status": "FAIL", "fail_reasons": ["x"], "verify_cost": {"T_step_ms": 20.0, "T": {
        "1": {"T_R_ms_mean": 20.0, "per_prompt": []}, "4": {"T_R_ms_mean": 28.0, "per_prompt": []}}}}
    p = tmp_path / "in.json"
    p.write_text(json.dumps(res), encoding="utf-8")
    assert cm.main(["--in", str(p)]) == 2
    out = tmp_path / "out.json"
    assert cm.main(["--in", str(p), "--allow-non-pass", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["stamp"].startswith("[non-PASS input")


# ------------------------------------------------------------------------------------------------ audit #5 mxfp8 epi
FUSED = {"mxfp8_fused_epilogue": True}


@pytest.mark.slow
def test_variant_parity_fused_epilogue_passes_and_mutant_fails(tiny, tmp_path, monkeypatch):
    """variant_parity on TINY: the fused-epilogue variant is bitwise equal to production (score + greedy decode at
    b = 1 and 4), the A-vs-A is equal and the mxfp8_act=false control differs (PASS); with a wrong-scale-block qdq
    in the epilogue the same step FAILS."""
    import jax.numpy as jnp

    from ergo_tpu.kernels.mxfp4 import xla as X
    from ergo_tpu.runtime.worker import load_gate
    vp = load_gate("variant_parity")
    gate = {"variant": FUSED, "n_new": 8}
    keys = {tuple(k) for k in vp.startup_programs(tiny["cfg"], gate)}
    assert {("decode", 1), ("decode", 4)} <= keys and any(k[0] == "score" for k in keys)
    res = vp.run_gate(_ctx(tiny, tmp_path, gate, "vp-ok"))
    assert res["status"] == "PASS", (res.get("invalid_reasons"), res["score"], res["control"])
    assert res["n_compared"] == res["n_expected"] == 2 + 2 * 2 and res["aa"]["equal"]
    assert res["control"]["ok"] is False and res["health"]

    def bad_amax(xa, *, in_kernel):
        m, n = xa.shape
        b = jnp.max(xa.reshape(m, n // 64, 64), axis=-1, keepdims=True)
        return jnp.broadcast_to(b, (m, n // 64, 64)).reshape(m, n)

    monkeypatch.setattr(X, "block32_amax", bad_amax)
    res = vp.run_gate(_ctx(tiny, tmp_path, gate, "vp-mutant"))
    assert res["status"] == "FAIL" and not all(r["equal"] for r in res["score"])


@pytest.mark.slow
def test_variant_parity_preflight_and_census_rows(tiny):
    from ergo_tpu.config import RuntimeConfig
    from ergo_tpu.runtime.worker import load_gate
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    vp = load_gate("variant_parity")
    run = {"runtime": dict(TINY_RUNTIME, mxfp8_fused_epilogue=False)}
    vp.preflight(dict(run, gate={"variant": FUSED}))
    for bad in ({}, {"variant": {"mxfp8_fused_epilogue": False}}, {"variant": FUSED, "buckets": [3]},
                {"variant": {"batch_lanes": 2}}, {"variant": FUSED, "n_prompts": 5, "buckets": [4]}):
        with pytest.raises(ValueError):
            vp.preflight(dict(run, gate=bad))
    db = load_gate("decode_bench")
    rt = RuntimeConfig.from_json(dict(TINY_RUNTIME, mxfp8_fused_epilogue=False))
    assert db.check_variants_static(rt, [{}, FUSED], 4)[1].mxfp8_fused_epilogue
    sp = db.resolve_spec({"variants": [{}, FUSED]})
    vprogs = db.variant_programs(tiny, sp["variants"])
    assert not db.variant_noops(tiny, sp, vprogs, {1: [1]})          # the fused variant changes the decode program
    rows, fails = db.variant_census(tiny, sp, vprogs, {1: [1]})
    assert not fails and rows[0]["fused_kernel_check"].startswith("skipped") and "fusions_variant" in rows[0]


# ------------------------------------------------------------------------------------------------ audit #7 kv take
KVT = {"kv_take_fast": True}


def test_ladder_kvtake_config_preflight():
    """configs/ladder_kvtake.json: decode_bench (production twice = A-vs-A, then the variant) at b 1/5/8/16, then
    variant_parity LAST (gating, permuted lanes: rotation at b16, last lane at b1); the ladder preflight accepts it on
    the production runtime; the old `reverse_lanes` key (an involution) is refused."""
    from ergo_tpu.runtime.worker import gate_preflight, load_gate
    gate = json.loads((ROOT / "configs" / "ladder_kvtake.json").read_text(encoding="utf-8"))
    assert gate["steps"] == ["decode_bench", "variant_parity"]
    db, vp = gate["step_overrides"]["decode_bench"], gate["step_overrides"]["variant_parity"]
    assert db["variants"] == [{}, {}, KVT] and db["b_list"] == [1, 5, 8, 16]
    assert vp["variant"] == KVT and vp["buckets"] == [1, 16] and vp["permute_lanes"] is True
    gate_preflight(load_gate("ladder"), {"runtime": {"compile_census_skip": ["kv_copy"]}, "gate": gate})
    with pytest.raises(ValueError, match="permute_lanes"):
        load_gate("variant_parity").resolve({"variant": KVT, "reverse_lanes": True}, None)


def _inverse(lanes):
    inv = [0] * len(lanes)
    for i, x in enumerate(lanes):
        inv[x] = i
    return inv


def test_parity_lanes_are_not_an_involution():
    """variant_parity permute_lanes: b = B (16 on the pod, 4 on TINY) is a rotation whose inverse differs from itself
    (so a forward-for-inverse lanes_inv bug changes the rows read); b = 1 runs in the last lane, not lane 0."""
    from ergo_tpu.runtime.worker import load_gate
    vp = load_gate("variant_parity")
    for B in (4, 16):
        lanes = vp.parity_lanes(B, B, True)
        assert sorted(lanes) == list(range(B)) and _inverse(lanes) != lanes and lanes != list(range(B))
        assert vp.parity_lanes(1, B, True) == [B - 1] and vp.parity_lanes(B, B, False) == list(range(B))
    assert _inverse(list(range(B))[::-1]) == list(range(B))[::-1]     # why not a reversal: its own inverse


class _Rep:
    def __init__(self, x):
        self.addressable_shards = [type("S", (), {"data": np.asarray(x)})()]


class _FakeEx:
    """Executor stand-in: prefill of lane L returns token 1000 + L; decode writes token 100 * lane + step at the LANE
    index of the B-row outputs (as the real program does), so a prompt read from the wrong lane shows."""
    def __init__(self, B, N):
        self.B, self.N, self.cmds = B, N, []

    def run(self, cmd):
        self.cmds.append(cmd)
        if cmd["op"] == "prefill":
            return type("O", (), {"token": _Rep(1000 + cmd["input"]["lane"]), "finished": _Rep(False),
                                  "health": _Rep(True)})()
        if cmd["op"] == "decode":
            tk = np.full((self.B, self.N), -1, np.int32)
            cnt = np.zeros((self.B,), np.int32)
            for ln in cmd["lanes"]:
                tk[ln] = 100 * ln + np.arange(self.N)
                cnt[ln] = self.N
            return type("O", (), {"tokens": _Rep(tk), "counts": _Rep(cnt), "finished": _Rep(np.zeros(self.B, bool)),
                                  "health": _Rep(True)})()
        return None


def test_greedy_lanes_sends_and_reads_the_requested_lanes():
    """gates.greedy_lanes(lanes=...): prompt i is prefilled into lanes[i], every decode command lists exactly `lanes`
    and the tokens of prompt i come from lane lanes[i]. must-FAIL (review mutant m1, lanes ignored): the decode command
    would list 0..b-1 and prompt 0 would be prefilled into lane 0 -> the asserts below fail. Bad lanes are refused."""
    from types import SimpleNamespace
    from ergo_tpu.runtime import gates as G
    from ergo_tpu.runtime.worker import load_gate
    vp = load_gate("variant_parity")
    B, N = 4, 4
    rt = SimpleNamespace(batch_lanes=B, max_seq=64, decode_steps_per_call=N, prefill_chunks=(16,))
    for b, n_p in ((4, 2), (1, 1)):
        ex = _FakeEx(B, N)
        lanes = vp.parity_lanes(b, B, True)
        toks, health = G.greedy_lanes({"executor": ex, "cfg": SimpleNamespace(runtime=rt)}, [[5, 6, 7]] * n_p, 6, b,
                                      lanes=lanes)
        pre = [c["input"]["lane"] for c in ex.cmds if c["op"] == "prefill"]
        dec = [c["lanes"] for c in ex.cmds if c["op"] == "decode"]
        assert pre == lanes[:n_p] and dec and all(d == lanes for d in dec), (pre, dec)
        for i in range(n_p):
            assert toks[i][0] == 1000 + lanes[i] and toks[i][1] == 100 * lanes[i], toks
        assert all(health)
    ctx = {"executor": _FakeEx(B, N), "cfg": SimpleNamespace(runtime=rt)}
    for bad in ([0, 0, 1, 2], [1, 2, 3, 4], [0, 1, 2]):
        with pytest.raises(ValueError, match="distinct lanes"):
            G.greedy_lanes(ctx, [[5]], 4, 4, lanes=bad)


def _reads(gather, ds=0):
    return {"gather": {"n": gather, "bytes": 0}, "dynamic-slice": {"n": ds, "bytes": 0}, "copy": {"n": 0, "bytes": 0}}


@pytest.mark.parametrize("b, slack, prod, var, verdict", [
    (16, 0, _reads(96), _reads(0), "pass"),
    (16, 8, _reads(96), _reads(48), "pass"),
    (16, 0, _reads(0), _reads(0), "uninformative"),       # review: 0 >= 0 was a false FAIL on an unseen take
    (16, 0, _reads(96), _reads(96), "FAIL"),              # mutant: lanes_inv ignored, the ring is still gathered
    (16, 0, _reads(96), _reads(2), "FAIL"),               # no slack: any KV gather left is a FAIL
    (16, 8, _reads(96), _reads(96), "FAIL"),
    (1, 0, _reads(2), _reads(0, 2), "pass"),
    (1, 0, _reads(0, 2), _reads(0, 2), "pass"),           # production already a dynamic-slice: recorded, no bar
    (1, 0, _reads(2), _reads(2), "FAIL"),                 # mutant: b = 1 still gathers the KV rows
    (8, 0, _reads(16), _reads(16), "pass"),
    (8, 0, _reads(16), _reads(0), "FAIL"),                # mutant: the flag touched a bucket it must not
    (5, 0, _reads(10, 0), _reads(10, 1), "FAIL"),
])
def test_kv_take_census_branches(monkeypatch, b, slack, prod, var, verdict):
    """decode_bench._kv_take_census on synthetic compiled KV-read counts (B = 16, model-free): every branch has a
    passing and a must-FAIL case; production with no visible KV gather at b = B is UNINFORMATIVE, not FAIL."""
    from types import SimpleNamespace as NS
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    monkeypatch.setattr(db, "_kv_reads", lambda ctx, compiled: compiled)
    monkeypatch.setattr(pg, "kv_protected_buffers", lambda st: [("bf16", (16, 64, 128))])
    ctx = {"programs": NS(decode={b: NS(compiled=prod)}), "executor": NS(state=None)}
    cfg_v = NS(runtime=NS(batch_lanes=16, local_ring_slack=slack), q_per_chip=2, model=NS(head_dim=128))
    row, why = db._kv_take_census(ctx, cfg_v, NS(decode={b: NS(compiled=var)}), b)
    if verdict == "FAIL":
        assert why and "decode[" in why and "kv_take_check" not in row, (row, why)
    else:
        assert why is None and row["kv_take_check"].startswith(verdict), (row, why)


def _compile_decode(tiny, cfg_v, progs_v, buckets):
    from ergo_tpu.runtime import programs as pg
    ex = tiny["executor"]
    for b in buckets:
        progs_v.decode[b].compile(ex.weights, ex.state, pg.abstract_decode_input(cfg_v, tiny["mesh"], b))


@pytest.mark.slow
def test_kv_take_census_and_variant_parity(tiny, tmp_path, monkeypatch):
    """decode_bench census of the kv_take_fast variant on TINY (B = 4, XLA attention): no compiled gather reads a KV
    buffer at b = 4 (production: 2 per layer) or b = 1; variant_parity with permuted lanes PASSES and its decode
    commands really carry the permuted lanes (rotation [1, 2, 3, 0] at b = 4, lane 3 at b = 1; review m1: a check of
    the resolved flag alone passed with greedy_lanes ignoring it); the census FAILS on a mutant variant that still
    gathers the KV rows (lanes_inv dropped)."""
    from ergo_tpu.kernels.attention import xla as X
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    sp = db.resolve_spec({"variants": [{}, {}, KVT]})
    vprogs = db.variant_programs(tiny, sp["variants"])
    assert not db.variant_noops(tiny, sp, vprogs, {2: [1, 4]})
    for cfg_v, progs_v in (vprogs[0], vprogs[2]):
        _compile_decode(tiny, cfg_v, progs_v, (1, 4))
    rows, fails = db.variant_census(tiny, sp, vprogs, {2: [1, 4]})
    assert not fails, fails
    by_b = {r["b"]: r for r in rows}
    assert by_b[4]["kv_reads_production"]["gather"]["n"] == 2 * tiny["cfg"].num_layers
    assert by_b[4]["kv_reads_variant"]["gather"]["n"] == 0 and by_b[1]["kv_reads_variant"]["gather"]["n"] == 0
    vp = load_gate("variant_parity")
    ex = tiny["executor"]
    sent, real_run = [], ex.run

    def spy(cmd):
        if cmd["op"] in ("decode", "prefill"):
            sent.append((cmd["op"], cmd.get("b"), list(cmd["lanes"]) if cmd["op"] == "decode" else cmd["input"]["lane"],
                         bool(ex.cfg.runtime.kernels.kv_take_fast)))
        return real_run(cmd)
    monkeypatch.setattr(ex, "run", spy)
    res = vp.run_gate(_ctx(tiny, tmp_path, {"variant": KVT, "n_new": 8, "permute_lanes": True}, "vp-kvt"))
    monkeypatch.undo()
    assert res["status"] == "PASS" and res["permute_lanes"], (res.get("invalid_reasons"), res["decode"])
    assert res["lanes"] == {"1": [3], "4": [1, 2, 3, 0]}, res["lanes"]
    dec = {(b, fast): set() for b in (1, 4) for fast in (False, True)}
    for op, b, lanes, fast in sent:
        if op == "decode":
            dec[(b, fast)].add(tuple(lanes))
    assert dec == {(1, False): {(3,)}, (1, True): {(3,)}, (4, False): {(1, 2, 3, 0)}, (4, True): {(1, 2, 3, 0)}}, dec
    assert 0 not in {ln for op, b, ln, _ in sent if op == "prefill"}        # every greedy prefill is off lane 0
    # must-FAIL: a variant that ignores lanes_inv (gathers the KV rows like production) fails the census at b = 4
    loc, glob = X.decode_local_xla, X.decode_global_xla
    monkeypatch.setattr(X, "decode_local_xla", lambda *a, lanes_inv=None, **k: loc(*a, **k))
    monkeypatch.setattr(X, "decode_global_xla", lambda *a, lanes_inv=None, **k: glob(*a, **k))
    bad = db.variant_programs(tiny, sp["variants"])
    _compile_decode(tiny, bad[2][0], bad[2][1], (4,))
    _, fails = db.variant_census(tiny, sp, bad, {2: [4]})
    assert fails and "KV gathers" in fails[0], fails


# ------------------------------------------------------------------------------------------------ KV1 layout
K1 = {"local_ring_k_lhs": True}
_TPU_LIKE = """
%fusion.3 = bf16[16,512,128]{1,2,0:T(8,128)(2,1)} fusion(bf16[16,512,128]{2,1,0} %param.1), kind=kLoop
%transpose.7123 = bf16[16,512,128]{2,1,0:T(8,128)(2,1)} transpose(bf16[16,128,512]{2,1,0} %fusion.3), dimensions={0,2,1}
%copy.9 = bf16[16,512,128]{1,2,0} copy(bf16[16,512,128]{2,1,0} %param.2)
%copy.10 = bf16[1,4,4]{2,1,0} copy(%param.3)
%transpose.11 = f32[16,2,512]{2,1,0} transpose(f32[16,512,2]{2,1,0} %dot.4), dimensions={0,2,1}
"""


def test_buffer_copies_is_the_census_match():
    """hlo_checks.buffer_copies lists exactly what check_no_weight_copies rejects (same shapes, same 1 MB floor, same
    message), plus the result layout and the operand's defining op / type (KV1 layout readout)."""
    from ergo_tpu.runtime import hlo_checks
    prot = [("bf16", (16, 512, 128)), ("bf16", (1, 4, 4))]
    c = hlo_checks.buffer_copies(_TPU_LIKE, prot)
    assert [x["name"] for x in c] == ["transpose.7123", "copy.9"], c       # 32 B copy.10 under the floor
    assert c[0]["result"].startswith("bf16[16,512,128]{2,1,0:T(8,128)") and c[0]["operand_op"] == "fusion"
    assert c[0]["operand_type"].startswith("bf16[16,512,128]{1,2,0") and c[1]["operand_op"] is None
    with pytest.raises(hlo_checks.HloAdmissionError) as e:
        hlo_checks.check_no_weight_copies(_TPU_LIKE, prot)
    assert str(e.value) == ("weight/cache buffer copies: transpose transpose.7123 -> ['bf16[16,512,128]']; "
                            "copy copy.9 -> ['bf16[16,512,128]']")
    assert len(hlo_checks.buffer_copies(_TPU_LIKE, prot, min_bytes=0)) == 3
    hlo_checks.check_no_weight_copies(_TPU_LIKE, [("f32", (16, 2, 128))])        # nothing protected matches


_TPU_LOOP = """HloModule m, entry_computation_layout={(bf16[16,640,128]{2,1,0})->bf16[16,640,128]{2,1,0}}

%fused_computation.1 (param_0.1: bf16[16,640,128]) -> bf16[16,512,128] {
  %param_0.1 = bf16[16,640,128]{2,1,0} parameter(0)
  %gather.2 = bf16[16,512,128]{2,1,0} gather(bf16[16,640,128]{2,1,0} %param_0.1, s32[16,512]{1,0} %i)
  %transpose.3 = bf16[16,128,512]{2,1,0} transpose(bf16[16,512,128]{2,1,0} %gather.2), dimensions={0,2,1}
  ROOT %bitcast.4 = bf16[16,512,128]{1,2,0} bitcast(bf16[16,128,512]{2,1,0} %transpose.3)
}

%body.2 (p: (s32[], bf16[16,640,128])) -> (s32[], bf16[16,640,128]) {
  %p = (s32[], bf16[16,640,128]{2,1,0}) parameter(0)
  %get-tuple-element.1 = bf16[16,640,128]{2,1,0} get-tuple-element(%p), index=1
  %fusion.5 = bf16[16,512,128]{1,2,0:T(8,128)(2,1)} fusion(bf16[16,640,128]{2,1,0} %get-tuple-element.1), kind=kLoop, calls=%fused_computation.1, metadata={op_name="jit(decode)/while/body/k/gather"}
  %transpose.6 = bf16[640,16,128]{2,1,0} transpose(%get-tuple-element.1), dimensions={1,0,2}
  %transpose.7 = bf16[16,128,640]{1,2,0} transpose(%get-tuple-element.1), dimensions={0,2,1}
  %convolution.8 = f32[16,512,2]{2,1,0:T(8,128)} convolution(%fusion.5, %x)
  ROOT %tuple.9 = (s32[], bf16[16,640,128]{2,1,0}) tuple(%c, %get-tuple-element.1)
}

ENTRY %main.3 (Arg_0.1: bf16[1,16,640,128]) -> bf16[16,640,128] {
  %Arg_0.1 = bf16[1,16,640,128]{3,2,1,0} parameter(0)
  %copy.1 = bf16[16,640,128]{1,2,0} copy(%Arg_0.1)
  %while.2 = (s32[], bf16[16,640,128]{2,1,0}) while(%t), condition=%cond.1, body=%body.2
}
"""


def test_ring_layout_census_sees_what_the_copy_match_misses():
    """Review KV1 #1/#2/#6: ring_layout_census lists every ring-shaped value (dims in ANY order: H1 [B,D,W], H2
    [W,B,D]) held in a non-native physical form, made by ANY op (fusion, transpose with permuted dims, copy), split
    materialized / in_fusion, with where (entry = per call, loop = per step), op_name and consumers. Native = the
    ENTRY parameter's order (size-1 dims dropped); a transpose that is physically a no-op (transpose.7: [16,128,640]
    {1,2,0} == [16,640,128]{2,1,0} in memory) is not a relayout."""
    from ergo_tpu.runtime import hlo_checks
    prot = [("bf16", (1, 16, 640, 128)), ("bf16", (16, 640, 128)), ("bf16", (16, 512, 128))]
    assert [c["name"] for c in hlo_checks.buffer_copies(_TPU_LOOP, prot)] == ["copy.1"]   # exact shapes, copy ops
    lay = hlo_checks.ring_layout_census(_TPU_LOOP, prot)
    assert lay["native"] == ["bf16[16,512,128]", "bf16[16,640,128]"]
    m = {r["name"]: r for r in lay["materialized"]}
    assert list(m) == ["fusion.5", "transpose.6", "copy.1"], m
    assert m["fusion.5"]["where"] == "loop" and not m["fusion.5"]["in_fusion"]
    assert m["fusion.5"]["op_name"].endswith("k/gather") and m["fusion.5"]["consumers"] == ["convolution convolution.8"]
    assert m["copy.1"]["where"] == "entry" and m["transpose.6"]["result"].startswith("bf16[640,16,128]")
    assert [(r["name"], r["where"], r["in_fusion"]) for r in lay["in_fusion"]] == [("transpose.3", "loop", True)]
    lay0 = hlo_checks.ring_layout_census(_TPU_LIKE, [("bf16", (16, 512, 128))])  # no headers: where "", top level
    assert [r["name"] for r in lay0["materialized"]] == ["fusion.3", "copy.9"] and lay0["in_fusion"] == []
    assert hlo_checks.ring_layout_census(_TPU_LOOP, [("bf16", (16, 4, 4))])["materialized"] == []  # under the floor


def _cp(n, **kw):
    return [dict({"op": "transpose", "name": f"transpose.{i}", "hit": ["bf16[16,512,128]"],
                  "result": "bf16[16,512,128]{2,1,0}", "operand_op": "fusion",
                  "operand_type": "bf16[16,128,512]{2,1,0}",
                  "where": "loop", "in_fusion": False, "op_name": "jit(decode)/while/body/k/dot_general",
                  "consumers": ["fusion fusion.1"]}, **kw) for i in range(n)]


def _ro(copies=0, mat=0, fus=0):
    return {"copies": _cp(copies), "layout": {"native": ["bf16[16,512,128]"], "materialized": _cp(mat, op="fusion"),
                                              "in_fusion": _cp(fus, in_fusion=True)}, "scores": {}}


@pytest.mark.parametrize("b, prod, var, verdict", [
    (16, _ro(96), _ro(0), "pass"),
    (16, _ro(0, mat=48), _ro(0), "pass"),             # production relayout only by a fusion: still informative
    (16, _ro(0), _ro(0), "uninformative"),            # CPU / a backend without the relayout: no evidence either way
    (16, _ro(96), _ro(48), "FAIL"),                   # half fixed (e.g. K only): not clean
    (16, _ro(96), _ro(96), "FAIL"),                   # mutant: the variant is a no-op on this backend
    (16, _ro(0), _ro(2), "FAIL"),                     # the variant ADDS ring copies
    (16, _ro(96), _ro(0, mat=48), "FAIL"),            # relayout moved to [B,D,W] / into a gather fusion: not removed
    (16, _ro(96), _ro(0, fus=48), "inconclusive"),    # relayout folded inside a fusion: not a pass
    (1, _ro(3), _ro(3), "recorded"),                  # other buckets: recorded, no bar
])
def test_kv_layout_census_branches(monkeypatch, b, prod, var, verdict):
    """decode_bench._kv_layout_census on synthetic compiled KV readouts (B = 16, model-free)."""
    from types import SimpleNamespace as NS
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    monkeypatch.setattr(db, "_kv_readout", lambda ctx, cfg, compiled, b: compiled)
    ctx = {"programs": NS(decode={b: NS(compiled=prod)}), "executor": NS(state=None)}
    row, why = db._kv_layout_census(ctx, NS(runtime=NS(batch_lanes=16)), NS(decode={b: NS(compiled=var)}), b)
    assert row["kv_copies_production"]["n"] == len(prod["copies"])
    assert row["kv_copies_variant"]["n"] == len(var["copies"])
    assert row["kv_relayout_variant"]["materialized"]["n"] == len(var["layout"]["materialized"])
    assert row["kv_relayout_variant"]["in_fusion"]["n"] == len(var["layout"]["in_fusion"])
    if verdict == "FAIL":
        assert why and f"decode[{b}]" in why and "kv_copy census not clean" in why and "kv_copy_check" not in row
    else:
        assert why is None and row["kv_copy_check"].startswith(verdict), (row, why)
    if prod["copies"]:
        assert list(row["kv_copies_production"]["forms"].values()) == [len(prod["copies"])]
        assert row["kv_copies_production"]["where"] == {"loop": len(prod["copies"])}
        f = next(iter(row["kv_copies_production"]["forms"]))
        assert "@loop" in f and "[k/dot_general]" in f and f.endswith("-> fusion fusion.1"), f


@pytest.mark.slow
def test_kv_layout_census_and_variant_parity(tiny, tmp_path, monkeypatch):
    """decode_bench + variant_parity with the local_ring_k_lhs variant on TINY (B = 4, XLA attention): not a no-op,
    census rows recorded (CPU: no KV copy on either side -> uninformative at b = 4, no FAIL); variant_parity with
    permuted lanes and every row live PASSES; must-FAIL: a variant whose K-LHS scores are wrong (all zero: uniform
    attention over the window) FAILS variant_parity."""
    from ergo_tpu.kernels.attention import xla as X
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    sp = db.resolve_spec({"variants": [{}, {}, K1]})
    vprogs = db.variant_programs(tiny, sp["variants"])
    assert vprogs[2][0].runtime.kernels.local_ring_k_lhs and not tiny["cfg"].runtime.kernels.local_ring_k_lhs
    assert not db.variant_noops(tiny, sp, vprogs, {2: [1, 4]})
    for cfg_v, progs_v in (vprogs[0], vprogs[2]):
        _compile_decode(tiny, cfg_v, progs_v, (1, 4))
    rows, fails = db.variant_census(tiny, sp, vprogs, {2: [1, 4]})
    assert not fails, fails
    by_b = {r["b"]: r for r in rows}
    assert by_b[4]["kv_copy_check"].startswith("uninformative") and by_b[1]["kv_copy_check"].startswith("recorded")
    vp = load_gate("variant_parity")
    gate = {"variant": K1, "n_new": 8, "permute_lanes": True, "fill_lanes": True}
    res = vp.run_gate(_ctx(tiny, tmp_path, gate, "vp-k1"))
    assert res["status"] == "PASS" and res["n_compared"] == res["n_expected"], (res.get("invalid_reasons"),
                                                                              res["decode"])
    real = X._scores_k_lhs
    monkeypatch.setattr(X, "_scores_k_lhs", lambda qm, k: real(qm, k) * 0.0)
    res = vp.run_gate(_ctx(tiny, tmp_path, gate, "vp-k1-mutant"))
    assert res["status"] == "FAIL", (res.get("invalid_reasons"), res["decode"])
