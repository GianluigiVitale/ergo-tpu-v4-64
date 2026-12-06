"""Prefill M0 measurement tooling on CPU: scripts/tpu/prefill_bench.py (gate-only Cp loop programs, A/A, prod arm,
spec-off arm, route-pass counts, profile manifest), its mode refusals, the ladder bundle with ici_bench,
scripts/perf/prefill_m0_decide.py and xprof_collectives --by-line. TINY at (8,4) on 32 CPU devices. CPU numbers are
not TPU evidence: timing bars are relaxed; counting, sealing, refusals and the unchanged production sets are tested."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
LOOSE = {"max_aa_spread": None, "max_rel_iqr": None, "min_r2": None, "max_loadavg": None, "max_prod_spread": None,
         "allow_bar_override": "TINY"}


def _script(rel: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pb():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("prefill_bench")


def _tiny_cfg():
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    return Config.load(dict(TINY), **TINY_RUNTIME)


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
    ckpt = make_checkpoint(tmp_path_factory.mktemp("pm0_ckpt"), cfg_d, seed=0, profile="stable")
    cfg = Config.load(cfg_d, **dict(TINY_RUNTIME, kernels=kernels("xla")))
    mesh = fake_mesh(cfg)
    src = LocalFileSource(ckpt)
    w = load_weights(cfg, mesh, src)
    special = np.zeros(cfg.model.vocab_size, bool)
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)               # the production startup set, as the worker builds it
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1, receipt=None,
                source=src, tokenizer=None, mask=special, channel=None, cfg_d=cfg_d)


def _ctx(tiny, tmp_path, gate, run_id, mode="gate:prefill_bench"):
    run = {"run_id": run_id, "model": {"config": tiny["cfg_d"]}, "gate": gate,
           "paths": {"run_dir": str(tmp_path / run_id)},
           "artifacts": {"upload": "gs://YOUR_BUCKET/ergo-tpu/runs"}}
    return dict({k: v for k, v in tiny.items() if k != "cfg_d"}, run=run, mode=mode)


# ------------------------------------------------------------------------------------------------ static / refusals
def test_registered_startup_set_unchanged_and_spec_checks():
    from ergo_tpu.runtime import programs as pg
    mod = _pb()
    assert callable(mod.run_gate) and mod.NEEDS_WEIGHTS is True
    cfg = _tiny_cfg()
    keys = mod.startup_programs(cfg, {"cps": [32, 64], "starts": [0, 32]})
    assert keys == [["prefill", 32]]                       # only the production startup chunk, never the Cp arms
    assert {tuple(k) for k in keys} <= {tuple(k) for k in pg.startup_program_keys(cfg)}
    for bad in ({"n_list": [4]}, {"n_list": [2, 1]}, {"cps": [30]}, {"cps": [32, 32]}, {"starts": [-1]},
                {"slope_mode": "wall"}, {"reps": 1}):
        with pytest.raises(ValueError):
            mod.resolve_spec(bad)
    sp = mod.resolve_spec({"cps": [32, 64], "starts": [0, 32, 64]})
    with pytest.raises(ValueError, match="max_seq"):       # 64 + 64 > max_seq - 1 = 127
        mod.check_static(cfg.runtime, {}, sp)
    with pytest.raises(ValueError, match="tokens"):        # prompt shorter than the arms need
        mod.check_static(cfg.runtime, {"bench_prompts": [[5] * 40]},
                         mod.resolve_spec({"cps": [32, 64], "starts": [0, 32]}))


def test_refuses_serve_bench_and_unknown_modes():
    mod = _pb()
    for m in ("serve", "bench", None, "gate:prefill_parity"):
        with pytest.raises(mod.BenchModeError):
            mod.check_mode(m)
        with pytest.raises(mod.BenchModeError):            # before any program / config access
            mod.run_gate({"mode": m, "run": {"gate": {}}})
    for m in mod.ALLOWED_MODES:
        mod.check_mode(m)
    for m in ("serve", "bench"):
        with pytest.raises(mod.BenchModeError):
            mod.preflight({"mode": m, "gate": {}})


def test_m0_ladder_config_preflights():
    from ergo_tpu.runtime.worker import load_gate
    spec = json.loads((ROOT / "configs" / "ladder_prefill_m0.json").read_text(encoding="utf-8"))
    lad = load_gate("ladder")
    steps, req = lad.check_spec(spec)
    assert steps == ["prefill_bench", "ici_bench"] and req == {}
    lad.preflight({"mode": "gate:ladder", "gate": spec})   # real-model RuntimeConfig defaults (Cp 1024, 16 lanes)
    pb = spec["step_overrides"]["prefill_bench"]
    assert [len(p) for p in pb["prefill_prompts"]] == [65, 987, 1030, 2100, 70] and pb["profile"] is True


def test_route_passes_against_brute_force():
    mod = _pb()
    cfg = _tiny_cfg()
    E, K, me = cfg.model.num_experts, cfg.model.num_experts_per_tok, cfg.me
    rng = np.random.default_rng(0)
    rows = [{1: rng.integers(0, E, (100, K)), 2: rng.integers(0, E, (100, K))}]
    rows[0][2][:40] = 0                                    # hot expert -> one row owns many routes
    out = mod.route_passes(cfg, rows, [32, 64])
    e_loc = cfg.experts_per_row
    for cp in (32, 64):
        rc = cfg.route_chunk(cp)
        d = out[str(cp)]
        assert d["rc"] == rc and d["windows_per_layer"] == len(range(0, 100, cp))
        for layer in (1, 2):
            n2, mx_r = 0, 0.0
            for s in range(0, 100, cp):
                own = rows[0][layer][s:s + cp] // e_loc
                mx = max(int((own == r).sum()) for r in range(me))
                n2 += int(-(-mx // rc) >= 2)
                mx_r = max(mx_r, mx / rc)
            assert d["per_layer"][str(layer)]["n2"] == n2
            assert abs(d["per_layer"][str(layer)]["max_ratio"] - mx_r) < 1e-12
    assert sum(out["32"]["n_chunks_hist"].values()) == 2 * len(range(0, 100, 32))


def _bench(points, oh, **kw):
    sp = {"cps": [256, 512, 1024], "starts": [0, 1024], "max_aa_spread": 0.05, "max_rel_iqr": 0.10, "min_r2": 0.99,
          "max_loadavg": 20.0, "max_prod_spread": 0.05, "a_frac_bar": 0.5, "t_min_cp_max_s": 0.25}
    b = {"status": "PASS", "spec": sp, "bars_overridden": [], "model_line_tags": {"sha": "abc"},
         "profile_fail_reasons": [], "decision": {"points_ms": {str(c): t for c, t in zip(sp["cps"], points)},
                                                  "overhead_call_ms": oh}}
    b.update(kw)
    return b


def test_decide_rules():
    dm = _script("scripts/perf/prefill_m0_decide.py", "pm0_decide")
    pb = _pb()
    # device-only a/t = 0.29 and t(256) = 0.16 s, but a 160 ms per-call cost -> call basis a/t = 0.51: packed prefill
    b = _bench([162.5, 225.0, 350.0], 160.0)
    r = dm.rule_split(b)
    assert r["evaluated"] and r["pick"] == "packed_prefill" and r["a_over_t_max"] >= 0.5
    bench_side = pb.split_rule([(256, 162.5), (512, 225.0), (1024, 350.0)], 160.0, 0.5, 0.25)
    assert bench_side["pick"] == "packed_prefill" and bench_side["device"]["a_over_t_max"] < 0.5
    r = dm.rule_split(_bench([60.0, 120.0, 240.0], 20.0))         # a/t = 0.083, t_call(256) = 0.08 s
    assert r["pick"] == "cp256_bucket" and abs(r["t_cp_min_s"] - 0.08) < 1e-9
    assert pb.split_rule([(256, 60.0), (512, 120.0), (1024, 240.0)], 20.0, 0.5, 0.25)["pick"] == "cp256_bucket"
    assert dm.rule_split(_bench([240.0, 480.0, 960.0], 20.0))["pick"] == "none_preregistered"   # t_call 0.26 s
    # least squares (a/t 0.57) and the two-point line (0.30) straddle the bar (a bump at Cp 512) -> no pick
    kink = _bench([200.0, 500.0, 420.0], 0.0)
    r = dm.rule_split(kink)
    assert r["evaluated"] is False and "straddle" in r["why"]
    assert pb.split_rule([(256, 200.0), (512, 500.0), (1024, 420.0)], 0.0, 0.5, 0.25)["pick"] is None
    # validity: status, spec, bars, overrides, missing overhead
    for bad in (dict(status="INVALID"), dict(bars_overridden=["min_r2"]),
                dict(spec=dict(_bench([1, 2, 3], 0)["spec"], cps=[512, 1024, 2048])),
                dict(spec=dict(_bench([1, 2, 3], 0)["spec"], max_rel_iqr=None))):
        assert dm.rule_split(_bench([60.0, 120.0, 240.0], 20.0, **bad))["evaluated"] is False
    assert dm.rule_split(_bench([60.0, 120.0, 240.0], None))["evaluated"] is False
    # R2: both op and wire share must reach the bar, and the tag map must be the launch's
    coll = {"module_ms_per_step": 500.0, "line_tags_sha": "abc",
            "classes": {"P4": {"op_ms_per_step": 40.0, "wire_ms_per_step": 40.0},
                        "P6": {"op_ms_per_step": 35.0, "wire_ms_per_step": 35.0}}}
    assert dm.rule_coll(coll, b)["pick"] == "collective_trim"            # 75 / 500 = 0.15 >= bar
    coll["classes"]["P6"]["wire_ms_per_step"] = 5.0                      # op share 0.15, wire share 0.09: waits
    assert dm.rule_coll(coll, b)["pick"] is None and dm.rule_coll(coll, b)["share_op"] >= 0.15
    coll["classes"]["P6"].update(op_ms_per_step=34.0, wire_ms_per_step=35.0)
    assert dm.rule_coll(coll, b)["pick"] is None
    assert dm.rule_coll(coll)["evaluated"] is False                      # no bench tag map
    assert dm.rule_coll(dict(coll, line_tags_sha="moved"), b)["evaluated"] is False
    assert dm.rule_coll({"module_ms_per_step": 1.0, "line_tags_sha": "abc", "classes": {"C2": {}}}, b)[
        "evaluated"] is False
    assert dm.rule_coll(coll, dict(b, profile_fail_reasons=["over cap"]))["evaluated"] is False
    bd = {"entries": [{"arm": "rank0/prod1024", "module_ms_per_step": 400.0, "per_step_ms": {"MXFP4": 100.0}}]}
    assert dm.rule_mxfp4(bd)["pick"] == "kx2"
    assert dm.rule_mxfp4(bd, dict(b, profile_fail_reasons=["x"]))["evaluated"] is False
    bd["entries"][0]["per_step_ms"]["MXFP4"] = 99.0
    assert dm.rule_mxfp4(bd)["pick"] is None
    assert dm.decide()["picks"] == []


def test_collectives_by_line_tags():
    xc = _script("scripts/perf/xprof_collectives.py", "pm0_xprof_collectives")
    tags = xc.line_tags()
    got = sorted(set(tags.values()))
    assert {"P4", "P5", "P6"} <= set(got)
    p6 = next(ln for (f, ln), t in tags.items() if f == "moe.py" and t == "P6")
    st = {"source_stack": f"/x/ergo_tpu/model/layers.py:12\n/x/ergo_tpu/model/moe.py:{p6}\n/x/forward.py:3"}
    assert xc.classify("reduce-scatter.7", st, None, tags) == "P6"
    assert xc.classify("reduce-scatter.7", st, None, None) == "C2"          # default classing unchanged
    st2 = {"source": "/x/ergo_tpu/model/moe.py:1"}
    assert xc.classify("all-reduce.1", st2, None, tags) == "C2"             # untagged moe line
    js = xc.tags_json(tags)
    moved = dict(js)
    moved.pop(f"moe.py:{p6}")
    moved[f"moe.py:{p6 + 1}"] = "P6"
    assert xc.tags_sha(js) == xc.tags_sha(dict(reversed(list(js.items())))) and xc.tags_sha(moved) != xc.tags_sha(js)
    assert _pb().model_line_tags()["sha"] == xc.tags_sha(js)              # the bench records this checkout's map
    assert _pb().model_line_tags()["p6_shape_rule"] == xc.P6_SHAPE_RULE


def test_collective_tag_lines_frozen():
    """Track P6 review: the `# P<n>` lines must not move. A persistent-cache hit (the cache key drops debug info) keeps
    the frames of the tree that compiled the executable (pm0: 52a7214 / 147b71c, P1-P5 on these lines), so a moved
    tag line loses its class (R2 'not evaluated') on the next launch. Golden = the pm0 bench's model_line_tags."""
    xc = _script("scripts/perf/xprof_collectives.py", "pm0_xprof_collectives_frozen")
    pm0 = json.loads((ROOT / "results/2026-12-04-pm0/rank0/gate-prefill_bench.rank0.json").read_text(encoding="utf-8"))
    assert xc.tags_json(xc.line_tags()) == pm0["model_line_tags"]["tags"]
    assert xc.tags_sha(xc.tags_json(xc.line_tags())) == pm0["model_line_tags"]["sha"] == "5fd36988fde2"


def test_collectives_p6_label_routes(tmp_path):
    """Track P6: scope (op_name `coll_P<n>`) > line tag > shape rule (metadata-free f32[Cp, 2, 8192] -> P6) >
    default classes; the pm0 trace's P6 was a metadata-free all-reduce f32[1024,2,8192] (classed C2 before)."""
    xc = _script("scripts/perf/xprof_collectives.py", "pm0_xprof_collectives_p6")
    tags = xc.line_tags()
    bare = {"hlo_category": "all-reduce", "shape_with_layout": "f32[1024,2,8192]{2,0,1:T(8,128)S(3)}"}
    shp = xc.shape_of("all-reduce.490", bare)
    assert shp == "f32[1024,2,8192]" and xc.is_bare(bare)
    assert xc.classify_how("all-reduce.490", bare, shp, tags) == ("P6", "shape_rule")
    assert xc.classify_how("all-reduce.490", bare, shp, {}) == ("P6", "shape_rule")       # rule needs no tag map
    assert xc.classify("all-reduce.490", bare, shp, None) == "C2"                          # default classing unchanged
    assert xc.classify("all-reduce.9", bare, "f32[256,2,8192]", tags) == "P6"              # Cp 256 too
    for other in ("f32[1024,8192]", "bf16[1024,2,8192]", "f32[1024,3,8192]", "f32[1024,2,4096]", "f32[2,8192]"):
        assert xc.classify("all-reduce.1", bare, other, tags) != "P6", other               # P2 / embed / dense: no
    with_md = dict(bare, source="/x/ergo_tpu/model/moe.py:1")                              # has metadata: no rule
    assert xc.classify_how("all-reduce.2", with_md, shp, tags) == ("C2", "default")
    # scope beats line: the op_name names coll_P4 even when the source line is stale / untagged
    sc = {"tf_op": "jit(_prefill_body)/shard_map/while/body/coll_P4/reduce_scatter:",
          "source": "/x/ergo_tpu/model/moe.py:1"}
    assert xc.classify_how("reduce_scatter.3", sc, "f32[2048,2048]", tags) == ("P4", "scope")
    assert xc.scope_tag({"tf_op": "jit(f)/coll_P6/reduce_scatter"}) == "P6"
    assert xc.scope_tag({"tf_op": "jit(f)/xcoll_P6/reduce_scatter"}) is None
    assert xc.scope_tag({"tf_op": "jit(f)/coll_P61x/reduce_scatter"}) is None
    p4 = next(ln for (f, ln), t in tags.items() if f == "moe.py" and t == "P4")
    ln = {"source_stack": f"/x/ergo_tpu/model/moe.py:{p4}:9\n/x/ergo_tpu/model/forward.py:162:15",
          "tf_op": "jit(f)/psum"}
    assert xc.classify_how("reduce_scatter.4", ln, "f32[2048,2048]", tags) == ("P4", "line")
    # the scope tags in the model source are the line tags (one tag map, two routes)
    src = {f: (ROOT / "ergo_tpu" / "model" / f).read_text(encoding="utf-8").splitlines() for f, _ in tags}
    for (f, n), t in tags.items():
        line, prev = src[f][n - 1], src[f][n - 2]
        assert f'tag="{t}"' in line or f'coll_scope("{t}")' in prev, (f, n, t)
    # --model-dir: an old commit's tag map (moved P6 line) gives another sha
    d = tmp_path / "model"
    d.mkdir()
    (d / "moe.py").write_text("x = 1\n" * 364 + "comb = f(y)  # P6 f32\n", encoding="utf-8")
    assert xc.line_tags(d) == {("moe.py", 365): "P6"}
    # combine sums label_how / source_roots over hosts
    ex = {"cores": {"/device:TPU:0": {"windows_ps": [10], "execs": [[["all-reduce.490", "P6", shp, 5]]]}},
          "label_how": {"P6": {"shape_rule": 1}}, "source_roots": {"/dev/shm/ergo/src/52a7": 3}}
    r = xc.combine([ex, ex], steps=1, host_names=["w-0", "w-1"])
    assert r["label_how"] == {"P6": {"shape_rule": 2}} and r["trace_source_roots"] == {"/dev/shm/ergo/src/52a7": 6}
    assert r["classes"]["P6"]["per_step"] == 1
    # trace_root_line_tags: each compile tree's own map (ROOT/ergo_tpu/model, or a --root-model-dir override)
    root = tmp_path / "src" / "abc"
    (root / "ergo_tpu" / "model").mkdir(parents=True)
    (root / "ergo_tpu" / "model" / "moe.py").write_text("x = 1\n" * 212 + "ys = f(y)  # P4\n", encoding="utf-8")
    got = xc.root_line_tags({str(root): 1, "/nowhere/src/def": 1}, {"/elsewhere": str(d)})
    assert got == {str(root): {"moe.py:213": "P4"}, "/nowhere/src/def": None}
    assert xc.root_line_tags({"/nowhere/src/def": 1}, {"/nowhere/src/def": str(d)}) == {
        "/nowhere/src/def": {"moe.py:365": "P6"}}


def test_decide_r2_shape_ruled_p6():
    """R2 with a shape-ruled P6: counted only if P6 per step == MOE_LAYERS (63) and every shape is f32[Cp, 2, 8192]
    with Cp the traced chunk; a decision only if the bench's launch commit carried the rule, else post_hoc (no pick);
    a line-labelled class needs every compile tree to have it on the launch commit's lines."""
    dm = _script("scripts/perf/prefill_m0_decide.py", "pm0_decide_p6")
    tags = {"moe.py:213": "P4", "moe.py:215": "P5", "moe.py:408": "P6"}
    rule = "rule-text"
    b = _bench([60.0, 120.0, 240.0], 20.0, model_line_tags={"sha": "abc", "tags": tags, "p6_shape_rule": rule},
               profile={"traces": [{"arm": "prod1024", "cp": 1024}]})
    root = "/dev/shm/ergo/src/52a72145d895"
    coll = {"module_ms_per_step": 500.0, "line_tags_sha": "abc", "p6_shape_rule": rule,
            "label_how": {"P4": {"line": 8064}, "P6": {"shape_rule": 8064}},
            "trace_source_roots": {root: 16832},
            "trace_root_line_tags": {root: {"moe.py:213": "P4", "moe.py:215": "P5", "moe.py:365": "P6"}},  # 52a7214
            "classes": {"P4": {"per_step": 63.0, "op_ms_per_step": 40.0, "wire_ms_per_step": 40.0},
                        "P6": {"per_step": 63.0, "op_ms_per_step": 35.0, "wire_ms_per_step": 35.0,
                               "shapes": {"f32[1024,2,8192]": 8064}}}}
    r = dm.rule_coll(coll, b)
    assert r["evaluated"] and r["pick"] == "collective_trim" and r["p6_labelled_by"] == {"shape_rule": 8064}
    assert not r.get("post_hoc") and dm.decide(b, None, coll)["picks"][-1] == "collective_trim"

    def mut(c=None, p4=None, bench=None):
        x = json.loads(json.dumps(coll))
        x["classes"]["P6"].update(c or {})
        x["classes"]["P4"].update(p4 or {})
        return dm.rule_coll(x, dict(b, **(bench or {})))
    # route second passes: P4 runs once per pass (63.5 / step), P6 once per MoE layer -> still evaluated
    assert mut(p4={"per_step": 63.5})["pick"] == "collective_trim"
    for bad in ({"per_step": 64.0}, {"per_step": 62.0}, {"shapes": {"f32[1024,2,8192]": 10, "f32[1024,8192]": 1}},
                {"shapes": {}}, {"shapes": {"f32[256,2,8192]": 8064}}, {"shapes": {"f32[32,2,8192]": 8064}}):
        assert mut(bad)["evaluated"] is False, bad
    assert mut(bench={"profile": {}})["evaluated"] is False                  # traced Cp unknown
    assert mut(bench={"profile": {"traces": [{"cp": 256}, {"cp": 1024}]}})["evaluated"] is False   # Cp ambiguous
    # post-hoc: the bench's launch commit predates the rule (pm0) -> evaluated and reported, but no pick
    for mtags in ({"sha": "abc", "tags": tags}, {"sha": "abc", "tags": tags, "p6_shape_rule": "older-rule"}):
        x = mut(bench={"model_line_tags": mtags})
        assert x["evaluated"] and x["post_hoc"] and x["pick"] is None and x["provisional_pick"] == "collective_trim"
        dd = dm.decide(dict(b, model_line_tags=mtags), None, coll)
        assert "collective_trim" not in dd["picks"] and dd["provisional"] == ["collective_trim"]
    # compile tree check on the line-labelled P4: a moved line or a missing tree map refuses a decision
    for roots in ({root: {"moe.py:214": "P4", "moe.py:408": "P6"}}, {root: None}, {}):
        x = json.loads(json.dumps(coll))
        x["trace_root_line_tags"] = roots
        assert dm.rule_coll(x, b)["evaluated"] is False, roots
    x = json.loads(json.dumps(coll))
    x["trace_source_roots"] = {}
    assert dm.rule_coll(x, b)["evaluated"] is False                          # line labels, compile tree unknown
    c = json.loads(json.dumps(coll))
    c["label_how"] = {"P6": {"scope": 8064}}
    c["classes"]["P6"]["per_step"] = 64.0                                # scope labels: no count / tree check
    assert dm.rule_coll(c, b)["pick"] == "collective_trim"
    assert dm._p6_shape("f32[256,2,8192]") and not dm._p6_shape("bf16[256,2,8192]") and not dm._p6_shape(None)
    assert dm._p6_shape("f32[1024,2,8192]", 1024) and not dm._p6_shape("f32[256,2,8192]", 1024)


def test_decide_moe_layers_matches_config():
    from ergo_tpu.config import ModelConfig
    dm = _script("scripts/perf/prefill_m0_decide.py", "pm0_decide_layers")
    m = ModelConfig()
    assert dm.MOE_LAYERS == sum(m.is_moe(i) for i in range(m.num_hidden_layers)) == 63


def test_pm0_r2_recorded_post_hoc():
    """DR#1 (track P6 review): the pm0 R2 'fire' came from a rule written after the trace was seen -> m0_p6.json
    records it post-hoc (provisional collective_trim), picks stay R1's cp256_bucket."""
    dm = _script("scripts/perf/prefill_m0_decide.py", "pm0_decide_rec")
    d = ROOT / "results/2026-12-04-pm0"
    ld = lambda n: json.loads((d / n).read_text(encoding="utf-8"))  # noqa: E731
    r = dm.decide(ld("rank0/gate-prefill_bench.rank0.json"), ld("p0c_prefill.json"), ld("coll_prefill_p6.json"))
    assert r["picks"] == ["cp256_bucket"] and r["provisional"] == ["collective_trim"]
    assert r["R2_collectives"]["post_hoc"] and abs(r["R2_collectives"]["share_wire"] - 0.15715) < 1e-4
    assert ld("m0_p6.json") == json.loads(json.dumps(r))


# ------------------------------------------------------------------------------------------------ TINY runs
@pytest.mark.slow
def test_prefill_bench_tiny_loop_profile_routes(tiny, tmp_path):
    xb = _script("scripts/perf/xprof_breakdown.py", "pm0_xprof_breakdown")
    progs = tiny["programs"]
    before_keys = sorted(progs.prefill)
    before_compiled = sorted(progs.compiled_programs())
    gate = dict(LOOSE, cps=[32, 64], starts=[0, 32], n_list=[1, 2], reps=3, warmups=1, profile=True,
                profile_calls=2, profile_min_free_bytes=0)
    res = _pb().run_gate(_ctx(tiny, tmp_path, gate, "pm0-loop"))
    assert res["status"] == "PASS", (res["status"], res.get("invalid_reasons"), res.get("fail_reasons"))
    assert res["kind"] == "measurement" and res["health"] and res["contract_sha"]
    names = [a["name"] for a in res["arms"]]
    assert names == ["cp32@0", "cp64@0", "cp32@32", "cp64@32", "cp64@0/aa", "prod32@0/pipe", "prod32@0"]  # no specoff
    assert res["n_compared"] == res["n_expected"] == 7 * 3
    for a in res["arms"]:
        assert len(a["samples"]) == 3
        if a["kind"] == "prod":
            assert all(len(s["wall_ms"]) == 2 for s in a["samples"]) and a["stats"]["wall_ms_median"] > 0
        elif a["kind"] == "ctx":                      # start > 0: report-only, one chunk after a prefix restore
            assert a["start"] == 32 and all(set(s["t_ms"]) == {"1"} for s in a["samples"])
            assert a["stats"]["report_only"] and a["stats"]["device_est_ms"] is not None
        else:
            assert all(set(s["t_ms"]) == {"1", "2"} for s in a["samples"])
            assert a["stats"]["slope_ms_median"] is not None and "even_odd_spread" in a["stats"]
    assert res["aa"]["arms"] == ["cp64@0", "cp64@0/aa"] and res["aa"]["spread"] is not None
    assert set(res["gate_only_compile_s"]) == {"prefill_loop_32", "prefill_loop_64"}
    d = res["decision"]
    assert set(d["points_ms"]) == {"32", "64"} and "a_over_t_max" in d and d["cp_max"] == 64
    pc = res["prod_check"]
    assert pc["loop_arm"] == "cp32@0" and pc["rel_diff"] is not None and pc["overhead_call_ms"] >= 0
    assert d["overhead_call_ms"] == pc["overhead_call_ms"] and "device" in d
    assert set(res["kv_copies"]) == {"prefill_loop_32", "prefill_loop_64", "prefill_32"}
    assert res["model_line_tags"]["sha"] and res["bars_overridden"] and not res["aux_errors"]
    assert res["model_line_tags"]["p6_shape_rule"]                       # a shape-ruled R2 on this run is not post-hoc
    assert {r["slope_mode_used"] for r in res["table"]} == {"loop", "pipelined", "single_call"}
    rp = res["route_passes"]
    assert rp["tapped_cp"] == 32 and set(rp["by_cp"]) == {"32", "64"}
    moe = [i for i in range(tiny["cfg"].num_layers) if tiny["cfg"].model.is_moe(i)]
    assert sorted(int(k) for k in rp["by_cp"]["32"]["per_layer"]) == moe
    # production programs: same keys, nothing new compiled (Cp arms + taps are gate-only)
    assert sorted(progs.prefill) == before_keys and sorted(progs.compiled_programs()) == before_compiled
    # profile: 2 production chunks, manifest + breakdown on the CPU trace
    man_path = Path(res["xprof_manifest"])
    assert man_path.name == "xprof_manifest-prefill_bench.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    (t,) = man["traces"]
    assert t["arm"] == "prod32" and t["steps"] == 2 and t["tokens"] == 64 and t["counts_ok"]
    out = tmp_path / "p0c.json"
    assert xb.main([str(man_path), "--out", str(out)]) == 0
    e = json.loads(out.read_text(encoding="utf-8"))["entries"][0]
    assert e["backend"] == "cpu" and e["executions_per_core"] == 2 and e["module_re"] == "_prefill_body"
    assert e["per_step_ms"]["MXFP4"] >= 0 and e["module_ms_per_step"] > 0


@pytest.mark.slow
def test_prefill_bench_tiny_pipelined_and_count_fail_closed(tiny, tmp_path):
    gate = dict(LOOSE, cps=[32], starts=[0], n_list=[1, 3], reps=2, warmups=0, slope_mode="pipelined", aa=False,
                prod_call_arm=False, route_counts=False)
    res = _pb().run_gate(_ctx(tiny, tmp_path, gate, "pm0-pipe", mode="gate:ladder"))
    assert res["status"] == "PASS", (res.get("invalid_reasons"), res.get("fail_reasons"))
    assert [a["name"] for a in res["arms"]] == ["cp32@0"] and res["gate_only_compile_s"].keys() == {"prefill_chunk_32"}
    assert res["decision"]["note"].startswith("fewer than 2")
    # a bar the CPU cannot meet -> FAIL, never a silent PASS (A/A on a 1 ms CPU slope)
    gate2 = dict(gate, aa=True, max_aa_spread=0.0, slope_mode="loop")
    res2 = _pb().run_gate(_ctx(tiny, tmp_path, gate2, "pm0-aa"))
    assert res2["status"] == "FAIL" and any("A-vs-A" in r for r in res2["fail_reasons"])
    assert res2["decision"]["pick"] is None
    # loosened bars without allow_bar_override "TINY" -> INVALID (DR#1), never a pick
    gate3 = {k: v for k, v in gate.items() if k != "allow_bar_override"}
    res3 = _pb().run_gate(_ctx(tiny, tmp_path, gate3, "pm0-bars"))
    assert res3["status"] == "INVALID" and any("bars overridden" in r for r in res3["invalid_reasons"])
    assert res3["decision"]["pick"] is None


@pytest.mark.slow
def test_prefill_bench_compile_errors_fallback_and_aux_errors(tiny, tmp_path, monkeypatch):
    """A refused loop program falls back to the pipelined program; a program that cannot compile at all costs only
    its arms (FAIL, no pick) while the other arms run; a route-count error is recorded, never a crash."""
    mod = _pb()
    orig = mod.build_chunk_program
    refuse: dict = {"loop": {64}, "chunk": set()}

    def fake(ctx, cp, *, loop=True, spec_off=False):
        prog = orig(ctx, cp, loop=loop, spec_off=spec_off)
        if int(cp) in refuse["loop" if loop else "chunk"]:
            def boom(*a, **k):
                raise RuntimeError(f"Mosaic: injected compile failure at Cp {cp}")
            prog.compile = boom
        return prog

    def route_boom(*a, **k):
        raise RuntimeError("injected route tap failure")
    monkeypatch.setattr(mod, "build_chunk_program", fake)
    monkeypatch.setattr(mod, "route_counts", route_boom)
    gate = dict(LOOSE, cps=[32, 64], starts=[0], n_list=[1, 2], reps=2, warmups=0, aa=False, route_counts=True)
    res = mod.run_gate(_ctx(tiny, tmp_path, gate, "pm0-fallback"))
    assert res["status"] == "PASS", (res.get("invalid_reasons"), res.get("fail_reasons"))
    used = {r["arm"]: r["slope_mode_used"] for r in res["table"]}
    assert used["cp64@0"] == "pipelined_fallback" and used["cp32@0"] == "loop"
    assert set(res["gate_only_compile_s"]) == {"prefill_loop_64", "prefill_chunk_64", "prefill_loop_32"}
    assert "prefill_loop_64" in res["compile_errors"] and res["warnings"]
    assert res["route_passes"] is None and any("route_counts" in e for e in res["aux_errors"])
    refuse["chunk"] = {64}
    res2 = mod.run_gate(_ctx(tiny, tmp_path, gate, "pm0-compile-fail"))
    # its arms have no samples: n_compared < n_expected seals INVALID (fail_reasons name the compile error)
    assert res2["status"] == "INVALID" and any("cp64@0" in r and "compile failed" in r for r in res2["fail_reasons"])
    by = {a["name"]: a for a in res2["arms"]}
    assert len(by["cp32@0"]["samples"]) == 2 and not by["cp64@0"]["samples"]
    assert res2["decision"]["pick"] is None and res2["n_compared"] < res2["n_expected"]


@pytest.mark.slow
def test_m0_ladder_tiny_ici_plus_prefill_no_live_compile(tiny, tmp_path):
    from ergo_tpu.runtime.worker import load_gate
    spec = {"steps": ["ici_bench", "prefill_bench"], "requires": {},
            "step_overrides": {"ici_bench": {"sizes": [4096], "arms": ["flat", "flat_aa"], "reps": 2, "warmup": 1,
                                             "ppermute_bytes": 0},
                               "prefill_bench": dict(LOOSE, cps=[32, 64], starts=[0], n_list=[1, 2], reps=2,
                                                     warmups=0, route_counts=False)}}
    res = load_gate("ladder").run_gate(_ctx(tiny, tmp_path, spec, "pm0-ladder", mode="gate:ladder"))
    by = {s["step"]: s for s in res["steps"]}
    assert by["prefill_bench"]["status"] == "PASS" and by["prefill_bench"]["live_compiled"] == []
    assert res["live_compiles_in_gating_steps"] == []
    assert by["ici_bench"]["status"] in ("PASS", "FAIL")      # CPU collective numbers mean nothing; it ran


@pytest.mark.slow
def test_prefill_bench_spec_off_arm(tmp_path_factory, tmp_path):
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.engine import Executor
    from tests.model.helpers import make_mesh
    from tests.spec import spec_harness as H
    cfg = H.make_cfg()
    mesh = make_mesh(cfg)
    w = H.weights(cfg, mesh, H.target_state(str(tmp_path_factory.mktemp("pm0_t"))),
                  H.draft_state(str(tmp_path_factory.mktemp("pm0_d"))))
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)
    cp = int(cfg.runtime.prefill_chunks[0])
    gate = dict(LOOSE, cps=[cp], starts=[0], n_list=[1, 2], reps=2, warmups=0, aa=False, prod_call_arm=False,
                route_counts=True, route_prompts=[0])
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1, receipt=None,
               mask=special, channel=None, mode="gate:prefill_bench",
               run={"run_id": "pm0-spec", "gate": gate, "paths": {"run_dir": str(tmp_path / "pm0-spec")}})
    res = _pb().run_gate(ctx)
    assert res["status"] == "PASS", (res.get("invalid_reasons"), res.get("fail_reasons"))
    assert res["spec_on"] and [a["name"] for a in res["arms"]] == [f"cp{cp}@0", f"cp{cp}@0/specoff"]
    assert set(res["gate_only_compile_s"]) == {f"prefill_loop_{cp}", f"prefill_loop_{cp}_specoff"}
    assert "spec_on_minus_off_ms" in res["decision"]
    assert res["route_passes"]["by_cp"][str(cp)]["windows_per_layer"] >= 1
