"""hlo_checks text parsing, observe (logs/metrics/receipt), compile admission + cache config, worker run.json."""
from __future__ import annotations

import io
import json

import jax
import jax.numpy as jnp
import pytest

from ergo_tpu.runtime import compile as cmp
from ergo_tpu.runtime import hlo_checks as hc
from ergo_tpu.runtime import observe
from tests.runtime.conftest import tiny_cfg

HLO = """
ENTRY %main {
  %p0 = f32[4,512]{1,0} parameter(0)
  %all-reduce.1 = f32[4,512]{1,0} all-reduce(%p0), channel_id=1, replica_groups=mesh['expert'=8,'feature'=4] {'expert','feature'}, use_global_device_ids=true, to_apply=%add
  %all-reduce.2 = f32[4,512]{1,0} all-reduce(%p0), channel_id=2, replica_groups=mesh['expert'=8,'feature'=4] {'feature'}, to_apply=%add
  %ag = (f32[32,4]{1,0}, s32[2]{0}) all-gather-start(%x), replica_groups=[1,32]<=[32], dimensions={0}
  %ag.done = f32[32,4]{1,0} all-gather-done(%ag)
  %rs = bf16[2,512]{1,0} reduce-scatter(%y), replica_groups={{0,1,2,3},{4,5,6,7}}, dimensions={0}
  %copy.3 = bf16[4,128,32]{2,1,0} copy(%cache)
  ROOT %dot.1 = f32[4,4]{1,0} dot(f32[4,8]{1,0} %a, f32[8,4]{1,0} %b), lhs_contracting_dims={1}
}
"""


def test_collective_summary_and_checks():
    s = hc.collective_summary(HLO)
    kinds = [(x["kind"], x["group_size"]) for x in s]
    assert kinds == [("all-reduce", 32), ("all-reduce", 4), ("all-gather", 32), ("reduce-scatter", 4)]
    assert s[0]["bytes"] == 4 * 512 * 4 and s[0]["axes"] == ("expert", "feature") and s[2]["async"]
    hc.check_collectives(s, {("all-reduce", 32): 1, ("all-reduce", 4): 1, "all-gather": 1, "reduce-scatter": 1})
    with pytest.raises(hc.HloAdmissionError):
        hc.check_collectives(s, {("all-reduce", 32): 1})               # others unexpected
    hc.check_collectives(s, {("all-reduce", 32): 1, "allow_other": True})
    assert hc.summarize(s)["all-reduce/32"]["count"] == 1


PAYLOAD_HLO = """
ENTRY %main {
  %rs = bf16[2,512]{1,0} reduce-scatter(%y), replica_groups={{0,1,2,3},{4,5,6,7}}, dimensions={0}
  %rs2 = f32[1,8]{1,0} reduce-scatter(f32[4,8]{1,0} %z), replica_groups=[8,4]<=[32], dimensions={0}
  %ags = (f32[1,4]{1,0}, f32[32,4]{1,0}) all-gather-start(f32[1,4]{1,0} %x), replica_groups=[1,32]<=[32], dimensions={0}
  %ags2 = (f32[1,4]{1,0}, f32[32,4]{1,0}) all-gather-start(%x), replica_groups=[1,32]<=[32], dimensions={0}
  %ag = f32[32,4]{1,0} all-gather(%x), replica_groups=[1,32]<=[32], dimensions={0}
  %rss = ((f32[4,8]{1,0}), f32[1,8]{1,0}) reduce-scatter-start(%z), replica_groups=[8,4]<=[32], dimensions={0}
}
"""


def test_collective_bytes_are_operand_payloads():
    """Review fix: `bytes` = per-chip operand (payload) size for every kind; the result size is kept apart."""
    s = {x["name"]: x for x in hc.collective_summary(PAYLOAD_HLO)}
    assert s["rs"]["bytes"] == 2 * 512 * 2 * 4 and s["rs"]["result_bytes"] == 2 * 512 * 2      # result x group
    assert s["rs2"]["bytes"] == 4 * 8 * 4 and s["rs2"]["bytes_from"] == "operands"
    assert s["ags"]["bytes"] == 16 and s["ags"]["result_bytes"] == 16 + 512                      # not operand+result
    assert s["ags2"]["bytes"] == 16 and s["ags2"]["bytes_from"] == "start tuple[0]"
    assert s["ag"]["bytes"] == 16                                                                # same as async form
    assert s["rss"]["bytes"] == 4 * 8 * 4
    summ = hc.summarize(list(s.values()))
    assert summ["all-gather/32"] == {"count": 3, "bytes": 48, "result_bytes": 528 + 528 + 512}


def test_collective_bytes_on_a_compiled_feature_psum_scatter():
    """CPU-compiled FEATURE psum_scatter of a local f32[4, 8]: payload 128 B (was reported as the 32 B result)."""
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.config import FEATURE
    from tests.runtime.conftest import fake_mesh
    cfg = tiny_cfg()
    mesh = fake_mesh(cfg)
    f = jax.jit(jax.shard_map(lambda x: jax.lax.psum_scatter(x, FEATURE, scatter_dimension=0, tiled=True),
                              mesh=mesh, in_specs=P(), out_specs=P(FEATURE), check_vma=False))
    text = f.lower(jnp.ones((4, 8), jnp.float32)).compile().as_text()
    rs = [x for x in hc.collective_summary(text) if x["kind"] == "reduce-scatter"]
    assert len(rs) == 1 and rs[0]["bytes"] == 4 * 8 * 4, rs
    assert rs[0]["result_bytes"] in (8 * 4, 8 * 4 + 4 * 8 * 4), rs


def test_copy_and_precision_lint():
    with pytest.raises(hc.HloAdmissionError):
        hc.check_no_weight_copies(HLO, ["bf16[4,128,32]"], min_bytes=0)
    hc.check_no_weight_copies(HLO, ["bf16[4,128,64]"], min_bytes=0)
    with pytest.raises(hc.HloAdmissionError):
        hc.check_dot_precision(HLO)                                     # typed f32 dot, no precision
    good = jax.jit(lambda a, b: jnp.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
                                        preferred_element_type=jnp.float32)
                   + jnp.dot(a, b, precision="highest")).lower(jnp.ones((8, 8)), jnp.ones((8, 8))).as_text()
    hc.check_dot_precision(good)
    bad = jax.jit(lambda a, b: jnp.dot(a, b)).lower(jnp.ones((8, 8)), jnp.ones((8, 8))).as_text()
    with pytest.raises(hc.HloAdmissionError):
        hc.check_dot_precision(bad)


def test_compile_program_admission_and_receipt(tmp_path):
    cfg = tiny_cfg()
    rec = observe.Receipt("run-x", 0, tmp_path)
    f = jax.jit(lambda a: a * 2)
    c = cmp.compile_program("double", f, jnp.ones((4,)), cfg=cfg, receipts=rec)
    assert float(c(jnp.ones((4,)))[0]) == 2.0
    assert rec.data["programs"]["double"]["memory"]["available"]
    small = tiny_cfg(activation_reserve_bytes=1)
    g = jax.jit(lambda a: jnp.sort(jnp.exp(a) @ a.T, axis=0).sum())
    with pytest.raises(cmp.AdmissionError):
        cmp.compile_program("big_temp", g, jnp.ones((256, 256)), cfg=small)
    with pytest.raises(cmp.AdmissionError):
        cmp.compile_program("f32dot", jax.jit(lambda a: a @ a), jnp.ones((8, 8)), cfg=cfg)
    p = rec.write()
    assert json.loads(p.read_text())["run_id"] == "run-x"


def test_compile_cache_config(tmp_path, monkeypatch):
    old = jax.config.jax_compilation_cache_dir
    try:
        d = cmp.configure_compile_cache(str(tmp_path / "jc"))
        assert d and jax.config.jax_compilation_cache_dir == d
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
        from jax._src import compiler
        assert getattr(compiler._cache_write, "_ergo_patched", False)
        assert cmp.configure_compile_cache("") is None
    finally:
        jax.config.update("jax_compilation_cache_dir", old)


def test_observe_log_and_metrics():
    buf = io.StringIO()
    observe.configure(rank=3, run_id="rid", stream=buf)
    m = observe.Metrics()
    with observe.PhaseTimer("load", metrics=m):
        pass
    observe.log("hello", x=1)
    lines = [json.loads(x) for x in buf.getvalue().splitlines()]
    assert lines[-1]["event"] == "hello" and lines[-1]["rank"] == 3 and lines[-1]["run_id"] == "rid"
    assert lines[0]["event"] == "phase" and lines[0]["label"] == "M"
    m.inc("ergo_tokens_total", 5)
    m.set("ergo_lanes_busy", 2, b="16")
    text = m.render()
    assert "# TYPE ergo_tokens_total counter" in text and "ergo_tokens_total 5" in text
    assert 'ergo_lanes_busy{b="16"} 2' in text and 'ergo_phase_seconds_count{phase="load"} 1' in text
    observe.configure(stream=None)


def test_worker_build_config_and_paths():
    from ergo_tpu.launcher.launch import make_run
    from ergo_tpu.runtime import worker
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    rt = {k: (list(v) if isinstance(v, tuple) else v) for k, v in TINY_RUNTIME.items()}
    run = json.loads(json.dumps(make_run(commit="ab" * 20, run_id="w1", config=TINY, runtime=rt, layers=4)))
    cfg = worker.build_config(run)
    assert cfg.num_layers == 4 and cfg.runtime.decode_lane_buckets == (1, 4) and cfg.runtime.kernels.interpret
    cfg.validate(32)
    assert worker.run_paths(run)["run_dir"] == "/dev/shm/ergo/runs/w1"
