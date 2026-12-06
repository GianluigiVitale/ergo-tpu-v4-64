"""CC0 (PLAN §2): compile census (f32 reducers, all-gather size, rounding counts, donated state), fatal compile-log
scan, per-program cache hits/misses + miss keys, live compile after ready -> failed (fail closed)."""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from ergo_tpu.runtime import compile as cmp
from ergo_tpu.runtime import hlo_checks as hc
from ergo_tpu.runtime import observe
from tests.runtime.conftest import tiny_cfg

CENSUS_HLO = """
HloModule jit_step, input_output_alias={ {0}: (0, {}, may-alias), {1}: (2, {}, may-alias) }, entry_computation_layout={...}
ENTRY %main {
  %ar.f = f32[4,512]{1,0} all-reduce(%p0), replica_groups=[8,4]<=[32], to_apply=%add
  %ar.i = s32[4]{0} all-reduce(%p1), replica_groups=[8,4]<=[32], to_apply=%add.s32
  %ar.b = bf16[4,512]{1,0} all-reduce(%p2), replica_groups=[8,4]<=[32], to_apply=%add.bf16
  %ars = (bf16[8]{0}, bf16[8]{0}) all-reduce-start(bf16[8]{0} %q), replica_groups=[8,4]<=[32], to_apply=%add.bf16
  %ag.small = f32[32,4]{1,0} all-gather(f32[1,4]{1,0} %x), replica_groups=[1,32]<=[32], dimensions={0}
  %ag.big = bf16[4096,1024]{1,0} all-gather(bf16[2048,1024]{1,0} %w), replica_groups=[16,2]<=[32], dimensions={0}
  %rp.1 = f32[4]{0} reduce-precision(%a), exponent_bits=8, mantissa_bits=7
  %rp.2 = f32[4]{0} reduce-precision(%b), exponent_bits=8, mantissa_bits=7
  %cv.1 = bf16[4]{0} convert(%rp.1)
}
"""


def test_census_reducers_allgather_rounding_alias_parse():
    s = hc.collective_summary(CENSUS_HLO)
    d = {x["name"]: x for x in s}
    assert d["ar.f"]["dtypes"] == ("f32",) and d["ar.i"]["dtypes"] == ("s32",) and d["ars"]["dtypes"] == ("bf16",)
    with pytest.raises(hc.HloAdmissionError, match="ar.b.*ars|2 non-f32"):
        hc.check_reducer_dtypes(s)                                     # bf16 reducers (sync + async) -> FAIL
    hc.check_reducer_dtypes([d["ar.f"], d["ar.i"]])                    # f32 + integer reducers pass
    with pytest.raises(hc.HloAdmissionError, match="ag.big"):
        hc.check_all_gather_bytes(s)                                   # 2048x1024 bf16 = 4 MiB operand
    hc.check_all_gather_bytes([d["ag.small"]])
    counts = hc.count_ops(CENSUS_HLO)
    assert counts == {"reduce-precision": 2, "convert": 1}
    hc.check_op_counts(counts, {"reduce-precision": 2, "convert": (1, 3)})
    hc.check_op_counts(counts, {"reduce-precision": {"min": 2}})
    with pytest.raises(hc.HloAdmissionError, match="reduce-precision"):
        hc.check_op_counts(counts, {"reduce-precision": {"min": 3}})   # a dropped rounding (DR#10) -> FAIL
    assert hc.aliased_params(CENSUS_HLO) == [0, 2] and hc.aliased_params("HloModule m\n") == []
    c = hc.census(CENSUS_HLO)
    assert c["reducer_dtypes"] == ["bf16", "f32", "s32"] and c["max_all_gather_bytes"] == 4 << 20
    assert c["aliased_params"] == 2 and c["ops"]["reduce-precision"] == 2
    hc.check_compile_log("I1203 ok\nW1203 something else\n")
    with pytest.raises(hc.HloAdmissionError, match="Involuntary"):
        hc.check_compile_log("W1203 spmd_partitioner.cc:613] Involuntary full rematerialization. The compiler ...")
    hc.check_donation(4096, 4096, n_aliased=1, n_donated=1)
    with pytest.raises(hc.HloAdmissionError, match="donation"):
        hc.check_donation(0, 4096)


def _mesh32():
    return Mesh(np.array(jax.devices()[:32]).reshape(8, 4), ("expert", "feature"))


def _psum_program(dtype):
    mesh = _mesh32()

    def body(x):
        return jax.lax.psum(x, "feature")
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=P("expert", "feature"), out_specs=P("expert", None),
                              check_vma=False))
    arg = jax.ShapeDtypeStruct((64, 128), dtype, sharding=NamedSharding(mesh, P("expert", "feature")))
    return f, arg


class _Mutated:
    """Compiled-executable stand-in whose optimized HLO text is mutated (XLA:CPU upcasts a bf16 psum to an f32
    all-reduce, so the TPU failure mode, a bf16 reducer, is injected into the text)."""

    def __init__(self, fn, mutate):
        self.fn, self.mutate = fn, mutate

    def lower(self, *a):
        low = self.fn.lower(*a)
        mutate = self.mutate

        class C:
            def __init__(self, c):
                self.c = c

            def memory_analysis(self):
                return self.c.memory_analysis()

            def as_text(self):
                return mutate(self.c.as_text())

        class L:
            def as_text(self):
                return low.as_text()

            def compile(self):
                return C(low.compile())
        return L()


def _bf16_reducers(text):
    return "\n".join(ln.replace("f32[", "bf16[") if " all-reduce(" in ln or "all-reduce-start(" in ln else ln
                     for ln in text.splitlines())


def test_census_reducer_mutant_fails_at_compile():
    cfg = tiny_cfg()
    f, arg = _psum_program(jnp.float32)
    cmp.compile_program("psum_f32", f, arg, cfg=cfg, census={"collectives": {"all-reduce": 1}})
    with pytest.raises(cmp.AdmissionError, match="non-f32 floating reducer"):
        cmp.compile_program("psum_bf16", _Mutated(f, _bf16_reducers), arg, cfg=cfg, census={})
    cmp.compile_program("psum_bf16_unasserted", _Mutated(f, _bf16_reducers), arg, cfg=cfg)   # recorded only
    with pytest.raises(cmp.AdmissionError, match="all-reduce: expected 2"):
        cmp.compile_program("psum_count", f, arg, cfg=cfg, census={"collectives": {"all-reduce": 2}})


def test_census_undonated_state_mutant_fails(tmp_path):
    cfg = tiny_cfg()
    state = jnp.zeros((256, 1024), jnp.float32)                              # 1 MiB "KV state"
    x = jnp.ones((256, 1024), jnp.float32)
    rec = observe.Receipt("run-cc0", 0, tmp_path)
    good = jax.jit(lambda st, v: st + v, donate_argnums=0)
    cmp.compile_program("step_donated", good, state, x, cfg=cfg, receipts=rec, census={"donated_args": (0,)})
    info = rec.data["programs"]["step_donated"]
    assert info["census"]["donated"]["bytes"] == 1 << 20 and "donated_args" in info["census"]["asserted"]
    assert info["cache"]["misses"] >= 0 and "hits" in info["cache"]
    bad = jax.jit(lambda st, v: st + v)                                      # state not donated -> copy
    with pytest.raises(cmp.AdmissionError, match="donation census"):
        cmp.compile_program("step_copied", bad, state, x, cfg=cfg, census={"donated_args": (0,)})


class _FakeFn:
    """A jitted-function stand-in whose compile writes a compiler line into this process's TPU_LOG_DIR glog file."""

    def __init__(self, fn, log, line):
        self.fn, self.log, self.line = fn, log, line

    def lower(self, *a):
        low = self.fn.lower(*a)
        outer = self

        class L:
            def as_text(self):
                return low.as_text()

            def compile(self):
                with open(outer.log, "a", encoding="utf-8") as fh:
                    fh.write(outer.line + "\n")
                return low.compile()
        return L()


def test_fatal_compile_log_line_fails_the_program(tmp_path, monkeypatch):
    cfg = tiny_cfg()
    monkeypatch.setenv("TPU_LOG_DIR", str(tmp_path))
    log = tmp_path / f"tpu_driver.host.user.log.WARNING.20261203-000000.{os.getpid()}"
    log.write_text("W1203 old Involuntary full rematerialization from an earlier compile\n", encoding="utf-8")
    other = tmp_path / "tpu_driver.host.user.log.WARNING.20261203-000000.1"           # another process: ignored
    f = jax.jit(lambda a: a * 3)
    cmp.compile_program("ok", _FakeFn(f, other, "Involuntary full rematerialization"), jnp.ones((4,)), cfg=cfg)
    cmp.compile_program("ok2", _FakeFn(f, log, "I1203 fine"), jnp.ones((4,)), cfg=cfg)  # old line: before compile
    with pytest.raises(cmp.AdmissionError, match="Involuntary"):
        cmp.compile_program("remat", _FakeFn(f, log, "W1203 spmd_partitioner.cc:652] Involuntary full "
                                             "rematerialization. The compiler was not able to go from sharding"),
                            jnp.ones((4,)), cfg=cfg)


def test_cache_hits_misses_and_miss_keys_per_program(tmp_path):
    cfg = tiny_cfg()
    old = (jax.config.jax_compilation_cache_dir, jax.config.jax_explain_cache_misses)
    cmp.install_compile_watch(observe.Metrics())
    try:
        assert cmp.configure_compile_cache(str(tmp_path / "jax-cache-abc")) and jax.config.jax_explain_cache_misses
        from jax._src import compilation_cache as cc
        cc.reset_cache()
        rec = observe.Receipt("run-cache", 0, tmp_path)
        f = jax.jit(lambda a: jnp.sin(a) * 7.25 + 0.5)
        cmp.compile_program("p", f, jnp.ones((16,)), cfg=cfg, receipts=rec)
        first = rec.data["programs"]["p"]["cache"]
        assert first["hits"] == 0 and first["misses"] == 1 and first["miss_keys"]
        assert "with key" in first["miss_keys"][0]
        jax.clear_caches()                                                  # in-memory caches: next = disk hit
        cmp.compile_program("p", f, jnp.ones((16,)), cfg=cfg, receipts=rec)
        second = rec.data["programs"]["p"]["cache"]
        assert second["hits"] == 1 and second["misses"] == 0 and second["miss_keys"] == []
    finally:
        jax.config.update("jax_compilation_cache_dir", old[0])
        jax.config.update("jax_explain_cache_misses", old[1])
        from jax._src import compilation_cache as cc
        cc.reset_cache()


def test_live_compile_after_ready_fails_closed():
    cmp.install_compile_watch(observe.Metrics())
    seen = []
    try:
        cmp.mark_ready()                                                    # default: alarm only
        jax.jit(lambda a: a * 11.5)(jnp.ones((3,))).block_until_ready()
        assert cmp.live_compile_failure() is None
        cmp.mark_ready(fail_on_live_compile=True, on_live_compile=seen.append)
        jax.jit(lambda a: a * 12.5 - 1)(jnp.ones((5,))).block_until_ready()
        reason = cmp.live_compile_failure()
        assert reason and "live compile after ready" in reason and seen == [reason]
        jax.jit(lambda a: a * 13.5 - 2)(jnp.ones((7,))).block_until_ready()
        assert seen == [reason]                                             # reported once
    finally:
        cmp._reset_watch_for_tests()
    assert cmp.live_compile_failure() is None


def test_async_combined_bf16_reducer_and_unparsed_dtypes_fail_closed():
    """review:0 #1: an async combined all-reduce with untyped operands must report every tuple element's dtype, and a
    reducer whose dtypes cannot be parsed must not pass the f32-only rule."""
    hlo = ("ENTRY %m {\n"
           "  %ars.c = (f32[8]{0}, bf16[8]{0}) all-reduce-start(%a, %b), replica_groups=[8,4]<=[32], to_apply=%add\n"
           "}\n")
    s = hc.collective_summary(hlo)
    assert s[0]["dtypes"] == ("bf16", "f32")
    with pytest.raises(hc.HloAdmissionError, match="ars.c"):
        hc.check_reducer_dtypes(s)
    with pytest.raises(hc.HloAdmissionError, match="no dtypes"):
        hc.check_reducer_dtypes([{"kind": "all-reduce", "name": "ar.x", "dtypes": ()}])
