"""configs/ladder_glue_bundle.json (track bundle-cfg): the A/B of the glue-lever bundle. decode_bench b 1/6/16 with
variants [{}, {}, {every bundle flag ON}] (production twice = A-vs-A, then the bundle), xprof of b6/v0 and b6/v2, then
variant_parity (bitwise, LAST) on the same bundle. The bundle flags are added by other tracks: until every one exists
in RuntimeConfig / KernelConfig the full preflight is skipped, the rest of the config is still validated with a known
layout-neutral stand-in flag, and the guard that refuses an unknown flag is shown to fire. GO rule: notes/bundle-cfg-
handover.md (pre-registered before any data).

GO (glue3np-20261204-015533): the four flags default ON since 2026-12-04. The config stays as the record of the GO
run: it replays only on a runtime that pins the four flags OFF (the production of that run); on the new defaults its
bundle variant is the production runtime and the preflight refuses it as a no-op (DR#22)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_FLAGS = ("mxfp8_input_kernel", "moe_row_gather", "sampler_one_sort", "plan_slots_kernel")
STAND_IN = {"kv_take_fast": True}          # an existing layout-neutral, value-neutral flag (audit #7)


def _gate() -> dict:
    return json.loads((ROOT / "configs" / "ladder_glue_bundle.json").read_text(encoding="utf-8"))


def _known_flags() -> set[str]:
    from ergo_tpu.config import KernelConfig, RuntimeConfig
    return {f.name for f in dataclasses.fields(RuntimeConfig)} | {f.name for f in dataclasses.fields(KernelConfig)}


def _with_variant(gate: dict, variant: dict) -> dict:
    g = json.loads(json.dumps(gate))
    db, vp = g["step_overrides"]["decode_bench"], g["step_overrides"]["variant_parity"]
    db["variants"][2] = dict(variant)
    vp["variant"] = dict(variant)
    return g


def test_bundle_config_shape():
    gate = _gate()
    assert gate["steps"] == ["decode_bench", "variant_parity"] and gate["requires"] == {}
    db, vp = gate["step_overrides"]["decode_bench"], gate["step_overrides"]["variant_parity"]
    bundle = {k: True for k in BUNDLE_FLAGS}
    assert db["variants"] == [{}, {}, bundle]                     # names exactly as the lever tracks add them
    assert db["b_list"] == [1, 6, 16] and db["R"] == [] and db["n_pair"] == [4, 16] and db["reps"] == 10
    assert db["profile"] is True and db["profile_arms"] == ["b6/v0", "b6/v2"]
    assert vp["variant"] == bundle and vp["control_variant"] == {"mxfp8_act": False}
    assert vp["buckets"] == [1, 16] and vp["permute_lanes"] is True and vp["n_new"] == 32
    # same prompts as the kv-take / mxfp8 A/B ladders (the bench text is not a new variable)
    kvt = json.loads((ROOT / "configs" / "ladder_kvtake.json").read_text(encoding="utf-8"))
    assert db["bench_prompts"] == kvt["step_overrides"]["decode_bench"]["bench_prompts"]
    assert gate["decode_prompts"] == kvt["decode_prompts"] and gate["_sha_all"] == kvt["_sha_all"]
    # b6 only via this config: the decode_bench defaults are unchanged
    from ergo_tpu.runtime.worker import load_gate
    assert load_gate("decode_bench").DEFAULTS["b_list"] == [1, 16]


def test_bundle_config_preflight_with_stand_in():
    """Everything but the (not yet merged) flags: b6 within batch_lanes, profile arms exist in the plan, variant_parity
    buckets compiled by the production runtime, prompts fit max_seq."""
    from ergo_tpu.runtime.worker import GateUnavailable, gate_preflight, load_gate
    lad = load_gate("ladder")
    g = _with_variant(_gate(), STAND_IN)
    gate_preflight(lad, {"runtime": {"compile_census_skip": ["kv_copy"]}, "gate": g})
    bad = json.loads(json.dumps(g))
    bad["step_overrides"]["decode_bench"]["profile_arms"] = ["b6/v0", "b6/v3"]
    with pytest.raises(GateUnavailable, match="profile_arms"):
        gate_preflight(lad, {"runtime": {"compile_census_skip": ["kv_copy"]}, "gate": bad})


GLUE_OFF = {k: False for k in BUNDLE_FLAGS}


def test_defaults_are_the_go_bundle():
    """The production defaults are the GO'd set: the four bundle flags ON (the ladder's bundle variant, exactly),
    plan_slots_kernel_max_routes 128 and row_gather_dma "row" unchanged; explicit false still loads (old path)."""
    from ergo_tpu.config import Config, KernelConfig, RuntimeConfig
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    rt = RuntimeConfig()
    assert {k: getattr(rt, k) for k in BUNDLE_FLAGS} == _gate()["step_overrides"]["variant_parity"]["variant"]
    assert all(getattr(rt, k) is True for k in BUNDLE_FLAGS)
    assert rt.plan_slots_kernel_max_routes == 128 and KernelConfig().row_gather_dma == "row"
    assert rt.mxfp8_act and rt.mxfp8_fused_epilogue                       # input_kernel_on needs mxfp8_act
    assert all(getattr(Config.load(TINY, **TINY_RUNTIME).runtime, k) is True for k in BUNDLE_FLAGS)
    off = Config.load(TINY, **dict(TINY_RUNTIME, **GLUE_OFF)).runtime
    assert all(getattr(off, k) is False for k in BUNDLE_FLAGS)
    assert RuntimeConfig.from_json(dict(TINY_RUNTIME, **GLUE_OFF)) == off


def test_bundle_config_preflight_full():
    """The real bundle (all flags merged): on the post-GO defaults the bundle variant equals production -> refused as
    a no-op (the guard keeps a stale A/B from reading as "no gain"); on the GO run's production (the four flags pinned
    OFF in the run's runtime) the full preflight passes, so the record replays."""
    from ergo_tpu.runtime.worker import GateUnavailable, gate_preflight, load_gate
    lad = load_gate("ladder")
    assert all(f in _known_flags() for f in BUNDLE_FLAGS)
    run = {"runtime": {"compile_census_skip": ["kv_copy"]}, "gate": _gate()}
    with pytest.raises((GateUnavailable, ValueError), match="no-op"):
        gate_preflight(lad, run)
    gate_preflight(lad, {"runtime": {"compile_census_skip": ["kv_copy"], **GLUE_OFF}, "gate": _gate()})


def test_bundle_parity_covers_all_rows_and_sampling():
    """Review of track bundle-cfg: variant_parity must (1) decode with ALL 16 rows live at b16 (8 prompts cycled,
    fill_lanes; 2 prompts left rows 2..15 of the row-indexing levers uncompared) and (2) compare SAMPLED tokens
    (greedy decode cannot see sampler_one_sort), with a fast-path row and a high-temperature / top_p ~ 1 row that
    takes the exact path. decode_bench lowers every bundle flag alone (noop_per_flag)."""
    gate = _gate()
    db, vp = gate["step_overrides"]["decode_bench"], gate["step_overrides"]["variant_parity"]
    assert db["noop_per_flag"] is True
    assert vp["n_prompts"] == len(gate["decode_prompts"]) == 8 and vp["fill_lanes"] is True
    from ergo_tpu.runtime.worker import load_gate
    m = load_gate("variant_parity")
    assert m.bucket_rows(8, 16, True) == [i % 8 for i in range(16)] and m.bucket_rows(8, 1, True) == list(range(8))
    rows = m.resolve(vp, None)["sample"]
    assert any(r["top_p"] < 1 and r["temperature"] <= 1 for r in rows)              # fast path
    assert any(r["top_p"] >= 0.99 and r["temperature"] >= 4 for r in rows)          # exact path
    for bad in ([{"temperature": 0.0, "top_p": 0.9}], [{"temperature": 1.0, "top_p": 0.0}], [{"temp": 1.0}],
                {"temperature": 1.0}):
        with pytest.raises(ValueError, match="sample"):
            m.resolve(dict(vp, sample=bad), None)


def test_noop_per_flag_static_guard():
    """A bundle key that equals the production value is refused at preflight (check_variants_static)."""
    from ergo_tpu.config import RuntimeConfig
    from ergo_tpu.runtime.worker import load_gate
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    db = load_gate("decode_bench")
    rt = RuntimeConfig.from_json(dict(TINY_RUNTIME, mxfp8_fused_epilogue=False))
    db.check_variants_static(rt, [{}, {"mxfp8_fused_epilogue": True, "kv_take_fast": True}], 4)
    with pytest.raises(ValueError, match="no-op inside the bundle"):
        db.check_variants_static(rt, [{}, {"mxfp8_fused_epilogue": True, "mxfp8_act": rt.mxfp8_act}], 4)


# ------------------------------------------------------------------------------------------------ TINY, on devices
FUSED = {"mxfp8_fused_epilogue": True}      # a bitwise-neutral variant of the TINY production (fused epilogue off)


@pytest.fixture(scope="module")
def tiny_k2(tmp_path_factory):
    """TINY (4 layers) with sample_candidates_per_chip = 2 (64 of 512 candidates): unlike the default TINY (k = V/C,
    the exact path is statically absent) a wide nucleus takes the sampler's exact path, as on the pod."""
    import numpy as np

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
    ckpt = make_checkpoint(tmp_path_factory.mktemp("glue_ckpt"), cfg_d, seed=0, profile="stable")
    cfg = Config.load(cfg_d, **dict(TINY_RUNTIME, kernels=kernels("xla"), mxfp8_fused_epilogue=False,
                                    sample_candidates_per_chip=2))
    assert cfg.sample_candidates == 2 < cfg.model.vocab_size // cfg.chips
    mesh = fake_mesh(cfg)
    src = LocalFileSource(ckpt)
    w = load_weights(cfg, mesh, src)
    special = np.zeros(cfg.model.vocab_size, bool)
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    ex = Executor(cfg, mesh, progs, w)
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1, receipt=None,
                source=src, tokenizer=None, mask=special, channel=None, cfg_d=cfg_d)


def _ctx(t, tmp_path, gate, run_id):
    run = {"run_id": run_id, "model": {"config": t["cfg_d"]}, "gate": gate, "paths": {"run_dir": str(tmp_path / run_id)}}
    return dict({k: v for k, v in t.items() if k != "cfg_d"}, run=run)


FAST = {"temperature": 0.05, "top_p": 0.3, "seed": 7}       # sharp + small nucleus: the candidate (fast) path
EXACT = {"temperature": 8.0, "top_p": 0.99, "seed": 9}      # flat + wide nucleus: the exact path


@pytest.mark.slow
def test_variant_parity_rows_and_sampling_mutants(tiny_k2, tmp_path, monkeypatch):
    """variant_parity on TINY (B = 4): the FUSED variant PASSES with all rows live and sampled rows compared. Variant-
    only mutants (keyed on the variant's cfg at trace time, so production is untouched):
      row:    the LAST decode row's token +1. Rows 2..3 are dead with 2 prompts: PASS without fill_lanes (the blind spot
              of the review), FAIL with fill_lanes on that row.
      sample: every temperature > 0 row +1 (a sampler-only change, as sampler_one_sort could make): greedy PASSES,
              `sample` FAILS on the sampled rows only.
      exact:  the exact-path token +1: the FAST row PASSES (never exact), the EXACT row FAILS (it takes the exact
              path: the bundle config's high-temperature row is not decorative)."""
    import jax.numpy as jnp

    from ergo_tpu.runtime import gates as G
    from ergo_tpu.runtime import sampler as smp
    from ergo_tpu.runtime.worker import load_gate
    vp = load_gate("variant_parity")
    V = tiny_k2["cfg"].model.vocab_size
    mode = {"m": None, "variant": False}
    orig_sample, orig_exact = smp.sample, smp._sample_exact

    def sample(logits, consts, lane, key_pos, *, cfg):
        mode["variant"] = bool(cfg.runtime.mxfp8_fused_epilogue)
        tok = orig_sample(logits, consts, lane, key_pos, cfg=cfg)
        if mode["variant"] and mode["m"] == "row" and tok.shape[0] > 1:
            tok = tok.at[-1].set((tok[-1] + 1) % V)
        if mode["variant"] and mode["m"] == "sample":
            tok = jnp.where(lane.temperature > 0, (tok + 1) % V, tok)
        return tok

    def exact(z, lse, lane, key_pos):
        tok = orig_exact(z, lse, lane, key_pos)
        return (tok + 1) % V if mode["variant"] and mode["m"] == "exact" else tok

    monkeypatch.setattr(smp, "sample", sample)
    monkeypatch.setattr(smp, "_sample_exact", exact)
    prompts = [G.default_prompt(V, 20, 11), G.default_prompt(V, 27, 12)]
    base = {"variant": FUSED, "prompts": prompts, "n_new": 8, "permute_lanes": True}

    res = vp.run_gate(_ctx(tiny_k2, tmp_path, dict(base, fill_lanes=True, sample=[FAST, EXACT]), "ok"))
    assert res["status"] == "PASS", (res["invalid_reasons"], [r for r in res["decode"] + res["sample"]
                                                              if not r["equal"]][:2])
    assert res["n_compared"] == res["n_expected"] == 2 + 2 * (2 + 4) and res["sample_aa"]["equal"]
    assert [r["prompt"] for r in res["decode"] if r["bucket"] == 4] == [0, 1, 0, 1]
    s4 = [r for r in res["sample"] if r["bucket"] == 4]
    assert [r["sampling"]["seed"] for r in s4] == [7, 10, 9, 12]       # row i: sample[i % 2], seed + i
    assert any(r["tokens_production"] != d["tokens_production"] for r, d in
               zip(res["sample"], res["decode"]))                         # sampling really differs from greedy

    mode["m"] = "row"
    res = vp.run_gate(_ctx(tiny_k2, tmp_path, base, "row-blind"))
    assert res["status"] == "PASS"                                         # rows 2..3 never compared
    res = vp.run_gate(_ctx(tiny_k2, tmp_path, dict(base, fill_lanes=True), "row-fill"))
    bad = [(r["bucket"], r["lane"]) for r in res["decode"] if not r["equal"]]
    assert res["status"] == "FAIL" and bad and all(b == 4 and ln >= 2 for b, ln in bad), bad

    mode["m"] = "sample"
    res = vp.run_gate(_ctx(tiny_k2, tmp_path, base, "smp-blind"))
    assert res["status"] == "PASS"                                         # greedy cannot see it
    res = vp.run_gate(_ctx(tiny_k2, tmp_path, dict(base, sample=[FAST]), "smp"))
    assert res["status"] == "FAIL" and all(r["equal"] for r in res["decode"] + res["score"])
    assert not any(r["equal"] for r in res["sample"])

    mode["m"] = "exact"
    res = vp.run_gate(_ctx(tiny_k2, tmp_path, dict(base, sample=[FAST]), "exact-fast"))
    assert res["status"] == "PASS"
    res = vp.run_gate(_ctx(tiny_k2, tmp_path, dict(base, sample=[EXACT]), "exact"))
    assert res["status"] == "FAIL" and not all(r["equal"] for r in res["sample"])


@pytest.mark.slow
def test_noop_per_flag_lowers_each_flag(tiny_k2):
    """decode_bench noop_per_flag: a bundle {FUSED, compile_census_skip} changes the decode (FUSED) but its second key
    alone is a no-op: without noop_per_flag nothing is reported (the review's blind spot), with it that key is."""
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    bundle = dict(FUSED, compile_census_skip=["kv_copy"])
    for per_flag in (False, True):
        sp = db.resolve_spec({"variants": [{}, bundle], "noop_per_flag": per_flag})
        vprogs = db.variant_programs(tiny_k2, sp["variants"])
        fails = db.variant_noops(tiny_k2, sp, vprogs, {1: [1]})
        if not per_flag:
            assert fails == []
        else:
            assert len(fails) == 1 and "compile_census_skip" in fails[0] and "noop_per_flag" in fails[0], fails
    sp = db.resolve_spec({"variants": [{}, dict(FUSED, kv_take_fast=True)], "noop_per_flag": True})
    assert db.variant_noops(tiny_k2, sp, db.variant_programs(tiny_k2, sp["variants"]), {1: [1, 4]}) == []
