"""SPEC-DECODE §9 S2 / DR#7 / DR#22: with spec disabled the production prefill / decode programs are byte-identical
(lowered StableHLO text) to the programs before any spec code (golden sha256s recorded at commit 5506174 by
tests/spec/hlo_golden.py), and no SpecConfig / draft field leaks into them. Mutant: a real program change (another
decode_steps_per_call) must change the hash, so the gate can fail.
Glue-bundle GO (2026-12-04): `sha256` is re-recorded at the new production defaults (the four bundle flags ON); the
flags-OFF programs must still equal the pre-flip hashes (`flags_off_sha256`, b4169f1) and the flag-off exact-path
programs the 03503e0 hashes (`exact_sampler_sha256`).
rope_roll GO (2026-12-04, rr1 + rr2): `sha256` / `extra_sha256` / `exact_sampler_default_sha256` re-recorded with
rope_roll ON; rope_roll OFF (bundle ON) must equal the pre-flip hashes (`rope_off_sha256` / `rope_off_extra_sha256`,
ce57c8c); the old-path configs pin rope_roll OFF too, so `flags_off_*` and `exact_sampler_sha256` are unchanged.
Spec-launch pin (rr3-20261204-091250 PASSED -> SPEC_ROPE_ROLL_PIN removed): a spec launch pinned only the four bundle
flags (config.SPEC_BUNDLE_PIN) with rope_roll ON; those programs are pinned by `spec_pin_sha256` /
`spec_pin_extra_sha256` (spec_pin_config), distinct from both flags_off and the defaults. The pin is LIFTED (hop +
svo + svos PASSED): spec launches now compile the defaults (`sha256`); the spec_pin hashes are historical."""
from __future__ import annotations

import dataclasses
import json

import pytest

from ergo_tpu.config import DraftModelConfig, SpecConfig
from ergo_tpu.synthetic.make_ckpt import draft_config_dict
from tests.model.helpers import make_mesh, tiny_dict
from tests.spec.hlo_golden import (GLUE_OFF, GOLDEN, ROPE_OFF, exact_sampler_config, exact_sampler_default_config,
                                   extra_hlo, flags_off_config, production_hlo, rope_off_config, shas,
                                   spec_pin_config, tiny4_config)


@pytest.fixture(scope="module")
def base():
    cfg = tiny4_config()
    mesh = make_mesh(cfg)
    return cfg, mesh, production_hlo(cfg, mesh)


def test_spec_off_programs_match_the_pre_spec_golden(base):
    cfg, _, texts = base
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert cfg.spec == SpecConfig() and not cfg.spec.enabled and cfg.runtime.local_ring_slack == 0
    got = shas(texts)
    assert set(got) == set(golden["sha256"]) == {"prefill[32]", "prefill[64]", "decode[1]", "decode[4]"}
    assert got == golden["sha256"], "production HLO changed with spec disabled"


def test_glue_bundle_flags_off_programs_match_the_pre_go_golden(base):
    """Explicit false selects the old path: TINY4 with the four glue-bundle flags OFF lowers byte-identically to the
    production programs recorded before the default flip; at the defaults (ON) sampler_one_sort changes them (the
    Pallas-MoE-only flags are no-ops on the TINY4 XLA MoE; plan_slots_kernel is integer-only interpret code)."""
    cfg, mesh, texts = base
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert all(getattr(cfg.runtime, k) is True for k in (*GLUE_OFF, *ROPE_OFF))
    off = shas(production_hlo(flags_off_config(), mesh))
    assert off == golden["flags_off_sha256"], "flag-off (old path) production HLO changed"
    assert golden["flags_off_recorded_at_commit"].startswith("b4169f1")
    assert all(off[k] != golden["sha256"][k] for k in off)
    assert shas(extra_hlo(flags_off_config(), mesh)) == golden["flags_off_extra_sha256"]   # check_replicas, score[32]
    assert golden["flags_off_extra_recorded_at_commit"].startswith("b4169f1")


def test_rope_roll_off_programs_match_the_pre_rope_go_golden(base):
    """Explicit rope_roll false selects the old RoPE (reshape-[.., D/2, 2]) form: TINY4 with rope_roll OFF and the
    bundle at its defaults lowers byte-identically to the production programs recorded before the rope_roll default
    flip (ce57c8c); at the defaults (ON) every one of them changes (all run the local-layer RoPE), score[32] and
    check_replicas included."""
    cfg, mesh, texts = base
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert cfg.runtime.rope_roll is True and rope_off_config().runtime.rope_roll is False
    off = shas(production_hlo(rope_off_config(), mesh))
    assert off == golden["rope_off_sha256"], "rope_roll-off (old path) production HLO changed"
    assert golden["rope_off_recorded_at_commit"].startswith("ce57c8c")
    assert all(off[k] != golden["sha256"][k] for k in off)
    off_x = shas(extra_hlo(rope_off_config(), mesh))
    assert off_x == golden["rope_off_extra_sha256"]                                      # check_replicas, score[32]
    assert all(off_x[k] != golden["extra_sha256"][k] for k in off_x)
    assert golden["rope_off_extra_recorded_at_commit"].startswith("ce57c8c")


def test_spec_launch_pin_programs_match_golden(base):
    """The spec bundle pin is LIFTED (hop + svo + svos PASSED, 2026-12-04): a spec launch's runtime is the defaults, so
    its production programs are the `sha256` ones. The former pinned programs (spec_pin_config = GLUE_OFF, rope_roll
    ON) stay pinned by `spec_pin_sha256` / `spec_pin_extra_sha256` as a historical constant, distinct from both the
    flags_off (rope off) and the default (bundle on) programs."""
    from ergo_tpu.config import SPEC_BUNDLE_PIN, apply_spec_bundle_pin
    _, mesh, _ = base
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert SPEC_BUNDLE_PIN == {} and apply_spec_bundle_pin(None, {"enabled": True}) == {}
    rt = spec_pin_config().runtime
    assert {k: getattr(rt, k) for k in (*GLUE_OFF, *ROPE_OFF)} == {**GLUE_OFF, "rope_roll": True}
    got = shas(production_hlo(spec_pin_config(), mesh))
    assert got == golden["spec_pin_sha256"], "historical spec-pin production HLO changed"
    assert golden["spec_pin_recorded_at_commit"].startswith("25ca5c5")
    assert all(got[k] != golden["sha256"][k] and got[k] != golden["flags_off_sha256"][k] for k in got)
    assert shas(extra_hlo(spec_pin_config(), mesh)) == golden["spec_pin_extra_sha256"]   # check_replicas, score[32]
    assert golden["spec_pin_extra_recorded_at_commit"].startswith("25ca5c5")


def test_disabled_spec_fields_do_not_leak(base):
    cfg, mesh, texts = base
    draft = DraftModelConfig.from_hf(draft_config_dict(tiny_dict(4)))
    off = dataclasses.replace(cfg, draft=draft, spec=SpecConfig(enabled=False, k=7, block_causal=False,
                                                                embed_cast="f32", query_rows="k",
                                                                target_layer_ids=draft.target_layer_ids))
    off.validate(device_count=32)
    assert production_hlo(off, mesh) == texts


def test_hlo_gate_mutant_changes_hash(base):
    cfg, mesh, texts = base
    other = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, decode_steps_per_call=4))
    got = production_hlo(other, mesh)
    assert got["decode[1]"] != texts["decode[1]"]


def test_spec_off_score_and_check_replicas_unchanged(base):
    """S2c touched the score and check_replicas bodies (SpecWeights split, draft context in score): spec off, their
    lowered text == the recorded hashes (before S2c: ebc9a44; check_replicas re-recorded at the glue-bundle GO, whose
    plan_slots_kernel runs in its decode MoE; the flag-off text stays pinned by `flags_off_extra_sha256`;
    both re-recorded at the rope_roll GO, the rope_roll-off text pinned by `rope_off_extra_sha256`)."""
    cfg, mesh, _ = base
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert shas(extra_hlo(cfg, mesh)) == golden["extra_sha256"]


@pytest.fixture(scope="module")
def base_off(base):
    return production_hlo(flags_off_config(), base[1])


@pytest.fixture(scope="module")
def exact(base):
    cfg = exact_sampler_config()
    return cfg, production_hlo(cfg, base[1])


def test_exact_sampler_path_programs_match_golden(base_off, exact):
    """sampler-slots review: TINY4 has k = V/C, so sample()'s static exact-path branch (`_needs_exact` argsort +
    gather, exact nucleus cond) is not in `sha256`. At k = 4 < V/C it is lowered, and the flag-off text (all
    track flags off, explicitly since the glue-bundle GO) equals the hashes recorded from the code before
    runtime.sampler_one_sort (03503e0)."""
    cfg, texts = exact
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert cfg.sample_candidates < cfg.model.vocab_size // cfg.chips
    assert not cfg.runtime.sampler_one_sort and not cfg.runtime.plan_slots_kernel and not cfg.runtime.rope_roll
    for k in ("decode[1]", "prefill[32]"):     # the branch is really there: one more argsort call and lax.cond
        assert texts[k].count("call @argsort") == base_off[k].count("call @argsort") + 1, k
        assert texts[k].count("stablehlo.case") > base_off[k].count("stablehlo.case"), k
    assert shas(texts) == golden["exact_sampler_sha256"], "flag-off sample() exact-path HLO changed"
    assert golden["exact_sampler_recorded_at_commit"].startswith("03503e0")


def test_exact_sampler_path_default_programs_match_golden(base, exact):
    """The production defaults (sampler_one_sort ON) at k = 4 < V/C: the exact-path branch is lowered (one more
    lax.cond than TINY4) and the text equals `exact_sampler_default_sha256`; it differs from the flag-off text."""
    cfg = exact_sampler_default_config()
    assert cfg.runtime.sampler_one_sort and cfg.sample_candidates < cfg.model.vocab_size // cfg.chips
    texts = production_hlo(cfg, base[1])
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for k in ("decode[1]", "prefill[32]"):
        assert texts[k].count("stablehlo.case") > base[2][k].count("stablehlo.case"), k
    got = shas(texts)
    assert got == golden["exact_sampler_default_sha256"], "production sample() exact-path HLO changed"
    assert all(got[k] != golden["exact_sampler_sha256"][k] for k in got)


def test_exact_sampler_gate_mutant(base, exact, monkeypatch):
    """must-FAIL mutant: an unstable argsort in the flag-off `_needs_exact` changes the exact-sampler hash, and is
    invisible to the TINY4 golden (the gap the exact_sampler_sha256 pin closes)."""
    import jax.numpy as jnp
    from ergo_tpu.runtime import sampler as smp
    real = smp._needs_exact

    def mutant(vals, lse, kth_max, lane, svals=None):
        if svals is None:
            order = jnp.argsort(-vals, axis=-1, stable=False)
            svals = jnp.take_along_axis(vals, order, axis=-1)
        return real(vals, lse, kth_max, lane, svals=svals)

    monkeypatch.setattr(smp, "_needs_exact", mutant)
    cfg, mesh, texts = base
    assert production_hlo(exact[0], mesh)["decode[1]"] != exact[1]["decode[1]"]
    assert production_hlo(cfg, mesh)["decode[1]"] == texts["decode[1]"]
