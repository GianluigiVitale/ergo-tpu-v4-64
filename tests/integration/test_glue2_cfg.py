"""configs/ladder_glue2.json (track glue2): the A/B of rope_roll + router_onehot ON TOP of the glue bundle. It mirrors
configs/ladder_glue_bundle.json (same prompts, buckets, reps, profile arms, parity settings); only the variants differ:
decode_bench [{}, {}, rope_roll + router_onehot] (A-vs-A on production, which IS the bundle since the 2026-12-04
default flip; the "bundle GO" form of notes/glue2-handover.md TPU step 1 read with production = bundle), variant_parity
of the two-flag variant vs production. The bundle config is NOT modified: its variant_parity takes one variant and its GO rule
(notes/bundle-cfg-handover.md) was pre-registered for exactly that. GO rule: notes/glue2-handover.md.
HISTORICAL since the 2026-12-04 rope_roll default flip (rope_roll-only GO rr1 + rr2): at the new defaults the v2
arm's rope_roll equals production, so the static guards reject this config (and configs/ladder_rope_roll.json); they
stay valid on the base they were registered on (runtime rope_roll false), which is what these tests pin.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.integration.test_glue_bundle_cfg import BUNDLE_FLAGS, tiny_k2  # noqa: F401  (module fixture)

ROOT = Path(__file__).resolve().parents[2]
NEW_FLAGS = ("rope_roll", "router_onehot")


def _load(name: str) -> dict:
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_glue2_config_mirrors_the_bundle_config():
    g2, gb = _load("ladder_glue2.json"), _load("ladder_glue_bundle.json")
    bundle = {k: True for k in BUNDLE_FLAGS}
    new = {k: True for k in NEW_FLAGS}
    db, vp = g2["step_overrides"]["decode_bench"], g2["step_overrides"]["variant_parity"]
    # production defaults ARE the bundle since the glue-bundle default flip (2026-12-04): A-vs-A on production
    from ergo_tpu.config import RuntimeConfig
    assert all(getattr(RuntimeConfig(), k) is True for k in BUNDLE_FLAGS)
    assert db["variants"] == [{}, {}, new]
    assert vp["variant"] == new and vp["control_variant"] == {"mxfp8_act": False}
    assert db["noop_per_flag"] is True and db["profile_arms"] == ["b6/v0", "b6/v2"]
    # everything else is the bundle config, byte for byte (same prompts, buckets, reps, sampling rows, ...)
    strip = lambda g: {k: v for k, v in g.items() if k not in ("_note", "step_overrides")}  # noqa: E731
    assert strip(g2) == strip(gb)
    dbb, vpb = gb["step_overrides"]["decode_bench"], gb["step_overrides"]["variant_parity"]
    assert {k: v for k, v in db.items() if k != "variants"} == {k: v for k, v in dbb.items() if k != "variants"}
    assert {k: v for k, v in vp.items() if k != "variant"} == {k: v for k, v in vpb.items() if k != "variant"}
    assert dbb["variants"] == [{}, {}, bundle] and vpb["variant"] == bundle      # the bundle config is untouched


HISTORICAL = ("ladder_glue2.json", "ladder_rope_roll.json")


@pytest.mark.parametrize("name", HISTORICAL)
def test_historical_rope_roll_configs_preflight(name):
    """Valid on their registration base (rope_roll false); rejected at the post-flip defaults (rope_roll no-op)."""
    from ergo_tpu.runtime.worker import GateUnavailable, gate_preflight, load_gate
    assert "HISTORICAL" in _load(name)["_note"]
    run = {"runtime": {"compile_census_skip": ["kv_copy"], "rope_roll": False}, "gate": _load(name)}
    gate_preflight(load_gate("ladder"), run)
    with pytest.raises(GateUnavailable, match="rope_roll"):
        gate_preflight(load_gate("ladder"), {"runtime": {"compile_census_skip": ["kv_copy"]}, "gate": _load(name)})


@pytest.mark.parametrize("name", HISTORICAL)
def test_static_guard_on_the_historical_arms(name):
    from ergo_tpu.config import RuntimeConfig
    from ergo_tpu.runtime.worker import load_gate
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    db = load_gate("decode_bench")
    variants = _load(name)["step_overrides"]["decode_bench"]["variants"]
    assert RuntimeConfig().rope_roll is True                     # default ON since the rope_roll GO
    db.check_variants_static(RuntimeConfig.from_json(dict(TINY_RUNTIME, rope_roll=False)), variants, 4)
    with pytest.raises(ValueError, match="rope_roll|no-op"):
        db.check_variants_static(RuntimeConfig.from_json(dict(TINY_RUNTIME)), variants, 4)


def test_spec_rope_roll_config_is_historical_after_rr3():
    """configs/ladder_spec_variant_parity_rope_roll.json (rr2, then rr3 under the spec pin; historical): a spec launch
    pinned rope_roll false (the former config.SPEC_ROPE_ROLL_PIN) until rr3-20261204-091250 PASSED; the pin is
    removed, so a spec launch now gets rope_roll at its default (ON) and the {rope_roll: true} variant equals the run's
    production (re-running rr3 needs an explicit runtime rope_roll false, which the pin merge keeps)."""
    from ergo_tpu import config
    from ergo_tpu.config import RuntimeConfig, apply_spec_bundle_pin
    g = _load("ladder_spec_variant_parity_rope_roll.json")
    assert "HISTORICAL" in g["_note"] and "rr3-20261204-091250" in g["_note"]
    var = g["step_overrides"]["variant_parity"]["variant"]
    assert var.get("rope_roll") is True and RuntimeConfig().rope_roll is True
    assert not hasattr(config, "SPEC_ROPE_ROLL_PIN")
    assert "rope_roll" not in apply_spec_bundle_pin({}, {"enabled": True})
    assert apply_spec_bundle_pin({"rope_roll": False}, {"enabled": True})["rope_roll"] is False


@pytest.mark.slow
def test_each_new_flag_changes_the_lowered_decode(tiny_k2):  # noqa: F811
    """noop_per_flag: rope_roll and router_onehot each change the lowered TINY decode on their own (DR#22). Since the
    rope_roll default flip its non-production value is False (the old RoPE form)."""
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    sp = db.resolve_spec({"variants": [{}, {"rope_roll": False, "router_onehot": True}], "noop_per_flag": True})
    assert db.variant_noops(tiny_k2, sp, db.variant_programs(tiny_k2, sp["variants"]), {1: [1, 4]}) == []


class _Mem:
    def __init__(self, io: int, temp: int, code: int):
        self.argument_size_in_bytes, self.output_size_in_bytes, self.alias_size_in_bytes = io, 0, 0
        self.temp_size_in_bytes, self.generated_code_size_in_bytes = temp, code


class _Exe:
    def __init__(self, io: int, temp: int, code: int):
        self._m = _Mem(io, temp, code)

    def memory_analysis(self):
        return self._m


class _Progs:
    def __init__(self, exes: dict):
        self._exes = exes

    def compiled_programs(self) -> dict:
        return dict(self._exes)


def _fake_ctx_and_vprogs(variants: list[dict]):
    """glue2-shaped decode_bench state: production programs in ctx (startup decode + the bench's prefill chunk, the
    largest temp) and one in-process program set per variant ({} -> the production programs, as variant_programs)."""
    from types import SimpleNamespace
    rt = SimpleNamespace(hbm_usable_bytes=10 ** 12, hbm_headroom_bytes=0)
    prod = _Progs({"decode_b1": _Exe(100, 10, 1), "decode_b16": _Exe(100, 20, 1), "prefill_c1024": _Exe(100, 900, 1)})
    ctx = {"cfg": SimpleNamespace(runtime=rt), "programs": prod}
    vprogs = [(ctx["cfg"], prod) if not v else (ctx["cfg"], _Progs({"decode_b1": _Exe(100, 11, 2),
                                                                     "decode_b16": _Exe(100, 21, 2)}))
              for v in variants]
    return ctx, vprogs


def test_hbm_after_counts_production_programs_when_no_variant_is_production():
    """Review (glue2, med): the glue2 arms are all non-empty (A-vs-A on the bundle), so vprogs never holds
    ctx["programs"]; the post-step HBM sum must still count the resident production executables (prefill temp, code),
    and a variant's programs must never be filed under production names."""
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    # all-non-empty arms (the pre-flip glue2 form; the config now has {} arms since production = bundle)
    bundle = {k: True for k in BUNDLE_FLAGS}
    ctx, vprogs = _fake_ctx_and_vprogs([bundle, bundle, dict(bundle, **{k: True for k in NEW_FLAGS})])
    out = db.hbm_after(ctx, vprogs)
    assert out.get("available") is True, out
    progs = set(out["programs"])
    assert {"prod/decode_b1", "prod/decode_b16", "prod/prefill_c1024"} <= progs
    assert {f"v{i}/decode_b{b}" for i in range(3) for b in (1, 16)} <= progs
    assert "decode_b1" not in progs and len(progs) == 9
    assert out["temp_max"] == 900 and out["code_sum"] == 3 * 1 + 6 * 2


def test_hbm_after_production_variant_counted_once():
    """A {} arm is the production program set itself: filed once, under prod/, never twice (dedup by identity)."""
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    ctx, vprogs = _fake_ctx_and_vprogs([{}, {}, {k: True for k in BUNDLE_FLAGS}])
    out = db.hbm_after(ctx, vprogs)
    assert sorted(out["programs"]) == ["prod/decode_b1", "prod/decode_b16", "prod/prefill_c1024",
                                       "v2/decode_b1", "v2/decode_b16"]
    assert out["code_sum"] == 3 * 1 + 2 * 2


def _tiny_cfg():
    from tests.model.helpers import tiny_config, tiny_dict
    return tiny_config(tiny_dict(4), (8, 4))


def test_rope_probe_runs_only_for_rope_roll_arms():
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    assert db.rope_probe_needed(_load("ladder_glue2.json")["step_overrides"]["decode_bench"]["variants"])
    assert not db.rope_probe_needed(_load("ladder_glue_bundle.json")["step_overrides"]["decode_bench"]["variants"])


def test_rope_roll_probe_clean_on_this_backend():
    """Review (glue2, med): the TPU-side check of the lane-table RoPE. On CPU it must pass at the glue2 buckets + a
    prefill-sized T: no dot / convolution in the compiled standalone rope, bitwise vs the production form."""
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    cfg = _tiny_cfg()
    rec, fails = db.rope_roll_probe(cfg, [1, 6, 16, 64])
    assert fails == [], fails
    assert len(rec["rows"]) == 4 * len({cfg.q_per_chip, 1})
    assert all(r["dot_or_conv"] == [] and r["f32_mismatch"] == 0 and r["bf16_mismatch"] == 0 for r in rec["rows"])


def test_rope_roll_probe_catches_a_onehot_dot_lane_gather():
    """Mutant: the lane expansion as a one-hot dot (what XLA:TPU might rewrite the constant-index gather into)."""
    import jax.numpy as jnp
    import numpy as np
    from ergo_tpu.model import layers as L
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")
    cfg = _tiny_cfg()
    half = cfg.model.head_dim // 2
    onehot = jnp.asarray((np.arange(2 * half)[None, :] // 2 == np.arange(half)[:, None]).astype(np.float32))

    def impl(x, c, s, p):
        def lanes(t):
            return jnp.dot(jnp.take(t, p, axis=0, mode="clip"), onehot, precision="highest")
        return L.rope_interleaved_lanes(L.up(x), lanes(c), lanes(s))
    _, fails = db.rope_roll_probe(cfg, [6], impl=impl)
    assert any("rewritten into a contraction" in f for f in fails), fails


def test_rope_roll_probe_catches_a_non_bitwise_form():
    """Mutant: a wrong-partner roll at the even lanes: the probe must report a bitwise mismatch."""
    import jax.numpy as jnp
    from ergo_tpu.model import layers as L
    from ergo_tpu.runtime.worker import load_gate
    db = load_gate("decode_bench")

    def impl(x, c, s, p):
        cl, sl = L.rope_lane_tables(c, s, p)
        xf = L.up(x)
        cc, ss = cl[:, None, :], sl[:, None, :]
        return jnp.where(jnp.arange(xf.shape[-1]) % 2 == 0, xf * cc - jnp.roll(xf, 1, axis=-1) * ss,
                         jnp.roll(xf * ss + jnp.roll(xf, -1, axis=-1) * cc, 1, axis=-1))
    _, fails = db.rope_roll_probe(_tiny_cfg(), [6], impl=impl)
    assert any("not bitwise" in f for f in fails), fails
