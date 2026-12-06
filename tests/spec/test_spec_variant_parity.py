"""variant_parity SPEC MODE (scripts/tpu/variant_parity.py `spec: true`, track spec-path-parity 2026-12-04) on CPU:
TINY target + TINY DSpark draft (tests/spec/spec_harness.py), two served K (spec.k_by_ctx 3 / 4), spec lane buckets
(1, 4), spec.sampling on, 32 fake devices.

CPU numbers are not TPU evidence. These prove: the glue bundle (mxfp8_input_kernel, moe_row_gather, sampler_one_sort,
plan_slots_kernel) vs production on the same weights is bitwise equal through spec_decode (tokens of the one-round and
the rounds_per_call call shapes, tau per round, per-call spec_stats, verify logits of rows 0..K of EVERY round of the
probe stream, drafts) for every served K and spec bucket, greedy and sampled rows, with the spec A-vs-A and the
must-FAIL control (mxfp8_act false); variant-only mutants are caught by the field they touch: verify logits of rows
>= 1 perturbed (no token / tau change), a logit fault only in rounds past the first probe call, drafts changed (tokens
unchanged: greedy spec emits the target's argmax chain), and the control does fail; programs.build_programs
(probe_rounds=P) leaves the production spec program unchanged (lowered text).

The harness's XLA MoE path leaves mxfp8_input_kernel and moe_row_gather OFF (both need kernels.moe "pallas"), so the
review (2026-12-04) added a Pallas-MoE fixture (interpret): both flags asserted in effect for the variant, the bundle
PASSES spec_only over K 3 / 4 x b 1 / 4, and realistic variant-only faults in the three MoE flags are caught on the
verify logits only (every argmax-derived field stays equal): an additive qdq error on row K of the T = round_up(K+1, 8)
tile, a moe_row_gather payload row swap at b*(K+1) rows, plan_slots_pallas dropping a row's routes at b*(K+1) rows.

Direction (integration 2026-12-04, after the glue-bundle default flip: the four flags are production defaults): the pod
config compares production (= bundle) against the OLD path (variant = the four flags explicitly false,
configs/ladder_spec_variant_parity.json). The S / SP fixtures below pin production to the old path (OLD_PATH) and run
the bundle as the variant, so the variant-only mutants (keyed on the variant's cfg or on the bundle kernels the old
path never calls; the variant's programs are rebuilt per run, production's are compiled once per module) stay
variant-only; bitwise equality is symmetric. The ladder direction itself (production at the defaults, variant
OLD_PATH) is covered by test_ladder_config_composes (preflight: accepted, the bundle refused as a no-op) and
test_ladder_direction_spec_parity_passes (a spec_only PASS on a default-cfg fixture)."""
from __future__ import annotations

import jax.numpy as jnp
import pytest

from ergo_tpu.runtime import programs as pg
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

BUNDLE = {"mxfp8_input_kernel": True, "moe_row_gather": True, "sampler_one_sort": True, "plan_slots_kernel": True}
OLD_PATH = {k: False for k in BUNDLE}   # explicit false = the old programs (production defaults are the bundle)
TABLE = ((64, 3), (128, 4))           # served K 3 and 4 (launch K = H.K = 4)


def _vp():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("variant_parity")


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    from ergo_tpu.runtime.engine import Executor
    cfg = H.make_cfg(spec_extra={"k_by_ctx": TABLE, "lane_buckets": (1, 4), "max_lanes": 4, "rounds_per_call": 4,
                                 "sampling": True}, **OLD_PATH)      # production = old path, variant = bundle
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("svp_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("svp_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1, receipt=None,
                mask=special, channel=None)


PROMPTS = [H.prompt(21, off=5, step=3), H.prompt(26, off=9, step=7)]
BASE = {"variant": BUNDLE, "prompts": PROMPTS, "n_prompts": 2, "n_new": 8, "spec": True, "spec_n_new": 10,
        "probe_rounds": 2}


def _run(S, tmp_path, run_id, vp=None, **gate):
    ctx = dict(S, run={"run_id": run_id, "gate": dict(BASE, **gate), "spec": {"enabled": True},
                       "paths": {"run_dir": str(tmp_path / run_id)}})
    return (vp or _vp()).run_gate(ctx)


def test_spec_mode_static(S):
    """Preflight: spec mode needs a spec launch; spec_ks must be served K; buckets in spec.lane_buckets; probe_rounds
    within rounds_per_call; spec_only needs spec."""
    vp = _vp()
    rt, sc = S["cfg"].runtime, S["cfg"].spec
    sp = vp.check_static(rt, dict(BASE), sc)
    assert sp["spec_ks"] == [3, 4] and sp["spec_buckets"] == [1, 4] and sp["spec_rounds_per_call"] == 4
    with pytest.raises(ValueError, match="needs a spec launch"):
        vp.check_static(rt, dict(BASE), None)
    with pytest.raises(ValueError, match="served K"):
        vp.check_static(rt, dict(BASE, spec_ks=[5]), sc)
    with pytest.raises(ValueError, match="lane_buckets"):
        vp.check_static(rt, dict(BASE, spec_buckets=[2]), sc)
    with pytest.raises(ValueError, match="probe_rounds"):
        vp.check_static(rt, dict(BASE, probe_rounds=5), sc)
    with pytest.raises(ValueError, match="spec_only"):
        vp.check_static(rt, dict(BASE, spec=False, spec_only=True), sc)


def test_probe_rounds_keeps_the_production_program(S):
    """build_programs(probe_rounds=0) is the production program (same lowered text); probe_rounds > 0 adds outputs."""
    cfg, mesh = S["cfg"], S["mesh"]
    ex = S["executor"]
    inp = pg.abstract_spec_input(cfg, mesh, 1)
    a = S["programs"].spec_decode[1].lower(ex.weights, ex.state, inp).as_text()
    b = pg.build_programs(cfg, mesh, S["mask"], admit=False, probe_rounds=0).spec_decode[1]
    assert b.lower(ex.weights, ex.state, inp).as_text() == a
    c = pg.build_programs(cfg, mesh, S["mask"], admit=False, probe_rounds=2).spec_decode[1]
    assert c.name.endswith("_pr2") and c.lower(ex.weights, ex.state, inp).as_text() != a


@pytest.mark.slow
def test_bundle_spec_parity_passes(S, tmp_path):
    """Full matrix: K 3 / 4 x buckets 1 / 4 (fill_lanes, permuted lanes) x greedy / sampled (spec.sampling) rows,
    score + plain decode too: PASS, every spec field equal, A-vs-A equal, control (score and spec logits) differs."""
    res = _run(S, tmp_path, "ok", fill_lanes=True, permute_lanes=True, buckets=[1, 4],
               sample=[{"temperature": 0.8, "top_p": 0.9, "seed": 3}])
    bad = [(r["mode"], r["K"], r["bucket"], r["first_diff"]) for r in res.get("spec", []) if not r["equal"]]
    assert res["status"] == "PASS", (res["invalid_reasons"], bad[:3])
    assert res["spec_modes"] == ["greedy", "sample"]
    # rows: per mode, K in (3, 4): b1 -> 2 solo rows, b4 -> 4 rows (fill_lanes)
    assert len(res["spec"]) == 2 * 2 * (2 + 4) and res["n_compared"] == res["n_expected"]
    assert all(a["equal"] for a in res["spec_aa"]) and len(res["spec_aa"]) == 2
    assert res["control"]["ok"] is False and res["control"]["spec"]["logits_equal"] is False
    r0 = res["spec"][0]
    # the probe stream records every round (review 2026-12-04), not only the first probe_rounds
    assert r0["probe_rounds_run"] == r0["n_rounds"] == len(r0["drafts_production"]) and r0["n_rounds"] > 2
    assert len(r0["drafts_production"][0]) == 3
    assert res["spec_report"]["probe_tokens_equal"] is True and res["spec_report"]["probe_tau_vs_rounds_equal"] is True
    assert all(r["n_tokens"] >= 10 for r in res["spec"]) and all(r["n_rounds"] >= 1 for r in res["spec"])
    assert res["spec_report"]["rounds_vs_calls_equal"] is True
    assert set(res["spec_plan_slots"]) == {"K3/b1", "K3/b4", "K4/b1", "K4/b4"}
    assert res["spec_plan_slots"]["K4/b1"]["variant"]["kernel"] is True          # 1*5*4 = 20 routes <= 128
    assert res["spec_plan_slots"]["K4/b1"]["production"]["kernel"] is False


def _mutant(monkeypatch, what: str):
    """Variant-only mutants keyed on the variant cfg at trace time (sampler_one_sort on: production is untouched)."""
    from ergo_tpu.model import forward
    from ergo_tpu.spec import draft as D
    on = lambda cfg: bool(getattr(cfg.runtime, "sampler_one_sort", False))  # noqa: E731
    if what == "logits":
        orig = forward.final_logits

        def final_logits(cfg, w, h):
            lg = orig(cfg, w, h)
            if on(cfg) and h.shape[0] > 1:               # spec verify (b*R rows; spec_only: no b > 1 decode)
                eps = jnp.zeros_like(lg).at[1:, -1].set(jnp.asarray(1e-3, lg.dtype))
                lg = lg + eps
            return lg
        monkeypatch.setattr(forward, "final_logits", final_logits)
    elif what == "late_logits":
        # verify rows at positions >= LATE only (rounds past the first probe call): no token / tau change
        orig_dl, orig_fl, stash = forward.decoder_layers_decode, forward.final_logits, {}

        def decoder_layers_decode(cfg, w, kv, h, lanes, pos, *a, **k):
            stash["pos"] = pos
            return orig_dl(cfg, w, kv, h, lanes, pos, *a, **k)

        def final_logits(cfg, w, h):
            lg = orig_fl(cfg, w, h)
            pos = stash.pop("pos", None)
            if on(cfg) and h.shape[0] > 1 and pos is not None and pos.shape[0] == h.shape[0]:
                hit = (pos >= LATE)[:, None] & (jnp.arange(lg.shape[-1]) == lg.shape[-1] - 1)[None, :]
                lg = lg + jnp.where(hit, jnp.asarray(1e-3, lg.dtype), jnp.zeros((), lg.dtype))
            return lg
        monkeypatch.setattr(forward, "decoder_layers_decode", decoder_layers_decode)
        monkeypatch.setattr(forward, "final_logits", final_logits)
    elif what == "drafts":
        orig = D.draft_round

        def draft_round(cfg, *a, **k):
            out = orig(cfg, *a, **k)
            if on(cfg):
                out = dict(out, drafts=(out["drafts"] + 1) % cfg.model.vocab_size)
            return out
        monkeypatch.setattr(D, "draft_round", draft_round)


@pytest.mark.slow
@pytest.mark.parametrize("what,field", [("logits", "logits"), ("drafts", "drafts")])
def test_spec_mutants_fail_on_their_field(S, tmp_path, monkeypatch, what, field):
    """spec_only, K 4, b 1: a variant that perturbs the verify logits of rows >= 1 by 1e-3 at the last vocab id, or
    shifts every draft by one, FAILS on that field (the tokens may stay equal: greedy spec emits the argmax chain)."""
    _mutant(monkeypatch, what)
    res = _run(S, tmp_path, f"mut-{what}", spec_only=True, spec_ks=[4], spec_buckets=[1])
    assert res["status"] == "FAIL", res["invalid_reasons"]
    assert all(not r["fields_equal"][field] for r in res["spec"]), [r["fields_equal"] for r in res["spec"]]
    assert all(a["equal"] for a in res["spec_aa"])


LATE = 32      # prompt 0 (21 tokens): rounds 0, 1 verify positions <= 21 + 1 + 2 * K + 1 < 32; spec_n_new 16 reaches 36


@pytest.mark.slow
def test_late_round_logit_fault_fails(S, tmp_path, monkeypatch):
    """Review 2026-12-04: a variant fault in the verify logits that first shows after the first probe call (positions
    >= LATE, i.e. past round P - 1) and flips no argmax FAILS on the per-round logit hashes (every round of the stream
    is probed), not only on the first P rounds."""
    _mutant(monkeypatch, "late_logits")
    res = _run(S, tmp_path, "mut-late", spec_only=True, spec_ks=[4], spec_buckets=[1], n_prompts=1, spec_n_new=16)
    assert res["status"] == "FAIL", res["invalid_reasons"]
    r = res["spec"][0]
    assert r["fields_equal"]["tokens_calls"] and r["fields_equal"]["tau"], r["fields_equal"]
    assert r["fields_equal"]["logits"]                                   # the first probe call is untouched
    assert not r["fields_equal"]["logits_rounds"] and r["first_diff"]["logits_rounds"]["round"] >= 2, r["first_diff"]
    assert all(a["equal"] for a in res["spec_aa"])


@pytest.mark.slow
def test_spec_only_passes_and_control_must_differ(S, tmp_path, monkeypatch):
    """spec_only PASSES on the bundle (K 3, b 4); with a control equal to production (control_variant spelled as a
    bundle flag the spec path cannot see would be refused statically, so the control's programs are swapped for
    production's) the gate is INVALID: the must-FAIL control did not fail."""
    vp = _vp()                  # load_gate returns a fresh module per call: patch and run this instance
    res = _run(S, tmp_path, "only", vp, spec_only=True, spec_ks=[3], spec_buckets=[4])
    assert res["status"] == "PASS", res["invalid_reasons"]
    assert res["n_compared"] == res["n_expected"] == 2 and res["control"]["ok"] is False   # b4: rows 0, 1 live
    db = vp._db()
    orig = db.variant_programs

    def same_control(ctx, variants):
        out = orig(ctx, variants)
        return [out[0], (ctx["cfg"], ctx["programs"])]
    monkeypatch.setattr(db, "variant_programs", same_control)
    monkeypatch.setattr(vp, "_db", lambda: db)
    res = _run(S, tmp_path, "noctl", vp, spec_only=True, spec_ks=[3], spec_buckets=[1])
    assert res["status"] == "INVALID" and any("must-FAIL control did not fail" in r for r in res["invalid_reasons"])


def test_ladder_config_composes():
    """configs/ladder_spec_variant_parity.json: variant_parity only, bundle (production, the defaults) vs the old path
    (variant = the four flags explicitly false), spec on, control mxfp8_act false, the served K / buckets left to the
    launch (spec.all_ks / spec.lane_buckets). Preflight at the production defaults accepts the old-path variant and
    refuses the bundle spelled as a variant (a no-op since the default flip)."""
    import json
    from pathlib import Path
    g = json.loads((Path(__file__).resolve().parents[2] / "configs" / "ladder_spec_variant_parity.json").read_text())
    vp = g["step_overrides"]["variant_parity"]
    assert g["steps"] == ["variant_parity"]
    assert vp["variant"] == OLD_PATH and vp["control_variant"] == {"mxfp8_act": False} and vp["spec"] is True
    assert "spec_ks" not in vp and "spec_buckets" not in vp and vp["probe_rounds"] >= 2
    from ergo_tpu.config import SpecConfig
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    from ergo_tpu.config import RuntimeConfig
    kctx = json.loads((Path(__file__).resolve().parents[2] / "configs" / "spec_kctx.json").read_text())
    sc = SpecConfig.from_json(kctx)
    rt = RuntimeConfig.from_json(dict(TINY_RUNTIME, max_seq=32768, batch_lanes=16, decode_lane_buckets=(1, 16)))
    spec = dict(vp, decode_prompts=g["decode_prompts"])
    assert all(getattr(rt, k) is True for k in BUNDLE)                 # production defaults = the bundle
    sp = _vp().check_static(rt, spec, sc)
    assert sp["spec_ks"] == [4, 5] and sp["spec_buckets"] == [1]
    with pytest.raises(ValueError, match="no-op"):
        _vp().check_static(rt, dict(spec, variant=BUNDLE), sc)


@pytest.fixture(scope="module")
def SD(tmp_path_factory):
    """As S (XLA MoE, no sampling) at the production DEFAULTS: production = the glue bundle (the ladder direction)."""
    from ergo_tpu.runtime.engine import Executor
    cfg = H.make_cfg(spec_extra={"k_by_ctx": TABLE, "lane_buckets": (1, 4), "max_lanes": 4, "rounds_per_call": 4})
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("svpd_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("svpd_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1, receipt=None,
                mask=special, channel=None)


@pytest.mark.slow
def test_ladder_direction_spec_parity_passes(SD, tmp_path):
    """The pod config's direction: production at the defaults (bundle) vs variant OLD_PATH, spec_only K 3 / 4 x b 1:
    PASS, every spec field equal, A-vs-A equal, control differs; the plan_slots kernel serves production's verify
    (1*5*4 = 20 routes <= 128) and not the old-path variant's."""
    assert all(getattr(SD["cfg"].runtime, k) is True for k in BUNDLE)
    res = _run(SD, tmp_path, "ladder-dir", variant=OLD_PATH, spec_only=True, spec_buckets=[1])
    bad = [(r["K"], r["bucket"], r["first_diff"]) for r in res.get("spec", []) if not r["equal"]]
    assert res["status"] == "PASS", (res["invalid_reasons"], bad[:3])
    assert all(a["equal"] for a in res["spec_aa"]) and res["control"]["ok"] is False
    ps = res["spec_plan_slots"]["K4/b1"]
    assert ps["production"]["kernel"] is True and ps["variant"]["kernel"] is False


def test_spec_row_diff_fields():
    """Pure: spec_row_diff flags each field on its own, logits by f32 bits (+0.0 vs -0.0 differ)."""
    import numpy as np
    vp = _vp()
    base = {k: [1, 2] for k in vp.SPEC_FIELDS}
    base["logits"] = np.zeros((2, 3, 4), np.float32)
    other = dict(base, logits=base["logits"].copy())
    assert vp.spec_row_diff(base, other)["equal"]
    other["logits"][1, 2, 3] = -0.0
    d = vp.spec_row_diff(base, other)
    assert not d["equal"] and d["first_diff"]["logits"]["round"] == 1 and d["first_diff"]["logits"]["verify_row"] == 2
    d = vp.spec_row_diff(base, dict(base, tau=[1, 3]))
    assert d["fields_equal"]["tau"] is False and d["first_diff"]["tau"] == 1 and d["fields_equal"]["tokens_calls"]


# --------------------------------------------------------------------------------------- Pallas MoE (review 2026-12-04)
@pytest.fixture(scope="module")
def SP(tmp_path_factory):
    """As S with kernels.moe "pallas" (interpret on CPU): the MoE path where mxfp8_input_kernel / moe_row_gather act."""
    from ergo_tpu.runtime.engine import Executor
    old = H.KERNELS
    H.KERNELS = dict(old, moe="pallas")
    try:
        cfg = H.make_cfg(spec_extra={"k_by_ctx": TABLE, "lane_buckets": (1, 4), "max_lanes": 4, "rounds_per_call": 4},
                         **OLD_PATH)                                 # production = old path, variant = bundle
    finally:
        H.KERNELS = old
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("svpp_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("svpp_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1, receipt=None,
                mask=special, channel=None)


def test_pallas_fixture_puts_every_bundle_flag_in_effect(SP):
    """The four bundle flags all change the variant's spec path under the Pallas MoE (and none is on in production):
    input qdq kernel, row gather, plan_slots kernel at the verify routes (K 4, b 1: 20 <= 128), one-sort sampler."""
    import dataclasses
    from ergo_tpu.model import moe
    cfg = SP["cfg"]
    cfg_v = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, **BUNDLE))
    assert str(cfg.runtime.kernels.moe) == "pallas" and H.KERNELS["moe"] == "xla"          # the fixture did not leak
    assert moe.input_kernel_on(cfg_v) and moe._row_gather_on(cfg_v)
    assert moe.use_slots_kernel(cfg_v, 1 * (4 + 1) * cfg.model.num_experts_per_tok)
    assert cfg_v.runtime.sampler_one_sort
    assert not (moe.input_kernel_on(cfg) or moe._row_gather_on(cfg) or moe.use_slots_kernel(cfg, 20))


@pytest.mark.slow
def test_pallas_bundle_spec_parity_passes(SP, tmp_path):
    """spec_only over K 3 / 4 x b 1 / 4 with the Pallas MoE: every bundle flag in effect, PASS, A-vs-A equal, control
    differs; the plan_slots kernel serves the verify at every case (<= 4*5*4 = 80 routes)."""
    res = _run(SP, tmp_path, "pal-ok", spec_only=True)
    bad = [(r["K"], r["bucket"], r["first_diff"]) for r in res.get("spec", []) if not r["equal"]]
    assert res["status"] == "PASS", (res["invalid_reasons"], bad[:3])
    assert len(res["spec"]) == 2 * (2 + 2) and res["n_compared"] == res["n_expected"]       # b4: rows 0, 1 live
    assert all(a["equal"] for a in res["spec_aa"]) and res["control"]["ok"] is False
    assert all(v["variant"]["kernel"] and not v["production"]["kernel"] for v in res["spec_plan_slots"].values())


HITS: dict = {}


def _pallas_mutant(monkeypatch, what: str):
    """Realistic variant-only faults in the bundle's MoE kernels at the spec verify shapes (K 4, b 1: 5 rows, qdq tile
    T = 8). Production (flags off) never calls them; the prefill and decode shapes do not match (decode b 1 pads to 8
    rows too: its row 4 is padding, dropped)."""
    from ergo_tpu.model import moe
    if what == "qdq_add_rowK":                   # additive (scale-breaking) qdq error on verify row K = 4
        orig = moe.mx_qdq.mxfp8_qdq_rows

        def qdq(x, **k):
            out = orig(x, **k)
            if x.shape[0] == 8:
                HITS[what] = HITS.get(what, 0) + 1
                out = out.at[4].add(jnp.asarray(0.125, out.dtype))
            return out
        monkeypatch.setattr(moe.mx_qdq, "mxfp8_qdq_rows", qdq)
    elif what == "row_gather_swap":              # row_gather payload of verify row 4 = row 3's (b*R = 5 rows)
        orig = moe._route_payload_rg

        def rg(cfg, yp, route_slot, rows, owned, sp):
            out = orig(cfg, yp, route_slot, rows, owned, sp)
            if route_slot.shape[0] == 5:
                HITS[what] = HITS.get(what, 0) + 1
                out = out.at[4].set(out[3])
            return out
        monkeypatch.setattr(moe, "_route_payload_rg", rg)
    elif what == "plan_slots_drop":              # plan_slots kernel drops verify row 4's routes (5 rows)
        orig = moe.plan_slots_pallas

        def ps(local, owned, **k):
            if local.shape[0] == 5:
                HITS[what] = HITS.get(what, 0) + 1
                owned = owned.at[4].set(False)
            return orig(local, owned, **k)
        monkeypatch.setattr(moe, "plan_slots_pallas", ps)
    else:
        raise ValueError(what)


@pytest.mark.slow
@pytest.mark.parametrize("what", ["qdq_add_rowK", "row_gather_swap", "plan_slots_drop"])
def test_pallas_variant_mutants_fail_on_the_logits(SP, tmp_path, monkeypatch, what):
    """spec_only, K 4, b 1, Pallas MoE: each realistic fault FAILS with the verify logits unequal at verify row 4 (the
    tokens and every argmax-derived field may stay equal), spec A-vs-A equal, the control differs."""
    HITS.clear()
    _pallas_mutant(monkeypatch, what)
    res = _run(SP, tmp_path, f"pal-{what}", spec_only=True, spec_ks=[4], spec_buckets=[1], n_prompts=1)
    assert HITS.get(what, 0) > 0, "the mutant never traced"
    assert res["status"] == "FAIL", res["invalid_reasons"]
    r = res["spec"][0]
    assert r["fields_equal"]["logits"] is False and r["fields_equal"]["logits_rounds"] is False, r["fields_equal"]
    assert r["first_diff"]["logits"]["verify_row"] == 4, r["first_diff"]["logits"]
    assert all(a["equal"] for a in res["spec_aa"]) and res["control"]["ok"] is False
