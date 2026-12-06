"""spec_speed early-divergence judge (prefix_rule, GATES v2.11, 2026-12-04; scripts/tpu/spec_speed.py PREFIX_RULES).

Pure CPU tests on the divergence entries of the recorded pod runs (tests/fixtures/spec_div/recorded_runs.json):
- the OLD rule (v1, median first divergence >= 8) is still reproducible: re-judging every recorded run with its own
  rule gives exactly the min_prefix_agree failures that run recorded (prod1: 2k/b1/B4 median 7.0 -> FAIL stands);
- v2 (median first UNEXCUSED divergence >= 8) on prod1 is information only (no early unexcused divergence);
- calibration (scripts/spec_prefix_calibration.py) uses only runs recorded before prod1, and its pool supports the
  bar: no honest divergence gap reaches excuse_nat 3.8, v2 has no honest early value, v1 does;
- must-FAIL control: a spec stream that diverges early at a large gap FAILs v2 (alone and as the median of a group);
  an unjudged entry keeps its raw first divergence (fail closed)."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "spec_div" / "recorded_runs.json"
V1, V2 = "median_first_div_v1", "median_first_unexcused_v2"


def _load(name: str, rel: str):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


S6 = _load("ergo_gate_spec_speed", "scripts/tpu/spec_speed.py")
CAL = _load("ergo_spec_prefix_calibration", "scripts/spec_prefix_calibration.py")


@pytest.fixture(scope="module")
def FX():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _recorded_prefix_fails(run: dict) -> dict[str, float]:
    """{group/arm: median} of the min_prefix_agree failures a run recorded (its ctx_status fail reasons, v1 text)."""
    out = {}
    for st in run["ctx_status"].values():
        for r in st["fail_reasons"]:
            m = re.match(r"(\S+): spec stream leaves the ordinary greedy stream at median token (\S+) <", r)
            if m:
                out[m.group(1)] = float(m.group(2))
    return out


def test_defaults_and_rule_names():
    assert S6.DEFAULTS["prefix_rule"] == V2 and S6.PREFIX_RULES == (V1, V2) and S6.PREFIX_RULE_OLD == V1
    assert S6.DEFAULTS["excuse_nat"] == CAL.NOISE_BAR and S6.DEFAULTS["min_prefix_agree"] == CAL.MIN_PREFIX
    assert "prefix_rule" in S6.QUALITY_KEYS
    with pytest.raises(ValueError, match="prefix_rule"):
        S6.resolve({"speed_prompts": {"2k": [[1, 2, 3]]}, "prefix_rule": "median_first_div_v3"})
    assert S6.resolve({"speed_prompts": {"2k": [[1, 2, 3]]}, "prefix_rule": V1})["prefix_rule"] == V1


def test_rule_and_noise_bar_overrides_are_bar_overrides():
    """Review 2026-12-04: a non-default prefix_rule or excuse_nat loosens the gating cover and prefix rules, so it is
    recorded in bars_overridden (gates.finish: INVALID unless allow_bar_override "TINY"); the defaults are not."""
    base = {"speed_prompts": {"2k": [[1, 2, 3]]}}
    assert S6.resolve(dict(base))["bars_overridden"] == []
    assert S6.resolve(dict(base, prefix_rule=V1))["bars_overridden"] == ["prefix_rule"]
    assert S6.resolve(dict(base, excuse_nat=5.0))["bars_overridden"] == ["excuse_nat"]
    assert S6.resolve(dict(base, excuse_nat=3.8, prefix_rule=V2))["bars_overridden"] == []


def _cover_entry(first_div, gaps, n, judged=True):
    e = {"first_div": first_div, "compared": n}
    e.update(S6.agreement_cover(first_div, gaps if judged else None, n, CAL.NOISE_BAR))
    return e


def test_v2_is_implied_by_the_cover_rule_on_judged_entries():
    """Review 2026-12-04 (disclosed in GATES §9 / v2.11): with every entry judged, v2 reads the same first_unexcused u
    as the cover rule (cover = u / n), so at the 2k overlaps (n 277 / 553) a v2 FAIL (median u < 8) is always a cover
    FAIL (median u / n < 0.5) too; v2 fails alone only through an unjudged entry (raw divergence, fail closed)."""
    import numpy as np
    rng = np.random.default_rng(0)
    n_v2_fail = 0
    for _ in range(400):
        arm = []
        for _s in range(5):
            n = int(rng.choice([277, 553]))
            d = int(rng.integers(0, 12)) if rng.random() < 0.9 else None
            gaps = rng.exponential(3.0, n) * (rng.random(n) < 0.5)        # P[gap >= 3.8] ~ 0.14
            arm.append(_cover_entry(d, gaps, n))
        v2_fail, _m = S6.prefix_fail(arm, V2, CAL.MIN_PREFIX)
        cover = float(np.median([e["cover"] for e in arm]))
        n_v2_fail += v2_fail
        assert not v2_fail or cover < 0.5, (arm, cover)
    assert n_v2_fail > 0                                    # the property was exercised
    # unjudged entries (no scorer): v2 fails on the raw divergence; the cover rule is not applied (agree_judged False)
    unj = [_cover_entry(3, None, 553, judged=False) for _ in range(5)]
    assert S6.prefix_fail(unj, V2, CAL.MIN_PREFIX)[0] is True and not all(e["judged"] for e in unj)


def test_near_threshold_runner_up_is_excused_by_design():
    """Review 2026-12-04: the in-run control (gap far above excuse_nat) does not cover the band v2 excuses by design.
    A spec arm that takes A's runner-up at token 1 wherever A's top-2 margin is in [2.4, 3.8) (and is honest after) is
    excused: it PASSES v2 (and the cover rule), FAILS v1. GATES §9: this class relies on G-S1 / G-S3."""
    for margin in (2.4, 3.0, 3.79):
        gaps = [0.0] * 553
        gaps[1] = margin                                    # B's token at the divergence: the runner-up
        arm = [_cover_entry(1, gaps, 553) for _ in range(5)]
        assert S6.prefix_fail(arm, V2, CAL.MIN_PREFIX) == (False, 553.0)
        assert S6.prefix_fail(arm, V1, CAL.MIN_PREFIX) == (True, 1.0)
        assert all(e["cover"] == 1.0 for e in arm)
    gaps[1] = CAL.NOISE_BAR                                 # at the bar: unexcused, v2 FAILS
    assert S6.prefix_fail([_cover_entry(1, gaps, 553)] * 5, V2, CAL.MIN_PREFIX) == (True, 1.0)


def test_prefix_value_rules():
    e = {"first_div": 3, "compared": 553, "judged": True, "first_unexcused": None, "gap_at_div": 0.0}
    assert S6.prefix_value(e, V1) == 3 and S6.prefix_value(e, V2) == 553          # exact tie: excused under v2
    assert S6.prefix_value(dict(e, first_unexcused=420), V2) == 420
    assert S6.prefix_value(dict(e, judged=False, first_unexcused=3), V2) == 3      # unjudged: raw divergence
    assert S6.prefix_value(dict(e, first_div=None), V1) == 553 == S6.prefix_value(dict(e, first_div=None), V2)
    with pytest.raises(ValueError):
        S6.prefix_value(e, "v3")


@pytest.mark.parametrize("run", ["s6-20261203-185206", "s6b-20261203-192659", "s6c-20261203-223204",
                                 "kctx-20261204-005113", "prod1-20261204-021000"])
def test_old_rule_reproduces_every_recorded_run(FX, run):
    """Every recorded run used v1 (no prefix_rule in its spec): rejudge_prefix with the run's own rule gives exactly
    the min_prefix_agree failures (group/arm and median) the run recorded, gating and non-gating groups alike."""
    r = FX["spec_speed"][run]
    assert r["spec"].get("prefix_rule") is None
    j = S6.rejudge_prefix(r)
    assert j["rule"] == j["rule_of_run"] == V1
    got = {k: a["median"] for k, a in j["arms"].items() if a["fail"]}
    assert got == _recorded_prefix_fails(r), (got, _recorded_prefix_fails(r))


def test_prod1_fail_stands_and_v2_is_information_only(FX):
    r = FX["spec_speed"][CAL.PROD1]
    assert r["status"] == "FAIL"
    v1 = S6.rejudge_prefix(r)
    assert v1["fail"] and v1["fail_reasons"] == ["2k/b1/B4: prefix median 7.0 < 8 (median_first_div_v1)"]
    info = CAL.prod1_info(FX)
    assert info["v1"]["fail"] is True and info["recorded_status"] == "FAIL"
    assert info["v2"]["fail"] is False and info["v2"]["medians"]["2k/b1/B4"] == 553.0
    assert "information only" in info["note"]
    # the B4 divergences prod1 failed on are exact / near ties (top-2 gap at the divergence < 0.25 nat)
    assert max(info["gap_at_divergence"]["2k/b1/B4"]) < 0.25


def test_calibration_uses_pre_prod1_runs_only_and_supports_the_bar(FX):
    c = CAL.calibrate(FX)
    assert CAL.PROD1 in c["runs"]["excluded"] and CAL.PROD1 not in c["runs"]["spec_speed"]
    assert all(CAL.run_stamp(x) < CAL.run_stamp(CAL.PROD1)
               for x in c["runs"]["spec_speed"] + c["runs"]["decode_parity"])
    g = c["gap_at_divergence"]
    assert g["n"] >= 30 and g["n_ge_bar"] == 0 and g["max"] < CAL.NOISE_BAR and g["n_zero"] >= 3
    fd = c["first_divergence"]
    assert fd["n_below_min_prefix"] >= 1 and fd["v1_p_fail_median_of_5"] > 0.0      # v1 fires on honest noise
    # review 2026-12-04: streams deduplicated by content (s6 setups 4 / 5 repeat setups 1 / 2): 44, not 48
    assert fd["n"] == 44 and fd["n_below_min_prefix"] == 8
    assert fd["v1_p_fail_median_of_5"] == pytest.approx(0.045, abs=0.005)
    so = fd["spec_only"]
    assert so["n"] == 12 and so["min"] == 3 and so["v1_p_fail_median_of_5"] > 0.05
    fu = c["first_unexcused"]
    assert fu["min"] >= 64 and fu["v2_p_fail_median_of_5"] == 0.0                     # v2 never did (point estimate)
    # ... but on ONE stream set of 12 values, 9 censored: a 95 % upper bound, not P = 0
    assert fu["n"] == 12 and fu["n_below_min_prefix"] == 0 and fu["n_censored"] == 9
    assert fu["v2_p_fail_median_of_5_upper95"] == pytest.approx(0.075, abs=0.001)
    # the 1.6x bar ratio is about the gap AT the divergence: B's later tokens reached the bar in 3 of 12 entries
    ga = c["gap_after_divergence"]
    assert ga["n_judged"] == 12 and ga["positions"] == [253, 441, 645] and min(ga["covers"]) < 0.5
    # the calibration does not read prod1: removing it from the fixture changes nothing
    fx2 = dict(FX, spec_speed={k: v for k, v in FX["spec_speed"].items() if k != CAL.PROD1})
    assert CAL.calibrate(fx2) == c


def _honest(n=5, compared=553):
    return [{"first_div": d, "compared": compared, "judged": True, "first_unexcused": None, "gap_at_div": 0.0}
            for d in (3, 4, 7, 60, 100)][:n]


def test_must_fail_control_early_large_gap_divergence():
    """A mutant spec stream leaving A's text at token 2 with gap 9 nat (unexcused there) FAILs v2 alone and as the
    majority of an arm; honest exact-tie flips at 3 / 4 / 7 do not (v1 would FAIL them)."""
    bad = {"first_div": 2, "compared": 553, "judged": True, "first_unexcused": 2, "gap_at_div": 9.0}
    assert S6.prefix_fail([bad], V2, 8) == (True, 2.0)
    honest = _honest()
    assert S6.prefix_fail(honest, V1, 8) == (True, 7.0) and S6.prefix_fail(honest, V2, 8) == (False, 553.0)
    mixed = [bad, bad, bad] + honest[3:]
    assert S6.prefix_fail(mixed, V2, 8)[0] is True
    # unjudged (no scorer): fail closed, the raw divergence counts as under v1
    unj = [dict(e, judged=False, first_unexcused=e["first_div"]) for e in honest]
    assert S6.prefix_fail(unj, V2, 8) == (True, 7.0)
    # a judge that excused everything would pass the control: the gate's in-run control catches exactly that
    assert S6.prefix_fail([dict(bad, first_unexcused=None)], V2, 8)[0] is False


def test_rejudge_gating_vs_report_only():
    """Non-gating groups are listed, never in fail_reasons."""
    res = {"spec": {"min_prefix_agree": 8, "prefix_rule": V2},
           "groups": [{"name": "2k/b1", "gating": True, "divergence": {"A2": _honest(), "B4": _honest()}},
                      {"name": "32k/b1", "gating": False, "divergence": {"B4": [
                          {"first_div": 3, "compared": 1485, "judged": True, "first_unexcused": 3}]}}]}
    j = S6.rejudge_prefix(res)
    assert j["rule"] == V2 and not j["fail"] and j["arms"]["32k/b1/B4"]["fail"] is True and "2k/b1/A2" not in j["arms"]
    j1 = S6.rejudge_prefix(res, V1)
    assert j1["fail"] and j1["rule_of_run"] == V2
