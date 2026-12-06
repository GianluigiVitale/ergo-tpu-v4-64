"""track rpc: spec_speed `rpc_arms` (rounds per spec_decode call A/B on one executable + the production-shaped
executable arm) and the pre-registered RPC_GO rule v2 (notes/spec-speed-handover.md "PRE-REGISTERED rpc"). Pure tests +
one TINY end-to-end run (CPU, 32 fake devices, 8 lanes: A, A', base, control, test, production arm)."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from ergo_tpu.runtime import programs as pg
from tests.spec import spec_harness as H
from tests.spec.test_spec_speed import P2, ROOT, S6, S, _gate, _run  # noqa: F401  (S: module fixture)
from tests.model.helpers import make_mesh


@pytest.fixture(scope="module")
def S8(tmp_path_factory):
    """The test_spec_speed TINY fixture with 8 lanes (decode buckets 1, 8): room for the six rpc arms."""
    from ergo_tpu.runtime.engine import Executor
    cfg = H.make_cfg(batch_lanes=8, decode_lane_buckets=(1, 8))
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("rpc_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("rpc_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)
    gate = {"speed_prompts": {"2k": [P2]}, "ks": [4], "ctx": ["2k"], "n_gen": {"2k": 24}, "reps": {"2k": 6},
            "reps_per_setup": {"2k": 2}, "slope_steps": [2, 8], "slope_rounds": [1, 2], "max_aa_spread": None,
            "max_rel_iqr": None, "max_loadavg": None, "warmups": 1}
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "gate": gate, "spec": {"enabled": True, "k": 4}}, receipt=None, mask=special,
               channel=None)
    return dict(ctx=ctx, cfg=cfg, mesh=mesh, w=w, special=special, progs=progs)


# ------------------------------------------------------------------------------------------------ resolve / config
def test_rpc_arms_resolve_fail_fast(S, S8):  # noqa: F811
    g = dict(S["ctx"]["run"]["gate"], rounds_per_call=None, ks=[4])
    rt, sc = S["cfg"].runtime, S["cfg"].spec
    for bad in ([2], [2, 2], [0, 2], []):
        with pytest.raises(ValueError, match="rpc_arms must list"):
            S6.resolve(dict(g, rpc_arms=bad), rt, sc)
    for bad in ([2, 1], [8, 16, 32], [2, 1, 1]):            # no repeated base = no B-vs-B control: refused up front
        with pytest.raises(ValueError, match="must repeat its first value"):
            S6.resolve(dict(g, rpc_arms=bad), rt, sc)
    with pytest.raises(ValueError, match="exclusive"):
        S6.resolve(dict(g, rpc_arms=[2, 2, 1], rounds_per_call=2), rt, sc)
    with pytest.raises(ValueError, match="b1 groups only"):
        S6.resolve(dict(g, rpc_arms=[2, 2, 1], spec_lanes=[2]), rt, sc)
    # 2 + 1 K x (3 values + the production arm: spec.rounds_per_call 8 != base 2) = 6 > 4 TINY lanes
    with pytest.raises(ValueError, match="batch_lanes 4") as ei:
        S6.resolve(dict(g, rpc_arms=[2, 2, 1]), rt, sc)
    assert "production-executable arm" in str(ei.value)
    with pytest.raises(ValueError, match="rounds per call > spec.rounds_per_call"):
        S6.resolve(dict(g, rpc_arms=[2, 2, int(sc.rounds_per_call) + 1]), rt, sc)
    rt8, sc8 = S8["cfg"].runtime, S8["cfg"].spec
    sp = S6.resolve(dict(g, rpc_arms=[2, 2, 1]), rt8, sc8)
    assert sp["rpc_arms"] == [2, 2, 1] and S6.rpc_prod_needed(sp, sc8)
    assert S6.resolve(dict(g, rounds_per_call=2), rt8, sc8)["rpc_arms"] is None
    # base == spec.rounds_per_call: the base arm already runs the production executable -> no production arm
    assert not S6.rpc_prod_needed({"rpc_arms": [8, 8, 4]}, sc8) and S6.rpc_prod_needed({"rpc_arms": [8, 8, 4]}, None)
    assert not S6.rpc_prod_needed({"rpc_arms": None}, sc8)
    with pytest.raises(ValueError, match="batch_lanes 8"):                  # 2 + 2 K x 4 B arms = 10 > 8
        S6.resolve(dict(g, ks=[3, 4], rpc_arms=[2, 2, 1]), rt8, sc8)


def test_ladder_spec_rpc_config_composes():
    """configs/ladder_spec_rpc.json = the production gate's 2k prompts (same _sha), K5, 2k only, arms 8/8/16/32;
    preflight passes with configs/spec_kctx_rpc32.json (spec.rounds_per_call 32) and refuses the production spec json
    (rounds_per_call 8 < 32: a 32-round call needs the larger compiled output)."""
    lad = _gate("ladder")
    cfg = json.loads((ROOT / "configs" / "ladder_spec_rpc.json").read_text(encoding="utf-8"))
    base = json.loads((ROOT / "configs" / "ladder_spec_speed.json").read_text(encoding="utf-8"))
    steps, req = lad.check_spec(cfg)
    assert steps == ["spec_speed"] and not req
    assert cfg["speed_prompts"] == {"2k": base["speed_prompts"]["2k"]} and cfg["_sha"]["2k"] == base["_sha"]["2k"]
    assert cfg["ks"] == [5] and cfg["ctx"] == ["2k"] and cfg["rpc_arms"] == [8, 8, 16, 32]
    spec32 = json.loads((ROOT / "configs" / "spec_kctx_rpc32.json").read_text(encoding="utf-8"))
    prod = json.loads((ROOT / "configs" / "spec_kctx.json").read_text(encoding="utf-8"))
    assert spec32 == dict(prod, rounds_per_call=32)                     # only the compile-time output size differs
    lad.preflight({"run_id": "x", "gate": cfg, "spec": spec32})
    with pytest.raises(ValueError, match="rounds per call > spec.rounds_per_call 8"):
        lad.preflight({"run_id": "x", "gate": cfg, "spec": prod})


def test_dry_run_composes_the_rpc_operator_command():
    """The pre-registered operator command composes with --dry-run: run.json carries spec.rounds_per_call 32, the
    production K-by-context spec and the rpc ladder."""
    cmd = [sys.executable, "-m", "ergo_tpu", "launch", "--mode", "gate:ladder", "--verify", "standard",
           "--spec-json", "@configs/spec_kctx_rpc32.json", "--gate-json", "@configs/ladder_spec_rpc.json",
           "--runtime-json", '{"compile_census_skip":["kv_copy","collectives"]}', "--run-id", "rpc-dry", "--dry-run"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    out = p.stdout
    assert '"rounds_per_call": 32' in out and '"rpc_arms"' in out and '"spec_speed"' in out and '"k_by_ctx"' in out


# ------------------------------------------------------------------------------------------------ RPC_GO (pure)
def _arm(name, r, *, base=False, control=False, prod=False, ms_round=34.0, reps=8):
    return {"name": name, "kind": "B", "K": 5, "rpc": r, "rpc_base": base, "rpc_control": control, "rpc_prod": prod,
            "samples": [{"rep": i, "tokens": 100, "rounds": 30, "wall_ms": ms_round * 30 * (1.0 + 0.001 * (i % 3))}
                        for i in range(reps)]}


def _rounds(n: str) -> int:
    return int(n.split("r")[1].split("_")[0].rstrip("p"))


def _case(ms_tok: dict, ms_round: dict, *, status="PASS", aa=0.002, oh=7.6, slope=33.8, L=None, stops=0):
    """Arms in order: base first; B5r8_<n> = controls; B5r8p = the production-shaped executable arm."""
    names = list(ms_tok)
    arms = [_arm(n, _rounds(n), base=i == 0, control=i > 0 and n.startswith("B5r8_"), prod=n == "B5r8p",
                 ms_round=ms_round[n]) for i, n in enumerate(names)]
    summ = {n: {"ms_per_token": ms_tok[n], "tok_s": 1000 / ms_tok[n], "ms_per_round": ms_round[n],
                "L": (L or {}).get(n, 3.4), "overhead_ms": oh, "slope_ms": slope} for n in names}
    return {"status": status, "arms": arms, "stop_retries": stops}, {"arms": summ, "aa_spread": aa}


TOK = {"B5r8": 10.0, "B5r8_2": 10.02, "B5r16": 9.85, "B5r32": 9.75, "B5r8p": 10.0}
RND = {"B5r8": 34.0, "B5r8_2": 34.05, "B5r16": 33.5, "B5r32": 33.2, "B5r8p": 34.0}


def test_rpc_go_rule_go_choice_and_tie():
    e = S6.rpc_go(*_case(TOK, RND))["by_k"][5]
    assert e["margin"] == pytest.approx(0.010) and e["bb_spread"] == pytest.approx(0.05 / 34.025)
    assert e["prod"] == "B5r8p" and e["exe_confound"] == pytest.approx(0.0)
    assert e["status"] == "GO" and e["choice"] == 32 and not e["invalid"]
    assert e["arms"]["B5r16"]["go"] and e["arms"]["B5r32"]["go"] and not e["arms"]["B5r8_2"]["go"]
    assert "B5r8p" not in e["arms"]                                        # the production arm is no test arm
    r32 = e["arms"]["B5r32"]
    assert r32["gain_round"] == pytest.approx(34.0 / 33.2 - 1) and r32["paired_q25"] > 1.0
    assert r32["gain_round_vs_prod"] == pytest.approx(34.0 / 33.2 - 1) and r32["L_ratio"] == pytest.approx(1.0)
    assert r32["predicted_gain_round"] == pytest.approx((7.6 / 8 - 7.6 / 32) / (33.8 + 7.6 / 8))
    # r16 within tie_pp (0.5 pp of gain_round) of the best GO gain -> the shorter call wins
    e = S6.rpc_go(*_case(TOK, dict(RND, B5r16=33.3)))["by_k"][5]
    assert e["status"] == "GO" and e["choice"] == 16
    # no production arm needed (base == spec.rounds_per_call): clause 3 reads clause 1's gain
    e = S6.rpc_go(*_case({k: v for k, v in TOK.items() if k != "B5r8p"}, RND))["by_k"][5]
    assert e["status"] == "GO" and e["prod"] is None and e["arms"]["B5r32"]["clauses"]["vs_prod"]


def test_rpc_go_judges_rounds_not_subset_luck():
    """Review finding 1: a tok/s gain carried by the timed subset's L (different n_rounds time different tokens) is
    not GO; the effect is judged on ms/round with the full spread-scaled margin, and the tie-break on gain_round."""
    # round gain 0.5 % (< 1 % margin) + 0.6 pp of L luck = tok/s +1.1 %: v1 called it GO, v2 does not
    e = S6.rpc_go(*_case(dict(TOK, B5r16=10.0 / 1.011, B5r32=10.0 / 1.011),
                         dict(RND, B5r16=34.0 / 1.005, B5r32=34.0 / 1.005),
                         L={"B5r16": 3.4 * 1.006, "B5r32": 3.4 * 1.006}))["by_k"][5]
    assert e["status"] == "NO-GO" and e["arms"]["B5r32"]["clauses"]["gain_round"] is False
    assert e["arms"]["B5r32"]["gain_tok_s"] >= 0.010 and e["arms"]["B5r32"]["L_ratio"] == pytest.approx(1.006)
    # a real round gain with UNLUCKY text (tok/s gain below the margin) is still GO: tok/s is reported, not judged
    e = S6.rpc_go(*_case(dict(TOK, B5r32=9.98), RND))["by_k"][5]
    assert e["status"] == "GO" and e["arms"]["B5r32"]["go"] and e["arms"]["B5r32"]["gain_tok_s"] < 0.010
    # tie-break on gain_round, not tok/s: r16 has the larger tok/s gain but r32 the larger round gain beyond tie_pp
    e = S6.rpc_go(*_case(dict(TOK, B5r16=9.6, B5r32=9.9), RND))["by_k"][5]
    assert e["choice"] == 32
    # the B-vs-B spread on ms/round lifts the margin: control 0.8 % on rounds -> m 1.6 %, r16 (1.49 %) misses it
    e = S6.rpc_go(*_case(TOK, dict(RND, B5r8_2=34.0 * 1.008)))["by_k"][5]
    assert e["margin"] == pytest.approx(2 * 0.008 * 34.0 / (34.0 * 1.004), rel=1e-3)
    assert e["status"] == "GO" and not e["arms"]["B5r16"]["go"] and e["arms"]["B5r32"]["go"]


def test_rpc_go_production_executable_clause():
    """Review finding 2: the base arm's (larger-output) executable being slower than the production one inflates the
    in-run gain; clause 3 requires the gain against the production-shaped arm too."""
    # base 1.2 % slower than production: r16 is +1.49 % vs base but only +0.27 % vs production -> not GO
    e = S6.rpc_go(*_case(TOK, dict(RND, B5r8p=34.0 / 1.012)))["by_k"][5]
    assert e["exe_confound"] == pytest.approx(1 / 1.012 - 1)
    r16, r32 = e["arms"]["B5r16"], e["arms"]["B5r32"]
    assert r16["clauses"]["gain_round"] and not r16["clauses"]["vs_prod"] and not r16["go"]
    assert r32["gain_round_vs_prod"] == pytest.approx(34.0 / 1.012 / 33.2 - 1) and r32["go"]
    assert e["status"] == "GO" and e["choice"] == 32
    # both miss against production -> NO-GO
    e = S6.rpc_go(*_case(TOK, dict(RND, B5r8p=33.3)))["by_k"][5]
    assert e["status"] == "NO-GO"
    # production arm needed but without samples -> INVALID
    g, t = _case(TOK, RND)
    t["arms"]["B5r8p"] = {}
    e = S6.rpc_go(g, t)["by_k"][5]
    assert e["status"] == "INVALID" and any("production-executable arm unavailable" in x for x in e["invalid"])
    g, t = _case({k: v for k, v in TOK.items() if k != "B5r8p"}, RND)
    g["rpc_prod_needed"] = True                                            # needed but never built (admission)
    assert S6.rpc_go(g, t)["by_k"][5]["status"] == "INVALID"


def test_rpc_go_rule_no_go_invalid_and_controls():
    # a noisy run lifts the margin above the effect: NO-GO (A/A 0.02 -> margin 0.04)
    e = S6.rpc_go(*_case(TOK, RND, aa=0.02))["by_k"][5]
    assert e["margin"] == pytest.approx(0.04) and e["status"] == "NO-GO" and e["choice"] is None
    # a quality FAIL anywhere in the group blocks GO (clause 4) but is not INVALID
    e = S6.rpc_go(*_case(TOK, RND, status="FAIL"))["by_k"][5]
    assert e["status"] == "NO-GO" and e["arms"]["B5r32"]["clauses"]["group_pass"] is False
    # paired per-rep q25 of the round ratio < 1.0 blocks GO (clause 2)
    g, t = _case(TOK, RND)
    for smp in next(a for a in g["arms"] if a["name"] == "B5r32")["samples"][:4]:
        smp["wall_ms"] *= 1.05
    assert S6.rpc_go(g, t)["by_k"][5]["arms"]["B5r32"]["clauses"]["paired_q25"] is False
    # must-FAIL control: the repeated base differing by >= the 1 % floor (either sign, rounds or tok/s) -> INVALID
    for tok, rnd in ((dict(TOK, B5r8_2=9.85), RND), (dict(TOK, B5r8_2=10.15), RND), (TOK, dict(RND, B5r8_2=34.4)),
                     (TOK, dict(RND, B5r8_2=33.6))):
        e = S6.rpc_go(*_case(tok, rnd))["by_k"][5]
        assert e["status"] == "INVALID" and any("must-FAIL control B5r8_2" in x for x in e["invalid"])
    # stop re-prefills beyond max_stop_retries (post-stop text timed) -> INVALID; at the bound -> valid
    assert S6.rpc_go(*_case(TOK, RND, stops=3))["by_k"][5]["status"] == "INVALID"
    assert S6.rpc_go(*_case(TOK, RND, stops=2))["by_k"][5]["status"] == "GO"
    # no control arm -> INVALID; an INVALID group -> INVALID
    e = S6.rpc_go(*_case({k: v for k, v in TOK.items() if k != "B5r8_2"}, RND))["by_k"][5]
    assert e["status"] == "INVALID" and "no repeated-base control" in e["invalid"][0]
    assert S6.rpc_go(*_case(TOK, RND, status="INVALID"))["by_k"][5]["status"] == "INVALID"


# ------------------------------------------------------------------------------------------------ end to end (TINY)
def test_rpc_arms_run_on_one_executable(S8, tmp_path, monkeypatch):  # noqa: F811
    """TINY 8 lanes: rpc_arms [2, 2, 1] at K4 -> A, A', B4r2 (base), B4r2_2 (control), B4r1 on the startup K4 program
    (compiled at spec.rounds_per_call 8) + B4r2p on an in-process program compiled at rounds_per_call 2 (production
    shaped); every B arm runs its own n_rounds, L == spec_stats on each, the G-S6 verdict reads only the base arm,
    verdict.rpc carries the v2 fields (judged on rounds; CPU timing decides the status, not asserted)."""
    built = []
    orig = S6.spec_program_rounds

    def spy(ctx, kp, rounds):
        pp = orig(ctx, kp, rounds)
        built.append(pp)
        return pp

    monkeypatch.setattr(S6, "spec_program_rounds", spy)
    res = _run(S8, tmp_path, rpc_arms=[2, 2, 1])
    assert res["rpc_arms"] == [2, 2, 1] and res["rounds_per_call"] == 2
    assert res["spec_rounds_per_call"] == int(S8["cfg"].spec.rounds_per_call) == 8
    # one build per _run try (_run retries a CPU-timing-noise-only result on a loaded host)
    from tests.spec.test_spec_speed import TRIES
    assert 1 <= len(built) <= TRIES
    for pp in built:
        assert pp["cfg"].spec.rounds_per_call == 2 and pp["cfg"].spec.k == 4
        assert pp["prog"].name.endswith("_rpc2") and pp["prog"].compiled is not None
    assert res["k_programs"]["4"]["prod_rpc"]["rounds_per_call"] == 2
    rows = res["table"]["2k/b1"]
    assert [(r["arm"], r["rounds_per_call"], r["rpc_base"], r["rpc_control"], r["rpc_prod"]) for r in rows] == [
        ("B4r2", 2, True, False, False), ("B4r2_2", 2, False, True, False), ("B4r1", 1, False, False, False),
        ("B4r2p", 2, False, False, True)]
    assert set(res["arms"]["2k/b1"]) == {"A", "A2", "B4r2", "B4r2_2", "B4r1", "B4r2p"}
    assert res["n_compared"] == res["n_expected"] == 6 * 6
    for r in rows:
        assert r["L"] == pytest.approx(r["L_from_stats"], abs=1e-3) and r["rounds"] > 0
    samples = {n: s for g in res["groups"] for n, s in g["samples"].items()}
    for name, n in (("B4r2", 2), ("B4r2_2", 2), ("B4r1", 1), ("B4r2p", 2)):
        assert all(s["rounds"] == n * s["calls"] for s in samples[name])
    v = res["verdict"]
    assert v["by_ctx"]["2k"]["speedups"].keys() == {4}
    assert v["by_ctx"]["2k"]["speedups"][4] == pytest.approx(rows[0]["speedup"])
    by_k = v["rpc"]["2k/b1"]["by_k"]
    e = by_k["4"] if "4" in by_k else by_k[4]
    assert e["base"] == "B4r2" and e["prod"] == "B4r2p" and e["prod_needed"] and e["exe_confound"] is not None
    assert set(e["arms"]) == {"B4r2_2", "B4r1"} and e["status"] in ("GO", "NO-GO", "INVALID")
    assert e["stop_retries"] is not None and e["bb_spread"] is not None
    for k in ("gain_round", "gain_tok_s", "L_ratio", "paired_q25", "gain_round_vs_prod", "clauses"):
        assert k in e["arms"]["B4r1"]
    assert res["hbm_after"].get("error") is None
