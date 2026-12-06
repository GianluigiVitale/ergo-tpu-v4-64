"""cp2 (notes/cp256-handover.md "PRE-REGISTERED cp2"): the paired L3 step. One ladder runs prefill_parity (B = the
run's runtime.prefill_chunks) and prefill_parity_a (A = gate.prefill_chunks_arm, a runtime subset) on the same prompts;
the deferred todo files both arms (same ids -> same oracle rows), complete_deferred seals both and `prefill_pair`
(prefill_pair_verdict). Pure rule tests first, then the TINY end-to-end path (slow)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G
from ergo_tpu.runtime.engine import plan_prompt_chunks

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ rule (pure)
def _prompt(n, p90, top1=0.9, ok=None, bucket_ok=True, bar=1.5096):
    ok = (p90 < bar and top1 >= 0.83 and bucket_ok) if ok is None else ok
    return {"len": n, "ok": ok, "p90_abs_dlogprob": p90, "top1_agree_or_near_tie": top1, "bucket_ok": bucket_ok}


def _arm(prompts, *, chunks, arm, status=None, health=True, det=True, ctl=False, reasons=()):
    ok = all(p["ok"] for p in prompts) and health and det
    st = status or (G.INVALID if reasons else (G.PASS if ok else G.FAIL))
    return {"status": st, "ok": {G.PASS: True, G.FAIL: False, G.INVALID: None}[st], "prompts": prompts,
            "prompt_lens": [p["len"] for p in prompts], "health": health, "replicas_equal": True,
            "determinism": {"bitwise_equal": det}, "control": {"ok": ctl}, "prefill_chunks": list(chunks),
            "prefill_chunks_arm": arm, "bars_overridden": [], "invalid_reasons": list(reasons), "run_id": "r"}


def _a(prompts, **kw):
    return _arm(prompts, chunks=[1024], arm=True, **kw)


def _b(prompts, **kw):
    return _arm(prompts, chunks=[1024, 256], arm=False, **kw)


def _nopair(prompts):
    """Rule (5) entries for plans that share no chunk ([1024] vs [256] on a short prompt): (5) does not apply."""
    out = []
    for p in prompts:
        n = p["len"]
        z = {k: np.zeros(n - 1) for k in G.PAIR_ROW_KEYS}
        out.append(G.paired_rows_check([[1024, n]], [[256, n]], z, z, {"target_logprob": np.zeros(n - 1)}))
    return out


def _pair(a, b, ids=None, paired="auto"):
    paired = _nopair(a["prompts"]) if paired == "auto" else paired
    return G.seal(None, "prefill_pair", G.prefill_pair_verdict(a, b, ids, ids, paired=paired))


def test_pair_rule_2_and_3_with_preregistered_margins():
    assert (G.PAIR_P90_MARGIN, G.PAIR_TOP1_MARGIN) == (0.36, 0.06)
    a = _a([_prompt(65, 1.67, 0.94), _prompt(987, 1.00), _prompt(70, 1.50, 0.96)])
    # B worse than A on the failing prompt but within the margin; passes where A passes -> PASS
    b = _b([_prompt(65, 1.67 + 0.35, 0.94 - 0.05), _prompt(987, 1.20), _prompt(70, 1.49)])
    r = _pair(a, b)
    assert r["status"] == G.PASS, r["invalid_reasons"]
    assert [p["rule"][:3] for p in r["prompts"]] == ["(3)", "(2)", "(2)"] and r["n_compared"] == r["n_expected"] == 3
    # rule (2): A passes on 70, B fails there (even by a hair) -> FAIL
    r = _pair(a, _b([_prompt(65, 1.60), _prompt(987, 1.0), _prompt(70, 1.52)]))
    assert r["status"] == G.FAIL and r["prompts"][2]["ok"] is False
    # rule (3): p90 beyond the margin / top-1 below A's minus the margin / bucket rule newly failing -> FAIL
    for bad in (_prompt(65, 1.67 + 0.37, 0.94), _prompt(65, 1.6, 0.94 - 0.07), _prompt(65, 1.6, 0.94, bucket_ok=False)):
        r = _pair(a, _b([bad, _prompt(987, 1.0), _prompt(70, 1.4)]))
        assert r["status"] == G.FAIL and r["prompts"][0]["ok"] is False, bad
    # A failing the bucket rule itself: B may fail it too (only p90 / top-1 margins apply)
    a2 = _a([_prompt(1030, 1.24, 0.85, bucket_ok=False)])
    assert _pair(a2, _b([_prompt(1030, 1.30, 0.85, bucket_ok=False)]))["status"] == G.PASS


def test_pair_device_control_and_invalid_cases():
    good = [_prompt(65, 1.0), _prompt(70, 1.1)]
    assert _pair(_a(good), _b(good))["status"] == G.PASS
    assert _pair(_a(good), _b(good, health=False))["status"] == G.FAIL             # (4) health
    assert _pair(_a(good, det=False), _b(good))["status"] == G.FAIL                # (4) determinism in either arm
    r = _pair(_a(good, ctl=True), _b(good))                                         # a passing control -> INVALID
    assert r["status"] == G.INVALID and any("must-FAIL" in x for x in r["invalid_reasons"])
    r = _pair(_a(good, reasons=["prompt len 65: oracle deferred: x"]), _b(good))    # an INVALID arm -> INVALID
    assert r["status"] == G.INVALID and any("arm A" in x for x in r["invalid_reasons"])
    same = _arm(good, chunks=[1024, 256], arm=True)                                 # both arms ran the same chunk set
    assert _pair(same, _b(good))["status"] == G.INVALID
    assert _pair(_arm(good, chunks=[1024], arm=False), _b(good))["status"] == G.INVALID   # A not an arm override
    assert _pair(_a(good), _b([_prompt(65, 1.0), _prompt(71, 1.1)]))["status"] == G.INVALID   # prompt lens differ
    r = G.seal(None, "prefill_pair", G.prefill_pair_verdict(_a(good), _b(good), [[1, 2]], [[1, 3]],
                                                             paired=_nopair(good)))
    assert r["status"] == G.INVALID and any("ids" in x for x in r["invalid_reasons"])
    over = _b(good)
    over["bars_overridden"] = ["p90"]
    assert _pair(_a(good), over)["status"] == G.INVALID


P1030 = ([[1024, 1024], [1024, 6]], [[1024, 1024], [256, 6]])                      # A, B2 (shared 1024, D = 5)
P1300 = ([[1024, 1024], [1024, 276]], [[1024, 1024], [256, 256], [256, 20]])          # shared 1024, D = 275


def _rows(n, seed=0):
    """Engine rows = oracle rows + small noise (|d| < 0.2), the same in both arms (shared rows bitwise)."""
    rng = np.random.default_rng(seed)
    tl = rng.uniform(-3, 0, n - 1)
    eng = {"target_logprob": tl + rng.uniform(-0.2, 0.2, n - 1), "argmax": np.arange(n - 1),
           "argmax_logprob": np.full(n - 1, -0.1)}
    return eng, {"target_logprob": tl}


def _bump(e, sl, delta):
    e = {k: np.array(v, copy=True) for k, v in e.items()}
    e["target_logprob"][sl] += delta
    return e


def test_rule_5_paired_rows_check_constants_and_edges():
    assert (G.PAIR_BIG_NAT, G.PAIR_BIG_FRAC, G.PAIR_BIG_MIN_ALLOW, G.PAIR_P90_MIN_ROWS) == (3.0, 0.05, 2, 64)
    eng, rows = _rows(1030)
    tail = slice(1024, None)
    c = G.paired_rows_check(*P1030, eng, eng, rows)
    assert (c["n_shared"], c["n_diff"], c["applies"], c["shared_bitwise"], c["ok"]) == (1024, 5, True, True, True)
    assert c["p90_ok"] is None and c["big_allow"] == 2                       # 5 rows: count rule only
    # a 256-program tail bug (d ~ 10 nat on all 5 tail rows, B only) -> FAIL; whole-prompt metrics cannot see it
    c = G.paired_rows_check(*P1030, eng, _bump(eng, tail, 10.0), rows)
    assert c["B_big"] == 5 and c["A_big"] == 0 and c["ok"] is False and c["count_ok"] is False
    # noise allowance: 2 big rows more than A pass, 3 fail; the same error in BOTH arms passes (paired)
    assert G.paired_rows_check(*P1030, eng, _bump(eng, slice(1024, 1026), 10.0), rows)["ok"] is True
    assert G.paired_rows_check(*P1030, eng, _bump(eng, slice(1024, 1027), 10.0), rows)["ok"] is False
    assert G.paired_rows_check(*P1030, _bump(eng, tail, 10.0), _bump(eng, tail, 10.0), rows)["ok"] is True
    # shared rows not bitwise equal (one row, one ulp-ish) -> flagged (the pair verdict makes it INVALID)
    c = G.paired_rows_check(*P1030, eng, _bump(eng, slice(3, 4), 1e-9), rows)
    assert c["shared_bitwise"] is False
    am = {k: np.array(v, copy=True) for k, v in eng.items()}
    am["argmax"][7] += 1
    assert G.paired_rows_check(*P1030, eng, am, rows)["shared_bitwise"] is False
    # D = 275 rows: p90 rule (margin 0.36) and the 5 % count allowance (ceil(13.75) = 14)
    eng, rows = _rows(1300, 1)
    d = slice(1024, None)
    c = G.paired_rows_check(*P1300, eng, _bump(eng, d, 0.35), rows)
    assert c["n_diff"] == 275 and c["p90_ok"] is True and c["ok"] is True and c["big_allow"] == 14
    c = G.paired_rows_check(*P1300, eng, _bump(eng, d, 0.6), rows)
    assert c["p90_ok"] is False and c["ok"] is False
    assert G.paired_rows_check(*P1300, eng, _bump(eng, slice(1024, 1038), 5.0), rows)["ok"] is True
    assert G.paired_rows_check(*P1300, eng, _bump(eng, slice(1024, 1039), 5.0), rows)["count_ok"] is False
    # identical plans (987: [1024] in both): every row shared, nothing to judge; no shared chunk (65): (5) n/a
    eng, rows = _rows(987)
    c = G.paired_rows_check([[1024, 987]], [[1024, 987]], eng, eng, rows)
    assert (c["n_shared"], c["n_diff"], c["applies"], c["ok"]) == (986, 0, False, True)
    eng, rows = _rows(65)
    c = G.paired_rows_check([[1024, 65]], [[256, 65]], eng, _bump(eng, slice(None), 10.0), rows)
    assert (c["n_shared"], c["applies"], c["ok"]) == (0, False, True)            # rules (2)/(3) judge these rows
    assert G.paired_rows_check([[1024, 66]], [[256, 65]], eng, eng, rows)["plan_error"]


def test_rule_5_in_the_pair_verdict_closes_the_1030_tail_gap():
    """Review finding 1: A fails 1030 on its bucket rule (as at v2.1); B carries a tail-only error. Rules (2)/(3) pass
    it (5 / 1029 rows move neither p90 nor top-1; the bucket clause is waived); rule (5) fails it."""
    a = _a([_prompt(1030, 1.244, 0.85, bucket_ok=False)])
    b = _b([_prompt(1030, 1.25, 0.85, bucket_ok=False)])
    eng, rows = _rows(1030)
    bad = [G.paired_rows_check(*P1030, eng, _bump(eng, slice(1024, None), 10.0), rows)]
    good = [G.paired_rows_check(*P1030, eng, eng, rows)]
    r = _pair(a, b, paired=good)
    assert r["status"] == G.PASS and r["prompts"][0]["rule"].startswith("(3)") and r["prompts"][0]["paired"]["applies"]
    r = _pair(a, b, paired=bad)
    assert r["status"] == G.FAIL and r["prompts"][0]["ok"] is False
    r = _pair(a, b, paired=[G.paired_rows_check(*P1030, eng, _bump(eng, slice(0, 1), 1e-9), rows)])
    assert r["status"] == G.INVALID and any("bitwise" in x for x in r["invalid_reasons"])
    for missing in (None, []):                                                 # (5) not evaluated -> INVALID
        r = _pair(a, b, paired=missing)
        assert r["status"] == G.INVALID and any("rule (5)" in x for x in r["invalid_reasons"])
    # rule (2) prompt (A passes): (5) applies there too
    a2, b2 = _a([_prompt(1030, 1.2, 0.9)]), _b([_prompt(1030, 1.2, 0.9)])
    assert _pair(a2, b2, paired=bad)["status"] == G.FAIL and _pair(a2, b2, paired=good)["status"] == G.PASS


def test_arm_chunks_validation_and_startup_programs():
    rt = SimpleNamespace(prefill_chunks=(1024, 256), prefill_chunk_cost_ms=(79.12, 0.4598), max_seq=8192)
    assert G.arm_prefill_chunks({}, rt) is None
    assert G.arm_prefill_chunks({"prefill_chunks_arm": [1024]}, rt) == (1024,)
    for bad in ([], [512], [1024, 1024]):
        with pytest.raises(ValueError):
            G.arm_prefill_chunks({"prefill_chunks_arm": bad}, rt)
    assert G.gate_chunk_plan(rt, 65) == plan_prompt_chunks(65, rt) == [(256, 65)]
    assert G.gate_chunk_plan(rt, 65, (1024,)) == [(1024, 65)]
    assert G.gate_chunk_plan(rt, 1300, (1024,)) == [(1024, 1024), (1024, 276)]


def _prod_cfg(**kw):
    from ergo_tpu.config import RuntimeConfig
    return SimpleNamespace(runtime=RuntimeConfig(**kw))


def test_cp2_gate_programs_default_unchanged_and_arm_is_a_subset():
    cfg = _prod_cfg(prefill_chunks=(1024, 256))
    lens = [65, 987, 1030, 2100, 70, 480, 600, 1300, 1650, 2400]
    spec = {"prefill_prompts": [[5] * n for n in lens]}
    b = G.gate_programs(cfg, spec, "prefill_parity")
    want = {("score", c) for n in lens for c, _ in plan_prompt_chunks(n, cfg.runtime)}
    want |= {("prefill", c) for c, _ in plan_prompt_chunks(lens[0], cfg.runtime)} | {("check_replicas", None)}
    assert {tuple(k) for k in b} == want                                            # default: as before
    a = G.gate_programs(cfg, dict(spec, prefill_chunks_arm=[1024]), "prefill_parity_a")
    assert {tuple(k) for k in a} == {("score", 1024), ("prefill", 1024), ("check_replicas", None)}
    # no extra program SIZE for the A arm (its prefill_1024 is a runtime program; the ladder union holds it, below)
    assert {c for _, c in a if c is not None} <= set(cfg.runtime.prefill_chunks)
    with pytest.raises(ValueError):
        G.gate_programs(cfg, dict(spec, prefill_chunks_arm=[512]), "prefill_parity_a")


def test_cp2_ladder_config_is_cp1_plus_the_a_arm():
    sys.path.insert(0, str(ROOT / "scripts" / "tpu"))
    import ladder
    from ergo_tpu.runtime.worker import load_gate
    g = json.loads((ROOT / "configs/ladder_cp2.json").read_text(encoding="utf-8"))
    c1 = json.loads((ROOT / "configs/ladder_cp256.json").read_text(encoding="utf-8"))
    assert g["steps"] == ["prefill_parity", "prefill_parity_a", "decode_parity"] and g["requires"] == {}
    assert g["step_overrides"] == {"prefill_parity_a": {"prefill_chunks_arm": [1024]}}
    for k in ("prefill_prompts", "decode_prompts", "determinism", "oracle", "oracle_cache", "n_new", "pert_prompts",
              "_sha", "_sha_all", "_lengths"):
        assert g[k] == c1[k], k                                                     # cp1's prompts, verbatim
    assert "bars" not in g and "allow_bar_override" not in g
    steps, req = ladder.check_spec(g)
    assert steps == g["steps"] and req == {}
    ladder.preflight({"run_id": "x", "gate": g})                                    # every step's preflight passes
    mod = load_gate("prefill_parity_a")
    with pytest.raises(ValueError):
        mod.preflight({"gate": {}})                                                 # the A step needs its arm
    cfg = _prod_cfg(prefill_chunks=(1024, 256))
    keys = {tuple(k) for k in ladder.startup_programs(cfg, g)}
    assert {("prefill", 256), ("score", 256), ("prefill", 1024), ("score", 1024)} <= keys
    a = G.gate_programs(cfg, ladder.step_spec(g, "prefill_parity_a"), "prefill_parity_a")
    assert {tuple(k) for k in a} <= keys                        # the A arm adds nothing to the startup set
    without_a = dict(g, steps=["prefill_parity", "decode_parity"], step_overrides={})
    assert {tuple(k) for k in ladder.startup_programs(cfg, without_a)} == keys


# ------------------------------------------------------------------------------------------------ TINY end to end
from tests.integration.test_gates import stack  # noqa: E402,F401  (module-scoped TINY engine fixture)


class _Memo:
    """The TINY inline oracle, memoized by ids (the checker runs several seals over one todo)."""
    source = "checker"

    def __init__(self, inner):
        self.inner, self.rows = inner, {}

    def prefill_rows(self, ids, engine=None):
        k = tuple(int(i) for i in ids)
        if k not in self.rows:
            self.rows[k] = self.inner.prefill_rows(list(ids))
        return self.rows[k]


def _with_gate(ctx, **g):
    return dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], **g)))


@pytest.fixture(scope="module")
def pair_case(stack, tmp_path_factory):
    from ergo_tpu.runtime.worker import load_gate
    ctx, _ = stack
    d = tmp_path_factory.mktemp("cp2")
    todo = d / "oracle_todo.json"
    base = dict(oracle="defer", oracle_todo=str(todo), prefill_lengths=[24, 70],
                determinism={"prompt": 70, "repeats": 2})
    res = {"prefill_parity": load_gate("prefill_parity").run_gate(_with_gate(ctx, **base))}
    t1 = json.loads(todo.read_text(encoding="utf-8"))          # the todo of the default (B only) step
    res["prefill_parity_a"] = load_gate("prefill_parity_a").run_gate(_with_gate(ctx, **base, prefill_chunks_arm=[64]))
    t = json.loads(todo.read_text(encoding="utf-8"))
    provider = _Memo(G.oracle_provider(ctx))                   # TINY: inline oracle (synthetic model)
    assert isinstance(provider.inner, G.InlineOracle)
    return dict(ctx=ctx, res=res, todo=t, todo_b_only=t1, provider=provider)


@pytest.mark.slow
def test_tiny_paired_step_both_arms_and_pair_verdict(pair_case):
    res, t = pair_case["res"], pair_case["todo"]
    rt = pair_case["ctx"]["cfg"].runtime
    assert tuple(rt.prefill_chunks) == (32, 64)
    b, a = res["prefill_parity"], res["prefill_parity_a"]
    assert b["status"] == a["status"] == G.INVALID and b["deferred"]["provisional_ok"] and a["deferred"]["provisional_ok"]
    assert b["prefill_chunks"] == [32, 64] and b["prefill_chunks_arm"] is False
    assert a["prefill_chunks"] == [64] and a["prefill_chunks_arm"] is True and a["gate"] == "prefill_parity_a"
    assert b["chunk_plans"] == [[[32, 24]], [[64, 64], [32, 6]]]               # the two arms really differ
    assert a["chunk_plans"] == [[[64, 24]], [[64, 64], [64, 6]]]
    ids = {g: [it["ids"] for it in t["items"] if it["gate"] == g] for g in ("prefill_parity", "prefill_parity_a")}
    assert ids["prefill_parity"] == ids["prefill_parity_a"] and len(ids["prefill_parity"]) == 2
    sys.path.insert(0, str(ROOT / "scripts"))
    import oracle_precompute as OP
    seqs, sg = OP.todo_sequences(t)
    assert len(seqs) == 2 and all(s == {"prefill_parity", "prefill_parity_a"} for s in sg)   # no extra oracle work
    out = G.complete_deferred(t, res, pair_case["provider"])
    assert set(out) == {"prefill_parity", "prefill_parity_a", "prefill_pair"}
    for g in out:
        assert out[g]["status"] == G.PASS, (g, out[g]["invalid_reasons"], out[g].get("prompts"))
    p = out["prefill_pair"]
    assert p["n_compared"] == p["n_expected"] == 2 and p["prefill_chunks"] == {"A": [64], "B": [32, 64]}
    assert all(x["rule"].startswith("(2)") for x in p["prompts"])
    # (measured, TINY on CPU: the two plans give bitwise-equal score rows, padding rows being masked; on the pod they
    # differ at noise level, which is what the pair rule judges)


def _plant(t, gate, prompt_i, delta, rows=slice(None)):
    """+delta on the target logprobs (rows) of `gate`'s engine rows of prompt prompt_i (a planted arm-only error)."""
    t = copy.deepcopy(t)
    items = [it for it in t["items"] if it["gate"] == gate]
    tl = np.asarray(items[prompt_i]["engine"]["target_logprob"], np.float64)
    tl[rows] += delta
    items[prompt_i]["engine"]["target_logprob"] = tl.tolist()
    return t


@pytest.mark.slow
def test_tiny_planted_b_only_error_fails_rule_2_and_3(pair_case):
    """Prompt 0 (24 tokens: B [[32, 24]], A [[64, 24]]): no shared chunk, every row differs -> rules (2)/(3)."""
    res, t, prov = pair_case["res"], pair_case["todo"], pair_case["provider"]
    # rule (2): A passes on prompt 0, B carries a planted error there -> B FAIL, pair FAIL (not INVALID)
    out = G.complete_deferred(_plant(t, "prefill_parity", 0, 3.0), res, prov)
    assert out["prefill_parity_a"]["status"] == G.PASS and out["prefill_parity"]["status"] == G.FAIL
    assert out["prefill_pair"]["status"] == G.FAIL, out["prefill_pair"]["invalid_reasons"]
    assert out["prefill_pair"]["prompts"][0]["rule"].startswith("(2)") and out["prefill_pair"]["prompts"][0]["ok"] is False
    # rule (3): both arms fail prompt 0 (A +2.0); B within the margin (+0.1 more) -> PASS, beyond it (+0.5) -> FAIL
    both = _plant(t, "prefill_parity_a", 0, 2.0)
    out = G.complete_deferred(_plant(both, "prefill_parity", 0, 2.1), res, prov)
    assert out["prefill_parity_a"]["status"] == out["prefill_parity"]["status"] == G.FAIL
    assert out["prefill_pair"]["status"] == G.PASS, out["prefill_pair"]["prompts"]
    assert out["prefill_pair"]["prompts"][0]["rule"].startswith("(3)")
    out = G.complete_deferred(_plant(both, "prefill_parity", 0, 2.5), res, prov)
    assert out["prefill_pair"]["status"] == G.FAIL and out["prefill_pair"]["prompts"][0]["p90_ok"] is False


@pytest.mark.slow
def test_tiny_rule_5_tail_only_error_and_shared_rows(pair_case):
    """Review finding 1 on TINY. Prompt 1 (70 tokens: B [[64, 64], [32, 6]], A [[64, 64], [64, 6]]): rows 0..63 are the
    same program on the same input (bitwise equal, checked), only the 5 tail rows differ. A 10-nat B-only error on
    them leaves B's own L3 PASS (5 / 69 rows: p90, top-1 and the single bucket unchanged), so (2) alone passes it;
    rule (5) fails it. The same error in both arms is paired (PASS); a shared row off by 1e-9 -> INVALID."""
    res, t, prov = pair_case["res"], pair_case["todo"], pair_case["provider"]
    tail = slice(64, None)
    out = G.complete_deferred(t, res, prov)
    pc = out["prefill_pair"]["prompts"][1]["paired"]
    assert (pc["n_shared"], pc["n_diff"], pc["applies"], pc["shared_bitwise"]) == (64, 5, True, True)
    out = G.complete_deferred(_plant(t, "prefill_parity", 1, 10.0, tail), res, prov)
    assert out["prefill_parity"]["status"] == G.PASS                       # B's own L3 is blind to it
    p = out["prefill_pair"]
    assert p["status"] == G.FAIL and p["prompts"][1]["rule"].startswith("(2)") and p["prompts"][1]["ok"] is False
    assert p["prompts"][1]["paired"]["B_big"] == 5 and p["prompts"][1]["paired"]["count_ok"] is False
    both = _plant(_plant(t, "prefill_parity", 1, 10.0, tail), "prefill_parity_a", 1, 10.0, tail)
    assert G.complete_deferred(both, res, prov)["prefill_pair"]["status"] == G.PASS
    out = G.complete_deferred(_plant(t, "prefill_parity", 1, 1e-9, slice(0, 1)), res, prov)
    assert out["prefill_pair"]["status"] == G.INVALID
    assert any("bitwise" in x for x in out["prefill_pair"]["invalid_reasons"])


@pytest.mark.slow
def test_tiny_default_prefill_parity_unchanged(pair_case):
    """Without gate.prefill_chunks_arm: items under prefill_parity only, the runtime plan, no pair verdict; the B arm
    result is the same verdict as before (score rows of the default plan == an explicit runtime chunk set)."""
    ctx, t1, res = pair_case["ctx"], pair_case["todo_b_only"], pair_case["res"]
    rt = ctx["cfg"].runtime
    assert {it["gate"] for it in t1["items"]} == {"prefill_parity"}
    b = res["prefill_parity"]
    assert b["chunk_plans"] == [[list(c) for c in plan_prompt_chunks(n, rt)] for n in b["prompt_lens"]]
    out = G.complete_deferred(t1, {"prefill_parity": b}, pair_case["provider"])
    assert set(out) == {"prefill_parity"} and out["prefill_parity"]["status"] == G.PASS
    p = [it["ids"] for it in t1["items"]][1]
    d0, d1 = G.run_score(ctx, p), G.run_score(ctx, p, chunks=tuple(rt.prefill_chunks))
    assert all(np.array_equal(d0[k], d1[k]) for k in d0)
