"""GATES v2.3 (audit 2026-12-03 #12): the re-prefill judge of decode vs re-prefill / batched vs solo and the L4 BAD
count rule, with fakes (fast, no devices).

A fake "model": the greedy next token of any prefix is `_next(prefix)`; the fake score program returns that argmax at
logprob -0.1 and every other token `_GAP` nats lower (default 5.0 = BAD, or an injected gap per (prefix, token)). The
fake greedy decoder follows `_next` except where a mutation says otherwise, then continues from its OWN prefix (as a
real lane after a flip). Must-FAIL mutants: cross-lane token mix-up, one corrupted lane, decode tokens that are not the
re-prefill argmax, BAD flips above the binomial allowance, a banned token while thinking."""
from __future__ import annotations

import types

import numpy as np
import pytest

from ergo_tpu.config import CTRL, RuntimeConfig
from ergo_tpu.runtime import gates as G

V = 64
SPECIAL = (1, 2, 12)          # as default_special_ids: ctrl2 is not a special id (the masks ban it only first)
V23 = G.contract_info()["values"]          # the committed contract (v2.4; the v2.3 keys included)
SHARE = dict(V23, reprefill_off_rate=None, reprefill_seq_conf=None)      # the v2.3 per-sequence share rule


def _next(prefix) -> int:
    return (sum(int(t) for t in prefix) * 7 + len(prefix)) % 40 + 20


def _alt(tok: int, d: int) -> int:
    return (tok - 20 + d) % 40 + 20


class Fake:
    """mut: {(bucket, lane, j): (delta | ("tok", t), gap)} token j of that lane in that bucket is changed (gap = the
    score-program gap of the changed token on its prefix); xlane: buckets whose lanes get the NEXT lane's tokens."""

    def __init__(self, mut=None, xlane=(), solo_mut=None):
        self.mut, self.xlane, self.solo_mut, self.gaps, self.calls = dict(mut or {}), set(xlane), solo_mut, {}, []

    def greedy(self, ctx, prompts, n_new, b):
        self.calls.append(("greedy", b, len(prompts)))
        out = []
        for lane, p in enumerate(prompts):
            seq = list(p)
            gen = []
            for j in range(n_new):
                t = _next(seq)
                m = self.mut.get((b, lane, j))
                if b == 1 and self.solo_mut is not None:
                    m = self.solo_mut(j) or m
                if m is not None:
                    d, gap = m
                    t2 = d[1] if isinstance(d, tuple) else _alt(t, d)
                    self.gaps[(tuple(seq), t2)] = gap
                    t = t2
                gen.append(t)
                seq.append(t)
            out.append(gen)
        if b in self.xlane and len(out) > 1:
            out = out[1:] + out[:1]
        return out, [True]

    def score(self, ctx, ids, targets=None):
        self.calls.append(("score", len(ids)))
        ids = [int(t) for t in ids]
        targets = list(ids[1:]) + [0] if targets is None else [int(t) for t in targets]
        am, al, tl = [], [], []
        for r in range(len(ids) - 1):
            a = _next(ids[: r + 1])
            am.append(a)
            al.append(-0.1)
            tl.append(-0.1 if targets[r] == a else -0.1 - self.gaps.get((tuple(ids[: r + 1]), targets[r]), 5.0))
        return {"target_logprob": np.asarray(tl), "argmax": np.asarray(am), "argmax_logprob": np.asarray(al)}


PROMPTS = [[21, 22, 23, 24], [25, 26, 27, 28, 29], [30, 30, 30, 30, 30, 30], [31, 32, 33, 34, 35, 36, 37, CTRL["ctrl1"]]]


def _ctx(monkeypatch, fake, *, gate=None, n_new=12, buckets=(1, 4)):
    mask = np.zeros(V, bool)
    mask[list(SPECIAL)] = True
    monkeypatch.setattr(G, "greedy_lanes", fake.greedy)
    monkeypatch.setattr(G, "run_score", fake.score)
    cfg = types.SimpleNamespace(runtime=RuntimeConfig(decode_lane_buckets=tuple(buckets), batch_lanes=max(buckets),
                                                      max_seq=256),
                                model=types.SimpleNamespace(vocab_size=V))
    g = dict({"decode_prompts": PROMPTS, "n_new": n_new, "buckets": [2, 4]}, **(gate or {}))
    return dict(cfg=cfg, rank=0, num_processes=1, channel=None, mask=mask, run={"run_id": "t", "gate": g})


# ------------------------------------------------------------------------------------------------ contract + pure parts
def test_contract_v23_values_and_null_means_previous_rule():
    assert V23["version"] == 2.4
    for k, v in {"decode_off_rate": 0.12, "decode_seq_conf": 0.99, "reprefill_off_rate": 0.12,
                 "reprefill_seq_conf": 0.99}.items():
        assert V23[k] == v, k
    assert V23["reprefill_seq_conf"] == V23["decode_seq_conf"] == V23["spec_s1_bad_conf"]     # the G-S1 conf
    assert V23["reprefill_off_rate"] == V23["decode_off_rate"] == round(1 - 0.880, 2)     # 1 - B6a agree-or-near-tie
    for k in G.CONTRACT_KEY_SINCE:
        assert G.CONTRACT_DEFAULTS[k] is None, k        # every post-v2.2 key: null in code = the previous rule
    for k, v in {"decode_bad_rate": 0.01, "decode_bad_conf": 0.99, "reprefill_near_tie": 0.1, "reprefill_top1": 0.83,
                 "reprefill_bad_gap": 3.8, "reprefill_bad_rate": 0.01, "reprefill_bad_conf": 0.99}.items():
        assert V23[k] == v, k
    # the v2.3 numbers are the v2.1 / v2.2 ones (B6a), nothing new
    assert V23["reprefill_top1"] == V23["decode_top1"] == V23["spec_s1_top1"]
    assert V23["reprefill_bad_gap"] == V23["decode_max_gap"] == V23["spec_s1_bad_gap"]
    assert (V23["decode_bad_rate"], V23["decode_bad_conf"]) == (V23["spec_s1_bad_rate"], V23["spec_s1_bad_conf"])
    for k in ("decode_bad_rate", "reprefill_top1", "reprefill_bad_gap"):
        assert G.CONTRACT_DEFAULTS[k] is None          # code default = the previous rule
    assert G.reprefill_rule_on(V23) and not G.reprefill_rule_on(G.CONTRACT_DEFAULTS)


def test_binom_quantile_matches_the_g_s1_rule():
    assert G.binom_quantile(0, 0.01, 0.99) == 0
    assert G.binom_quantile(17, 0.01, 0.99) == 2       # P(X<=1) = 0.9877 < 0.99 <= P(X<=2)
    assert G.binom_quantile(3, 0.01, 0.99) == 1
    assert G.binom_quantile(1000, 0.01, 0.99) == 18


def test_judge_classes_and_strict_thinking():
    sp = np.zeros(V, bool)
    sp[list(SPECIAL)] = True
    tok = np.array([20, 21, 22, 23, 12, 24])
    am = np.array([20, 30, 31, 32, 33, 9])
    al = np.full(6, -0.1)
    tl = np.array([-0.1, -0.15, -1.1, -4.0, -0.2, -9.0])
    th = np.array([False, False, False, False, True, True])
    tlen = np.array([0, 0, 0, 0, 3, 4])
    c = G.judge_classes(tok, am, al, tl, th, tlen, sp, V23)
    # agree, near tie (0.05), fragile (1.0), BAD (3.9), banned token while thinking -> BAD, banned argmax (ctrl2 is
    # allowed after the first thinking token, 12 is not) ... ctrl2 at think_len 4 is allowed -> the 8.9 gap is BAD
    assert c.tolist() == [G.J_AGREE, G.J_NEAR_TIE, G.J_FRAGILE, G.J_BAD, G.J_BAD, G.J_BAD]
    am2 = np.array([20, 30, 31, 32, 33, 12])          # a BANNED argmax: masked gap unknown -> at most fragile
    assert G.judge_classes(tok, am2, al, tl, th, tlen, sp, V23).tolist()[-1] == G.J_FRAGILE
    am3 = np.array([20, 30, 31, 32, 33, 9])
    tlen3 = np.array([0, 0, 0, 0, 3, 0])               # ctrl2 as the FIRST thinking token is banned too
    assert G.judge_classes(tok, am3, al, tl, th, tlen3, sp, V23).tolist()[-1] == G.J_FRAGILE


def test_judge_verdict_share_and_pooled_count():
    A, T, F, B = G.J_AGREE, G.J_NEAR_TIE, G.J_FRAGILE, G.J_BAD
    for V in (V23, SHARE):
        ok = G.judge_verdict([[A] * 10 + [F, T], [A] * 12], V)
        assert ok["ok"] and ok["pooled"]["fragile"] == 1 and ok["bad_allowed"] == 0       # P(X=0 | n=1) = 0.99
        three_bad = [[A] * 11 + [B] for _ in range(3)]                       # shares 0.917 each, 3 BAD > allowed 1
        v = G.judge_verdict(three_bad, V)
        assert not v["ok"] and v["bad_allowed"] == 1 and all(p["ok"] for p in v["per_sequence"])
        chaos = [[A] * 10 + [F, F] for _ in range(20)] + [[A] * 11 + [B]]   # 41 off-argmax rows, 1 BAD: allowed 2
        assert G.judge_verdict(chaos, V)["ok"]
        assert not G.judge_verdict([], V)["ok"] and not G.judge_verdict([[]], V)["ok"]
    assert not G.judge_verdict([[A] * 9 + [F, F, F]], SHARE)["ok"]          # v2.3: share 0.75 < 0.83


def test_judge_verdict_exact_bars():
    """Boundaries (gate-calib review #8): share exactly 0.83 passes (v2.3), the v2.4 allowance exactly passes and
    one more fails, m = the number of sequences of the verdict, and n_off counts each off row ONCE."""
    A, F, B = G.J_AGREE, G.J_FRAGILE, G.J_BAD
    assert G.judge_verdict([[A] * 83 + [F] * 17], SHARE)["ok"]              # 83/100 == 0.83: >= passes
    assert not G.judge_verdict([[A] * 82 + [F] * 18], SHARE)["ok"]
    # v2.4, n = 64: allowance 16 at m = 8 (Bonferroni conf 0.99875), 14 for one sequence alone
    assert G.seq_off_allowed(64, 8, 0.12, 0.99) == 16 and G.seq_off_allowed(64, 1, 0.12, 0.99) == 14
    seqs = [[A] * 48 + [F] * 16] + [[A] * 64] * 7
    v = G.judge_verdict(seqs, V23)
    assert v["ok"] and v["per_sequence"][0]["off_allowed"] == 16 and v["n_sequences"] == 8
    assert not G.judge_verdict([[A] * 47 + [F] * 17] + [[A] * 64] * 7, V23)["ok"]
    assert not G.judge_verdict([[A] * 49 + [F] * 15], V23)["ok"]            # m = 1: allowance 14
    # pooled BAD: 12 fragile + 2 BAD = 14 off-argmax -> allowed 1 (BAD counted twice -> 16 -> 2 would pass it)
    v = G.judge_verdict([[A] * 57 + [F] * 6 + [B], [A] * 57 + [F] * 6 + [B]], V23)
    assert v["n_off_argmax"] == 14 and v["bad_allowed"] == 1 and not v["ok"]
    assert all(p["ok"] for p in v["per_sequence"])


def test_judge_classes_exact_bars():
    """gap exactly 0.1 is fragile (near tie is < 0.1), exactly 3.8 is BAD (fragile is < 3.8)."""
    sp = np.zeros(V, bool)
    tok, am = np.array([21, 22, 23, 24]), np.array([30, 31, 32, 33])
    al = np.zeros(4)
    tl = np.array([-0.0999, -0.1, -3.7999, -3.8])
    c = G.judge_classes(tok, am, al, tl, np.zeros(4, bool), np.zeros(4, int), sp, V23)
    assert c.tolist() == [G.J_NEAR_TIE, G.J_FRAGILE, G.J_FRAGILE, G.J_BAD]
    assert G.n_over_max_gap([{"gap": 3.8}, {"gap": 3.7999}], V23) == 1          # L4: >= decode_max_gap is BAD


# ------------------------------------------------------------------------------------------------ L4 count rule
def _chk(n, agree, excused, n_bad, n_over, ok=True):
    return {"n": n, "agree": agree, "excused": excused, "mismatches": [], "n_bad": n_bad, "n_over_max_gap": n_over,
            "ok": ok, "control": {"n": n - 1, "bad": n - 1, "ok": False}}


def test_l4_count_rule_replaces_max_over_n():
    v21 = dict(V23, decode_bad_rate=None, decode_bad_conf=None)
    # per prompt: one 6.2-nat flip among a few fragile ones -> v2.1 fails the prompt, v2.3 counts it (1 <= 2 of 17)
    assert not G.l4_greedy_ok(v21, 64, 60, 1, [{"gap": 6.2}, {"gap": 1.0}, {"gap": 0.5}])
    assert G.l4_greedy_ok(V23, 64, 60, 1, [{"gap": 6.2}, {"gap": 1.0}, {"gap": 0.5}])
    assert not G.l4_greedy_ok(V23, 64, 50, 2, [{"gap": 1.0}] * 12)          # the share rule is unchanged
    res = {"health": True, "batched_eq_solo": True, "decode_vs_reprefill": []}
    prompts = [[1]] * 8
    checks = [_chk(64, 60, 1, 3, 1)] + [_chk(64, 62, 0, 2, 0) for _ in range(7)]       # 17 off-argmax, 1 BAD
    v = G.decode_oracle_verdict(res, prompts, checks, [64] * 8, V23)
    assert v["ok"] and v["l4_pooled_bad"] == dict(v["l4_pooled_bad"], n_off_argmax=17, n_bad=1, bad_allowed=2)
    worse = [_chk(64, 60, 1, 3, 3)] + [_chk(64, 62, 0, 2, 0) for _ in range(7)]       # 3 BAD > 2
    assert not G.decode_oracle_verdict(res, prompts, worse, [64] * 8, V23)["ok"]
    # counts missing (an old-format check): fail closed
    old = [dict(_chk(64, 64, 0, 0, 0))]
    old[0].pop("n_over_max_gap")
    v = G.decode_oracle_verdict(res, [[1]], old, [64], V23)
    assert not v["ok"] and v["l4_pooled_bad"]["counts_unknown"] == 1
    # v2.2 values: the pooled rule is off; no values at all: refused (a silent default switched the rule off)
    v22 = {k: (None if k in G.CONTRACT_KEY_SINCE else v) for k, v in V23.items()}
    assert G.decode_oracle_verdict(res, prompts, worse, [64] * 8, v22)["l4_pooled_bad"] is None
    with pytest.raises(TypeError):
        G.decode_oracle_verdict(res, prompts, worse, [64] * 8)
    with pytest.raises(TypeError):
        G.decode_oracle_verdict(res, prompts, worse, [64] * 8, None)


def test_l4_per_prompt_v24_binomial_count():
    """v2.4 oracle part per prompt: n_bad <= seq_off_allowed(n, m) over the m compared prompts (16 of 64 at m = 8),
    the v2.1 share rule (53/64 = 0.828 < 0.83 fails) only with decode_off_rate null."""
    res = {"health": True, "batched_eq_solo": True, "decode_vs_reprefill": []}
    prompts = [[1]] * 8
    v21_share = dict(V23, decode_off_rate=None, decode_seq_conf=None)
    eleven = [_chk(64, 53, 0, 11, 0, ok=G.l4_greedy_ok(V23, 64, 53, 0, [{"gap": 1.0}] * 11))] + \
        [_chk(64, 64, 0, 0, 0) for _ in range(7)]
    assert eleven[0]["ok"] is False                                         # the provider's v2.1 share verdict
    assert not G.decode_oracle_verdict(res, prompts, eleven, [64] * 8, v21_share)["ok"]
    v = G.decode_oracle_verdict(res, prompts, eleven, [64] * 8, V23)
    assert v["ok"] and v["oracle"][0]["ok_share_v21"] is False and v["oracle"][0]["off_allowed"] == 16
    assert eleven[0]["ok"] is False                                         # the provider's dict is not mutated
    edge = [_chk(64, 48, 0, 16, 0)] + [_chk(64, 64, 0, 0, 0) for _ in range(7)]
    assert G.decode_oracle_verdict(res, prompts, edge, [64] * 8, V23)["ok"]
    over = [_chk(64, 47, 0, 17, 0)] + [_chk(64, 64, 0, 0, 0) for _ in range(7)]
    assert not G.decode_oracle_verdict(res, prompts, over, [64] * 8, V23)["ok"]
    nocount = [dict(_chk(64, 64, 0, 0, 0))]
    nocount[0].pop("n_bad")
    assert not G.decode_oracle_verdict(res, [[1]], nocount, [64], V23)["oracle"][0]["ok"]     # fail closed
    v1 = dict(V23, decode_top1=None)                     # v1 / v2 "every token agrees": the v2.4 rule stays off
    assert "off_allowed" not in G.decode_oracle_verdict(res, prompts, edge, [64] * 8, v1)["oracle"][0]


def test_complete_deferred_applies_the_contract_rules():
    """The production seal path (oracle_precompute.py --todo -> complete_deferred) judges with the contract values:
    BAD-heavy and off-heavy oracle checks FAIL there exactly as inline (gate-calib review #2)."""
    todo = {"run_id": "r1", "vocab_size": V, "special_ids": list(SPECIAL), "gate_spec": {},
            "items": [{"gate": "decode_parity", "kind": "greedy_check", "prompt": [5, 6], "gen": [7] * 64},
                      {"gate": "decode_parity", "kind": "greedy_check", "prompt": [5, 6, 7], "gen": [8] * 64}]}
    base = {"health": True, "batched_eq_solo": True, "decode_vs_reprefill": [], "decode_vs_reprefill_ok": True,
            "reprefill_control": {"ok": False}, "expected_tokens": [64, 64], "prompt_lens": [2, 3],
            "tokens": [[7] * 64, [8] * 64], "run_id": "r1", "status": "INVALID"}

    class P:
        source = "fake"

        def __init__(self, n_bad, n_over):
            self.n_bad, self.n_over = n_bad, n_over

        def greedy_check(self, prompt, gen):
            return _chk(64, 64 - self.n_bad, 0, self.n_bad, self.n_over)

    def seal(p):
        return G.complete_deferred(todo, {"decode_parity": dict(base)}, p)["decode_parity"]
    ok = seal(P(2, 0))
    assert ok["status"] == "PASS", ok["invalid_reasons"]
    assert ok["l4_pooled_bad"]["bad_allowed"] == 1 and ok["oracle"][0]["off_allowed"] == 15
    bad = seal(P(2, 2))                            # 4 off-argmax, 4 BAD (e.g. 20-nat) > allowed 1: FAIL when sealed
    assert bad["status"] == "FAIL" and bad["l4_pooled_bad"]["n_bad"] == 4 and not bad["l4_pooled_bad"]["ok"]
    off = seal(P(20, 0))                           # 20 of 64 off-argmax > 15 (m = 2): FAIL when sealed
    assert off["status"] == "FAIL" and not off["oracle"][0]["ok"]


def test_greedy_check_from_topk_records_the_bad_count():
    """The top-k cache path records n_over_max_gap (unknown lower-bound gaps count, fail closed)."""
    bad = [{"gap": 4.0}, {"gap": None, "gap_lower_bound": 2.0}, {"gap": 1.0}]
    assert G.n_over_max_gap(bad, V23) == 2 and G.n_over_max_gap(bad, dict(V23, decode_max_gap=None)) == 0


# ------------------------------------------------------------------------------------------------ bucket_parity v2.3
def test_bucket_parity_v23_passes_a_faithful_engine_with_chaos_flips(monkeypatch):
    # two lanes flip a token (fragile 1.5 nat and near tie 0.05) and continue on their own prefix: v1 FAILS the
    # 1.5-nat flip (> batched_solo_gap 0.1), v2.3 accepts it (share 11/12, no BAD)
    f = Fake(mut={(4, 1, 3): (1, 1.5), (2, 0, 5): (2, 0.05)})
    r = G.bucket_parity(_ctx(monkeypatch, f))
    assert r["status"] == "PASS", (r["invalid_reasons"], r.get("verdict"))
    assert r["reprefill_rule"] and r["control"]["ok"] is False and r["n_compared"] == r["n_expected"] == 9
    lane = r["checks"][1]["lanes"][1]
    assert lane["first_diff"] == 3 and lane["first_divergence_ok_v1"] is False and lane["judge"]["fragile"] == 1
    v1 = G.bucket_parity(_ctx(monkeypatch, Fake(mut={(4, 1, 3): (1, 1.5)}), gate={
        "bars_override": {"reprefill_top1": None}, "allow_bar_override": "TINY"}))
    assert v1["status"] == "FAIL"


def test_bucket_parity_v23_must_fail_mutants(monkeypatch):
    # cross-lane mix-up in bucket 4 (lane i returns lane i+1's tokens): every token off its own prefix
    r = G.bucket_parity(_ctx(monkeypatch, Fake(xlane={4})))
    assert r["status"] == "FAIL" and r["checks"][0]["ok"] and not r["checks"][2]["ok"]
    # ONE corrupted lane (every 2nd of 64 tokens replaced by a fragile 2-nat one): 32 off > 16 fails the gate alone
    r = G.bucket_parity(_ctx(monkeypatch, Fake(mut={(2, 1, j): (3, 2.0) for j in range(0, 64, 2)}), n_new=64))
    assert r["status"] == "FAIL" and [x["ok"] for x in r["checks"][0]["lanes"]] == [True, False]
    assert r["verdict"]["n_sequences"] == r["verdict"]["lanes_judged"] == r["n_expected"]      # ONE verdict, all lanes
    # lanes 0-2 of bucket 4 with one 5-nat (BAD) flip each (in both bucket-4 checks): shares fine, pooled #BAD 6 > 1
    r = G.bucket_parity(_ctx(monkeypatch, Fake(mut={(4, i, 4): (1, 5.0) for i in range(3)})))
    assert r["status"] == "FAIL" and r["verdict"]["pooled"]["bad"] == 6 and r["verdict"]["bad_allowed"] == 1
    assert all(x["ok"] for c in r["checks"] for x in c["lanes"])
    # a special id emitted while thinking (lane 3 of bucket 4 has the ctrl1 prompt): banned -> BAD
    r = G.bucket_parity(_ctx(monkeypatch, Fake(mut={(4, 3, 2): (("tok", 12), 0.01), (4, 3, 6): (("tok", 12), 0.01)})))
    assert r["status"] == "FAIL" and r["verdict"]["pooled"]["bad"] == 2


def test_bucket_parity_v23_control_must_discriminate(monkeypatch):
    class Flat(Fake):                 # a judge that never sees a gap: the shifted control passes -> INVALID
        def score(self, ctx, ids, targets=None):
            out = super().score(ctx, ids, targets)
            out["target_logprob"] = np.asarray(out["argmax_logprob"])
            return out
    r = G.bucket_parity(_ctx(monkeypatch, Flat()))
    assert r["status"] == "INVALID" and any("control" in x for x in r["invalid_reasons"])


# ------------------------------------------------------------------------------------------------ decode_parity v2.3
class _Oracle:
    source = "fake"

    def greedy_check(self, prompt, gen):
        n = len(gen)
        return _chk(n, n, 0, 0, 0)


def _decode(monkeypatch, fake, **kw):
    monkeypatch.setattr(G, "oracle_provider", lambda ctx: _Oracle())
    return G.decode_parity(_ctx(monkeypatch, fake, **kw))


def test_decode_parity_v23_judges_reprefill_and_batched(monkeypatch):
    r = _decode(monkeypatch, Fake(mut={(4, 2, 7): (1, 1.2)}))
    assert r["status"] == "PASS", (r["invalid_reasons"], r.get("decode_vs_reprefill_verdict"))
    assert r["decode_vs_reprefill_ok"] and r["batched_eq_solo"] and r["reprefill_control"]["ok"] is False
    assert len(r["decode_vs_reprefill"]) == len(PROMPTS)        # thinking prompt judged too (v1 skipped it)
    assert r["batched_vs_solo"][2]["first_divergence_ok_v1"] is False and r["batched_vs_solo"][2]["ok"]


def test_decode_parity_v23_must_fail_mutants(monkeypatch):
    # decode path drifting from re-prefill: every 3rd solo token is a 2-nat off-argmax choice (21 of 64 off > 16)
    r = _decode(monkeypatch, Fake(solo_mut=lambda j: (1, 2.0) if j % 3 == 2 else None), n_new=64)
    assert r["status"] == "FAIL" and r["decode_vs_reprefill_ok"] is False
    # batched lanes mixed up across lanes
    r = _decode(monkeypatch, Fake(xlane={4}))
    assert r["status"] == "FAIL" and r["batched_eq_solo"] is False and r["decode_vs_reprefill_ok"] is True


def test_decode_parity_v23_control_must_discriminate(monkeypatch):
    class Flat(Fake):
        def score(self, ctx, ids, targets=None):
            out = super().score(ctx, ids, targets)
            out["target_logprob"] = np.asarray(out["argmax_logprob"])
            return out
    r = _decode(monkeypatch, Flat())
    assert r["status"] == "INVALID" and any("re-prefill judge must-FAIL control" in x for x in r["invalid_reasons"])


def test_decode_parity_judges_every_batched_lane(monkeypatch):
    """k = 8 batched lanes from 4 prompts (production: 16 lanes, 8 prompts): every lane is judged, lanes >= the
    number of prompts included (gate-calib review #3: a zip over the prompts judged only the first 4)."""
    r = _decode(monkeypatch, Fake(), buckets=(1, 8))
    assert r["status"] == "PASS", r["invalid_reasons"]
    assert r["batch_lanes"] == 8 and len(r["batched_vs_solo"]) == 8 and all("judge" in x for x in r["batched_vs_solo"])
    assert r["batched_vs_solo_verdict"]["lanes_judged"] == r["batched_vs_solo_verdict"]["n_sequences"] == 8
    # lane 6 (prompt 2 again) corrupted: every 2nd token a fragile 2-nat choice -> FAIL
    r = _decode(monkeypatch, Fake(mut={(8, 6, j): (3, 2.0) for j in range(0, 64, 2)}), buckets=(1, 8), n_new=64)
    assert r["status"] == "FAIL" and r["batched_eq_solo"] is False and r["batched_vs_solo"][6]["ok"] is False
    assert all(x["ok"] for i, x in enumerate(r["batched_vs_solo"]) if i != 6)


class _BlindOnLong(Fake):
    """A judge blind on long prompts: with explicit targets (the shifted control) it scores every row of a prompt
    longer than 6 tokens as the argmax. The control must then NOT fail -> INVALID."""

    def score(self, ctx, ids, targets=None):
        out = super().score(ctx, ids, targets)
        if targets is not None and len(ids) - self.n_new > 6:
            out["target_logprob"] = np.asarray(out["argmax_logprob"])
        return out


@pytest.mark.parametrize("gate_fn", ["decode", "bucket"])
def test_reprefill_control_must_fail_on_every_sequence(monkeypatch, gate_fn):
    f = _BlindOnLong()
    f.n_new = 12
    if gate_fn == "decode":
        r = _decode(monkeypatch, f)
        ctl = r["reprefill_control"]
    else:
        r = G.bucket_parity(_ctx(monkeypatch, f))
        ctl = r["control"]
    # the shifted sequences of the short prompts fail, the one of the long prompt (len 8) does not
    assert ctl["ok"] is True and ctl["per_sequence_ok"].count(False) >= 1 and r["status"] == "INVALID"
    assert any("control" in x for x in r["invalid_reasons"])


def test_reprefill_control_undecided_on_a_sequence_that_cannot_fail(monkeypatch):
    f = Fake()
    ctx = _ctx(monkeypatch, f, n_new=64)
    gens = f.greedy(ctx, PROMPTS[:2], 64, 1)[0]
    assert G.judge_control(ctx, PROMPTS[:2], gens, V23)["ok"] is False
    short = G.judge_control(ctx, PROMPTS[:2], [gens[0], gens[1][:1]], V23)       # 1 token: nothing to shift
    assert short["ok"] is None and short["undecided"] == [1]
    tiny = G.judge_control(ctx, PROMPTS[:2], [gens[0], gens[1][:2]], V23)        # 1 judged, allowance 1: cannot fail
    assert tiny["ok"] is None and tiny["undecided"] == [1]


def test_v1_rules_unchanged_when_the_v23_keys_are_null(monkeypatch):
    """bars_override of the v2.3 keys to null (TINY-only) = the previous code path: the v1 bars judge, no judge keys."""
    r = _decode(monkeypatch, Fake(mut={(4, 2, 7): (1, 1.2)}), gate={
        "bars_override": {"reprefill_top1": None, "decode_bad_rate": None}, "allow_bar_override": "TINY"})
    assert r["status"] == "FAIL" and r["batched_eq_solo"] is False and "reprefill_control" not in r
    assert r["decode_vs_reprefill"][-1] is None and r["l4_pooled_bad"] is None


@pytest.mark.parametrize("n_new", [2, 12])
def test_reprefill_judge_shift_targets(monkeypatch, n_new):
    f = Fake()
    ctx = _ctx(monkeypatch, f, n_new=n_new)
    gen = f.greedy(ctx, [PROMPTS[0]], n_new, 1)[0][0]
    assert G.reprefill_judge(ctx, PROMPTS[0], gen, V23).tolist() == [G.J_AGREE] * n_new
    sh = G.reprefill_judge(ctx, PROMPTS[0], gen, V23, shift=True)
    assert len(sh) == n_new - 1 and (sh == G.J_BAD).all()
    assert G.reprefill_judge(ctx, PROMPTS[0], gen[:1], V23, shift=True).size == 0


def test_older_contract_file_replays_with_its_own_rules(tmp_path):
    """A GATES.md whose `version` predates a key may lack it: the key is None (that version's rule), not missing
    (gate-calib review #7); a key the file's own version should have stays missing (-> INVALID)."""
    import json
    import re
    text = G.CONTRACT_PATH.read_text(encoding="utf-8")
    block = json.loads(re.search(r"```json contract-values\s*\n(.*?)\n```", text, re.S).group(1))

    def write(ver, drop):
        b = {k: v for k, v in block.items() if k not in drop}
        b["version"] = ver
        p = tmp_path / f"GATES-{ver}-{len(drop)}.md"
        p.write_text("x\n```json contract-values\n" + json.dumps(b, indent=1) + "\n```\n", encoding="utf-8")
        return G.contract_info(path=p)
    v22 = write(2.2, set(G.CONTRACT_KEY_SINCE))
    assert v22["values_missing"] == [] and v22["error"] is None
    assert all(v22["values"][k] is None for k in G.CONTRACT_KEY_SINCE)
    assert not G.reprefill_rule_on(v22["values"]) and G.l4_pooled_bad([], v22["values"]) is None
    v24_keys = {k for k, s in G.CONTRACT_KEY_SINCE.items() if s == 2.4}
    v23 = write(2.3, v24_keys)
    assert v23["values_missing"] == [] and v23["values"]["reprefill_top1"] == 0.83
    assert all(v23["values"][k] is None for k in v24_keys)
    v24_short = write(2.4, {"reprefill_off_rate"})
    assert v24_short["values_missing"] == ["reprefill_off_rate"]
    bad_ver = write("x", {"reprefill_off_rate"})                        # unparsable version: nothing is excused
    assert bad_ver["values_missing"] == ["reprefill_off_rate"]


class _ShortLanes(Fake):
    """A decoder that returns one lane fewer than asked in the batched bucket (a dropped lane must not go unjudged)."""

    def greedy(self, ctx, prompts, n_new, b):
        out, h = super().greedy(ctx, prompts, n_new, b)
        return (out[:-1] if b > 1 and len(out) > 1 else out), h


def test_unjudged_lanes_fail_closed(monkeypatch):
    r = _decode(monkeypatch, _ShortLanes(), buckets=(1, 8))
    assert r["batched_eq_solo"] is False and r["status"] != "PASS"
    assert r["batched_vs_solo_verdict"]["lanes_judged"] == 7 and r["batch_lanes"] == 8
    r = G.bucket_parity(_ctx(monkeypatch, _ShortLanes()))       # n_compared < n_expected: the seal makes it INVALID
    assert r["status"] == "INVALID" and r["ok"] is None and r["verdict"]["lanes_judged"] < r["n_expected"]
