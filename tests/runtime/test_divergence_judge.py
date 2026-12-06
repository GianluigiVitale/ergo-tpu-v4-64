"""divergence_judge (L5 GO rule (d), notes/serve-smoke-handover.md) with a fake score program (fast): the GATES v2.3
verdict (both tokens agree / near tie at the divergence row, got continuations pass the re-prefill judge), FAIL on a
non-tie, on a pair near each other but off the argmax, and on a bad continuation; INVALID on unjudgeable items,
server-evidence misses, tokenizer disagreement, a control that does not fail, a determinism miss; stop-id resolution,
dedupe, the startup program set, the step preflight and the ladder template. The TINY run through the real score
program is tests/integration/test_divergence_judge_tiny.py."""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.config import STOP_IDS, RuntimeConfig
from ergo_tpu.runtime import gates as G

ROOT = Path(__file__).resolve().parents[2]
V = 512
A, B, C, X = 40, 41, 42, 50        # A = the divergence row's argmax (default); B, C = candidates; X = another argmax


class Tok:
    """Stub served tokenizer: text = space-separated ids."""

    def encode(self, text):
        return [int(x) for x in text.split()]


def _fake_score(lp_of, calls, div_rows, *, am_div=A, flat=False, bad=frozenset()):
    """run_score stand-in. A row whose ids[:r+1] is an item's prompt + prefix (the divergence row): argmax am_div,
    target logprob lp_of(target). Any other row: the model agrees with the sequence (argmax = ids[r+1], logprob
    -0.1; another target -9.0), except a next token in `bad` (argmax X, the token at -12). flat: every row argmax
    = the next id, every logprob -1.0 (a score program that cannot discriminate)."""
    def score(ctx, ids, targets=None):
        calls.append(len(ids))
        ids = [int(t) for t in ids]
        tg = list(ids[1:]) + [0] if targets is None else [int(t) for t in targets]
        n = len(ids) - 1
        out_t, out_am, out_alp = [], [], []
        for r in range(n):
            nxt = ids[r + 1]
            if flat:
                out_am.append(am_div if tuple(ids[:r + 1]) in div_rows else nxt)
                out_alp.append(-1.0)
                out_t.append(-1.0)
            elif tuple(ids[:r + 1]) in div_rows:
                out_am.append(am_div)
                out_alp.append(lp_of(am_div))
                out_t.append(lp_of(tg[r]))
            elif nxt in bad:
                out_am.append(X)
                out_alp.append(-0.1)
                out_t.append(-12.0 if tg[r] == nxt else -9.0)
            else:
                out_am.append(nxt)
                out_alp.append(-0.1)
                out_t.append(-0.1 if tg[r] == nxt else -9.0)
        return {"target_logprob": np.array(out_t, np.float64), "argmax": np.array(out_am, np.int64),
                "argmax_logprob": np.array(out_alp, np.float64)}
    return score


def _lp(near_gap=0.05, table=None):
    def lp(t):
        if table and t in table:
            return table[t]
        if t == A:
            return -0.5
        if t == B:
            return -0.5 - near_gap
        if t == STOP_IDS[0]:
            return -0.55
        if t == STOP_IDS[1]:
            return -3.0
        return -6.0 - (t % 5)
    return lp


def _item(src="r1:conc32_equality:i8", want=A, got=B, prompt=None, prefix=(60, 61, 62), tail=True, got_tail=None):
    p = list(prompt or range(100, 124))
    pre = list(prefix)
    wi = pre + [want] + ([70, 71] if tail and want != -1 else [])
    gi = pre + [got] + ((list(got_tail) if got_tail is not None else [72]) if tail and got != -1 else [])

    def text(ids):
        return " ".join(str(t) for t in ids if t != -1)

    def fin(ids):
        return "stop" if ids and ids[-1] == -1 else "length"
    return {"source": src, "i": 8, "prompt_ids": p, "prefix_ids": pre, "want_tok": want, "got_tok": got,
            "want_ids": wi, "got_ids": gi, "prompt_text": text(p), "want_text": text(wi), "got_text": text(gi),
            "finish": [fin(gi), fin(wi)], "completion_tokens": [len(gi), len(wi)], "prompt_tokens_server": len(p)}


def _ctx(monkeypatch, items, *, lp=None, tok=Tok(), rank=0, score=None, bars=None, **kw):
    calls = []
    div_rows = {tuple(int(t) for t in it["prompt_ids"] + it["prefix_ids"]) for it in items
                if isinstance(it, dict) and "prefix_ids" in it}
    monkeypatch.setattr(G, "run_score", score or _fake_score(lp or _lp(), calls, div_rows, **kw))
    mask = np.zeros(V, bool)
    mask[[0, 1, 2, 3, 248 % V]] = True
    cfg = types.SimpleNamespace(model=types.SimpleNamespace(vocab_size=V),
                                runtime=RuntimeConfig(decode_lane_buckets=(1, 4), batch_lanes=4, max_seq=128,
                                                      prefill_chunks=(32, 64)))
    gate = {"steps": ["divergence_judge"], "divergence_items": items}
    if bars:
        gate.update(bars_override=bars, allow_bar_override="TINY")
    ctx = dict(cfg=cfg, rank=rank, num_processes=1, channel=None, tokenizer=tok, mask=mask,
               run={"run_id": "t", "gate": gate})
    return ctx, calls


def test_stop_marker_matches_the_preparer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_l5d", ROOT / "scripts" / "tpu" / "l5_divergences.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.DIV_STOP == G.DIV_STOP == -1


def test_near_tie_passes_with_failed_control(monkeypatch):
    ctx, calls = _ctx(monkeypatch, [_item()])
    r = G.divergence_judge(ctx)
    assert r["status"] == "PASS", r["invalid_reasons"]
    it = r["items"][0]
    assert it["near_tie"] is True and it["class_want"] == "agree" and it["class_got"] == "near_tie"
    assert it["gap"] == pytest.approx(0.05) and it["first_divergence_ok_v1"] and it["prefers"] == "want"
    assert it["argmax_is"] == "want" and it["determinism_ok"] and it["first_diff_token"] == 3
    vals = G.contract_values(None)[0]
    assert r["reprefill_near_tie"] == vals["reprefill_near_tie"] == 0.1 and r["batched_solo_gap"] == 0.1
    assert not r["bars_overridden"] and r["n_compared"] == r["n_expected"] == 1
    assert r["control"]["ok"] is False and r["control"]["per_sequence_ok"] == [False]     # contract shifted control
    assert r["control"]["report_low_token"]["flagged"] == 1 and it["control_low_token"]["token"] not in (A, B)
    assert r["sequence_verdict"]["ok"] is True and r["n_sequences"] == 1
    assert it["judge_got"]["n"] == 5 and it["judge_got"]["ok"] and it["judge_got"]["class_at_divergence"] == "near_tie"
    assert r["tokenizer_check"]["ok"] is True


def test_non_tie_fails(monkeypatch):
    ctx, _ = _ctx(monkeypatch, [_item(), _item(src="r2:conc16_equality:i28", got=B, prefix=(60, 61, 63))],
                  lp=_lp(near_gap=0.5))
    r = G.divergence_judge(ctx)
    assert r["status"] == "FAIL", r["invalid_reasons"]
    assert r["items_not_near_tie"] == ["r1:conc32_equality:i8", "r2:conc16_equality:i28"]
    assert r["items"][0]["gap"] == pytest.approx(0.5) and r["items"][0]["class_got"] == "fragile"
    assert r["control"]["ok"] is False


def test_close_pair_off_the_argmax_fails(monkeypatch):
    """Review blocker: want and got 0.05 apart (v1 rule satisfied) but both 1.5 nat under the row's argmax X: the v2.3
    judge classes them fragile -> not a near tie -> FAIL (the v1 gap alone would have passed)."""
    ctx, _ = _ctx(monkeypatch, [_item(want=B, got=C)], lp=_lp(table={X: -0.5, B: -2.0, C: -2.05}), am_div=X)
    r = G.divergence_judge(ctx)
    it = r["items"][0]
    assert it["first_divergence_ok_v1"] is True and it["gap"] == pytest.approx(0.05) and it["argmax_is"] == "other"
    assert it["class_want"] == it["class_got"] == "fragile" and it["near_tie"] is False
    assert r["status"] == "FAIL", r["invalid_reasons"]


def test_near_tie_with_a_bad_continuation_fails(monkeypatch):
    """Review blocker: a near-tie flip followed by a got continuation far off the score program's argmax (stale KV /
    wrong lane after the flip) fails the per-sequence re-prefill judge -> FAIL."""
    tail = list(range(80, 90))
    ctx, _ = _ctx(monkeypatch, [_item(got_tail=tail)], bad=frozenset(tail))
    r = G.divergence_judge(ctx)
    assert r["items"][0]["near_tie"] is True and r["items_not_near_tie"] == []
    assert r["sequence_verdict"]["ok"] is False and r["items"][0]["judge_got"]["bad"] == 10
    assert r["control"]["ok"] is False and r["status"] == "FAIL", r["invalid_reasons"]


def test_gap_exactly_at_the_bar_is_not_a_near_tie(monkeypatch):
    """Binary-exact logprobs: gap 0.125 == bar 0.125 is NOT a near tie (strict <), 0.0625 is; got more likely than
    want by more than the bar fails too (no signed gap)."""
    bars = {"reprefill_near_tie": 0.125, "batched_solo_gap": 0.125}
    ctx, _ = _ctx(monkeypatch, [_item()], lp=_lp(table={A: -0.5, B: -0.625}), bars=bars)
    r = G.divergence_judge(ctx)
    assert r["items"][0]["gap"] == 0.125 and r["items"][0]["class_got"] == "fragile"
    assert r["items"][0]["near_tie"] is False and r["status"] == "FAIL", r["invalid_reasons"]
    ctx, _ = _ctx(monkeypatch, [_item()], lp=_lp(table={A: -0.5, B: -0.5625}), bars=bars)
    r = G.divergence_judge(ctx)
    assert r["items"][0]["near_tie"] is True and r["status"] == "PASS", r["invalid_reasons"]
    ctx, _ = _ctx(monkeypatch, [_item(want=B, got=A)], lp=_lp(near_gap=0.5))      # got = argmax, want 0.5 below
    r = G.divergence_judge(ctx)
    assert r["items"][0]["prefers"] == "got" and r["items"][0]["class_want"] == "fragile"
    assert r["items"][0]["near_tie"] is False and r["status"] == "FAIL"


def test_determinism_miss_is_invalid(monkeypatch):
    seen = {"n": 0}

    def lp(t):
        if t == B:
            seen["n"] += 1
            return -0.55 if seen["n"] == 1 else -0.56
        return _lp()(t)
    ctx, _ = _ctx(monkeypatch, [_item()], lp=lp)
    r = G.divergence_judge(ctx)
    assert r["items"][0]["determinism_ok"] is False and r["status"] == "INVALID"
    assert any("not deterministic" in x for x in r["invalid_reasons"])


def test_mismatch_item_is_invalid_and_never_judged(monkeypatch):
    bad = {"source": "r1:conc32_equality:i27", "i": 27, "mismatch": ["got: retokenized 25 tokens, server 26"]}
    ctx, _ = _ctx(monkeypatch, [_item(), bad])
    r = G.divergence_judge(ctx)
    assert r["status"] == "INVALID" and r["unjudgeable"] == ["r1:conc32_equality:i27"]
    assert r["n_compared"] == 1 and r["n_expected"] == 2
    assert any("retokenization mismatch" in x for x in r["invalid_reasons"])


def test_malformed_items_are_invalid(monkeypatch):
    broken = _item()
    broken["got_ids"] = broken["got_ids"][:2] + [99] + broken["got_ids"][3:]       # prefix disagrees
    oov = _item(got=V + 3)
    ctx, _ = _ctx(monkeypatch, [broken, oov])
    r = G.divergence_judge(ctx)
    assert r["status"] == "INVALID" and r["n_compared"] == 0
    assert G.divergence_item_problems(oov, V) and not G.divergence_item_problems(oov)


@pytest.mark.parametrize("edit, why", [
    (lambda it: it.update(completion_tokens=[99, 1]), "server completion_tokens"),
    (lambda it: it.update(finish=["weird", None]), "finish 'weird'"),
    (lambda it: it.update(finish=["stop", "length"]), "stop marker present != finish 'stop'"),
    (lambda it: it.update(prompt_tokens_server=25), "server prompt_tokens 25"),
    (lambda it: it.pop("prompt_tokens_server"), "malformed item"),
    (lambda it: it.pop("finish"), "malformed item"),
])
def test_server_evidence_is_rechecked_by_the_gate(monkeypatch, edit, why):
    """Review: the gate re-checks the counts / finish / stop marker / prompt count the item carries, independent of
    the preparer's `mismatch` key (an edited or hand-merged gate file cannot judge other tokens)."""
    it = _item()
    edit(it)
    probs = G.divergence_item_problems(it, V)
    assert any(why in x for x in probs), probs
    ctx, _ = _ctx(monkeypatch, [it])
    assert G.divergence_judge(ctx)["status"] == "INVALID"


def test_control_that_does_not_fail_is_invalid(monkeypatch):
    ctx, _ = _ctx(monkeypatch, [_item()], flat=True)               # a score program that cannot discriminate
    r = G.divergence_judge(ctx)
    assert r["control"]["ok"] is True and r["status"] == "INVALID"
    assert any("must-FAIL control" in x for x in r["invalid_reasons"])


def test_control_undecided_on_a_too_short_sequence_is_invalid(monkeypatch):
    """GATES §6: a sequence that cannot fail the per-sequence rule leaves the control undecided -> INVALID."""
    ctx, _ = _ctx(monkeypatch, [_item(prefix=(), got_tail=[])])    # got sequence = 1 token -> shifted n = 0
    r = G.divergence_judge(ctx)
    assert r["control"]["ok"] is None and r["status"] == "INVALID"


def test_served_tokenizer_disagreement_or_absence_is_invalid(monkeypatch):
    class Shifted(Tok):
        def encode(self, text):
            return [t + 1 for t in super().encode(text)]
    for tok in (Shifted(), None):
        ctx, _ = _ctx(monkeypatch, [_item()], tok=tok)
        r = G.divergence_judge(ctx)
        assert r["status"] == "INVALID", tok
        assert any("served tokenizer check" in x for x in r["invalid_reasons"])
        assert r["items"][0]["near_tie"] is True                  # still judged and reported
    ctx, _ = _ctx(monkeypatch, [_item()], tok=None, rank=1)    # followers never check (rank 0 seals)
    assert G.divergence_tokenizer_check(ctx, [_item()])["role"] == "follower"


def test_stop_marker_resolves_to_the_likelier_stop_id_which_must_be_near_tie(monkeypatch):
    pre = (60, 61, 62, 63, 64, 65)
    want_stop = _item(want=-1, got=B, prefix=pre)                  # sequential run stopped, concurrent went on
    got_stop = _item(src="b:conc32_equality:i12", want=A, got=-1, prefix=(60, 61, 62, 63, 66))
    ctx, _ = _ctx(monkeypatch, [want_stop, got_stop], lp=_lp(near_gap=0.08))
    r = G.divergence_judge(ctx)
    a, b = r["items"]
    assert a["want_tok"] == STOP_IDS[0] and a["stop_resolution"]["want"]["resolved"] == STOP_IDS[0]
    assert a["stop_resolution"]["want"]["class"] == {str(STOP_IDS[0]): "near_tie", str(STOP_IDS[1]): "fragile"}
    assert a["class_want"] == "near_tie" and a["class_got"] == "near_tie" and a["near_tie"] is True
    assert a["gap"] == pytest.approx(0.03) and a["prefers"] == "want"
    assert b["got_tok"] == STOP_IDS[0] and b["near_tie"] is True
    assert b["judge_got"]["class_at_divergence"] is None           # the stop id is not part of the judged text
    assert r["status"] == "PASS", r["invalid_reasons"]
    # the likelier stop id itself far from the argmax -> not a near tie, even though it is the closest to got
    ctx, _ = _ctx(monkeypatch, [want_stop], lp=_lp(table={STOP_IDS[0]: -0.7, B: -0.62}))
    r = G.divergence_judge(ctx)
    assert r["items"][0]["class_want"] == "fragile" and r["items"][0]["gap"] == pytest.approx(0.08)
    assert r["status"] == "FAIL", r["invalid_reasons"]


def test_identical_items_are_scored_once(monkeypatch):
    ctx, calls = _ctx(monkeypatch, [_item(), _item(src="r2:conc32_equality:i8")])
    r = G.divergence_judge(ctx)
    n_one = len(calls)
    ctx1, calls1 = _ctx(monkeypatch, [_item()])
    G.divergence_judge(ctx1)
    assert r["status"] == "PASS" and r["n_unique"] == 1 and r["n_sequences"] == 1 and r["n_compared"] == 2
    assert n_one == len(calls1)


def test_empty_items_invalid(monkeypatch):
    ctx, _ = _ctx(monkeypatch, [])
    r = G.divergence_judge(ctx)
    assert r["status"] == "INVALID"


def test_v1_contract_is_invalid(monkeypatch):
    ctx, calls = _ctx(monkeypatch, [_item()], bars={"reprefill_top1": None})
    r = G.divergence_judge(ctx)
    assert r["status"] == "INVALID" and not calls
    assert any("v2.3 judge" in x for x in r["invalid_reasons"])


def test_startup_programs_cover_every_scored_length(monkeypatch):
    long_p = list(range(100, 160))                                  # 60 prompt tokens
    items = [_item(), _item(prompt=long_p), {"source": "x", "mismatch": ["m"]}]
    rt = RuntimeConfig(decode_lane_buckets=(1, 4), batch_lanes=4, max_seq=128, prefill_chunks=(32, 64))
    cfg = types.SimpleNamespace(runtime=rt)
    keys = G.gate_programs(cfg, {"divergence_items": items}, "divergence_judge")
    assert G.divergence_lengths(items[0]) == [28, 29] and G.divergence_lengths(items[1]) == [64, 65]
    assert keys == [["score", 32], ["score", 64]]                  # 28, 29 -> 32; 64 -> 64; 65 -> 64 + 32
    ctx, calls = _ctx(monkeypatch, items[:2])
    G.divergence_judge(ctx)
    assert set(calls) == {28, 29, 64, 65}                          # every scored length is in the startup set


def test_step_preflight_and_ladder_template(repo_root):
    from ergo_tpu.runtime.worker import load_gate
    mod = load_gate("divergence_judge")
    lad = load_gate("ladder")
    g = json.loads((repo_root / "configs" / "ladder_l5_divergences.json").read_text(encoding="utf-8"))
    assert lad.check_spec(g) == (["divergence_judge"], {}) and g["divergence_items"] == []
    with pytest.raises(ValueError):                                 # the empty template is refused before a load
        lad.preflight({"run_id": "x", "gate": g})
    filled = dict(g, divergence_items=[_item(), {"source": "x", "mismatch": ["m"]}])
    lad.preflight({"run_id": "x", "gate": filled})                  # a mismatch item is recorded, not refused
    too_long = dict(g, divergence_items=[_item(prompt=list(range(40000)))])
    with pytest.raises(ValueError):
        mod.preflight({"run_id": "x", "gate": too_long})
    hf = repo_root / "fixtures" / "tokenizer" / "config.json"
    if not hf.is_file():
        pytest.skip("fixtures/tokenizer/config.json (gitignored) not present")
    from ergo_tpu.config import Config
    keys = lad.startup_programs(Config.load(hf), filled)
    assert keys == [["score", 1024]]                                # production prefill_chunks (1024,)
