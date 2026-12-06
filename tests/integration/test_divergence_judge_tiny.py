"""divergence_judge (L5 GO rule (d), GATES v2.3 judge) on the TINY model through the REAL production programs ((8,4)
CPU mesh): a real near tie (the greedy token and its closest competitor at some row of a solo greedy run, found with
the reference oracle and confirmed on the score program: both within reprefill_near_tie of the row's argmax), with
each side continued by the production greedy decode, PASSES (both classes agree / near tie, the got continuation
passes the re-prefill judge, the shifted must-FAIL control fails); the same divergence with got forced to a clearly
non-tie token FAILS (control still fails). Every scored length is in the startup set. CPU numbers are not TPU
evidence; this proves the step runs on real score rows and discriminates."""
from __future__ import annotations

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G
from tests.integration.test_gates import _gate, stack  # noqa: F401  (module-scoped TINY stack fixture)

N_CONT = 12                         # greedy tokens after the divergent token (a decidable shifted control)


class Tok:
    """Stub served tokenizer for the rank-0 re-encode check: text = space-separated ids."""

    def encode(self, text):
        return [int(x) for x in text.split()]


def _text(ids):
    return " ".join(str(int(t)) for t in ids if int(t) != G.DIV_STOP)


def _item(src, p, pre, want_ids, got_ids):
    wi, gi = [int(t) for t in want_ids], [int(t) for t in got_ids]
    return {"source": src, "i": 0, "prompt_ids": list(p), "prefix_ids": list(pre), "want_tok": wi[len(pre)],
            "got_tok": gi[len(pre)], "want_ids": wi, "got_ids": gi, "prompt_text": _text(p), "want_text": _text(wi),
            "got_text": _text(gi), "finish": ["length", "length"], "completion_tokens": [len(gi), len(wi)],
            "prompt_tokens_server": len(p)}


def _find_near_tie(ctx):
    """(prompt, prefix, greedy token, competitor, non-tie token) from a solo greedy run on TINY."""
    import torch
    b_solo = min(ctx["cfg"].runtime.decode_lane_buckets)
    V = ctx["cfg"].model.vocab_size
    oracle = G.make_oracle(ctx)
    special = G.special_mask(ctx)
    tie = float(G.contract_values(ctx)[0]["reprefill_near_tie"])
    for seed in range(7, 15):
        p = G.default_prompt(V, 24, seed)
        gen = G.greedy_lanes(ctx, [p], 8, b_solo)[0][0]
        lg = oracle.prefill_logits(list(p) + list(gen[:-1]))
        lg = lg if isinstance(lg, torch.Tensor) else torch.as_tensor(np.asarray(lg))
        lsm = torch.log_softmax(lg.double(), -1).numpy()
        rows = []
        for k, w in enumerate(gen):
            r = lsm[len(p) - 1 + k].copy()
            r[special] = -np.inf
            d = np.abs(r - r[w])
            d[w] = np.inf
            rows.append((float(d.min()), k, int(w), int(np.argmin(d)), int(np.argmin(np.where(np.isinf(r), 0, r)))))
        for g0, k, w, b, low in sorted(rows):
            if g0 > 0.05:
                break
            row = list(p) + list(gen[:k])
            sw, sb = G.run_score(ctx, row + [w]), G.run_score(ctx, row + [b])
            la, lb = float(sw["target_logprob"][-1]), float(sb["target_logprob"][-1])
            alp = float(sw["argmax_logprob"][-1])
            if abs(la - lb) < tie / 2 and alp - min(la, lb) < tie / 2:
                return p, list(gen[:k]), w, b, low
    pytest.fail("no near tie found on TINY (8 prompts x 8 rows)")


@pytest.mark.slow
def test_divergence_judge_on_tiny(stack, monkeypatch):  # noqa: F811
    ctx, _ = stack
    b_solo = min(ctx["cfg"].runtime.decode_lane_buckets)
    p, pre, w, b, low = _find_near_tie(ctx)

    def cont(tok):                  # the side's own production greedy continuation after the divergent token
        return list(pre) + [int(tok)] + list(G.greedy_lanes(ctx, [list(p) + list(pre) + [int(tok)]], N_CONT,
                                                            b_solo)[0][0])
    want_ids, got_ids, low_ids = cont(w), cont(b), cont(low)
    tie = _item("tiny:conc16_equality:i0", p, pre, want_ids, got_ids)
    forced = _item("tiny:conc32_equality:i0", p, pre, want_ids, low_ids)
    scored = []
    real_score = G.run_score

    def rec_score(c, ids, targets=None):
        scored.append(len(ids))
        return real_score(c, ids, targets)
    monkeypatch.setattr(G, "run_score", rec_score)
    mod = _gate("divergence_judge")
    run = dict(ctx["run"], gate={"steps": ["divergence_judge"], "divergence_items": [tie]})
    tctx = dict(ctx, run=run, tokenizer=Tok())
    mod.check_static(ctx["cfg"].runtime, run["gate"])
    r = mod.run_gate(tctx)
    it = r["items"][0]
    print("\n[divergence_judge tie]", {k: it[k] for k in ("gap", "class_want", "class_got", "argmax_is")},
          it["judge_got"], r["control"])
    assert r["status"] == "PASS", (r["invalid_reasons"], r["items"], r["sequence_verdict"])
    assert it["near_tie"] is True and it["determinism_ok"] and it["class_got"] in ("agree", "near_tie")
    assert r["control"]["ok"] is False and r["control"]["undecided"] == []
    assert it["judge_got"]["n"] == len(got_ids) and it["judge_got"]["ok"]

    run2 = dict(run, gate={"steps": ["divergence_judge"], "divergence_items": [tie, forced]})
    r = mod.run_gate(dict(tctx, run=run2))
    print("[divergence_judge forced non-tie]", r["items"][1]["gap"], r["items"][1]["class_got"], r["control"])
    assert r["status"] == "FAIL", r["invalid_reasons"]
    assert r["items_not_near_tie"] == ["tiny:conc32_equality:i0"] and r["items"][1]["class_got"] in ("fragile", "bad")
    assert r["control"]["ok"] is False and r["control"]["n"] == 2

    # every length the judge actually scored on the real program is in the startup set the worker AOT-compiles
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    keys = {tuple(k) for k in mod.startup_programs(ctx["cfg"], run2["gate"])}
    need = {("score", c) for n in set(scored) for c, _ in plan_prompt_chunks(n, ctx["cfg"].runtime)}
    assert scored and need <= keys, (sorted(set(scored)), sorted(keys))
    assert set(scored) <= {n for it_ in (tie, forced) for n in G.divergence_lengths(it_)}
