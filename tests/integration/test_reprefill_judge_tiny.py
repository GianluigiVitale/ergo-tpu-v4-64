"""GATES v2.3 re-prefill judge on the TINY model through the REAL production programs (prefill / decode / score on the
(8,4) CPU mesh): a faithful engine PASSES decode_parity and bucket_parity under the committed v2.3 contract, and
must-FAIL mutants of the decode path FAIL them. CPU numbers are not TPU evidence; this proves the judge runs on real
score rows, discriminates, and that its in-run control fails.

Mutants (wrapping gates.greedy_lanes, i.e. what the production decode loop handed back):
  - lane mix-up in a batched bucket (lane i reports lane i+1's tokens): batched vs solo must FAIL (on two DISTINCT
    prompts, as in production: the default TINY pair is one prompt and its ctrl1 variant, whose continuations are
    too alike for 10 tokens under the v2.4 per-sequence allowance of 5);
  - a decode path that drifts from re-prefill (every 3rd solo token replaced by another id): decode vs re-prefill
    must FAIL."""
from __future__ import annotations

import pytest

from ergo_tpu.runtime import gates as G
from tests.integration.test_gates import _gate, stack  # noqa: F401  (module-scoped TINY stack fixture)


def _wrap(monkeypatch, *, rotate_buckets=(), corrupt_solo=False):
    real = G.greedy_lanes

    def greedy(ctx, prompts, n_new, b):
        toks, health = real(ctx, prompts, n_new, b)
        if b in rotate_buckets and len(toks) > 1:
            toks = toks[1:] + toks[:1]
        if corrupt_solo and b == min(ctx["cfg"].runtime.decode_lane_buckets):
            V = ctx["cfg"].model.vocab_size
            toks = [[(t + 101) % V if j % 3 == 2 else t for j, t in enumerate(g)] for g in toks]
        return toks, health
    monkeypatch.setattr(G, "greedy_lanes", greedy)


@pytest.mark.slow
def test_v23_judge_passes_faithful_and_fails_mutants_on_tiny(stack, monkeypatch):  # noqa: F811
    ctx, _ = stack
    vals = G.contract_values(ctx)[0]
    assert G.reprefill_rule_on(vals) and vals["decode_bad_rate"] is not None      # the committed contract is v2.3+
    assert vals["reprefill_off_rate"] is not None and vals["decode_off_rate"] is not None          # and v2.4
    g = dict(ctx["run"]["gate"], buckets=[2, 4])
    bctx = dict(ctx, run=dict(ctx["run"], gate=g))
    from ergo_tpu.config import CTRL
    V = ctx["cfg"].model.vocab_size
    two = [G.default_prompt(V, 24, 7), G.default_prompt(V, 24, 8) + [CTRL["ctrl1"]]]      # distinct, same lengths
    mctx = dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], decode_prompts=two)))
    mbctx = dict(ctx, run=dict(ctx["run"], gate=dict(g, decode_prompts=two)))

    r = _gate("bucket_parity").run_gate(bctx)
    print("\n[bucket_parity v2.3]", r["verdict"], r["control"])
    assert r["status"] == "PASS", (r["invalid_reasons"], r.get("verdict"))
    assert r["control"]["ok"] is False and r["control"]["n"] >= 1
    d = _gate("decode_parity").run_gate(ctx)
    print("[decode_parity v2.3]", d["decode_vs_reprefill_verdict"], d["batched_vs_solo_verdict"],
          d["reprefill_control"], d["l4_pooled_bad"])
    assert d["status"] == "PASS", (d["invalid_reasons"], d.get("decode_vs_reprefill_verdict"))
    assert d["reprefill_control"]["ok"] is False and d["l4_pooled_bad"]["ok"]
    assert all(r_ is not None for r_ in d["decode_vs_reprefill"])          # the thinking prompt is judged too

    d = _gate("decode_parity").run_gate(mctx)              # the distinct pair passes when faithful
    assert d["status"] == "PASS", (d["invalid_reasons"], d.get("batched_vs_solo_verdict"))

    with monkeypatch.context() as m:
        _wrap(m, rotate_buckets=(2, 4))
        r = _gate("bucket_parity").run_gate(mbctx)
        print("[bucket_parity lane mix-up]", r["verdict"]["pooled"], [c["ok"] for c in r["checks"]])
        assert r["status"] == "FAIL", r["invalid_reasons"]
        d = _gate("decode_parity").run_gate(mctx)
        print("[decode_parity lane mix-up]", d["batched_vs_solo_verdict"])
        assert d["status"] == "FAIL" and d["batched_eq_solo"] is False, d["invalid_reasons"]

    with monkeypatch.context() as m:
        _wrap(m, corrupt_solo=True)
        d = _gate("decode_parity").run_gate(ctx)
        print("[decode_parity re-prefill drift]", d["decode_vs_reprefill_verdict"])
        assert d["status"] == "FAIL" and d["decode_vs_reprefill_ok"] is False, d["invalid_reasons"]
