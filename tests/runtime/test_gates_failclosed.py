"""Day-0 review fixes (review:0, fail-closed lens) on the pure parts of runtime/gates.py: must-FAIL controls must
fail on every prompt (#3), determinism required off synthetic models (#2), the deferred todo is per run and matched
against the result (#5), explicit inline only on synthetic / partial-layer runs (#9), unsealed follower verdicts."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G


def _vals():
    vals, _ = G.contract_values(None)
    return vals


def _rows(n, v=8, seed=0):
    rng = np.random.default_rng(seed)
    lsm = G.log_softmax(rng.normal(size=(n, v)) * 3)
    ids = list(rng.integers(0, v, size=n + 1))
    rows = G.rows_from_logprobs(lsm, ids)
    eng = {"target_logprob": rows["target_logprob"].copy(), "argmax": rows["argmax"].copy(),
           "argmax_logprob": rows["max_logprob"].copy()}
    return ids, eng, rows


def test_prefill_control_must_fail_on_every_prompt():
    vals = _vals()
    bar = G.l3_bar(vals)
    p1, e1, r1 = _rows(40, seed=1)
    # a constant-row prompt: the shifted control equals the real rows -> the control PASSES on this prompt
    lsm = np.tile(G.log_softmax(np.arange(8.0)), (40, 1))
    p2 = [3] * 41
    r2 = G.rows_from_logprobs(lsm, p2)
    e2 = {"target_logprob": r2["target_logprob"].copy(), "argmax": r2["argmax"].copy(),
          "argmax_logprob": r2["max_logprob"].copy()}
    one = G.prefill_oracle_verdict([p1], [e1], [r1], vals, bar, True)
    assert one["ok"] and one["control"]["ok"] is False and one["control"]["per_prompt_ok"] == [False]
    both = G.prefill_oracle_verdict([p1, p2], [e1, e2], [r1, r2], vals, bar, True)
    assert both["ok"] and both["control"]["per_prompt_ok"] == [False, True] and both["control"]["ok"] is True
    sealed = G.seal(None, "prefill_parity", dict(both, n_expected=both["n_compared"]))
    assert sealed["status"] == "INVALID" and any("must-FAIL" in x for x in sealed["invalid_reasons"])
    none = G.prefill_oracle_verdict([p1], [e1], [G.OracleMiss("miss")], vals, bar, True)
    assert none["control"]["ok"] is None


def test_decode_control_must_fail_on_every_prompt():
    res = {"health": True, "batched_eq_solo": True, "decode_vs_reprefill": []}
    fail_ctl = {"n": 4, "ok": True, "control": {"n": 3, "bad": 2, "ok": False}}
    pass_ctl = {"n": 4, "ok": True, "control": {"n": 3, "bad": 0, "ok": True}}
    no_ctl = {"n": 1, "ok": True, "control": {"n": 0, "bad": 0, "ok": None}}
    v = G.decode_oracle_verdict(res, [[1], [2]], [fail_ctl, fail_ctl], [4, 4], G.CONTRACT_DEFAULTS)
    assert v["control"]["ok"] is False
    v = G.decode_oracle_verdict(res, [[1], [2]], [fail_ctl, pass_ctl], [4, 4], G.CONTRACT_DEFAULTS)
    assert v["control"]["ok"] is True and v["control"]["per_prompt_ok"] == [False, True]
    v = G.decode_oracle_verdict(res, [[1], [2]], [fail_ctl, no_ctl], [4, 1], G.CONTRACT_DEFAULTS)
    assert v["control"]["ok"] is None             # a compared prompt without a control verdict: undecided
    v = G.decode_oracle_verdict(res, [[1], [2]], [fail_ctl, G.OracleMiss("m")], [4, 4], G.CONTRACT_DEFAULTS)
    assert v["control"]["ok"] is False and v["invalid_reasons"]    # the miss itself makes it INVALID


def test_determinism_required_off_synthetic_models():
    assert G._determinism_reasons({"determinism": None, "determinism_required": True})
    assert G._determinism_reasons({"determinism": None})                       # legacy result: required
    assert not G._determinism_reasons({"determinism": None, "determinism_required": False})
    assert not G._determinism_reasons({"determinism": {"bitwise_equal": True}, "determinism_required": True})


def _ctx(tmp_path, run_id="r1", flavor=None, override=None, gate=None):
    rt = SimpleNamespace(mxfp8_act=True, round_route_weights_bf16=False, num_layers_override=override)
    cfg = SimpleNamespace(model=SimpleNamespace(vocab_size=16, num_hidden_layers=64), runtime=rt)
    mcfg = {"model_flavor": flavor} if flavor else {"hidden_size": 8192}
    g = dict({"oracle": "defer", "oracle_todo": str(tmp_path / "oracle_todo.json")}, **(gate or {}))
    return {"cfg": cfg, "mask": np.zeros(16, bool), "rank": 0, "num_processes": 1, "channel": None,
            "source": None, "run": {"run_id": run_id, "gate": g, "model": {"config": mcfg}}}


def test_inline_only_on_synthetic_or_partial_layer_runs(tmp_path):
    full = G.oracle_provider(_ctx(tmp_path, gate={"oracle": "inline"}))
    assert isinstance(full, G.DeniedOracle)                    # explicit inline on the full real model: refused
    with pytest.raises(G.OracleMiss, match="partial-layer"):
        full.prefill_rows([1, 2])
    part = G.oracle_provider(_ctx(tmp_path, override=2, gate={"oracle": "inline"}))
    assert isinstance(part, G.InlineOracle)
    assert isinstance(G.oracle_provider(_ctx(tmp_path, flavor="tiny", gate={"oracle": "inline"})), G.InlineOracle)
    assert isinstance(G.oracle_provider(_ctx(tmp_path, override=2, gate={"oracle": "auto"})), G.DeniedOracle)


def test_defer_todo_is_per_run_and_matched_against_the_result(tmp_path):
    todo = tmp_path / "oracle_todo.json"
    # a stale todo of another attempt is replaced, never appended to
    todo.write_text(json.dumps({"run_id": "old", "items": [{"gate": "decode_parity", "kind": "greedy_check",
                                                           "prompt": [9], "gen": [9]}]}), encoding="utf-8")
    d = G.oracle_provider(_ctx(tmp_path))
    with pytest.raises(G.OracleDeferred):
        d.greedy_check([1, 2], [3, 4])
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert t["run_id"] == "r1" and [it["prompt"] for it in t["items"]] == [[1, 2]]
    # a second call of the same gate in the same run replaces that gate's items
    d2 = G.oracle_provider(_ctx(tmp_path))
    for p, g in (([5, 6], [7, 8]), ([5, 6, 7], [1, 1])):
        with pytest.raises(G.OracleDeferred):
            d2.greedy_check(p, g)
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert [it["prompt"] for it in t["items"]] == [[5, 6], [5, 6, 7]]

    class P:
        source = "fake"

        def greedy_check(self, prompt, gen):
            return {"n": len(gen), "ok": True, "n_bad": 0, "n_over_max_gap": 0,
                    "control": {"n": len(gen) - 1, "bad": 1, "ok": False}}

    base = {"health": True, "batched_eq_solo": True, "decode_vs_reprefill": [], "expected_tokens": [2, 2],
            "prompt_lens": [2, 3], "tokens": [[7, 8], [1, 1]], "run_id": "r1", "status": "INVALID"}
    ok = G.complete_deferred(t, {"decode_parity": base}, P())["decode_parity"]
    assert ok["status"] == "PASS", ok["invalid_reasons"]
    other = G.complete_deferred(t, {"decode_parity": dict(base, run_id="r2")}, P())["decode_parity"]
    assert other["status"] == "INVALID" and any("run_id" in x for x in other["invalid_reasons"])
    toks = G.complete_deferred(t, {"decode_parity": dict(base, tokens=[[7, 8], [1, 2]])}, P())["decode_parity"]
    assert toks["status"] == "INVALID" and any("generated tokens" in x for x in toks["invalid_reasons"])


def test_follower_adopts_unsealed_verdict_as_invalid():
    class Ch:
        def _k(self, *a):
            return "/".join(a)

        def _probe(self, key):
            return json.dumps({"ok": True}).encode()

    ctx = {"channel": Ch(), "num_processes": 2, "rank": 1, "run": {"gate": {}}}
    r = G.finish(ctx, "x", {"ok": True})
    assert r["status"] == "INVALID" and r["ok"] is None
