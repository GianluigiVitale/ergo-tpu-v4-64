"""TPU bring-up gates (DESIGN §9.2) exercised end to end on CPU (review fix: they were NotImplementedError stubs):
a 4-layer TINY checkpoint in the real format with SQUARE shared-expert tensors (so both `shared_expert_layout` values
load) -> E loader -> F programs / Executor on the (8,4) mesh -> scripts/tpu/<gate>.run_gate(ctx) exactly as the worker
calls it. CPU numbers are not TPU evidence; this proves the gates run, pass on a faithful engine and fail on a
corrupted one. Every result is sealed under the parity contract (docs/GATES.md, PLAN B1): contract_sha,
n_compared == n_expected, a must-FAIL control that fails, status PASS / FAIL / INVALID."""
from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G

ROOT = Path(__file__).resolve().parents[2]
GATES = ("rounding_gate", "replica_gate", "layer_parity", "prefill_parity", "decode_parity", "bucket_parity")


def _gate(name):
    from ergo_tpu.runtime.worker import load_gate
    return load_gate(name)


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    from ergo_tpu.config import Config
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.reference.naive import default_special_ids
    from ergo_tpu.runtime.engine import Executor
    from ergo_tpu.runtime.programs import build_programs
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh
    cfg_d = dict(TINY, num_hidden_layers=4, shared_intermediate_size=TINY["hidden_size"])
    ckpt = make_checkpoint(tmp_path_factory.mktemp("gate_ckpt"), cfg_d, seed=0, profile="stable")
    cfg = Config.load(cfg_d, **dict(TINY_RUNTIME, kernels=kernels("xla")))
    mesh = fake_mesh(cfg)
    src = LocalFileSource(ckpt)
    w = load_weights(cfg, mesh, src)
    special = np.zeros(cfg.model.vocab_size, bool)
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    ex = Executor(cfg, mesh, progs, w)
    gate = {"layer_prompt_len": 24, "prefill_lengths": [40, 70], "decode_prompt_len": 24, "n_new": 10,
            "replica_sizes": [32, 4096]}
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "model": {"config": cfg_d, "verify": "standard"}, "gate": gate}, receipt=None,
               source=src, tokenizer=None, mask=special, channel=None)
    return ctx, ckpt


def _sealed_pass(r):
    assert r["status"] == "PASS" and r["ok"] is True, (r.get("status"), r.get("invalid_reasons"), r.get("fail_reasons"))
    assert r["contract_sha"] == G.contract_info()["sha"] and r["contract_sha"]
    assert r["n_compared"] == r["n_expected"] > 0
    assert r["control"]["ok"] is False, r["control"]


def test_every_parity_gate_defines_run_gate():
    for name in GATES:
        mod = _gate(name)
        assert callable(mod.run_gate)
        assert mod.NEEDS_WEIGHTS is (name not in ("rounding_gate", "replica_gate"))


@pytest.mark.slow
def test_weight_free_gates_pass_on_cpu(stack):
    ctx, _ = stack
    r = _gate("rounding_gate").run_gate(ctx)
    _sealed_pass(r)
    assert r["prefill_program"]["reduce_precision_ops"] >= 4 * ctx["cfg"].num_layers
    # audit L13: exact lowered rounding-point counts per layer kind (pinned), the program's lowered total == pinned,
    # compiled >= lowered (fusion may duplicate, nothing dropped)
    rp, pp = r["rounding_points"], r["prefill_program"]
    assert rp["ok"] and rp["per_kind"] == G.ROUNDING_POINTS[(True, "hlo")] and not rp["inconsistent"], rp
    assert rp["lowered_counts"] == [7, 25, 43, 59], rp
    assert pp["lowered_reduce_precision_ops"] == pp["pinned_lowered"] == 59 <= pp["reduce_precision_ops"], pp
    # a changed rounding point (pinned table off by one) FAILs; an unpinned kernel signature is INVALID
    import unittest.mock as um
    off = {k: dict(v) for k, v in G.ROUNDING_POINTS.items()}
    off[(True, "hlo")]["moe/global-NoPE"] += 1
    with um.patch.dict(G.ROUNDING_POINTS, off, clear=True):
        bad = _gate("rounding_gate").run_gate(dict(ctx, weights=None, programs=None, executor=None))
    assert bad["status"] == "FAIL" and bad["rounding_points"]["mismatch"] == {"moe/global-NoPE": (16, 17)}, bad
    with um.patch.dict(G.ROUNDING_POINTS, {}, clear=True):
        unp = _gate("rounding_gate").run_gate(dict(ctx, weights=None, programs=None, executor=None))
    assert unp["status"] == "INVALID" and any("no pinned rounding-point" in x for x in unp["invalid_reasons"])
    # as the worker runs it (NEEDS_WEIGHTS = False): the production prefill program compiled from abstract weights
    r = _gate("rounding_gate").run_gate(dict(ctx, weights=None, programs=None, executor=None))
    assert r["ok"] and r["prefill_program"]["args"] == "abstract weights", r
    r = _gate("replica_gate").run_gate(ctx)
    _sealed_pass(r)
    # 2 sizes x 3 axes x 3 ops + the "hier" op on the chip axis per size (PLAN PX1: replica_gate with the winner)
    assert len(r["cases"]) == 2 * 3 * 3 + 2 and r["control"]["mismatched_elements"] > 0, r
    hier = [c for c in r["cases"] if c["op"] == "hier"]
    assert len(hier) == 2 and all(c["axis"] == "chip" and c["mismatched_elements"] == 0 for c in hier)


@pytest.mark.slow
def test_layer_parity_both_layouts_and_fails_on_corrupt_weights(stack):
    ctx, ckpt = stack
    r = _gate("layer_parity").run_gate(ctx)
    print("\n[layer_parity]", json.dumps(r["max_added_rel_err"]), r["orientation_ratio"], r["tap_validity"])
    _sealed_pass(r)
    assert set(r["layouts"]) == {"in_out", "out_in"} and not r["skipped"]
    assert sorted(r["layouts"]["in_out"]) == [0, 1, 3]
    assert set(r["shared_orientation"]) == {1, 3}
    # review fix: the oracle orientation is fixed ([in, out], u6 B3 sources) and exactly the runtime layout passes
    assert r["oracle_shared_layout"] == "in_out" and r["passing_layouts"] == ["in_out"], r
    assert not all(x["ok"] for x in r["layouts"]["out_in"].values())
    # B2 / GATES v2 (audit A6): gated on own_rel_err (oracle layer on the ENGINE's input) with the contract bars (no
    # TINY override needed), orientation >= 10x, kinds, growth, router sets equal the oracle's, taps valid
    assert r["gate_metric"] == "own_rel_err" and r["control"]["metric"] == "own_rel_err"
    io = r["layouts"]["in_out"]
    assert all(io[i]["own_rel_err"] is not None and io[i]["added_rel_err_rc"] is not None for i in (0, 1, 3))
    assert io[0]["own_rel_err"] == pytest.approx(io[0]["residual_rel_err"])       # layer 0: same input both sides
    assert r["max_gate_err"]["in_out"] == max(io[i]["own_rel_err"] for i in (0, 1, 3))
    assert not r["bars_overridden"] and r["orientation_ratio"]["out_in"] >= 10
    assert r["kinds"][0]["ffn"] == "dense" and r["kinds"][3] == {"ffn": "moe", "attn": "global-NoPE",
                                                                "kind": "moe/global-NoPE"}
    assert r["layouts"]["in_out"][0]["growth"] is None and r["layouts"]["in_out"][3]["growth"] > 0
    assert all(x["unexcused"] == 0 for x in r["router"].values()) and set(r["router"]) == {1, 3}
    assert r["tap_validity"]["ok"] and r["n_compared"] == 6


@pytest.mark.slow
def test_layer_parity_fails_on_a_wrong_runtime_orientation(stack):
    """Review fix: the ENGINE runs with the wrong `shared_expert_layout` (out_in loads the square shared tensors
    transposed). The gate used to build its oracle in the same orientation and passed; now the fixed-orientation
    oracle makes the runtime layout fail at layer 1 (first MoE layer), not at layer 0, and the other layout pass."""
    import dataclasses as dc
    from ergo_tpu.loader.load import load_weights
    ctx, _ = stack
    cfg = ctx["cfg"]
    cfg_bad = dc.replace(cfg, runtime=dc.replace(cfg.runtime, shared_expert_layout="out_in"))
    w_bad = load_weights(cfg_bad, ctx["mesh"], ctx["source"])
    # DR#7 tap validity: here the executor (score program) still holds the in_out weights, so the taps do not
    # represent the production program -> INVALID, never a verdict
    r = _gate("layer_parity").run_gate(dict(ctx, cfg=cfg_bad, weights=w_bad))
    assert r["status"] == "INVALID" and not r["tap_validity"]["ok"], r["invalid_reasons"]
    assert any("tap validity" in x for x in r["invalid_reasons"])
    ctx = dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], tap_validity=False)))
    r = _gate("layer_parity").run_gate(dict(ctx, cfg=cfg_bad, weights=w_bad))
    assert r["tap_validity"] == {"ok": None, "checked": False}
    print("\n[layer_parity wrong runtime layout]", r["fail_reasons"], r["layouts"]["out_in"][1])
    assert r["status"] == "FAIL" and r["ok"] is False and r["passing_layouts"] == ["in_out"], r
    assert r["layouts"]["out_in"][0]["ok"] and not r["layouts"]["out_in"][1]["ok"]
    assert any("runtime layout 'out_in' fails" in x for x in r["fail_reasons"])
    assert any("'in_out'" in x and "it passes instead" in x for x in r["fail_reasons"])
    # only the runtime layout compared (no reload): still fails, the oracle does not follow the runtime layout
    r2 = _gate("layer_parity").run_gate(dict(ctx, cfg=cfg_bad, weights=w_bad,
                                              run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], layouts=["out_in"]))))
    assert r2["status"] == "FAIL" and r2["orientation_check"] == "runtime layout only", r2


@pytest.mark.slow
def test_prefill_and_decode_parity_gates_pass_on_cpu(stack):
    ctx, _ = stack
    r = _gate("prefill_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=dict(
        ctx["run"]["gate"], determinism={"prompt": 40, "repeats": 2}))))
    print("\n[prefill_parity]", [{k: x[k] for k in ("p90_abs_dlogprob", "control_p90", "ok")} for x in r["prompts"]])
    _sealed_pass(r)
    assert r["replicas_equal"] and r["health"] and r["determinism"]["bitwise_equal"], r
    assert r["n_compared"] == 39 + 69 and r["bars"]["p90"] == pytest.approx(G.l3_bar(G.contract_info(None)["values"])) and r["oracle_source"] == "inline"
    r = _gate("decode_parity").run_gate(ctx)
    # measured (CPU): lane-bucket 4 flips a 0.0015-nat near tie of the b=1 run at token 3 of the plain prompt; the
    # gate excuses it only because the score program confirms the tie
    print("\n[decode_parity]", r["oracle"], r["decode_vs_reprefill"], r["batched_vs_solo"])
    assert all(x["ok"] and (x["equal"] or x["gap"] < 0.1) for x in r["batched_vs_solo"])
    _sealed_pass(r)
    assert r["n_expected"] == sum(r["expected_tokens"]) and r["control"]["bad"] > 0
    assert r["batched_eq_solo"] and len(r["tokens"]) == 2 and all(len(t) >= 1 for t in r["tokens"])
    assert all(o["n"] == len(t) for o, t in zip(r["oracle"], r["tokens"]))


@pytest.mark.slow
def test_bucket_parity_gate_passes_on_cpu(stack):
    """Audit #1: mid buckets (TINY: 2 and 4; Ergo: 5 and 8) give the solo tokens, near ties excused; sealed PASS with
    a discriminating control; a 0-nat bar (TINY-only override) leaves the control failing and the counts full."""
    ctx, _ = stack
    g = dict(ctx["run"]["gate"], buckets=[2, 4])
    assert G.gate_programs(ctx["cfg"], g, "bucket_parity") == [
        ["decode", 1], ["decode", 2], ["decode", 4], ["prefill", 32], ["score", 32], ["score", 64]]
    r = _gate("bucket_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=g)))
    print("\n[bucket_parity]", [(c["bucket"], c["live_lanes"], c["n_equal"], c["ok"]) for c in r["checks"]],
          r["control"])
    _sealed_pass(r)
    assert [(c["bucket"], c["live_lanes"]) for c in r["checks"]] == [(2, 2), (4, 3), (4, 4)]
    # GATES v2.3: the re-prefill judge's control (solo shifted by one) fails on the real TINY score rows
    assert r["n_compared"] == 9 and r["health"] and r["control"]["n"] >= 1 and r["control"]["ok"] is False
    # the v1 rule (v2.3 keys nulled, TINY-only override) still runs: its control flags a shifted token
    g1 = dict(g, bars_override={"reprefill_top1": None}, allow_bar_override="TINY")
    r1 = _gate("bucket_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=g1)))
    _sealed_pass(r1)
    assert r1["control"]["flagged"] >= 1 and "verdict" not in r1


# ------------------------------------------------------------------------------------------------ contract (B1)
def test_contract_sha_is_git_hash_object_and_values_complete():
    info = G.contract_info()
    assert info["error"] is None and info["values_missing"] == []
    try:
        out = subprocess.run(["git", "hash-object", "docs/GATES.md"], cwd=ROOT, capture_output=True, text=True,
                             timeout=30)
    except OSError:
        pytest.skip("git unavailable")
    assert out.returncode == 0 and out.stdout.strip() == info["sha"]
    assert G.git_blob_sha(b"a\r\nb\n") == G.git_blob_sha(b"a\nb\n")
    assert G.l3_bar(dict(info["values"], F=None)) == 0.1
    assert G.l3_bar(dict(info["values"], F=0.2)) == pytest.approx(0.3)
    assert G.l3_bar(dict(info["values"], F=0.01)) == 0.1


def _ok_res(**kw):
    return dict({"ok": True, "n_compared": 5, "n_expected": 5, "control": {"ok": False}}, **kw)


def test_seal_fail_closed_semantics(tmp_path):
    assert G.seal(None, "x", _ok_res())["status"] == "PASS"
    assert G.seal(None, "x", _ok_res(ok=False))["status"] == "FAIL"
    cases = {
        "ok is null": _ok_res(ok=None),
        "n_compared 4 != n_expected 5": _ok_res(n_compared=4),
        "n_compared / n_expected missing": {"ok": True, "control": {"ok": False}},
        "must-FAIL control missing": {"ok": True, "n_compared": 1, "n_expected": 1},
        "must-FAIL control did not fail": _ok_res(control={"ok": True}),
        "oracle cache miss": _ok_res(invalid_reasons=["oracle cache miss: prefill_rows"]),
        "contract bars overridden": _ok_res(bars_overridden=["near_tie"]),
    }
    for why, res in cases.items():
        r = G.seal(None, "x", res)
        assert r["status"] == "INVALID" and r["ok"] is None and any(why in x for x in r["invalid_reasons"]), (why, r)
    # FAIL + a short count is INVALID, not FAIL: a short count never yields a verdict
    assert G.seal(None, "x", _ok_res(ok=False, n_compared=0))["status"] == "INVALID"
    # overrides are fine only in TINY tests; "meas" gates need no control, counts optional
    tiny = {"gate": {"allow_bar_override": "TINY"}}
    assert G.seal({"run": tiny}, "x", _ok_res(bars_overridden=["near_tie"]))["status"] == "PASS"
    assert G.seal(None, "m", {"ok": True}, kind="meas")["status"] == "PASS"
    assert G.seal(None, "b", {"ok": True}, kind="bundle")["status"] == "INVALID"
    # contract missing / sha mismatch / no values block -> INVALID
    r = G.seal({"run": {"gate": {"contract_path": str(tmp_path / "nope.md")}}}, "x", _ok_res())
    assert r["status"] == "INVALID" and r["contract_sha"] is None
    r = G.seal({"run": {"contract_sha": "0" * 40}}, "x", _ok_res())
    assert r["status"] == "INVALID" and "contract_sha" in r["invalid_reasons"][0]
    (tmp_path / "c.md").write_text("no block", encoding="utf-8")
    r = G.seal({"run": {"gate": {"contract_path": str(tmp_path / "c.md")}}}, "x", _ok_res())
    assert r["status"] == "INVALID" and r["contract_sha"] == G.git_blob_sha(b"no block")
    assert G.status_of({"ok": True}) == "INVALID" and G.status_of(None) == "INVALID"
    with pytest.raises(ValueError, match="unknown keys"):
        G.contract_values({"run": {"gate": {"bars_override": {"p90": 1}}}})


class FakeStore:
    def __init__(self):
        self.d = {}

    def set(self, k, v):
        self.d[k] = v


class FakeChannel:
    def __init__(self, store):
        self.store = store
        self.beats = 0

    def _k(self, *a):
        return "/".join(a)

    def _probe(self, k):
        return self.store.d.get(k)

    def aborted(self):
        return None

    def heartbeat(self):
        self.beats += 1


def test_finish_followers_adopt_rank0_status():
    st = FakeStore()
    lead = {"channel": FakeChannel(st), "num_processes": 2, "rank": 0, "run": {"gate": {}}}
    r0 = G.finish(lead, "g", _ok_res(n_compared=3))           # short count -> INVALID on rank 0
    assert r0["status"] == "INVALID"
    fol = dict(lead, rank=1)
    r1 = G.finish(fol, "g", {"ok": True})                      # followers' local ok=True is overridden
    assert r1["status"] == "INVALID" and r1["ok"] is None and r1["role"] == "follower"
    assert r1["contract_sha"] == r0["contract_sha"] and r1["n_compared"] == 3
    G.finish(lead, "h", _ok_res())
    assert G.finish(fol, "h", {"ok": False})["status"] == "PASS"


# ------------------------------------------------------------------------------------------------ L2 replay (B2)
# r20261202-231137 (8 hosts, --layers 4): residual / branch / input rel err are R1 [M]; added_rel_err of that file is
# not in R1, so the values below are [E] stand-ins of the same order (the real replay: layer_parity.py --replay on
# the B0 file). Old criterion (residual 1e-3 / branch 1e-2) failed in_out at layer 1; the B2 criterion passes it.
# audit A6: the added_rel_err values are now the REAL ones of w0 r20261202-231137/gate-layer_parity.rank0.json as read
# twice by the audit refuters (refute1/refute2-numerics-gates.md): in_out L0 9.42e-4, L1 3.95e-3 (input 9.42e-4),
# L3 1.465e-2 (input 1.273e-2, residual 1.607e-2), out_in L3 1.10. out_in L1 added_rel_err was not quoted: 0.6 stays
# an [E] stand-in (residual 0.68); out_in L0 = in_out L0 (dense, no shared expert). It is a v1 file: the replay is
# `legacy` (v1 metric vs the bars), not a GATES v2 verdict.
R1_L2 = {"layouts": {
    "in_out": {"0": {"residual_rel_err": 9.4e-4, "branch_rel_err": 8.3e-4, "input_rel_err": 0.0,
                     "added_rel_err": 9.42e-4},
               "1": {"residual_rel_err": 3.9e-3, "branch_rel_err": 4.2e-3, "input_rel_err": 9.42e-4,
                     "added_rel_err": 3.95e-3},
               "3": {"residual_rel_err": 1.607e-2, "branch_rel_err": 1.4e-2, "input_rel_err": 1.273e-2,
                     "added_rel_err": 1.465e-2}},
    "out_in": {"0": {"residual_rel_err": 9.4e-4, "branch_rel_err": 8.3e-4, "input_rel_err": 0.0,
                     "added_rel_err": 9.42e-4},
               "1": {"residual_rel_err": 0.68, "branch_rel_err": 0.7, "input_rel_err": 9.42e-4, "added_rel_err": 0.6},
               "3": {"residual_rel_err": 0.9, "branch_rel_err": 0.9, "input_rel_err": 0.68, "added_rel_err": 1.10}}}}


def test_layer_replay_r1_in_out_pass_out_in_fail(tmp_path):
    mod = _gate("layer_parity")
    v = mod.replay(R1_L2, runtime_layout="in_out")
    assert v["ok"] and v["per_layout_ok"] == {"in_out": True, "out_in": False}
    assert v["legacy"] and v["metric"] == "added_rel_err" and v["orientation_ratio"]["out_in"] > 10
    # the real layer-3 v1 number uses 73 % of the MoE bar (audit A6: propagated input error, not the layer's own)
    assert v["layouts"]["in_out"][3]["added_rel_err"] / v["layouts"]["in_out"][3]["bar"] == pytest.approx(0.7325)
    v2 = mod.replay(R1_L2, runtime_layout="out_in")
    assert not v2["ok"] and any("runtime layout 'out_in' fails" in x for x in v2["fail_reasons"])
    # not discriminated: the other layout only 2x worse -> FAIL even though both pass their bars
    close = json.loads(json.dumps(R1_L2))
    for i, r in close["layouts"]["out_in"].items():
        r["added_rel_err"] = 2 * R1_L2["layouts"]["in_out"][i]["added_rel_err"]
    v3 = mod.replay(close, runtime_layout="in_out")
    assert not v3["ok"] and "not discriminated" in v3["fail_reasons"][0]
    p = tmp_path / "l2.json"
    p.write_text(json.dumps(R1_L2), encoding="utf-8")
    assert mod.main(["--replay", str(p)]) == 0 and mod.main(["--replay", str(p), "--runtime-layout", "out_in"]) == 1


# ------------------------------------------------------------------------------------------------ L3 rules (pure)
def test_l3_compare_bucket_rule_near_ties_and_nan():
    vals = G.contract_info()["values"]
    n = 1200
    rng = np.random.default_rng(0)
    ora = -np.abs(rng.standard_normal(n))
    lsm = np.log(np.full((n, 8), 1 / 8))
    rows = G.rows_from_logprobs(np.vstack([lsm, lsm[:1]]), [0] * (n + 1), 4)
    rows["target_logprob"] = ora
    eng = {"target_logprob": ora + 0.004, "argmax": rows["argmax"].copy(), "argmax_logprob": rows["max_logprob"]}
    r = G.l3_compare(eng, rows, vals, 0.1)
    assert r["ok"] and [b["n"] for b in r["buckets"]] == [512, 512, 176]
    # error only in [512, 1024): still < BAR, but > 2x bucket 0 -> bucket rule fails (cross-chunk bug signature)
    e2 = dict(eng, target_logprob=ora + np.where(np.arange(n) >= 512, 0.05, 0.004))
    r2 = G.l3_compare(e2, rows, vals, 0.1)
    assert r2["p90_abs_dlogprob"] < 0.1 and not r2["bucket_ok"] and not r2["ok"]
    # NaN in the engine is a failure, never skipped
    e3 = dict(eng, target_logprob=np.where(np.arange(n) % 3 == 0, np.nan, eng["target_logprob"]))
    assert not G.l3_compare(e3, rows, vals, 0.1)["ok"]
    # top-k-only rows: an engine argmax inside the oracle top-k within 0.1 nat is a near tie; outside top-k never
    lp = np.log(np.array([0.3, 0.29, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01]))
    lsm2 = np.tile(lp, (3, 1))
    rk = G.rows_from_logprobs(lsm2, [0, 1, 2], 3, keep_full=False)
    assert "lsm" not in rk and rk["topk_ids"][0].tolist() == [0, 1, 2]
    e4 = {"target_logprob": rk["target_logprob"], "argmax": np.array([1, 7])}
    r4 = G.l3_compare(e4, rk, vals, 0.1)
    assert r4["near_ties"] == 1 and r4["hard_flips"] == 1 and r4["top1_agree_or_near_tie"] == 0.5


def test_gate_programs_cover_chunks_buckets_and_rescoring():
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    cfg = Config.load(dict(TINY), **dict(TINY_RUNTIME))
    pp = G.gate_programs(cfg, {"prefill_prompts": [[5] * 40, [5] * 70]}, "prefill_parity")
    # 40 -> one 64-chunk; 70 -> 64 + 32 (engine.plan_chunks); prefill/check_replicas for the first prompt
    assert pp == [["check_replicas", None], ["prefill", 64], ["score", 32], ["score", 64]]
    dp = G.gate_programs(cfg, {"decode_prompt_len": 24, "n_new": 10}, "decode_parity")
    assert ["decode", 1] in dp and ["decode", 4] in dp and ["prefill", 32] in dp and ["score", 64] in dp
    assert G.gate_programs(cfg, {"layer_prompt_len": 24}, "layer_parity") == [["score", 32]]
    assert G.gate_programs(cfg, {"tap_validity": False}, "layer_parity") == []
    assert _gate("prefill_parity").startup_programs(cfg, {"prefill_lengths": [100]}) == [
        ["check_replicas", None], ["prefill", 64], ["score", 64]]


# ------------------------------------------------------------------------------------------------ oracle cache (B4 side)
class RowStore:
    """Fake B4 store: serves the inline oracle's rows as top-k only (no full rows), or nothing (miss)."""

    def __init__(self, ctx, mode="topk"):
        self.inline = G.InlineOracle(ctx)
        self.mode = mode

    def prefill_rows(self, ids):
        if self.mode == "miss":
            return None
        src = ids if self.mode == "topk" else list(ids[1:]) + [ids[0]]          # "wrong": rows of another prompt
        r = self.inline.prefill_rows(src)
        return {k: v for k, v in r.items() if k != "lsm"}

    def greedy_check(self, prompt, gen):
        r = self.inline.greedy_check(prompt, gen)
        return dict(r, n=r["n"] - 1) if self.mode == "short" else r


@pytest.mark.slow
def test_prefill_parity_cache_hit_miss_and_wrong_oracle(stack):
    ctx, _ = stack
    cfg_gate = dict(ctx["run"]["gate"], oracle_cache="fake://store")
    c = dict(ctx, run=dict(ctx["run"], gate=cfg_gate))
    r = _gate("prefill_parity").run_gate(dict(c, oracle_store=RowStore(ctx, "topk")))
    _sealed_pass(r)
    assert r["oracle_source"] == "cache"
    r = _gate("prefill_parity").run_gate(dict(c, oracle_store=RowStore(ctx, "miss")))
    assert r["status"] == "INVALID" and any("miss" in x for x in r["invalid_reasons"]) and r["n_compared"] == 0
    r = _gate("prefill_parity").run_gate(dict(c, oracle_store=RowStore(ctx, "wrong")))
    assert r["status"] == "FAIL", (r["status"], r["invalid_reasons"])


@pytest.mark.slow
def test_decode_parity_short_count_invalid_and_bar_override_rule(stack):
    ctx, _ = stack
    g = dict(ctx["run"]["gate"], oracle_cache="fake://store")
    r = _gate("decode_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=g), oracle_store=RowStore(ctx, "short")))
    assert r["status"] == "INVALID" and r["n_compared"] < r["n_expected"], r["invalid_reasons"]
    # a contract bar overridden on a real run -> INVALID; the same override in a TINY test is allowed (and FAILs)
    # (v2.3 share rule (v2.4 off-rate key nulled) with a bar above 1 fails every sequence; v1 keys overridden too)
    g2 = dict(ctx["run"]["gate"], bars_override={"decode_reprefill_gap": 0.0, "batched_solo_gap": 0.0,
                                                  "reprefill_top1": 1.01, "reprefill_off_rate": None})
    r = _gate("decode_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=g2)))
    assert r["status"] == "INVALID" and r["bars_overridden"] == ["batched_solo_gap", "decode_reprefill_gap",
                                                                 "reprefill_off_rate", "reprefill_top1"]
    r = _gate("decode_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=dict(g2, allow_bar_override="TINY"))))
    assert r["status"] == "FAIL"


# ------------------------------------------------------------------------------------------------ prompt sets v2 (B3)
def _mgp():
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_gate_prompts", ROOT / "scripts" / "make_gate_prompts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def v2():
    m = _mgp()
    return m, m.build_v2(ROOT / "fixtures" / "tokenizer", [480, 600, 1000, 1030, 1250, 2100], bench_lanes=16,
                         spec_prompts=21)


def test_prompts_v2_exact_lengths_coverage_chunks(v2):
    from ergo_tpu.config import CTRL
    m, out = v2
    g = out["gate"]
    assert g["_lengths"] == {"prefill_prompts": [65, 987, 1030, 2100, 70],
                             "decode_prompts": [65, 480, 600, 1000, 1030, 1250, 2100, 66], "layer_prompts": [987]}
    for key, lens in g["_lengths"].items():
        assert [len(p) for p in g[key]] == lens
    assert g["layer_prompts"][0] == g["prefill_prompts"][1]          # one 987 prompt for L2 and L3
    assert g["decode_prompts"][4] == g["prefill_prompts"][2]          # 1030 shared by L3 / L4 (one oracle entry)
    # thinking (ends ctrl1) first, non-thinking long prompts + the 66-token variant (end ctrl2: re-prefill runs)
    assert g["decode_prompts"][0][-1] == CTRL["ctrl1"]
    assert all(p[-1] == CTRL["ctrl2"] for p in g["decode_prompts"][1:])
    assert g["_coverage"] == {"511-513": 480, "1023-1025": 1000, "639-641": 600, "1279-1281": 1250}
    assert [list(c) for c in g["_chunks"]["1030"]] == [[1024, 1024], [1024, 6]]
    assert [list(c) for c in g["_chunks"]["2100"]] == [[1024, 1024], [1024, 1024], [1024, 52]]
    with pytest.raises(ValueError, match="miss windows"):
        m.build_v2(ROOT / "fixtures" / "tokenizer", [480, 1000])


def test_prompts_v2_real_nonrepeating_deterministic(v2):
    import hashlib
    m, out = v2
    again = m.build_v2(ROOT / "fixtures" / "tokenizer", [480, 600, 1000, 1030, 1250, 2100], bench_lanes=16,
                       spec_prompts=21)
    for k in ("gate", "perf", "spec"):
        assert again[k]["_sha_all"] == out[k]["_sha_all"]
    g = out["gate"]
    assert g["_sha"]["prefill_prompts"] == hashlib.sha256(json.dumps(g["prefill_prompts"]).encode()).hexdigest()
    assert set(g["_source_sha"]) == set(m.CORPUS)
    # no repeated 24-token window inside any long prompt (the v1 long prompt repeated its paragraphs)
    for p in g["prefill_prompts"][1:4] + g["decode_prompts"][1:7]:
        grams = [tuple(p[i:i + 24]) for i in range(len(p) - 24)]
        assert len(set(grams)) == len(grams), len(p)
    perf, spec = out["perf"], out["spec"]
    lens = perf["_lengths"]["bench_prompts"]
    assert len(lens) == 16 and lens[0] == 500 and lens[-1] == 1000 and len(set(lens)) == 16
    assert [len(p) for p in perf["bench_prompts"]] == lens
    assert len({tuple(p) for p in perf["bench_prompts"]}) == 16
    sl = spec["_lengths"]["spec_prompts"]
    assert len(sl) == 21 and 600 in sl and 1100 in sl and [len(p) for p in spec["spec_prompts"]] == sl


def test_heldout_prompts_regenerate_and_are_disjoint(v2):
    """Track expert-balance (review 2026-12-03 finding 1): the held-out prompts committed in
    configs/ladder_route_stats.json regenerate exactly from HELDOUT_BENCH_CORPUS, share no paragraph with CORPUS and no
    32-token window with the bench / gate prompts (control: bench vs spec prompts, same corpus, DO share windows);
    a request that would wrap the held-out corpus fails."""
    m, out = v2
    h = m.build_heldout_bench(ROOT / "fixtures" / "tokenizer", 16)
    lad = json.loads((ROOT / "configs" / "ladder_route_stats.json").read_text(encoding="utf-8"))
    assert h["heldout_prompts"] == lad["route_prompts"][16:] and h["_sha_all"] == lad["_heldout_prompts_sha256"]
    assert h["_lengths"]["heldout_prompts"] == out["perf"]["_lengths"]["bench_prompts"]    # same length profile
    assert lad["route_prompts"][:16] == out["perf"]["bench_prompts"]
    assert set(h["_source_sha"]) == set(m.HELDOUT_BENCH_CORPUS) and not set(m.HELDOUT_BENCH_CORPUS) & set(m.CORPUS)

    def grams(ps, n=32):
        return {tuple(p[i:i + n]) for p in ps for i in range(len(p) - n + 1)}
    g = out["gate"]
    train = grams(out["perf"]["bench_prompts"] + g["prefill_prompts"] + g["decode_prompts"]
                  + out["spec"]["spec_prompts"])
    assert not grams(h["heldout_prompts"]) & train
    assert grams(out["perf"]["bench_prompts"]) & grams(out["spec"]["spec_prompts"])          # control
    with pytest.raises(ValueError, match="wraps"):
        m.build_heldout_bench(ROOT / "fixtures" / "tokenizer", 40)


def test_prompts_cli_writes_three_files_and_v1_unchanged(tmp_path):
    m = _mgp()
    out = tmp_path / "gate_prompts_v2.json"
    assert m.main(["--out", str(out), "--long-lengths", "480,600,1000,1030,1250,2100", "--bench-lanes", "4",
                   "--spec-prompts", "3"]) == 0
    g = json.loads(out.read_text(encoding="utf-8"))
    assert g["_lengths"]["decode_prompts"][1:7] == [480, 600, 1000, 1030, 1250, 2100]
    assert len(json.loads((tmp_path / "perf_prompts.json").read_text())["bench_prompts"]) == 4
    assert len(json.loads((tmp_path / "spec_prompts.json").read_text())["spec_prompts"]) == 3
    v1 = tmp_path / "v1.json"
    assert m.main(["--out", str(v1)]) == 0
    assert json.loads(v1.read_text())["_lengths"] == [65, 987, 70]
    with pytest.raises(SystemExit):
        m.main(["--out", str(v1), "--bench-lanes", "2"])


# ------------------------------------------------------------------------------------------------ audit 2026-12-03
def test_layer_errors_own_and_rc_remove_the_propagated_error():
    """Audit A6: a FAITHFUL layer fed a perturbed input. The v1 added_rel_err charges the layer with the propagated
    error ((rc-1)*dIn + the branch response); own_rel_err (oracle layer on the engine input) is 0; added_rel_err_rc
    removes the identity part exactly (only the branch response stays)."""
    rng = np.random.default_rng(0)
    h, t = 64, 16
    rc = rng.uniform(0.6, 0.9, h)
    w = rng.standard_normal((h, h)) / np.sqrt(h)

    def layer(x):                                   # out = rc*h + s*branch(h), branch nonlinear
        return rc * x + 0.4 * np.tanh(x @ w)
    a_in = rng.standard_normal((t, h))
    b_in = a_in + 1e-2 * rng.standard_normal((t, h))
    e = G.layer_errors(a_in, layer(a_in), b_in, layer(b_in), own_out=layer(b_in), rc=rc)
    assert e["own_rel_err"] == 0.0
    assert e["added_rel_err"] > e["added_rel_err_rc"] > 1e-3      # both charge the faithful layer; own does not
    lin = G.layer_errors(a_in, rc * a_in, b_in, rc * b_in, rc=rc)        # pure identity part: rc removes it exactly
    assert lin["added_rel_err_rc"] < 1e-12 < lin["added_rel_err"]
    # a real own error is seen by all three
    bad = G.layer_errors(a_in, layer(a_in), a_in, layer(a_in) * 1.01, own_out=layer(a_in), rc=rc)
    assert bad["own_rel_err"] == pytest.approx(0.01) and bad["added_rel_err_rc"] > 0


def test_absolute_scores_and_deferred_summary():
    p = [5, 1, 2, 3]
    sc = {"target_logprob": np.log([0.5, 0.25, 1.0]), "argmax": np.array([1, 0, 3])}
    a = G.absolute_scores([p, [1, 2]], [sc, G.OracleDeferred("x")])
    assert a["n"] == 3 and a["nll"] == pytest.approx(-(np.log(0.5) + np.log(0.25)) / 3)
    assert a["top1_acc"] == pytest.approx(2 / 3) and a["per_prompt"][1]["n"] == 0
    d = G.deferred_summary([{"ok": True}, G.OracleDeferred("x")], [True, None], True)
    assert d["provisional_ok"] and d["n_deferred"] == 1 and d["n_missed"] == 0
    assert not G.deferred_summary([G.OracleMiss("m"), G.OracleDeferred("x")], [None, None], True)["provisional_ok"]
    assert not G.deferred_summary([G.OracleDeferred("x")], [False, None], True)["provisional_ok"]
    assert not G.deferred_summary([G.OracleDeferred("x")], [None], False)["provisional_ok"]


def test_cache_noise_floor_reads_engine_pert_entries(monkeypatch):
    """Audit A3: L3 reads the engine-pert entries of the B6a cache (65 / 987) for a report-only F_cache."""
    from ergo_tpu.reference import cache as C
    monkeypatch.setattr(C, "oracle_code_sha", lambda *a, **k: "c" * 64)
    params = dict(index_sha="i", mode="engine", mxfp8_act=True, shared_layout="in_out", round_route_bf16=False,
                  code_sha="c" * 64)
    p65, p987, p70 = list(range(65)), list(range(987)), list(range(70))
    ent = {}

    def put(ids, pert, off):
        k = C.OracleKey.make(ids=ids, **params, perturb_seed=1234 if pert else None)
        n = len(ids) - 1
        ent[k.digest] = {"target_logprob": np.full(n, -1.0) + off, "argmax": np.zeros(n, np.int64),
                         "max_logprob": np.zeros(n), "topk_ids": np.zeros((n, 1), np.int64),
                         "topk_logprob": np.zeros((n, 1)), "ids": ids}
    put(p65, False, 0.0), put(p65, True, 0.02), put(p987, False, 0.0)          # 987: pert entry missing

    class Cache:
        errors: list = []

        def get(self, key):
            return ent.get(key.digest)

    store = C.GateStore(Cache(), params)
    ctx = {"run": {"gate": {}}}
    nf = G.cache_noise_floor(ctx, types.SimpleNamespace(cache=types.SimpleNamespace(store=store)), [p65, p987, p70])
    assert nf["F_cache"] == pytest.approx(0.02) and nf["report_only"] and nf["contract_F"] == G.contract_info(None)["values"]["F"]
    assert nf["missing"] == [{"len": 987, "engine": True, "engine_pert": False}]
    assert nf["bar_if_F_cache"] == pytest.approx(0.1)                       # max(0.1, 1.5 * 0.02)
    assert G.cache_noise_floor(ctx, G.DeniedOracle(ctx), [p65]) is None      # no cache store -> nothing


def test_gate_progress_event_and_file(tmp_path, monkeypatch):
    from ergo_tpu.runtime import observe
    seen = []
    monkeypatch.setattr(observe, "log", lambda ev, **f: seen.append((ev, f)))
    ctx = {"rank": 0, "run": {"run_id": "r", "paths": {"run_dir": str(tmp_path / "run")}}}
    G.gate_progress(ctx, "prefill_parity", health=True, replicas_equal=True, determinism={"bitwise_equal": True})
    assert seen == [("gate_progress", {"gate": "prefill_parity", "rank": 0, "health": True, "replicas_equal": True,
                                       "determinism": {"bitwise_equal": True}})]
    f = json.loads((tmp_path / "run" / "gate-prefill_parity.progress.rank0.json").read_text(encoding="utf-8"))
    assert f["replicas_equal"] is True


class PartialStore(RowStore):
    """Fake B6a cache: rows only for the prompt lengths in `lens` (the rest is a miss -> deferred); no greedy rows."""

    def __init__(self, ctx, lens):
        super().__init__(ctx, "topk")
        self.lens = set(lens)

    def prefill_rows(self, ids):
        return super().prefill_rows(ids) if len(ids) in self.lens else None

    def greedy_check(self, prompt, gen):
        return None


@pytest.mark.slow
def test_ladder_b1_oracle_mode_defer_with_cache_on_tiny(stack, tmp_path, monkeypatch):
    """Audit A3 / B1 / B6 on TINY, the ladder_b1 oracle keys (defer + cache): L3 answers the cached prompt at once and
    defers the other (todo written, INVALID, provisional_ok); L4 defers every greedy check (todo, not a dead INVALID);
    the device evidence (gate_progress) is emitted BEFORE the first oracle request; absolute NLL / top-1 reported."""
    from ergo_tpu.runtime import observe
    ctx, _ = stack
    order = []
    monkeypatch.setattr(observe, "log", lambda ev, **f: order.append(ev))
    todo = tmp_path / "run" / "oracle_todo.json"
    g = dict(ctx["run"]["gate"], oracle="defer", oracle_cache="fake://b6a", oracle_todo=str(todo))
    c = dict(ctx, run=dict(ctx["run"], gate=g), oracle_store=PartialStore(ctx, {40}))
    real = G.DeferOracle._add

    def add(self, item):
        order.append("oracle_request")
        return real(self, item)
    monkeypatch.setattr(G.DeferOracle, "_add", add)
    r = _gate("prefill_parity").run_gate(c)
    assert order.index("gate_progress") < order.index("oracle_request")
    assert r["status"] == "INVALID" and r["oracle_source"] == "defer"
    assert [x.get("oracle") for x in r["prompts"]] == [None, "deferred"] and r["prompts"][0]["ok"]
    assert r["deferred"] == {"n_deferred": 1, "n_missed": 0, "device_ok": True, "compared_ok": True,
                             "provisional_ok": True}
    ab = r["absolute"]
    assert ab["report_only"] and ab["engine"]["n"] == 39 + 69 and ab["oracle"]["n"] == 39
    assert 0 < ab["engine"]["nll"] < 50 and 0 <= ab["engine"]["top1_acc"] <= 1
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert [len(it["ids"]) for it in t["items"]] == [40, 70]           # hits are recorded too (one checker pass)
    order.clear()
    r4 = _gate("decode_parity").run_gate(c)
    assert order.index("gate_progress") < order.index("oracle_request")
    assert r4["status"] == "INVALID" and all(o["oracle"] == "deferred" for o in r4["oracle"])
    assert r4["deferred"]["provisional_ok"] and r4["deferred"]["n_deferred"] == len(r4["tokens"])
    t = json.loads(todo.read_text(encoding="utf-8"))
    assert {it["gate"] for it in t["items"]} == {"prefill_parity", "decode_parity"}


@pytest.mark.slow
def test_layer_parity_rc_metric_and_tap_layer_cap(stack):
    """Audit A6 (minimum alternative "rc") and L8 (the taps program runs only up to max(layers) without tap validity
    and gathers only the needed layers)."""
    ctx, _ = stack
    g = dict(ctx["run"]["gate"], l2_metric="rc", layouts=["in_out"])
    r = _gate("layer_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=g)))
    _sealed_pass(r)
    assert r["gate_metric"] == "added_rel_err_rc" and "own_rel_err" not in r["layouts"]["in_out"][1]
    with pytest.raises(ValueError, match="l2_metric"):
        _gate("layer_parity").run_gate(dict(ctx, run=dict(ctx["run"], gate=dict(g, l2_metric="legacy"))))
    ids = list(range(1, 25))
    taps = G.prefill_taps(ctx["cfg"], ctx["mesh"], ctx["weights"], ctx["executor"].state, ids, layers=[0, 1])
    assert len(taps) == 2 and all(t is not None and t.shape[0] == 24 for t in taps)
    full = G.prefill_taps(ctx["cfg"], ctx["mesh"], ctx["weights"], ctx["executor"].state, ids)
    assert len(full) == 4 and np.array_equal(full[1], taps[1])
    sparse, ext = G.prefill_taps(ctx["cfg"], ctx["mesh"], ctx["weights"], ctx["executor"].state, ids, layers=[1],
                                 head=True, with_extras=True)
    assert len(sparse) == 4 and sparse[0] is None and sparse[3] is None and np.array_equal(sparse[1], full[1])
    assert ext["head_target_logprob"].shape == (23,)


@pytest.mark.slow
def test_layer_parity_dump_rows(stack, tmp_path):
    """gate.dump_rows (diagnostic): engine residual rows per layer + router rows saved to <run_dir>/taps-dump.npz,
    equal to the taps program's rows; the verdict is unchanged."""
    ctx, _ = stack
    g = dict(ctx["run"]["gate"], l2_metric="rc", layouts=["in_out"], dump_rows=[2, 5, 999])
    run = dict(ctx["run"], gate=g, paths=dict(ctx["run"].get("paths") or {}, run_dir=str(tmp_path)))
    r = _gate("layer_parity").run_gate(dict(ctx, run=run))
    _sealed_pass(r)
    assert r["taps_dump"]["rows"] == [2, 5] and r["taps_dump"]["n_layers"] == len(r["layers"])
    z = np.load(tmp_path / "taps-dump.npz")
    ids = [int(t) for t in z["ids"]]
    full = G.prefill_taps(ctx["cfg"], ctx["mesh"], ctx["weights"], ctx["executor"].state, ids)
    for i in r["layers"]:
        assert np.array_equal(z[f"h_out_L{i}"], full[i][[2, 5]])
    assert z["idx_L1"].shape[0] == 2 and z["head_target_logprob"].shape == (len(ids) - 1,)
    # taps_small_kv: fresh chunk-sized KV (diagnostic memory fix) gives the same taps and still passes tap validity
    small, ext = G.prefill_taps(ctx["cfg"], ctx["mesh"], ctx["weights"], ctx["executor"].state, ids, head=True,
                                with_extras=True, small_kv=True)
    for i in r["layers"]:
        np.testing.assert_allclose(small[i], full[i], rtol=0, atol=1e-6)
    r2 = _gate("layer_parity").run_gate(dict(ctx, run=dict(run, gate=dict(g, taps_small_kv=True))))
    _sealed_pass(r2)
    assert r2["tap_validity"]["ok"]
    # dump_only: row-subset gather in-program (fits the activation reserve), same rows, report-only (INVALID)
    z.close()
    (tmp_path / "taps-dump.npz").unlink()
    r3 = _gate("layer_parity").run_gate(dict(ctx, run=dict(run, gate=dict(g, taps_small_kv=True, dump_only=True))))
    assert r3["status"] == "INVALID" and r3["tap_validity"]["ok"], r3.get("invalid_reasons")
    z3 = np.load(tmp_path / "taps-dump.npz")
    for i in r["layers"]:
        np.testing.assert_allclose(z3[f"h_out_L{i}"], full[i][[2, 5]], rtol=0, atol=1e-6)


@pytest.mark.slow
def test_layer_parity_own_metric_obeys_the_inline_policy(stack, monkeypatch):
    """review-fixes MED 3 (DR#4/DR#8): the own_rel_err layer oracle runs naive layers on rank-0 host CPU; on a
    full-depth real model (not synthetic, not partial-layer) it is refused (INVALID), never run while the pod is
    held; per-layer oracle wall times are recorded on an allowed run."""
    ctx, _ = stack
    g = dict(ctx["run"]["gate"], layouts=["in_out"])
    c = dict(ctx, run=dict(ctx["run"], gate=g))
    ok = _gate("layer_parity").run_gate(c)
    assert ok["status"] == "PASS" and set(ok["own_oracle_s"]) == {"in_out:0", "in_out:1", "in_out:3"}
    monkeypatch.setattr(G, "synthetic_model", lambda ctx: False)
    monkeypatch.setattr(G, "oracle_provider", lambda ctx: G.InlineOracle(ctx))
    r = _gate("layer_parity").run_gate(c)
    assert r["status"] == "INVALID" and r["n_compared"] == 0
    assert any("own metric needs an inline layer oracle" in x for x in r["invalid_reasons"]), r["invalid_reasons"]
    assert "own_oracle_s" not in r


def test_l4_greedy_ok_calibrated_rule():
    from ergo_tpu.runtime.gates import l4_greedy_ok
    v1 = {"decode_top1": None, "decode_max_gap": None}
    assert l4_greedy_ok(v1, 10, 10, 0, []) and not l4_greedy_ok(v1, 10, 9, 0, [{"gap": 0.5}])
    v21 = {"decode_top1": 0.83, "decode_max_gap": 3.8}
    assert l4_greedy_ok(v21, 64, 56, 2, [{"gap": 1.0}] * 6)            # 58/64 = 0.906, gaps small
    assert not l4_greedy_ok(v21, 64, 50, 2, [{"gap": 1.0}] * 12)       # 52/64 = 0.81 < 0.83
    assert not l4_greedy_ok(v21, 64, 63, 0, [{"gap": 4.2}])            # one huge flip
    assert not l4_greedy_ok(v21, 64, 63, 0, [{"gap": None, "gap_lower_bound": 2.0}])   # unknown gap: fail closed
    assert not l4_greedy_ok(v21, 0, 0, 0, [])
