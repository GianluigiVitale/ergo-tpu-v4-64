"""Audit B11: graded fault injection on the TINY model -- the power of L3 (prefill_parity) and L4 (decode_parity).

The existing must-FAIL controls are gross shifts (rows / tokens shifted by one). Here the ENGINE runs a subtly wrong
model while the oracle reads the faithful checkpoint (ctx["source"] is unchanged): a corrupted copy of one shard
(swapped experts, a scaled shared expert, a graded per-channel norm bias) or a RoPE table off by one position from a
chunk wrap on. Each fault must turn a PASS into FAIL (never INVALID, never PASS). The graded bias records the
detection threshold: a 1-bf16-ulp-scale bias on one layer is below L3's resolution (reported, not a failure of the
test), large biases must FAIL. CPU numbers are not TPU evidence; this measures the gates' power, not the engine."""
from __future__ import annotations

import dataclasses as dc
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G
from tests.integration.test_gates import _gate, stack  # noqa: F401  (module-scoped TINY stack fixture)

ULP = 2.0 ** -8          # bf16 relative ulp at 1.0


def _faulty_ckpt(ckpt: Path, out: Path, name_fn) -> Path:
    """Copy of `ckpt` with name_fn(tensors) applied to the shard holding the tensors it names (in place)."""
    from ergo_tpu.reference.naive import read_safetensors
    from ergo_tpu.synthetic.make_ckpt import write_safetensors
    shutil.copytree(ckpt, out)
    wm = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    names, fn = name_fn
    for shard in sorted({wm[n] for n in names}):
        t = read_safetensors(out / shard)
        fn(t)
        write_safetensors(out / shard, t)
    return out


def _engine_ctx(ctx, ckpt_dir: Path):
    """The gate ctx with the ENGINE weights loaded from a faulty checkpoint; the oracle keeps the faithful source."""
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.runtime.engine import Executor
    w = load_weights(ctx["cfg"], ctx["mesh"], LocalFileSource(ckpt_dir))
    return dict(ctx, weights=w, executor=Executor(ctx["cfg"], ctx["mesh"], ctx["programs"], w))


def _swap_experts(layer: int, a: int, b: int):
    p = f"layers.{layer}.feed_forward."
    names = [p + n for n in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale")]

    def fn(t):
        for n in names:
            x = t[n].copy()
            x[[a, b]] = x[[b, a]]
            t[n] = x
    return names, fn


def _scale(name: str, factor):
    def fn(t):
        x = t[name]
        t[name] = (x.astype(np.float32) * np.asarray(factor, np.float32)).astype(x.dtype)
    return [name], fn


def _with_gate(ctx, **kw):
    return dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], **kw)))


# The committed contract carries REAL-model calibrations (F = 1.006, top1 0.83, decode_top1 0.83: GATES v2.1, B6a).
# These TINY power tests measure the gate mechanics with the v1 TINY bars (F None -> BAR 0.1, top1 0.95, every greedy
# token; the v1 decode-vs-re-prefill / batched-vs-solo max-gap rules: GATES v2.3 keys nulled), recorded as a
# TINY-only override (never allowed on a real run).
TINY_V1 = {"F": None, "top1": 0.95, "decode_top1": None, "decode_max_gap": None, "decode_bad_rate": None,
           "reprefill_top1": None, "decode_off_rate": None, "reprefill_off_rate": None}


def _tiny(ctx, extra=None):
    g = ctx["run"]["gate"]
    ov = dict(TINY_V1, **(g.get("bars_override") or {}), **(extra or {}))
    return _with_gate(ctx, bars_override=ov, allow_bar_override="TINY")


def _summary(r):
    return {"status": r["status"], "p90": [x.get("p90_abs_dlogprob") for x in r.get("prompts", [])],
            "top1": [x.get("top1_agree_or_near_tie") for x in r.get("prompts", [])],
            "bucket_ok": [x.get("bucket_ok") for x in r.get("prompts", [])]}


def _busiest_experts(ctx, layer: int) -> tuple[int, int]:
    """The two experts layer `layer` routes most rows of the gate prompts to (a swap of unused experts is a no-op:
    measured, experts 0 / 1 are never selected on these prompts)."""
    counts = np.zeros(ctx["cfg"].model.num_experts, np.int64)
    for ids in G.prompts_from_spec(ctx, "prefill_prompts", ctx["run"]["gate"]["prefill_lengths"]):
        _, ext = G.prefill_taps(ctx["cfg"], ctx["mesh"], ctx["weights"], ctx["executor"].state, ids[:64], router=True,
                                with_extras=True, layers=[layer])
        np.add.at(counts, np.asarray(ext["router"][layer]["idx"]).ravel(), 1)
    a, b = np.argsort(-counts, kind="stable")[:2]
    return int(a), int(b)


@pytest.fixture(scope="module")
def faults(stack, tmp_path_factory):  # noqa: F811
    ctx, ckpt = stack
    d = tmp_path_factory.mktemp("faults")
    # NOTE (measured): shared_down_proj x1.05 is a NO-OP fault (shared_expert_output_norm re-normalizes it); the
    # real "shared expert x1.05" fault is on the output-norm scale
    specs = {"swap_experts_l1": _swap_experts(1, *_busiest_experts(ctx, 1)),
             "shared_x1.05_l2": _scale("layers.2.feed_forward.shared_expert_output_norm.scale", 1.05)}
    rng = np.random.default_rng(7)
    h = ctx["cfg"].model.hidden_size
    sign = np.where(rng.random(h) < 0.5, -1.0, 1.0)
    for k in (1, 16, 64):             # graded per-channel bias of the layer-1 FFN output norm: k bf16 ulps
        specs[f"bias_{k}ulp_l1"] = _scale("layers.1.post_ffn_norm.weight", 1.0 + k * ULP * sign)
    return {name: _engine_ctx(ctx, _faulty_ckpt(Path(ckpt), d / name, s)) for name, s in specs.items()}


# Measured on TINY (CPU, 2026-12-03): faithful p90 0.019 / 0.016. L3 (BAR 0.1) does NOT see a swap of the two busiest
# experts of layer 1 (p90 0.028), the shared expert x1.05 on layer 2 (0.022) or a 1-16 ulp norm bias (<= 0.052); it
# FAILs only from about 64 ulps (0.16, top-1 0.95). L4 sees none of the first two. L2 (per layer) is the gate with the
# power for one-layer faults. The TINY "stable" profile damps the residual gates, so this bounds the power of L3/L4
# on TINY only; it is not a statement about the real model.
L3_BLIND_ON_TINY = ("swap_experts_l1", "shared_x1.05_l2", "bias_1ulp_l1", "bias_16ulp_l1")


@pytest.mark.slow
def test_l3_power_graded_weight_faults(stack, faults):  # noqa: F811
    ctx, _ = stack
    base = _gate("prefill_parity").run_gate(_tiny(ctx))
    assert base["status"] == "PASS", base["invalid_reasons"]
    got = {"faithful": _summary(base)}
    for name, fctx in faults.items():
        got[name] = _summary(_gate("prefill_parity").run_gate(_tiny(fctx)))
    print("\n[B11 L3 fault power]", json.dumps(got, indent=1))
    assert got["bias_64ulp_l1"]["status"] == "FAIL", got["bias_64ulp_l1"]
    assert all(got[n]["status"] in ("PASS", "FAIL") for n in faults)          # a fault is never INVALID
    # every fault moves the rows (the signal exists; below BAR it is a power limit, not a dead comparison)
    f0 = max(got["faithful"]["p90"])
    assert all(max(got[n]["p90"]) > f0 for n in ("swap_experts_l1", "shared_x1.05_l2", "bias_16ulp_l1")), got
    p = [max(got[f"bias_{k}ulp_l1"]["p90"]) for k in (1, 16, 64)]
    assert p[0] <= p[1] <= p[2], p
    # the documented power gap (review-fixes LOW 7): REPORT-only, never pinned; a stronger L3 that starts to FAIL
    # one of these must not break the suite (then update L3_BLIND_ON_TINY and docs/GATES.md §4)
    caught = [n for n in L3_BLIND_ON_TINY if got[n]["status"] != "PASS"]
    print("[B11 L3 blind spots on TINY] still blind:", [n for n in L3_BLIND_ON_TINY if n not in caught],
          "now caught:", caught)


# Measured (TINY, CPU): own_rel_err flags every one-layer fault at its layer (swap l1 7.2e-3, shared x1.05 l2
# 4.5e-3, 16-ulp bias l1 1.2e-2 vs faithful <= 9e-4), but the contract MoE bar 2e-2 (set for the v1 metric) is 3-30x
# above them: L2 PASSES all three under the contract bars. With TINY bars 3e-3 / 1e-3 it FAILs all and passes the
# faithful engine, i.e. the bar, not the metric, limits L2's power (maintainer decision: re-base the L2 bars for own_rel_err).
TINY_L2_BARS = {"added_bar_moe": 3e-3, "added_bar_dense": 1e-3}


@pytest.mark.slow
def test_l2_own_metric_localizes_the_faults_l3_misses(stack, faults):  # noqa: F811
    ctx, _ = stack

    def run(c, **kw):
        g = dict(c["run"]["gate"], layers=[0, 1, 2, 3], layouts=["in_out"], **kw)
        return _gate("layer_parity").run_gate(dict(c, run=dict(c["run"], gate=g)))
    base = run(ctx)
    own0 = {int(i): x["own_rel_err"] for i, x in base["layouts"]["in_out"].items()}
    tight = run(ctx, bars_override=TINY_L2_BARS, allow_bar_override="TINY")
    assert base["status"] == "PASS" and tight["status"] == "PASS", (base["fail_reasons"], tight["fail_reasons"])
    out = {}
    for name, layer in (("swap_experts_l1", 1), ("shared_x1.05_l2", 2), ("bias_16ulp_l1", 1)):
        r = run(faults[name])
        rt = run(faults[name], bars_override=TINY_L2_BARS, allow_bar_override="TINY")
        own = {int(i): x["own_rel_err"] for i, x in r["layouts"]["in_out"].items()}
        ratio = {i: own[i] / max(own0[i], 1e-30) for i in own}
        out[name] = {"contract": r["status"], "tiny_bars": rt["status"], "own": own, "ratio_vs_faithful": ratio}
        # the faulty layer's own error jumps (>= 5x faithful) and fails the TINY bar; downstream layers fed an
        # off-distribution input can move too (measured: swap l1 -> layer 3 own 6.9e-5 -> 2.0e-3, router / MXFP8
        # boundary flips), so the layer is named by the bar, not by the largest ratio
        assert ratio[layer] >= 5 and own[layer] > TINY_L2_BARS["added_bar_moe"], (name, out[name])
        assert rt["status"] == "FAIL" and any(str([layer]) in x or f'{layer}]' in x or f', {layer}' in x
                                               for x in rt["fail_reasons"]), (name, rt["fail_reasons"])
    print("\n[B11 L2 fault power]", json.dumps({"faithful": own0, **out}, indent=1, default=str))


@pytest.mark.slow
def test_l4_power_graded_weight_faults(stack, faults):  # noqa: F811
    out = {}
    for name in ("swap_experts_l1", "shared_x1.05_l2", "bias_64ulp_l1"):
        r = _gate("decode_parity").run_gate(_tiny(faults[name]))
        out[name] = {"status": r["status"], "oracle_ok": [o.get("ok") for o in r["oracle"]],
                     "batched_eq_solo": r["batched_eq_solo"], "invalid": r["invalid_reasons"]}
    print("\n[B11 L4 fault power]", json.dumps(out, indent=1))
    assert all(o["status"] in ("PASS", "FAIL") for o in out.values()), out


@pytest.mark.slow
def test_l3_rope_offset_at_a_chunk_wrap_needs_the_bucket_rule(stack):  # noqa: F811
    """RoPE angles off by one position from the chunk wrap at 64 on (the 70-token prompt is prefilled as 64 + 6):
    only rows whose local window crosses the wrap change (relative positions beyond it are intact), i.e. 6 of 69 rows.
    p90 alone cannot see a fault on < 10 % of the rows; the position-bucket rule must. On the real model the bucket
    edge 1024 sits on the chunk wrap; the TINY analogue is the edge 64 (contract override allowed on TINY only)."""
    import jax
    ctx, _ = stack
    w = ctx["weights"]
    wrap = 64
    cos, sin = (np.asarray(jax.device_get(a)) for a in (w.rope_cos, w.rope_sin))
    bad_cos, bad_sin = cos.copy(), sin.copy()
    bad_cos[wrap:-1], bad_sin[wrap:-1] = cos[wrap + 1:], sin[wrap + 1:]
    wb = dc.replace(w, rope_cos=jax.device_put(bad_cos, w.rope_cos.sharding),
                    rope_sin=jax.device_put(bad_sin, w.rope_sin.sharding))
    from ergo_tpu.runtime.engine import Executor
    fctx = dict(ctx, weights=wb, executor=Executor(ctx["cfg"], ctx["mesh"], ctx["programs"], wb))
    tiny_edges = dict(bars_override={"bucket_edges": [0, wrap]}, allow_bar_override="TINY")
    base = _gate("prefill_parity").run_gate(_tiny(ctx, tiny_edges["bars_override"]))
    plain = _gate("prefill_parity").run_gate(_tiny(fctx))
    edged = _gate("prefill_parity").run_gate(_tiny(fctx, tiny_edges["bars_override"]))
    print("\n[B11 L3 rope wrap]", json.dumps({"faithful_edges": _summary(base), "fault_plain": _summary(plain),
                                              "fault_edges": _summary(edged)}, indent=1))
    assert base["status"] == "PASS", base["invalid_reasons"]
    assert edged["status"] == "FAIL" and edged["prompts"][1]["bucket_ok"] is False, _summary(edged)
    # the 40-token prompt never reaches the wrap: identical to the faithful run there
    assert edged["prompts"][0]["p90_abs_dlogprob"] == base["prompts"][0]["p90_abs_dlogprob"]
