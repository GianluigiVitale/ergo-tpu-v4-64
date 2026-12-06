"""Group A: layer-streamed oracle == full oracle; reads only routed experts and needed embedding rows."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ergo_tpu.reference import naive
from ergo_tpu.reference.stream import LocalStateSource, StreamOracle

pytestmark = pytest.mark.filterwarnings("ignore:Mismatch dtype between input and weight")


@pytest.mark.parametrize("mode", ["engine", "sglang"])
def test_stream_equals_forward_logits(tiny_state, prompt, mode):
    cfg, st = tiny_state
    want = naive.forward_logits(cfg, st, prompt, mode=mode)
    got = StreamOracle(LocalStateSource(st), cfg, mode=mode).prefill_logits(prompt)
    assert torch.equal(got, want)


def test_stream_reads_only_routed_experts_and_rows(tiny_state, prompt):
    cfg, st = tiny_state
    src = LocalStateSource(st)
    oracle = StreamOracle(src, cfg, head_row_chunk=128)
    logits = oracle.prefill_logits(prompt)
    torch.testing.assert_close(logits, naive.forward_logits(cfg, st, prompt), rtol=1e-5, atol=1e-5)
    full_reads = {name for name, idx in src.reads if idx == ()}
    assert not any(n.endswith(("up_proj", "down_proj", "_scale")) and "shared" not in n for n in full_reads)
    assert "tok_embeddings.weight" not in full_reads and "output.weight" not in full_reads
    emb_rows = [idx for name, idx in src.reads if name == "tok_embeddings.weight"]
    assert len(emb_rows) == len(set(prompt))
    stats = oracle.router_stats(prompt, range(1, cfg["num_hidden_layers"]))
    for layer, counts in stats.items():
        assert counts.sum() == len(prompt) * cfg["num_experts_per_tok"]
        read = {idx[0].start for name, idx in src.reads if name == f"layers.{layer}.feed_forward.up_proj"}
        assert read == set(np.nonzero(counts)[0].tolist())


def test_residual_taps(tiny_state, prompt):
    cfg, st = tiny_state
    taps = StreamOracle(LocalStateSource(st), cfg).residual_taps(prompt, [0, 2])
    assert set(taps) == {0, 2}
    h = naive.embed(cfg, st, prompt)
    for layer in range(3):
        h_in = h
        h, t = naive.layer_forward(cfg, st, layer, h, np.arange(len(prompt)))
        if layer in taps:
            assert torch.equal(taps[layer]["h_in"], h_in) and torch.equal(taps[layer]["h_out"], h)
            assert torch.equal(taps[layer]["xa"], t["xa"])
    assert "idx" in taps[2] and "idx" not in taps[0]


# ------------------------------------------------------------------------------------------------ B4 prefill_many
from ergo_tpu.reference.stream import Job, perturb_bf16_ulp  # noqa: E402


def _jobs(prompt):
    p2 = prompt[:10]
    return [Job("eng", tuple(prompt), "engine", True, None, True), Job("eng-off", tuple(prompt), "engine", False),
            Job("pert", tuple(prompt), "engine", True, 7, True), Job("sg", tuple(p2), "sglang", False),
            Job("f32", tuple(p2), "fp32", False)]


def test_prefill_many_equals_prefill_logits_bitwise(tiny_state, prompt):
    cfg, st = tiny_state
    jobs = _jobs(prompt)
    got = StreamOracle(LocalStateSource(st), cfg, head_row_chunk=128).prefill_many(jobs, threads=4)
    for j in jobs:
        if j.perturb_seed is not None:
            continue
        want = StreamOracle(LocalStateSource(st), cfg, mode=j.mode, mxfp8_act=j.mxfp8_act).prefill_logits(list(j.ids))
        assert np.array_equal(got[j.name]["logits"], want.numpy()), j.name
    assert not np.array_equal(got["eng"]["logits"], got["eng-off"]["logits"])
    assert not np.array_equal(got["eng"]["logits"], got["pert"]["logits"])
    # taps == residual_taps (h_in / h_out / xf / idx) on every layer
    taps = StreamOracle(LocalStateSource(st), cfg).residual_taps(prompt, range(cfg["num_hidden_layers"]))
    tr = got["eng"]["taps"]
    assert sorted(tr) == list(range(cfg["num_hidden_layers"]))
    for i, t in taps.items():
        for k in ("h_in", "h_out", "xf"):
            assert np.array_equal(tr[i][k], t[k].numpy()), (i, k)
        if "idx" in t:
            assert np.array_equal(tr[i]["idx"], t["idx"].numpy())
    # router margins: NaN on the dense layer 0, >= 0 on MoE layers
    m = got["eng"]["router_margin"]
    assert m.shape == (cfg["num_hidden_layers"], len(prompt))
    assert np.isnan(m[0]).all() and (m[1:] >= 0).all()


def test_prefill_many_reads_each_layer_once_and_dequantizes_each_expert_once(tiny_state, prompt):
    cfg, st = tiny_state
    jobs = _jobs(prompt)
    src = LocalStateSource(st)
    o = StreamOracle(src, cfg, head_row_chunk=128)
    got = o.prefill_many(jobs, threads=4)
    from collections import Counter
    c = Counter((n, tuple((s.start, s.stop) for s in idx)) for n, idx in src.reads)
    dup = {k: v for k, v in c.items() if v > 1}
    assert not dup, list(dup)[:5]                     # every tensor / expert row / head chunk read exactly once
    # each (layer, which, expert) dequantized once for all jobs: count = 2 x |union of routed experts| per layer
    used = 0
    for layer in range(1, cfg["num_hidden_layers"]):
        s = set()
        for j in jobs:
            if j.taps:
                idx = got[j.name]["taps"][layer]["idx"]
            else:
                so = StreamOracle(LocalStateSource(st), cfg, mode=j.mode, mxfp8_act=j.mxfp8_act)
                idx = so.residual_taps(list(j.ids), [layer])[layer]["idx"].numpy()
            s |= set(np.asarray(idx).ravel().tolist())
        used += 2 * len(s)
    # with prefetch, every expert of each MoE layer is dequantized ONCE up front in parallel (B6a speed-up): the count
    # is 2 x n_experts per MoE layer (>= the routed union, never more than once per expert)
    n_moe = sum(1 for layer in range(cfg["num_hidden_layers"]) if layer >= cfg.get("num_dense_blocks", 1))
    assert used <= o.last_stats["dequantized"] == 2 * cfg["num_experts"] * n_moe


def test_prefill_many_without_prefetch_reads_only_routed_experts(tiny_state, prompt):
    cfg, st = tiny_state
    src = LocalStateSource(st)
    StreamOracle(src, cfg).prefill_many([Job("e", tuple(prompt))], prefetch=False)
    stats = StreamOracle(LocalStateSource(st), cfg).router_stats(prompt, range(1, cfg["num_hidden_layers"]))
    for layer, counts in stats.items():
        read = {idx[0].start for name, idx in src.reads if name == f"layers.{layer}.feed_forward.up_proj"}
        assert read == set(np.nonzero(counts)[0].tolist())


def test_prefill_many_resumes_after_a_kill_bitwise(tiny_state, prompt, tmp_path):
    cfg, st = tiny_state
    jobs = _jobs(prompt)
    ref = StreamOracle(LocalStateSource(st), cfg).prefill_many(jobs)

    class Killed(Exception):
        pass

    def kill_at_3(layer, info):
        if layer == 3:
            raise Killed

    ck = tmp_path / "ck"
    with pytest.raises(Killed):
        StreamOracle(LocalStateSource(st), cfg).prefill_many(jobs, ckpt_dir=ck, on_layer=kill_at_3)
    prog = __import__("json").loads((ck / "progress.json").read_text())
    assert prog["layer"] == 3 and len(list(ck.glob("L*.npz"))) <= 2
    src = LocalStateSource(st)
    o = StreamOracle(src, cfg)
    got = o.prefill_many(jobs, ckpt_dir=ck)
    assert o.last_stats["resumed_from"] == 3
    assert not any(n.startswith(("layers.0.", "layers.1.", "layers.2.", "layers.3.")) for n, _ in src.reads)
    for j in jobs:
        assert np.array_equal(got[j.name]["logits"], ref[j.name]["logits"]), j.name
        assert np.array_equal(got[j.name]["router_margin"], ref[j.name]["router_margin"], equal_nan=True)
    for i in range(cfg["num_hidden_layers"]):
        assert np.array_equal(got["eng"]["taps"][i]["h_out"], ref["eng"]["taps"][i]["h_out"])
    # a checkpoint of other jobs (or another oracle config) is not resumed: it starts over
    o2 = StreamOracle(LocalStateSource(st), cfg, mxfp8_act=False)
    o2.prefill_many(jobs[:1], ckpt_dir=ck)
    assert o2.last_stats["resumed_from"] is None
    # a subset of the stored jobs resumes (done marker aside, the last layer is stored)
    o3 = StreamOracle(LocalStateSource(st), cfg, mxfp8_act=False)
    o3.prefill_many(jobs[:1], ckpt_dir=ck)
    assert o3.last_stats["resumed_from"] == cfg["num_hidden_layers"] - 1


def test_perturb_bf16_ulp_moves_every_element_by_one_ulp():
    import ml_dtypes
    rng = np.random.default_rng(0)
    x = rng.standard_normal((6, 64)).astype(ml_dtypes.bfloat16).astype(np.float32)
    x[0, :4] = 0.0
    a = perturb_bf16_ulp(torch.from_numpy(x), 3).numpy()
    b = perturb_bf16_ulp(x, 3).numpy()
    assert np.array_equal(a, b) and not np.array_equal(a, perturb_bf16_ulp(x, 4).numpy())
    nz = x != 0
    bx = x[nz].astype(ml_dtypes.bfloat16).view(np.uint16).astype(np.int32) & 0x7FFF
    ba = a[nz].astype(ml_dtypes.bfloat16).view(np.uint16).astype(np.int32) & 0x7FFF
    assert np.array_equal(a[nz].astype(ml_dtypes.bfloat16).astype(np.float32), a[nz])   # bf16 in -> bf16 out
    step = np.abs(ba - bx)                 # the neighbouring bf16 value; 2 steps only below an exact power of two
    pow2 = np.frexp(np.abs(x[nz]))[0] == 0.5
    assert np.all((step == 1) | ((step == 2) & pow2))
    assert np.all(np.sign(a) * np.sign(x) >= 0) and np.all(a[0, :4] > 0)
    # f32 input (the checkpoint embedding): |dx| = 2^(e-8) up to the f32 rounding of the sum
    y = rng.standard_normal(1000).astype(np.float32)
    d = np.abs(perturb_bf16_ulp(y, 1).numpy().astype(np.float64) - y)
    assert np.allclose(d, np.ldexp(1.0, np.frexp(np.abs(y))[1] - 8), rtol=2.0 ** -14, atol=0)


def test_prefill_many_f32_store_and_parallel_jobs_bitwise_equal(tiny_state, prompt):
    """B6a speed-ups (store_f32 + job_threads) must not change a single bit of any job's result."""
    cfg, st = tiny_state
    jobs = _jobs(prompt)
    ref = StreamOracle(LocalStateSource(st), cfg, head_row_chunk=128).prefill_many(jobs, threads=4)
    fast = StreamOracle(LocalStateSource(st), cfg, head_row_chunk=128).prefill_many(
        jobs, threads=4, store_f32=True, job_threads=4)
    for j in jobs:
        a, b = ref[j.name], fast[j.name]
        assert np.array_equal(np.asarray(a["logits"]), np.asarray(b["logits"])), j.name
        assert np.array_equal(np.asarray(a["router_margin"]), np.asarray(b["router_margin"]), equal_nan=True), j.name
