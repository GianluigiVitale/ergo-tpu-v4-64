"""SPEC-DECODE §8 G-S0 (CPU leg, reference half): spec/draft_ref.py (fp32 NumPy) == the torch transcription of the
vLLM DSpark path on the TINY draft, for each G-S0 variant; plus property checks of the index convention, causality,
RoPE pairing / table, sliding window and the Markov chain, each with a mutant that must FAIL."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ergo_tpu.config import DraftModelConfig
from ergo_tpu.numerics import rope_table
from ergo_tpu.spec import draft_ref as R

torch = pytest.importorskip("torch")
from tests.spec.torch_vllm_draft import Rope, VllmDSparkDraft  # noqa: E402

T_CTX = 24                                                         # context positions [0, 24), anchor at 24


@pytest.fixture(scope="module")
def setup(tiny_draft):
    d, dcfg, _ = tiny_draft
    cfg, p = R.load_draft(d)
    rng = np.random.default_rng(11)
    H, V = cfg.hidden_size, cfg.vocab_size
    taps = rng.standard_normal((T_CTX, len(cfg.target_layer_ids) * H)).astype(np.float32)
    taps = taps.astype(R.BF16).astype(np.float32)                  # the taps are bf16 values (§2)
    embed = rng.standard_normal((V, H)).astype(np.float32)          # target tok_embeddings (f32)
    lm = (rng.standard_normal((V, H)) * 1.5 / np.sqrt(H)).astype(R.BF16).astype(np.float32)   # target output (bf16)
    return cfg, dcfg, p, taps, embed, lm


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))


def run_both(setup, var: R.Variant, *, k=4, anchor=37, pos=T_CTX):
    cfg, dcfg, p, taps, embed, lm = setup
    ctx_pos = np.arange(T_CTX)
    K, V = R.context_from_taps(p, cfg, taps, ctx_pos, var)
    ref = R.draft_round(p, cfg, embed_table=embed, lm_head=lm, anchor=anchor, pos=pos, k=k, ctx_k=K, ctx_v=V,
                        ctx_pos=ctx_pos, var=var)
    tv = VllmDSparkDraft(dcfg, p, causal=var.block_causal,
                         neox=None if var.rope is None else var.rope == "neox")
    tk, tvv = tv.context_kv(torch.as_tensor(taps), torch.as_tensor(ctx_pos))
    out = tv.round(embed, lm, anchor, pos, k, tk, tvv, torch.as_tensor(ctx_pos), n_query=var.n_query,
                   embed_bf16=var.embed_cast == "bf16")
    return ref, out, (K, V), (tk.numpy(), tvv.numpy())


VARIANTS = {
    "vllm": R.VLLM,
    "bidirectional": R.Variant(block_causal=False),
    "embed_f32": R.Variant(embed_cast="f32"),
    "k_rows": R.Variant(n_query=4),
    "interleaved_rope": R.Variant(rope="interleaved"),
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_ref_equals_torch_vllm_transcription(setup, name):
    ref, out, (K, V), (tk, tv) = run_both(setup, VARIANTS[name])
    assert _rel(K, tk) <= 1e-5 and _rel(V, tv) <= 1e-5
    assert _rel(ref["hidden"], out["hidden"].numpy()) <= 1e-5
    assert _rel(ref["U"], out["U"].numpy()) <= 1e-5
    assert _rel(ref["logits"], out["logits"].numpy()) <= 1e-5
    assert list(ref["drafts"]) == out["drafts"]


def test_transcription_gate_can_fail(setup):
    """Mutant: the reference with the other RoPE pairing / causality must NOT match the vLLM transcription."""
    cfg, dcfg, p, taps, embed, lm = setup
    for wrong in (R.Variant(rope="interleaved"), R.Variant(block_causal=False)):
        ctx_pos = np.arange(T_CTX)
        K, V = R.context_from_taps(p, cfg, taps, ctx_pos, wrong)
        ref = R.draft_round(p, cfg, embed_table=embed, lm_head=lm, anchor=37, pos=T_CTX, k=4, ctx_k=K, ctx_v=V,
                            ctx_pos=ctx_pos, var=wrong)
        tv = VllmDSparkDraft(dcfg, p)
        tk, tvv = tv.context_kv(torch.as_tensor(taps), torch.as_tensor(ctx_pos))
        out = tv.round(embed, lm, 37, T_CTX, 4, tk, tvv, torch.as_tensor(ctx_pos))
        assert _rel(ref["hidden"], out["hidden"].numpy()) > 1e-3


def test_rope_table_is_the_targets_and_vllms(tiny_draft):
    """§1: the draft reuses the target f32 per-frequency table (numerics.rope_table); it equals vLLM's cos_sin_cache
    at the real geometry (D 128, theta 1e6, 32768 positions) to f32 rounding."""
    real = DraftModelConfig()
    cos, sin = R.rope_tables(real, 32768)
    tc, ts = rope_table(32768, 128, 1e6)
    assert np.array_equal(cos, tc) and np.array_equal(sin, ts)
    vc, vs = Rope(128, 32768, 1e6, True).cos_sin_cache.chunk(2, dim=-1)
    assert np.max(np.abs(cos - vc.numpy())) < 2e-6 and np.max(np.abs(sin - vs.numpy())) < 2e-6


def test_index_convention_and_markov_chain(setup):
    """§3: row j = position pos+j, input tok then mask ids; Markov step k uses U_k and markov_w1[prev], prev = anchor
    then d_k. Mutant (every step conditioned on the anchor) must change the logits after step 0."""
    cfg, _, p, taps, embed, lm = setup
    ref, _, _, _ = run_both(setup, R.VLLM, k=5)
    assert list(ref["positions"]) == list(range(T_CTX, T_CTX + 8))
    assert ref["ids"][0] == 37 and set(ref["ids"][1:]) == {cfg.mask_token_id}
    w1, w2 = p["markov_head.markov_w1.weight"], p["markov_head.markov_w2.weight"]
    prev = 37
    for k in range(5):
        want = ref["U"][k] + w2 @ w1[prev]
        assert np.allclose(ref["logits"][k], want, rtol=0, atol=1e-5)
        assert ref["drafts"][k] == int(np.argmax(want))
        prev = ref["drafts"][k]
    mut = [ref["U"][k] + w2 @ w1[37] for k in range(5)]
    assert any(not np.allclose(ref["logits"][k], mut[k]) for k in range(1, 5))


def test_causal_k_rows_equal_block_rows_only_under_causal(setup):
    """§8 G-S0: the 8-row block and vLLM's K-row block give the same first K rows under causal attention only."""
    cfg, _, p, taps, embed, lm = setup
    ctx_pos = np.arange(T_CTX)
    K, V = R.context_from_taps(p, cfg, taps, ctx_pos)
    h = {}
    for causal in (True, False):
        for n in (8, 4):
            v = R.Variant(block_causal=causal, n_query=n)
            h[causal, n] = R.draft_round(p, cfg, embed_table=embed, lm_head=lm, anchor=37, pos=T_CTX, k=4, ctx_k=K,
                                         ctx_v=V, ctx_pos=ctx_pos, var=v)["hidden"][:4]
    assert _rel(h[True, 8], h[True, 4]) <= 1e-5                    # f32 summation-order noise only
    assert _rel(h[False, 8], h[False, 4]) > 1e-3


def test_relative_positions_and_window(setup):
    """RoPE consistency between the context and block paths: shifting every position by s leaves the hidden states
    unchanged (relative attention); with a TINY window W_d, row 0 ignores context keys at pos - W_d and before
    (mutant: the window ignored changes row 0)."""
    cfg, _, p, taps, embed, lm = setup

    def hid(c, shift=0, ctx_slice=slice(None)):
        ctx_pos = np.arange(T_CTX)[ctx_slice] + shift
        K, V = R.context_from_taps(p, c, taps[ctx_slice], ctx_pos)
        return R.draft_round(p, c, embed_table=embed, lm_head=lm, anchor=37, pos=T_CTX + shift, k=4, ctx_k=K,
                             ctx_v=V, ctx_pos=ctx_pos)["hidden"]
    assert _rel(hid(cfg, shift=1000), hid(cfg)) <= 2e-4                # f32 angle rounding at larger positions
    small = dataclasses.replace(cfg, sliding_window=6)
    full_ctx = hid(small)
    cut_ctx = hid(small, ctx_slice=slice(T_CTX - 5, None))             # keys with pos - k < 6 for row 0
    assert _rel(full_ctx[0], cut_ctx[0]) <= 1e-6
    no_window = hid(cfg)
    assert _rel(full_ctx[0], no_window[0]) > 1e-3


def test_context_must_precede_anchor(setup):
    cfg, _, p, taps, embed, lm = setup
    K, V = R.context_from_taps(p, cfg, taps, np.arange(T_CTX))
    with pytest.raises(ValueError, match="strictly before"):
        R.draft_round(p, cfg, embed_table=embed, lm_head=lm, anchor=1, pos=T_CTX - 1, k=4, ctx_k=K, ctx_v=V,
                      ctx_pos=np.arange(T_CTX))


def test_confidence_head_shape(setup):
    cfg, _, p, *_ = setup
    ref, _, _, _ = run_both(setup, R.VLLM)
    _, _, e = R.markov_chain(p, ref["U"], 37, 4)
    c = R.confidence(p, ref["hidden"][:4], e)
    assert c.shape == (4,) and np.all((c > 0) & (c < 1))
