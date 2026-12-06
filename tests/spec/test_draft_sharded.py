"""SPEC-DECODE §8 G-S0, CPU leg: the sharded draft (spec/draft.py + spec/markov.py) on 32 fake devices == the fp32
NumPy reference (spec/draft_ref.py) in f32 mode (max abs <= 1e-5 relative to the reference's max), and == the torch
transcription of vLLM (tests/spec/torch_vllm_draft.py). Plus the draft cache read rule (§5), the bf16 production mode
and the Markov tie rule. Every gate asserts its comparison count and has a mutant that must FAIL.

Geometry: TINY draft (H 512, 64 q / 8 kv heads x 32, 5 layers, V 512, r 16), B = 4 lanes, two lanes per round at
different anchors (lanes [0, 2]); contexts written by the prefill context path in 32-row chunks (crossing a chunk
boundary); a scaled draft window (W_d = 16, ring of 16 + 8 slots, context 70 > 2 rings) for the ring case.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from ergo_tpu.cache import draft_kv as dkvm
from ergo_tpu.config import CHIP
from ergo_tpu.spec import draft as SD
from ergo_tpu.spec import draft_ref as R
from ergo_tpu.synthetic.configs import TINY
from ergo_tpu.synthetic.make_ckpt import draft_config_dict
from tests.spec import draft_harness as Hn
from tests.spec.draft_harness import i32, rel

K = 4
LANES, ANCHORS, POS = (0, 2), (37, 11), (40, 21)        # lane 0 crosses the 32-row chunk boundary
TOL = 1e-5

VARIANTS = {
    "vllm": R.VLLM,
    "bidirectional": R.Variant(block_causal=False),
    "embed_f32": R.Variant(embed_cast="f32"),
    "k_rows": R.Variant(n_query=K),
    "interleaved_rope": R.Variant(rope="interleaved"),
}


@pytest.fixture(scope="module")
def s84(tiny_draft):
    d, _, state = tiny_draft
    return Hn.make_setup(d, state, (8, 4))


@pytest.fixture(scope="module")
def s321(tiny_draft):
    d, _, state = tiny_draft
    return Hn.make_setup(d, state, (32, 1))


@pytest.fixture(scope="module")
def s_ring(tiny_draft):
    d, _, state = tiny_draft
    return Hn.make_setup(d, state, (8, 4), draft=draft_config_dict(dict(TINY), sliding_window=16),
                         spec={"draft_ring_slack": 8})


@pytest.fixture(scope="module")
def taps(s84):
    return [Hn.rand_taps(s84.cfg, 64, 100 + j) for j in range(len(LANES))]


def contexts(s, taps, *, mode, var, dtype=jnp.float32):
    dkv = dkvm.init_draft_kv(s.cfg, s.mesh, dtype)
    for lane, t, pos in zip(LANES, taps, POS):
        dkv = Hn.prefill_context(s, dkv, t[:pos], lane, mode=mode, var=var)
    return dkv


def check_against_ref(s, dkv, out, taps, var, *, tol=TOL, check_cache=True):
    """-> number of compared tensors; asserts every lane's block outputs and (optionally) every chip's cache block."""
    n = 0
    for b, (lane, t, anc, pos) in enumerate(zip(LANES, taps, ANCHORS, POS)):
        ref, (Kr, Vr) = Hn.ref_round(s, t, anc, pos, K, var)
        assert rel(out["hidden"][b], ref["hidden"]) <= tol
        assert rel(out["U"][b], ref["U"]) <= tol
        assert rel(out["logits"][b], ref["logits"]) <= tol
        assert list(out["drafts"][b]) == list(ref["drafts"])
        lq = ref["logits"] - np.log(np.exp(ref["logits"] - ref["logits"].max(-1, keepdims=True)).sum(-1,
                                                                                                      keepdims=True)) \
            - ref["logits"].max(-1, keepdims=True)
        assert np.allclose(out["logq"][b], lq[np.arange(K), ref["drafts"]], atol=1e-5, rtol=0)
        n += 5
        if check_cache:
            for i in range(s.rcfg.num_hidden_layers):
                gk, gv = np.asarray(dkv.k[i]), np.asarray(dkv.v[i])
                for c in range(s.cfg.chips):
                    kvh = s.cfg.draft_kv_head_of_chip(c)
                    assert rel(gk[c, lane, :pos], Kr[i, :, kvh]) <= tol
                    assert rel(gv[c, lane, :pos], Vr[i, :, kvh]) <= tol
                    n += 2
    return n


# ------------------------------------------------------------------------------------------------ G-S0 f32
@pytest.mark.parametrize("name", list(VARIANTS))
def test_gs0_sharded_equals_reference(s84, taps, name):
    var = VARIANTS[name]
    dkv = contexts(s84, taps, mode="f32", var=var)
    out = Hn.run_round(s84, dkv, LANES, ANCHORS, POS, K, mode="f32", var=var)
    n_rows = var.n_query or s84.cfg.draft.block_size
    assert out["U"].shape == (2, n_rows, s84.cfg.model.vocab_size) and out["drafts"].shape == (2, K)
    assert check_against_ref(s84, dkv, out, taps, var) == 2 * 5 + 2 * 5 * 32 * 2


def test_gs0_sharded_equals_reference_mesh_32x1(s321, taps):
    dkv = contexts(s321, taps, mode="f32", var=R.VLLM)
    out = Hn.run_round(s321, dkv, LANES, ANCHORS, POS, K, mode="f32", var=R.VLLM)
    assert check_against_ref(s321, dkv, out, taps, R.VLLM) == 2 * 5 + 2 * 5 * 32 * 2


def test_gs0_mutant_other_rope_pairing_fails(s84, taps):
    """The sharded draft with the target's interleaved pairing must NOT match the vLLM (neox) reference."""
    wrong = R.Variant(rope="interleaved")
    dkv = contexts(s84, taps, mode="f32", var=wrong)
    out = Hn.run_round(s84, dkv, LANES, ANCHORS, POS, K, mode="f32", var=wrong)
    with pytest.raises(AssertionError):
        check_against_ref(s84, dkv, out, taps, R.VLLM)


def test_gs0_sharded_equals_torch_transcription(s84, taps, tiny_draft):
    torch = pytest.importorskip("torch")
    from tests.spec.torch_vllm_draft import VllmDSparkDraft
    dkv = contexts(s84, taps, mode="f32", var=R.VLLM)
    out = Hn.run_round(s84, dkv, LANES, ANCHORS, POS, K, mode="f32", var=R.VLLM)
    tv = VllmDSparkDraft(tiny_draft[1], s84.p)
    n = 0
    for b, (t, anc, pos) in enumerate(zip(taps, ANCHORS, POS)):
        ctx_pos = torch.as_tensor(np.arange(pos))
        tk, tvv = tv.context_kv(torch.as_tensor(np.asarray(t[:pos], np.float32)), ctx_pos)
        o = tv.round(s84.embed, s84.lm, anc, pos, K, tk, tvv, ctx_pos)
        assert rel(out["hidden"][b], o["hidden"].numpy()) <= TOL and rel(out["U"][b], o["U"].numpy()) <= TOL
        assert rel(out["logits"][b], o["logits"].numpy()) <= TOL and list(out["drafts"][b]) == list(o["drafts"])
        n += 1
    assert n == 2


def test_context_decode_rows_equal_prefill_rows(s84, taps):
    """Verify-style context writes (R = K+1 replicated rows of one lane at pos..pos+K, the 5th row past n_valid
    masked) give the same cache rows as the prefill path, and the reference's (f32)."""
    t = taps[0]
    dkv_p = Hn.prefill_context(s84, dkvm.init_draft_kv(s84.cfg, s84.mesh, jnp.float32), t[:45], 3, mode="f32",
                               var=R.VLLM)
    dkv_d = Hn.prefill_context(s84, dkvm.init_draft_kv(s84.cfg, s84.mesh, jnp.float32), t[:40], 3, mode="f32",
                               var=R.VLLM)
    prog = Hn.ctx_decode_prog(s84.cfg, s84.mesh, "f32", R.VLLM)
    dkv_d = prog(s84.dw, dkv_d, jnp.asarray(t[40:46], jnp.bfloat16), i32([3] * 6), i32(range(40, 46)),
                 jnp.asarray([True] * 5 + [False]), *s84.rope_d)
    Kr, Vr = R.context_from_taps(s84.p, s84.rcfg, np.asarray(t[:45], np.float32), np.arange(45))
    n = 0
    for i in range(5):
        a, b = np.asarray(dkv_d.k[i]), np.asarray(dkv_p.k[i])
        assert rel(a[:, 3, :45], b[:, 3, :45]) <= 1e-6 and not np.any(a[:, 3, 45:])
        for c in range(32):
            assert rel(a[c, 3, 40:45], Kr[i, 40:45, s84.cfg.draft_kv_head_of_chip(c)]) <= TOL
            n += 1
    assert n == 5 * 32


# ------------------------------------------------------------------------------------------------ §5 read rule
def _poison_from(s, dkv, lane, pos):
    """Slots of `lane` at positions >= pos (contiguous cache): K = NaN (absorbed by the -inf mask), V = +-3e4 finite
    (0 * NaN would fail correct code; G-S2)."""
    out_k, out_v = [], []
    for k, v in zip(dkv.k, dkv.v):
        k, v = np.array(k), np.array(v)
        k[:, lane, pos:] = np.nan
        v[:, lane, pos:] = 3e4 * np.where(np.arange(v.shape[2] - pos) % 2, 1, -1)[None, :, None]
        sh = NamedSharding(s.mesh, P(CHIP))
        out_k.append(jax.device_put(k, sh))
        out_v.append(jax.device_put(v, sh))
    return dkvm.DraftKV(k=tuple(out_k), v=tuple(out_v))


def _wrong_read_rule(pos, s_d):
    """Mutant: slot s = position s, every slot treated as context (ignores 'keys < pos' and the ring)."""
    return jnp.broadcast_to(jnp.arange(s_d, dtype=jnp.int32), (jnp.asarray(pos).shape[0], s_d))


def test_rows_at_or_after_pos_are_never_read(s84, taps, monkeypatch):
    dkv = contexts(s84, taps, mode="f32", var=R.VLLM)
    base = Hn.run_round(s84, dkv, LANES, ANCHORS, POS, K, mode="f32", var=R.VLLM)
    pz = dkv
    for lane, pos in zip(LANES, POS):
        pz = _poison_from(s84, pz, lane, pos)
    got = Hn.run_round(s84, pz, LANES, ANCHORS, POS, K, mode="f32", var=R.VLLM)
    n = 0
    for name in ("U", "hidden", "logits", "drafts"):
        assert np.array_equal(got[name], base[name]), name
        n += 1
    assert n == 4
    Hn.round_prog.cache_clear()
    monkeypatch.setattr(dkvm, "slot_positions", _wrong_read_rule)
    try:
        mut = Hn.run_round(s84, pz, LANES, ANCHORS, POS, K, mode="f32", var=R.VLLM)
    finally:
        Hn.round_prog.cache_clear()
    assert not np.array_equal(mut["hidden"], base["hidden"])


def test_ring_cache_wrap_window_and_rejected_rows(s_ring):
    """W_d = 16, S_d = 24 (slack 8 >= K): context of 70 positions (ring wrapped twice) == the reference with the
    whole context and the window mask; rows written at pos..pos+K by a rejected verify (garbage taps) do not change
    the next round at pos (they alias only positions outside every window, §5). Mutant: the contiguous read rule."""
    s = s_ring
    assert s.cfg.draft_cache_len == 24 and s.cfg.draft.layer_window(0) == 16
    t = Hn.rand_taps(s.cfg, 80, 7)
    pos, anc, lane = 70, 99, 1
    dkv = Hn.prefill_context(s, dkvm.init_draft_kv(s.cfg, s.mesh, jnp.float32), t[:pos], lane, mode="f32",
                             var=R.VLLM)

    def rnd(d):
        o = Hn.round_prog(s.cfg, s.mesh, "f32", R.VLLM, K)(s.dw, s.embed_d, s.lm_d, *s.rope_d, d, i32([lane]),
                                                          i32([anc]), i32([pos]))
        return {n: np.asarray(v)[0] for n, v in o.items()}
    out = rnd(dkv)
    ref, _ = Hn.ref_round(s, t, anc, pos, K, R.VLLM)
    assert rel(out["hidden"], ref["hidden"]) <= TOL and rel(out["U"], ref["U"]) <= TOL
    assert list(out["drafts"]) == list(ref["drafts"])
    garbage = Hn.rand_taps(s.cfg, K + 1, 8)
    rej = Hn.ctx_decode_prog(s.cfg, s.mesh, "f32", R.VLLM)(s.dw, dkv, jnp.asarray(garbage, jnp.bfloat16),
                                                           i32([lane] * (K + 1)), i32(range(pos, pos + K + 1)),
                                                           jnp.ones((K + 1,), bool), *s.rope_d)
    again = rnd(rej)
    assert all(np.array_equal(again[n], out[n]) for n in ("U", "hidden", "drafts"))
    Hn.round_prog.cache_clear()
    orig = dkvm.slot_positions
    dkvm.slot_positions = _wrong_read_rule                    # mutant: contiguous rule (slot s = position s)
    try:
        mut = rnd(dkv)
    finally:
        dkvm.slot_positions = orig
        Hn.round_prog.cache_clear()
    assert rel(mut["hidden"], ref["hidden"]) > 1e-3


# ------------------------------------------------------------------------------------------------ bf16 production mode
def test_bf16_mode_is_bf16_close_and_really_rounds(s84, taps):
    """Production numerics: bf16 cache and rounding points. Hidden / U within bf16-level error of the fp32 reference
    (<= 3e-2 relative), drafts equal wherever the reference's top-2 margin exceeds 0.1 nat; and NOT equal to the f32
    mode (mutant: a bf16 mode that rounds nothing would pass the first check, so this one must hold)."""
    dkv_b = contexts(s84, taps, mode="bf16", var=R.VLLM, dtype=jnp.bfloat16)
    assert dkv_b.k[0].dtype == jnp.bfloat16
    out = Hn.run_round(s84, dkv_b, LANES, ANCHORS, POS, K, mode="bf16", var=R.VLLM)
    f32 = Hn.run_round(s84, contexts(s84, taps, mode="f32", var=R.VLLM), LANES, ANCHORS, POS, K, mode="f32",
                       var=R.VLLM)
    n_margin = 0
    for b, (t, anc, pos) in enumerate(zip(taps, ANCHORS, POS)):
        ref, _ = Hn.ref_round(s84, t, anc, pos, K, R.VLLM)
        assert rel(out["hidden"][b], ref["hidden"]) <= 3e-2 and rel(out["U"][b], ref["U"]) <= 3e-2
        top2 = np.sort(ref["logits"], -1)[:, -2:]
        for k in range(K):
            if top2[k, 1] - top2[k, 0] > 0.1:
                assert out["drafts"][b, k] == ref["drafts"][k]
                n_margin += 1
            else:
                break                                    # later steps are conditioned on this draft
    assert n_margin >= 4
    assert rel(out["hidden"], f32["hidden"]) > 1e-4


# ------------------------------------------------------------------------------------------------ Markov
def test_markov_ties_go_to_the_lowest_vocab_id(s84):
    """Exact ties across chips (ids 100 on chip 6 and 300 on chip 18 at V/C = 16) and inside one chip (100, 101):
    the winner is 100 (first max over the full vocab, as np/torch argmax); its markov_w1 row conditions step 2.
    The 'last max' rule (mutant) would pick 300, so the input discriminates."""
    from ergo_tpu.model.draft_weights import draft_weight_specs
    from ergo_tpu.spec.markov import markov_greedy
    s = s84
    V, C = s.cfg.model.vocab_size, s.cfg.chips
    dw0 = dataclasses.replace(s.dw, markov_w2=jnp.zeros_like(s.dw.markov_w2))   # logits_k == U_k exactly
    U = np.zeros((1, 2, V), np.float32)
    U[0, 0, [100, 101, 300]] = 5.0
    U[0, 1, [7, 400]] = 3.0
    Ud = jax.device_put(U, NamedSharding(s.mesh, P(None, None, CHIP)))

    def body(dw, U, e0):
        return markov_greedy(s.cfg, dw, U, e0, 2, mode="f32")
    prog = jax.jit(jax.shard_map(body, mesh=s.mesh, in_specs=(draft_weight_specs(s.cfg), P(None, None, CHIP), P()),
                                 out_specs={"drafts": P(), "logits": P(None, None, CHIP), "lse": P(), "logq": P()},
                                 check_vma=False))
    out = jax.tree_util.tree_map(np.asarray, prog(dw0, Ud, jnp.zeros((1, s.cfg.draft.markov_rank), jnp.float32)))
    assert 100 // (V // C) != 300 // (V // C)
    assert list(out["drafts"][0]) == [100, 7]
    assert int(np.flatnonzero(U[0, 0] == U[0, 0].max())[-1]) == 300                # the mutant's answer differs
    lse0 = np.log(np.exp(U[0, 0] - 5).sum()) + 5
    assert np.isclose(out["logq"][0, 0], 5 - lse0, atol=1e-6)
    # step 2 conditioned on markov_w1[100] (real w2): == reference chain
    real = jax.tree_util.tree_map(np.asarray, prog(s.dw, Ud, jnp.zeros((1, s.cfg.draft.markov_rank), jnp.float32)))
    w1, w2 = s.p["markov_head.markov_w1.weight"], s.p["markov_head.markov_w2.weight"]
    lg0 = U[0, 0] + w2 @ np.zeros(w2.shape[1], np.float32)
    d1 = int(np.argmax(lg0))
    lg1 = U[0, 1] + w2 @ w1[d1]
    assert int(real["drafts"][0, 0]) == d1 == 100 and int(real["drafts"][0, 1]) == int(np.argmax(lg1))
    assert rel(real["logits"][0, 1], lg1) <= TOL


# ------------------------------------------------------------------------------------------------ state / config
def test_draft_kv_state_and_variant(s84, s_ring):
    from ergo_tpu.runtime.state import DecodeState
    for s, s_d in ((s84, s84.cfg.runtime.max_seq), (s_ring, 24)):
        cfg = s.cfg
        sh = dkvm.draft_kv_shapes(cfg)
        assert len(sh.k) == len(sh.v) == cfg.draft.num_hidden_layers
        assert sh.k[0].shape == (32, cfg.runtime.batch_lanes, s_d, cfg.draft.head_dim) and sh.k[0].dtype == jnp.bfloat16
        assert dkvm.draft_kv_bytes_per_chip(cfg) == cfg.hbm_report()["draft_kv"]
    z = jnp.zeros((1,))
    off = DecodeState(kv=(), pos=z, last_token=z, live=z, generated=z, max_new=z, temperature=z, top_p=z, seed=z,
                      thinking=z, think_len=z)
    assert off.dkv == () and len(jax.tree_util.tree_leaves(off)) == 10              # spec off: no new leaves
    on = dataclasses.replace(off, dkv=dkvm.draft_kv_shapes(s84.cfg))
    assert len(jax.tree_util.tree_leaves(on)) == 10 + 2 * 5
    v = SD.variant_of(s84.cfg)
    assert v == R.Variant(block_causal=True, embed_cast="bf16", n_query=None)
    cfg_k = dataclasses.replace(s84.cfg, spec=dataclasses.replace(s84.cfg.spec, query_rows="k", block_causal=False,
                                                                  embed_cast="f32"))
    assert SD.variant_of(cfg_k) == R.Variant(block_causal=False, embed_cast="f32", n_query=K)
    with pytest.raises(ValueError, match="mode"):
        SD._Num("fp16")


# ------------------------------------------------------------------------------------------------ collectives (§3)
def test_draft_collective_counts(s84):
    """Compiled bf16 (production) programs: draft round = 11 CHIP all-reduces (1 embed + 2 x 5 layers, f32 payloads)
    + K all-gathers (Markov); decode/verify context = 1 all-gather; prefill context = n_taps + 1 all-gathers. The
    collective table of §3 is the single source; a change here must change it too."""
    from collections import Counter

    from ergo_tpu.runtime import hlo_checks as hc
    s, cfg = s84, s84.cfg
    sds = jax.ShapeDtypeStruct
    dkv = dkvm.draft_kv_shapes(cfg)
    rnd_args = (s.dw, s.embed_d, s.lm_d, *s.rope_d, dkv, sds((1,), np.int32), sds((1,), np.int32),
                sds((1,), np.int32))
    n_taps, H = len(cfg.draft.target_layer_ids), cfg.model.hidden_size
    cp = cfg.runtime.prefill_chunks[0]
    progs = {
        "round": Hn.round_prog(cfg, s.mesh, "bf16", R.VLLM, K).lower(*rnd_args),
        "ctx_decode": Hn.ctx_decode_prog(cfg, s.mesh, "bf16", R.VLLM).lower(
            s.dw, dkv, sds((K + 1, n_taps * H), jnp.bfloat16), sds((K + 1,), np.int32), sds((K + 1,), np.int32),
            sds((K + 1,), np.bool_), *s.rope_d),
        "ctx_prefill": Hn.ctx_prefill_prog(cfg, s.mesh, "bf16", R.VLLM).lower(
            s.dw, dkv, sds((cp, n_taps * H), jnp.bfloat16), sds((), np.int32), sds((), np.int32), sds((), np.int32),
            *s.rope_d),
    }
    want = {"round": {"all-reduce": 11, "all-gather": K}, "ctx_decode": {"all-gather": 1},
            "ctx_prefill": {"all-gather": n_taps + 1}}
    for name, low in progs.items():
        summ = hc.collective_summary(low.compile().as_text())
        got = Counter(x["kind"] for x in summ)
        assert dict(got) == want[name], (name, dict(got))
        assert all(x["group_size"] in (None, 32) for x in summ), name
        if name == "round":
            hc.check_reducer_dtypes([x for x in summ if x["kind"] == "all-reduce"])
    # mutant: one draft fewer -> one Markov gather fewer (the census sees the per-step gathers)
    mut = Hn.round_prog(cfg, s.mesh, "bf16", R.VLLM, K - 1).lower(*rnd_args).compile().as_text()
    assert Counter(x["kind"] for x in hc.collective_summary(mut))["all-gather"] == K - 1
