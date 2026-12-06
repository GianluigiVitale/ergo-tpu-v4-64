"""Attention ops (group D, DESIGN §2.4/§5.2): NumPy reference vs XLA twins vs Pallas kernels (interpret)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.config import KernelConfig
from ergo_tpu.kernels.attention import api, xla
from ergo_tpu.kernels.attention.decode import decode_pairs, flash_decode_global
from ergo_tpu.kernels.attention.prefill import flash_prefill_global
from tests.kernels.attention.reference import assert_attn_close, bf16, exact_attention, rand_bf16, ref_attention, \
    window_visible

G, D = 2, 32
SCALE = D ** -0.5
KC = KernelConfig(attn_decode_block_kv=32, attn_prefill_block_kv=32, attn_block_q=32, allow_untested_tiles=True,
                  interpret=True)
KC_XLA = dataclasses.replace(KC, attn_decode="xla", attn_prefill="xla")


def j(x, dt=jnp.bfloat16):
    return jnp.asarray(x, dt)


def f32(x):
    return np.asarray(jnp.asarray(x).astype(jnp.float32))


# ------------------------------------------------------------------------------------------------- pair list

@pytest.mark.parametrize("lengths", [[0, 0, 0], [1, 0, 37], [31, 32, 33, 128], [128, 128], [0, 64, 0, 1]])
def test_decode_pairs(lengths):
    bkv, s_max = 32, 128
    ps, pb, n = jax.jit(lambda x: decode_pairs(x, bkv=bkv, s_max=s_max))(jnp.asarray(lengths, jnp.int32))
    want = [(i, blk) for i, ln in enumerate(lengths) for blk in range(-(-ln // bkv))]
    assert int(n) == len(want) == sum(-(-ln // bkv) for ln in lengths)
    assert ps.shape == (len(lengths) * s_max // bkv,)
    got = list(zip(np.asarray(ps)[: int(n)].tolist(), np.asarray(pb)[: int(n)].tolist()))
    assert got == want
    if want:   # padding repeats the last live pair
        assert set(zip(np.asarray(ps)[int(n):].tolist(), np.asarray(pb)[int(n):].tolist())) <= {want[-1]}


# ------------------------------------------------------------------------------------------------- decode global

DECODE_CASES = [  # (B, lanes, lengths)
    (4, [2, 0, 3], [0, 1, 37]),
    (4, [3, 1, 0, 2], [31, 32, 33, 128]),
    (4, [1], [0]),
    (4, [0, 1, 2, 3], [0, 0, 0, 0]),
    (4, [2], [128]),
]


@pytest.mark.parametrize("B,lanes,lengths", DECODE_CASES)
def test_decode_global(B, lanes, lengths):
    S = 128
    rng = np.random.default_rng(sum(lengths) + len(lanes))
    b = len(lanes)
    q, k, v = rand_bf16(rng, (b, G, D)), rand_bf16(rng, (B, S, D), 2.0), rand_bf16(rng, (B, S, D))
    args = (j(q), j(k), j(v), j(lanes, jnp.int32), j(lengths, jnp.int32))
    out_x = f32(jax.jit(lambda *a: api.attend_decode_global(*a, scale=SCALE, cfg=KC_XLA))(*args))
    out_p = f32(jax.jit(lambda *a: api.attend_decode_global(*a, scale=SCALE, cfg=KC))(*args))
    vmax = np.abs(v).max()
    for i in range(b):
        vis = np.arange(S)[None, :] < lengths[i]
        ref = ref_attention(q[i][None], k[lanes[i]], v[lanes[i]], vis, SCALE)[0]
        ex = exact_attention(q[i][None], k[lanes[i]], v[lanes[i]], vis, SCALE)[0]
        if lengths[i] == 0:
            assert not out_x[i].any() and not out_p[i].any()
            continue
        assert_attn_close(out_x[i], ref, vmax, ulps=1, what=f"xla slot {i}")
        assert_attn_close(out_p[i], ref, vmax, ulps=2, what=f"pallas slot {i}")
        assert_attn_close(out_p[i], out_x[i], vmax, ulps=2, what=f"pallas vs xla slot {i}")
        np.testing.assert_allclose(out_p[i], ex, atol=2e-2 * vmax)


@pytest.mark.parametrize("hot", [0, 31, 32, 100])
def test_decode_global_one_hot_exact(hot):
    """One key with score margin > 100 -> P exactly one-hot -> output == that v row, bit-exact (DESIGN §5.3a)."""
    B, S, b = 4, 128, 2
    rng = np.random.default_rng(hot)
    lanes, lengths = [3, 1], [128, hot + 1]
    k = rand_bf16(rng, (B, S, D), 0.05)
    v = rand_bf16(rng, (B, S, D))
    q = np.zeros((b, G, D), np.float32)
    q[:, :, 0] = 64.0                                   # score = 64 * k[...,0] * scale
    for i, ln in enumerate(lanes):
        k[ln, hot, 0] = 40.0                            # 64*40/sqrt(32) ~ 452 >> others (< 1)
    args = (j(q), j(k), j(v), j(lanes, jnp.int32), j(lengths, jnp.int32))
    for cfg in (KC, KC_XLA):
        out = f32(api.attend_decode_global(*args, scale=SCALE, cfg=cfg))
        for i, ln in enumerate(lanes):
            for g in range(G):
                np.testing.assert_array_equal(out[i, g], v[ln, hot])


def test_flash_decode_bkv_variants():
    """Same answer for several kv block sizes (block boundary handling)."""
    B, S, b = 4, 128, 3
    rng = np.random.default_rng(11)
    q, k, v = rand_bf16(rng, (b, G, D)), rand_bf16(rng, (B, S, D)), rand_bf16(rng, (B, S, D))
    lanes, lengths = j([1, 3, 0], jnp.int32), j([17, 128, 64], jnp.int32)
    ref = f32(xla.decode_global_xla(j(q), j(k), j(v), lanes, lengths, scale=SCALE))
    for bkv in (16, 32, 64, 128):
        out = f32(flash_decode_global(j(q), j(k), j(v), lanes, lengths, scale=SCALE, bkv=bkv, interpret=True))
        assert_attn_close(out, ref, np.abs(v).max(), ulps=2, what=f"bkv={bkv}")


# ------------------------------------------------------------------------------------------------- prefill global

@pytest.mark.parametrize("cp,start", [(32, 0), (32, 5), (32, 96), (64, 0), (64, 64), (16, 37)])
def test_prefill_global(cp, start):
    S = 128
    rng = np.random.default_rng(cp + start)
    q, k, v = rand_bf16(rng, (cp, G, D)), rand_bf16(rng, (S, D), 2.0), rand_bf16(rng, (S, D))
    vis = np.arange(S)[None, :] <= (start + np.arange(cp))[:, None]
    ref = ref_attention(q, k, v, vis, SCALE)
    kc = dataclasses.replace(KC, attn_block_q=min(32, cp * G))
    out_x = f32(jax.jit(lambda a, b_, c, s: api.attend_prefill_global(a, b_, c, s, scale=SCALE,
                                                                       cfg=KC_XLA))(j(q), j(k), j(v), jnp.int32(start)))
    out_p = f32(jax.jit(lambda a, b_, c, s: api.attend_prefill_global(a, b_, c, s, scale=SCALE,
                                                                       cfg=kc))(j(q), j(k), j(v), jnp.int32(start)))
    vmax = np.abs(v).max()
    assert_attn_close(out_x, ref, vmax, ulps=1, what="xla")
    assert_attn_close(out_p, ref, vmax, ulps=2, what="pallas")
    assert_attn_close(out_p, out_x, vmax, ulps=2, what="pallas vs xla")


@pytest.mark.parametrize("bq,bkv", [(16, 16), (32, 64), (64, 32), (128, 128)])
def test_flash_prefill_blocks(bq, bkv):
    S, cp, start = 128, 64, 40
    rng = np.random.default_rng(bq * bkv)
    q, k, v = rand_bf16(rng, (cp, G, D)), rand_bf16(rng, (S, D)), rand_bf16(rng, (S, D))
    ref = f32(xla.prefill_global_xla(j(q), j(k), j(v), jnp.int32(start), scale=SCALE))
    out = f32(flash_prefill_global(j(q), j(k), j(v), jnp.int32(start), scale=SCALE, bq=bq, bkv=bkv,
                                   interpret=True))
    assert_attn_close(out, ref, np.abs(v).max(), ulps=2, what=f"bq={bq} bkv={bkv}")


def test_prefill_global_one_hot_exact():
    S, cp, start = 128, 32, 50
    rng = np.random.default_rng(3)
    k, v = rand_bf16(rng, (S, D), 0.05), rand_bf16(rng, (S, D))
    k[7, 0] = 40.0                                       # key 7 visible to every row (start >= 7)
    q = np.zeros((cp, G, D), np.float32)
    q[:, :, 0] = 64.0
    for cfg in (KC, KC_XLA):
        out = f32(api.attend_prefill_global(j(q), j(k), j(v), jnp.int32(start), scale=SCALE, cfg=cfg))
        np.testing.assert_array_equal(out, np.broadcast_to(v[7], out.shape))


# ------------------------------------------------------------------------------------------------- local ring

def test_decode_local_positions():
    """Ring decode at pos in {0, W-2, W-1, W, 3W+7} (lanes permuted) vs windowed attention over the full sequence."""
    B, W = 4, 16
    rng = np.random.default_rng(21)
    poss = [0, W - 2, W - 1, W, 3 * W + 7]
    lanes = [3, 0, 2, 1, 0]
    # every (lane, pos) case gets its own ring built from a full sequence of keys
    outs, refs, vmax = [], [], 0
    for lane, p in zip(lanes, poss):
        kseq, vseq = rand_bf16(rng, (p + 1, D), 2.0), rand_bf16(rng, (p + 1, D))
        ring_k, ring_v = rand_bf16(rng, (B, W, D)), rand_bf16(rng, (B, W, D))   # stale garbage
        for t in range(p + 1):
            ring_k[lane, t % W], ring_v[lane, t % W] = kseq[t], vseq[t]
        q = rand_bf16(rng, (1, G, D))
        out = f32(api.attend_decode_local(j(q), j(ring_k), j(ring_v), j([lane], jnp.int32), j([p], jnp.int32),
                                          window=W, scale=SCALE))
        vis = window_visible([p], np.arange(p + 1), W)
        outs.append(out[0])
        refs.append(ref_attention(q, kseq, vseq, vis, SCALE)[0])
        vmax = max(vmax, np.abs(vseq).max())
    for o, r, p in zip(outs, refs, poss):
        assert_attn_close(o, r, vmax, ulps=1, what=f"pos={p}")


@pytest.mark.parametrize("cp,start", [(8, 0), (8, 5), (32, 0), (32, 21), (40, 3), (40, 50), (16, 16)])
def test_prefill_local_vs_full(cp, start):
    """attend_prefill_local on (ring context ++ chunk) == windowed attention over the full sequence."""
    W = 16
    rng = np.random.default_rng(cp * 100 + start)
    n = start + cp
    kseq, vseq = rand_bf16(rng, (n, D), 2.0), rand_bf16(rng, (n, D))
    ring_k, ring_v = rand_bf16(rng, (W, D)), rand_bf16(rng, (W, D))           # garbage in empty slots
    for t in range(start):
        ring_k[t % W], ring_v[t % W] = kseq[t], vseq[t]
    s = np.arange(W)
    ring_pos = start - 1 - np.mod(start - 1 - s, W)
    k_ctx = np.concatenate([ring_k, kseq[start:]])
    v_ctx = np.concatenate([ring_v, vseq[start:]])
    q_pos = start + np.arange(cp)
    k_pos = np.concatenate([ring_pos, q_pos])
    q = rand_bf16(rng, (cp, G, D))
    out = f32(jax.jit(lambda *a: api.attend_prefill_local(*a, window=W, scale=SCALE))(
        j(q), j(k_ctx), j(v_ctx), j(q_pos, jnp.int32), j(k_pos, jnp.int32)))
    ref = ref_attention(q, kseq, vseq, window_visible(q_pos, np.arange(n), W), SCALE)
    assert_attn_close(out, ref, np.abs(vseq).max(), ulps=1, what=f"cp={cp} start={start}")


def test_gqa_mapping_full_heads():
    """Per-chip calls (G q heads, kv head cfg.kv_head_of_chip(c)) reassemble full 64q/8kv attention."""
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    cfg = Config.load(TINY, **TINY_RUNTIME)
    Hq, Hkv, Dh = cfg.model.num_attention_heads, cfg.model.num_key_value_heads, cfg.model.head_dim
    g = cfg.q_per_chip
    rng = np.random.default_rng(5)
    S, cp, start = 128, 16, 9
    q = rand_bf16(rng, (cp, Hq, Dh))
    k, v = rand_bf16(rng, (Hkv, S, Dh)), rand_bf16(rng, (Hkv, S, Dh))
    vis = np.arange(S)[None, :] <= (start + np.arange(cp))[:, None]
    # full reference: q head h uses kv head h // (Hq/Hkv)
    full = np.stack([ref_attention(q[:, h:h + 1], k[h // (Hq // Hkv)], v[h // (Hq // Hkv)], vis, Dh ** -0.5)[:, 0]
                     for h in range(Hq)], axis=1)
    kc = dataclasses.replace(KC, attn_block_q=32)
    parts = []
    for c in range(cfg.chips):
        kvh = cfg.kv_head_of_chip(c)
        o = api.attend_prefill_global(j(q[:, c * g:(c + 1) * g]), j(k[kvh]), j(v[kvh]), jnp.int32(start),
                                      scale=Dh ** -0.5, cfg=kc)
        parts.append(f32(o))
    got = np.concatenate(parts, axis=1)
    assert_attn_close(got, full, np.abs(v).max(), ulps=2, what="gqa")


def test_xla_twin_bitwise_only_within_one_kv_block():
    """Review fix (documented, not hidden by a tolerance): the decode twin is bitwise equal to the flash kernel while
    every slot fits one kv block; with several blocks the per-block bf16(exp(s - running max)) rounding differs by
    <= 2 bf16 ulp, and the kernel's bits depend on bkv."""
    rng = np.random.default_rng(0)
    B, S, Dd = 2, 256, 64
    q, k, v = rand_bf16(rng, (B, G, Dd)), rand_bf16(rng, (B, S, Dd), 2.0), rand_bf16(rng, (B, S, Dd))
    lanes = j([0, 1], jnp.int32)

    def run(lengths, bkv):
        a = f32(flash_decode_global(j(q), j(k), j(v), lanes, j(lengths, jnp.int32), scale=Dd ** -0.5, bkv=bkv,
                                    interpret=True))
        b = f32(xla.decode_global_xla(j(q), j(k), j(v), lanes, j(lengths, jnp.int32), scale=Dd ** -0.5))
        return a, b
    a, b = run([60, 33], 64)
    assert np.array_equal(a, b)                                   # one block per slot: bitwise
    a, b = run([256, 200], 256)
    assert np.array_equal(a, b)
    a64, b = run([256, 200], 64)                                  # 4 blocks: not bitwise, within 2 ulp
    assert not np.array_equal(a64, b)
    assert_attn_close(a64, b, np.abs(v).max(), ulps=2, what="pallas bkv=64 vs xla")
    a128, _ = run([256, 200], 128)
    assert not np.array_equal(a64, a128)                           # kernel bits depend on bkv
