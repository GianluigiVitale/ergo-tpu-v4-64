"""Chunked prefill (Cp > W, several chunks, last padded) followed by decode steps, through the cache helpers and the
attend_* ops, == full-sequence masked attention computed from scratch (group D, MODULES §D tests)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.cache import kv as K
from ergo_tpu.config import KernelConfig
from ergo_tpu.kernels.attention import api
from tests.kernels.attention.reference import assert_attn_close, rand_bf16, ref_attention, window_visible

G, D, W, S, B = 2, 32, 16, 128, 4
SCALE = D ** -0.5


def _kc(backend: str, cp: int) -> KernelConfig:
    return KernelConfig(attn_decode=backend, attn_prefill=backend, attn_decode_block_kv=32,
                        attn_prefill_block_kv=32, attn_block_q=16, allow_untested_tiles=True, interpret=True)


@jax.jit
def _local_prefill(ring_k, ring_v, lane, q, kc, vc, start, n_valid):
    cp = q.shape[0]
    rk, kpos = K.ring_context(ring_k, lane, start)
    rv, _ = K.ring_context(ring_v, lane, start)
    q_pos = start + jnp.arange(cp, dtype=jnp.int32)
    o = api.attend_prefill_local(q, jnp.concatenate([rk, kc]), jnp.concatenate([rv, vc]), q_pos,
                                 jnp.concatenate([kpos, q_pos]), window=W, scale=SCALE)
    ring_k = K.ring_write_prefill(ring_k, lane, kc, start, n_valid)       # AFTER attention (DESIGN §2.5)
    ring_v = K.ring_write_prefill(ring_v, lane, vc, start, n_valid)
    return ring_k, ring_v, o


def _global_prefill(kcfg):
    @jax.jit
    def f(gk, gv, lane, q, kc, vc, start):
        gk = K.global_write_prefill(gk, lane, kc, start)
        gv = K.global_write_prefill(gv, lane, vc, start)
        kl = jax.lax.dynamic_index_in_dim(gk, lane, 0, keepdims=False)
        vl = jax.lax.dynamic_index_in_dim(gv, lane, 0, keepdims=False)
        return gk, gv, api.attend_prefill_global(q, kl, vl, start, scale=SCALE, cfg=kcfg)
    return f


@jax.jit
def _local_decode(ring_k, ring_v, q, kn, vn, lanes, pos, live):
    ring_k = K.ring_write_decode(ring_k, kn, lanes, pos, live)
    ring_v = K.ring_write_decode(ring_v, vn, lanes, pos, live)
    return ring_k, ring_v, api.attend_decode_local(q, ring_k, ring_v, lanes, pos, window=W, scale=SCALE)


def _global_decode(kcfg):
    @jax.jit
    def f(gk, gv, q, kn, vn, lanes, pos, live):
        gk = K.global_write_decode(gk, kn, lanes, pos, live)
        gv = K.global_write_decode(gv, vn, lanes, pos, live)
        lengths = jnp.where(live, pos + 1, 0)
        return gk, gv, api.attend_decode_global(q, gk, gv, lanes, lengths, scale=SCALE, cfg=kcfg)
    return f


@pytest.mark.parametrize("backend", ["xla", "pallas"])
@pytest.mark.parametrize("cp,n_prompt", [(32, 84), (40, 45), (8, 21), (16, 16)])
def test_chunked_prefill_then_decode(backend, cp, n_prompt):
    rng = np.random.default_rng(cp * 1000 + n_prompt)
    n_dec = 7
    lanes_used = (2, 0)                           # two sequences on two lanes, decoded together (lanes permuted)
    n_total = n_prompt + n_dec
    seq = {ln: dict(q=rand_bf16(rng, (n_total, G, D)), k=rand_bf16(rng, (n_total, D), 2.0),
                    v=rand_bf16(rng, (n_total, D))) for ln in lanes_used}
    kcfg = _kc(backend, cp)
    gpre, gdec = _global_prefill(kcfg), _global_decode(kcfg)
    # caches start with garbage (stale data of a previous request on these lanes)
    ring_k, ring_v = jnp.asarray(rand_bf16(rng, (B, W, D)), jnp.bfloat16), jnp.asarray(rand_bf16(rng, (B, W, D)), jnp.bfloat16)
    gk, gv = jnp.asarray(rand_bf16(rng, (B, S, D)), jnp.bfloat16), jnp.asarray(rand_bf16(rng, (B, S, D)), jnp.bfloat16)
    out_loc = {ln: np.zeros((n_total, G, D), np.float32) for ln in lanes_used}
    out_glo = {ln: np.zeros((n_total, G, D), np.float32) for ln in lanes_used}

    # ---- chunked prefill per lane; the last chunk is padded with garbage rows (must never reach the ring)
    for ln in lanes_used:
        sq = seq[ln]
        for start in range(0, n_prompt, cp):
            nv = min(cp, n_prompt - start)
            pad = cp - nv
            q = np.concatenate([sq["q"][start:start + nv], rand_bf16(rng, (pad, G, D))])
            kc = np.concatenate([sq["k"][start:start + nv], rand_bf16(rng, (pad, D), 9.0)])
            vc = np.concatenate([sq["v"][start:start + nv], rand_bf16(rng, (pad, D), 9.0)])
            a = (jnp.int32(ln), jnp.asarray(q, jnp.bfloat16), jnp.asarray(kc, jnp.bfloat16),
                 jnp.asarray(vc, jnp.bfloat16), jnp.int32(start))
            ring_k, ring_v, o = _local_prefill(ring_k, ring_v, *a, jnp.int32(nv))
            out_loc[ln][start:start + nv] = np.asarray(o, np.float32)[:nv]
            gk, gv, o = gpre(gk, gv, *a)
            out_glo[ln][start:start + nv] = np.asarray(o, np.float32)[:nv]

    # ---- decode steps for both lanes at once; slot order permuted vs lane ids; one dead slot (lane 1) every step
    lanes = jnp.asarray([lanes_used[1], 1, lanes_used[0]], jnp.int32)
    ring1, g1 = np.asarray(ring_k, np.float32)[1].copy(), np.asarray(gk, np.float32)[1].copy()
    for t in range(n_dec):
        p = n_prompt + t
        rows = [lanes_used[1], None, lanes_used[0]]
        q = np.stack([seq[r]["q"][p] if r is not None else rand_bf16(rng, (G, D)) for r in rows])
        kn = np.stack([seq[r]["k"][p] if r is not None else rand_bf16(rng, (D,)) for r in rows])
        vn = np.stack([seq[r]["v"][p] if r is not None else rand_bf16(rng, (D,)) for r in rows])
        pos = jnp.asarray([p, 3, p], jnp.int32)
        live = jnp.asarray([True, False, True])
        a = (jnp.asarray(q, jnp.bfloat16), jnp.asarray(kn, jnp.bfloat16), jnp.asarray(vn, jnp.bfloat16), lanes, pos, live)
        ring_k, ring_v, o = _local_decode(ring_k, ring_v, *a)
        o = np.asarray(o, np.float32)
        out_loc[lanes_used[1]][p], out_loc[lanes_used[0]][p] = o[0], o[2]
        gk, gv, o = gdec(gk, gv, *a)
        o = np.asarray(o, np.float32)
        assert not o[1].any()                                            # dead slot: length 0 -> zeros
        out_glo[lanes_used[1]][p], out_glo[lanes_used[0]][p] = o[0], o[2]
    # dead slot never wrote its lane
    np.testing.assert_array_equal(np.asarray(ring_k, np.float32)[1], ring1)
    np.testing.assert_array_equal(np.asarray(gk, np.float32)[1], g1)

    # ---- from-scratch references over the full sequences
    pos_all = np.arange(n_total)
    for ln in lanes_used:
        sq = seq[ln]
        vmax = np.abs(sq["v"]).max()
        ref_l = ref_attention(sq["q"], sq["k"], sq["v"], window_visible(pos_all, pos_all, W), SCALE)
        ref_g = ref_attention(sq["q"], sq["k"], sq["v"], pos_all[None, :] <= pos_all[:, None], SCALE)
        assert_attn_close(out_loc[ln], ref_l, vmax, ulps=1, what=f"local lane {ln}")
        assert_attn_close(out_glo[ln], ref_g, vmax, ulps=1 if backend == "xla" else 2, what=f"global lane {ln}")
        # the ring of the lane holds exactly the last W positions of the sequence
        rk = np.asarray(ring_k, np.float32)[ln]
        for pp in range(n_total - W, n_total):
            np.testing.assert_array_equal(rk[pp % W], sq["k"][pp])
