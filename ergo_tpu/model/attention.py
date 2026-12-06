"""Attention sublayers (group B, DESIGN §2.5): decode (replicated rows, collective C1) and prefill (token-sharded
residual: all-gathered xa in, psum_scatter P2 out). Calls D's attend_* and cache writes only.

`kv_layer` is the pair `(k, v)` of this layer's LOCAL cache arrays with the chip dim squeezed: `[B, W, D]` for local
(ring) layers, `[B, S_max, D]` for global layers. `rope` is the pair `(rope_cos, rope_sin)` f32 [S_max, D/2].
"""
from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ergo_tpu.cache import kv as kvc
from ergo_tpu.kernels.attention import api as attn_api
from ergo_tpu.model.layers import (BF16, F32, bf16_after_reduce, dot_f32, psum_chip, psum_scatter_chip, qk_norm,
                                   rope_interleaved, rope_interleaved_lanes, rope_lane_tables, rope_roll_on, up)

_EMPTY_POS = -(2 ** 30)   # position given to empty ring slots: never inside any window, never causal-visible


def _qkv(cfg, attn_w, rope, xa, positions, local: bool):
    """xa bf16 [T, H] -> q bf16 [T, G, D], k, v bf16 [T, D] (two-rounding QK-norm, RoPE on local layers)."""
    m = cfg.model
    D, G, eps = m.head_dim, cfg.q_per_chip, m.rms_norm_eps
    T = xa.shape[0]
    qkv = dot_f32(xa, attn_w.wqkv, "nt").astype(BF16)          # [T, G*D + 2D]
    q = qkv[:, : G * D].reshape(T, G, D)
    k = qkv[:, G * D: G * D + D].reshape(T, 1, D)
    v = qkv[:, G * D + D:]
    q = qk_norm(q, attn_w.q_norm, eps)                            # rounding #1
    k = qk_norm(k, attn_w.k_norm, eps)
    if local and rope_roll_on(cfg):                               # runtime.rope_roll: bitwise, no [.., D/2, 2]
        c_l, s_l = rope_lane_tables(rope[0], rope[1], positions)
        q = rope_interleaved_lanes(up(q), c_l, s_l).astype(BF16)  # rounding #2
        k = rope_interleaved_lanes(up(k), c_l, s_l).astype(BF16)
    elif local:
        cos_t, sin_t = rope
        cos = jnp.take(cos_t, positions, axis=0, mode="clip")
        sin = jnp.take(sin_t, positions, axis=0, mode="clip")
        q = rope_interleaved(up(q), cos, sin).astype(BF16)   # rounding #2
        k = rope_interleaved(up(k), cos, sin).astype(BF16)
    return q, k.reshape(T, D), v


def _scale(cfg) -> float:
    return float(cfg.model.head_dim) ** -0.5


def _out_partial(attn_w, o):
    """o bf16 [T, G, D] -> f32 [T, H] partial of the out-projection over this chip's heads."""
    T = o.shape[0]
    return dot_f32(o.reshape(T, -1), attn_w.wo, "nt")


def attention_decode(cfg, i, attn_w, rope, xa, kv_layer, lanes, pos, live, write=None, lanes_inv=None):
    """-> (kv_layer, a bf16 [b, H]). `write` (default `live`): rows whose k/v are written to the cache; `live` sets
    the global attention lengths. Static `write=False` (check_replicas: every lane computed, live True) emits no cache
    write at all, so the donated cache is returned as is (no scatter that would need a copy of it). `lanes_inv`: see
    decoder_layers_decode."""
    m = cfg.model
    write = live if write is None else write
    no_write = write is False
    local = m.is_local(i)
    k_c, v_c = kv_layer
    q, k, v = _qkv(cfg, attn_w, rope, xa, pos, local)
    if local:
        if not no_write:
            k_c = kvc.ring_write_decode(k_c, k, lanes, pos, write)
            v_c = kvc.ring_write_decode(v_c, v, lanes, pos, write)
        o = attn_api.attend_decode_local(q, k_c, v_c, lanes, pos, window=m.local_attention_window, scale=_scale(cfg),
                                         cfg=cfg.runtime.kernels, lanes_inv=lanes_inv)
    else:
        if not no_write:
            k_c = kvc.global_write_decode(k_c, k, lanes, pos, write)
            v_c = kvc.global_write_decode(v_c, v, lanes, pos, write)
        lengths = jnp.where(live, pos + 1, 0).astype(jnp.int32)
        o = attn_api.attend_decode_global(q, k_c, v_c, lanes, lengths, scale=_scale(cfg), cfg=cfg.runtime.kernels,
                                          lanes_inv=lanes_inv)
    a = bf16_after_reduce(psum_chip(_out_partial(attn_w, o.astype(BF16)), cfg))    # C1 (f32 reduce, A7)
    return (k_c, v_c), a


def attention_prefill(cfg, i, attn_w, rope, xa_full, kv_layer, lane, start, n_valid):
    """xa_full bf16 [Cp, H] -> (kv_layer, a bf16 [Tc, H])."""
    m = cfg.model
    local = m.is_local(i)
    k_c, v_c = kv_layer
    cp = xa_full.shape[0]
    positions = (start + jnp.arange(cp, dtype=jnp.int32)).astype(jnp.int32)
    q, k, v = _qkv(cfg, attn_w, rope, xa_full, positions, local)
    if local:
        win = m.local_attention_window if k_c.shape[1] != m.local_attention_window else None   # slack: gather
        rk, rpos = kvc.ring_context(k_c, lane, start, win)
        rv, _ = kvc.ring_context(v_c, lane, start, win)
        rpos = jnp.where(rpos < 0, _EMPTY_POS, rpos).astype(jnp.int32)
        k_ctx = jnp.concatenate([rk.astype(BF16), k], axis=0)
        v_ctx = jnp.concatenate([rv.astype(BF16), v], axis=0)
        k_pos = jnp.concatenate([rpos, positions], axis=0)
        o = attn_api.attend_prefill_local(q, k_ctx, v_ctx, positions, k_pos, window=m.local_attention_window,
                                          scale=_scale(cfg))
        k_c = kvc.ring_write_prefill(k_c, lane, k, start, n_valid)     # AFTER attention
        v_c = kvc.ring_write_prefill(v_c, lane, v, start, n_valid)
    else:
        k_c = kvc.global_write_prefill(k_c, lane, k, start)
        v_c = kvc.global_write_prefill(v_c, lane, v, start)
        k_l = lax.dynamic_index_in_dim(k_c, lane, axis=0, keepdims=False)
        v_l = lax.dynamic_index_in_dim(v_c, lane, axis=0, keepdims=False)
        o = attn_api.attend_prefill_global(q, k_l, v_l, start, scale=_scale(cfg), cfg=cfg.runtime.kernels)
    a_sh = bf16_after_reduce(psum_scatter_chip(_out_partial(attn_w, o.astype(BF16)), axis=0, tag="P2"))  # P2 (A7)
    return (k_c, v_c), a_sh


__all__ = ["attention_decode", "attention_prefill"]
