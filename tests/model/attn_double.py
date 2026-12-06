"""Test double for D's attend_* with the flash normalization of A's oracle and D's Pallas kernels:
P = bf16(exp(s - m)) (unnormalized), o = bf16(f32(P . V) / l). D's XLA twins use the same convention since the
integration (B note 1); this unblocked double is kept so B's strict parity tests isolate B's own numerics.

Same signatures and window rule as `ergo_tpu.kernels.attention.api` (unblocked; tiny shapes only).
"""
from __future__ import annotations

import types

import jax.numpy as jnp


def _attend(q, k, v, visible, scale):
    """q [Bt, Q, G, D], k/v [Bt, K, D], visible [Bt, Q, K] -> bf16 [Bt, Q, G, D]."""
    bt, nq, g, d = q.shape
    s = jnp.einsum("bqgd,bkd->bqgk", q.astype(jnp.bfloat16), k.astype(jnp.bfloat16),
                   preferred_element_type=jnp.float32) * jnp.float32(scale)
    s = jnp.where(visible[:, :, None, :], s, -jnp.inf)
    m = jnp.max(s, axis=-1, keepdims=True)
    m = jnp.where(jnp.isfinite(m), m, 0.0)
    e = jnp.exp(s - m)
    l = jnp.sum(e, axis=-1, keepdims=True)
    o = jnp.einsum("bqgk,bkd->bqgd", e.astype(jnp.bfloat16), v.astype(jnp.bfloat16),
                   preferred_element_type=jnp.float32)
    return (o / jnp.where(l > 0, l, 1.0)).astype(jnp.bfloat16)


def attend_decode_local(q, k_ring, v_ring, lanes, pos, *, window, scale):
    W = k_ring.shape[1]
    k, v = jnp.take(k_ring, lanes, axis=0), jnp.take(v_ring, lanes, axis=0)
    p = pos[:, None]
    kp = p - jnp.mod(p - jnp.arange(W)[None, :], W)
    vis = (kp >= 0) & (p - kp <= window - 1)
    return _attend(q[:, None], k, v, vis[:, None, :], scale)[:, 0]


def attend_decode_global(q, k, v, lanes, lengths, *, scale, cfg):
    S = k.shape[1]
    kk, vv = jnp.take(k, lanes, axis=0), jnp.take(v, lanes, axis=0)
    vis = jnp.arange(S)[None, :] < lengths[:, None]
    return _attend(q[:, None], kk, vv, vis[:, None, :], scale)[:, 0]


def attend_prefill_local(q, k_ctx, v_ctx, q_pos, k_pos, *, window, scale):
    d = q_pos[:, None] - k_pos[None, :]
    vis = (k_pos[None, :] >= 0) & (d >= 0) & (d <= window - 1)
    return _attend(q[None], k_ctx[None], v_ctx[None], vis[None], scale)[0]


def attend_prefill_global(q, k, v, start, *, scale, cfg):
    cp, S = q.shape[0], k.shape[0]
    qp = start + jnp.arange(cp)
    vis = jnp.arange(S)[None, :] <= qp[:, None]
    return _attend(q[None], k[None], v[None], vis[None], scale)[0]


API = types.ModuleType("attn_double_api")          # hashable stand-in for ergo_tpu.kernels.attention.api
for _f in (attend_decode_local, attend_decode_global, attend_prefill_local, attend_prefill_global):
    setattr(API, _f.__name__, _f)
