"""XLA versions of all four attention ops (group D, DESIGN §2.4, §5.2): the same formula as the kernels, NOT bitwise.

Twin vs kernel (review fix; measured on CPU interpret): the twins round bf16(exp(s - global max)) once over the whole
row; the flash kernels (decode / prefill global) round bf16(exp(s - running max)) per kv block, rescale by alpha and
accumulate l in another f32 order. So they are bitwise equal only while every slot fits ONE kv block; with more blocks
they differ by up to 2 bf16 ulp (e.g. B=2, S=256, D=64, bkv=64, lengths [256, 200]: 76 of 256 outputs, max 3.9e-3),
and the kernel's own bits depend on bkv. Switching `attn_decode` / `attn_prefill` between "pallas" and "xla", or
changing bkv, therefore changes engine bits; the attention gates compare kernel vs twin within 2 ulp (one-hot inputs
bit-exactly), never bitwise.

Numerics (u6 B10.2, DESIGN §2.4), shared by every variant:
  s = f32(q . k) (bf16 operands, f32 accumulation) * scale;  masked -> -inf;  e = exp(s - max) in f32;
  o = bf16(f32(bf16(e) . V) / sum(e)) (flash convention, = A's engine oracle and the Pallas kernels; integration).  Rows with no visible key return exact zeros (never NaN).
Window rule (local layers): key visible iff 0 <= q_pos - k_pos <= window - 1 and k_pos >= 0 (empty ring slots < 0).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

Array = jax.Array
NEG_INF = float("-inf")


def _scores_k_lhs(qm: Array, k: Array) -> Array:
    """qm bf16 [Bt, M, D], k [Bt, K, D] -> f32 [Bt, M, K] = "bkd,bmd->bkm" (k the LHS in its stored form) transposed.
    The barrier keeps XLA's algebraic simplifier from folding transpose(dot(k, q)) back into dot(q, k) (it does on
    CPU without it: the compiled program is then the production one); it is the identity."""
    st = lax.dot_general(k.astype(jnp.bfloat16), qm, (((2,), (2,)), ((0,), (0,))),
                         preferred_element_type=jnp.float32)                # f32 [Bt, K, M]
    return jnp.swapaxes(lax.optimization_barrier(st), 1, 2)


def _attend(q: Array, k: Array, v: Array, visible: Array, scale: float, k_lhs: bool = False) -> Array:
    """q [Bt, Q, G, D], k/v [Bt, K, D], visible bool [Bt, Q, K] -> bf16 [Bt, Q, G, D].

    Rows are flattened token-major to (Q*G) so both products are plain batched matmuls ("bmd,bkd->bmk" and
    "bmk,bkd->bmd"): bf16 operands, f32 accumulation (the XLA:CPU DotThunk rejects some bf16 x bf16 = f32 forms
    with transposed outputs, and these are the forms the TPU emitter likes best anyway).
    `k_lhs` (kernels.local_ring_k_lhs, KV1 layout): the scores come from "bkd,bmd->bkm" (k is the LHS in its stored
    [Bt, K, D] form: non-contracting K, contracting minor D, i.e. the canonical LHS) and the small f32 [Bt, K, Q*G]
    is transposed to [Bt, Q*G, K] behind an optimization barrier; every score is the same D-long bf16 x bf16 -> f32
    dot, the rest is unchanged."""
    bt, nq, g, d = q.shape
    qm = q.astype(jnp.bfloat16).reshape(bt, nq * g, d)
    if k_lhs:
        s = _scores_k_lhs(qm, k)                                            # f32 [Bt, Q*G, K]
    else:
        s = lax.dot_general(qm, k.astype(jnp.bfloat16), (((2,), (2,)), ((0,), (0,))),
                            preferred_element_type=jnp.float32)             # f32 [Bt, Q*G, K]
    s = s * jnp.float32(scale)
    vis = jnp.repeat(visible, g, axis=1)                                     # [Bt, Q*G, K] (row = q*G + g)
    s = jnp.where(vis, s, NEG_INF)
    m = jnp.max(s, axis=-1, keepdims=True)
    m = jnp.where(jnp.isfinite(m), m, 0.0)                                   # fully masked rows -> e = 0 everywhere
    e = jnp.exp(s - m)
    l = jnp.sum(e, axis=-1, keepdims=True)                                   # f32, unrounded e
    p = e.astype(jnp.bfloat16)                                               # flash convention: unnormalized P
    o = lax.dot_general(p, v.astype(jnp.bfloat16), (((2,), (1,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32)                 # f32 [Bt, Q*G, D]
    o = o / jnp.where(l > 0, l, 1.0)
    return o.astype(jnp.bfloat16).reshape(bt, nq, g, d)


def lane_rows(ring, lanes, kv_take: bool = False):
    """ring [B, ...] -> the rows of `lanes` [b] (index clipped to B - 1). kv_take (audit 2026-12-03 #7) and b == 1:
    a dynamic_slice of the one lane (its start is clamped like the clip gather) instead of a gather."""
    if kv_take and lanes.shape[0] == 1:
        return lax.dynamic_slice_in_dim(ring, lanes.astype(jnp.int32)[0], 1, axis=0)
    return jnp.take(ring, lanes, axis=0, mode="clip")


def lane_order(lanes_inv, *rows):
    """Rows given in `lanes` order -> lane order (row l = lane l); lanes_inv [B] is the inverse of the permutation
    `lanes` (lanes[lanes_inv[l]] == l)."""
    return tuple(jnp.take(r, lanes_inv, axis=0, mode="clip") for r in rows)


def decode_local_xla(q, k_ring, v_ring, lanes, pos, *, window: int, scale: float, kv_take: bool = False,
                     lanes_inv=None, k_lhs: bool = False):
    """q bf16 [b, G, D]; k_ring/v_ring [B, W, D] (already holding the current token at slot pos % W; W = window, or
    window + slack: then the window slots are gathered in the no-slack order, cache/kv.py);
    lanes int32 [b]; pos int32 [b] (position of the current token) -> bf16 [b, G, D].
    kv_take (audit 2026-12-03 #7): with `lanes_inv` (b == B and lanes a permutation of every lane) the ring is read
    in place in lane order and only q / pos / the output rows are permuted; b == 1: a dynamic_slice (lane_rows). The
    rows are independent (batched dots), so the values are bitwise those of the gather path.
    k_lhs (kernels.local_ring_k_lhs, KV1 layout): the score product with K as the dot's LHS (_attend)."""
    if kv_take and lanes_inv is not None:
        qn, pn = lane_order(lanes_inv, q, pos)
        on = _decode_local_rows(qn, k_ring, v_ring, pn, window=window, scale=scale, k_lhs=k_lhs)
        return jnp.take(on, lanes, axis=0, mode="clip")
    k = lane_rows(k_ring, lanes, kv_take)                                   # [b, W, D]
    v = lane_rows(v_ring, lanes, kv_take)
    return _decode_local_rows(q, k, v, pos, window=window, scale=scale, k_lhs=k_lhs)


def _decode_local_rows(q, k, v, pos, *, window: int, scale: float, k_lhs: bool = False):
    """q [b, G, D]; k/v [b, W, D] = the rows' own rings -> bf16 [b, G, D]."""
    W = k.shape[1]
    p = pos.astype(jnp.int32)[:, None]                                      # [b, 1]
    if W != window:
        # ring with slack (W_ring = window + slack, SPEC-DECODE §5): gather the `window` slots of today's layout in
        # today's order (p_s = p - ((p - s) mod window), ring slot p_s mod W_ring); same keys, same order as W == window
        s_idx = jnp.arange(window, dtype=jnp.int32)[None, :]
        k_pos = p - jnp.mod(p - s_idx, window)
        idx = jnp.mod(k_pos, W)                                             # [b, window]
        k = jnp.take_along_axis(k, idx[:, :, None], axis=1)
        v = jnp.take_along_axis(v, idx[:, :, None], axis=1)
    else:
        s_idx = jnp.arange(W, dtype=jnp.int32)[None, :]
        k_pos = p - jnp.mod(p - s_idx, W)                                   # latest position <= p in slot s
    d = p - k_pos
    vis = (k_pos >= 0) & (d >= 0) & (d <= window - 1)                      # [b, W]
    return _attend(q[:, None], k, v, vis[:, None, :], scale, k_lhs=k_lhs)[:, 0]


def decode_global_xla(q, k, v, lanes, lengths, *, scale: float, kv_take: bool = False, lanes_inv=None):
    """q bf16 [b, G, D]; k/v [B, S, D]; keys [0, lengths[i]) visible to slot i -> bf16 [b, G, D].
    kv_take / lanes_inv: as decode_local_xla (no gather of the [B, S, D] cache rows)."""
    if kv_take and lanes_inv is not None:
        qn, ln = lane_order(lanes_inv, q, lengths)
        on = _decode_global_rows(qn, k, v, ln, scale=scale)
        return jnp.take(on, lanes, axis=0, mode="clip")
    kk = lane_rows(k, lanes, kv_take)                                       # [b, S, D]
    vv = lane_rows(v, lanes, kv_take)
    return _decode_global_rows(q, kk, vv, lengths, scale=scale)


def _decode_global_rows(q, kk, vv, lengths, *, scale: float):
    S = kk.shape[1]
    vis =jnp.arange(S, dtype=jnp.int32)[None, :] < lengths.astype(jnp.int32)[:, None]
    return _attend(q[:, None], kk, vv, vis[:, None, :], scale)[:, 0]


def _local_visible(q_pos: Array, k_pos: Array, window: int) -> Array:
    d = q_pos[:, None] - k_pos[None, :]
    return (k_pos[None, :] >= 0) & (d >= 0) & (d <= window - 1)


def prefill_local_xla(q, k_ctx, v_ctx, q_pos, k_pos, *, window: int, scale: float):
    """Blocked over q blocks of min(W, Cp) rows.

    q bf16 [Cp, G, D]; k_ctx/v_ctx [W + Cp, D] = ring context (W slots, any order) ++ the chunk's k/v;
    q_pos int32 [Cp]; k_pos int32 [W + Cp] (< 0 = empty slot). Query block [s, s + Bq) only needs keys
    k_ctx[s : s + W + Bq] (ring rows are needed only by rows < W - 1, which all sit in block 0), so the score
    memory is O(G * Bq * (W + Bq)) instead of O(G * Cp * (W + Cp)). Exact (no cross-block softmax merge)."""
    cp, G, D = q.shape
    nk = k_ctx.shape[0]
    W = nk - cp
    bq = min(W, cp)
    nb = -(-cp // bq)
    pad_q = nb * bq - cp
    if pad_q:
        q = jnp.pad(q, ((0, pad_q), (0, 0), (0, 0)))
        q_pos = jnp.pad(q_pos, (0, pad_q))
    pad_k = nb * bq + W - nk                                                 # keys of the last block stay in range
    if pad_k > 0:
        k_ctx = jnp.pad(k_ctx, ((0, pad_k), (0, 0)))
        v_ctx = jnp.pad(v_ctx, ((0, pad_k), (0, 0)))
        k_pos = jnp.pad(k_pos, (0, pad_k), constant_values=jnp.iinfo(jnp.int32).max)   # q_pos - k_pos < 0
    nkw = W + bq
    q_pos = q_pos.astype(jnp.int32)
    k_pos = k_pos.astype(jnp.int32)

    def block(i):
        s0 = i * bq
        qb = lax.dynamic_slice_in_dim(q, s0, bq, 0)                         # [Bq, G, D]
        qp = lax.dynamic_slice_in_dim(q_pos, s0, bq, 0)
        kb = lax.dynamic_slice_in_dim(k_ctx, s0, nkw, 0)                    # [W + Bq, D]
        vb = lax.dynamic_slice_in_dim(v_ctx, s0, nkw, 0)
        kp = lax.dynamic_slice_in_dim(k_pos, s0, nkw, 0)
        vis = _local_visible(qp, kp, window)                                 # [Bq, W + Bq]
        return _attend(qb[None], kb[None], vb[None], vis[None], scale)[0]    # [Bq, G, D]

    if nb == 1:
        out = block(0)
    else:
        out = lax.map(block, jnp.arange(nb, dtype=jnp.int32)).reshape(nb * bq, G, D)
    return out[:cp]


def prefill_global_xla(q, k, v, start, *, scale: float):
    """q bf16 [Cp, G, D]; k/v [S, D] (chunk already written at start..); keys [0, start + i] visible to row i.
    Masked einsum over the full S (memory G*Cp*S*4 B: only for S_max <= 32768 and Cp <= 1024)."""
    cp = q.shape[0]
    S = k.shape[0]
    qp = jnp.asarray(start, jnp.int32) + jnp.arange(cp, dtype=jnp.int32)
    vis = jnp.arange(S, dtype=jnp.int32)[None, :] <= qp[:, None]            # [Cp, S]
    return _attend(q[None], k[None], v[None], vis[None], scale)[0]


__all__ = ["decode_local_xla", "decode_global_xla", "prefill_local_xla", "prefill_global_xla"]
