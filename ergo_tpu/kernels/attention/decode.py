"""Pallas flash-decoding over the global cache with a traced flattened (slot, kv-block) pair grid and lane
indirection (group D, DESIGN §5.2).

Grid = (max(n_pairs, 1),) "arbitrary" over the live (slot, kv-block) pairs, slot-major, n_pairs = sum_i ceil(len_i/bkv):
a b=16 step at 4K context costs 64 grid steps instead of b * S_max/bkv. Scalar prefetch: lanes [b], lengths [b],
pair_slot [P_max], pair_blk [P_max], n_pairs [1]. The q/out block of a pair is its slot (consecutive pairs of one slot
keep it resident); the k/v block is (lanes[slot], blk) of the [B, S, D] cache. Online softmax in f32 (m, l, acc in
VMEM scratch), P cast to bf16 before P.V (f32 accumulation), finalize bf16(acc / l) at the slot's last block.
A zero buffer is aliased into the output: slots with length 0 are never visited and return zeros; the forced step of
an all-empty call (n_pairs == 0) writes zeros.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NEG_INF = float("-inf")
LANES = 128


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def decode_pairs(lengths, *, bkv: int, s_max: int):
    """lengths int32 [b] -> (pair_slot int32 [P_max], pair_blk int32 [P_max], n_pairs int32 []), slot-major.

    P_max = b * s_max / bkv (static). Entries p >= n_pairs repeat the last live pair (so a static-grid variant would
    neither re-fetch nor change the resident output block); all-empty -> slot 0 / block 0. One-hot compare + cumsum
    only (no sort, no searchsorted)."""
    assert s_max % bkv == 0, (s_max, bkv)
    b = lengths.shape[0]
    nb_max = s_max // bkv
    p_max = b * nb_max
    ln = jnp.clip(lengths.astype(jnp.int32), 0, s_max)
    nblk = (ln + bkv - 1) // bkv                                         # [b]
    cum = jnp.cumsum(nblk)                                               # inclusive
    n_pairs = cum[-1]
    p = jnp.arange(p_max, dtype=jnp.int32)
    p_eff = jnp.minimum(p, jnp.maximum(n_pairs - 1, 0))                  # pad = last live pair
    slot = jnp.sum((cum[None, :] <= p_eff[:, None]).astype(jnp.int32), axis=1)   # [P_max]
    slot = jnp.minimum(slot, b - 1)
    first = jnp.sum(jnp.where(jnp.arange(b)[None, :] == slot[:, None], (cum - nblk)[None, :], 0), axis=1)
    blk = p_eff - first
    live = n_pairs > 0
    slot = jnp.where(live, slot, 0).astype(jnp.int32)
    blk = jnp.where(live, blk, 0).astype(jnp.int32)
    return slot, blk, n_pairs.astype(jnp.int32)


def _decode_kernel(lanes_ref, len_ref, pslot_ref, pblk_ref, npairs_ref,     # scalar prefetch (SMEM)
                   q_ref, k_ref, v_ref, zero_ref,                             # inputs (zero_ref: aliased, unused)
                   o_ref,                                                     # output block [Gp, D]
                   m_ref, l_ref, acc_ref,                                     # VMEM scratch
                   *, scale: float, bkv: int):
    del lanes_ref, zero_ref
    p = pl.program_id(0)
    n_pairs = npairs_ref[0]
    slot = pslot_ref[p]
    blk = pblk_ref[p]
    length = len_ref[slot]

    @pl.when(p >= n_pairs)                       # only the forced step of an all-empty call
    def _():
        o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)

    @pl.when(p < n_pairs)
    def _():
        @pl.when(blk == 0)
        def _():
            m_ref[...] = jnp.full(m_ref.shape, NEG_INF, jnp.float32)
            l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
            acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

        q = q_ref[...]                                                    # bf16 [Gp, D]
        k = k_ref[...]                                                    # bf16 [bkv, D]
        v = v_ref[...]
        s = lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        s = s * jnp.float32(scale)                                        # f32 [Gp, bkv]
        col = blk * bkv + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(col < length, s, NEG_INF)
        m_prev = m_ref[...]                                               # [Gp, LANES] (lane-broadcast)
        l_prev = l_ref[...]
        m_cur = jnp.max(s, axis=1, keepdims=True)                         # [Gp, 1], finite (>= 1 live key)
        m_new = jnp.maximum(m_prev, m_cur)                                # [Gp, LANES]
        alpha = jnp.exp(m_prev - m_new)                                   # 0 at the first block
        pexp = jnp.exp(s - m_new[:, :1])                                  # f32 [Gp, bkv]
        l_ref[...] = alpha * l_prev + jnp.sum(pexp, axis=1, keepdims=True)
        m_ref[...] = m_new
        pv = lax.dot_general(pexp.astype(jnp.bfloat16), v, (((1,), (0,)), ((), ())),
                             preferred_element_type=jnp.float32)          # [Gp, D]
        acc_ref[...] = alpha[:, :1] * acc_ref[...] + pv

        @pl.when((blk + 1) * bkv >= length)
        def _():
            o_ref[...] = (acc_ref[...] / l_ref[...][:, :1]).astype(o_ref.dtype)


def flash_decode_global(q, k, v, lanes, lengths, *, scale: float, bkv: int, interpret: bool = False,
                        vmem_limit_bytes: int | None = None):
    """q bf16 [b, G, D], k/v bf16 [B, S, D] -> bf16 [b, G, D]. Keys [0, lengths[i]) of lane lanes[i] visible."""
    b, G, D = q.shape
    B, S, Dk = k.shape
    assert Dk == D and v.shape == k.shape, (q.shape, k.shape, v.shape)
    assert S % bkv == 0, f"S_max {S} % bkv {bkv}"
    gp = _round_up(G, 8)                                                  # sublane-aligned q rows
    qp = q.astype(jnp.bfloat16)
    if gp != G:
        qp = jnp.pad(qp, ((0, 0), (0, gp - G), (0, 0)))
    lanes = jnp.clip(lanes.astype(jnp.int32), 0, B - 1)
    lengths = jnp.clip(lengths.astype(jnp.int32), 0, S)
    pslot, pblk, n_pairs = decode_pairs(lengths, bkv=bkv, s_max=S)
    grid_n = jnp.maximum(n_pairs, 1)
    zeros = jnp.zeros((b, gp, D), jnp.bfloat16)

    def q_map(p, lanes_r, len_r, ps, pb, npr):
        return (ps[p], 0, 0)

    def kv_map(p, lanes_r, len_r, ps, pb, npr):
        return (lanes_r[ps[p]], pb[p], 0)

    gs = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=5,
        grid=(grid_n,),
        in_specs=[pl.BlockSpec((None, gp, D), q_map),
                  pl.BlockSpec((None, bkv, D), kv_map),
                  pl.BlockSpec((None, bkv, D), kv_map),
                  pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=pl.BlockSpec((None, gp, D), q_map),
        scratch_shapes=[pltpu.VMEM((gp, LANES), jnp.float32),
                        pltpu.VMEM((gp, LANES), jnp.float32),
                        pltpu.VMEM((gp, D), jnp.float32)],
    )
    kernel = functools.partial(_decode_kernel, scale=float(scale), bkv=bkv)
    params = dict(dimension_semantics=("arbitrary",))
    if vmem_limit_bytes is not None:
        params["vmem_limit_bytes"] = int(vmem_limit_bytes)
    out = pl.pallas_call(
        kernel,
        grid_spec=gs,
        out_shape=jax.ShapeDtypeStruct((b, gp, D), jnp.bfloat16),
        input_output_aliases={8: 0},                                      # zeros (arg 8 incl. 5 scalars) -> out
        compiler_params=pltpu.CompilerParams(**params),
        interpret=interpret,
    )(lanes, lengths, pslot, pblk, n_pairs.reshape(1), qp, k.astype(jnp.bfloat16), v.astype(jnp.bfloat16), zeros)
    return out[:, :G]


__all__ = ["decode_pairs", "flash_decode_global"]
