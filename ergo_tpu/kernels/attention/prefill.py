"""Pallas causal flash prefill over the global cache with a traced kv-block bound (group D, DESIGN §5.2).

q rows are the Cp*G (token, head) pairs token-major (row r -> position start + r // G). Grid (Cp*G/bq, n_kv),
n_kv = ceil((start + Cp)/bkv) traced (scalar prefetch), dims ("parallel", "arbitrary"). For q block i only kv blocks
j <= last_i = (start + last token of block i) // bkv are live: the kv index map clamps j to last_i (no new DMA) and the
body skips them. Online softmax in f32, P cast to bf16 before P.V (f32 accumulation), output bf16(acc / l).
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


def _row_token(r, g: int):
    """(token, head) row -> token index (G static)."""
    if g == 1:
        return r
    if g & (g - 1) == 0:
        return lax.shift_right_logical(r, g.bit_length() - 1)
    return r // g


def _prefill_kernel(start_ref, nkv_ref,                       # scalar prefetch
                    q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *, scale: float, bq: int, bkv: int, g: int):
    i = pl.program_id(0)
    j = pl.program_id(1)
    start = start_ref[0]
    n_kv = nkv_ref[0]
    last = (start + _row_token(i * bq + bq - 1, g)) // bkv          # last live kv block of this q block

    @pl.when(j == 0)
    def _():
        m_ref[...] = jnp.full(m_ref.shape, NEG_INF, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    @pl.when(j <= last)
    def _():
        q = q_ref[...]                                               # bf16 [bq, D]
        k = k_ref[...]                                               # bf16 [bkv, D]
        v = v_ref[...]
        s = lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        s = s * jnp.float32(scale)                                   # f32 [bq, bkv]
        row = i * bq + lax.broadcasted_iota(jnp.int32, s.shape, 0)
        qpos = start + _row_token(row, g)
        kpos = j * bkv + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(kpos <= qpos, s, NEG_INF)
        m_prev = m_ref[...]
        l_prev = l_ref[...]
        m_cur = jnp.max(s, axis=1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_cur)                            # finite: key 0 of block 0 is always visible
        alpha = jnp.exp(m_prev - m_new)
        pexp = jnp.exp(s - m_new[:, :1])
        l_ref[...] = alpha * l_prev + jnp.sum(pexp, axis=1, keepdims=True)
        m_ref[...] = m_new
        pv = lax.dot_general(pexp.astype(jnp.bfloat16), v, (((1,), (0,)), ((), ())),
                             preferred_element_type=jnp.float32)
        acc_ref[...] = alpha[:, :1] * acc_ref[...] + pv

    @pl.when(j == n_kv - 1)
    def _():
        o_ref[...] = (acc_ref[...] / l_ref[...][:, :1]).astype(o_ref.dtype)


def flash_prefill_global(q, k, v, start, *, scale: float, bq: int, bkv: int, interpret: bool = False,
                         vmem_limit_bytes: int | None = None):
    """q bf16 [Cp, G, D], k/v bf16 [S, D]; keys [0, start + i] visible to row i -> bf16 [Cp, G, D]."""
    cp, G, D = q.shape
    S = k.shape[0]
    assert k.shape == (S, D) and v.shape == (S, D), (q.shape, k.shape, v.shape)
    assert (cp * G) % bq == 0, f"Cp*G {cp * G} % bq {bq}"
    assert S % bkv == 0, f"S {S} % bkv {bkv}"
    nq = cp * G // bq
    start = jnp.clip(jnp.asarray(start, jnp.int32), 0, S - 1)
    n_kv = jnp.clip((start + cp + bkv - 1) // bkv, 1, S // bkv)
    q2 = q.astype(jnp.bfloat16).reshape(cp * G, D)

    def q_map(i, j, st, nk):
        return (i, 0)

    def kv_map(i, j, st, nk):
        last = (st[0] + _row_token(i * bq + bq - 1, G)) // bkv
        return (jnp.minimum(j, jnp.minimum(last, S // bkv - 1)), 0)

    gs = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(nq, n_kv),
        in_specs=[pl.BlockSpec((bq, D), q_map),
                  pl.BlockSpec((bkv, D), kv_map),
                  pl.BlockSpec((bkv, D), kv_map)],
        out_specs=pl.BlockSpec((bq, D), q_map),
        scratch_shapes=[pltpu.VMEM((bq, LANES), jnp.float32),
                        pltpu.VMEM((bq, LANES), jnp.float32),
                        pltpu.VMEM((bq, D), jnp.float32)],
    )
    kernel = functools.partial(_prefill_kernel, scale=float(scale), bq=bq, bkv=bkv, g=G)
    params = dict(dimension_semantics=("parallel", "arbitrary"))
    if vmem_limit_bytes is not None:
        params["vmem_limit_bytes"] = int(vmem_limit_bytes)
    out = pl.pallas_call(
        kernel,
        grid_spec=gs,
        out_shape=jax.ShapeDtypeStruct((cp * G, D), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(**params),
        interpret=interpret,
    )(start.reshape(1), n_kv.reshape(1).astype(jnp.int32), q2, k.astype(jnp.bfloat16), v.astype(jnp.bfloat16))
    return out.reshape(cp, G, D)


__all__ = ["flash_prefill_global"]
