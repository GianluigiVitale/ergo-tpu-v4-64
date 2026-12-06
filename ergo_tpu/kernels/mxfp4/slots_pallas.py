"""plan_slots as ONE Pallas scalar (SMEM) kernel (track sampler-slots lever 6, runtime.plan_slots_kernel).

The XLA plan_slots (panels.py: one-hot [T, K_top, E_loc] + any + cumsum + two select-sums) lowers to ~5 tiny fusions
per MoE decode layer (diag2 traces: ~0.39 ms/step b1, ~0.6 ms b16 over 63 MoE layers). The metadata is a few hundred
integers, so one kernel on the scalar core walks it in SMEM: mark used experts, scan them in id order (slot = rank),
then look every owned route up. Integer-only: bitwise equal to plan_slots by construction (tests/kernels/mxfp4/
test_slots_pallas.py: random routings incl. placement replica slots, all-unowned, all-one-expert, out-of-range ids).

DONT-REPEAT #39 (interpret mode does not trap out-of-range accesses): every SMEM index is clipped in the kernel
(expert id to [0, E_loc), slot to [0, cap)), not only by the input contract.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ergo_tpu.kernels.mxfp4.panels import GroupMeta, Slots

Array = jax.Array


def _kernel(code_ref, route_ref, expert_ref, ng_ref, slot_ref, *, n: int, e_loc: int, cap: int):
    """code_ref int32 [n]: local expert of route r if owned else -1. -> route_ref int32 [n], expert_ref int32 [cap],
    ng_ref int32 [1]. slot_ref: SMEM int32 [e_loc] scratch (1 = used, then the slot of a used expert)."""
    def zero_used(e, c):
        slot_ref[e] = jnp.int32(0)
        return c

    lax.fori_loop(0, e_loc, zero_used, 0)

    def mark(r, c):
        v = code_ref[r]
        e = jnp.clip(v, 0, e_loc - 1)                    # as plan_slots: owned out-of-range ids are clipped
        slot_ref[e] = jnp.where(v >= 0, jnp.int32(1), slot_ref[e])
        return c

    lax.fori_loop(0, n, mark, 0)

    def zero_expert(s, c):
        expert_ref[s] = jnp.int32(0)
        return c

    lax.fori_loop(0, cap, zero_expert, 0)

    def scan(e, cnt):
        u = slot_ref[e]
        s = jnp.minimum(cnt, cap - 1)                    # cnt < cap whenever u == 1 (distinct experts <= cap)
        expert_ref[s] = jnp.where(u > 0, e, expert_ref[s])
        slot_ref[e] = cnt                                # slot of e (read only for used experts)
        return cnt + u

    cnt = lax.fori_loop(0, e_loc, scan, jnp.int32(0))
    ng_ref[0] = jnp.minimum(cnt, cap)

    def lookup(r, c):
        v = code_ref[r]
        e = jnp.clip(v, 0, e_loc - 1)
        route_ref[r] = jnp.where(v >= 0, slot_ref[e], jnp.int32(0))
        return c

    lax.fori_loop(0, n, lookup, 0)


def plan_slots_pallas(local_expert: Array, owned: Array, *, num_local_experts: int, interpret: bool = False) -> Slots:
    """Same contract and bits as panels.plan_slots (local_expert/owned [T, K_top] -> Slots)."""
    if local_expert.ndim != 2 or owned.shape != local_expert.shape:
        raise ValueError("plan_slots takes local_expert/owned of shape [T, K_top]")
    t, k_top = local_expert.shape
    e_loc = int(num_local_experts)
    n = t * k_top
    cap = max(1, min(e_loc, n))
    owned = owned.astype(jnp.bool_)
    # one XLA fusion: owned routes carry their clipped local id (as plan_slots: clip, not drop), others -1
    code = jnp.where(owned, jnp.clip(local_expert.astype(jnp.int32), 0, e_loc - 1), jnp.int32(-1)).reshape(n)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    route, expert, ng = pl.pallas_call(
        functools.partial(_kernel, n=n, e_loc=e_loc, cap=cap),
        out_shape=(jax.ShapeDtypeStruct((n,), jnp.int32), jax.ShapeDtypeStruct((cap,), jnp.int32),
                   jax.ShapeDtypeStruct((1,), jnp.int32)),
        in_specs=[smem],
        out_specs=(smem, smem, smem),
        scratch_shapes=[pltpu.SMEM((e_loc,), jnp.int32)],
        interpret=interpret,
    )(code)
    return Slots(meta=GroupMeta(expert=expert, num_groups=ng[0]), route_slot=route.reshape(t, k_top), owned=owned)
