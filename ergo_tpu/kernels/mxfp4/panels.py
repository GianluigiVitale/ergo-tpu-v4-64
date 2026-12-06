"""Group planners for the MXFP4 kernel (group C, DESIGN §2.4, §5.1).

Prefill: owned-route panels of pm rows (generalizes prior GLM engine build_expert_panels; sorting is fine at prefill sizes).
Decode: distinct owned experts ("slots") via one-hot compare + cumsum: no sort, no searchsorted, no row gathers.

`plan_panels`/`pack_rows`/`unpack_rows` are adapted from prior GLM engine's panels module
(Apache-2.0, same author): generalized from 32 to `pm` rows, with per-route ownership instead of global sorted
counts + an expert offset.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

Array = jax.Array


@dataclasses.dataclass(frozen=True)
class GroupMeta:
    expert: Array       # int32 [G_cap] local expert of group g (0 when inactive)
    num_groups: Array   # int32 []      active groups (traced grid extent)


@dataclasses.dataclass(frozen=True)
class Panels:
    meta: GroupMeta     # groups = panels of pm rows; G_cap = P
    row_start: Array    # int32 [P]
    live: Array         # int32 [P]   live rows in the panel (0..pm)
    order: Array        # int32 [Rc]  chunk-route ids sorted by (not owned, local expert, route id), stable
    restore: Array      # int32 [Rc]  flat panel row (p*pm + i) of each chunk route (valid where owned)
    owned: Array        # bool  [Rc]


@dataclasses.dataclass(frozen=True)
class Slots:
    meta: GroupMeta     # groups = distinct owned experts; G_cap = S_cap = min(E_loc, T*K_top)
    route_slot: Array   # int32 [T, K_top]
    owned: Array        # bool  [T, K_top]


for _cls in (GroupMeta, Panels, Slots):
    jax.tree_util.register_dataclass(_cls, data_fields=[f.name for f in dataclasses.fields(_cls)], meta_fields=[])


def panel_capacity(r: int, pm: int, e_loc: int) -> int:
    """Static P = min(r, ceil(r/pm) + e_loc - 1), >= 1."""
    return max(1, min(r, -(-r // pm) + e_loc - 1))


def plan_panels(local_expert: Array, owned: Array, *, pm: int, num_local_experts: int) -> Panels:
    """local_expert int32 [Rc] (local id of each chunk route's expert; any value where not owned), owned bool [Rc]
    -> Panels with G_cap = panel_capacity(Rc, pm, E_loc). Owned routes with an out-of-range local id are clipped."""
    if local_expert.ndim != 1 or owned.shape != local_expert.shape:
        raise ValueError("plan_panels takes local_expert/owned of shape [Rc]")
    if pm <= 0 or num_local_experts <= 0:
        raise ValueError("pm and num_local_experts must be positive")
    rc, e_loc = local_expert.shape[0], num_local_experts
    if (rc + pm) * (e_loc + 1) > 2**31 - 1:
        raise ValueError("panel plan exceeds int32 index range")
    cap = panel_capacity(rc, pm, e_loc)
    owned = owned.astype(jnp.bool_)
    le = jnp.clip(local_expert.astype(jnp.int32), 0, e_loc - 1)
    key = jnp.where(owned, le, jnp.int32(e_loc))
    order = jnp.argsort(key, stable=True).astype(jnp.int32)          # (not owned, local expert, route id)
    counts = jax.ops.segment_sum(owned.astype(jnp.int32), le, num_segments=e_loc)
    ends = jnp.cumsum(counts)
    starts = ends - counts                                           # first sorted position of expert e
    panel_counts = (counts + (pm - 1)) // pm
    panel_ends = jnp.cumsum(panel_counts)
    panel_starts = panel_ends - panel_counts
    num_panels = panel_ends[-1]
    p = jnp.arange(cap, dtype=jnp.int32)
    # side="right" skips every empty expert (repeated prefix ends)
    expert = jnp.clip(jnp.searchsorted(panel_ends, p, side="right"), 0, e_loc - 1).astype(jnp.int32)
    active = p < num_panels
    within = (p - jnp.take(panel_starts, expert)) * pm
    row_start = jnp.where(active, jnp.take(starts, expert) + within, 0).astype(jnp.int32)
    live = jnp.where(active, jnp.clip(jnp.take(counts, expert) - within, 0, pm), 0).astype(jnp.int32)
    pos = jnp.zeros((rc,), jnp.int32).at[order].set(jnp.arange(rc, dtype=jnp.int32), unique_indices=True)
    restore = jnp.take(panel_starts, le) * pm + (pos - jnp.take(starts, le))
    restore = jnp.where(owned, restore, 0).astype(jnp.int32)
    meta = GroupMeta(expert=jnp.where(active, expert, 0).astype(jnp.int32),
                     num_groups=jnp.minimum(num_panels, cap).astype(jnp.int32))
    return Panels(meta=meta, row_start=row_start, live=live, order=order, restore=restore, owned=owned)


def pack_rows(src: Array, src_row: Array, panels: Panels, *, pm: int) -> Array:
    """src [N_src, K] bf16, src_row int32 [Rc] -> [P, pm, K]; padding rows are 0.

    Row i of panel p is src[src_row[order[row_start[p] + i]]] for i < live[p]."""
    if src.ndim != 2 or src_row.shape != panels.order.shape:
        raise ValueError("pack_rows geometry disagrees with the panel plan")
    rc = panels.order.shape[0]
    lane = jnp.arange(pm, dtype=jnp.int32)
    pos = panels.row_start[:, None] + lane[None, :]                              # [P, pm] sorted position
    mask = lane[None, :] < panels.live[:, None]
    route = jnp.take(panels.order, jnp.clip(pos, 0, rc - 1), mode="clip")
    row = jnp.take(src_row.astype(jnp.int32), route, mode="clip")
    gathered = jnp.take(src, row, axis=0, mode="clip")                           # [P, pm, K]
    return jnp.where(mask[..., None], gathered, jnp.zeros((), src.dtype))


def unpack_rows(out: Array, panels: Panels) -> Array:
    """[P, pm, N] -> [Rc, N] in chunk-route order; unowned routes are exactly 0."""
    if out.ndim != 3 or out.shape[0] != panels.row_start.shape[0]:
        raise ValueError("unpack_rows geometry disagrees with the panel plan")
    flat = out.reshape(-1, out.shape[-1])
    restored = jnp.take(flat, panels.restore, axis=0, mode="clip")
    return jnp.where(panels.owned[:, None], restored, jnp.zeros((), out.dtype))


def plan_slots(local_expert: Array, owned: Array, *, num_local_experts: int) -> Slots:
    """local_expert/owned [T, K_top] -> Slots (one-hot + cumsum, DESIGN §2.4).

    Slots are the distinct owned local experts in increasing id order; G_cap = min(E_loc, T*K_top). Owned routes with
    an out-of-range local id are clipped (as in plan_panels)."""
    if local_expert.ndim != 2 or owned.shape != local_expert.shape:
        raise ValueError("plan_slots takes local_expert/owned of shape [T, K_top]")
    t, k_top = local_expert.shape
    e_loc = num_local_experts
    cap = max(1, min(e_loc, t * k_top))
    owned = owned.astype(jnp.bool_)
    ids = jnp.arange(e_loc, dtype=jnp.int32)
    le = jnp.clip(local_expert.astype(jnp.int32), 0, e_loc - 1)                 # as plan_panels: clip, not drop
    hit = (le[..., None] == ids) & owned[..., None]                              # [T, K_top, E_loc]
    used = jnp.any(hit.reshape(t * k_top, e_loc), axis=0)                        # [E_loc]
    slot_of = jnp.cumsum(used.astype(jnp.int32)) - 1                             # [E_loc]
    sel = used[None, :] & (slot_of[None, :] == jnp.arange(cap, dtype=jnp.int32)[:, None])   # [cap, E_loc]
    expert = jnp.sum(jnp.where(sel, ids[None, :], 0), axis=1).astype(jnp.int32)
    route_slot = jnp.sum(jnp.where(hit, slot_of, 0), axis=-1).astype(jnp.int32)  # 0 where unowned
    meta = GroupMeta(expert=expert, num_groups=jnp.minimum(jnp.sum(used.astype(jnp.int32)), cap))
    return Slots(meta=meta, route_slot=route_slot, owned=owned)
