"""KV cache pytree, shardings and lane-indexed writes (group D, DESIGN §2.4).

Local layers: per-lane ring of W_ring = window + `runtime.local_ring_slack` slots (slot = pos % W_ring). Global layers:
per-lane contiguous [S_max, D]. Writes use scatter / dynamic_update_slice, never masked read-modify-write loops (prior GLM engine
v4 defect).

Ring slack (SPEC-DECODE §0.4 / §5, DR#27): a spec verify writes K+1 rows at pos..pos+K before attention; with
W_ring = window a later row would overwrite a window slot an earlier row still reads. With slack >= K the readers
(`ring_window_slots`, used by the decode / prefill local attention) GATHER exactly the `window` slots of today's layout
in today's order (slot s of the window holds p_s = p - ((p - s) mod window), read from ring slot p_s mod W_ring), so
attention sees the same keys in the same order and ordinary decode / prefill stay bitwise unchanged
(tests/spec/test_spec_greedy.py::test_ring_slack_bitwise_no_change_nonspec). slack == 0 keeps the direct read (no
gather): spec-off programs are byte-identical to the pre-spec ones (tests/spec/test_spec_hlo_identity.py).

Layout (per layer): bf16 [C, B, W, D] (local) and [C, B, S_max, D] (global), sharded P(CHIP) on the leading dim, so
chip c holds the cache of its own kv head `cfg.kv_head_of_chip(c)` (duplicated over the chips sharing a kv head).
Inside `shard_map` the write/read helpers below see the local block with the chip dim squeezed: [B, W, D] / [B, S, D].

Index conventions of the helpers (all int32, traced):
- `lanes` [b]: DISTINCT state-lane ids of the b program slots; `mask` [b] bool (False => that slot writes nothing).
- `pos` [b]: absolute position of the token being written (decode).
- prefill: `lane` [] (one lane per chunk), `start` [] (position of chunk row 0), `n_valid` [] (rows < n_valid are real).
Out-of-range writes (masked slots, pad rows, positions >= S_max) are dropped by `mode="drop"` scatters, never clamped.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from ergo_tpu.config import CHIP

Array = jax.Array


@dataclasses.dataclass(frozen=True)
class KVCache:
    local_k: tuple[Array, ...]    # num_local  x bf16 [C, B, W, D]     P(CHIP)
    local_v: tuple[Array, ...]
    global_k: tuple[Array, ...]   # num_global x bf16 [C, B, S_max, D] P(CHIP)
    global_v: tuple[Array, ...]


jax.tree_util.register_dataclass(KVCache, data_fields=["local_k", "local_v", "global_k", "global_v"], meta_fields=[])

KV_DTYPE = jnp.bfloat16
KV_SPEC = P(CHIP, None, None, None)


def _layer_counts(cfg) -> tuple[int, int]:
    """(num_local, num_global) over the LOADED layers (cfg.num_layers honours num_layers_override)."""
    m = cfg.model
    n_local = sum(m.is_local(i) for i in range(cfg.num_layers))
    return n_local, cfg.num_layers - n_local


def ring_slots(cfg) -> int:
    """W_ring = local_attention_window + runtime.local_ring_slack (module docstring)."""
    return int(cfg.model.local_attention_window) + int(getattr(cfg.runtime, "local_ring_slack", 0))


def kv_shapes(cfg) -> KVCache:
    """KVCache of jax.ShapeDtypeStruct (global shapes)."""
    m, rt = cfg.model, cfg.runtime
    n_local, n_global = _layer_counts(cfg)
    loc = jax.ShapeDtypeStruct((cfg.chips, rt.batch_lanes, ring_slots(cfg), m.head_dim), KV_DTYPE)
    glo = jax.ShapeDtypeStruct((cfg.chips, rt.batch_lanes, rt.max_seq, m.head_dim), KV_DTYPE)
    return KVCache(local_k=(loc,) * n_local, local_v=(loc,) * n_local,
                   global_k=(glo,) * n_global, global_v=(glo,) * n_global)


def kv_specs(cfg) -> KVCache:
    """KVCache of PartitionSpec: every leaf P(CHIP) on the chip dim."""
    n_local, n_global = _layer_counts(cfg)
    return KVCache(local_k=(KV_SPEC,) * n_local, local_v=(KV_SPEC,) * n_local,
                   global_k=(KV_SPEC,) * n_global, global_v=(KV_SPEC,) * n_global)


def kv_bytes_per_chip(cfg) -> int:
    """Per-chip HBM bytes of the whole cache (== hbm_report kv_local + kv_global)."""
    leaves = jax.tree_util.tree_leaves(kv_shapes(cfg))
    return sum(int(x.size) * x.dtype.itemsize for x in leaves) // cfg.chips


def init_kv(cfg, mesh) -> KVCache:
    """Zeros, sharded P(CHIP), created directly on device (no host-side buffers)."""
    shapes = kv_shapes(cfg)
    shard = jax.tree_util.tree_map(lambda s: NamedSharding(mesh, s), kv_specs(cfg),
                                   is_leaf=lambda x: isinstance(x, P))

    def make():
        return jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)

    return jax.jit(make, out_shardings=shard)()


# ---------------------------------------------------------------------------------------------------------------
# lane-indexed writes (inside shard_map, local blocks [B, W, D] / [B, S, D])

def _row_scatter(cache: Array, lane_idx: Array, row_idx: Array, rows: Array) -> Array:
    """cache[lane_idx[i], row_idx[i]] = rows[i]; out-of-range (lane, row) pairs are dropped."""
    idx = jnp.stack([lane_idx.astype(jnp.int32), row_idx.astype(jnp.int32)], axis=-1)       # [n, 2]
    dnums = jax.lax.ScatterDimensionNumbers(update_window_dims=(1,), inserted_window_dims=(0, 1),
                                            scatter_dims_to_operand_dims=(0, 1))
    return jax.lax.scatter(cache, idx, rows.astype(cache.dtype), dnums,
                           mode=jax.lax.GatherScatterMode.FILL_OR_DROP)


def ring_write_decode(ring, new, lanes, pos, mask):
    """ring [B, W, D]; new [b, D]; writes new[i] at (lanes[i], pos[i] % W) where mask[i]."""
    B, W = ring.shape[0], ring.shape[1]
    slot = jnp.mod(pos.astype(jnp.int32), W)
    lane_idx = jnp.where(mask, lanes.astype(jnp.int32), B)             # B = out of range -> dropped
    return _row_scatter(ring, lane_idx, slot, new)


def global_write_decode(cache, new, lanes, pos, mask):
    """cache [B, S, D]; new [b, D]; writes new[i] at (lanes[i], pos[i]) where mask[i] (pos >= S dropped)."""
    B = cache.shape[0]
    lane_idx = jnp.where(mask, lanes.astype(jnp.int32), B)
    return _row_scatter(cache, lane_idx, pos.astype(jnp.int32), new)


def ring_positions(start, window: int) -> Array:
    """Absolute position held by every ring slot s right BEFORE writing position `start`:
    p_s = start - 1 - ((start - 1 - s) mod W)  (the latest position < start with p % W == s); p_s < 0 => empty."""
    s = jnp.arange(window, dtype=jnp.int32)
    sm1 = jnp.asarray(start, jnp.int32) - 1
    return sm1 - jnp.mod(sm1 - s, window)


def window_slot_index(positions, w_ring: int) -> Array:
    """Ring slot (mod W_ring) of each window position (negative = empty positions map to some slot; masked by the
    caller's visibility rule, as today)."""
    return jnp.mod(jnp.asarray(positions, jnp.int32), w_ring)


def ring_context(ring, lane, start, window: int | None = None):
    """-> (rows [window, D], absolute position per slot int32 [window]; < 0 = empty), in today's slot order.

    W_ring == window (no slack, or window None): the lane's ring as is (the pre-spec program). W_ring > window: the
    `window` positions ring_positions(start, window) gathered from ring slot p mod W_ring (same rows, same order)."""
    W = ring.shape[1]
    lane = jnp.asarray(lane, jnp.int32)
    rows = jax.lax.dynamic_index_in_dim(ring, lane, axis=0, keepdims=False)
    if window is None or W == window:
        return rows, ring_positions(start, W)
    if W < window:
        raise ValueError(f"ring of {W} slots < window {window}")
    rpos = ring_positions(start, window)
    return jnp.take(rows, window_slot_index(rpos, W), axis=0), rpos


def ring_write_prefill(ring, lane, chunk, start, n_valid):
    """Writes rows j in [max(0, n_valid - W), n_valid) to slot (start + j) % W; others dropped."""
    W = ring.shape[1]
    cp = chunk.shape[0]
    j = jnp.arange(cp, dtype=jnp.int32)
    n_valid = jnp.asarray(n_valid, jnp.int32)
    keep = (j < n_valid) & (j >= n_valid - W)                          # <= W rows -> distinct slots
    slot = jnp.where(keep, jnp.mod(jnp.asarray(start, jnp.int32) + j, W), W)   # W = out of range -> dropped
    lane_idx = jnp.full((cp,), jnp.asarray(lane, jnp.int32))
    return _row_scatter(ring, lane_idx, slot, chunk)


def global_write_prefill(cache, lane, chunk, start):
    """cache [B, S, D]; rows of `chunk` [Cp, D] to positions start .. start+Cp-1 of `lane`. Rows past n_valid are
    written too (harmless: overwritten before they become visible); rows at positions >= S are dropped (a
    dynamic_update_slice would clamp the start and corrupt valid rows)."""
    cp = chunk.shape[0]
    p = jnp.asarray(start, jnp.int32) + jnp.arange(cp, dtype=jnp.int32)
    lane_idx = jnp.full((cp,), jnp.asarray(lane, jnp.int32))
    return _row_scatter(cache, lane_idx, p, chunk)


__all__ = ["KVCache", "ring_slots", "window_slot_index", "kv_specs", "kv_shapes", "kv_bytes_per_chip", "init_kv", "ring_write_decode",
           "global_write_decode", "ring_positions", "ring_context", "ring_write_prefill", "global_write_prefill"]
