"""Draft (DSpark) context cache: pytree, shardings and lane-indexed writes (SPEC-DECODE §2, §5, §7).

Per draft layer one K and one V leaf, [C, B, S_d, D] sharded P(CHIP): chip c holds the context K/V of its draft kv
head `cfg.draft_kv_head_of_chip(c)` (duplicated over the chips sharing that kv head, as the target cache).
S_d = `cfg.draft_cache_len`: S_max when every draft layer's window covers S_max (contiguous: slot = position), else a
ring of window + `spec.draft_ring_slack` slots. Both use slot = position mod S_d, so ONE read rule serves both:
the slot s of a lane read at anchor `pos` holds position p_s = pos - 1 - ((pos - 1 - s) mod S_d), the latest
position < pos with that slot (`ring_positions`); keys are visible only when p_s >= 0, so rows written at
positions >= pos (rejected verify rows of an earlier round) are never read (§5 "draft cache").

Writes: flat scatter with FILL_OR_DROP (DR#13); dropped are masked rows and positions >= S_max (never clamped).
Contents are bf16 in production; tests may build an f32 cache (`dtype=`) for the f32 G-S0 mode.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from ergo_tpu.cache.kv import KV_SPEC, _row_scatter, ring_positions
from ergo_tpu.config import Config

Array = jax.Array
DKV_DTYPE = jnp.bfloat16


@dataclasses.dataclass(frozen=True)
class DraftKV:
    k: tuple[Array, ...]          # num draft layers x [C, B, S_d, D] P(CHIP)
    v: tuple[Array, ...]


jax.tree_util.register_dataclass(DraftKV, data_fields=["k", "v"], meta_fields=[])


def draft_kv_shapes(cfg: Config, dtype=DKV_DTYPE) -> DraftKV:
    d = cfg._need_draft()
    s = jax.ShapeDtypeStruct((cfg.chips, cfg.runtime.batch_lanes, cfg.draft_cache_len, d.head_dim), dtype)
    n = d.num_hidden_layers
    return DraftKV(k=(s,) * n, v=(s,) * n)


def draft_kv_specs(cfg: Config) -> DraftKV:
    n = cfg._need_draft().num_hidden_layers
    return DraftKV(k=(KV_SPEC,) * n, v=(KV_SPEC,) * n)


def draft_kv_bytes_per_chip(cfg: Config) -> int:
    """Per-chip bytes (== hbm_report["draft_kv"] for the bf16 cache)."""
    return sum(int(x.size) * x.dtype.itemsize for x in jax.tree_util.tree_leaves(draft_kv_shapes(cfg))) // cfg.chips


def init_draft_kv(cfg: Config, mesh, dtype=DKV_DTYPE) -> DraftKV:
    """Zeros, sharded P(CHIP), created on device."""
    shapes = draft_kv_shapes(cfg, dtype)
    shard = jax.tree_util.tree_map(lambda s: NamedSharding(mesh, s), draft_kv_specs(cfg),
                                   is_leaf=lambda x: isinstance(x, P))
    return jax.jit(lambda: jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), shapes),
                   out_shardings=shard)()


# ---------------------------------------------------------------------------------------------------------------
# inside shard_map: local blocks [B, S_d, D]

def slot_positions(pos, s_d: int) -> Array:
    """pos int32 [b] (anchor positions) -> int32 [b, S_d]: position held by each slot for keys < pos (< 0 = empty)."""
    return jax.vmap(lambda p: ring_positions(p, s_d))(jnp.asarray(pos, jnp.int32))


def write_rows(cache: Array, rows: Array, lanes: Array, positions: Array, valid: Array, max_seq: int) -> Array:
    """cache [B, S_d, D]; rows [N, D] at (lanes[i], positions[i] mod S_d) where valid[i] and positions[i] < max_seq.
    The caller guarantees distinct slots among the kept rows (verify rows: R <= S_d; prefill: `prefill_keep`)."""
    B, S_d = cache.shape[0], cache.shape[1]
    positions = jnp.asarray(positions, jnp.int32)
    keep = jnp.asarray(valid, bool) & (positions < max_seq) & (positions >= 0)
    lane_idx = jnp.where(keep, jnp.asarray(lanes, jnp.int32), B)             # B = out of range -> dropped
    return _row_scatter(cache, lane_idx, jnp.mod(positions, S_d), rows)


def prefill_keep(cp: int, n_valid, s_d: int) -> Array:
    """Rows j of a prefill chunk that are written: j < n_valid and j >= n_valid - S_d (the last S_d valid rows ->
    distinct slots; as cache.kv.ring_write_prefill)."""
    j = jnp.arange(cp, dtype=jnp.int32)
    n_valid = jnp.asarray(n_valid, jnp.int32)
    return (j < n_valid) & (j >= n_valid - s_d)


def local_dkv(dkv: DraftKV) -> tuple[DraftKV, bool]:
    """Squeeze the local chip dim ([1, B, S_d, D] -> [B, S_d, D]); returns (dkv, had_chip)."""
    had = any(x.ndim == 4 for x in (*dkv.k, *dkv.v))
    if not had:
        return dkv, False
    sq = lambda t: tuple(x.reshape(x.shape[1:]) for x in t)       # noqa: E731
    return DraftKV(k=sq(dkv.k), v=sq(dkv.v)), True


def restore_dkv(dkv: DraftKV, had_chip: bool) -> DraftKV:
    if not had_chip:
        return dkv
    ex = lambda t: tuple(x.reshape((1,) + x.shape) for x in t)    # noqa: E731
    return DraftKV(k=ex(dkv.k), v=ex(dkv.v))


__all__ = ["DraftKV", "DKV_DTYPE", "draft_kv_shapes", "draft_kv_specs", "draft_kv_bytes_per_chip", "init_draft_kv",
           "slot_positions", "write_rows", "prefill_keep", "local_dkv", "restore_dkv"]
