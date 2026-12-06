"""Embedding lookup (vocab-sharded, owner-masked) and the final norm + head logits (group B, DESIGN §2.5)."""
from __future__ import annotations

import jax.numpy as jnp

from ergo_tpu.model.layers import BF16, F32, chip_index, dot_f32, rmsnorm


def embed_rows(cfg, embed_local, ids):
    """where(owner, embed_local[ids - c*V/C], 0) -> f32 [T, H] (partial; reduced by the caller)."""
    v_loc = embed_local.shape[0]
    rel = ids.astype(jnp.int32) - chip_index(cfg.mf) * v_loc
    own = (rel >= 0) & (rel < v_loc)
    rows = jnp.take(embed_local, jnp.clip(rel, 0, v_loc - 1), axis=0, mode="clip").astype(F32)
    return jnp.where(own[:, None], rows, jnp.zeros_like(rows))


def head_logits(cfg, final_norm, lm_head_local, h):
    """xo = bf16(rms(h) * final_norm); dot_f32(xo, lm_head_local^T) -> f32 [T, V/C]."""
    xo = rmsnorm(h, final_norm, cfg.model.rms_norm_eps).astype(BF16)
    return dot_f32(xo, lm_head_local, "nt")


__all__ = ["embed_rows", "head_logits"]
