"""attend_* dispatch (group D, DESIGN §2.4). Numerics: f32 scores, -inf mask, f32 softmax, bf16 P, f32 P.V
accumulation, bf16 output; window rule 0 <= q_pos - k_pos <= W-1; slots with length 0 return zeros.

All four ops run on local blocks inside shard_map (chip dim squeezed). Local (sliding-window) attention is always XLA;
the two global ops dispatch on `KernelConfig.attn_decode` / `attn_prefill` ("pallas" | "xla"). `cfg` may be the
KernelConfig or a full Config (its `runtime.kernels` is used). RoPE / NoPE is the caller's business (B applies RoPE
to q and k of local layers before calling; global layers pass un-rotated q/k).
"""
from __future__ import annotations

from ergo_tpu.kernels.attention import xla as _xla


def _kcfg(cfg):
    return cfg.runtime.kernels if hasattr(cfg, "runtime") else cfg


def attend_decode_local(q, k_ring, v_ring, lanes, pos, *, window: int, scale: float, cfg=None, lanes_inv=None):
    """q [b, G, D]; ring [B, W, D] already holding the current token -> bf16 [b, G, D]. XLA by default; with
    kernels.attn_decode_local == "pallas" (and W == window) the global flash-decode kernel over the ring prefix.
    `lanes_inv` (static None, or the inverse of `lanes` when they are a permutation of every lane): used by the XLA
    path with kernels.kv_take_fast (audit 2026-12-03 #7). kernels.local_ring_k_lhs (KV1 layout): the XLA path's
    score product takes the ring K as the dot's LHS (xla._attend)."""
    W = k_ring.shape[1]
    kc = _kcfg(cfg) if cfg is not None else None
    if kc is not None and getattr(kc, "attn_decode_local", "xla") == "pallas" and W == window:
        from ergo_tpu.kernels.attention.decode import flash_decode_global
        import jax.numpy as jnp
        lengths = jnp.minimum(pos.astype(jnp.int32) + 1, W)
        return flash_decode_global(q, k_ring, v_ring, lanes, lengths, scale=scale,
                                   bkv=min(int(kc.attn_decode_block_kv), W), interpret=kc.interpret,
                                   vmem_limit_bytes=kc.vmem_limit_bytes)
    kw = _kv_take_kw(kc, lanes_inv)
    if kc is not None and bool(getattr(kc, "local_ring_k_lhs", False)):   # KV1 layout; off: the production call
        kw["k_lhs"] = True
    return _xla.decode_local_xla(q, k_ring, v_ring, lanes, pos, window=window, scale=scale, **kw)


def _kv_take_kw(kc, lanes_inv) -> dict:
    """kernels.kv_take_fast on: {kv_take, lanes_inv} for the XLA decode ops; off: {} (the production call)."""
    if kc is None or not bool(getattr(kc, "kv_take_fast", False)):
        return {}
    return {"kv_take": True, "lanes_inv": lanes_inv}


def attend_decode_global(q, k, v, lanes, lengths, *, scale: float, cfg, lanes_inv=None):
    """q [b, G, D]; k/v [B, S, D]; keys [0, lengths[i]) of lane lanes[i] -> bf16 [b, G, D]. `lanes_inv`: as
    attend_decode_local (XLA path only; the Pallas kernel indexes the lane's blocks through scalar prefetch)."""
    kc = _kcfg(cfg)
    if kc.attn_decode == "pallas":
        from ergo_tpu.kernels.attention.decode import flash_decode_global
        return flash_decode_global(q, k, v, lanes, lengths, scale=scale, bkv=kc.attn_decode_block_kv,
                                   interpret=kc.interpret, vmem_limit_bytes=kc.vmem_limit_bytes)
    return _xla.decode_global_xla(q, k, v, lanes, lengths, scale=scale, **_kv_take_kw(kc, lanes_inv))


def attend_prefill_local(q, k_ctx, v_ctx, q_pos, k_pos, *, window: int, scale: float):
    """q [Cp, G, D]; k_ctx [W + Cp, D] = ring_context rows ++ chunk k; positions explicit -> bf16 [Cp, G, D] (XLA)."""
    return _xla.prefill_local_xla(q, k_ctx, v_ctx, q_pos, k_pos, window=window, scale=scale)


def attend_prefill_global(q, k, v, start, *, scale: float, cfg):
    """q [Cp, G, D]; k/v [S, D] with the chunk already written at start..; keys [0, start + i] -> bf16 [Cp, G, D]."""
    kc = _kcfg(cfg)
    if kc.attn_prefill == "pallas":
        from ergo_tpu.kernels.attention.prefill import flash_prefill_global
        return flash_prefill_global(q, k, v, start, scale=scale, bq=kc.attn_block_q, bkv=kc.attn_prefill_block_kv,
                                    interpret=kc.interpret, vmem_limit_bytes=kc.vmem_limit_bytes)
    return _xla.prefill_global_xla(q, k, v, start, scale=scale)


__all__ = ["attend_decode_local", "attend_decode_global", "attend_prefill_local", "attend_prefill_global"]
