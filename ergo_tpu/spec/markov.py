"""Distributed DSpark Markov chain (SPEC-DECODE §3 A, markov_mode "exact") inside shard_map; == draft_ref.markov_chain.

Step k = 0..K-1 (VQ `DSparkMarkovHead`, VS `_sample_markov_chain`): logits_k = U_k + markov_w2 @ e_prev over the
chip's vocab rows [c V/C, (c+1) V/C) (markov_w2, U and the target lm_head share that slicing), e_prev = markov_w1[prev]
(prev = the anchor, then d_k). Greedy: local first-max winner; ONE CHIP all_gather per step of the per-chip
[score, global id, local logsumexp, markov_w1[local winner] (r)] -> every chip picks the same winner: max score, ties
to the lowest chip = the lowest vocab id (== np.argmax / torch.argmax first max over the full vocab). The winner's
markov_w1 row travels in the gather, so no second collective. The gathered local lse give a replicated
log Q_{k+1}(d_{k+1}) (= score - lse at T = 1) for the stochastic path (S4); the local logits_k are kept ([b, K, V/C]).
Stochastic draws (Gumbel-max with a chip-folded key, §6): `markov_sample` (S4, `spec.sampling`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ergo_tpu.config import CHIP
from ergo_tpu.model.draft_weights import draft_local_view
from ergo_tpu.model.layers import F32, chip_index


def markov_greedy(cfg, dw, U_local, e0, k: int, *, mode: str = "bf16"):
    """U_local f32 [b, n >= k, V/C], e0 f32 [b, r] (markov_w1[anchor], from draft.embed_block) ->
    {"drafts": int32 [b, k], "logits": f32 [b, k, V/C] (local), "lse": f32 [b, k], "logq": f32 [b, k]}."""
    from ergo_tpu.spec.draft import _Num
    if cfg.model.vocab_size >= 2 ** 24:
        raise ValueError("vocab ids travel as f32 in the Markov gather: need V < 2^24")
    nm, dw = _Num(mode), draft_local_view(dw)
    w1, w2 = dw.markov_w1, dw.markov_w2
    v_loc = w2.shape[0]
    base = chip_index(cfg.mf) * v_loc
    e = e0
    drafts, logits, lses, logqs = [], [], [], []
    for s in range(k):
        lg = U_local[:, s, :].astype(F32) + nm.r(nm.mm(e, w2))                       # [b, V/C]
        li = jnp.argmax(lg, axis=-1).astype(jnp.int32)                               # first max (local)
        sc = jnp.max(lg, axis=-1)
        lse_l = jax.nn.logsumexp(lg, axis=-1)
        row = jnp.take(w1, li, axis=0).astype(F32)                                    # [b, r] bf16 values
        pay = jnp.concatenate([sc[:, None], (base + li).astype(F32)[:, None], lse_l[:, None], row], axis=-1)
        g = lax.all_gather(pay, CHIP, axis=0, tiled=False)                            # [C, b, 3 + r], chip order
        win = jnp.argmax(g[:, :, 0], axis=0)                                          # first max = lowest chip
        sel = jnp.take_along_axis(g, win[None, :, None], axis=0)[0]                   # [b, 3 + r]
        lse = jax.nn.logsumexp(g[:, :, 2], axis=0)
        d = sel[:, 1].astype(jnp.int32)                                               # ids < 2^24: exact in f32
        drafts.append(d)
        logits.append(lg)
        lses.append(lse)
        logqs.append(sel[:, 0] - lse)
        e = sel[:, 3:]
    return {"drafts": jnp.stack(drafts, axis=1), "logits": jnp.stack(logits, axis=1), "lse": jnp.stack(lses, axis=1),
            "logq": jnp.stack(logqs, axis=1)}


def markov_sample(cfg, dw, U_local, e0, k: int, temp, keys, *, mode: str = "bf16", chip_fold: bool = True):
    """S4 chain (`spec.sampling`): a lane with temperature T > 0 draws d_{k+1} ~ Q_{k+1} = softmax(logits_k / T) over
    the full vocab (temperature only, as the vLLM recipe; no top_p / masks on the draft) by distributed Gumbel-max:
    local noise gumbel(fold_in(keys[:, k], chip)) (spec/verify.gumbel_local), local winner, ONE CHIP all_gather per step
    of [score, id, local lse of z, z at the local winner, markov_w1[local winner]]; the max score wins (ties to the
    lowest chip). Lanes with T = 0 keep markov_greedy's first max of the raw logits (same drafts as the greedy
    program). temp f32 [b]; keys [b, k, 2] (spec_keys purpose DRAFT).
    -> markov_greedy's dict + "qz" f32 [b, k, V/C] (local z = logits / T, T := 1 for greedy lanes), "qlse" [b, k]
    (global logsumexp of z); "logq" = log Q_{k+1}(d_{k+1}) = z(d) - qlse."""
    from ergo_tpu.spec.draft import _Num
    from ergo_tpu.spec.verify import gumbel_local
    if cfg.model.vocab_size >= 2 ** 24:
        raise ValueError("vocab ids travel as f32 in the Markov gather: need V < 2^24")
    nm, dw = _Num(mode), draft_local_view(dw)
    w1, w2 = dw.markov_w1, dw.markov_w2
    v_loc = w2.shape[0]
    base = chip_index(cfg.mf) * v_loc
    samp = jnp.asarray(temp) > 0
    t = jnp.where(samp, jnp.asarray(temp, F32), jnp.float32(1.0))
    e = e0
    drafts, logits, zs, lses, logqs = [], [], [], [], []
    for s in range(k):
        lg = U_local[:, s, :].astype(F32) + nm.r(nm.mm(e, w2))                       # [b, V/C]
        z = lg / t[:, None]
        score = jnp.where(samp[:, None], z + gumbel_local(keys[:, s], v_loc, chip_fold=chip_fold), lg)
        li = jnp.argmax(score, axis=-1).astype(jnp.int32)                            # first max (local)
        sc = jnp.take_along_axis(score, li[:, None], axis=-1)[:, 0]
        zw = jnp.take_along_axis(z, li[:, None], axis=-1)[:, 0]
        lse_l = jax.nn.logsumexp(z, axis=-1)
        row = jnp.take(w1, li, axis=0).astype(F32)                                    # [b, r] bf16 values
        pay = jnp.concatenate([sc[:, None], (base + li).astype(F32)[:, None], lse_l[:, None], zw[:, None], row],
                              axis=-1)
        g = lax.all_gather(pay, CHIP, axis=0, tiled=False)                            # [C, b, 4 + r], chip order
        win = jnp.argmax(g[:, :, 0], axis=0)                                          # first max = lowest chip
        sel = jnp.take_along_axis(g, win[None, :, None], axis=0)[0]                   # [b, 4 + r]
        lse = jax.nn.logsumexp(g[:, :, 2], axis=0)
        drafts.append(sel[:, 1].astype(jnp.int32))                                    # ids < 2^24: exact in f32
        logits.append(lg)
        zs.append(z)
        lses.append(lse)
        logqs.append(sel[:, 3] - lse)
        e = sel[:, 4:]
    return {"drafts": jnp.stack(drafts, axis=1), "logits": jnp.stack(logits, axis=1), "qz": jnp.stack(zs, axis=1),
            "qlse": jnp.stack(lses, axis=1), "lse": jnp.stack(lses, axis=1), "logq": jnp.stack(logqs, axis=1)}


__all__ = ["markov_greedy", "markov_sample"]
