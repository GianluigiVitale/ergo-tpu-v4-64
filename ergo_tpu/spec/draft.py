"""Sharded DSpark draft forward (SPEC-DECODE §1-§3, §5), run inside shard_map on local blocks; == spec/draft_ref.py.

Placement (§0.1, model/draft_weights.py): chip c holds the q heads [c G, (c+1) G) (G = Hq_d / C), the rows of kv head
`cfg.draft_kv_head_of_chip(c)`, fc output rows [c H/C, (c+1) H/C), MLP rows / cols [c I/C, (c+1) I/C) and the vocab
rows [c V/C, (c+1) V/C) of markov_w1 / markov_w2 / the target `embed` and `lm_head`. Collectives (b lanes):
  context (decode / verify, taps replicated): 1 CHIP all_gather of the fc output [R, H/C] -> [R, H] (exact)
  context (prefill, taps token-sharded):     n_taps all_gathers of the bf16 taps [Tc, H] -> [Cp, H] + the fc gather
  block: 1 psum (anchor + mask embedding rows + markov_w1[anchor], owner-masked, exact) + 2 psums per layer
         (o_proj and down_proj f32 partials)                  -> 11 for 5 layers (the §3 collective table)
  Markov (spec/markov.py): 1 all_gather per drafted token.

Numerics (`mode`, static):
  "f32"  the G-S0 CPU mode: every activation f32, f32 x f32 dots at HIGHEST (bf16 weights widened exactly); matches the
         fp32 reference to f32 summation-order noise (tests: <= 1e-5 relative).
  "bf16" production: dot_f32 (bf16 operands, f32 accumulation) and a bf16 rounding (`rnd`) at every point where vLLM's
         bf16 model stores a tensor: residual, norm outputs, projections, q/k norm, RoPE output, attention output,
         psum results, SiLU, gate*up. Attention as kernels/attention/xla.py (unnormalized bf16 P, f32 l). RoPE uses
         the target f32 table (vLLM casts cos/sin to bf16 [U]: S3 decides with real acceptance). U logits f32.
Variants (draft_ref.Variant, static): block_causal (None = the draft config's per-layer rule), embed_cast, n_query
(None = block_size rows), rope pairing (None = the config's, neox for Ergo-dspark).

Index convention (§3): anchor `tok` at `pos`; query row j has input tok (j = 0) or mask_token_id, position pos + j;
context keys are the draft cache positions < pos (cache/draft_kv.py read rule); the block's own K/V join the keys
(never written to the cache).
"""
from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ergo_tpu.cache import draft_kv as dkvm
from ergo_tpu.cache.draft_kv import DraftKV
from ergo_tpu.model.draft_weights import draft_local_view
from ergo_tpu.model.embed_head import embed_rows
from ergo_tpu.model.layers import (BF16, F32, all_gather_chip, chip_index, dot_f32, psum_chip, rmsnorm,
                                   rope_interleaved, rope_interleaved_lanes, rope_lane_tables, rope_roll_on, rnd,
                                   up)
from ergo_tpu.spec.draft_ref import VLLM, Variant

MODES = ("bf16", "f32")
NEG_INF = float("-inf")


def variant_of(cfg) -> Variant:
    """The G-S0 variant selected by cfg.spec (§7): block_causal / embed_cast / query_rows."""
    sp = cfg.spec
    return Variant(block_causal=bool(sp.block_causal), embed_cast=sp.embed_cast,
                   n_query=None if sp.query_rows == "block" else int(sp.k))


class _Num:
    """Rounding points and matmuls of one numerics mode (module docstring)."""

    def __init__(self, mode: str):
        if mode not in MODES:
            raise ValueError(f"draft mode {mode!r} not in {MODES}")
        self.f32 = mode == "f32"

    def r(self, x):
        return x.astype(F32) if self.f32 else rnd(x)

    def mm(self, x, w):
        """x [..., in] -> f32 [..., out] for an nn.Linear weight w [out, in]."""
        if self.f32:
            return lax.dot_general(x.astype(F32), w.astype(F32), (((x.ndim - 1,), (1,)), ((), ())),
                                   precision=lax.Precision.HIGHEST, preferred_element_type=F32)
        return dot_f32(x.astype(BF16), w.astype(BF16), "nt")      # x carries bf16 values (exact cast)

    def bmm(self, a, b, dims):
        """Batched dot of [Bt, ...] operands (attention); bf16 operands in bf16 mode."""
        if self.f32:
            return lax.dot_general(a.astype(F32), b.astype(F32), dims, precision=lax.Precision.HIGHEST,
                                   preferred_element_type=F32)
        return lax.dot_general(a.astype(BF16), b.astype(BF16), dims, preferred_element_type=F32)


def _silu(x):
    return x / (1.0 + jnp.exp(-x))


def _rope_style(cfg, var: Variant) -> str:
    return var.rope or ("neox" if cfg.draft.is_neox_style else "interleaved")


def apply_rope(x, positions, rope, style: str, roll: bool = False):
    """x f32 [T, n, D], positions int32 [T] -> f32 [T, n, D]; rope = the target (cos, sin) f32 [S_max, D/2].
    `roll` (runtime.rope_roll): the interleaved style via the lane tables (bitwise; neox is unchanged)."""
    if style == "interleaved" and roll:
        return rope_interleaved_lanes(x, *rope_lane_tables(rope[0], rope[1], positions))
    cos = jnp.take(rope[0], positions, axis=0, mode="clip")
    sin = jnp.take(rope[1], positions, axis=0, mode="clip")
    if style == "interleaved":
        return rope_interleaved(x, cos, sin)
    if style != "neox":
        raise ValueError(f"rope style {style!r}")
    d2 = x.shape[-1] // 2
    a, b = x[..., :d2], x[..., d2:]
    c, s = cos[:, None, :], sin[:, None, :]
    return jnp.concatenate([a * c - b * s, b * c + a * s], axis=-1)


# ---------------------------------------------------------------------------------------------------------------------
# context (§2): taps -> hidden_norm(fc(taps)) -> per-layer K/V of the chip's kv head

def fuse_context(cfg, dw, taps, *, mode: str = "bf16", token_sharded: bool = False):
    """taps bf16 [T, n_taps*H] (replicated rows, or token-sharded [Tc, n_taps*H] when `token_sharded`) ->
    ctx_n f32 [T, H] (or [Cp, H]), replicated. The fc product is accumulated per tap in f32 (same order in both
    paths); its [*, H/C] output block is gathered whole (exact)."""
    nm, dw, d = _Num(mode), draft_local_view(dw), cfg.draft
    ht = cfg.model.hidden_size
    part = None
    for t in range(len(d.target_layer_ids)):
        x = taps[:, t * ht:(t + 1) * ht]
        if token_sharded:
            x = all_gather_chip(x.astype(BF16), axis=0)
        y = nm.mm(x, dw.fc[:, t * ht:(t + 1) * ht])
        part = y if part is None else part + y
    if nm.f32:
        ctx = all_gather_chip(part, axis=1)
    else:
        ctx = up(all_gather_chip(part.astype(BF16), axis=1))
    return nm.r(rmsnorm(ctx, dw.hidden_norm, d.rms_norm_eps))


def context_kv(cfg, dw, ctx_n, positions, rope, *, mode: str = "bf16", var: Variant = VLLM):
    """ctx_n f32 [T, H] at int32 positions [T] -> ((k_0, v_0), ...) per draft layer, f32 [T, D] of this chip's kv head
    (k = RoPE(k_norm(k_proj ctx)), v = v_proj ctx; VD l.777-829)."""
    nm, dw, d = _Num(mode), draft_local_view(dw), cfg.draft
    style = _rope_style(cfg, var)
    roll = rope_roll_on(cfg)
    out = []
    for lw in dw.layers:
        k = nm.r(nm.mm(ctx_n, lw.wk))                                       # [T, D]
        k = nm.r(rmsnorm(k, lw.k_norm, d.rms_norm_eps))
        k = nm.r(apply_rope(k[:, None, :], positions, rope, style, roll))[:, 0, :]
        v = nm.r(nm.mm(ctx_n, lw.wv))
        out.append((k, v))
    return tuple(out)


def write_context(cfg, dkv: DraftKV, kvs, lanes, positions, valid) -> DraftKV:
    """Write per-layer context rows [N, D] at (lanes[i], positions[i]) where valid[i] (positions >= S_max dropped).
    dkv may carry the local chip dim; it is returned with the rank it came in."""
    loc, had = dkvm.local_dkv(dkv)
    ms = cfg.runtime.max_seq
    ks = tuple(dkvm.write_rows(c, k, lanes, positions, valid, ms) for c, (k, _) in zip(loc.k, kvs))
    vs = tuple(dkvm.write_rows(c, v, lanes, positions, valid, ms) for c, (_, v) in zip(loc.v, kvs))
    return dkvm.restore_dkv(DraftKV(k=ks, v=vs), had)


def context_update_decode(cfg, dw, rope, dkv, taps, lanes, positions, valid, *, mode="bf16", var=VLLM):
    """Decode / verify rows (taps replicated bf16 [N, n_taps*H]; lanes/positions/valid [N]) -> dkv."""
    kvs = context_kv(cfg, dw, fuse_context(cfg, dw, taps, mode=mode), jnp.asarray(positions, jnp.int32), rope,
                     mode=mode, var=var)
    return write_context(cfg, dkv, kvs, lanes, positions, valid)


def context_update_prefill(cfg, dw, rope, dkv, taps_sh, lane, start, n_valid, *, mode="bf16", var=VLLM):
    """One prefill chunk (taps token-sharded bf16 [Tc, n_taps*H]) of `lane` at `start` -> dkv. Rows >= n_valid are
    dropped; a ring keeps the last S_d valid rows (as ring_write_prefill)."""
    ctx = fuse_context(cfg, dw, taps_sh, mode=mode, token_sharded=True)
    cp = ctx.shape[0]
    positions = jnp.asarray(start, jnp.int32) + jnp.arange(cp, dtype=jnp.int32)
    kvs = context_kv(cfg, dw, ctx, positions, rope, mode=mode, var=var)
    valid = dkvm.prefill_keep(cp, n_valid, cfg.draft_cache_len)
    lanes = jnp.full((cp,), jnp.asarray(lane, jnp.int32))
    return write_context(cfg, dkv, kvs, lanes, positions, valid)


# ---------------------------------------------------------------------------------------------------------------------
# query block (§3 A)

def embed_block(cfg, dw, embed_local, tok, n: int, *, var: Variant = VLLM):
    """tok int32 [b] -> (x f32 [b, n, H] = [embed(tok), embed(mask) x (n-1)], e0 f32 [b, r] = markov_w1[tok]).
    ONE CHIP psum of the owner-masked rows (exact: one nonzero term per element)."""
    dw, d = draft_local_view(dw), cfg.draft
    b, H = tok.shape[0], d.hidden_size
    tok = jnp.asarray(tok, jnp.int32)
    ids = jnp.stack([tok, jnp.full_like(tok, d.mask_token_id)], axis=1).reshape(-1)          # [2b]
    rows = embed_rows(cfg, embed_local, ids).reshape(b, 2 * H)
    w1 = dw.markov_w1
    v_loc = w1.shape[0]
    rel = tok - chip_index(cfg.mf) * v_loc
    own = (rel >= 0) & (rel < v_loc)
    e0 = jnp.take(w1, jnp.clip(rel, 0, v_loc - 1), axis=0).astype(F32)
    e0 = jnp.where(own[:, None], e0, jnp.zeros_like(e0))
    tot = psum_chip(jnp.concatenate([rows, e0], axis=-1), cfg)
    e_tok, e_mask, e0 = tot[:, :H], tot[:, H:2 * H], tot[:, 2 * H:]
    if var.embed_cast == "bf16":
        e_tok, e_mask = rnd(e_tok), rnd(e_mask)
    elif var.embed_cast != "f32":
        raise ValueError(f"embed_cast {var.embed_cast!r}")
    x = jnp.concatenate([e_tok[:, None, :], jnp.broadcast_to(e_mask[:, None, :], (b, n - 1, H))], axis=1)
    return x, e0


def _attend(nm, q, keys, vals, vis, scale):
    """q f32 [b, n, G, D]; keys/vals [b, m, D]; vis bool [b, n, m] -> f32 [b, n, G, D]."""
    b, n, g, dh = q.shape
    qm = q.reshape(b, n * g, dh)
    s = nm.bmm(qm, keys, (((2,), (2,)), ((0,), (0,)))) * jnp.float32(scale)          # [b, n*G, m]
    v_ = jnp.repeat(vis, g, axis=1)                                                    # row = j*G + g
    s = jnp.where(v_, s, NEG_INF)
    mx = jnp.max(s, axis=-1, keepdims=True)
    mx = jnp.where(jnp.isfinite(mx), mx, 0.0)
    e = jnp.exp(s - mx)
    l_ = jnp.sum(e, axis=-1, keepdims=True)
    o = nm.bmm(e, vals, (((2,), (1,)), ((0,), (0,))))                                 # [b, n*G, D]
    o = o / jnp.where(l_ > 0, l_, 1.0)
    return o.reshape(b, n, g, dh)


def draft_block(cfg, dw, embed_local, lm_head_local, rope, dkv: DraftKV, lanes, tok, pos, *, mode: str = "bf16",
                var: Variant = VLLM):
    """Query block of b lanes -> {"U": f32 [b, n, V/C] local base logits, "hidden": f32 [b, n, H] (final-normed),
    "e0": f32 [b, r] markov_w1[tok], "positions": int32 [b, n]}. lanes int32 [b] (state lanes), tok/pos int32 [b]."""
    nm, dw, d = _Num(mode), draft_local_view(dw), cfg.draft
    loc, _ = dkvm.local_dkv(dkv)
    n = var.n_query or d.block_size
    G, D, eps = cfg.draft_q_per_chip, d.head_dim, d.rms_norm_eps
    style = _rope_style(cfg, var)
    roll = rope_roll_on(cfg)
    lanes = jnp.asarray(lanes, jnp.int32)
    pos = jnp.asarray(pos, jnp.int32)
    b = pos.shape[0]
    x, e0 = embed_block(cfg, dw, embed_local, tok, n, var=var)
    positions = pos[:, None] + jnp.arange(n, dtype=jnp.int32)[None, :]                   # [b, n]
    flat_pos = positions.reshape(-1)
    s_d = loc.k[0].shape[1]
    ctx_pos = dkvm.slot_positions(pos, s_d)                                            # [b, S_d]
    k_pos = jnp.concatenate([ctx_pos, positions], axis=1)                              # [b, S_d + n]
    rel = positions[:, :, None] - k_pos[:, None, :]                                    # [b, n, S_d + n]
    ctx_vis = jnp.broadcast_to((ctx_pos >= 0)[:, None, :], (b, n, s_d))
    tri = jnp.arange(n)[:, None] >= jnp.arange(n)[None, :]
    scale = float(D) ** -0.5
    residual = None
    for i, lw in enumerate(dw.layers):
        residual = x if residual is None else nm.r(x + residual)
        hs = nm.r(rmsnorm(residual, lw.input_norm, eps))                               # [b, n, H]
        q = nm.r(nm.mm(hs, lw.wq)).reshape(b * n, G, D)
        k = nm.r(nm.mm(hs, lw.wk)).reshape(b * n, 1, D)
        v = nm.r(nm.mm(hs, lw.wv)).reshape(b, n, D)
        q = nm.r(apply_rope(nm.r(rmsnorm(q, lw.q_norm, eps)), flat_pos, rope, style, roll)).reshape(b, n, G, D)
        k = nm.r(apply_rope(nm.r(rmsnorm(k, lw.k_norm, eps)), flat_pos, rope, style, roll)).reshape(b, n, D)
        ck = jnp.take(loc.k[i], lanes, axis=0, mode="clip").astype(F32)               # [b, S_d, D]
        cv = jnp.take(loc.v[i], lanes, axis=0, mode="clip").astype(F32)
        causal = d.layer_causal(i) if var.block_causal is None else bool(var.block_causal)
        blk_vis = jnp.broadcast_to(tri if causal else jnp.ones((n, n), bool), (b, n, n))
        vis = jnp.concatenate([ctx_vis, blk_vis], axis=2)
        win = d.layer_window(i)
        if win is not None:
            vis = vis & (rel < win)
        o = nm.r(_attend(nm, q, jnp.concatenate([ck, k], axis=1), jnp.concatenate([cv, v], axis=1), vis, scale))
        a = nm.r(psum_chip(nm.mm(o.reshape(b, n, G * D), lw.wo), cfg))               # o_proj partial -> psum
        residual = nm.r(a + residual)
        hs = nm.r(rmsnorm(residual, lw.post_attn_norm, eps))
        g_ = nm.r(nm.mm(hs, lw.gate))
        u_ = nm.r(nm.mm(hs, lw.up))
        x = nm.r(psum_chip(nm.mm(nm.r(nm.r(_silu(g_)) * u_), lw.down), cfg))         # down partial -> psum
    h = nm.r(rmsnorm(nm.r(x + residual), dw.norm, eps))
    U = nm.mm(h, lm_head_local)
    return {"U": U, "hidden": h, "e0": e0, "positions": positions}


def draft_round(cfg, dw, embed_local, lm_head_local, rope, dkv, lanes, tok, pos, k: int, *, mode: str = "bf16",
                var: Variant = VLLM, temp=None, keys=None):
    """Block + Markov chain: drafts int32 [b, k] (d_1..d_k at pos+1..pos+k) and the block outputs. Greedy chain
    (markov_greedy) unless `temp` f32 [b] and `keys` [b, k, 2] are given (S4: markov_sample, Gumbel-max for T > 0)."""
    from ergo_tpu.spec.markov import markov_greedy, markov_sample
    n = var.n_query or cfg.draft.block_size
    if not 1 <= k <= n:
        raise ValueError(f"k={k} needs 1 <= k <= n_query={n}")
    out = draft_block(cfg, dw, embed_local, lm_head_local, rope, dkv, lanes, tok, pos, mode=mode, var=var)
    if temp is None:
        mk = markov_greedy(cfg, dw, out["U"], out["e0"], k, mode=mode)
    else:
        mk = markov_sample(cfg, dw, out["U"], out["e0"], k, temp, keys, mode=mode)
    return {**out, **mk}


__all__ = ["MODES", "variant_of", "apply_rope", "fuse_context", "context_kv", "write_context",
           "context_update_decode", "context_update_prefill", "embed_block", "draft_block", "draft_round"]

