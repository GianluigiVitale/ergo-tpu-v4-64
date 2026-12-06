"""fp32 NumPy reference of the DSpark draft forward (SPEC-DECODE §1-§3, §8 G-S0), as vLLM implements it.

Source: vLLM main @ f8269cf4 (fetched 2026-12-03; s1 keys VD = models/qwen3_dflash.py, VQ = models/qwen3_dspark.py,
VS = spec_decode/dspark/speculator.py, VF = spec_decode/dflash/speculator.py). Every step below is cited; facts are
[VERIFIED] in docs/reference/DSPARK-FACTS.md §5 unless marked. All math in float32 (weights are the BF16 checkpoint values
widened to f32); no bf16 storage rounding (vLLM rounds activations to bf16 between ops: compare at bf16 tolerance).

Index convention (SPEC-DECODE §3): the anchor `tok` (sampled, not yet in the target KV) sits at `pos`; the draft
context covers positions [0, pos); query row j (j = 0..n-1) has input x_0 = tok, x_j = mask_token_id, position pos+j
(VF l.894-929: query_pos = last_valid_pos + 1 + off, input = bonus at off 0 else the mask id); row j's hidden state
predicts the token at pos+j+1 (anchor-first `sample_from_anchor`, VS l.3-20, VF l.932-940), so Markov step k uses
U_k = LM head of row k and draws d_{k+1}.

1. Context (VD `combine_hidden_states` l.981-1002, `precompute_and_store_context_kv` l.777-829):
   ctx = fc(taps) with taps = concat over target_layer_ids of bf16(residual OUTPUT of layer L = entering layer
   L+1: vLLM adds 1 to DFlash/DSpark ids, SPEC-DECODE §2), [T, n_taps*H];
   ctx_n = RMSNorm(ctx, hidden_norm) (l.684-692); per draft layer i: K = RoPE(k_norm_i(k_proj_i(ctx_n)), position)
   (k_norm BEFORE RoPE, l.800-803), V = v_proj_i(ctx_n) (no norm). The context never enters a decoder layer.
2. Block (VD model `forward` l.831-850, decoder layer l.399-418, attention l.303-330): x = embed(ids) (target table);
   per layer: fused add + input_layernorm, q/k/v projections, per-head q_norm / k_norm, RoPE at the row positions,
   attention over [context K/V ++ block K/V] with scale D^-0.5 (l.236), GQA head h -> kv head h // (Hq/Hkv), o_proj;
   fused add + post_attention_layernorm; SiLU-gated MLP down(silu(gate x) * up x); final `norm(x + residual)`.
3. Base logits U = h @ output^T (target LM head, `logit_scale` 1.0, VQ l.254-262).
4. Markov chain (VQ `DSparkMarkovHead` l.47-94, VS `_sample_markov_chain` l.287-343): prev = anchor; for k:
   logits_k = U_k + markov_w2 @ markov_w1[prev]; d_{k+1} = sample(logits_k) (greedy: argmax, first max index as
   torch.argmax); prev = d_{k+1}.
5. Confidence head (VQ l.165-190, 314-319): c_k = sigmoid(w . [h_k ; markov_w1[prev_k]] + b) in fp32. Reference
   only; the engine does not load it (§0.7).

RMSNorm = vLLM `RMSNorm.forward_native`: x * rsqrt(mean(x^2) + eps) * w (eps = rms_norm_eps 1e-12).

Variants where s1 is ambiguous or engines differ (the G-S0 options, §8; `Variant` fields):
  * `block_causal`: None = vLLM rule (`_dflash_layer_causal` VD l.88-100: causal iff the layer is sliding -> causal
    for Ergo-dspark; SGLang agrees); False = bidirectional block (DSpark paper / VQ docstring "non-causal query-block
    forward" l.6); True = causal. Under causal, row j sees context + block rows 0..j.
  * `embed_cast`: "bf16" = target f32 row rounded to bf16 (vLLM runs the aliased embedding in the model dtype
    [INFERRED], s1 §5.3 / §12.2); "f32" = the f32 row as is.
  * `n_query`: None = cfg.block_size rows (SPEC-DECODE §3 A: [tok, M x7]); K = vLLM's num_speculative_tokens rows
    (VS l.10-15). Identical first K rows under causal attention only.
  * `rope`: None = cfg.is_neox_style (vLLM default True = rotate-half, VD l.366); "interleaved" = the target's
    pairing (a mismatch is silent: acceptance collapses, VD l.170-175 comment).
  Sliding window (VD l.139-189; s1 §5.8): key k is visible to query q iff pos_q - pos_k < window (window counts the
  current token), applied to context and block keys.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Callable, Literal

import ml_dtypes
import numpy as np

from ergo_tpu.config import DraftModelConfig
from ergo_tpu.numerics import rope_table

F32 = np.float32
BF16 = ml_dtypes.bfloat16


@dataclasses.dataclass(frozen=True)
class Variant:
    block_causal: bool | None = None
    embed_cast: Literal["bf16", "f32"] = "bf16"
    n_query: int | None = None
    rope: Literal["neox", "interleaved"] | None = None


VLLM = Variant()                                    # what vLLM runs for Ergo-dspark (causal, bf16 embeddings, 8 rows)


# ------------------------------------------------------------------------------------------------ primitives
def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, F32)
    var = np.mean(x * x, axis=-1, keepdims=True, dtype=F32)
    return (x / np.sqrt(var + F32(eps))).astype(F32) * np.asarray(w, F32)


def silu(x: np.ndarray) -> np.ndarray:
    return (x / (F32(1) + np.exp(-x))).astype(F32)


def rope(x: np.ndarray, positions: np.ndarray, cos: np.ndarray, sin: np.ndarray, style: str) -> np.ndarray:
    """x [..., T, heads, D]; cos/sin [S, D/2] per-frequency tables (numerics.rope_table, = the target's table)."""
    c = cos[np.asarray(positions)][..., :, None, :]
    s = sin[np.asarray(positions)][..., :, None, :]
    d2 = x.shape[-1] // 2
    if style == "neox":
        a, b = x[..., :d2], x[..., d2:]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype(F32)
    if style == "interleaved":
        a, b = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x, dtype=F32)
        out[..., 0::2] = a * c - b * s
        out[..., 1::2] = b * c + a * s
        return out
    raise ValueError(f"rope style {style!r}")


def rope_tables(cfg: DraftModelConfig, max_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """The draft uses the target's per-frequency table (same D and theta, SPEC-DECODE §1 RoPE row)."""
    return rope_table(max_pos, cfg.head_dim, cfg.rope_theta)


# ------------------------------------------------------------------------------------------------ parameters
def load_draft(path: str | Path) -> tuple[DraftModelConfig, dict[str, np.ndarray]]:
    """(config, {checkpoint name: f32 array}) from a draft directory (config.json + model.safetensors)."""
    from ergo_tpu.loader.safetensors_index import read_single
    from ergo_tpu.loader.source import IndexedTensorSource, LocalFileSource
    d = Path(path)
    cfg = DraftModelConfig.from_hf(json.loads((d / "config.json").read_text(encoding="utf-8")))
    src = LocalFileSource(d)
    try:
        ts = IndexedTensorSource(src, read_single(src, "model.safetensors"))
        params = {n: np.asarray(ts.get(n), F32) for n in ts.names()}
    finally:
        src.close()
    return cfg, params


def _w(p: dict, name: str) -> np.ndarray:
    return np.asarray(p[name], F32)


def _variant_causal(cfg: DraftModelConfig, var: Variant, i: int) -> bool:
    return cfg.layer_causal(i) if var.block_causal is None else bool(var.block_causal)


def _rope_style(cfg: DraftModelConfig, var: Variant) -> str:
    return var.rope or ("neox" if cfg.is_neox_style else "interleaved")


# ------------------------------------------------------------------------------------------------ context
def fuse_context(p: dict, cfg: DraftModelConfig, taps: np.ndarray) -> np.ndarray:
    """taps [T, n_taps*H] (bf16 values of the target residual) -> ctx_n [T, H] = hidden_norm(fc(taps))."""
    ctx = np.asarray(taps, F32) @ _w(p, "fc.weight").T
    return rms_norm(ctx, _w(p, "hidden_norm.weight"), cfg.rms_norm_eps)


def context_kv(p: dict, cfg: DraftModelConfig, ctx_n: np.ndarray, positions: np.ndarray, var: Variant = VLLM,
               tables: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """ctx_n [T, H] at absolute `positions` -> (K, V) [L, T, Hkv, D] (K: k_norm then RoPE; V: plain)."""
    T, D, hkv = ctx_n.shape[0], cfg.head_dim, cfg.num_key_value_heads
    positions = np.asarray(positions)
    cos, sin = tables or rope_tables(cfg, int(positions.max(initial=0)) + 1)
    ks, vs = [], []
    for i in range(cfg.num_hidden_layers):
        pre = f"layers.{i}.self_attn."
        k = (ctx_n @ _w(p, pre + "k_proj.weight").T).reshape(T, hkv, D)
        k = rope(rms_norm(k, _w(p, pre + "k_norm.weight"), cfg.rms_norm_eps), positions, cos, sin,
                 _rope_style(cfg, var))
        ks.append(k)
        vs.append((ctx_n @ _w(p, pre + "v_proj.weight").T).reshape(T, hkv, D))
    return np.stack(ks).astype(F32), np.stack(vs).astype(F32)


# ------------------------------------------------------------------------------------------------ block
def _attend(q, k, v, q_pos, k_pos, allowed, n_rep):
    """q [n, Hq, D], k/v [m, Hkv, D], allowed [n, m] bool -> [n, Hq*D]."""
    D = q.shape[-1]
    kk = np.repeat(k, n_rep, axis=1)                               # [m, Hq, D]
    vv = np.repeat(v, n_rep, axis=1)
    s = np.einsum("nhd,mhd->hnm", q, kk).astype(F32) * F32(D ** -0.5)
    s = np.where(allowed[None], s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s).astype(F32)
    a = (e / e.sum(axis=-1, keepdims=True)).astype(F32)
    o = np.einsum("hnm,mhd->nhd", a, vv).astype(F32)
    return o.reshape(q.shape[0], -1)


def block_hidden(p: dict, cfg: DraftModelConfig, embeds: np.ndarray, positions: np.ndarray,
                 ctx_k: np.ndarray, ctx_v: np.ndarray, ctx_pos: np.ndarray, var: Variant = VLLM,
                 tables: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Query block -> final-normed hidden [n, H]. `ctx_k/ctx_v` [L, T, Hkv, D] at `ctx_pos` [T] (keys < the anchor
    position); the block's own K/V join the keys (vLLM writes them at the query slots before attention)."""
    n, H, D = embeds.shape[0], cfg.hidden_size, cfg.head_dim
    hq, hkv, eps = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.rms_norm_eps
    positions, ctx_pos = np.asarray(positions), np.asarray(ctx_pos)
    cos, sin = tables or rope_tables(cfg, int(max(positions.max(initial=0), ctx_pos.max(initial=0))) + 1)
    style = _rope_style(cfg, var)
    k_pos = np.concatenate([ctx_pos, positions])
    x, residual = np.asarray(embeds, F32), None
    for i in range(cfg.num_hidden_layers):
        pre = f"layers.{i}."
        if residual is None:
            residual = x
        else:
            residual = (x + residual).astype(F32)
        hs = rms_norm(residual, _w(p, pre + "input_layernorm.weight"), eps)
        a = pre + "self_attn."
        q = (hs @ _w(p, a + "q_proj.weight").T).reshape(n, hq, D)
        k = (hs @ _w(p, a + "k_proj.weight").T).reshape(n, hkv, D)
        v = (hs @ _w(p, a + "v_proj.weight").T).reshape(n, hkv, D)
        q = rope(rms_norm(q, _w(p, a + "q_norm.weight"), eps), positions, cos, sin, style)
        k = rope(rms_norm(k, _w(p, a + "k_norm.weight"), eps), positions, cos, sin, style)
        keys = np.concatenate([ctx_k[i], k], axis=0)
        vals = np.concatenate([ctx_v[i], v], axis=0)
        allowed = np.ones((n, keys.shape[0]), bool)
        if _variant_causal(cfg, var, i):
            allowed[:, ctx_pos.shape[0]:] = np.tril(np.ones((n, n), bool))
        win = cfg.layer_window(i)
        if win is not None:
            allowed &= (positions[:, None] - k_pos[None, :]) < win
        o = _attend(q, keys, vals, positions, k_pos, allowed, hq // hkv) @ _w(p, a + "o_proj.weight").T
        residual = (o + residual).astype(F32)
        hs = rms_norm(residual, _w(p, pre + "post_attention_layernorm.weight"), eps)
        m = pre + "mlp."
        x = (silu(hs @ _w(p, m + "gate_proj.weight").T) * (hs @ _w(p, m + "up_proj.weight").T)) \
            @ _w(p, m + "down_proj.weight").T
        x = x.astype(F32)
    return rms_norm(x + residual, _w(p, "norm.weight"), eps)


def embed_rows(embed_table: np.ndarray, ids: np.ndarray, var: Variant = VLLM) -> np.ndarray:
    rows = np.asarray(embed_table)[np.asarray(ids)].astype(F32)
    if var.embed_cast == "bf16":
        return rows.astype(BF16).astype(F32)
    if var.embed_cast == "f32":
        return rows
    raise ValueError(f"embed_cast {var.embed_cast!r}")


# ------------------------------------------------------------------------------------------------ heads
def markov_chain(p: dict, U: np.ndarray, anchor: int, k: int,
                 sample: Callable[[int, np.ndarray], int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """U [>=k, V] base logits -> (drafts [k] int, logits [k, V], markov embeddings e_k [k, r]); `sample(step,
    logits)` defaults to greedy argmax (first max index)."""
    w1, w2 = _w(p, "markov_head.markov_w1.weight"), _w(p, "markov_head.markov_w2.weight")
    prev, ds, ls, es = int(anchor), [], [], []
    for step in range(k):
        e = w1[prev]
        logits = (np.asarray(U[step], F32) + w2 @ e).astype(F32)
        d = int(np.argmax(logits)) if sample is None else int(sample(step, logits))
        ds.append(d)
        ls.append(logits)
        es.append(e)
        prev = d
    return np.asarray(ds, np.int64), np.stack(ls), np.stack(es)


def confidence(p: dict, h: np.ndarray, markov_embeds: np.ndarray) -> np.ndarray:
    x = np.concatenate([np.asarray(h, F32), np.asarray(markov_embeds, F32)], axis=-1)
    z = x @ _w(p, "confidence_head.proj.weight").T + _w(p, "confidence_head.proj.bias")
    return (F32(1) / (F32(1) + np.exp(-z[..., 0]))).astype(F32)


# ------------------------------------------------------------------------------------------------ one round
def draft_round(p: dict, cfg: DraftModelConfig, *, embed_table: np.ndarray, lm_head: np.ndarray, anchor: int,
                pos: int, k: int, ctx_k: np.ndarray, ctx_v: np.ndarray, ctx_pos: np.ndarray, var: Variant = VLLM,
                sample: Callable[[int, np.ndarray], int] | None = None) -> dict:
    """One draft round at anchor position `pos` (context = draft K/V of positions `ctx_pos` < pos). Returns
    {drafts [k], logits [k, V], U [n, V], hidden [n, H], positions [n], ids [n]}."""
    n = var.n_query or cfg.block_size
    if not 1 <= k <= n:
        raise ValueError(f"k={k} needs 1 <= k <= n_query={n}")
    ctx_pos = np.asarray(ctx_pos)
    if ctx_pos.size and int(ctx_pos.max()) >= pos:
        raise ValueError("draft context must be strictly before the anchor position")
    ids = np.full((n,), cfg.mask_token_id, np.int64)
    ids[0] = anchor
    positions = pos + np.arange(n)
    h = block_hidden(p, cfg, embed_rows(embed_table, ids, var), positions, ctx_k, ctx_v, ctx_pos, var)
    U = (h @ np.asarray(lm_head, F32).T).astype(F32)
    drafts, logits, _ = markov_chain(p, U, anchor, k, sample)
    return {"drafts": drafts, "logits": logits, "U": U, "hidden": h, "positions": positions, "ids": ids}


def context_from_taps(p: dict, cfg: DraftModelConfig, taps: np.ndarray, positions: np.ndarray,
                      var: Variant = VLLM) -> tuple[np.ndarray, np.ndarray]:
    """taps [T, n_taps*H] at `positions` -> draft context (K, V) [L, T, Hkv, D]."""
    return context_kv(p, cfg, fuse_context(p, cfg, taps), positions, var)


__all__ = ["Variant", "VLLM", "rms_norm", "rope", "rope_tables", "load_draft", "fuse_context", "context_kv",
           "context_from_taps", "block_hidden", "embed_rows", "markov_chain", "confidence", "draft_round"]
