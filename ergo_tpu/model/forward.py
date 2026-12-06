"""Sharded forward entry points, run inside shard_map(check_vma=False) on local blocks (group B, DESIGN §2.5).

`w` may be passed raw (P(CHIP) leaves with their local leading size-1 dim) or already `local_view`ed (local_view is
idempotent). KV leaves may come with the local chip dim ([1, B, W, D]) or squeezed ([B, W, D]); they are returned with
the rank they came in. The layer loop is Python-unrolled (DESIGN §6.4).
"""
from __future__ import annotations

import dataclasses

import jax.numpy as jnp
from jax import lax

from ergo_tpu.model.attention import attention_decode, attention_prefill
from ergo_tpu.model.dense import dense_decode, dense_prefill
from ergo_tpu.model.embed_head import embed_rows, head_logits
from ergo_tpu.model.layers import (BF16, F32, all_gather_chip, chip_index, dot_f32, gated_residual, psum_chip,
                                   psum_scatter_chip, rmsnorm, up)
from ergo_tpu.model.moe import _sigmoid, moe_decode, moe_prefill
from ergo_tpu.model.weights import DenseFFN, local_view


def embed_pert(x, seed: int):
    """+-1 bf16 ulp of |x| (ulp = 2^(e-8), |x| = m 2^e, m in [0.5, 1)); zero stays zero. Sign: a uint32 hash of
    (bits(x), column, seed), so it is the same on every replica / shard layout. Diagnostic only (embed_pert_seed)."""
    import jax
    xf = x.astype(jnp.float32)
    bits = jax.lax.bitcast_convert_type(xf, jnp.uint32)
    col = jnp.arange(xf.shape[-1], dtype=jnp.uint32)
    h = bits ^ (col * jnp.uint32(0x9E3779B1)) ^ jnp.uint32((int(seed) * 0x85EBCA6B) & 0xFFFFFFFF)
    h = (h ^ (h >> 16)) * jnp.uint32(0x7FEB352D)
    h = (h ^ (h >> 15)) * jnp.uint32(0x846CA68B)
    h = h ^ (h >> 16)
    sign = jnp.where((h & jnp.uint32(1)) == 1, 1.0, -1.0).astype(jnp.float32)
    _, e = jnp.frexp(jnp.abs(xf))
    ulp = jnp.ldexp(jnp.ones_like(xf), e - 8)
    return jnp.where(xf == 0, xf, xf + jnp.sign(xf) * ulp * sign)


def _maybe_pert(cfg, x):
    s = getattr(cfg.runtime, "embed_pert_seed", None)
    return x if s is None else embed_pert(x, s)


def embed_decode(cfg, w, ids):
    """ids int32 [b] -> f32 [b, H] (CHIP psum, exact)."""
    return _maybe_pert(cfg, psum_chip(embed_rows(cfg, local_view(w).embed, ids), cfg))


def embed_prefill(cfg, w, ids):
    """ids int32 [Cp] -> f32 [Tc, H] (CHIP psum_scatter on tokens, exact)."""
    return _maybe_pert(cfg, psum_scatter_chip(embed_rows(cfg, local_view(w).embed, ids), axis=0))


# ---------------------------------------------------------------------------------------------------------------------
# kv helpers

def _kv_squeeze(kv):
    had_chip = any(x.ndim == 4 for x in (*kv.local_k, *kv.global_k))
    if not had_chip:
        return kv, False
    sq = lambda t: tuple(x.reshape(x.shape[1:]) for x in t)   # noqa: E731
    return dataclasses.replace(kv, local_k=sq(kv.local_k), local_v=sq(kv.local_v), global_k=sq(kv.global_k),
                               global_v=sq(kv.global_v)), True


def _kv_unsqueeze(kv, had_chip):
    if not had_chip:
        return kv
    ex = lambda t: tuple(x.reshape((1,) + x.shape) for x in t)   # noqa: E731
    return dataclasses.replace(kv, local_k=ex(kv.local_k), local_v=ex(kv.local_v), global_k=ex(kv.global_k),
                               global_v=ex(kv.global_v))


class _KVSlots:
    """Mutable per-layer view of the KVCache tuples during the Python-unrolled layer loop."""

    def __init__(self, cfg, kv):
        self.m = cfg.model
        self.lk, self.lv = list(kv.local_k), list(kv.local_v)
        self.gk, self.gv = list(kv.global_k), list(kv.global_v)

    def get(self, i):
        if self.m.is_local(i):
            j = self.m.local_index(i)
            return self.lk[j], self.lv[j]
        j = self.m.global_index(i)
        return self.gk[j], self.gv[j]

    def set(self, i, kv_layer):
        k, v = kv_layer
        if self.m.is_local(i):
            j = self.m.local_index(i)
            self.lk[j], self.lv[j] = k, v
        else:
            j = self.m.global_index(i)
            self.gk[j], self.gv[j] = k, v

    def build(self, kv):
        return dataclasses.replace(kv, local_k=tuple(self.lk), local_v=tuple(self.lv), global_k=tuple(self.gk),
                                   global_v=tuple(self.gv))


# ---------------------------------------------------------------------------------------------------------------------
# router taps (diagnostic; PLAN B2 / PX2 / S0)

def route_tap(cfg, moe_w, xf):
    """Router selection of the rows of `xf` (bf16 [T, H], replicated on every chip), recomputed with the same math as
    `moe.route` (f32 dot of bf16 operands, sigmoid, + router_bias for selection, top_k ties -> lower index):
    {"idx": int32 [T, K] selected experts, "margin": f32 [T] sel[K-1] - sel[K] (gap between the 8th and 9th
    selection score; +inf when E == K)}. Only traced when a caller passes `route_taps`; production programs never do,
    so their HLO is unchanged (tests/model/test_route_taps.py)."""
    k = cfg.model.num_experts_per_tok
    s = _sigmoid(dot_f32(xf, moe_w.gate_kernel))
    sel = s + moe_w.router_bias.astype(F32)
    e = sel.shape[-1]
    vals, idx = lax.top_k(sel, min(k + 1, e))
    if e > k:
        margin = vals[:, k - 1] - vals[:, k]
    else:
        margin = jnp.full(vals.shape[:1], jnp.inf, F32)
    return {"idx": idx[:, :k].astype(jnp.int32), "margin": margin.astype(F32)}


# ---------------------------------------------------------------------------------------------------------------------
# target hidden-state taps (SPEC-DECODE §2)

def check_tap_layers(cfg, tap_layers) -> tuple[int, ...]:
    """Static tuple of layer ids, strictly increasing inside [0, num_layers); () = no taps (production)."""
    t = tuple(int(x) for x in tap_layers)
    if any(a >= b for a, b in zip(t, t[1:])) or any(not 0 <= x < cfg.num_layers for x in t):
        raise ValueError(f"tap_layers {t} must be strictly increasing inside [0, {cfg.num_layers})")
    return t


def _taps_out(kv, h, taps, tap_layers):
    """(kv, h) when no taps were asked (every existing caller and production), else (kv, h, taps): taps = the bf16
    residual OUTPUT of each layer of `tap_layers` (= entering layer id+1: vLLM's DFlash/DSpark +1 rule), concatenated
    in increasing layer order on the last dim."""
    if not tap_layers:
        return kv, h
    return kv, h, jnp.concatenate(taps, axis=-1)


# ---------------------------------------------------------------------------------------------------------------------
# layer loops

def prefill_layer(cfg, i, lw, rope, kv_layer, h, lane, start, n_valid, row_live, route_taps=None):
    """One decoder layer on the token-sharded residual h f32 [Tc, H] -> (kv_layer, h).
    `route_taps` (optional dict, diagnostic): MoE layers store `route_tap(...)` of their FFN input under key i."""
    m, eps = cfg.model, cfg.model.rms_norm_eps
    nb = lw.norms
    xa = all_gather_chip(rmsnorm(h, nb.attention_norm, eps).astype(BF16), axis=0, tag="P1")  # P1 [Cp, H]
    kv_layer, a_sh = attention_prefill(cfg, i, lw.attn, rope, xa, kv_layer, lane, start, n_valid)
    h = gated_residual(rmsnorm(up(a_sh), nb.post_attention_norm, eps), h, nb.attn_bc, nb.attn_rc)
    xf = all_gather_chip(rmsnorm(h, nb.ffn_norm, eps).astype(BF16), axis=0, tag="P3")        # P3 [Cp, H]
    if isinstance(lw.ffn, DenseFFN) or not m.is_moe(i):
        f_sh = dense_prefill(cfg, lw.ffn, xf)
    else:
        if route_taps is not None:
            route_taps[i] = route_tap(cfg, lw.ffn, xf)
        f_sh = moe_prefill(cfg, lw.ffn, xf, row_live, layer=i)
    h = gated_residual(rmsnorm(up(f_sh), nb.post_ffn_norm, eps), h, nb.ffn_bc, nb.ffn_rc)
    return kv_layer, h


def decode_layer(cfg, i, lw, rope, kv_layer, h, lanes, pos, live, combine, route_taps=None, write=None,
                 lanes_inv=None, qdq_taps=None):
    """One decoder layer on the replicated residual h f32 [b, H] -> (kv_layer, h). `route_taps`: as prefill_layer.
    `write`: cache-write mask (default `live`; see decoder_layers_decode). `lanes_inv`: see decoder_layers_decode.
    `qdq_taps`: see decoder_layers_decode."""
    m, eps = cfg.model, cfg.model.rms_norm_eps
    nb = lw.norms
    xa = rmsnorm(h, nb.attention_norm, eps).astype(BF16)
    kv_layer, a = attention_decode(cfg, i, lw.attn, rope, xa, kv_layer, lanes, pos, live, write, lanes_inv=lanes_inv)
    h = gated_residual(rmsnorm(up(a), nb.post_attention_norm, eps), h, nb.attn_bc, nb.attn_rc)
    xf = rmsnorm(h, nb.ffn_norm, eps).astype(BF16)
    if isinstance(lw.ffn, DenseFFN) or not m.is_moe(i):
        f = dense_decode(cfg, lw.ffn, xf)
    else:
        if route_taps is not None:
            route_taps[i] = route_tap(cfg, lw.ffn, xf)
        probe = None if qdq_taps is None else {"_other": bool(qdq_taps.get("other", True))}
        f = moe_decode(cfg, lw.ffn, xf, live, combine, layer=i, probe=probe)
        if probe is not None:
            probe.pop("_other")
            qdq_taps[i] = dict(probe, f=f)
    h = gated_residual(rmsnorm(up(f), nb.post_ffn_norm, eps), h, nb.ffn_bc, nb.ffn_rc)
    if qdq_taps is not None and i in qdq_taps:
        qdq_taps[i]["h"] = h
    return kv_layer, h


def decoder_layers_prefill(cfg, w, kv, h, lane, start, n_valid, *, taps=None, route_taps=None, tap_layers=()):
    """h f32 [Tc, H] -> (kv, h f32 [Tc, H]), or (kv, h, aux) when `tap_layers` is non-empty.

    `tap_layers` (static tuple, SPEC-DECODE §2; () in production = unchanged program): aux = bf16 [Tc, n*H], the
    token-sharded residual OUTPUT of each listed layer L (= the residual entering layer L+1: vLLM
    get_eagle3_aux_layers_from_config adds 1 to DFlash/DSpark `target_layer_ids`, and its aux state of layer A is the
    residual entering A), concatenated in increasing L.

    `taps` (optional list, test/diagnostic hook): the token-sharded residual after every layer is appended.
    `route_taps` (optional dict, diagnostic; static None in production): {moe layer i: route_tap of its FFN input
    (all Cp rows, replicated)}."""
    w = local_view(w)
    kv_sq, had_chip = _kv_squeeze(kv)
    slots = _KVSlots(cfg, kv_sq)
    rope = (w.rope_cos, w.rope_sin)
    cp = h.shape[0] * cfg.chips
    lane = jnp.asarray(lane, jnp.int32)
    start = jnp.asarray(start, jnp.int32)
    n_valid = jnp.asarray(n_valid, jnp.int32)
    row_live = jnp.arange(cp, dtype=jnp.int32) < n_valid
    tap_layers = check_tap_layers(cfg, tap_layers)
    aux = []
    for i in range(cfg.num_layers):
        kv_l, h = prefill_layer(cfg, i, w.layers[i], rope, slots.get(i), h, lane, start, n_valid, row_live,
                                route_taps=route_taps)
        slots.set(i, kv_l)
        if i in tap_layers:                               # output of layer i (SPEC-DECODE §2)
            aux.append(h.astype(BF16))
        if taps is not None:
            taps.append(h)
    return _taps_out(_kv_unsqueeze(slots.build(kv_sq), had_chip), h, aux, tap_layers)


def decoder_layers_decode(cfg, w, kv, h, lanes, pos, live, *, write=None, taps=None, route_taps=None,
                          tap_layers=(), lanes_inv=None, qdq_taps=None):
    """h f32 [b, H] replicated, lanes int32 [b] distinct -> (kv, h f32 [b, H]), or (kv, h, aux) when `tap_layers` is
    non-empty (aux bf16 [b, n*H], replicated: no collective; as decoder_layers_prefill).

    Dead slots (live False): no cache write, no owned routes, global attention length 0; their h is garbage.
    `write` (bool [b], default `live`): a separate cache-write mask; the static `False` writes nothing. check_replicas
    passes live all True (routing, MoE and attention computed for every lane) and write=False (no cache write: the
    state is returned unchanged, audit B4).
    `route_taps`: as decoder_layers_prefill ({moe layer i: route_tap of the [b, H] FFN input}).
    `lanes_inv` (static None in production; kernels.kv_take_fast, audit 2026-12-03 #7): int32 [B], the inverse of
    `lanes` when b == B and lanes is a permutation of every lane, so the XLA decode attention reads the KV cache in
    place instead of gathering its rows. Only the decode programs that know that (decode[B], check_replicas) pass it.
    `qdq_taps` (static None in production; GATE-ONLY dict, scripts/tpu/mxfp8_probe.py; key "other": also compute the
    qdq side the program does not use): filled with {moe layer i: moe_decode's probe dict + "f" (MoE output) + "h"
    (the layer's residual output)}."""
    w = local_view(w)
    kv_sq, had_chip = _kv_squeeze(kv)
    slots = _KVSlots(cfg, kv_sq)
    rope = (w.rope_cos, w.rope_sin)
    combine = cfg.decode_combine(h.shape[0])
    lanes = jnp.asarray(lanes, jnp.int32)
    pos = jnp.asarray(pos, jnp.int32)
    live = jnp.asarray(live, bool)
    write = live if write is None else (False if write is False else jnp.asarray(write, bool))
    tap_layers = check_tap_layers(cfg, tap_layers)
    aux = []
    for i in range(cfg.num_layers):
        kv_l, h = decode_layer(cfg, i, w.layers[i], rope, slots.get(i), h, lanes, pos, live, combine,
                               route_taps=route_taps, write=write, lanes_inv=lanes_inv, qdq_taps=qdq_taps)
        slots.set(i, kv_l)
        if i in tap_layers:                               # output of layer i (SPEC-DECODE §2)
            aux.append(h.astype(BF16))
        if taps is not None:
            taps.append(h)
    return _taps_out(_kv_unsqueeze(slots.build(kv_sq), had_chip), h, aux, tap_layers)


# ---------------------------------------------------------------------------------------------------------------------
# head

def final_logits(cfg, w, h):
    """h f32 [T, H] -> f32 [T, V/C] (vocab-sharded)."""
    w = local_view(w)
    return head_logits(cfg, w.final_norm, w.lm_head, h)


def gather_row(cfg, h_sh, row):
    """psum_CHIP(where(this chip owns `row`, h_sh[row - c*Tc], 0)) -> f32 [1, H] (exact)."""
    tc = h_sh.shape[0]
    rel = jnp.asarray(row, jnp.int32) - chip_index(cfg.mf) * tc
    own = (rel >= 0) & (rel < tc)
    r = lax.dynamic_index_in_dim(h_sh, jnp.clip(rel, 0, tc - 1), axis=0, keepdims=True).astype(F32)
    return psum_chip(jnp.where(own, r, jnp.zeros_like(r)), cfg)


__all__ = ["embed_decode", "embed_prefill", "decoder_layers_prefill", "decoder_layers_decode", "final_logits",
           "gather_row", "prefill_layer", "decode_layer", "route_tap", "check_tap_layers"]
