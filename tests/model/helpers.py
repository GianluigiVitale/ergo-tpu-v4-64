"""Test helpers for group B: TINY configs, a test-only device-weight builder (DESIGN §3.2; stand-in for E's
`load_from_state_dict` until it lands), meshes and shard_map test programs for prefill / decode.

The builder is independent of E's code on purpose (it is written from the DESIGN table); test_layout_agreement checks
that B's specs agree with E's layout.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from ergo_tpu import numerics
from ergo_tpu.cache import kv as kvc
from ergo_tpu.config import CHIP, EXPERT, FEATURE, Config
from ergo_tpu.kernels.mxfp4.format import PackedMxfp4, repack_np
from ergo_tpu.model import forward as fwd
from ergo_tpu.model.layers import all_gather_chip
from ergo_tpu.model.weights import (AttnWeights, BlockNorms, DenseFFN, ErgoWeights, LayerWeights, MoEWeights,
                                    weight_specs)
from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME

BF16_NP = ml_dtypes.bfloat16


def tiny_dict(layers: int = 4) -> dict:
    return dict(TINY, num_hidden_layers=layers)


def tiny_config(cfg_dict: dict, mesh_shape=(8, 4), *, kernels: dict | None = None, **runtime) -> Config:
    rt = dict(TINY_RUNTIME)
    kern = dict(rt.pop("kernels"))
    kern.update({"moe": "xla", "attn_decode": "xla", "attn_prefill": "xla"})
    kern.update(kernels or {})
    rt.update(runtime)
    rt["mesh_shape"] = tuple(mesh_shape)
    if tuple(mesh_shape) == (32, 1):
        rt.setdefault("moe_prefill_route_chunk", None)
    cfg = Config.load(cfg_dict, kernels=kern, **rt)
    cfg.validate(device_count=cfg.chips)
    return cfg


def make_mesh(cfg: Config) -> Mesh:
    devs = np.array(jax.devices()[: cfg.chips]).reshape(cfg.me, cfg.mf)
    return Mesh(devs, (EXPERT, FEATURE))


# ---------------------------------------------------------------------------------------------------------------------
# test-only device weights (DESIGN §3.2)

def _f32(a):
    return np.asarray(a).astype(np.float32)


def _bf(a):
    a = np.asarray(a)
    if a.dtype == np.uint16:
        a = a.view(BF16_NP)
    return a.astype(BF16_NP)


def host_weights(cfg: Config, state: dict) -> ErgoWeights:
    """Global host (numpy) arrays in the device layout; the shared orientation honours shared_expert_layout."""
    m = cfg.model
    H, D, C, G = m.hidden_size, m.head_dim, cfg.chips, cfg.q_per_chip
    Hq, Hkv, V = m.num_attention_heads, m.num_key_value_heads, m.vocab_size
    out_in = cfg.runtime.shared_expert_layout == "out_in"
    layers = []
    for x in range(cfg.num_layers):
        p = f"layers.{x}."
        wqkv = _bf(state[p + "attention.wqkv.weight"])
        blocks = []
        for c in range(C):
            kv = cfg.kv_head_of_chip(c)
            blocks.append(np.concatenate([wqkv[c * G * D:(c + 1) * G * D],
                                          wqkv[Hq * D + kv * D: Hq * D + (kv + 1) * D],
                                          wqkv[Hq * D + Hkv * D + kv * D: Hq * D + Hkv * D + (kv + 1) * D]], 0))
        wo = _bf(state[p + "attention.wo.weight"])
        attn = AttnWeights(wqkv=np.stack(blocks), wo=wo.reshape(H, C, G * D).transpose(1, 0, 2).copy(),
                           q_norm=_f32(state[p + "attention.q_norm.weight"]),
                           k_norm=_f32(state[p + "attention.k_norm.weight"]))
        abc, arc = numerics.residual_coefs(_f32(state[p + "post_attention_residual.scale"]))
        fbc, frc = numerics.residual_coefs(_f32(state[p + "post_ffn_residual.scale"]))
        norms = BlockNorms(_f32(state[p + "attention_norm.weight"]), _f32(state[p + "post_attention_norm.weight"]),
                           _f32(state[p + "ffn_norm.weight"]), _f32(state[p + "post_ffn_norm.weight"]),
                           abc, arc, fbc, frc)
        f = p + "feed_forward."
        if not m.is_moe(x):
            up = _bf(state[f + "up.weight"])
            down = _bf(state[f + "down.weight"])
            Id = up.shape[0]
            ffn = DenseFFN(up=up.reshape(C, Id // C, H),
                           down=down.reshape(H, C, Id // C).transpose(1, 0, 2).copy())
        else:
            su, sd = _bf(state[f + "shared_up_proj"]), _bf(state[f + "shared_down_proj"])
            if out_in:
                su, sd = su.T.copy(), sd.T.copy()
            S = su.shape[1]
            ud, us = repack_np(np.asarray(state[f + "up_proj"]), np.asarray(state[f + "up_proj_scale"]),
                               tk=cfg.tk_up)
            dd, ds = repack_np(np.asarray(state[f + "down_proj"]), np.asarray(state[f + "down_proj_scale"]),
                               tk=cfg.tk_down)
            I = m.moe_intermediate_size
            ffn = MoEWeights(
                gate_kernel=_bf(state[f + "gate_kernel"]), router_bias=_f32(state[f + "router_bias"]),
                up=PackedMxfp4(data=ud, scale=us, k=H, n=I, tk=cfg.tk_up),
                down=PackedMxfp4(data=dd, scale=ds, k=I, n=H, tk=cfg.tk_down),
                expert_norm=_f32(state[f + "expert_output_norm.scale"]),
                shared_up=su.reshape(H, C, S // C).transpose(1, 0, 2).copy(),
                shared_down=sd.reshape(C, S // C, H),
                shared_norm=_f32(state[f + "shared_expert_output_norm.scale"]))
        layers.append(LayerWeights(attn=attn, norms=norms, ffn=ffn))
    cos, sin = numerics.rope_table(cfg.runtime.max_seq, D, m.rope_theta)
    return ErgoWeights(embed=_f32(state["tok_embeddings.weight"]).reshape(C, V // C, H), layers=tuple(layers),
                       final_norm=_f32(state["norm.weight"]),
                       lm_head=_bf(state["output.weight"]).reshape(C, V // C, H), rope_cos=cos, rope_sin=sin)


def build_weights(cfg: Config, mesh: Mesh, state: dict) -> ErgoWeights:
    """Device ErgoWeights on `mesh` (prefers E's load_from_state_dict once it is implemented)."""
    try:
        from ergo_tpu.loader.load import load_from_state_dict
        return load_from_state_dict(cfg, mesh, state)
    except NotImplementedError:
        pass
    hw = host_weights(cfg, state)
    specs = weight_specs(cfg)

    def put(a, s):
        a = np.asarray(a)
        if a.dtype == BF16_NP:
            return jax.device_put(jnp.asarray(a, jnp.bfloat16), NamedSharding(mesh, s))
        return jax.device_put(a, NamedSharding(mesh, s))

    return jax.tree_util.tree_map(put, hw, specs)


# ---------------------------------------------------------------------------------------------------------------------
# test programs (shard_map bodies calling B's forward)

def _api():
    """Programs are cached per attention API object (tests may swap D's API for tests/model/attn_double.py)."""
    from ergo_tpu.model import attention
    return attention.attn_api


def _wspec(cfg):
    return weight_specs(cfg)


@lru_cache(maxsize=None)
def _prefill_prog(cfg: Config, mesh: Mesh, taps: bool, api=None):
    def body(w, kv, ids, lane, start, n_valid):
        h = fwd.embed_prefill(cfg, w, ids)
        tl = [] if taps else None
        kv, h = fwd.decoder_layers_prefill(cfg, w, kv, h, lane, start, n_valid, taps=tl)
        hf = all_gather_chip(h, axis=0)
        logits = fwd.final_logits(cfg, w, hf)
        hs = [all_gather_chip(t, axis=0) for t in tl] if taps else []
        return kv, logits, hs

    kspec = kvc.kv_specs(cfg)
    n_taps = cfg.num_layers if taps else 0
    sm = jax.shard_map(body, mesh=mesh, in_specs=(_wspec(cfg), kspec, P(), P(), P(), P()),
                       out_specs=(kspec, P(None, CHIP), [P()] * n_taps), check_vma=False)
    return jax.jit(sm)


@lru_cache(maxsize=None)
def _decode_prog(cfg: Config, mesh: Mesh, b: int, api=None):
    def body(w, kv, ids, lanes, pos, live):
        h = fwd.embed_decode(cfg, w, ids)
        kv, h = fwd.decoder_layers_decode(cfg, w, kv, h, lanes, pos, live)
        return kv, fwd.final_logits(cfg, w, h), h

    kspec = kvc.kv_specs(cfg)
    sm = jax.shard_map(body, mesh=mesh, in_specs=(_wspec(cfg), kspec, P(), P(), P(), P()),
                       out_specs=(kspec, P(None, CHIP), P()), check_vma=False)
    return jax.jit(sm)


@lru_cache(maxsize=None)
def _prefill_layer_prog(cfg: Config, mesh: Mesh, i: int, api=None):
    """Teacher-forced single layer i: replicated h f32 [Cp, H] -> layer output, replicated."""
    def body(w, kv, h_sh, lane, start, n_valid):
        from ergo_tpu.model.weights import local_view
        w = local_view(w)
        kv_sq, _ = fwd._kv_squeeze(kv)
        slots = fwd._KVSlots(cfg, kv_sq)
        cp = h_sh.shape[0] * cfg.chips
        row_live = jnp.arange(cp, dtype=jnp.int32) < n_valid
        _, h = fwd.prefill_layer(cfg, i, w.layers[i], (w.rope_cos, w.rope_sin), slots.get(i), h_sh, lane, start,
                                 n_valid, row_live)
        return all_gather_chip(h, axis=0)

    kspec = kvc.kv_specs(cfg)
    sm = jax.shard_map(body, mesh=mesh, in_specs=(_wspec(cfg), kspec, P(CHIP), P(), P(), P()), out_specs=P(),
                       check_vma=False)
    return jax.jit(sm)


def run_prefill_layer(cfg, mesh, w, kv, i, h, *, lane=0, start=0, n_valid=None):
    """Layer i of B's prefill on a given residual h [Cp, H] (fresh / given cache) -> np [Cp, H]."""
    h = np.asarray(h, np.float32)
    n_valid = h.shape[0] if n_valid is None else n_valid
    return np.asarray(_prefill_layer_prog(cfg, mesh, i, _api())(w, kv, jnp.asarray(h), jnp.int32(lane), jnp.int32(start),
                                                         jnp.int32(n_valid)))


def run_prefill(cfg, mesh, w, kv, ids, *, lane=0, start=0, n_valid=None, taps=False):
    """ids: list/array of length Cp (padded by the caller). -> (kv, logits np [Cp, V], taps list of np [Cp, H])."""
    ids = jnp.asarray(np.asarray(ids, np.int32))
    n_valid = len(ids) if n_valid is None else n_valid
    kv, logits, hs = _prefill_prog(cfg, mesh, taps, _api())(w, kv, ids, jnp.int32(lane), jnp.int32(start),
                                                    jnp.int32(n_valid))
    return kv, np.asarray(logits), [np.asarray(t) for t in hs]


def run_decode(cfg, mesh, w, kv, ids, lanes, pos, live):
    b = len(ids)
    a = lambda x, dt: jnp.asarray(np.asarray(x, dt))   # noqa: E731
    kv, logits, h = _decode_prog(cfg, mesh, b, _api())(w, kv, a(ids, np.int32), a(lanes, np.int32), a(pos, np.int32),
                                               a(live, bool))
    return kv, np.asarray(logits), np.asarray(h)


def prefill_chunks(cfg, mesh, w, kv, ids, cp, *, lane=0, pad_id=0):
    """Host-side chunking: prompt `ids` in chunks of cp (last padded). -> (kv, logits [len(ids), V])."""
    out = []
    for s in range(0, len(ids), cp):
        chunk = list(ids[s:s + cp])
        nv = len(chunk)
        chunk += [pad_id] * (cp - nv)
        kv, lg, _ = run_prefill(cfg, mesh, w, kv, chunk, lane=lane, start=s, n_valid=nv)
        out.append(lg[:nv])
    return kv, np.concatenate(out, 0)


# ---------------------------------------------------------------------------------------------------------------------
# comparisons

def log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def logprob_stats(ours, ref):
    """|Δ logprob| over the full vocab of every row: (p90, max) and the top-1 agreement (ref near-ties excused)."""
    lo, lr = log_softmax(ours), log_softmax(ref)
    d = np.abs(lo - lr)
    top_o, top_r = lo.argmax(-1), lr.argmax(-1)
    srt = np.sort(lr, -1)
    margin = srt[:, -1] - srt[:, -2]
    top_ok = bool(np.all((top_o == top_r) | (margin < 1e-3)))
    # p90 over the probability mass that matters: entries with ref prob > 1e-4
    sel = lr > np.log(1e-4)
    return float(np.percentile(d[sel], 90)), float(d[sel].max()), top_ok
