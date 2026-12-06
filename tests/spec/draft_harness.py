"""Test harness of the sharded draft (spec/draft.py) on fake CPU meshes: device inputs, shard_map programs, and the
fp32 reference (spec/draft_ref.py) evaluated on the same inputs. Used by tests/spec/test_draft_sharded.py."""
from __future__ import annotations

import dataclasses
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from ergo_tpu import numerics
from ergo_tpu.cache import draft_kv as dkvm
from ergo_tpu.config import CHIP
from ergo_tpu.loader import draft as LD
from ergo_tpu.model import draft_weights as DW
from ergo_tpu.spec import draft as SD
from ergo_tpu.spec import draft_ref as R
from tests.loader.conftest import make_mesh
from tests.spec.conftest import spec_config

BF = R.BF16


@dataclasses.dataclass
class Setup:
    cfg: object
    mesh: object
    dw: object                 # DraftWeights on the mesh
    p: dict                    # reference params (f32)
    rcfg: object               # DraftModelConfig of the reference
    embed: np.ndarray          # f32 [V, H] (target tok_embeddings)
    lm: np.ndarray             # bf16 values as f32 [V, H] (target output)
    embed_d: object
    lm_d: object
    rope_d: tuple


def make_setup(tiny_draft_dir, state, mesh_shape=(8, 4), *, draft=None, spec=None, seed=5, **runtime) -> Setup:
    cfg = spec_config(mesh_shape, draft=draft, spec=spec, **runtime)
    cfg.validate(device_count=32)
    mesh = make_mesh(mesh_shape)
    dw = LD.draft_from_state_dict(cfg, mesh, state)
    rcfg, p = R.load_draft(tiny_draft_dir)
    if draft is not None:                                          # same weights, other geometry knobs (window)
        rcfg = cfg.draft
    rng = np.random.default_rng(seed)
    V, H, C = cfg.model.vocab_size, cfg.model.hidden_size, cfg.chips
    embed = rng.standard_normal((V, H)).astype(np.float32)
    lm = (rng.standard_normal((V, H)) * 1.5 / np.sqrt(H)).astype(BF).astype(np.float32)
    shard = NamedSharding(mesh, P(CHIP))
    embed_d = jax.device_put(embed.reshape(C, V // C, H), shard)
    lm_d = jax.device_put(jnp.asarray(lm.reshape(C, V // C, H), jnp.bfloat16), shard)
    cos, sin = numerics.rope_table(cfg.runtime.max_seq, cfg.model.head_dim, cfg.model.rope_theta)
    rep = NamedSharding(mesh, P())
    rope_d = (jax.device_put(cos, rep), jax.device_put(sin, rep))
    return Setup(cfg, mesh, dw, p, rcfg, embed, lm, embed_d, lm_d, rope_d)


def rand_taps(cfg, n, seed):
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((n, len(cfg.draft.target_layer_ids) * cfg.model.hidden_size)).astype(np.float32)
    return t.astype(BF)                                            # the taps are bf16 values (§2)


# ------------------------------------------------------------------------------------------------ programs
def _dspec(cfg):
    return DW.draft_weight_specs(cfg)


@lru_cache(maxsize=None)
def ctx_decode_prog(cfg, mesh, mode, var):
    def body(dw, dkv, taps, lanes, positions, valid, cos, sin):
        return SD.context_update_decode(cfg, dw, (cos, sin), dkv, taps, lanes, positions, valid, mode=mode, var=var)
    ks = dkvm.draft_kv_specs(cfg)
    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(_dspec(cfg), ks, P(), P(), P(), P(), P(), P()),
                                 out_specs=ks, check_vma=False))


@lru_cache(maxsize=None)
def ctx_prefill_prog(cfg, mesh, mode, var):
    def body(dw, dkv, taps_sh, lane, start, n_valid, cos, sin):
        return SD.context_update_prefill(cfg, dw, (cos, sin), dkv, taps_sh, lane, start, n_valid, mode=mode, var=var)
    ks = dkvm.draft_kv_specs(cfg)
    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(_dspec(cfg), ks, P(CHIP), P(), P(), P(), P(), P()),
                                 out_specs=ks, check_vma=False))


@lru_cache(maxsize=None)
def round_prog(cfg, mesh, mode, var, k):
    def body(dw, embed, lm, cos, sin, dkv, lanes, tok, pos):
        o = SD.draft_round(cfg, dw, embed.reshape(embed.shape[1:]), lm.reshape(lm.shape[1:]), (cos, sin), dkv, lanes,
                           tok, pos, k, mode=mode, var=var)
        return {"U": o["U"], "hidden": o["hidden"], "drafts": o["drafts"], "logits": o["logits"], "logq": o["logq"],
                "e0": o["e0"]}
    ks = dkvm.draft_kv_specs(cfg)
    out = {"U": P(None, None, CHIP), "hidden": P(), "drafts": P(), "logits": P(None, None, CHIP), "logq": P(),
           "e0": P()}
    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(_dspec(cfg), P(CHIP), P(CHIP), P(), P(), ks, P(), P(),
                                                            P()),
                                 out_specs=out, check_vma=False))


def i32(x):
    return jnp.asarray(np.asarray(x, np.int32))


def prefill_context(s: Setup, dkv, taps, lane, *, mode, var, start=0):
    """Write the context of positions [start, start + len(taps)) of `lane` chunk by chunk (chunk = first prefill
    chunk; last chunk padded)."""
    cp = s.cfg.runtime.prefill_chunks[0]
    prog = ctx_prefill_prog(s.cfg, s.mesh, mode, var)
    for c0 in range(0, len(taps), cp):
        chunk = np.asarray(taps[c0:c0 + cp])
        nv = len(chunk)
        pad = np.zeros((cp - nv, chunk.shape[1]), chunk.dtype)
        dkv = prog(s.dw, dkv, jnp.asarray(np.concatenate([chunk, pad]), jnp.bfloat16), i32(lane), i32(start + c0),
                   i32(nv), *s.rope_d)
    return dkv


def run_round(s: Setup, dkv, lanes, toks, poss, k, *, mode, var):
    o = round_prog(s.cfg, s.mesh, mode, var, k)(s.dw, s.embed_d, s.lm_d, *s.rope_d, dkv, i32(lanes), i32(toks),
                                                 i32(poss))
    return {n: np.asarray(v) for n, v in o.items()}


def ref_round(s: Setup, taps, anchor, pos, k, var):
    """fp32 reference of one lane whose context is `taps` at positions [0, pos)."""
    ctx_pos = np.arange(pos)
    K, V = R.context_from_taps(s.p, s.rcfg, np.asarray(taps[:pos], np.float32), ctx_pos, var)
    return R.draft_round(s.p, s.rcfg, embed_table=s.embed, lm_head=s.lm, anchor=anchor, pos=pos, k=k, ctx_k=K,
                         ctx_v=V, ctx_pos=ctx_pos, var=var), (K, V)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))
