"""Stub model for runtime tests (group F, MODULES F stand-ins): same forward signatures as `ergo_tpu.model.forward`
and the same KV-cache module interface as `ergo_tpu.cache.kv` (kv_specs, init_kv), with a trivially small but
history-dependent computation so lane indirection, chunked prefill and the on-device loop are observable:

  h_t   = embed[token_t]                         (vocab-sharded rows, CHIP psum / psum_scatter, exact)
  cache[lane, pos_t] = h_t                        (one "layer"; the cache is P(CHIP) like the real KV)
  out_t = tanh((h_t + mean(cache[lane, 0..pos_t])) @ mix)
  logits = out_t @ lm_head_local^T               (vocab-sharded)

All f32 dots use precision=HIGHEST (DESIGN §2.5 lint)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from ergo_tpu.cache.kv import KVCache
from ergo_tpu.config import CHIP

HI = lax.Precision.HIGHEST


@dataclasses.dataclass(frozen=True)
class StubWeights:
    embed: jax.Array     # f32 [C, V/C, H] P(CHIP)
    mix: jax.Array       # f32 [H, H] P()
    lm_head: jax.Array   # f32 [C, V/C, H] P(CHIP)


jax.tree_util.register_dataclass(StubWeights, data_fields=["embed", "mix", "lm_head"], meta_fields=[])


def weight_specs(cfg) -> StubWeights:
    return StubWeights(embed=P(CHIP), mix=P(), lm_head=P(CHIP))


def local_view(w: StubWeights) -> StubWeights:
    return StubWeights(embed=w.embed[0], mix=w.mix, lm_head=w.lm_head[0])


def make_weights(cfg, mesh, seed: int = 0):
    """-> (device StubWeights, host numpy dict with full arrays)."""
    H, V, C = cfg.model.hidden_size, cfg.model.vocab_size, cfg.chips
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((V, H)).astype(np.float32)
    mix = (rng.standard_normal((H, H)) / np.sqrt(H)).astype(np.float32)
    lm = (rng.standard_normal((V, H)) * 3.0 / np.sqrt(H)).astype(np.float32)

    def put(x, spec):
        sh = NamedSharding(mesh, spec)
        return jax.make_array_from_callback(x.shape, sh, lambda idx: x[idx])

    w = StubWeights(embed=put(emb.reshape(C, V // C, H), P(CHIP)), mix=put(mix, P()),
                    lm_head=put(lm.reshape(C, V // C, H), P(CHIP)))
    return w, {"embed": emb, "mix": mix, "lm_head": lm}


# ------------------------------------------------------------------ KV module interface
def kv_specs(cfg) -> KVCache:
    return KVCache(local_k=(P(CHIP),), local_v=(), global_k=(), global_v=())


def init_kv(cfg, mesh) -> KVCache:
    C, B, S, H = cfg.chips, cfg.runtime.batch_lanes, cfg.runtime.max_seq, cfg.model.hidden_size
    z = jax.jit(lambda: jnp.zeros((C, B, S, H), jnp.float32), out_shardings=NamedSharding(mesh, P(CHIP)))()
    return KVCache(local_k=(z,), local_v=(), global_k=(), global_v=())


# ------------------------------------------------------------------ forward interface
def _chip():
    return lax.axis_index(CHIP)


def _rows(w, ids):
    vc = w.embed.shape[0]
    loc = ids - _chip() * vc
    own = (loc >= 0) & (loc < vc)
    return jnp.where(own[:, None], jnp.take(w.embed, jnp.clip(loc, 0, vc - 1), axis=0), 0.0)


def embed_decode(cfg, w, ids):
    return lax.psum(_rows(w, ids), CHIP)


def embed_prefill(cfg, w, ids):
    return lax.psum_scatter(_rows(w, ids), CHIP, scatter_dimension=0, tiled=True)


def _mixout(w, x):
    return jnp.tanh(jnp.dot(x, w.mix, precision=HI))


def decoder_layers_decode(cfg, w, kv, h, lanes, pos, live, *, write=None):
    cache = kv.local_k[0]                                        # [B, S, H] (chip dim squeezed)
    S = cache.shape[1]
    write = live if write is None else write
    if write is not False:                                       # static False: no write (check_replicas)
        cache = cache.at[lanes, jnp.where(write, pos, S)].set(h, mode="drop")
    rows = jnp.take(cache, lanes, axis=0)                        # [b, S, H]
    m = (jnp.arange(S)[None, :] <= pos[:, None]).astype(jnp.float32)
    ctx = jnp.sum(rows * m[:, :, None], axis=1) / (pos[:, None] + 1).astype(jnp.float32)
    return dataclasses.replace(kv, local_k=(cache,)), _mixout(w, h + ctx)


def decoder_layers_prefill(cfg, w, kv, h, lane, start, n_valid):
    cache = kv.local_k[0]
    S = cache.shape[1]
    tc = h.shape[0]
    hf = lax.all_gather(h, CHIP, axis=0, tiled=True)              # [Cp, H]
    cp = hf.shape[0]
    j = jnp.arange(cp)
    p = start + j
    cache = cache.at[lane, jnp.where(j < n_valid, p, S)].set(hf, mode="drop")
    rows = cache[lane]                                            # [S, H]
    m = (jnp.arange(S)[None, :] <= p[:, None]).astype(jnp.float32)
    ctx = jnp.sum(rows[None] * m[:, :, None], axis=1) / (p[:, None] + 1).astype(jnp.float32)
    out = _mixout(w, hf + ctx)
    own = lax.dynamic_slice_in_dim(out, _chip() * tc, tc, axis=0)
    return dataclasses.replace(kv, local_k=(cache,)), own


def final_logits(cfg, w, h):
    return jnp.dot(h, w.lm_head.T, precision=HI)


def gather_row(cfg, h_sh, row):
    tc = h_sh.shape[0]
    loc = row - _chip() * tc
    own = (loc >= 0) & (loc < tc)
    r = jnp.where(own, h_sh[jnp.clip(loc, 0, tc - 1)], 0.0)
    return lax.psum(r[None], CHIP)


# ------------------------------------------------------------------ numpy twin (full-vocab logits)
def np_logits(host, tokens: list[int]) -> np.ndarray:
    """Logits after the last token of `tokens` (single sequence, positions 0..n-1)."""
    emb, mix, lm = host["embed"], host["mix"], host["lm_head"]
    hs = emb[np.asarray(tokens)]
    n = len(tokens)
    ctx = np.cumsum(hs.astype(np.float64), axis=0) / np.arange(1, n + 1)[:, None]
    out = np.tanh((hs + ctx.astype(np.float32)) @ mix)
    return (out[-1] @ lm.T).astype(np.float32)
