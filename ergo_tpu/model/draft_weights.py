"""Device pytree of the DSpark draft (SPEC-DECODE §1, §7; produced by loader/draft.py).

32-way sharded with the target attention geometry (chip c = e*MF + f, G_d = Hq_d / C q heads per chip, kv head
`cfg.draft_kv_head_of_chip(c)`): projections are nn.Linear [out, in] blocks with a leading chip dim, P(CHIP); norms are
replicated. All leaves keep the checkpoint dtype (BF16). Not loaded: the confidence head (adaptive verification is
not used at b=1, §0.7), embeddings / LM head / RoPE (the target's `embed`, `lm_head`, `rope_cos/sin` are reused).

| leaf | global shape | rows / cols of the checkpoint tensor |
|---|---|---|
| fc | [C, H/C, n_taps*H] | rows [c H/C, (c+1) H/C) of fc.weight |
| layers[i].wq | [C, G_d*D, H] | rows of the chip's q heads [c G_d D, (c+1) G_d D) of q_proj |
| layers[i].wk / wv | [C, D, H] | rows [kv D, (kv+1) D) of k_proj / v_proj, kv = draft_kv_head_of_chip(c) |
| layers[i].wo | [C, H, G_d*D] | cols of the chip's q heads of o_proj (f32 partial, then CHIP psum) |
| layers[i].gate / up | [C, I/C, H] | rows [c I/C, (c+1) I/C) |
| layers[i].down | [C, H, I/C] | cols [c I/C, (c+1) I/C) (f32 partial, then CHIP psum) |
| markov_w1 / markov_w2 | [C, V/C, r] | vocab rows [c V/C, (c+1) V/C) (same slices as the target `lm_head`) |
| hidden_norm, norm, layers[i].{input_norm, post_attn_norm} [H]; layers[i].{q_norm, k_norm} [D] | P() | whole |
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP, Config

Array = jax.Array
BF16 = jnp.bfloat16


@dataclasses.dataclass(frozen=True)
class DraftLayerWeights:
    wq: Array
    wk: Array
    wv: Array
    wo: Array
    q_norm: Array
    k_norm: Array
    input_norm: Array
    post_attn_norm: Array
    gate: Array
    up: Array
    down: Array


@dataclasses.dataclass(frozen=True)
class DraftWeights:
    fc: Array
    hidden_norm: Array
    layers: tuple[DraftLayerWeights, ...]
    norm: Array
    markov_w1: Array
    markov_w2: Array


for _cls in (DraftLayerWeights, DraftWeights):
    jax.tree_util.register_dataclass(_cls, data_fields=[f.name for f in dataclasses.fields(_cls)], meta_fields=[])

# leaf name -> checkpoint tensor suffix (layers) / name (globals); kind as in loader.layout ("kv_rows" = the rows of
# the chip's kv head)
LAYER_LEAVES = {
    "wq": ("self_attn.q_proj.weight", "rows"), "wk": ("self_attn.k_proj.weight", "kv_rows"),
    "wv": ("self_attn.v_proj.weight", "kv_rows"), "wo": ("self_attn.o_proj.weight", "cols"),
    "q_norm": ("self_attn.q_norm.weight", "rep"), "k_norm": ("self_attn.k_norm.weight", "rep"),
    "input_norm": ("input_layernorm.weight", "rep"), "post_attn_norm": ("post_attention_layernorm.weight", "rep"),
    "gate": ("mlp.gate_proj.weight", "rows"), "up": ("mlp.up_proj.weight", "rows"),
    "down": ("mlp.down_proj.weight", "cols"),
}
GLOBAL_LEAVES = {
    "fc": ("fc.weight", "rows"), "hidden_norm": ("hidden_norm.weight", "rep"), "norm": ("norm.weight", "rep"),
    "markov_w1": ("markov_head.markov_w1.weight", "rows"), "markov_w2": ("markov_head.markov_w2.weight", "rows"),
}


def _shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    d, C = cfg.draft, cfg.chips
    if d is None:
        raise ValueError("cfg.draft is None")
    H, D, I, V, r, g = d.hidden_size, d.head_dim, d.intermediate_size, d.vocab_size, d.markov_rank, cfg.draft_q_per_chip
    return {"fc": (C, H // C, len(d.target_layer_ids) * cfg.model.hidden_size), "hidden_norm": (H,), "norm": (H,),
            "markov_w1": (C, V // C, r), "markov_w2": (C, V // C, r),
            "wq": (C, g * D, H), "wk": (C, D, H), "wv": (C, D, H), "wo": (C, H, g * D), "q_norm": (D,),
            "k_norm": (D,), "input_norm": (H,), "post_attn_norm": (H,), "gate": (C, I // C, H), "up": (C, I // C, H),
            "down": (C, H, I // C)}


def _tree(cfg: Config, leaf) -> DraftWeights:
    """`leaf(name, shape, kind)` -> leaf value."""
    s = _shapes(cfg)
    kind = {n: k for n, (_, k) in {**LAYER_LEAVES, **GLOBAL_LEAVES}.items()}
    layers = tuple(DraftLayerWeights(**{n: leaf(n, s[n], kind[n]) for n in LAYER_LEAVES})
                   for _ in range(cfg.draft.num_hidden_layers))
    return DraftWeights(layers=layers, **{n: leaf(n, s[n], kind[n]) for n in GLOBAL_LEAVES})


def draft_weight_specs(cfg: Config) -> DraftWeights:
    return _tree(cfg, lambda n, shape, kind: P() if kind == "rep" else P(CHIP))


def draft_weight_shapes(cfg: Config) -> DraftWeights:
    return _tree(cfg, lambda n, shape, kind: jax.ShapeDtypeStruct(shape, BF16))


def draft_weight_shardings(cfg: Config, mesh) -> DraftWeights:
    return _tree(cfg, lambda n, shape, kind: NamedSharding(mesh, P() if kind == "rep" else P(CHIP)))


def _sq(x):
    return x.reshape(x.shape[1:]) if (x.ndim == 3 and x.shape[0] == 1) else x


def draft_local_view(w: DraftWeights) -> DraftWeights:
    """Inside shard_map: drop the leading size-1 chip dim of the P(CHIP) leaves (idempotent)."""
    layers = tuple(dataclasses.replace(lw, **{n: _sq(getattr(lw, n)) for n in ("wq", "wk", "wv", "wo", "gate", "up",
                                                                               "down")}) for lw in w.layers)
    return dataclasses.replace(w, fc=_sq(w.fc), markov_w1=_sq(w.markov_w1), markov_w2=_sq(w.markov_w2), layers=layers)


@dataclasses.dataclass(frozen=True)
class SpecWeights:
    """The program weight argument when spec is enabled (runtime/programs.py): the target ErgoWeights and the sharded
    draft. With spec disabled the programs take the bare ErgoWeights (unchanged production programs)."""
    target: object
    draft: DraftWeights


jax.tree_util.register_dataclass(SpecWeights, data_fields=["target", "draft"], meta_fields=[])


__all__ = ["DraftLayerWeights", "DraftWeights", "SpecWeights", "LAYER_LEAVES", "GLOBAL_LEAVES", "draft_weight_specs",
           "draft_weight_shapes", "draft_weight_shardings", "draft_local_view"]
