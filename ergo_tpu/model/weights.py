"""Device weight pytrees and their shardings (group B, DESIGN §2.3). Produced by the loader (E).

Global shapes / dtypes / PartitionSpecs are exact per DESIGN §2.3; `local_view` drops the leading size-1 chip dim of
P(CHIP) leaves inside shard_map.
"""
from __future__ import annotations

import dataclasses
from typing import Union

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP, EXPERT, FEATURE, Config
from ergo_tpu.kernels.mxfp4.format import PackedMxfp4

Array = jax.Array
BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32


def _pytree(cls, data: tuple[str, ...]):
    return jax.tree_util.register_dataclass(cls, data_fields=list(data), meta_fields=[])


@dataclasses.dataclass(frozen=True)
class AttnWeights:
    wqkv: Array     # bf16 [C, G*D + 2*D, H]  P(CHIP)  [q heads of chip | k of its kv head | v of it], [out,in]
    wo: Array       # bf16 [C, H, G*D]        P(CHIP)  wo[:, cols of the chip's q heads], [out,in]
    q_norm: Array   # f32 [D] P()
    k_norm: Array   # f32 [D] P()


@dataclasses.dataclass(frozen=True)
class BlockNorms:                             # all f32 [H] P()
    attention_norm: Array
    post_attention_norm: Array
    ffn_norm: Array
    post_ffn_norm: Array
    attn_bc: Array                            # numerics.residual_coefs(post_attention_residual.scale)
    attn_rc: Array
    ffn_bc: Array                             # numerics.residual_coefs(post_ffn_residual.scale)
    ffn_rc: Array


@dataclasses.dataclass(frozen=True)
class DenseFFN:
    up: Array       # bf16 [C, I_d/C, H] P(CHIP)  rows of feed_forward.up.weight [I_d, H]
    down: Array     # bf16 [C, H, I_d/C] P(CHIP)  cols of feed_forward.down.weight [H, I_d]


@dataclasses.dataclass(frozen=True)
class MoEWeights:
    gate_kernel: Array    # bf16 [H, E] P()  [in, out] as stored
    router_bias: Array    # f32 [E] P()
    up: PackedMxfp4       # K=H, N=I: data [E, H/8, I] P(EXPERT, None, FEATURE); scale [E, H/tk_up, tk_up/128, I] P(EXPERT, None, None, FEATURE)
    down: PackedMxfp4     # K=I, N=H: data [E, I/8, H] P(EXPERT, FEATURE, None); scale [E, I/tk_down, tk_down/128, H] P(EXPERT, FEATURE, None, None)
    expert_norm: Array    # f32 [E, H] P()  replicated (norm after C2 on full H)
    shared_up: Array      # bf16 [C, H, S_sh/C] P(CHIP)  column block c of shared_up_proj as [H(in), S_sh(out)]
    shared_down: Array    # bf16 [C, S_sh/C, H] P(CHIP)  row block c of shared_down_proj as [S_sh(in), H(out)]
    shared_norm: Array    # f32 [H] P()


@dataclasses.dataclass(frozen=True)
class LayerWeights:
    attn: AttnWeights
    norms: BlockNorms
    ffn: Union[DenseFFN, MoEWeights]


@dataclasses.dataclass(frozen=True)
class ErgoWeights:
    embed: Array                       # f32 [C, V/C, H] P(CHIP)  tok_embeddings rows (F32, u6 A2)
    layers: tuple[LayerWeights, ...]   # len = cfg.num_layers; Python-unrolled (DESIGN §6.4)
    final_norm: Array                  # f32 [H] P()
    lm_head: Array                     # bf16 [C, V/C, H] P(CHIP)
    rope_cos: Array                    # f32 [S_max, D/2] P()  numerics.rope_table
    rope_sin: Array                    # f32 [S_max, D/2] P()


for _cls in (AttnWeights, BlockNorms, DenseFFN, MoEWeights, LayerWeights, ErgoWeights):
    _pytree(_cls, tuple(fl.name for fl in dataclasses.fields(_cls)))


def _chip() -> P:
    return P(CHIP)


def _layer_tree(cfg: Config, i: int, leaf):
    """Build one LayerWeights with `leaf(kind, shape, dtype)` leaves; kind in {"chip", "rep", "up_data", ...}."""
    m = cfg.model
    H, D, C, G = m.hidden_size, m.head_dim, cfg.chips, cfg.q_per_chip
    attn = AttnWeights(
        wqkv=leaf("chip", (C, G * D + 2 * D, H), BF16),
        wo=leaf("chip", (C, H, G * D), BF16),
        q_norm=leaf("rep", (D,), F32),
        k_norm=leaf("rep", (D,), F32),
    )
    norms = BlockNorms(*[leaf("rep", (H,), F32) for _ in range(8)])
    if not m.is_moe(i):
        I_d = m.first_dense_intermediate_size
        ffn = DenseFFN(up=leaf("chip", (C, I_d // C, H), BF16), down=leaf("chip", (C, H, I_d // C), BF16))
    else:
        E, I, S = m.num_experts, m.moe_intermediate_size, m.shared_intermediate_size
        from ergo_tpu import placement as xplace
        Es = cfg.me * xplace.slots_per_row(cfg, i)            # physical expert slots (E; + ME*X with replicas)
        tku, tkd = cfg.tk_up, cfg.tk_down
        up = PackedMxfp4(data=leaf("up_data", (Es, H // 8, I), I32),
                         scale=leaf("up_scale", (Es, H // tku, tku // 128, I), I32), k=H, n=I, tk=tku)
        down = PackedMxfp4(data=leaf("down_data", (Es, I // 8, H), I32),
                           scale=leaf("down_scale", (Es, I // tkd, tkd // 128, H), I32), k=I, n=H, tk=tkd)
        ffn = MoEWeights(
            gate_kernel=leaf("rep", (H, E), BF16),
            router_bias=leaf("rep", (E,), F32),
            up=up, down=down,
            expert_norm=leaf("rep", (E, H), F32),
            shared_up=leaf("chip", (C, H, S // C), BF16),
            shared_down=leaf("chip", (C, S // C, H), BF16),
            shared_norm=leaf("rep", (H,), F32),
        )
    return LayerWeights(attn=attn, norms=norms, ffn=ffn)


def _tree(cfg: Config, leaf) -> ErgoWeights:
    m = cfg.model
    H, V, C, D = m.hidden_size, m.vocab_size, cfg.chips, m.head_dim
    S = cfg.runtime.max_seq
    return ErgoWeights(
        embed=leaf("chip", (C, V // C, H), F32),
        layers=tuple(_layer_tree(cfg, i, leaf) for i in range(cfg.num_layers)),
        final_norm=leaf("rep", (H,), F32),
        lm_head=leaf("chip", (C, V // C, H), BF16),
        rope_cos=leaf("rep", (S, D // 2), F32),
        rope_sin=leaf("rep", (S, D // 2), F32),
    )


_SPECS = {
    "chip": P(CHIP),
    "rep": P(),
    "up_data": P(EXPERT, None, FEATURE),
    "up_scale": P(EXPERT, None, None, FEATURE),
    "down_data": P(EXPERT, FEATURE, None),
    "down_scale": P(EXPERT, FEATURE, None, None),
}


def weight_specs(cfg: Config) -> ErgoWeights:
    """Same tree as ErgoWeights with PartitionSpec leaves (DESIGN §2.3, §3.2)."""
    return _tree(cfg, lambda kind, shape, dtype: _SPECS[kind])


def weight_shapes(cfg: Config) -> ErgoWeights:
    """Same tree with jax.ShapeDtypeStruct leaves (global shapes)."""
    return _tree(cfg, lambda kind, shape, dtype: jax.ShapeDtypeStruct(shape, dtype))


def weight_shardings(cfg: Config, mesh) -> ErgoWeights:
    """Same tree with NamedSharding leaves on `mesh` (convenience for the loader / programs)."""
    return _tree(cfg, lambda kind, shape, dtype: NamedSharding(mesh, _SPECS[kind]))


def _sq(x):
    """Drop the leading size-1 chip dim of a P(CHIP) leaf (global rank 3); idempotent."""
    return x.reshape(x.shape[1:]) if (x.ndim == 3 and x.shape[0] == 1) else x


def local_view(w):
    """Inside shard_map: drop the leading size-1 chip dim of P(CHIP) leaves. Accepts ErgoWeights or any sub-tree
    (LayerWeights, AttnWeights, DenseFFN, MoEWeights); idempotent (already-squeezed rank-2 leaves are left alone)."""
    if isinstance(w, AttnWeights):
        return dataclasses.replace(w, wqkv=_sq(w.wqkv), wo=_sq(w.wo))
    if isinstance(w, DenseFFN):
        return DenseFFN(up=_sq(w.up), down=_sq(w.down))
    if isinstance(w, MoEWeights):
        return dataclasses.replace(w, shared_up=_sq(w.shared_up), shared_down=_sq(w.shared_down))
    if isinstance(w, LayerWeights):
        return LayerWeights(attn=local_view(w.attn), norms=w.norms, ffn=local_view(w.ffn))
    if isinstance(w, ErgoWeights):
        return dataclasses.replace(w, embed=_sq(w.embed), lm_head=_sq(w.lm_head),
                                   layers=tuple(local_view(lw) for lw in w.layers))
    raise TypeError(f"local_view: unsupported {type(w).__name__}")


__all__ = ["AttnWeights", "BlockNorms", "DenseFFN", "MoEWeights", "LayerWeights", "ErgoWeights",
           "weight_specs", "weight_shapes", "weight_shardings", "local_view"]
