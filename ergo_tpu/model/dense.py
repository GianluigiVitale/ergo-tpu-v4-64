"""Layer-0 dense ReLU^2 FFN, 32-way on the intermediate dim (group B, DESIGN §2.5)."""
from __future__ import annotations

from ergo_tpu.model.layers import BF16, bf16_after_reduce, dot_f32, psum_chip, psum_scatter_chip, relu2_bf16


def _partial(dense_w, xf):
    """f32 partial over this chip's I_d/C slice: dot_f32(bf16(relu(f32 bf16(xf @ up^T))^2), down^T)."""
    u = dot_f32(xf, dense_w.up, "nt").astype(BF16)          # [T, I_d/C]
    return dot_f32(relu2_bf16(u), dense_w.down, "nt")         # [T, H] f32 partial


def dense_decode(cfg, dense_w, xf):
    """bf16 [b, H] -> bf16 [b, H] (one CHIP psum)."""
    return bf16_after_reduce(psum_chip(_partial(dense_w, xf), cfg))      # f32 reduce kept (A7)


def dense_prefill(cfg, dense_w, xf):
    """bf16 [Cp, H] -> bf16 [Tc, H] (CHIP psum_scatter on tokens)."""
    return bf16_after_reduce(psum_scatter_chip(_partial(dense_w, xf), axis=0))


__all__ = ["dense_decode", "dense_prefill"]
