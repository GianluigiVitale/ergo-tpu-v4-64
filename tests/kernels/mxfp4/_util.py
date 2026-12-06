"""Shared helpers for the group C tests: synthetic checkpoint bytes in the REAL layout and a local MXFP4 reference
dequant (test double for A's `reference.mxfp.dequant_mxfp4`, which is also used when it is implemented)."""
from __future__ import annotations

import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def ckpt_bytes(rng: np.random.Generator, e: int, n: int, k: int, *, scale_lo: int = 99, scale_hi: int = 126,
               edges: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Checkpoint-format MXFP4: weight u8 [E, N, K/2] (low nibble = even K), scale u8 [E, N, K/32] in [lo, hi].
    `edges` plants 0x00/0x7F/0x88/0xFF bytes and the scale bounds."""
    w = rng.integers(0, 256, (e, n, k // 2), dtype=np.uint8)
    s = rng.integers(scale_lo, scale_hi + 1, (e, n, k // 32), dtype=np.uint8)
    if edges:
        flat = w.reshape(-1)
        idx = rng.choice(flat.size, size=min(flat.size, 64), replace=False)
        flat[idx] = np.array([0x00, 0x7F, 0x88, 0xFF], np.uint8)[np.arange(idx.size) % 4]
        sf = s.reshape(-1)
        sf[0], sf[-1] = scale_lo, scale_hi
    return w, s


def ref_dequant_ckpt(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """[E, N, K/2] u8 + [E, N, K/32] u8 -> f32 [E, N, K] (checkpoint orientation)."""
    e, n, k2 = w.shape
    out = np.empty((e, n, 2 * k2), np.float32)
    out[:, :, 0::2] = E2M1[w & 15]
    out[:, :, 1::2] = E2M1[w >> 4]
    return out * np.repeat(np.exp2(s.astype(np.float32) - 127.0), 32, axis=2)


def a_dequant_or_local(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """A's dequant_mxfp4 when implemented (it must then agree with the local double), else the local double."""
    local = ref_dequant_ckpt(w, s)
    try:
        from ergo_tpu.reference.mxfp import dequant_mxfp4
        a = np.asarray(dequant_mxfp4(w, s), np.float32)
    except NotImplementedError:
        return local
    assert np.array_equal(a, local), "A dequant_mxfp4 disagrees with the C test double"
    return a


def bits(x) -> np.ndarray:
    """Bit pattern view (bf16 -> u16, f32 -> u32) for bitwise comparisons."""
    a = np.asarray(x)
    return a.view(np.uint16) if a.dtype.itemsize == 2 else a.view(np.uint32)
