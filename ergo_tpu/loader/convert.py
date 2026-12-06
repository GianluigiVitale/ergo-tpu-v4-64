"""Host conversions (group E, DESIGN §3.2): bf16 u16 views, row gathers (wqkv), column slices (wo, shared, dense down,
K-split down_proj bytes/scales), residual coefficients (numerics.residual_coefs), rope table (numerics.rope_table).

bf16 is never converted through a float type: bytes are viewed as u16 and re-viewed as ml_dtypes.bfloat16.
"""
from __future__ import annotations

import math

import ml_dtypes
import numpy as np

from ergo_tpu import numerics
from ergo_tpu.loader.layout import Layout, Leaf, Sel
from ergo_tpu.loader.source import st_numpy_dtype

BF16 = np.dtype(ml_dtypes.bfloat16)


def bf16_view(raw, shape: tuple[int, ...]) -> np.ndarray:
    """Raw little-endian bf16 bytes -> ml_dtypes.bfloat16 array (a view when `raw` is a numpy buffer)."""
    u16 = np.frombuffer(raw, dtype="<u2") if not isinstance(raw, np.ndarray) else raw.view("<u2")
    return u16.reshape(shape).view(BF16)


def view_block(buf: np.ndarray, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Dense block bytes (u8 [n]) -> typed array of `shape` (no copy)."""
    if dtype == "BF16":
        return bf16_view(buf, shape)
    return buf.view(st_numpy_dtype(dtype)).reshape(shape)


def select_np(array: np.ndarray, sel: Sel) -> np.ndarray:
    """In-memory twin of a plan block: apply `sel` to a full source tensor (load_from_state_dict, tests)."""
    a = np.asarray(array)
    a2 = a.reshape(-1, a.shape[-1]) if a.ndim >= 1 else a.reshape(1, 1)
    if a.ndim == 1:
        a2 = a.reshape(1, -1)
    parts = [a2[r0:r1, sel.col0:sel.col1] for r0, r1 in sel.rows]
    out = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
    return np.ascontiguousarray(out).reshape(sel.shape)


def sel_nbytes(sel: Sel, itemsize: int) -> int:
    return math.prod(sel.shape) * itemsize


def residual_pair(scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bc, rc = numerics.residual_coefs(np.asarray(scale, dtype=np.float32))
    return np.asarray(bc, np.float32), np.asarray(rc, np.float32)


def apply_transform(leaf: Leaf, block: np.ndarray) -> np.ndarray:
    """Pre-transform chip block -> device-local array (P(CHIP) leaves get the leading size-1 chip dim)."""
    t = leaf.transform
    if t == "none":
        out = block
    elif t == "transpose":
        out = np.ascontiguousarray(block.T)
    elif t == "res_bc":
        out = residual_pair(block)[0]
    elif t == "res_rc":
        out = residual_pair(block)[1]
    else:
        raise ValueError(f"{leaf.target}: transform {t} needs no source block")
    if leaf.placement == "chip":
        out = out.reshape((1,) + out.shape)
    want = leaf.local_shape if leaf.placement != "expert" else block.shape
    if tuple(out.shape) != tuple(want) or out.dtype != np.dtype(BF16 if leaf.dtype == "bfloat16" else leaf.dtype):
        raise AssertionError(f"{leaf.target}: block {out.dtype}{list(out.shape)} != {leaf.dtype}{list(want)}")
    return np.ascontiguousarray(out)


def derived_array(leaf: Leaf, cfg) -> np.ndarray:
    m = cfg.model
    cos, sin = numerics.rope_table(cfg.runtime.max_seq, m.head_dim, m.rope_theta)
    out = np.asarray(cos if leaf.transform == "rope_cos" else sin, dtype=np.float32)
    if out.shape != leaf.global_shape:
        raise AssertionError(f"{leaf.target}: rope table {out.shape} != {leaf.global_shape}")
    return np.ascontiguousarray(out)


def chip_block(name: str, array, chip: tuple[int, int], cfg, layout: Layout | None = None) -> dict[str, np.ndarray]:
    """Source slice / transform of one checkpoint tensor for chip (e, f) per DESIGN §3.2.
    Returns {target: device-local array}; one tensor can feed two targets (residual scale -> bc, rc)."""
    layout = layout or Layout(cfg)
    out = {}
    for leaf in layout.leaves:
        if leaf.source == name:
            out[leaf.target] = apply_transform(leaf, select_np(array, layout.select(leaf, chip)))
    if not out:
        raise KeyError(f"{name} is not placed by the layout")
    return out


__all__ = ["BF16", "bf16_view", "view_block", "select_np", "sel_nbytes", "apply_transform", "derived_array",
           "chip_block", "residual_pair"]
