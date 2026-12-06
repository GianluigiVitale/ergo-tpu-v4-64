"""GATE-ONLY device side of scripts/tpu/mxfp8_probe.py (track mxfp8-rs1, 2026-12-04): the per-step carry of the probe
decode program `programs._decode_body(qdq_probe={...})`. Production programs never trace it (qdq_probe is static None
there, so their HLO is unchanged: tests/spec/test_spec_hlo_identity.py).

Per decode step s (< decode_steps_per_call) and MoE layer l (index into the MoE layers), per row r of the bucket:
  ck  uint32 [N, L, len(REP), b]   row checksums of the replicated tensors REP (in data-flow order);
  ckc uint32 [N, L, len(CHIP), b]  row checksums of the chip-local tensors CHIP (out spec P(None, None, None, CHIP):
                                   global [N, L, len(CHIP), b * C], chip c's rows at [c*b, (c+1)*b));
and the full arrays FULL (bf16 [L, b, H]) of the call's FIRST step (step 0): xf, and the qdq sides captured (xk = the
Pallas kernel qdq, xx = the XLA qdq of the same xf; moe.probe_qdq_sides). A tensor the program does not produce
(e.g. the scatter combine has no C2 payload) checksums to 0 on every arm.

Row checksum (fmix32 mixing as loader/weight_checksum.py s2, per row): u = element bit patterns as uint32 (bf16 / int16
zero-extended), c = C-order index inside the row, sum_c fmix32(u ^ fmix32(c * GOLD + SEED)) (wrapping uint32). Any
single-element change moves it; `row_checksum_np` is the host reference (the gate re-checks the captured full arrays
against the device checksums of step 0: probe integrity)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ergo_tpu.loader.weight_checksum import _fmix32

GOLD, SEED = 0x9E3779B9, 0x2545F491
REP = ("xf", "idx", "wt", "xq", "xk", "xx", "comb", "en", "yn", "f", "h")
CHIP = ("yp", "pay", "sp")
FULL = ("xf", "xk", "xx")


def _words(x):
    if x.dtype == jnp.bool_:
        return x.astype(jnp.uint32)
    isz = jnp.dtype(x.dtype).itemsize
    if isz == 4:
        return lax.bitcast_convert_type(x, jnp.uint32)
    if isz == 2:
        return lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32)
    raise ValueError(f"row_checksum: dtype {x.dtype}")


def row_checksum(x) -> jax.Array:
    """uint32 [b] of x [b, ...] (device)."""
    u = _words(x).reshape(x.shape[0], -1)
    c = lax.broadcasted_iota(jnp.uint32, u.shape, 1)
    hh = _fmix32(c * jnp.uint32(GOLD) + jnp.uint32(SEED), jnp)
    return jnp.sum(_fmix32(u ^ hh, jnp), axis=1, dtype=jnp.uint32)


def row_checksum_np(x) -> np.ndarray:
    """Host reference of row_checksum: uint32 [b] of x [b, ...] (numpy; bf16 via ml_dtypes)."""
    a = np.ascontiguousarray(np.asarray(x))
    isz = a.dtype.itemsize
    u = a.view({2: np.uint16, 4: np.uint32}[isz]).astype(np.uint32).reshape(a.shape[0], -1)
    with np.errstate(over="ignore"):
        c = np.broadcast_to(np.arange(u.shape[1], dtype=np.uint32), u.shape)
        hh = _fmix32(c * np.uint32(GOLD) + np.uint32(SEED), np)
        return np.sum(_fmix32(u ^ hh, np), axis=1, dtype=np.uint32)


def moe_layers(cfg) -> list[int]:
    return [i for i in range(cfg.num_layers) if cfg.model.is_moe(i)]


def full_names(cfg, other: bool) -> tuple[str, ...]:
    from ergo_tpu.model.moe import probe_qdq_sides
    has_k, has_x = probe_qdq_sides(cfg, other)
    return tuple(n for n, on in (("xf", True), ("xk", has_k), ("xx", has_x)) if on)


def init(cfg, b: int, other: bool) -> dict:
    N, L, H = int(cfg.runtime.decode_steps_per_call), len(moe_layers(cfg)), cfg.model.hidden_size
    out = {"ck": jnp.zeros((N, L, len(REP), b), jnp.uint32), "ckc": jnp.zeros((N, L, len(CHIP), b), jnp.uint32)}
    for n in full_names(cfg, other):
        out[n] = jnp.zeros((L, b, H), jnp.bfloat16)
    return out


def _stack(taps: dict, layers: list[int], names: tuple[str, ...], b: int):
    z = jnp.zeros((b,), jnp.uint32)
    return jnp.stack([jnp.stack([row_checksum(taps[i][n]) if n in taps[i] else z for n in names]) for i in layers])


def put(carry: dict, step, taps: dict, layers: list[int], b: int) -> dict:
    """carry with step `step`'s checksums written and, at step 0, the full arrays."""
    out = dict(carry)
    out["ck"] = lax.dynamic_update_slice_in_dim(carry["ck"], _stack(taps, layers, REP, b)[None], step, axis=0)
    out["ckc"] = lax.dynamic_update_slice_in_dim(carry["ckc"], _stack(taps, layers, CHIP, b)[None], step, axis=0)
    first = step == 0
    for n in FULL:
        if n in carry:
            new = jnp.stack([taps[i][n].astype(jnp.bfloat16) for i in layers])
            out[n] = jnp.where(first, new, carry[n])
    return out


def out_specs(cfg, other: bool) -> dict:
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.config import CHIP as CHIP_AXES
    d = {"ck": P(), "ckc": P(None, None, None, CHIP_AXES)}
    for n in full_names(cfg, other):
        d[n] = P()
    return d
