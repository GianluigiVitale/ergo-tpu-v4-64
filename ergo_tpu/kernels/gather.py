"""Pallas scalar-prefetch row gather (track row-gather, ranked glue levers 3+4; runtime.moe_row_gather).

row_gather(tables, idx, mask=None, src=None) -> out [M, D]:

    out[m] = tables[s][clip(idx[m], 0, N_s - 1)]   if mask[m] else 0,   s = clip(src[m], 0, len(tables) - 1)

i.e. `jnp.take(table, idx, axis=0, mode="clip")` (+ `jnp.where(mask, ., 0)`) over one or several [N_t, D] tables of
the same D / dtype. A pure copy: bitwise equal to the XLA expression for every value (NaN payloads, -0.0 included;
masked rows are +0.0 exactly like `jnp.where(mask, x, 0.0)`). XLA:TPU lowers a row gather of a big table by streaming
the whole table (the MoE expert_norm take reads 8 MB per layer for 8..128 rows, ~19 us); here every output row costs
one DMA of the rows it needs.

The indices are scalar-prefetched into SMEM and CLIPPED in the wrapper (DONT-REPEAT #39: Pallas interpret mode does
not trap an out-of-range DMA, a TPU halts on it), so no DMA can leave its table whatever the caller passes.

Two DMA shapes (static `dma`, KernelConfig.row_gather_dma):
  "row"  : one [1, D] HBM->HBM DMA per output row (masked rows: a [1, D] VMEM zero row). Moves exactly M*D elements;
           the slices are sublane-granular on the tiled (8, 128) HBM layout.
  "tile" : conservative fallback when Mosaic refuses sublane-granular DMAs: per 8 output rows, 8 aligned [8, D] tile
           DMAs HBM->VMEM, the wanted row picked with static sublane slices + scalar selects (no dynamic sublane
           index, no reduction), the assembled [8, D] tile DMAd to HBM. Reads 8x the rows (tables with N % 8 != 0 are
           zero-padded by the wrapper; output padded to a multiple of 8 rows and sliced).
Single invocation (grid=(1,)), all DMAs of a step in flight on one semaphore and waited by descriptors of the same size.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SUB = 8          # sublanes of a 32-bit (8, 128) tile


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def row_gather_xla(tables, idx, mask=None, src=None):
    """XLA reference (the expression the kernel replaces), with the kernel's exact semantics for every input: `src` is
    clipped to [0, len(tables) - 1] like the kernel does (src = len(tables) reads the LAST table, src < 0 the first),
    and `idx` is clipped to the row's own table (mode="clip")."""
    tabs = tables if isinstance(tables, (tuple, list)) else (tables,)
    idx = jnp.asarray(idx, jnp.int32)
    out = jnp.take(tabs[0], idx, axis=0, mode="clip")
    if len(tabs) > 1:
        src = jnp.zeros_like(idx) if src is None else jnp.clip(jnp.asarray(src, jnp.int32), 0, len(tabs) - 1)
        for t in range(1, len(tabs)):
            out = jnp.where((src == t)[:, None], jnp.take(tabs[t], idx, axis=0, mode="clip"), out)
    if mask is not None:
        out = jnp.where(jnp.asarray(mask, bool)[:, None], out, jnp.zeros((), out.dtype))
    return out


def _row_kernel(idx_r, src_r, msk_r, *refs, nt: int, m_rows: int):
    tabs, out, zrow, sem = refs[:nt], refs[nt], refs[nt + 1], refs[nt + 2]
    zrow[...] = jnp.zeros(zrow.shape, zrow.dtype)

    def start(m, carry):
        dst = out.at[pl.ds(m, 1)]
        live = msk_r[m] != 0

        @pl.when(jnp.logical_not(live))
        def _():
            pltpu.make_async_copy(zrow, dst, sem).start()

        for t in range(nt):
            @pl.when(live & (src_r[m] == t))
            def _():
                pltpu.make_async_copy(tabs[t].at[pl.ds(idx_r[m], 1)], dst, sem).start()
        return carry

    def wait(m, carry):
        pltpu.make_async_copy(zrow, out.at[pl.ds(m, 1)], sem).wait()   # every DMA moves one [1, D] row
        return carry

    lax.fori_loop(0, m_rows, start, 0)
    lax.fori_loop(0, m_rows, wait, 0)


def _tile_kernel(idx_r, src_r, msk_r, *refs, nt: int, n_tiles: int):
    tabs, out = refs[:nt], refs[nt]
    buf, obuf, sem = refs[nt + 1], refs[nt + 2], refs[nt + 3]
    D = obuf.shape[-1]
    sub = lax.broadcasted_iota(jnp.int32, (SUB, D), 0)

    def tile(t, carry):
        base = t * SUB

        def copies(k):
            m = base + k
            r = idx_r[m]
            row0 = pl.multiple_of((r // SUB) * SUB, SUB)
            return [((msk_r[m] != 0) & (src_r[m] == s),
                     pltpu.make_async_copy(tabs[s].at[pl.ds(row0, SUB)], buf.at[k], sem)) for s in range(nt)]

        for k in range(SUB):
            for live, cp in copies(k):
                pl.when(live)(cp.start)
        for k in range(SUB):
            for live, cp in copies(k):
                pl.when(live)(cp.wait)
        acc = jnp.zeros((SUB, D), obuf.dtype)
        for k in range(SUB):
            m = base + k
            rr = idx_r[m] % SUB
            x = buf[k]                                                   # [8, D]
            row = x[0:1]
            for s in range(1, SUB):
                row = jnp.where(rr == s, x[s:s + 1], row)                # static sublane slices, scalar select
            acc = jnp.where((sub == k) & (msk_r[m] != 0), jnp.broadcast_to(row, (SUB, D)), acc)
        obuf[...] = acc
        cp = pltpu.make_async_copy(obuf, out.at[pl.ds(pl.multiple_of(base, SUB), SUB)], sem)
        cp.start()
        cp.wait()
        return carry

    lax.fori_loop(0, n_tiles, tile, 0)


def row_gather(tables, idx, mask=None, src=None, *, dma: str = "row", interpret: bool = False):
    """tables: one [N, D] array or a tuple of [N_t, D] arrays (same D and dtype); idx int [M]; mask bool [M] or None
    (False -> a zero row); src int [M] table id or None (all 0) -> [M, D] (see module doc)."""
    tabs = tuple(tables) if isinstance(tables, (tuple, list)) else (tables,)
    nt = len(tabs)
    D, dt = tabs[0].shape[-1], tabs[0].dtype
    for t in tabs:
        assert t.ndim == 2 and t.shape[1] == D and t.dtype == dt, [(x.shape, x.dtype) for x in tabs]
    idx = jnp.asarray(idx, jnp.int32).reshape(-1)
    M = int(idx.shape[0])
    src = jnp.zeros((M,), jnp.int32) if src is None else jnp.clip(jnp.asarray(src, jnp.int32).reshape(-1), 0, nt - 1)
    msk = jnp.ones((M,), jnp.int32) if mask is None else jnp.asarray(mask, bool).reshape(-1).astype(jnp.int32)
    sizes = jnp.asarray([t.shape[0] for t in tabs], jnp.int32)
    idx = jnp.clip(idx, 0, jnp.take(sizes, src) - 1)                     # mode="clip" per row's own table (DR#39)
    if dma == "row":
        kernel = functools.partial(_row_kernel, nt=nt, m_rows=M)
        m_out, scratch = M, [pltpu.VMEM((1, D), dt), pltpu.SemaphoreType.DMA]
    elif dma == "tile":
        assert jnp.dtype(dt).itemsize == 4, f"tile row gather assumes 32-bit (8, 128) tiles, got {dt}"
        tabs =tuple(t if t.shape[0] % SUB == 0 else jnp.pad(t, ((0, _round_up(t.shape[0], SUB) - t.shape[0]), (0, 0)))
                     for t in tabs)
        m_out = _round_up(M, SUB)
        pad = m_out - M
        if pad:
            idx, src = jnp.pad(idx, (0, pad)), jnp.pad(src, (0, pad))
            msk = jnp.pad(msk, (0, pad))                                 # padded rows: masked (zeros, sliced off)
        kernel = functools.partial(_tile_kernel, nt=nt, n_tiles=m_out // SUB)
        scratch = [pltpu.VMEM((SUB, SUB, D), dt), pltpu.VMEM((SUB, D), dt), pltpu.SemaphoreType.DMA]
    else:
        raise ValueError(f"row_gather dma {dma!r}")
    gs = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3, grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * nt,
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        scratch_shapes=scratch)
    out = pl.pallas_call(
        kernel, grid_spec=gs,
        out_shape=jax.ShapeDtypeStruct((m_out, D), dt),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
    )(idx, src, msk, *tabs)
    return out if m_out == M else out[:M]


__all__ = ["row_gather", "row_gather_xla"]
