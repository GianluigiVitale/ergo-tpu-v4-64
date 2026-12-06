"""Production tile table and VMEM estimator for the MXFP4 kernel (group C, DESIGN §5.1). Every entry must pass its
bit-exact L1 gate before use; no tile dim of 256; parallel extents even and >= 2.

Keys are (m, K_loc, N_loc) of one `mxfp4_group_matmul` call on one chip:
  decode m = round_up(b, 8) in {8, 16}; prefill m = pm in {32, 64, 128} (32 default, 64/128 for the P1 sweep);
  (8,4) mesh: up K 8192 x N_loc 1024, down K_loc 1024 x N 8192;
  (4,8) mesh: down K_loc 512 x N 8192 (up N_loc 512 has no 2-TensorCore tile, see SINGLE_CORE_TILES);
  (32,1) mesh: up K 8192 x N 4096, down K 4096 x N 8192.
tk is the packing tile baked into the container at load (`KernelConfig.mxfp4_pack_tk`; tk_down = min(tk, I_f)); the
L1 sweep (scripts/tpu/bench_mxfp4.py) may replace these defaults. All values below are [U] until the L1 gate passes.
"""
from __future__ import annotations

import warnings

# {(m, K_loc, N_loc): (tk, tn, grid_order)} -- finalized by the L1 tile sweep
TILES: dict[tuple[int, int, int], tuple[int, int, str]] = {}
for _m in (8, 16, 32, 64, 128):
    TILES[(_m, 8192, 1024)] = (1024, 512, "n_first")     # (8,4) up: 2 parallel N tiles, 8 K steps
    TILES[(_m, 1024, 8192)] = (1024, 512, "n_first")     # (8,4) down: 16 parallel N tiles, 1 K step
    TILES[(_m, 512, 8192)] = (512, 512, "n_first")       # (4,8) down
    TILES[(_m, 8192, 4096)] = (1024, 512, "n_first")     # (32,1) up
    TILES[(_m, 4096, 8192)] = (1024, 512, "n_first")     # (32,1) down
del _m

# Shapes with no production tile that keeps both TensorCores busy: usable only with allow_untested_tiles (one TC, or
# tn=128 once it passes its own gate). (4,8) up: N_loc = 512.
SINGLE_CORE_TILES: dict[tuple[int, int, int], tuple[int, int, str]] = {
    (m, 8192, 512): (1024, 512, "n_first") for m in (8, 16, 32, 64, 128)}

VMEM_BYTES = 16 * 1024 * 1024      # per TensorCore on v4
VMEM_SAFETY = 3                    # real Mosaic use is 2-3x the declared estimate (notes/LESSONS.md)
DECODE_TEMPS = 7                   # live int32 [tk/8, tn] temporaries of one piece decode (+ the bf16 piece)
# live 32-bit [m, tn] temporaries of the relu2_mxfp8 epilogue (butterfly x / 2 rolls / lane iota / rolled iota, then
# the qdq bit fields): it runs in the last-K store branch, after the decode temporaries are dead -> max, not sum
EPILOGUE_TEMPS = {"none": 0, "relu2": 2, "relu2_mxfp8": 12}


def vmem_estimate(m: int, tk: int, tn: int, out_bytes: int = 2, epilogue: str = "none") -> int:
    """Bytes of VMEM for one kernel instance (double-buffered blocks + accumulator + decode or epilogue temporaries)."""
    data = tk // 8 * tn * 4
    scale = tk // 128 * tn * 4
    lhs = m * tk * 2
    out = m * tn * out_bytes                      # output block (the aliased zero buffer stays in HBM: pl.ANY)
    acc = m * tn * 4
    temps = DECODE_TEMPS * data + tk // 4 * tn * 2 + m * tn * 4 * 2   # decode ints, bf16 piece, piece dot + part
    temps = max(temps, EPILOGUE_TEMPS[epilogue] * m * tn * 4)
    return 2 * (data + scale + lhs + out) + acc + temps


def check_tiles(m: int, k: int, n: int, tk: int, tn: int, grid_order: str = "n_first", *, out_bytes: int = 4,
                allow_untested: bool = False, megacore: str = "raise", epilogue: str = "none") -> None:
    """Raise ValueError unless (m, K, N, tk, tn) is a valid kernel geometry and, unless `allow_untested`, follows the
    production rules: tk, tn multiples of 512 (no 256-wide tile), parallel extent N/tn even and >= 2, and
    vmem_estimate x 3 < 16 MiB. `megacore="warn"` only warns on an odd/single parallel extent (one TensorCore idle;
    DESIGN §5.1 (4,8) up; matches Config.validate)."""
    if m <= 0 or m % 8:
        raise ValueError(f"m={m} must be a positive multiple of 8")
    if tk <= 0 or tk % 128 or k % tk:
        raise ValueError(f"tk={tk} must be a multiple of 128 dividing K={k}")
    if tn <= 0 or tn % 128 or n % tn:
        raise ValueError(f"tn={tn} must be a multiple of 128 dividing N={n}")
    if grid_order not in ("n_first", "group_first"):
        raise ValueError(f"unknown grid order {grid_order!r}")
    if allow_untested:
        return
    if tk % 512 or tn % 512:
        raise ValueError(f"production tiles need tk, tn % 512 == 0 (v4 256-wide tile bug), got tk={tk} tn={tn} "
                         "(allow_untested_tiles)")
    if (n // tn) % 2:
        msg = f"parallel extent N/tn = {n // tn} is not even >= 2: one TensorCore idle (megacore)"
        if megacore != "warn":
            raise ValueError(msg + " (allow_untested_tiles)")
        warnings.warn(msg)
    est = vmem_estimate(m, tk, tn, out_bytes, epilogue)
    if est * VMEM_SAFETY >= VMEM_BYTES:
        raise ValueError(f"VMEM estimate {est} B x {VMEM_SAFETY} >= 16 MiB for m={m} tk={tk} tn={tn} "
                         f"epilogue={epilogue}")


def gated_tile(m: int, k: int, n: int, tk: int) -> tuple[int, str]:
    """(tn, grid_order) of the gated TILES entry for one call shape; ValueError if the shape has no entry or its packing
    tile differs from the container's `tk` (DESIGN §5: every production tile must pass its L1 gate before use).

    SINGLE_CORE_TILES shapes are rejected too: they are usable only with allow_untested_tiles."""
    entry = TILES.get((m, k, n))
    if entry is None:
        hint = " (SINGLE_CORE_TILES: one TensorCore idle)" if (m, k, n) in SINGLE_CORE_TILES else ""
        raise ValueError(f"MXFP4 call shape (m={m}, K_loc={k}, N_loc={n}) has no gated TILES entry{hint}; run the L1 "
                         "gate for it and add it, or set allow_untested_tiles")
    tk_t, tn, go = entry
    if tk_t != tk:
        raise ValueError(f"container tk={tk} != gated tk={tk_t} for (m={m}, K_loc={k}, N_loc={n})")
    return tn, go


def required_tile_keys(cfg) -> list[tuple[int, int, int]]:
    """Every (m, K_loc, N_loc) the routed MoE of `cfg` (a full Config) produces: decode m = round_up(b, 8) for every
    decode lane bucket, prefill m = moe_prefill_pm, and with spec on the verify block m = round_up(b*(K+1), 8) of
    every served spec (K, b) (track multilane-spec: 2 lanes x K3 = 8); up (H x I_f) and down (I_f x H). The L1 gate
    must cover these."""
    H, i_f = cfg.model.hidden_size, cfg.inter_per_chip
    ms = {-(-b // 8) * 8 for b in cfg.runtime.decode_lane_buckets} | {cfg.runtime.kernels.moe_prefill_pm}
    sp = getattr(cfg, "spec", None)
    if sp is not None and sp.enabled:
        ms |= {-(-(b * (k + 1)) // 8) * 8 for k, b in sp.served_pairs()}
    return sorted({(m, H, i_f) for m in ms} | {(m, i_f, H) for m in ms})


def missing_tiles(cfg) -> list[tuple[int, int, int]]:
    """required_tile_keys(cfg) with no gated TILES entry (or a different packing tile); [] when allow_untested_tiles."""
    if cfg.runtime.kernels.allow_untested_tiles or cfg.runtime.kernels.moe != "pallas":
        return []
    out = []
    for m, k, n in required_tile_keys(cfg):
        tk = cfg.tk_up if k == cfg.model.hidden_size else cfg.tk_down
        try:
            gated_tile(m, k, n, tk)
        except ValueError:
            out.append((m, k, n))
    return out


def production_configs() -> list[dict]:
    """Every TILES entry as a kwargs dict (m, k, n, tk, tn, grid_order, vmem) for the gates / bench / lowering test."""
    out = []
    for (m, k, n), (tk, tn, go) in sorted(TILES.items()):
        out.append(dict(m=m, k=k, n=n, tk=tk, tn=tn, grid_order=go, vmem=vmem_estimate(m, tk, tn, 4)))
    return out
