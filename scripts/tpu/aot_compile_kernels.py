"""L1a (first pod rung): AOT-compile every production pallas_call on ONE TPU host, before any gate that loads data.

Why: the CPU "TPU lowering" tests (`lower_for_tpu`, tests/*/test_tpu_lowering*, scripts/tpu/lower_real.py) only run
Pallas -> Mosaic MLIR emission (jax 0.11.2 serializes the tpu-dialect module; `infer-memref-layout`,
`infer-vector-layout` and `apply-vector-layout` run later inside libtpu at compile time). Those layout passes are where
most Mosaic errors and relayouts appear, so a kernel that "lowers OK" on CPU can still fail to compile on TPU. This
script runs `jax.jit(fn).lower(*abstract).compile()` on the TPU backend for every production kernel configuration:

  - MXFP4 `mxfp4_group_matmul`: every `configs.TILES` entry (its tk / tn / grid order), shared_lhs for decode m <= 16,
    up -> bf16 out, down -> f32 out, zero_inactive False (production MoE) and True (gates);
  - attention: `flash_decode_global` (b 1 / 16, S_max) and `flash_prefill_global` (Cp chunk sizes, S_max) at the
    default KernelConfig blocks;
  - MXFP8 `mxfp8_qdq_rows` (runtime.mxfp8_input_kernel, track qdq-kernel): bf16 [T, H] for every T the MoE can hand
    it: decode / spec-verify Tp = every multiple of 8 up to round_up(batch_lanes * (SPEC_MAX_K + 1), 8) (decode
    round_up(b, 8), verify round_up(b * (K + 1), 8)) and every prefill / score chunk Cp, each at its `qdq_tiles` tile.
  - `row_gather` (runtime.moe_row_gather, ergo_tpu/kernels/gather.py): both KernelConfig.row_gather_dma shapes ("row":
    [1, D] DMAs at dynamic sublane offsets of (8, 128)-tiled HBM refs; "tile") at the four real call shapes. Compiling
    is only step 1: a numerical check of the compiled kernel follows with scripts/tpu/row_gather_parity.py.

No weights, no data: abstract ShapeDtypeStruct inputs only. On a non-TPU backend (CPU) it falls back to the emission-
only lowering (`lowering_platforms=("tpu",)` under `tpu_v4_info()`) and says so in the JSON (`"mode": "lower_only"`):
that run proves the script works, NOT that the kernels compile.

    python scripts/tpu/aot_compile_kernels.py --out /dev/shm/ergo/runs/<id>/l1a_aot.json     # on one TPU host
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def mxfp4_cases(e_loc: int = 32, decode_g_cap: int = 32, prefill_g_cap: int = 95) -> list[dict]:
    from ergo_tpu.kernels.mxfp4.configs import TILES
    out = []
    for (m, k, n), (tk, tn, go) in sorted(TILES.items()):
        up = k > n                                       # up: K = H, N = I_f (bf16 out); down: f32 out
        g_cap = decode_g_cap if m <= 16 else prefill_g_cap
        for shared in ((False, True) if m <= 16 else (False,)):
            for zi in (False, True):
                out.append(dict(kind="mxfp4", m=m, k=k, n=n, tk=tk, tn=tn, grid_order=go, shared_lhs=shared,
                                out_dtype="bfloat16" if up else "float32", e_loc=e_loc, g_cap=g_cap,
                                zero_inactive=zi))
    return out


def attention_cases(cfg=None) -> list[dict]:
    from ergo_tpu.config import Config, ModelConfig, RuntimeConfig
    cfg = cfg or Config(ModelConfig(), RuntimeConfig())
    kc, m, rt = cfg.runtime.kernels, cfg.model, cfg.runtime
    g, d, s = cfg.q_per_chip, m.head_dim, rt.max_seq
    out = [dict(kind="attn_decode", b=b, B=rt.batch_lanes, G=g, D=d, S=s, bkv=kc.attn_decode_block_kv)
           for b in sorted(set(rt.decode_lane_buckets))]
    out += [dict(kind="attn_prefill", cp=cp, G=g, D=d, S=s, bq=kc.attn_block_q, bkv=kc.attn_prefill_block_kv)
            for cp in sorted(set(rt.prefill_chunks))]
    return out


def qdq_cases(cfg=None) -> list[dict]:
    """Every [T, H] shape `moe._xq` can pass to `mxfp8_qdq_rows` (bf16), with the tile `qdq_tiles` picks for it."""
    from ergo_tpu.config import SPEC_MAX_K, Config, ModelConfig, RuntimeConfig
    from ergo_tpu.kernels.mxfp4.qdq import qdq_tiles
    cfg = cfg or Config(ModelConfig(), RuntimeConfig())
    rt, h = cfg.runtime, int(cfg.model.hidden_size)
    t_max = -(-rt.batch_lanes * (SPEC_MAX_K + 1) // 8) * 8
    ts = sorted(set(range(8, t_max + 1, 8)) | {int(cp) for cp in rt.prefill_chunks})
    return [dict(kind="mxfp8_qdq", t=t, h=h, dtype="bfloat16", **dict(zip(("tm", "tn"), qdq_tiles(t, h))))
            for t in ts]


ROW_GATHER_SHAPES = (  # (name, table rows, D, M rows, two tables): the moe_decode route_psum call shapes at real dims
    ("expert_norm_b16", (256,), 8192, 128),     # expert_norm take, b16 x top-8
    ("expert_norm_b1", (256,), 8192, 8),        # b1 x top-8
    ("payload_b16", (512, 16), 8192, 144),      # C2 payload (yp [32*16, D], sp [16, D]) x 144 rows
    ("payload_b1", (256, 1), 8192, 9),          # b1 payload
)


def row_gather_cases() -> list[dict]:
    return [dict(kind="row_gather", name=name, dma=dma, sizes=list(sizes), D=d, m=m)
            for dma in ("row", "tile") for name, sizes, d, m in ROW_GATHER_SHAPES]


def build(case: dict):
    """-> (fn, abstract_args) for one case."""
    import jax
    import jax.numpy as jnp
    sds = jax.ShapeDtypeStruct
    i32, bf = jnp.int32, jnp.bfloat16
    if case["kind"] == "mxfp4":
        from ergo_tpu.kernels.mxfp4.kernel import mxfp4_group_matmul
        from ergo_tpu.kernels.mxfp4.panels import GroupMeta
        m, k, n, tk, g_cap, e = case["m"], case["k"], case["n"], case["tk"], case["g_cap"], case["e_loc"]
        lhs = sds((m, k) if case["shared_lhs"] else (g_cap, m, k), bf)
        data, scale = sds((e, k // 8, n), i32), sds((e, k // tk, tk // 128, n), i32)
        meta = GroupMeta(expert=sds((g_cap,), i32), num_groups=sds((), i32))

        def fn(lhs, data, scale, meta):
            return mxfp4_group_matmul(lhs, data, scale, meta, m=m, tk=tk, tn=case["tn"],
                                      out_dtype=jnp.dtype(case["out_dtype"]), shared_lhs=case["shared_lhs"],
                                      grid_order=case["grid_order"], zero_inactive=case["zero_inactive"])
        return fn, (lhs, data, scale, meta)
    if case["kind"] == "attn_decode":
        from ergo_tpu.kernels.attention.decode import flash_decode_global
        b, B, G, D, S = case["b"], case["B"], case["G"], case["D"], case["S"]

        def fn(q, k, v, lanes, lengths):
            return flash_decode_global(q, k, v, lanes, lengths, scale=D ** -0.5, bkv=case["bkv"])
        return fn, (sds((b, G, D), bf), sds((B, S, D), bf), sds((B, S, D), bf), sds((b,), i32), sds((b,), i32))
    if case["kind"] == "attn_prefill":
        from ergo_tpu.kernels.attention.prefill import flash_prefill_global
        cp, G, D, S = case["cp"], case["G"], case["D"], case["S"]

        def fn(q, k, v, start):
            return flash_prefill_global(q, k, v, start, scale=D ** -0.5, bq=case["bq"], bkv=case["bkv"])
        return fn, (sds((cp, G, D), bf), sds((S, D), bf), sds((S, D), bf), sds((), i32))
    if case["kind"] == "mxfp8_qdq":
        from ergo_tpu.kernels.mxfp4.qdq import mxfp8_qdq_rows

        def fn(x):
            return mxfp8_qdq_rows(x)
        return fn, (sds((case["t"], case["h"]), jnp.dtype(case["dtype"])),)
    if case["kind"] == "row_gather":
        from ergo_tpu.kernels.gather import row_gather
        two, m, d = len(case["sizes"]) > 1, case["m"], case["D"]
        tabs = tuple(sds((n, d), jnp.float32) for n in case["sizes"])

        def fn(tabs, idx, mask, src):
            return row_gather(tabs, idx, mask, src if two else None, dma=case["dma"])
        return fn, (tabs, sds((m,), i32), sds((m,), jnp.bool_), sds((m,), i32))
    raise ValueError(case["kind"])


def run_case(case: dict, compile_on_tpu: bool) -> dict:
    import jax
    fn, args = build(case)
    t0 = time.perf_counter()
    try:
        if compile_on_tpu:
            comp = jax.jit(fn).lower(*args).compile()
            ma = comp.memory_analysis()
            extra = {"temp_bytes": int(getattr(ma, "temp_size_in_bytes", 0) or 0)} if ma is not None else {}
        else:
            from ergo_tpu.kernels.mxfp4.kernel import tpu_v4_info
            with tpu_v4_info():
                jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
            extra = {}
        return dict(case, ok=True, seconds=round(time.perf_counter() - t0, 3), **extra)
    except Exception as e:  # noqa: BLE001  (every failure is reported, the sweep goes on)
        return dict(case, ok=False, seconds=round(time.perf_counter() - t0, 3), error=repr(e)[:2000],
                    trace=traceback.format_exc()[-2000:])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="write the JSON report here")
    ap.add_argument("--max-cases", type=int, default=0, help="only the first N cases (smoke)")
    ap.add_argument("--only", choices=("mxfp4", "attn", "qdq", "row_gather", "all"), default="all")
    a = ap.parse_args(argv)
    import jax
    backend = jax.default_backend()
    on_tpu = backend == "tpu"
    cases = []
    if a.only in ("mxfp4", "all"):
        cases += mxfp4_cases()
    if a.only in ("attn", "all"):
        cases += attention_cases()
    if a.only in ("qdq", "all"):
        cases += qdq_cases()
    if a.only in ("row_gather", "all"):
        cases += row_gather_cases()
    if a.max_cases:
        cases = cases[:a.max_cases]
    res = [run_case(c, on_tpu) for c in cases]
    rep = {"mode": "tpu_compile" if on_tpu else "lower_only", "backend": backend, "jax": jax.__version__,
           "label": "measured" if on_tpu else "lower_only (Mosaic layout/compile passes NOT run)",
           "ok": all(r["ok"] for r in res), "n": len(res), "n_failed": sum(not r["ok"] for r in res), "cases": res}
    txt = json.dumps(rep, indent=1)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        Path(a.out).write_text(txt)
    print(json.dumps({k: rep[k] for k in ("mode", "backend", "ok", "n", "n_failed")}))
    for r in res:
        if not r["ok"]:
            print("FAILED", {k: r[k] for k in r if k not in ("trace",)}, file=sys.stderr)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
