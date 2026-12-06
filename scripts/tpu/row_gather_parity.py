"""row-gather step 2 (before any pod A/B of runtime.moe_row_gather): run the COMPILED Pallas row_gather on one TPU
host against the XLA reference and a host numpy reference, bitwise, checking every output row.

Why: the CPU tests run the kernel in Pallas interpret mode, which cannot show the two TPU-only risks of the "row" DMA
shape (DONT-REPEAT #39, playbook incident 018): (a) libtpu refusing or mis-lowering a [1, D] DMA at a dynamic sublane
offset of an (8, 128)-tiled HBM ref, (b) a race between up to M concurrent single-row DMAs on one semaphore that write
neighbouring sublanes of the same output tile (rows m and m+1 of out), i.e. silently dropped / striped rows. Step 1 is
`aot_compile_kernels.py --only row_gather` (compile); this is step 2 (numbers); step 3 is variant_parity on real
weights. Keep moe_row_gather out of every A/B bundle until this script reports ok on a TPU host.

The index patterns target (b): every output row of an 8-row output tile read from the SAME 8-row source tile, all
rows duplicated, sequential / reversed rows, masked rows interleaved with live ones, out-of-range indices (clipped),
two tables with interleaved sources; M = 144 / 128 / 9 / 8 (the real call sizes) and D = 8192 by default.

On a non-TPU backend it runs in interpret mode and labels the report "cpu-interpret (NOT TPU evidence)".

    python scripts/tpu/row_gather_parity.py --out /dev/shm/ergo/runs/<id>/row_gather_parity.json    # one TPU host
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SHAPES = (  # (name, table rows, M): the moe_decode route_psum call shapes (D from --d)
    ("payload_b16", (512, 16), 144),
    ("expert_norm_b16", (256,), 128),
    ("payload_b1", (256, 1), 9),
    ("expert_norm_b1", (256,), 8),
)
PATTERNS = ("same_tile", "dups", "sequential", "reverse", "masked_interleaved", "mixed")


def make_indices(pattern: str, sizes, m: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """-> (idx int32 [m], mask bool [m], src int32 [m] or None)."""
    nt, n0 = len(sizes), sizes[0]
    ar = np.arange(m)
    mask = np.ones(m, bool)
    src = None if nt == 1 else (ar % nt).astype(np.int32)
    if pattern == "same_tile":                    # all of an output tile from one source tile, permuted sublanes
        base = 8 * rng.integers(0, max(1, n0 // 8))
        idx = base + rng.permutation(np.resize(np.arange(8), m))
        if src is not None:
            src = np.zeros(m, np.int32)
            src[rng.random(m) < 0.25] = 1
            idx = np.where(src == 1, idx % sizes[1], idx)
    elif pattern == "dups":
        idx = np.full(m, rng.integers(0, n0))
        idx[::3] = rng.integers(0, n0)
    elif pattern == "sequential":
        idx = ar % n0
    elif pattern == "reverse":
        idx = (m - 1 - ar) % n0
    elif pattern == "masked_interleaved":
        idx = rng.integers(0, n0, m)
        mask = ar % 2 == 0
        mask[ar % 8 == 7] = False
    elif pattern == "mixed":
        idx = rng.integers(-3, n0 + 3, m)
        idx[: m // 4] = idx[0]
        mask = rng.random(m) >= 0.3
        if src is not None:
            src = rng.integers(-1, nt + 1, m).astype(np.int32)       # out of range: clipped like the kernel
    else:
        raise ValueError(pattern)
    return idx.astype(np.int32), mask, src


def numpy_ref(tabs, idx, mask, src) -> np.ndarray:
    nt = len(tabs)
    s = np.zeros_like(idx) if src is None else np.clip(src, 0, nt - 1)
    out = np.zeros((len(idx), tabs[0].shape[1]), tabs[0].dtype)
    for m in range(len(idx)):
        if mask[m]:
            t = tabs[s[m]]
            out[m] = t[np.clip(idx[m], 0, t.shape[0] - 1)]
    return out


def run(d: int = 8192, dmas=("row", "tile"), seeds: int = 2, shapes=SHAPES, patterns=PATTERNS,
        interpret: bool | None = None) -> dict:
    import jax
    from ergo_tpu.kernels.gather import row_gather, row_gather_xla
    on_tpu = jax.default_backend() == "tpu"
    interpret = (not on_tpu) if interpret is None else interpret
    res = []
    for name, sizes, m in shapes:
        rng = np.random.default_rng(0)
        tabs = tuple(rng.standard_normal((n, d)).astype(np.float32) for n in sizes)
        for t in tabs:
            t[:, 0] = np.arange(t.shape[0], dtype=np.float32)               # row id in lane 0: a wrong row shows
        dev_tabs = tuple(jax.device_put(t) for t in tabs)
        for dma in dmas:
            fn = jax.jit(lambda tb, i, mk, s, dma=dma: row_gather(tb, i, mk, s, dma=dma, interpret=interpret))
            ref_fn = jax.jit(row_gather_xla)
            for pattern in patterns:
                for seed in range(seeds):
                    idx, mask, src = make_indices(pattern, sizes, m, np.random.default_rng(seed + 1))
                    got = np.asarray(fn(dev_tabs, idx, mask, src))
                    xla = np.asarray(ref_fn(dev_tabs, idx, mask, src))
                    npr = numpy_ref(tabs, idx, mask, src)
                    bad = np.nonzero((got.view(np.uint32) != npr.view(np.uint32)).any(axis=1))[0]
                    xbad = int((xla.view(np.uint32) != npr.view(np.uint32)).any(axis=1).sum())
                    r = dict(shape=name, dma=dma, pattern=pattern, seed=seed, m=m, d=d,
                             ok=bool(len(bad) == 0 and xbad == 0), n_bad_rows=int(len(bad)), xla_vs_numpy_bad=xbad)
                    if len(bad):
                        r["bad_rows"] = [dict(row=int(b), live=bool(mask[b]), want_lane0=float(npr[b, 0]),
                                              got_lane0=float(got[b, 0]),
                                              n_bad_lanes=int((got[b].view(np.uint32) != npr[b].view(np.uint32)).sum()))
                                         for b in bad[:8]]
                    res.append(r)
    return {"mode": "tpu" if not interpret else "interpret",
            "label": "measured on TPU" if not interpret else "cpu-interpret (NOT TPU evidence)",
            "backend": jax.default_backend(), "jax": jax.__version__,
            "ok": all(r["ok"] for r in res), "n": len(res), "n_failed": sum(not r["ok"] for r in res), "cases": res}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="write the JSON report here")
    ap.add_argument("--d", type=int, default=8192, help="row width (real: H = 8192)")
    ap.add_argument("--dma", choices=("row", "tile", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args(argv)
    rep = run(d=a.d, dmas=("row", "tile") if a.dma == "all" else (a.dma,), seeds=a.seeds)
    txt = json.dumps(rep, indent=1)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        Path(a.out).write_text(txt)
    print(json.dumps({k: rep[k] for k in ("mode", "label", "ok", "n", "n_failed")}))
    for r in rep["cases"]:
        if not r["ok"]:
            print("FAILED", r, file=sys.stderr)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
