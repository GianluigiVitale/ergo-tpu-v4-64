"""Measure the per-layer-kind LOWERED reduce-precision counts of the production programs (audit 2026-12-03 #13,
programs.ROUNDING_PINS) on this CPU host: no TPU, no weights.

  --signature hlo         TINY config, kernels xla (Pallas interpret=True lowers identically; --kernels pallas checks)
  --signature pallas-tpu  REAL Ergo dims, production Pallas kernels, lowered for the TPU platform under the Mosaic
                          registry patch (scripts/tpu/lower_real.py): what the pod lowers, with the same JAX version

For every program kind (prefill, decode, score, check_replicas) and mxfp8_act in {true, false}: counts at 1..4 layers
(dense/local, moe/local x2, moe/global-NoPE), per-kind increments, consistency, and the pinned row (ok = equal).
Prints JSON; exit 1 when a pinned row differs or a kind is inconsistent. `--runtime '{"mxfp8_input_kernel": false}'`
measures a runtime knob's row (RuntimeConfig overrides; the pin key follows the knob). Since the 2026-12-04 glue-bundle
GO the defaults have the four bundle flags ON (input qdq kernel in effect with mxfp8_act and the Pallas MoE: key
field 6); pass them false for the old-path rows.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=32 \
        python scripts/rounding_pins.py --signature pallas-tpu [--kinds decode,prefill] [--out pins.json]
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=32")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KINDS = ("prefill", "decode", "score", "check_replicas")


def _cfg_mesh(signature: str, mxfp8_act: bool, kernels: str, model: str, runtime: dict | None = None):
    cfg, mesh, ctx, plat = _cfg_mesh0(signature, mxfp8_act, kernels, model)
    if runtime:                                         # --runtime-json: a lever flag (e.g. moe_row_gather)
        runtime = dict(runtime)
        kern = dict(runtime.pop("kernels", None) or {})
        rt = dataclasses.replace(cfg.runtime, kernels=dataclasses.replace(cfg.runtime.kernels, **kern), **runtime)
        cfg = dataclasses.replace(cfg, runtime=rt)
    return cfg, mesh, ctx, plat


def _cfg_mesh0(signature: str, mxfp8_act: bool, kernels: str, model: str):
    if signature == "hlo" and model in ("tiny", "small"):
        from ergo_tpu.synthetic.configs import SMALL
        from tests.model.helpers import make_mesh, tiny_config, tiny_dict
        kern = {"moe": kernels, "attn_decode": kernels, "attn_prefill": kernels}
        d = tiny_dict(4) if model == "tiny" else dict(SMALL, num_hidden_layers=4)
        cfg = tiny_config(d, (8, 4), kernels=kern, mxfp8_act=mxfp8_act)
        return cfg, make_mesh(cfg), contextlib.nullcontext, None
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tpu"))
    import lower_real as LR
    from ergo_tpu.kernels.mxfp4.kernel import tpu_v4_info
    cfg = LR.real_cfg(4, backend="xla" if signature == "hlo" else "pallas")
    cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, mxfp8_act=mxfp8_act))
    if signature == "hlo":                              # real dims, XLA kernels, lowered for this CPU host
        # interpret: the Pallas kernels that run with any MoE backend (runtime.plan_slots_kernel, default ON since the
        # 2026-12-04 glue-bundle GO) lower as plain HLO; a CPU host refuses a non-interpret pallas_call
        k = dataclasses.replace(cfg.runtime.kernels, interpret=True)
        cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, kernels=k))
        return cfg, LR.cpu_mesh(cfg), contextlib.nullcontext, None
    return cfg, LR.cpu_mesh(cfg), tpu_v4_info, ("tpu",)


def measure(signature: str, kinds=KINDS, mxfp8=(True, False), kernels: str = "xla", model: str = "tiny",
            runtime: dict | None = None) -> dict:
    from ergo_tpu.runtime import programs as pg
    out = {"signature": signature, "model": model, "runtime": runtime or {}, "rows": []}
    for act in mxfp8:
        cfg, mesh, ctx, platforms = _cfg_mesh(signature, act, kernels, model, runtime)
        for kind in kinds:
            t0 = time.perf_counter()
            with ctx():
                r = pg.rounding_series(cfg, mesh, kind, platforms=platforms, signature=signature)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            out["rows"].append(r)
            print(json.dumps(r), file=sys.stderr, flush=True)
    out["ok"] = all(r["ok"] is not False and not r["inconsistent"] for r in out["rows"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--signature", choices=("hlo", "pallas-tpu"), default="hlo")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--mxfp8", default="true,false")
    ap.add_argument("--kernels", choices=("xla", "pallas"), default="xla", help="hlo only: pallas = interpret=True")
    ap.add_argument("--model", choices=("tiny", "small", "real"), default=None,
                    help="hlo: TINY (top-k 4, default), SMALL or the real dims (top-k 8); pallas-tpu: always real")
    ap.add_argument("--runtime-json", "--runtime", dest="runtime_json", default=None,
                    help='RuntimeConfig overrides, e.g. {"mxfp8_input_kernel": true} or {"moe_row_gather": true, '
                         '"kernels": {"row_gather_dma": "tile"}}')
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    model = "real" if a.signature == "pallas-tpu" else (a.model or "tiny")
    res = measure(a.signature, tuple(a.kinds.split(",")), tuple(x == "true" for x in a.mxfp8.split(",")), a.kernels,
                  model, json.loads(a.runtime_json) if a.runtime_json else None)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
