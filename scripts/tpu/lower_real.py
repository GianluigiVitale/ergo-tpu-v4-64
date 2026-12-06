"""Lower the REAL-size engine programs for TPU v4 from a CPU host (integration; no TPU, no weights, no data).

Builds F's programs (B's forward, C's MXFP4 kernel, D's attention kernels; production Pallas backends, interpret off)
for the real Ergo config (hidden 8192, 256 experts top-8, vocab 262144, ...) on a (8,4) mesh of fake CPU devices,
feeds abstract `ShapeDtypeStruct` weights / state / inputs, and lowers with `lowering_platforms=("tpu",)` under C's
`tpu_v4_info()` registry patch, so Pallas -> Mosaic MLIR emission and every shape at real dims is checked (NOT the
Mosaic layout / compile passes, which run inside libtpu: see aot_compile_kernels.py). Optionally compiles the
same program for CPU with XLA fallbacks (`--cpu-compile`) to read `compiled.memory_analysis()` per device.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=32 \
        python scripts/tpu/lower_real.py --layers 4 --program decode --n 1 [--cpu-compile]

All memory numbers printed here are ESTIMATES (analytic Config.hbm_report, or the CPU compiler's buffer assignment),
not TPU measurements.
"""
from __future__ import annotations

import argparse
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def real_cfg(layers: int | None, mesh_shape=(8, 4), backend: str = "pallas", **runtime):
    from ergo_tpu.config import Config, KernelConfig, ModelConfig, RuntimeConfig
    k = KernelConfig(moe=backend, attn_decode=backend, attn_prefill=backend, interpret=False)
    return Config(ModelConfig(), RuntimeConfig(mesh_shape=mesh_shape, num_layers_override=layers, kernels=k,
                                               **runtime))


def cpu_mesh(cfg):
    """(ME, MF) mesh of fake CPU devices with the synthetic v4-64 coords (feature axis = one host's 4 chips)."""
    import jax
    from ergo_tpu.runtime.mesh import build_mesh
    from tests.fixtures.topology import synthetic_coords, synthetic_host
    return build_mesh(cfg, jax.devices()[: cfg.chips], coords_fn=lambda d: synthetic_coords(d.id),
                      host_fn=lambda d: synthetic_host(d.id))


def abstract_args(cfg, mesh, progs, program: str, n: int):
    """Abstract (weights, state, input) for programs.prefill[n] / decode[n]."""
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from ergo_tpu.cache import kv as kvc
    from ergo_tpu.model.weights import weight_shapes, weight_specs
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.state import DecodeState

    is_spec = lambda x: isinstance(x, P)  # noqa: E731

    def sds_tree(shapes, specs):
        sp = jax.tree_util.tree_leaves(specs, is_leaf=is_spec)
        sh, tdef = jax.tree_util.tree_flatten(shapes)
        assert len(sp) == len(sh), (len(sp), len(sh))
        return jax.tree_util.tree_unflatten(
            tdef, [jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=NamedSharding(mesh, p)) for s, p in zip(sh, sp)])

    w = sds_tree(weight_shapes(cfg), weight_specs(cfg))
    kv = sds_tree(kvc.kv_shapes(cfg), kvc.kv_specs(cfg))
    B = cfg.runtime.batch_lanes
    r = lambda dt: pg._sds(mesh, (B,), dt)  # noqa: E731
    state = DecodeState(kv=kv, pos=r(np.int32), last_token=r(np.int32), live=r(np.bool_), generated=r(np.int32),
                        max_new=r(np.int32), temperature=r(np.float32), top_p=r(np.float32), seed=r(np.uint32),
                        thinking=r(np.bool_), think_len=r(np.int32))
    inp = pg.abstract_decode_input(cfg, mesh, n) if program == "decode" else pg.abstract_prefill_input(cfg, mesh, n)
    return w, state, inp


def build(cfg, mesh):
    import numpy as np
    from ergo_tpu.runtime.programs import build_programs
    special = np.zeros(cfg.model.vocab_size, bool)
    return build_programs(cfg, mesh, special, admit=False)


def lower_tpu(cfg, program: str = "decode", n: int = 1) -> dict:
    """Lower prefill[n] / decode[n] for TPU v4 at real dims. Returns {"ok", "lower_s", "hlo_chars", "mosaic_calls"}."""
    from ergo_tpu.kernels.mxfp4.kernel import tpu_v4_info
    mesh = cpu_mesh(cfg)
    progs = build(cfg, mesh)
    prog = (progs.decode if program == "decode" else progs.prefill)[n]
    args = abstract_args(cfg, mesh, progs, program, n)
    t0 = time.perf_counter()
    with tpu_v4_info():
        low = prog.jitted.trace(*args, prog.consts).lower(lowering_platforms=("tpu",))
        txt = low.as_text()
    return {"ok": True, "program": f"{program}_{n}", "layers": cfg.num_layers, "lower_s": time.perf_counter() - t0,
            "hlo_chars": len(txt), "mosaic_calls": txt.count("tpu_custom_call")}


def cpu_memory(cfg, program: str = "decode", n: int = 1) -> dict:
    """Compile the same program for CPU (XLA fallbacks, same shapes and shardings) -> per-device memory_analysis.
    interpret: a Pallas kernel that runs with any MoE backend (runtime.plan_slots_kernel, default ON since the
    2026-12-04 glue-bundle GO) lowers as plain HLO (a CPU host refuses a non-interpret pallas_call)."""
    xcfg = dataclasses.replace(cfg, runtime=dataclasses.replace(
        cfg.runtime, kernels=dataclasses.replace(cfg.runtime.kernels, moe="xla", attn_decode="xla",
                                                 attn_prefill="xla", interpret=True)))
    mesh = cpu_mesh(xcfg)
    progs = build(xcfg, mesh)
    prog = (progs.decode if program == "decode" else progs.prefill)[n]
    args = abstract_args(xcfg, mesh, progs, program, n)
    t0 = time.perf_counter()
    comp = prog.jitted.trace(*args, prog.consts).lower().compile()
    ma = comp.memory_analysis()
    out = {"compile_s": time.perf_counter() - t0, "available": ma is not None}
    try:   # collectives of the CPU-partitioned program (XLA fallbacks; the TPU compiler may combine differently)
        from ergo_tpu.runtime.hlo_checks import collective_summary, summarize
        out["collectives_cpu_partitioned"] = summarize(collective_summary(comp.as_text()))
    except Exception as e:  # noqa: BLE001  (diagnostic only)
        out["collectives_cpu_partitioned"] = f"unavailable: {e!r}"[:200]
    if ma is not None:
        for f in ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes",
                  "generated_code_size_in_bytes"):
            out[f] = int(getattr(ma, f, 0) or 0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layers", type=int, default=4, help="num_layers_override (64 = full model)")
    ap.add_argument("--program", choices=("decode", "prefill"), default="decode")
    ap.add_argument("--n", type=int, default=1, help="decode bucket b or prefill chunk Cp")
    ap.add_argument("--mesh", default="8,4")
    ap.add_argument("--cpu-compile", action="store_true", help="also compile for CPU and print memory_analysis")
    a = ap.parse_args(argv)
    mesh_shape = tuple(int(x) for x in a.mesh.split(","))
    cfg = real_cfg(a.layers if a.layers < 64 else None, mesh_shape)
    rep = cfg.hbm_report()
    res = {"tpu_lowering": lower_tpu(cfg, a.program, a.n),
           "hbm_report_estimate_per_chip": {k: rep[k] for k in rep if k in
                                            ("weights_total", "kv_local", "kv_global", "rope_table", "total")}}
    if a.cpu_compile:
        res["cpu_memory_analysis_per_device"] = cpu_memory(cfg, a.program, a.n)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
