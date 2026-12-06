"""Hot-expert replica micro-check: the decode C2 route_psum all-reduce gives the same bits whichever expert row owns
a route (gates.owner_row_psum). With replicas the owner row of a route depends on the other live lanes of the step,
so this is the batch-invariance precondition of placement v2 under chip_psum_impl "flat". Weight-free.

Full pod (same runtime json as the C arm, before any C parity gate):
  ergo launch --mode gate:owner_row_psum --runtime-json '{"expert_placement": ...}'
  (run.json `gate.owner_row_shapes` overrides the production payloads [rows, K+1, H]).
One host / CPU:  python scripts/tpu/owner_row_psum.py [--mesh 8,4] [--impl flat] [--shapes 1x9x8192,16x9x8192]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = False


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.owner_row_psum(ctx)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", default=None, help="expert,feature (default: n/4,4 over this process's devices)")
    ap.add_argument("--impl", default="flat", help="RuntimeConfig.chip_psum_impl")
    ap.add_argument("--shapes", default=None, help="rows x (K+1) x H payloads, comma separated (default: production)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from ergo_tpu.config import Config, ModelConfig, RuntimeConfig
    from ergo_tpu.runtime import gates
    shape = tuple(int(x) for x in args.mesh.split(",")) if args.mesh else None
    mesh = gates.standalone_mesh(shape)
    rt = RuntimeConfig(chip_psum_impl=args.impl, mesh_shape=tuple(mesh.devices.shape))
    cfg = Config(model=ModelConfig(), runtime=rt)
    shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",")] if args.shapes else None
    res = gates.owner_row_psum(None, mesh=mesh, cfg=cfg, shapes=shapes)
    gates.write_result(args.out, res)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
