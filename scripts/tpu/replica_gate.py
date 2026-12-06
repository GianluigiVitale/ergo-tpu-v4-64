"""L0b replica gate (DESIGN §9.2 L0b): psum / all_gather / psum_scatter+all_gather results are bitwise identical on
every participant, for each mesh axis (expert, feature, both) and payload size (default 32 B .. 32 MB). The copies
are compared on device after an all_gather of the result bits (pure data movement). Owner: group F.

Weight-free. Full pod: `ergo launch --mode gate:replica_gate` (run.json `gate.replica_sizes` overrides the sizes).
One host / CPU:  python scripts/tpu/replica_gate.py [--mesh 1,4] [--sizes 32,4096] [--out result.json]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = False


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.replica_gate(ctx)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", default=None, help="expert,feature (default: n/4,4 over this process's devices)")
    ap.add_argument("--sizes", default=None, help="payload bytes, comma separated")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from ergo_tpu.runtime import gates
    shape = tuple(int(x) for x in args.mesh.split(",")) if args.mesh else None
    sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else None
    res = gates.replica_gate(None, mesh=gates.standalone_mesh(shape), sizes=sizes)
    gates.write_result(args.out, res)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
