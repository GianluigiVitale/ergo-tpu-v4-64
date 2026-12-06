"""L1 rounding-point gate (DESIGN §5.3 / §9.2 L1): bf16 rounding points (`up()` / `rnd` = lax.reduce_precision)
survive XLA on this backend, numerically (probe values incl. RNE ties, `up(bf16(1 + 2^-12)) == 1`) and in the
compiled HLO (reduce-precision ops kept); records whether PLAIN f32->bf16->f32 convert pairs are folded (if so: keep
relying on up()/rnd, or set xla_flags=("--xla_allow_excess_precision=false",)). Owner: group F.

Weight-free. Standalone on one TPU host (or CPU):
    python scripts/tpu/rounding_gate.py [--out result.json]
Under the worker (adds the compiled prefill program's reduce-precision count): `ergo launch --mode gate:rounding_gate`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = False


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.rounding_gate(ctx)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from ergo_tpu.runtime import gates
    res = gates.rounding_gate(None)
    gates.write_result(args.out, res)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
