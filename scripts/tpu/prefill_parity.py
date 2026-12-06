"""L3 prefill parity (DESIGN §9.2 L3, docs/GATES.md §5): the production `score` program vs the oracle rows on each
prompt (prompts v2: 65/987/1030/2100/70): p90 |dlogprob(target)| < BAR = max(0.1, 1.5 F), top-1 agree-or-near-tie >=
0.95, position-bucket rule, determinism; check_replicas identical; prefill health. Fail closed (n_compared, must-FAIL
control, contract_sha). run.json `gate`: prefill_prompts | prefill_lengths, determinism, oracle_cache.

Needs the model: `ergo launch --mode gate:prefill_parity` (every rank runs the device programs; rank 0 runs the oracle and
publishes the verdict; result JSON in the run dir). Owner: group F.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.prefill_parity(ctx)


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this gate runs with `spec` (AOT-compiled by the worker before READY; PLAN B5)."""
    from ergo_tpu.runtime import gates
    return gates.gate_programs(cfg, spec, "prefill_parity")


def main(argv: list[str] | None = None) -> int:
    print("prefill_parity needs the loaded model: run it with `ergo launch --mode gate:prefill_parity` "
          "(see the module docstring for run.json 'gate' options)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
