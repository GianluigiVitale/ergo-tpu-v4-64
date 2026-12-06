"""L4 decode parity (DESIGN §9.2 L4): on-device greedy decode (64 tokens) == oracle teacher-forced argmax
under the same strict-thinking mask (a prompt ending in ctrl1 is included), near ties excused; decode == re-prefill
(score argmax); batched (largest lane bucket) == solo (smallest bucket).
run.json `gate`: decode_prompts | decode_prompt_len, n_new, batch_lanes.

Needs the model: `ergo launch --mode gate:decode_parity` (every rank runs the device programs; rank 0 runs the oracle and
publishes the verdict; result JSON in the run dir). Owner: group F.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.decode_parity(ctx)


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this gate runs with `spec` (AOT-compiled by the worker before READY; PLAN B5)."""
    from ergo_tpu.runtime import gates
    return gates.gate_programs(cfg, spec, "decode_parity")


def main(argv: list[str] | None = None) -> int:
    print("decode_parity needs the loaded model: run it with `ergo launch --mode gate:decode_parity` "
          "(see the module docstring for run.json 'gate' options)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
