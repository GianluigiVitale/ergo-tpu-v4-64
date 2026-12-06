"""CPU-oracle certification of the mid decode buckets (notes/bucket-oracle-handover.md (unpublished), run `bko`): the lane checks of
bucket_parity ((b, k) = bucket b with k live lanes, same prompts, same lane -> prompt map), but every batched lane's
generated tokens are judged by the CPU oracle (teacher-forced greedy check, the L4 oracle part of decode_parity with
the run's contract values: gates.bucket_oracle_verdict, GATES §6 bucket_oracle; identical lanes are one sequence, the
pooled BAD count is over distinct oracle rows). Must-FAIL control: each sequence's tokens shifted by one vs the same
oracle rows. An oracle miss or deferral is INVALID, never PASS.
Opt-in: a separate ladder step; bucket_parity (the re-prefill judge) and every program are unchanged when it is not
listed. With gate.oracle = "defer" every lane is one oracle_todo.json item (gate "bucket_oracle"); the sharded oracle
(scripts/oracle_precompute.py --todo --shard i/n, then --merge-shards) seals it like decode_parity.
run.json `gate`: decode_prompts | decode_prompt_len, n_new (64), buckets ([5, 8]) | lane_checks [[b, k], ...], oracle.

Needs the model: a step of `ergo launch --mode gate:ladder --gate-json @configs/ladder_bucket_oracle.json`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.bucket_oracle(ctx)


def check_static(rt, spec: dict) -> list[tuple[int, int]]:
    """Preflight (no devices): the same static checks as bucket_parity (lane checks, buckets, prompt lengths)."""
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("bucket_parity").check_static(rt, spec)


def preflight(run: dict) -> None:
    """worker.gate_preflight / ladder.preflight: a bad spec stops the run BEFORE the weight load."""
    from ergo_tpu.runtime.worker import runtime_config
    check_static(runtime_config(run or {}), dict((run or {}).get("gate") or {}))


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this gate runs with `spec` (AOT-compiled by the worker before READY; PLAN B5)."""
    from ergo_tpu.runtime import gates
    return gates.gate_programs(cfg, spec, "bucket_oracle")


def main(argv: list[str] | None = None) -> int:
    print("bucket_oracle needs the loaded model: run it with `ergo launch --mode gate:ladder --gate-json "
          "@configs/ladder_bucket_oracle.json` (see the module docstring for the gate keys)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
