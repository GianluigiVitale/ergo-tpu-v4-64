"""Mid-bucket batched == solo (audit 2026-12-03 #1, serve-buckets preset): greedy decode of k live lanes in decode
bucket b equals each prompt decoded solo in the smallest bucket, near ties excused (contract batched_solo_gap, the
same rule as L4's batched == solo). Default checks (b, k): (5, 2) (5, 5) (8, 6) (8, 8) = the fewest live lanes that
choose each bucket (dead padded lanes) and the full bucket. Device-only, no oracle (L4 owns token correctness);
must-FAIL control = a shifted solo token must exceed the gap bar.
docs/GATES.md v2.3 (`reprefill_top1` set): every lane is judged token by token on its own prefix by the re-prefill
judge (production score program; G-S1 classes and binomial BAD count, pooled over all checks); the first divergence
from solo is report-only; the control is the solo sequences shifted by one under the same judge (must FAIL).
run.json `gate`: decode_prompts | decode_prompt_len, n_new (64), buckets ([5, 8]) | lane_checks [[b, k], ...].

Needs the model: a step of `ergo launch --mode gate:ladder --gate-json @configs/ladder_buckets.json` (the decode
programs of every checked bucket are in the startup set when the step has no `requires`, DR#6 / DR#15).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.bucket_parity(ctx)


def check_static(rt, spec: dict) -> list[tuple[int, int]]:
    """Preflight (no devices): lane checks resolve, every bucket fits batch_lanes, prompts fit max_seq."""
    from ergo_tpu.runtime import gates
    checks = gates.bucket_lane_checks(spec, rt.decode_lane_buckets)
    for b, _ in checks:
        if not 1 <= b <= rt.batch_lanes:
            raise ValueError(f"bucket {b} outside [1, batch_lanes {rt.batch_lanes}]")
    prompts = spec.get("decode_prompts") or []
    if prompts and max(len(p) for p in prompts) >= rt.max_seq:
        raise ValueError(f"a decode prompt has >= max_seq {rt.max_seq} tokens")
    if int(spec.get("n_new", 64)) < 2:
        raise ValueError("n_new must be >= 2 (the must-FAIL control needs two solo tokens)")
    return checks


def preflight(run: dict) -> None:
    """worker.gate_preflight / ladder.preflight: a bad spec stops the run BEFORE the weight load."""
    from ergo_tpu.runtime.worker import runtime_config
    check_static(runtime_config(run or {}), dict((run or {}).get("gate") or {}))


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this gate runs with `spec` (AOT-compiled by the worker before READY; PLAN B5)."""
    from ergo_tpu.runtime import gates
    return gates.gate_programs(cfg, spec, "bucket_parity")


def main(argv: list[str] | None = None) -> int:
    print("bucket_parity needs the loaded model: run it with `ergo launch --mode gate:ladder --gate-json "
          "@configs/ladder_buckets.json` (see the module docstring for the gate keys)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
