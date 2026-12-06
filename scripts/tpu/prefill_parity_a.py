"""cp2 paired L3 arm (notes/cp256-handover.md (unpublished) "PRE-REGISTERED cp2"): the same L3 prefill_parity as
scripts/tpu/prefill_parity.py, but every score / prefill call plans with `gate.prefill_chunks_arm` (REQUIRED here: the A
arm's chunk set, a subset of runtime.prefill_chunks, e.g. [1024] inside a [1024, 256] run, so no extra program), and
the result + its deferred oracle items are filed under "prefill_parity_a". The oracle rows depend only on the prompt,
so the deferred todo adds no oracle sequence; `oracle_precompute.py --todo` / `--merge-shards` seals both arms and the
paired verdict `prefill_pair` (gates.prefill_pair_verdict).

Ladder use (configs/ladder_cp2.json): "steps": ["prefill_parity", "prefill_parity_a", "decode_parity"],
"step_overrides": {"prefill_parity_a": {"prefill_chunks_arm": [1024]}}.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True
NAME = "prefill_parity_a"


def preflight(run: dict) -> None:
    from ergo_tpu.runtime import gates
    arm = (run.get("gate") or {}).get(gates.PAIR_ARM_KEY)
    if not isinstance(arm, (list, tuple)) or not arm or not all(isinstance(c, int) and c > 0 for c in arm):
        raise ValueError(f"{NAME} needs gate.{gates.PAIR_ARM_KEY} = a non-empty list of positive chunk sizes "
                         f"(a subset of runtime.prefill_chunks), got {arm!r}")


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    preflight(ctx["run"])
    return gates.prefill_parity(ctx, name=NAME)


def startup_programs(cfg, spec: dict) -> list[list]:
    """The A arm's programs (a subset of the runtime's prefill / score programs; AOT-compiled before READY)."""
    from ergo_tpu.runtime import gates
    return gates.gate_programs(cfg, spec, NAME)


def main(argv: list[str] | None = None) -> int:
    print(f"{NAME} needs the loaded model: run it as a ladder step (configs/ladder_cp2.json)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
