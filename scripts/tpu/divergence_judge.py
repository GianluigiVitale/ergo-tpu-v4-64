"""L5 GO rule (d) (notes/serve-smoke-handover.md (unpublished)): post-hoc near-tie verification of every divergence a serve_smoke
`*_equality` check listed in `needs_near_tie_check`, by the GATES v2.3 judge (§6 batched vs solo, contract values
only): per item, the production score program on prompt + the common completion prefix; the sequential-baseline
token (want) AND the concurrent token (got) must each be agree / near tie (< reprefill_near_tie to the row's argmax;
the v1 gap < batched_solo_gap is also required), and every distinct got continuation must pass the per-sequence
re-prefill judge. Must-FAIL control: those got sequences shifted by one must each FAIL (undecided -> INVALID).
See gates.divergence_judge for the verdict (PASS / FAIL / INVALID).
run.json `gate`: divergence_items = the output of `scripts/tpu/l5_divergences.py prepare` (configs/
ladder_l5_divergences.json is the template; the preparer writes the complete --gate-json file).
Needs the model: a step of `ergo launch --mode gate:ladder --gate-json @<prepared file>` (every score program the
items need is in the startup set when the step has no `requires`, DR#6 / DR#15).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    return gates.divergence_judge(ctx)


def check_static(rt, spec: dict) -> int:
    """Preflight (no devices): divergence_items is a non-empty list of objects and every judgeable item fits
    max_seq. Items flagged `mismatch` by the preparer are allowed here (the gate records them; the run is INVALID)."""
    from ergo_tpu.runtime import gates
    items = spec.get("divergence_items")
    if not isinstance(items, list) or not items:
        raise ValueError("gate.divergence_items is missing or empty: run scripts/tpu/l5_divergences.py prepare and "
                         "launch with its output as --gate-json")
    for k, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValueError(f"divergence_items[{k}] is not an object")
        if gates.divergence_item_problems(it):
            continue
        if max(gates.divergence_lengths(it)) >= rt.max_seq:
            raise ValueError(f"divergence_items[{k}] ({it.get('source')}) needs >= max_seq {rt.max_seq} tokens")
    return len(items)


def preflight(run: dict) -> None:
    """worker.gate_preflight / ladder.preflight: a bad spec stops the run BEFORE the weight load."""
    from ergo_tpu.runtime.worker import runtime_config
    check_static(runtime_config(run or {}), dict((run or {}).get("gate") or {}))


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this gate runs with `spec` (AOT-compiled by the worker before READY; PLAN B5)."""
    from ergo_tpu.runtime import gates
    return gates.gate_programs(cfg, spec, "divergence_judge")


def main(argv: list[str] | None = None) -> int:
    print("divergence_judge needs the loaded model: prepare the items with scripts/tpu/l5_divergences.py prepare, "
          "then `ergo launch --mode gate:ladder --gate-json @<prepared file>` (notes/serve-smoke-handover.md (unpublished), "
          "GO (d) procedure)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
