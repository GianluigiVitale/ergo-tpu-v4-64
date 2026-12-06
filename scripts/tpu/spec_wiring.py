"""G-S0 wiring on real weights (SPEC-DECODE §8 / §9 S3, docs/GATES.md v2.2 §9), startup phase: no compile.

Acceptance per draft position (P(tau >= k)) and mean accepted drafts per round of the production spec_decode[1] (the
launch K, 7 for S3) over `wiring_prompts` (8) prompts picked evenly from `gate.spec_prompts`, `wiring_n_new` (256)
tokens each; the §3 collective census of the compiled spec_decode[1] / decode[1] against
`programs.spec_collective_table` (launch with `compile_census_skip: ["collectives"]` so a merged-collective
mismatch FAILS this check instead of killing the launch; `census.suggested_collective_table` is then the override).
The other §8 variants and the one-block dump run in gate:spec_wiring_variants (admission-prone: last in a ladder,
DONT-REPEAT #40).

  ergo launch --mode gate:spec_wiring --spec-json '{"enabled":true,"k":7}' --gate-json @configs/ladder_spec_s3.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True
PHASE = "startup"


def preflight(run: dict) -> None:
    if not (run.get("spec") or {}).get("enabled"):
        raise ValueError("spec_wiring needs --spec-json '{\"enabled\":true,\"k\":7}'")
    if not (run.get("gate") or {}).get("spec_prompts"):
        raise ValueError("gate.spec_prompts is empty (scripts/make_gate_prompts.py --spec-prompts 21)")


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import spec_gates
    return spec_gates.spec_wiring(ctx, phase=PHASE, name=Path(__file__).stem)


def startup_programs(cfg, spec: dict) -> list[list]:
    """prefill chunks of the wiring prompts + spec_decode[1] (already in the spec startup set)."""
    import numpy as np
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    ps = spec.get("spec_prompts") or []
    k = int(spec.get("wiring_prompts", 8))
    if len(ps) > k:
        ps = [ps[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(ps) - 1, k)})]
    keys = {("spec_decode", 1)}
    for p in ps:
        keys |= {("prefill", c) for c, _ in plan_prompt_chunks(len(p), cfg.runtime)}
    return [list(x) for x in sorted(keys)]


def main(argv: list[str] | None = None) -> int:
    print("spec_wiring needs the loaded model: run it with `ergo launch --mode gate:spec_wiring --spec-json ...`",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
