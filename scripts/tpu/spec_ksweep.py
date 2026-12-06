"""K sweep of the DSpark spec round (audit 2026-12-03 #14; SPEC-DECODE §9 S5), measurement: ONE launch picks K.

For K in `ksweep_ks` (4, 5, 7): spec_decode[1] (the launch K is the startup program, the others compile lazily in
gate mode; a failed admission is recorded, never raised), acceptance L_K = E[tau + 1] over 8 spec prompts x 256
tokens per temperature, and the in-program round cost T_round(K) by a least-squares slope over n_rounds, interleaved
with the ordinary decode[1] step slope T_step on the same restored prefix. Decision: argmax_K L_K / T_round(K) at the
decision temperature (fit R^2 >= 0.99 on every K, else the r1 verify-cost prior at R = K + 1: K4 R5 1.54 [M] /
K5 R6 1.61 [E] / K7 R8 1.75 [M] x b1, verify-only, no draft cost, so it leans to a larger K; never a PASS); reported: speedup L T_step / T_round, break-even L = T_round / T_step (SpecConfig.break_even seed), the
audit's derived L_K = E[min(tau_7, K) + 1] from the K=7 greedy histogram, `recommended_spec_json`.
Driver: ergo_tpu/runtime/spec_gates_s5.spec_ksweep (gate keys in its docstring). Put it LAST in a ladder (lazy
compiles; DONT-REPEAT #40):
  ergo launch --mode gate:ladder --spec-json '{"enabled":true,"k":7,"sampling":true}' \
      --gate-json @configs/ladder_spec_s4.json --runtime-json '{"compile_census_skip":["kv_copy","collectives"]}'
Greedy only (no S4): --spec-json '{"enabled":true,"k":7}' --gate-json @configs/ladder_spec_ksweep.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def preflight(run: dict) -> None:
    sp = run.get("spec") or {}
    if not sp.get("enabled"):
        raise ValueError("spec_ksweep needs --spec-json '{\"enabled\":true,\"k\":7}'")
    g = dict(run.get("gate") or {})
    if not g.get("spec_prompts"):
        raise ValueError("gate.spec_prompts is empty (scripts/make_gate_prompts.py --spec-prompts 21)")
    ks = [int(k) for k in g.get("ksweep_ks", [4, 5, 7])]
    block = int(sp.get("block_size", 8))
    if not ks or any(not 1 <= k <= min(block, 8) for k in ks):
        raise ValueError(f"gate.ksweep_ks {ks}: each K in [1, min(block_size, 8)] (K = 8 needs the m=16 tile, [U])")
    temps = [float(t) for t in g.get("ksweep_temperatures", [0.0, 1.0])]
    dec = g.get("ksweep_decision_temperature")
    if dec is not None and float(dec) > 0 and not sp.get("sampling"):
        raise ValueError("ksweep_decision_temperature > 0 needs spec.sampling true")
    if dec is not None and float(dec) not in temps:
        raise ValueError(f"ksweep_decision_temperature {dec} not in ksweep_temperatures {temps}")
    if len(g.get("ksweep_timing_rounds", [2, 8])) < 2 or len(g.get("ksweep_timing_steps", [2, 8])) < 2:
        raise ValueError("the slope needs >= 2 distinct n_rounds / n_steps")


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import spec_gates_s5
    return spec_gates_s5.spec_ksweep(ctx)


def startup_programs(cfg, spec: dict) -> list[list]:
    """prefill chunks of the sweep prompts, decode[1] (the step slope), spec_decode[1] at the launch K."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    from ergo_tpu.runtime.spec_gates_s5 import _spread
    rt = cfg.runtime
    ps = spec.get("spec_prompts") or []
    keys: set[tuple] = {("decode", min(rt.decode_lane_buckets)), ("spec_decode", 1)}
    for i in _spread(ps, int(spec.get("ksweep_prompts", 8))):
        keys |= {("prefill", c) for c, _ in plan_prompt_chunks(len(ps[i]), rt)}
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], -1 if k[1] is None else k[1]))]


def main(argv: list[str] | None = None) -> int:
    print("spec_ksweep needs the loaded model: run it with `ergo launch --mode gate:spec_ksweep --spec-json ...` or as "
          "the last step of gate:ladder (configs/ladder_spec_s4.json)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
