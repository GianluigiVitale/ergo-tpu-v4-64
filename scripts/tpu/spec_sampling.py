"""G-S5 of SPEC-DECODE §8 under docs/GATES.md v2.6 §9 (stage S4 on TPU): lossless sampling of the production
spec_decode[1] with `spec.sampling` (block verification), T = 1, top_p 0.99, strict thinking.

(1) first-token law (GATES v2.10, pre-registered before any v2.9 / v2.10 run): 2 law prompts x 2000 seeds at each
    `law_temperatures` (configs/ladder_spec_s4.json: 1.0 and 0.7), spec_decode[1] one round and decode[1] two steps
    from the same restored prefix, both as gate-only probe builds that also return the logit rows the tokens were
    drawn from; Monte-Carlo-calibrated goodness of fit (exact multinomial null, Cochran bins) of y_1 vs the drawing
    row's own law (spec: verify row 0; ordinary: decode step 0) and of y_2 | y_1 = v* (verify row 1 / the next call's
    row 0; decode step 1), p > spec_s5_chi2_p (1e-3); hard FAIL on a zero-probability token or an empty call;
    TV(P_v, P_d) <= the recorded-noise bound; probe == production (agreement 1.0); draft independence on every seed
    (checksums) with >= 2 distinct drafts among the bitwise checks; a device power control (calibrated lane-temperature
    mutant) must FAIL;
(2) mean target logprob of 16 prompts x 512 sampled tokens, spec vs ordinary, paired by prompt, within
    spec_s5_se (2) SE (reports `detectable` = 2 SE); (3) residual fallback 0, health, n_compared == n_expected.
    Controls must FAIL.
Driver: ergo_tpu/runtime/spec_gates_s5.spec_sampling (gate keys in its docstring). Needs the model, spec + sampling:
  ergo launch --mode gate:ladder --spec-json '{"enabled":true,"k":7,"sampling":true}' \
      --gate-json @configs/ladder_spec_s4.json --runtime-json '{"compile_census_skip":["kv_copy","collectives"]}'
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def preflight(run: dict) -> None:
    """Before the weight load: spec + sampling on, prompts present, the law prompt indices exist."""
    sp = run.get("spec") or {}
    if not sp.get("enabled") or not sp.get("sampling"):
        raise ValueError("spec_sampling needs --spec-json '{\"enabled\":true,\"k\":<K>,\"sampling\":true}'")
    g = dict(run.get("gate") or {})
    ps = g.get("spec_prompts")
    if not ps:
        raise ValueError("gate.spec_prompts is empty (scripts/make_gate_prompts.py --spec-prompts 21)")
    lp = g.get("law_prompts", 2)
    if isinstance(lp, list) and any(not 0 <= int(i) < len(ps) for i in lp):
        raise ValueError(f"gate.law_prompts {lp} outside the {len(ps)} spec prompts")
    lt = g.get("law_temperatures")
    if lt is not None and (not isinstance(lt, list) or not lt or any(not 0.0 < float(t) <= 2.0 for t in lt)):
        raise ValueError(f"gate.law_temperatures {lt!r}: a non-empty list of temperatures in (0, 2]")
    if int(g.get("law_seeds", 2000)) < 100:
        raise ValueError("gate.law_seeds < 100: the chi^2 bins would be empty")
    if int(g.get("law_logit_checks", 16)) < 2:      # GATES v2.10 (6): 1 makes the bitwise check vacuous, 0 crashed
        raise ValueError("gate.law_logit_checks < 2: the draft-independence check would be vacuous")
    if int(g.get("law_agree_seeds", 200)) < 1:      # v2.10 (3): probe == production is barred, never skipped
        raise ValueError("gate.law_agree_seeds < 1: probe agreement is barred (GATES v2.10)")
    if int(g.get("law_power_seeds", 1000)) < 100:   # v2.10 (g): the device power control (resample-on-reject)
        raise ValueError("gate.law_power_seeds < 100: the power control could not be calibrated")
    if int(g.get("law_alternates", 3)) < 0:         # v2.10 (f): degenerate-law alternates
        raise ValueError("gate.law_alternates < 0")


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import spec_gates_s5
    return spec_gates_s5.spec_sampling(ctx)


def startup_programs(cfg, spec: dict) -> list[list]:
    """prefill chunks of the law + logprob prompts, score chunks of every logprob prompt + 1..lp_new tokens (both
    arms and the control pass), decode[1] and spec_decode[1] (in the spec startup set already)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    from ergo_tpu.runtime.spec_gates_s5 import _spread
    rt = cfg.runtime
    ps = spec.get("spec_prompts") or []
    keys: set[tuple] = {("decode", min(rt.decode_lane_buckets)), ("spec_decode", 1)}
    lp = spec.get("law_prompts", 2)
    law = [int(i) for i in lp] if isinstance(lp, list) else _spread(ps, int(lp))
    lpi = _spread(ps, int(spec.get("lp_prompts", 16)))
    n_new = int(spec.get("lp_new", 512))
    for i in set(law) | set(lpi):
        keys |= {("prefill", c) for c, _ in plan_prompt_chunks(len(ps[i]), rt)}
    for i in lpi:
        n = len(ps[i])
        for m in range(n + 1, min(n + n_new, rt.max_seq) + 1):
            keys |= {("score", c) for c, _ in plan_prompt_chunks(m, rt)}
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], -1 if k[1] is None else k[1]))]


def main(argv: list[str] | None = None) -> int:
    print("spec_sampling needs the loaded model: run it with `ergo launch --mode gate:spec_sampling --spec-json ...` "
          "or as a step of gate:ladder (configs/ladder_spec_s4.json)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
