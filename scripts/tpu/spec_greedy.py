"""G-S1 (TPU) + G-S3 of SPEC-DECODE §8 under docs/GATES.md v2.2 §9 (stage S3).

Every prompt of `gate.spec_prompts` (21 real prompts, scripts/make_gate_prompts.py --spec-prompts 21) is generated
greedy for `n_new` (512) tokens by the production prefill + spec_decode[1] (the launch K); every spec token is then
scored on the SAME prefix by the production score program (prefill path) and by a teacher-forced one-row decode-step
replay (decode path); at 8 anchors per prompt the verify-shaped (K+1)-row forward is compared with the one-row steps
on identical state (G-S3). The ordinary decode[1] free-running run is report-only (DR#14).

run.json `gate`: spec_prompts, n_new (512), gs3_every (64), gs3_count (8), gs3_anchors ({prompt index: [j]}),
free_running (true), max_prompts, gs1_lanes (1; track multilane-spec G-S1 multi-lane: b > 1 generates the prompts b
at a time in spec_decode[b] at the engine's K = spec.k_call(b, ctx), each stream judged by the same re-prefill judge
and bars; configs/ladder_spec_2lane.json). Per-token detail: <run_dir>/spec_greedy_tokens.npz (rows: token, gap_prefill,
gap_decode, class). Needs the model and spec on:
  ergo launch --mode gate:spec_greedy --spec-json '{"enabled":true,"k":7}' --gate-json @configs/ladder_spec_s3.json
(or as a step of gate:ladder, configs/ladder_spec_s3.json).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True


def preflight(run: dict) -> None:
    """Before the 94 GB load: spec on, prompts present, every anchor / generation fits max_seq."""
    spec = dict(run.get("gate") or {})
    if not (run.get("spec") or {}).get("enabled"):
        raise ValueError("spec_greedy needs --spec-json '{\"enabled\":true,...}'")
    ps = spec.get("spec_prompts")
    if not ps:
        raise ValueError("gate.spec_prompts is empty (scripts/make_gate_prompts.py --spec-prompts 21)")
    lanes = int(spec.get("gs1_lanes", 1))
    lb = [int(b) for b in (run.get("spec") or {}).get("lane_buckets") or [1]]
    if lanes > 1 and lanes not in lb:
        raise ValueError(f"gate.gs1_lanes {lanes} needs spec.lane_buckets with it (got {lb}): "
                         "--spec-json @configs/spec_2lane.json")


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import spec_gates
    return spec_gates.spec_greedy(ctx)


def startup_programs(cfg, spec: dict) -> list[list]:
    """prefill chunks of every prompt, score chunks of every prompt + 1..n_new tokens (both scorer passes), the
    smallest decode bucket (replay prefill / free-running). spec_decode[1] is in the spec startup set already;
    the replay programs are gate-only (compiled in the step, admission recorded)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    rt = cfg.runtime
    keys: set[tuple] = {("decode", min(rt.decode_lane_buckets)), ("spec_decode", 1)}
    n_new = int(spec.get("n_new", 512))
    ps = spec.get("spec_prompts") or []
    for p in ps[: int(spec.get("max_prompts", 10 ** 6))]:
        n = len(p)
        keys |= {("prefill", c) for c, _ in plan_prompt_chunks(n, rt)}
        for m in range(n + 1, min(n + n_new, rt.max_seq) + 1):
            keys |= {("score", c) for c, _ in plan_prompt_chunks(m, rt)}
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], -1 if k[1] is None else k[1]))]


def main(argv: list[str] | None = None) -> int:
    print("spec_greedy needs the loaded model: run it with `ergo launch --mode gate:spec_greedy --spec-json ...` "
          "(see the module docstring)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
