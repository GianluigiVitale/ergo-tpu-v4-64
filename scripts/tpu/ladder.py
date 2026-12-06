"""Gate bundle (PLAN B5): several gates after ONE weight load, `ergo launch --mode gate:ladder --gate-json @FILE`.

run.json `gate` (the shared keys, e.g. prompts v2, are visible to every step):
  steps:          ["prefill_parity", "decode_parity", ...]   each = scripts/tpu/<step>.py with run_gate(ctx)
  requires:       {"decode_bench": "prefill_parity"}         step runs only if the named step has status PASS
                                                              (INVALID / FAIL / SKIPPED block it -> SKIPPED)
  step_overrides: {"decode_parity": {"n_new": 32}}            per-step gate keys (optional)
  requires_deferred: "block" (default) | "provisional"        audit A3 / plan-decisions-7: with gate.oracle "defer", a
                  required step that is INVALID ONLY because its oracle requests were deferred (result `deferred.
                  provisional_ok`: device-side checks ok, no compared unit failed, no hard cache miss) lets the
                  dependent run PROVISIONALLY: its result and summary entry carry `provisional` (kept only if the
                  deferred verdict of the required step, sealed by `oracle_precompute.py --todo`, is PASS).
                  Fail closed (review-fixes MED 1/2): only an ALLOWLIST of invalid reasons may be deferral-only
                  (PROVISIONAL_REASONS); a provisional dependent that PASSED is sealed INVALID ("provisional on
                  <need>", `provisional_status` = PASS), never PASS, and may itself unlock its own dependents only
                  provisionally (the note propagates). Nothing re-seals dependents after --todo: a PASS deferred
                  verdict re-runs them (or the maintainer reads `provisional_status` against it).

Each step: executor `_reset`, then `run_gate(ctx)` with its own gate spec, result written to
<run_dir>/gate-<step>.rank<r>.json; the ladder continues after a FAIL / INVALID step. A step that raises: rank 0
publishes an INVALID verdict for it (followers waiting in finish() are released), the remaining steps are recorded
NOT_RUN, the summary is written, and the exception propagates (worker error path, abort key): a half-run SPMD step
cannot be continued safely. Summary = gate-ladder.rank<r>.json (the worker writes it): status PASS only if every step
PASSED; FAIL if any step FAILED; else INVALID (docs/GATES.md §2).

Startup set (DR#6, DR#15): `startup_programs(cfg, spec)` = the programs of every step WITHOUT `requires` (the gating
steps); the worker AOT-compiles them with the startup set before READY. Steps with `requires` (MEAS) may live-compile
in gate mode. Programs compiled during a step are recorded per step (`live_compiled`); a gating step that
live-compiled shows up in `live_compiles_in_gating_steps` and that step is INVALID (review:0 #4). A step result with
`kind: "measurement"` (e.g. load_check) never satisfies `requires` (review:0 #7).
"""
from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True
RESERVED = ("steps", "requires", "step_overrides", "requires_deferred")
REQUIRES_DEFERRED = ("block", "provisional")
# the ONLY invalid reasons a deferral-only result may carry (gates.seal / prefill|decode_oracle_verdict texts):
# a deferred prompt, the short count it implies, and a control left undecided because nothing was compared
PROVISIONAL_REASONS = (re.compile(r"prompt len \d+: oracle deferred: "),
                       re.compile(r"n_compared \S+ != n_expected \S+$"),
                       re.compile(r"must-FAIL control did not fail \(control ok=None\)"))


def ladder_spec(run_or_spec: dict) -> dict:
    g = run_or_spec.get("gate") if "gate" in run_or_spec or "run_id" in run_or_spec else run_or_spec
    return dict(g or {})


def check_spec(spec: dict) -> tuple[list[str], dict[str, str]]:
    """-> (steps, requires); raises ValueError on an empty / duplicate step list, a nested ladder, or a `requires`
    naming an unknown or LATER step (the bundle is executed in list order)."""
    steps = [str(s) for s in spec.get("steps") or []]
    if not steps:
        raise ValueError("gate.steps is empty: nothing to run")
    if len(set(steps)) != len(steps):
        raise ValueError(f"gate.steps has duplicates: {steps}")
    if "ladder" in steps:
        raise ValueError("a ladder cannot contain itself")
    req = {str(k): str(v) for k, v in (spec.get("requires") or {}).items()}
    for k, v in req.items():
        if k not in steps:
            raise ValueError(f"gate.requires names {k!r}, which is not a step")
        if v not in steps or steps.index(v) >= steps.index(k):
            raise ValueError(f"gate.requires[{k!r}] = {v!r} must be an EARLIER step")
    unknown = sorted(set(spec.get("step_overrides") or {}) - set(steps))
    if unknown:
        raise ValueError(f"gate.step_overrides names unknown steps {unknown}")
    if str(spec.get("requires_deferred", "block")) not in REQUIRES_DEFERRED:
        raise ValueError(f"gate.requires_deferred {spec.get('requires_deferred')!r} not in {REQUIRES_DEFERRED}")
    return steps, req


def provisional_ok(res) -> bool:
    """A required step's result may satisfy `requires` provisionally: INVALID, its own `deferred.provisional_ok`, at
    least one deferred prompt, and EVERY invalid reason on the PROVISIONAL_REASONS allowlist (review-fixes MED 1: a
    passing shifted control, `ok is null`, a contract / live-compile / determinism reason or any new text blocks)."""
    from ergo_tpu.runtime import gates
    if not isinstance(res, dict) or gates.status_of(res) != gates.INVALID:
        return False
    if not (res.get("deferred") or {}).get("provisional_ok"):
        return False
    reasons = [str(r) for r in res.get("invalid_reasons") or []]
    if not any(PROVISIONAL_REASONS[0].match(r) for r in reasons):
        return False
    return all(any(p.match(r) for p in PROVISIONAL_REASONS) for r in reasons)


def step_spec(spec: dict, step: str) -> dict:
    out = {k: v for k, v in spec.items() if k not in RESERVED}
    out.update((spec.get("step_overrides") or {}).get(step) or {})
    return out


def load_steps(spec: dict) -> dict:
    """Import every step module now (fail fast before the weight load: worker calls `preflight`)."""
    from ergo_tpu.runtime.worker import load_gate
    steps, _ = check_spec(spec)
    return {s: load_gate(s) for s in steps}


def preflight(run: dict) -> None:
    """Import every step module AND run each step's own `preflight` on a run whose `gate` is that step's spec (shared
    keys + step_overrides), so a bad MEAS spec fails before the weight load instead of marking later steps NOT_RUN
    (review H1)."""
    spec = ladder_spec(run)
    mods = load_steps(spec)
    for step, mod in mods.items():
        fn = getattr(mod, "preflight", None)
        if callable(fn):
            try:
                fn(dict(run or {}, gate=step_spec(spec, step)))
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"step {step!r}: {e}") from e


def startup_programs(cfg, spec: dict) -> list[list]:
    """Union of the gating steps' programs ([kind, arg] keys); steps with `requires` are excluded (MEAS)."""
    steps, req = check_spec(spec)
    mods = load_steps(spec)
    keys: set[tuple] = set()
    for s in steps:
        fn = getattr(mods[s], "startup_programs", None)
        if s in req or not callable(fn):
            continue
        keys |= {tuple(k) for k in fn(cfg, step_spec(spec, s))}
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], -1 if k[1] is None else k[1]))]


def _compiled_programs(programs) -> set[str]:
    if programs is None:
        return set()
    out = set()
    for kind in ("prefill", "decode", "score"):
        for k, p in dict(getattr(programs, kind, None) or {}).items():
            if getattr(p, "compiled", None) is not None:
                out.add(f"{kind}_{k}")
    cr = getattr(programs, "check_replicas", None)
    if cr is not None and getattr(cr, "compiled", None) is not None:
        out.add("check_replicas")
    return out


def _write(ctx: dict, name: str, res: dict) -> None:
    from ergo_tpu.runtime.worker import run_paths
    d = Path(run_paths(ctx["run"])["run_dir"])
    d.mkdir(parents=True, exist_ok=True)
    (d / f"gate-{name}.rank{ctx.get('rank', 0)}.json").write_text(json.dumps(res, indent=1, default=str),
                                                                    encoding="utf-8")


def overall_status(statuses: list[str]) -> str:
    from ergo_tpu.runtime.gates import FAIL, INVALID, PASS
    if statuses and all(s == PASS for s in statuses):
        return PASS
    if any(s == FAIL for s in statuses):
        return FAIL
    return INVALID


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates, observe
    spec = gates.gate_spec(ctx)
    steps, req = check_spec(spec)
    mods = load_steps(spec)
    rank = ctx.get("rank", 0)
    summary: dict = {"steps": [], "requires": req}
    statuses: dict[str, str] = {}
    provisional: dict[str, bool] = {}   # step -> its result may satisfy `requires` provisionally (deferred oracle)
    allow_prov = str(spec.get("requires_deferred", "block")) == "provisional"
    live_gating: list[str] = []
    measurements: set[str] = set()      # review:0 #7: a `kind: measurement` result never satisfies `requires`
    error = None
    for i, step in enumerate(steps):
        entry: dict = {"step": step}
        need = req.get(step)
        prov = need is not None and allow_prov and provisional.get(need, False) and need not in measurements
        if need is not None and not prov and (statuses.get(need) != gates.PASS or need in measurements):
            statuses[step] = gates.SKIPPED
            got = "a measurement (not a gate verdict)" if need in measurements else statuses.get(need)
            entry.update(status=gates.SKIPPED, reason=f"requires {need} PASS, got {got}")
            res = {"gate": step, "status": gates.SKIPPED, "ok": None, "reason": entry["reason"]}
            _write(ctx, step, res)
            summary["steps"].append(entry)
            observe.log("ladder_step", step=step, status=gates.SKIPPED, reason=entry["reason"])
            continue
        sctx = dict(ctx, run=dict(ctx["run"], gate=step_spec(spec, step)))
        before = _compiled_programs(ctx.get("programs"))
        if ctx.get("executor") is not None:
            gates._reset(ctx["executor"])
        try:
            res = mods[step].run_gate(sctx)
        except Exception as e:  # noqa: BLE001  (recorded, verdict published, then re-raised below)
            error = e
            res = {"gate": step, "status": gates.INVALID, "ok": None, "error": repr(e),
                   "traceback": traceback.format_exc()[-4000:], "invalid_reasons": [f"step raised {e!r}"]}
            if rank == 0:
                gates.publish_verdict(sctx, step, res)
        st = gates.status_of(res)
        if isinstance(res, dict) and res.get("status") != st:
            res = dict(res, status=st, invalid_reasons=list(res.get("invalid_reasons") or [])
                       + ["step result carries no PASS/FAIL/INVALID status (not sealed by gates.finish)"])
        live = sorted(_compiled_programs(ctx.get("programs")) - before)
        if live and need is None:
            live_gating += [f"{step}:{p}" for p in live]
            # review:0 #4 (DR#6, DR#15): the startup set must cover the gating steps; a live compile inside one makes
            # the step INVALID (identical on every rank: the same programs compile everywhere)
            if st != gates.INVALID:
                st = gates.INVALID
                res = dict(res, status=st, ok=None, invalid_reasons=list(res.get("invalid_reasons") or [])
                           + [f"live compile in a gating step: {live} (startup set must cover it)"])
        if isinstance(res, dict) and res.get("kind") == "measurement":
            measurements.add(step)
        provisional[step] = provisional_ok(res)
        if prov:
            note = {"requires": need, "requires_status": statuses.get(need), "status_measured": st,
                    "reason": f"{need} INVALID only by deferred oracle requests: PROVISIONAL, kept only if the deferred "
                              f"{need} verdict (oracle_precompute.py --todo) is PASS"}
            res = dict(res, provisional=note) if isinstance(res, dict) else {"provisional": note}
            entry["provisional"] = note
            summary.setdefault("provisional_steps", []).append(step)
            if st == gates.PASS:
                # review-fixes MED 2: a provisional PASS is not a PASS (gate-<step>.json must not say PASS while the
                # deferred verdict is open); it unlocks its own dependents only provisionally (the note propagates)
                st = gates.INVALID
                res = dict(res, status=st, ok=None, provisional_status=gates.PASS,
                           invalid_reasons=list(res.get("invalid_reasons") or [])
                           + [f"provisional on {need} (deferred oracle verdict open)"])
                provisional[step] = True
        statuses[step] = st
        entry.update(status=st, live_compiled=live, n_compared=res.get("n_compared"),
                     n_expected=res.get("n_expected"), contract_sha=res.get("contract_sha"))
        _write(ctx, step, res)
        summary["steps"].append(entry)
        observe.log("ladder_step", step=step, status=st, live_compiled=live)
        if error is not None:
            for rest in steps[i + 1:]:
                statuses[rest] = gates.INVALID
                summary["steps"].append({"step": rest, "status": "NOT_RUN"})
            break
    summary["live_compiles_in_gating_steps"] = live_gating
    if live_gating:
        observe.log("ladder_live_compile", programs=live_gating, alarm=True)
    st = overall_status([statuses.get(s, gates.INVALID) for s in steps])
    summary.update(n_compared=sum(1 for s in steps if statuses.get(s) in (gates.PASS, gates.FAIL)),
                   n_expected=len(steps), ok=st == gates.PASS if st != gates.INVALID else None)
    sealed = gates.seal(ctx, "ladder", summary, kind="bundle")
    # the bundle verdict is fixed by the step statuses (identical on every rank: followers adopt rank 0's per step)
    sealed["status"] = st if not sealed["invalid_reasons"] or st == gates.FAIL else gates.INVALID
    sealed["ok"] = {gates.PASS: True, gates.FAIL: False, gates.INVALID: None}[sealed["status"]]
    if error is not None:
        _write(ctx, "ladder", sealed)       # the worker's own write never happens on the error path
        raise error
    return sealed


def main(argv: list[str] | None = None) -> int:
    print("ladder needs the loaded model: run it with `ergo launch --mode gate:ladder --gate-json @FILE` "
          "(see the module docstring for the gate keys)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
