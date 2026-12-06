"""Load knobs (run.json `model.load`): names, types, limits and the cross-knob rules, JAX-free.

`ergo launch --mode gate:load_check --dry-run` and the worker's gate preflight check EVERY sweep entry with these
functions before any read (audit #6 review: a typo or a bad combination in a late sweep entry must not cost the pod time
of the earlier configs). `loader.load.load_weights` applies the same rules (fail closed).
"""
from __future__ import annotations

from typing import Any, Mapping

LOAD_KNOBS = {"threads": int, "max_inflight_gb": float, "max_inflight_bytes": int, "prefetch_groups": int,
              "reads_only": bool, "read_procs": int, "local_checks": bool, "check_window": int, "host_threads": int}
# load_weights defaults of the knobs that take part in a cross-knob rule
DEFAULTS = {"threads": 32, "read_procs": 0, "local_checks": False, "check_window": 1, "host_threads": 0}
# Production `model.load` written by `ergo launch` when no --load-json is given (any --load-json, also '{}', replaces it;
# gate:load_check sweeps are unaffected). Adopted from ld1-20261203-214522 (D1 outcome (a): read_procs 32 with threads
# 32; D2: local_checks + host_threads 16; check_window 2 rejected) and confirmed by the full 64-layer load of
# diag2-20261203-222302: wall 81 s on every rank (9.28 GB/s aggregate) vs ~9 min before, LD2 bar <= 150 s; prefill
# parity numbers bit-identical to diag1 (same weights). DEFAULTS above stay the load_weights / sweep baseline.
PRODUCTION_LOAD = {"threads": 32, "read_procs": 32, "local_checks": True, "host_threads": 16}
# local_checks: hosts may run up to check_window groups ahead of their own resolved device checks. The pending entries
# are tiny (host ints + a uint32 vector per leaf); the HBM cost is dispatched-but-unfinished device work (device_put,
# bitsum and repack of up to check_window groups: the raw expert inputs are freed only when their programs finish, PjRt
# deferred free), <= ~0.39 GB/chip raw experts per extra group [E] vs ~8 GB/chip free during the load.
MAX_CHECK_WINDOW = 4
MAX_HOST_THREADS = 64       # host RAM: a finite check holds ~2 block-sized temporaries per thread (DONT-REPEAT #8)
MAX_READ_PROCS = 64         # host RAM: ~0.1 GB imports + up to 2 x 64 MiB per reader process [E]


def type_problems(knobs: Mapping[str, Any]) -> list[str]:
    """Unknown keys, wrong types, non-positive numbers (the rules of loader.load.load_kwargs)."""
    out = []
    if "max_inflight_gb" in knobs and "max_inflight_bytes" in knobs:
        out.append("give max_inflight_gb or max_inflight_bytes, not both")
    for k, v in knobs.items():
        if k not in LOAD_KNOBS:
            out.append(f"unknown load knob {k!r} (known: {sorted(LOAD_KNOBS)})")
        elif LOAD_KNOBS[k] is bool:
            if not isinstance(v, bool):
                out.append(f"load knob {k}={v!r} must be true/false")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            out.append(f"load knob {k}={v!r} must be a positive number")
    return out


def combination_problems(*, threads: Any = DEFAULTS["threads"], read_procs: Any = 0, local_checks: Any = False,
                         check_window: Any = 1, host_threads: Any = 0) -> list[str]:
    """Cross-knob rules (values as load_weights receives them; None = the default)."""
    threads = int(threads if threads is not None else DEFAULTS["threads"])
    read_procs, host_threads = int(read_procs or 0), int(host_threads or 0)
    check_window = int(check_window if check_window is not None else 1)
    out = []
    if read_procs < 0 or read_procs > MAX_READ_PROCS:
        out.append(f"read_procs={read_procs} outside [0, {MAX_READ_PROCS}]")
    if host_threads < 0 or host_threads > MAX_HOST_THREADS:
        out.append(f"read_procs={read_procs} / host_threads={host_threads} (max {MAX_HOST_THREADS}) out of range")
    if not 1 <= check_window <= MAX_CHECK_WINDOW:
        out.append(f"check_window={check_window} outside [1, {MAX_CHECK_WINDOW}] (HBM headroom during the load)")
    if read_procs > max(1, threads):
        out.append(f"read_procs={read_procs} > threads={threads}: only `threads` reads are issued at once, so the "
                   f"extra reader processes would sit idle (set threads >= read_procs)")
    if check_window > 1 and not local_checks:
        out.append("check_window > 1 needs local_checks (the global per-leaf checks resolve immediately)")
    return out


def knob_problems(knobs: Mapping[str, Any] | None) -> list[str]:
    """All problems of one `model.load` dict: types first, then (if the types are fine) the cross-knob rules."""
    knobs = dict(knobs or {})
    bad = type_problems(knobs)
    if bad:
        return bad
    return combination_problems(**{k: knobs[k] for k in DEFAULTS if k in knobs})


__all__ = ["LOAD_KNOBS", "DEFAULTS", "PRODUCTION_LOAD", "MAX_CHECK_WINDOW", "MAX_HOST_THREADS", "MAX_READ_PROCS", "type_problems",
           "combination_problems", "knob_problems"]
