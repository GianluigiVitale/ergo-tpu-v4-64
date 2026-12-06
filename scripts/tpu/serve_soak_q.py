"""L5-4 soak v3-Q client: scripts/tpu/serve_soak.py run unchanged against an arm-Q launch.

    python3 scripts/tpu/serve_soak_q.py --run-id <launch run id> --out <run>-s1.json

The rule: notes/serve-smoke-handover.md "PRE-REGISTERED L5-4 soak v3-Q" (= "PRE-REGISTERED L5-4 soak v3" with only
the arm changed). serve_soak.py stays byte-identical (the O soak v3 rule pins its sha256), so this wrapper imports it
and runs serve_soak.main with the same args, phases, checks, verdicts, exit codes and subcommands (grep-logs,
compare). Three things differ, all patched here at call time:
  run_arm        serve_soak._judge_arm reads the module global EXPECTED_RUNTIME when it runs; inside main() it is
                 Q_RUNTIME = O's production defaults (compile_census_skip kv_copy + the production placement cli adds)
                 + LC3 v3 arm Q's serving keys prefill_interleave + call_len_table. LC3 v3's flight_recorder_path is
                 deliberately NOT part of the arm (production-like); a run.json carrying it is INVALID (run_arm).
  arm            every JSON this client writes (the report, the run-deadline report, the unreachable stub) carries
                 "arm": "q", "expected_runtime": Q_RUNTIME and "rule". A soak JSON without "arm" is arm O (written
                 by serve_soak.py itself); scripts/tpu/l5_oracle.py takes the expected runtime from that field.
  client_sha256  serve_soak.py + serve_smoke.py (as serve_soak) + serve_soak_q.py (this file); l5_oracle accepts
                 arm q only with this file's pinned sha256 (SERVE_SOAK_Q_SHA256 there).
Importing this module changes nothing in serve_soak; main() patches it and restores it on return.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_soak as SK  # noqa: E402  (sibling stdlib module, byte-identical to the O soak v3 pin)

ARM = "q"
# run.json `runtime` of the arm-Q launch as cli._preset_runtime writes it (`--runtime-json` keys + PRODUCTION_PLACEMENT
# added because expert_placement is not given); JSON round trip: lists, not tuples
Q_RUNTIME = {"compile_census_skip": ["kv_copy"], "prefill_interleave": True,
             "call_len_table": [["queued", 1, 1], ["free_lane", 4, 2]],
             "expert_placement": "configs/placement/rs1.json"}
RULE = 'notes/serve-smoke-handover.md "PRE-REGISTERED L5-4 soak v3-Q"'
SELF = "serve_soak_q.py"
_BASE_CLIENT_SHA256 = SK.client_sha256
_PATCHED = ("EXPECTED_RUNTIME", "client_sha256", "Soak", "reachable")


def client_sha256() -> dict:
    """serve_soak's pins (serve_soak.py, serve_smoke.py) + this file's sha256."""
    out = dict(_BASE_CLIENT_SHA256())
    out[SELF] = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    return out


def tag(out: dict) -> dict:
    """The arm fields every JSON of this client carries."""
    out["arm"] = ARM
    out["expected_runtime"] = copy.deepcopy(Q_RUNTIME)
    out["rule"] = RULE
    return out


class SoakQ(SK.Soak):
    def report(self, extra_failed=()) -> dict:      # run() and the run-deadline watchdog both write report()
        return tag(super().report(extra_failed))


@contextlib.contextmanager
def q_arm(state: dict):
    """Patch serve_soak for arm Q (EXPECTED_RUNTIME, client_sha256, Soak; reachable records an unreachable server)
    and restore every patched name afterwards."""
    saved = {n: getattr(SK, n) for n in _PATCHED}

    def reachable(client) -> bool:
        ok = saved["reachable"](client)
        state["unreachable"] = not ok
        return ok

    SK.EXPECTED_RUNTIME = copy.deepcopy(Q_RUNTIME)
    SK.client_sha256 = client_sha256
    SK.Soak = SoakQ
    SK.reachable = reachable
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(SK, n, v)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    state = {"unreachable": False}
    with q_arm(state):
        rc = SK.main(argv)
    if state["unreachable"]:            # serve_soak.main wrote its stub JSON itself (client_sha256 already patched)
        p = Path(SK.build_parser().parse_args(argv).out)
        p.write_text(json.dumps(tag(json.loads(p.read_text(encoding="utf-8")))), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
