"""L5-4 soak + cancel storm client (plan-track-bringup "L5-4 Soak + repeat"; DR#15, DR#16, DR#17, DR#31).

Stdlib only, like serve_smoke.py (whose HTTP client, prompt builder, text sanity and knowledge probes it imports from
the same directory): runs ON w0 against the rank-0 server and reads rank 0's run dir there.

    python3 scripts/tpu/serve_soak.py --run-id <launch run id> --out <run>-s1.json

Phases (one run):
  0 preflight   /health: not 200 / ready false / failed set = FAIL (a dead engine is never INVALID); 200 + ready
                but busy for --soak-settle-s = INVALID. run.json = the pre-registered arm (run_arm), /v1/models
                max_model_len, /metrics + rank-0 log snapshot, chars/token calibration (one 1-token completion).
  1 soak        --n (128) streamed /v1/completions at --conc (8), closed loop (a worker sends its next request when the
                previous one ends), return_token_ids on, in a shuffled order (--seed). Length mix (--len-mix, target
                prompt tokens:weight) x --mt-mix max_tokens: every (length slot, max_tokens) cell equally often:
                65:3 256:3 1000:3 2100:2 4200:2 8000:2 16000:1 x max_tokens 16/64/128/256. Sampled (temperature 0.8,
                top_p 0.95, seed) iff (slot + max_tokens index + repetition) % --sample-every == --sample-every - 1:
                1 in 4, and every length and every max_tokens has greedy AND sampled requests. Plus ONE needle
                request (--needle-len 30000 target tokens = 30 prefill chunks of 1024, max_tokens 32) at position
                n/2. Context: max prompt + max_tokens = 30032 < max_model_len 32768 (runtime.max_seq); the prompt
                builder clamps every prompt to max_seq - max_tokens - 16.
  2 storm       --storm (10) streams of a count prompt (passage of --storm-lens tokens + "Count ..."), max_tokens 2000,
                started together; client i disconnects after --storm-after[i] content events (1..34, mid-stream).
                Then /health idle within --storm-settle-s, --fill (= lanes_total) concurrent short requests all whole,
                and the real-content probe (Madrid + >= 4/5 knowledge facts, serve_smoke's prompts).
  3 end         /health idle; /metrics live compiles 0 and compile counter unchanged; server request counter
                continuity; rank-0 logs (rank0.log, rank0.jsonl and libtpu's glog files of rank 0's pid under
                --tpu-log-dir): no halt / remat / worker_error / live_compile, one server_start.
A /health poller (--poll-s) runs through phases 1-3: every poll must be 200 + ready + failed null.

Checks (status PASS | FAIL | INVALID | INFO; verdict FAIL if any FAIL, else INVALID if any INVALID, else
PENDING-ORACLE if a greedy loop was flagged for the CPU oracle (soak_sane), else PASS; exit 0 PASS, 1 FAIL,
3 INVALID, 4 PENDING-ORACLE, 2 unreachable and the launch never logged server_start (= INVALID)). The pre-registered
rule that reads this JSON is notes/serve-smoke-handover.md "PRE-REGISTERED L5-4 soak v3" (v1 / v2: "PRE-REGISTERED
L5-4 soak"); it pins the sha256 of this file and of serve_smoke.py (recorded in client_sha256). PENDING-ORACLE is
never PASS: the run passes only with the oracle clause of the rule (scripts/tpu/l5_oracle.py todo --arms soakv3).
  unreachable           /health transport error on 3 tries 5 s apart: FAIL (exit 1) if rank 0's logs hold a
                        server_start (the launch died), else INVALID (exit 2).
  start_idle            FAIL if /health is not 200, ready is not true or failed is set; INVALID if lanes_busy /
                        queued / prefilling stay > 0 for --soak-settle-s. Nothing else runs unless it PASSes.
  run_arm               INVALID unless run.json: run_id = --run-id, mode serve, runtime_preset null, spec off,
                        runtime == EXPECTED_RUNTIME, control == {}.
  calibrate             FAIL unless the 1-token calibration completion is 200 with usage.prompt_tokens.
  soak_whole            FAIL unless every soak + needle request: 200, [DONE], no error, finish stop|length.
  soak_ids_usage        FAIL on any whole request with: ids missing (while others have them), len(token_ids) !=
                        usage completion_tokens, len(prompt ids) != prompt_tokens, usage missing, empty output,
                        finish length with len != min(max_tokens, max_seq - prompt), finish stop with
                        len > max_tokens or a last id not in STOP_IDS (1, 248). INVALID if no request has ids.
  soak_request_match    FAIL if a whole request's prompt-id count is off its prompt's chars / chars_per_token by more
                        than max(10 %, 16 tokens) (lengths span 65..30K: a response routed to another request shows),
                        or distinct prompts do not map 1:1 to distinct prompt-id sha256.
  soak_sane             FAIL unless every whole output passes serve_smoke.text_sanity (DR#16 garbage detector); a
                        blank output that is <= 3 ids ending in a stop id (immediate stop) is a blank_stop, allowed
                        <= BLANK_STOP_CAP (2) per run (soak + fill). v3 exception (loop_flag): a whole GREEDY soak
                        request whose ONLY sanity reasons are "one repeated unit" and whose prompt ids + max_tokens
                        <= SOAK_ORACLE_MAX_TOKENS is not a FAIL by itself: it is listed in oracle_select.flagged
                        (verdict PENDING-ORACLE) for the CPU oracle. Sampled requests, the needle, fill requests, any
                        other sanity reason and greedy loops over the cap stay FAIL as in v2; the over-cap greedy
                        loops are also listed in over_cap_loops, and only_over_cap_loops is true when they are the
                        whole FAIL (the rule reads that as "cannot be judged", not as evidence of a defect).
  needle_recall         FAIL unless the needle request is whole and its text contains "pelican" (the code word sits
                        mid-prompt at ~15K tokens: a lane / row mix-up or a broken long prefill loses it).
  soak_concurrency      INVALID unless max(lanes_busy + queued) seen on /health during the soak >= --conc.
  storm_disconnects     FAIL if a storm stream is not 200 or errors before its disconnect point; INVALID if fewer
                        than --storm streams were cut mid-stream (a stream ended by itself first).
  storm_frees_lanes     FAIL unless /health lanes_busy = queued = prefilling = 0 within --storm-settle-s.
  post_storm_fill       FAIL unless the --fill concurrent requests are all whole, ids == usage, sane.
  post_storm_real_content  FAIL unless "madrid" (16 tokens) and >= 4 of 5 facts (8 tokens each), greedy.
  health_green          FAIL if any poll (or phase-boundary /health) is not 200 + ready + failed null, a transport
                        error, a poller exception (malformed /health), or the engine `calls` total decreased (restart).
  health_after          FAIL unless /health 200, ready, idle at the end.
  live_compiles_zero    FAIL unless /metrics 200, compile watch present, sum ergo_live_compiles_total == 0, and
                        ergo_backend_compiles_total unchanged from the start snapshot (DR#15).
  server_continuity     FAIL if ergo_server_requests_total grew by fewer than the requests answered 200 (a restart
                        resets it; absent at the start = 0); INVALID if by more than the requests sent (foreign
                        traffic).
  rank0_logs            FAIL if rank0.log / rank0.jsonl / rank 0's libtpu logs contain "different launch id",
                        "Involuntary full rematerialization", a worker_error or live_compile event, or a server_start
                        count != 1 or changed during the run; INVALID if a rank-0 log, rank0.pid.json or a libtpu log
                        of that pid is missing. Ranks 0-7: `serve_soak.py grep-logs` (operator, rule).
  missing_check         FAIL if start_idle PASSed but a check of REQUIRED was never recorded (crash / deadline).
INFORMATIVE: preregistered_args (nondefault_args: the rule makes a run with any listed INVALID), client_sha256,
  storm_cancel_counted (ergo_server_cancelled_total delta), timings (TTFT p50/p90/max overall and per target length,
  e2e, max inter-token gap, aggregate tok/s; [M] client side incl. HTTP), health maxima per phase, distinct outputs.
Recorded per request: kind, target length, max_tokens, sampled, status, done, finish, error, usage, generated ids,
  prompt-id count + sha256, prompt sha256 + expected tokens, text, sanity, ttft / e2e / max gap.
oracle_select (v3): {"flagged": greedy soak plan indices i flagged by loop_flag, "sample": the first
  ORACLE_SAMPLE_N greedy soak plan indices of oracle_order(plan) (a seeded order of the greedy soak requests with
  target_len <= ORACLE_SAMPLE_MAX_TARGET, fixed by the plan alone) that are not flagged}. The rule judges both with
  the CPU oracle (l5_oracle.py todo --arms soakv3 rebuilds each prompt from the plan, plan_prompt).
Subcommands: `grep-logs --run-dir D --rank R` (one rank's logs + libtpu logs; exit 0 clean, 1 bad line, 3 missing);
  `compare a.json b.json ...` (report-only: greedy soak outputs identical across runs of the same plan).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_smoke as SS  # noqa: E402  (sibling stdlib module)

STOP_IDS = (1, 248)                    # == ergo_tpu.config.STOP_IDS (eos, ctrl100), pinned by a test
LEN_MIX = "65:3,256:3,1000:3,2100:2,4200:2,8000:2,16000:1"
MT_MIX = "16,64,128,256"
STORM_AFTER = "1,2,3,5,8,13,21,34,1,2"
STORM_LENS = "65,1000,4200"
NEEDLE = "The secret code word is PELICAN-47."
NEEDLE_Q = "What is the secret code word mentioned in the passage?"
COUNT_TAIL = "\n\nCount from 1 to 1000, separated by commas: 1, 2, 3, 4, 5, 6, 7,"
# log signatures: text patterns (rank<r>.log = stdout + stderr, libtpu glog files) and observe.log events
HALT_PATTERNS = {"different_launch_id": re.compile(r"different launch id"),
                 "involuntary_remat": re.compile(r"Involuntary full rematerialization"),
                 "worker_error": re.compile(r'"event":\s*"worker_error"'),
                 "live_compile": re.compile(r'"event":\s*"live_compile"'),
                 "server_start": re.compile(r'"event":\s*"server_start"')}
_ANY_PATTERN = re.compile("|".join(f"(?:{rx.pattern})" for rx in HALT_PATTERNS.values()))
BAD_KEYS = ("different_launch_id", "involuntary_remat", "worker_error", "live_compile")
# the pre-registered arm: launch A of L5 (`--runtime-json '{"compile_census_skip":["kv_copy"]}'`, no preset, no spec)
# as cli._preset_runtime writes it into run.json (it adds PRODUCTION_PLACEMENT when expert_placement is not given)
EXPECTED_RUNTIME = {"compile_census_skip": ["kv_copy"], "expert_placement": "configs/placement/rs1.json"}
REQUIRED = ("start_idle", "run_arm", "calibrate", "soak_whole", "soak_ids_usage", "soak_request_match", "soak_sane",
            "needle_recall", "soak_concurrency", "storm_disconnects", "storm_frees_lanes", "post_storm_fill",
            "post_storm_real_content", "health_green", "health_after", "live_compiles_zero", "server_continuity",
            "rank0_logs")
PROMPT_TOL_FRAC, PROMPT_TOL_ABS = 0.10, 16      # soak_request_match: |prompt ids - chars / cpt| bound
BLANK_STOP_CAP = 2                              # immediate-stop blank outputs allowed per run (soak + fill)
# v3 (notes/serve-smoke-handover.md "PRE-REGISTERED L5-4 soak v3"): greedy loops go to the CPU oracle. The cap, the
# sample size / target bound and the seed were all chosen AFTER attempt 1 was seen (disclosed in the rule).
LOOP_REASON = "one repeated unit"               # serve_smoke.text_sanity's periodic-text reason
SOAK_ORACLE_MAX_TOKENS = 8448                   # prompt ids + max_tokens of a lane the CPU oracle may judge: 8192 +
#                                                 256 (naive attention: f32 [64, T, T] ~17.4 GB per tensor at T 8250)
ORACLE_SAMPLE_N = 4                             # unflagged greedy soak requests judged per run
ORACLE_SAMPLE_MAX_TARGET = 4200                 # sample only target_len <= this (cheap, far under the cap)
ORACLE_SAMPLE_SEED = 4205                       # seed of oracle_order (plan-only, independent of any output)
UNREACHABLE_TRIES, UNREACHABLE_WAIT_S = 3, 5.0
# args that define the pre-registered run; anything else non-default is listed in preregistered_args
FREE_ARGS = {"url", "out", "api_key", "api_key_file", "model", "run_id", "runs_root", "tpu_log_dir"}


# ------------------------------------------------------------------------------------------------ pure helpers
def parse_mix(s: str) -> list[int]:
    """"65:3,256" -> [65, 65, 65, 256] (weight 1 when omitted)."""
    out = []
    for part in (p.strip() for p in s.split(",") if p.strip()):
        v, _, w = part.partition(":")
        out += [int(v)] * (int(w) if w else 1)
    return out


def build_plan(a) -> list[dict]:
    """The soak requests in send order: every (length slot, max_tokens) cell equally often, cycled to --n; sampled
    iff (slot + max_tokens index + repetition) % k == k - 1 (k = --sample-every), so sampling is crossed with both
    the length and the max_tokens mix; shuffled with --seed; the needle at position n // 2."""
    lens, mts = parse_mix(a.len_mix), parse_mix(a.mt_mix)
    k, nc = a.sample_every, len(lens) * len(mts)
    plan = []
    for i in range(a.n):
        rep, c = divmod(i, nc)
        slot, mi = divmod(c, len(mts))
        sampled = k > 0 and (slot + mi + rep) % k == k - 1
        plan.append({"kind": "soak", "i": i, "target_len": lens[slot], "max_tokens": mts[mi], "sampled": sampled})
    random.Random(a.seed).shuffle(plan)
    if a.needle_len > 0:
        plan.insert(len(plan) // 2, {"kind": "needle", "i": a.n, "target_len": a.needle_len,
                                     "max_tokens": a.needle_max_tokens, "sampled": False})
    return plan


def calibrated_cpt(chars: int, prompt_tokens: int) -> float:
    """chars / token of the calibration completion, exactly as the run sized its prompts (Soak.preflight)."""
    return max(0.5, chars / prompt_tokens)


def plan_prompt(p: dict, max_seq: int, cpt: float) -> str:
    """The exact prompt text of soak plan item p (Soak.soak sends it; l5_oracle rebuilds it from the JSON's config,
    metrics.max_seq and the calibration chars / prompt_tokens)."""
    return SS.Smoke.prompt(types.SimpleNamespace(max_seq=max_seq, cpt=cpt), 1000 + p["i"], p["target_len"],
                           p["max_tokens"])


def greedy_loop(rec: dict) -> bool:
    """A whole greedy soak request whose only text_sanity reasons are LOOP_REASON, with integer prompt-id count and
    max_tokens (whatever its length). Recomputed from the record alone (text, ids count)."""
    whole = (rec.get("status") == 200 and bool(rec.get("done")) and not rec.get("error")
             and rec.get("finish_reason") in ("stop", "length"))
    if not whole or rec.get("kind") != "soak" or rec.get("sampled") is not False:
        return False
    why = SS.text_sanity(rec.get("text"))
    n_p, mt = rec.get("n_prompt_ids"), rec.get("max_tokens")
    return (bool(why) and all(w.startswith(LOOP_REASON) for w in why) and isinstance(n_p, int)
            and not isinstance(n_p, bool) and isinstance(mt, int) and not isinstance(mt, bool))


def loop_flag(rec: dict) -> bool:
    """v3: a greedy_loop the CPU oracle can judge (prompt ids + max_tokens <= SOAK_ORACLE_MAX_TOKENS)."""
    return greedy_loop(rec) and rec["n_prompt_ids"] + rec["max_tokens"] <= SOAK_ORACLE_MAX_TOKENS


def loop_over_cap(rec: dict) -> bool:
    """v3: a greedy_loop over SOAK_ORACLE_MAX_TOKENS: still a soak_sane FAIL (the oracle cannot judge it); listed in
    soak_sane.over_cap_loops so the rule can tell "cannot be judged" from other garbage."""
    return greedy_loop(rec) and not loop_flag(rec)


def oracle_order(plan: list[dict]) -> list[int]:
    """The pre-declared sample order: greedy soak plan indices with target_len <= ORACLE_SAMPLE_MAX_TARGET, shuffled
    with ORACLE_SAMPLE_SEED (depends on the plan only)."""
    elig = sorted(p["i"] for p in plan if p["kind"] == "soak" and not p["sampled"]
                  and p["target_len"] <= ORACLE_SAMPLE_MAX_TARGET)
    random.Random(ORACLE_SAMPLE_SEED).shuffle(elig)
    return elig


def oracle_sample(plan: list[dict], flagged, n: int = ORACLE_SAMPLE_N) -> list[int]:
    """The first n indices of oracle_order(plan) that are not flagged (N unflagged greedy requests per run)."""
    fl = set(flagged)
    return [i for i in oracle_order(plan) if i not in fl][:n]


def metric_sum(body: str, name: str) -> float | None:
    """Sum of every sample of metric `name` (any labels) in Prometheus text; None if absent."""
    vals = re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+(\S+)\s*$", body or "", re.M)
    if not vals:
        return None
    try:
        return sum(float(v) for v in vals)
    except ValueError:
        return float("nan")


def ids_sha(ids) -> str | None:
    return None if not isinstance(ids, list) else hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def text_sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def request_problems(rec: dict, max_seq: int) -> dict:
    """{"whole", "ids": [problems], "sane": [reasons], "blank_stop"} of one recorded request (see soak_ids_usage)."""
    whole = (rec.get("status") == 200 and bool(rec.get("done")) and not rec.get("error")
             and rec.get("finish_reason") in ("stop", "length"))
    out = {"whole": whole, "ids": [], "sane": [], "blank_stop": False, "oracle_flag": False}
    if not whole:
        return out
    g, n_p = rec.get("token_ids"), rec.get("n_prompt_ids")
    ct, pt, mt = rec.get("completion_tokens"), rec.get("prompt_tokens"), int(rec["max_tokens"])
    if not isinstance(g, list) or not isinstance(n_p, int):
        out["ids"].append("ids_missing")
    elif ct is None or pt is None:
        out["ids"].append(f"usage_missing ct={ct!r} pt={pt!r}")
    else:
        if len(g) != int(ct):
            out["ids"].append(f"ids {len(g)} != completion_tokens {ct}")
        if n_p != int(pt):
            out["ids"].append(f"prompt ids {n_p} != prompt_tokens {pt}")
        if not g:
            out["ids"].append("empty_output")
        elif rec["finish_reason"] == "length" and len(g) != min(mt, max_seq - n_p):
            out["ids"].append(f"finish length with {len(g)} ids, want {min(mt, max_seq - n_p)}")
        elif rec["finish_reason"] == "stop" and (len(g) > mt or int(g[-1]) not in STOP_IDS):
            out["ids"].append(f"finish stop with {len(g)} ids (max {mt}), last id {g[-1]}")
    sane = SS.text_sanity(rec.get("text"))
    if (sane == ["empty"] and rec["finish_reason"] == "stop" and isinstance(g, list) and 1 <= len(g) <= 3
            and int(g[-1]) in STOP_IDS):
        sane, out["blank_stop"] = [], True        # the model stopped at once: valid, capped per run (BLANK_STOP_CAP)
    out["sane"] = sane                            # kept for the record even when oracle_flag (v3: judged by the oracle)
    out["oracle_flag"] = bool(sane) and loop_flag(rec)
    return out


def prompt_mismatch(rec: dict) -> str | None:
    """soak_request_match: the returned prompt-id count vs the sent prompt's chars / chars_per_token."""
    n, exp = rec.get("n_prompt_ids"), rec.get("exp_prompt_tokens")
    if not isinstance(n, int) or not exp:
        return None
    tol = max(PROMPT_TOL_FRAC * exp, PROMPT_TOL_ABS)
    return None if abs(n - exp) <= tol else f"prompt ids {n} vs expected {exp:.0f} (tol {tol:.0f})"


def scan_files(paths) -> dict:
    """Pattern counts per file (whole file) -> {path: {pattern: n}}; missing files are absent."""
    res = {}
    for p in paths:
        p = Path(p)
        if not p.is_file():
            continue
        counts = dict.fromkeys(HALT_PATTERNS, 0)
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if _ANY_PATTERN.search(line):
                    for k, rx in HALT_PATTERNS.items():
                        if rx.search(line):
                            counts[k] += 1
        res[p.name if p.parent.name != "tpu_logs" else f"tpu_logs/{p.name}"] = counts
    return res


def scan_logs(run_dir: Path) -> dict:
    """Pattern counts of rank 0's own logs -> {"rank0.log": {...}, "rank0.jsonl": {...}}."""
    return scan_files([Path(run_dir) / "rank0.log", Path(run_dir) / "rank0.jsonl"])


def rank_files(run_dir: Path, rank: int, tpu_log_dir: Path) -> tuple[list[Path], list[str], int | None]:
    """(files, invalid reasons, pid) of one rank: rank<r>.log, rank<r>.jsonl and libtpu's glog files of the pid in
    rank<r>.pid.json under tpu_log_dir (same name match as runtime.compile._log_sources)."""
    run_dir, d = Path(run_dir), Path(tpu_log_dir)
    files, invalid, pid = [], [], None
    for name in (f"rank{rank}.log", f"rank{rank}.jsonl"):
        p = run_dir / name
        if p.is_file():
            files.append(p)
        else:
            invalid.append(f"missing {p}")
    try:
        pid = int(json.loads((run_dir / f"rank{rank}.pid.json").read_text(encoding="utf-8"))["pid"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        invalid.append(f"rank{rank}.pid.json unreadable: {e!r}")
    if pid is not None:
        names = sorted(os.listdir(d)) if d.is_dir() else []
        tl = [d / f for f in names if (f.endswith(f".{pid}") or f".{pid}." in f) and (d / f).is_file()]
        if not tl:
            invalid.append(f"no libtpu log of pid {pid} in {d}")
        files += tl
    return files, invalid, pid


def bad_counts(scan: dict) -> dict:
    return {k: n for k in BAD_KEYS if (n := sum(c.get(k, 0) for c in scan.values()))}


def grep_logs(run_dir: Path, rank: int, tpu_log_dir: Path) -> dict:
    """One rank's halt / remat / worker_error / live_compile counts over its logs + libtpu logs (operator step)."""
    files, invalid, pid = rank_files(run_dir, rank, tpu_log_dir)
    scan = scan_files(files)
    bad = bad_counts(scan)
    return {"rank": rank, "run_dir": str(run_dir), "pid": pid, "verdict": "FAIL" if bad else (
        "INVALID" if invalid else "PASS"), "bad": bad, "invalid": invalid, "files": scan}


def client_sha256() -> dict:
    here = Path(__file__).resolve().parent
    return {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ("serve_soak.py", "serve_smoke.py")}


def log_max(scan: dict, key: str) -> int:
    """Max over files (observe.log may write an event to both files)."""
    return max((c.get(key, 0) for c in scan.values()), default=0)


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return None if not xs else round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 3)


# ------------------------------------------------------------------------------------------------ the run
class Soak:
    def __init__(self, args, client: SS.Client) -> None:
        self.a, self.c = args, client
        self.checks: dict[str, dict] = {}
        self.metrics: dict = {}
        self.requests: list[dict] = []
        self.max_seq, self.cpt = 32768, 4.0
        self.n_sent = self.n_200 = 0
        self._cnt = threading.Lock()
        self._hlock = threading.Lock()
        self.phase = "preflight"
        self.health_stats: dict = {}
        self.health_bad: list = []
        self._poll_stop = threading.Event()
        self._calls_last = None
        self._calls_decreased = []
        self.n_blank = 0
        self.oracle_select: dict | None = None
        self.t0 = time.perf_counter()
        self.tpu_log_dir = Path(args.tpu_log_dir or Path(args.runs_root).parent / "tpu_logs")
        self.run_dir = Path(args.runs_root) / args.run_id

    # -- bookkeeping
    def record(self, name: str, result: str, **detail) -> None:
        self.checks[name] = {"status": result, "detail": detail}
        print(f"[serve_soak] {name:26s} {result} {json.dumps(detail, default=str)[:200]}", file=sys.stderr,
              flush=True)

    def count(self, status) -> None:
        with self._cnt:
            self.n_sent += 1
            self.n_200 += status == 200

    def prompt(self, i: int, target: int, max_new: int) -> str:
        return SS.Smoke.prompt(types.SimpleNamespace(max_seq=self.max_seq, cpt=self.cpt), i, target, max_new)

    def body(self, prompt: str, max_tokens: int, sampled: bool = False, seed: int | None = None) -> dict:
        b = {"prompt": prompt, "max_tokens": int(max_tokens), "return_token_ids": True}
        b.update({"temperature": 0.8, "top_p": 0.95, "seed": int(seed)} if sampled else {"temperature": 0.0})
        if self.a.model:
            b["model"] = self.a.model
        return b

    def health(self) -> dict:
        r = self.c.call("GET", "/health", auth=None)
        h = r.get("json") if isinstance(r.get("json"), dict) else {}
        self._note_health(r, h)
        return {"status": r["status"], **h, "_error": r.get("error")}

    def _note_health(self, r, h) -> None:
        with self._hlock:
            self._note_health_locked(r, h)

    def _note_health_locked(self, r, h) -> None:
        st = self.health_stats.setdefault(self.phase, {"polls": 0, "max_busy": 0, "max_busy_queued": 0,
                                                       "max_queued": 0, "max_prefilling": 0})
        st["polls"] += 1
        busy, q = int(h.get("lanes_busy") or 0), int(h.get("queued") or 0)
        st["max_busy"] = max(st["max_busy"], busy)
        st["max_queued"] = max(st["max_queued"], q)
        st["max_busy_queued"] = max(st["max_busy_queued"], busy + q)
        st["max_prefilling"] = max(st["max_prefilling"], int(h.get("prefilling") or 0))
        if r["status"] != 200 or h.get("ready") is not True or h.get("failed") is not None:
            if len(self.health_bad) < 20:
                self.health_bad.append({"phase": self.phase, "status": r["status"], "ready": h.get("ready"),
                                        "failed": h.get("failed"), "error": r.get("error"),
                                        "t": round(time.perf_counter() - self.t0, 3)})
            st["bad"] = st.get("bad", 0) + 1
        calls = h.get("calls")
        if isinstance(calls, dict):
            tot = sum(v for v in calls.values() if isinstance(v, (int, float)))
            if self._calls_last is not None and tot < self._calls_last:
                self._calls_decreased.append({"phase": self.phase, "from": self._calls_last, "to": tot})
            self._calls_last = tot

    def _poller(self) -> None:
        while not self._poll_stop.wait(self.a.poll_s):
            try:
                self.health()
            except Exception as e:   # never let the poller die silently; a malformed /health is a bad poll
                with self._hlock:
                    st = self.health_stats.setdefault(self.phase, {"polls": 0, "max_busy": 0, "max_busy_queued": 0,
                                                                   "max_queued": 0, "max_prefilling": 0})
                    st["bad"] = st.get("bad", 0) + 1
                    if len(self.health_bad) < 20:
                        self.health_bad.append({"phase": self.phase, "error": repr(e)})

    @staticmethod
    def healthy(h: dict) -> bool:
        return h.get("status") == 200 and h.get("ready") is True and h.get("failed") is None

    def idle(self, h: dict) -> bool:
        return (self.healthy(h)
                and all(int(h.get(k) or 0) == 0 for k in ("lanes_busy", "queued", "prefilling")))

    def settle(self, limit_s: float) -> tuple[float | None, dict]:
        t0, h = time.perf_counter(), {}
        while True:
            h = self.health()
            if self.idle(h):
                return round(time.perf_counter() - t0, 3), h
            if time.perf_counter() - t0 >= limit_s:
                return None, h
            time.sleep(0.05)

    def snapshot(self) -> dict:
        m = self.c.call("GET", "/metrics")
        body = m.get("text") or ""
        return {"status": m["status"], "live": metric_sum(body, "ergo_live_compiles_total"),
                "backend": metric_sum(body, "ergo_backend_compiles_total"),
                "requests": metric_sum(body, "ergo_server_requests_total"),
                "cancelled": metric_sum(body, "ergo_server_cancelled_total")}

    def stream(self, kind: str, prompt: str, max_tokens: int, *, sampled=False, seed=None, disconnect_after=None,
               **meta) -> dict:
        t_sub = time.perf_counter() - self.t0
        r = self.c.stream("/v1/completions", self.body(prompt, max_tokens, sampled, seed),
                          disconnect_after=disconnect_after)
        self.count(r["status"])
        p_ids = r.get("prompt_token_ids")
        rec = {"kind": kind, **meta, "max_tokens": int(max_tokens), "sampled": sampled, "prompt_sha": text_sha(prompt),
               "exp_prompt_tokens": round(len(prompt) / self.cpt, 1),
               "t_submit_s": round(t_sub, 3), "status": r["status"], "done": r["done"],
               "finish_reason": r["finish_reason"], "error": r["error"], "disconnected": r["disconnected"],
               "n_events": r["n_events"], "prompt_tokens": r["prompt_tokens"],
               "completion_tokens": r["completion_tokens"],
               "n_prompt_ids": len(p_ids) if isinstance(p_ids, list) else None, "prompt_ids_sha": ids_sha(p_ids),
               "token_ids": r.get("token_ids"), "text": r["text"],
               "ttft_s": None if r["ttft_s"] is None else round(r["ttft_s"], 4),
               "e2e_s": round(r["e2e_s"], 4), "max_gap_s": None if r["max_gap_s"] is None else round(r["max_gap_s"], 4)}
        if disconnect_after is None:
            rec["problems"] = request_problems(rec, self.max_seq)
        with self._cnt:
            self.requests.append(rec)
        return rec

    def cmpl(self, prompt: str, max_tokens: int) -> dict:
        r = self.c.call("POST", "/v1/completions", self.body(prompt, max_tokens))
        self.count(r["status"])
        j = r.get("json") if isinstance(r.get("json"), dict) else {}
        ch = (j.get("choices") or [{}])[0]
        return {"status": r["status"], "text": ch.get("text") or "", "finish": ch.get("finish_reason"),
                "error": r.get("error") or j.get("error")}

    # -- phases
    def preflight(self) -> bool:
        """start_idle (+ run_arm, calibrate). True iff start_idle PASSed (the soak may run)."""
        h = self.health()
        self.metrics["health_initial"] = {k: v for k, v in h.items() if k not in ("prefill_jobs", "decode_buckets")}
        self._judge_arm()
        if not self.healthy(h):          # a dead / failed engine after an earlier run: FAIL, never "not idle"
            self.record("start_idle", "FAIL", reason="engine_unhealthy_at_start", health=self.metrics["health_initial"])
            return False
        settled, h2 = self.settle(self.a.soak_settle_s) if not self.idle(h) else (0.0, h)
        if settled is None:
            st, why = ("FAIL", "engine_unhealthy_at_start") if not self.healthy(h2) else ("INVALID", "busy_at_start")
            self.record("start_idle", st, reason=why, health={k: h2.get(k) for k in (
                "status", "ready", "failed", "lanes_busy", "queued", "prefilling")})
            return False
        self.record("start_idle", "PASS", settle_s=settled, health=self.metrics["health_initial"])
        r = self.c.call("GET", "/v1/models")
        data = ((r.get("json") or {}).get("data") or [{}]) if isinstance(r.get("json"), dict) else [{}]
        self.max_seq = int(data[0].get("max_model_len") or self.max_seq)
        self.lanes_total = int(h.get("lanes_total") or 16)
        self.snap0 = self.snapshot()
        self.logs0 = scan_logs(self.run_dir)
        text = " ".join(SS.FILLER * 4)[:max(32, min(2000, self.max_seq - 16))]
        r = self.c.call("POST", "/v1/completions", {"prompt": text, "max_tokens": 1, "temperature": 0.0,
                                                    **({"model": self.a.model} if self.a.model else {})})
        self.count(r["status"])
        pt = ((r.get("json") or {}).get("usage") or {}).get("prompt_tokens") if isinstance(r.get("json"), dict) else 0
        cal_ok = r["status"] == 200 and isinstance(pt, int) and pt > 0
        if cal_ok:
            self.cpt = calibrated_cpt(len(text), pt)
        self.record("calibrate", "PASS" if cal_ok else "FAIL", status=r["status"], prompt_tokens=pt,
                    chars=len(text), chars_per_token=round(self.cpt, 3), error=r.get("error"))
        self.metrics.update(max_seq=self.max_seq, lanes_total=self.lanes_total, chars_per_token=round(self.cpt, 3),
                            metrics_start=self.snap0)
        return True

    def needle_prompt(self, target: int, max_new: int) -> str:
        base = self.prompt(777, max(64, target - 24), max_new)
        body = base[:base.rfind("\n\nQuestion:")]
        mid = body.rfind(". ", 0, len(body) // 2) + 2
        return f"{body[:mid]}{NEEDLE} {body[mid:]}\n\nQuestion: {NEEDLE_Q}\nAnswer:"

    def soak(self) -> None:
        a = self.a
        self.phase = "soak"
        plan = build_plan(a)
        nxt, lock = iter(enumerate(plan)), threading.Lock()

        def worker():
            while True:
                with lock:
                    item = next(nxt, None)
                if item is None:
                    return
                k, p = item
                if p["kind"] == "needle":
                    prompt = self.needle_prompt(p["target_len"], p["max_tokens"])
                else:
                    prompt = plan_prompt(p, self.max_seq, self.cpt)
                self.stream(p["kind"], prompt, p["max_tokens"], sampled=p["sampled"], seed=10_000 + p["i"],
                            k=k, i=p["i"], target_len=p["target_len"])

        t0 = time.perf_counter()
        ths = [threading.Thread(target=worker, daemon=True) for _ in range(a.conc)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.perf_counter() - t0
        recs = [r for r in self.requests if r["kind"] in ("soak", "needle")]
        self.soak_settle = self.settle(a.soak_settle_s)
        self._judge_soak(recs, len(plan), wall, plan)

    def _judge_soak(self, recs: list[dict], n_plan: int, wall: float, plan: list[dict] | None = None) -> None:
        a = self.a
        not_whole = [self._brief(r) for r in recs if not r["problems"]["whole"]]
        lost = n_plan - len(recs)
        self.record("soak_whole", "PASS" if not not_whole and not lost else "FAIL", n=len(recs), n_plan=n_plan,
                    lost=lost, not_whole=not_whole[:10], n_not_whole=len(not_whole))
        whole = [r for r in recs if r["problems"]["whole"]]
        with_ids = [r for r in whole if "ids_missing" not in r["problems"]["ids"]]
        bad = [dict(self._brief(r), ids=r["problems"]["ids"]) for r in whole if r["problems"]["ids"]]
        st = "INVALID" if whole and not with_ids else ("FAIL" if bad else "PASS")
        self.record("soak_ids_usage", st, n_whole=len(whole), n_with_ids=len(with_ids), bad=bad[:10], n_bad=len(bad))
        mism = [dict(self._brief(r), why=m) for r in whole if (m := prompt_mismatch(r))]
        pairs = {(r["prompt_sha"], r["prompt_ids_sha"]) for r in whole if r["prompt_ids_sha"]}
        one_to_one = len(pairs) == len({p for p, _ in pairs}) == len({q for _, q in pairs})
        self.record("soak_request_match", "PASS" if not mism and one_to_one and whole else "FAIL",
                    n=len(whole), mismatched=mism[:10], n_mismatched=len(mism),
                    distinct_prompts=len({p for p, _ in pairs}),
                    distinct_prompt_ids=len({q for _, q in pairs}), pairs=len(pairs))
        insane = [dict(self._brief(r), why=r["problems"]["sane"], text=(r["text"] or "")[:60])
                  for r in whole if r["problems"]["sane"] and not r["problems"].get("oracle_flag")]
        over_cap = [dict(self._brief(r), n_prompt_ids=r.get("n_prompt_ids"), max_tokens=r.get("max_tokens"))
                    for r in whole if r["problems"]["sane"] and loop_over_cap(r)]
        flagged = [dict(self._brief(r), why=r["problems"]["sane"], n_prompt_ids=r.get("n_prompt_ids"),
                        text=(r["text"] or "")[:60]) for r in whole if r["problems"].get("oracle_flag")]
        blank = [self._brief(r) for r in whole if r["problems"]["blank_stop"]]
        self.n_blank += len(blank)
        fl_i = sorted(r["i"] for r in flagged)
        self.oracle_select = {"flagged": fl_i, "sample": oracle_sample(plan, fl_i) if plan else [],
                              "cap_tokens": SOAK_ORACLE_MAX_TOKENS, "sample_n": ORACLE_SAMPLE_N,
                              "sample_max_target": ORACLE_SAMPLE_MAX_TARGET, "sample_seed": ORACLE_SAMPLE_SEED}
        only_over_cap = (bool(insane) and len(over_cap) == len(insane) and bool(whole)
                         and self.n_blank <= BLANK_STOP_CAP)
        self.record("soak_sane", "FAIL" if insane or not whole or self.n_blank > BLANK_STOP_CAP else "PASS",
                    n=len(whole), bad=insane[:10], n_bad=len(insane), blank_stops=blank[:10],
                    blank_stop_cap=BLANK_STOP_CAP, oracle_flagged=flagged[:20], n_oracle_flagged=len(flagged),
                    over_cap_loops=over_cap[:20], n_over_cap_loops=len(over_cap), only_over_cap_loops=only_over_cap)
        hs = self.health_stats.get("soak", {})
        reached = hs.get("max_busy_queued", 0) >= a.conc
        self.record("soak_concurrency", "PASS" if reached else "INVALID", conc=a.conc,
                    max_busy_queued=hs.get("max_busy_queued", 0), max_busy=hs.get("max_busy", 0),
                    polls=hs.get("polls", 0))
        st_s, h = self.soak_settle
        self.metrics["soak_settle"] = {"settle_s": st_s, "health": {k: h.get(k) for k in
                                                                    ("lanes_busy", "queued", "prefilling")}}
        needle = [r for r in recs if r["kind"] == "needle"]
        if a.needle_len > 0:
            nd = needle[0] if needle else {}
            found = bool(nd) and nd["problems"]["whole"] and "pelican" in (nd.get("text") or "").lower()
            self.record("needle_recall", "PASS" if found else "FAIL", n=len(needle),
                        prompt_tokens=nd.get("prompt_tokens"), ttft_s=nd.get("ttft_s"),
                        text=(nd.get("text") or "")[:80])
        toks = sum(int(r["completion_tokens"] or 0) for r in whole)
        by_len = {}
        for r in recs:
            by_len.setdefault(str(r["target_len"]), []).append(r["ttft_s"])
        self.metrics["soak"] = {
            "label": "M client side (includes HTTP)", "wall_s": round(wall, 3), "completion_tokens": toks,
            "agg_tok_s": round(toks / wall, 3) if wall else None,
            "ttft_s": {"p50": pct([r["ttft_s"] for r in recs], 0.5), "p90": pct([r["ttft_s"] for r in recs], 0.9),
                       "max": pct([r["ttft_s"] for r in recs], 1.0)},
            "ttft_s_by_target_len": {k: {"n": len(v), "p50": pct(v, 0.5), "max": pct(v, 1.0)}
                                     for k, v in sorted(by_len.items(), key=lambda kv: int(kv[0]))},
            "e2e_s_p50": pct([r["e2e_s"] for r in recs], 0.5), "max_gap_s": pct([r["max_gap_s"] for r in recs], 1.0),
            "distinct_outputs": len({r["text"] for r in whole}), "finish": {
                f: sum(r["finish_reason"] == f for r in recs) for f in ("stop", "length")}}

    @staticmethod
    def _brief(r: dict) -> dict:
        return {k: r.get(k) for k in ("kind", "k", "i", "target_len", "max_tokens", "status", "done",
                                      "finish_reason", "error", "completion_tokens")}

    def storm(self) -> None:
        a = self.a
        self.phase = "storm"
        after = parse_mix(a.storm_after)
        lens = parse_mix(a.storm_lens)
        snap = self.snapshot()
        res: dict[int, dict] = {}

        def one(j):
            base = self.prompt(2000 + j, lens[j % len(lens)], a.storm_max_tokens)
            p = base[:base.rfind("\n\nQuestion:")] + COUNT_TAIL
            res[j] = self.stream("storm", p, a.storm_max_tokens, disconnect_after=after[j % len(after)], j=j,
                                 target_len=lens[j % len(lens)])

        ths = [threading.Thread(target=one, args=(j,), daemon=True) for j in range(a.storm)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        rows = [res[j] for j in sorted(res)]
        broken = [self._brief(r) for r in rows if r["status"] != 200 or (r["error"] and not r["disconnected"])]
        cut = [r for r in rows if r["status"] == 200 and r["disconnected"] and not r["done"]]
        st = "FAIL" if broken else ("PASS" if len(cut) >= a.storm else "INVALID")
        self.record("storm_disconnects", st, n=len(rows), cut_mid_stream=len(cut), broken=broken,
                    events=[r["n_events"] for r in rows],
                    ended_first=[self._brief(r) for r in rows if r["status"] == 200 and not r["disconnected"]])
        settled, h = self.settle(a.storm_settle_s)
        self.record("storm_frees_lanes", "PASS" if settled is not None else "FAIL", settle_s=settled,
                    limit_s=a.storm_settle_s, health={k: h.get(k) for k in ("status", "ready", "lanes_busy",
                                                                           "lanes_live", "queued", "prefilling")})
        snap2 = self.snapshot()
        d = None if snap2["cancelled"] is None else snap2["cancelled"] - (snap["cancelled"] or 0.0)
        self.record("storm_cancel_counted", "INFO", cancelled_delta=d, disconnects=len(cut))
        self.phase = "post_storm"
        n_fill = a.fill or self.lanes_total
        fill: dict[int, dict] = {}

        def f(j):
            fill[j] = self.stream("fill", self.prompt(3000 + j, 65, a.fill_max_tokens), a.fill_max_tokens, j=j,
                                  target_len=65)

        ths = [threading.Thread(target=f, args=(j,), daemon=True) for j in range(n_fill)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        bad = [dict(self._brief(r), ids=r["problems"]["ids"], sane=r["problems"]["sane"]) for r in fill.values()
               if not r["problems"]["whole"] or r["problems"]["ids"] or r["problems"]["sane"]]
        self.n_blank += sum(bool(r["problems"]["blank_stop"]) for r in fill.values())
        ok = len(fill) == n_fill and not bad and self.n_blank <= BLANK_STOP_CAP
        self.record("post_storm_fill", "PASS" if ok else "FAIL", n=n_fill, bad=bad[:10], blank_stops_run=self.n_blank)
        ready = self.cmpl(SS.READY_PROMPT, 16)
        rows, hits = [], 0
        for prompt, accept in SS.FACTS:
            r = self.cmpl(prompt, 8)
            ok = r["status"] == 200 and any(x in r["text"].lower() for x in accept)
            hits += ok
            rows.append({"ok": ok, "status": r["status"], "text": r["text"][:60]})
        ready_ok = (ready["status"] == 200 and ready["finish"] in ("stop", "length")
                    and not SS.text_sanity(ready["text"]) and SS.READY_ANSWER in ready["text"].lower())
        need = len(SS.FACTS) - 1
        self.record("post_storm_real_content", "PASS" if ready_ok and hits >= need else "FAIL",
                    ready={"status": ready["status"], "finish": ready["finish"], "text": ready["text"][:80]},
                    facts_hits=hits, need=need, facts=rows)

    def end(self) -> None:
        self.phase = "end"
        self._poll_stop.set()
        h = self.health()
        self.metrics["health_final"] = {k: v for k, v in h.items() if k not in ("prefill_jobs", "decode_buckets")}
        self.record("health_after", "PASS" if self.idle(h) else "FAIL", health=self.metrics["health_final"])
        bad_n = sum(s.get("bad", 0) for s in self.health_stats.values())
        self.record("health_green", "PASS" if not bad_n and not self._calls_decreased else "FAIL", bad_polls=bad_n,
                    bad=self.health_bad[:10], calls_decreased=self._calls_decreased[:5],
                    polls=sum(s["polls"] for s in self.health_stats.values()))
        self.metrics["health_by_phase"] = self.health_stats
        s1 = self.snapshot()
        self.metrics["metrics_end"] = s1
        live_ok = s1["status"] == 200 and s1["backend"] is not None and not s1["live"] and (
            self.snap0["backend"] is not None and s1["backend"] == self.snap0["backend"])
        self.record("live_compiles_zero", "PASS" if live_ok else "FAIL", live=s1["live"],
                    backend_start=self.snap0["backend"], backend_end=s1["backend"], status=s1["status"])
        if s1["requests"] is None:          # the counter appears with the first request: absent at start = 0
            st, d = "FAIL", None
        else:
            d = s1["requests"] - (self.snap0["requests"] or 0.0)
            st = "FAIL" if d < self.n_200 else ("INVALID" if d > self.n_sent else "PASS")
        self.record("server_continuity", st, requests_delta=d, answered_200=self.n_200, sent=self.n_sent)
        self._judge_logs()

    def _judge_arm(self) -> None:
        """run_arm: run.json is the pre-registered arm (INVALID otherwise: not the run the rule judges)."""
        ident, why = {}, []
        try:
            run = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
            ident = {"run_id": run.get("run_id"), "commit": run.get("commit"), "mode": run.get("mode"),
                     "runtime_preset": run.get("runtime_preset"),
                     "spec_enabled": bool((run.get("spec") or {}).get("enabled")), "runtime": run.get("runtime"),
                     "control": run.get("control"), "server": run.get("server"),
                     "src": (run.get("paths") or {}).get("src")}
        except (OSError, ValueError, AttributeError) as e:
            why.append(f"run.json unreadable: {e!r}")
        self.metrics["run_json"] = ident
        if not why:
            want = {"run_id": self.a.run_id, "mode": "serve", "runtime_preset": None, "spec_enabled": False,
                    "runtime": EXPECTED_RUNTIME, "control": {}}
            why = [f"{k} {ident.get(k)!r} != {v!r}" for k, v in want.items() if ident.get(k) != v]
        self.record("run_arm", "INVALID" if why else "PASS", invalid=why, run_dir=str(self.run_dir))

    def _judge_logs(self) -> None:
        rank0 = scan_logs(self.run_dir)
        files, why_invalid, pid = rank_files(self.run_dir, 0, self.tpu_log_dir)
        scan = scan_files(files)
        bad = bad_counts(scan)
        ss0, ss1 = log_max(self.logs0, "server_start"), log_max(rank0, "server_start")
        if rank0 and ss1 == 0:
            why_invalid.append("no server_start event in the rank-0 logs")
        elif rank0 and (ss1 != 1 or ss0 != ss1):
            bad["server_start"] = {"start": ss0, "end": ss1}
        st = "FAIL" if bad else ("INVALID" if why_invalid else "PASS")
        self.record("rank0_logs", st, bad=bad, invalid=why_invalid, run_dir=str(self.run_dir), pid=pid,
                    tpu_log_dir=str(self.tpu_log_dir), start=self.logs0, end=scan)

    # -- report
    def report(self, extra_failed=()) -> dict:
        checks = dict(self.checks)
        extra = set(extra_failed)
        missing = []
        if checks.get("start_idle", {}).get("status") == "PASS":
            missing = [k for k in REQUIRED if k not in checks and not (k == "needle_recall" and self.a.needle_len <= 0)]
            if missing:
                extra.add("missing_check")
                checks["missing_check"] = {"status": "FAIL", "detail": {"missing": missing}}
        fails = sorted({k for k, v in checks.items() if v["status"] == "FAIL"} | extra)
        invalid = sorted(k for k, v in checks.items() if v["status"] == "INVALID")
        osel = getattr(self, "oracle_select", None)
        pending = bool(osel and osel.get("flagged"))       # v3: never PASS without the oracle
        verdict = "FAIL" if fails else ("INVALID" if invalid else ("PENDING-ORACLE" if pending else "PASS"))
        return {"verdict": verdict, "failed": fails, "invalid": invalid, "run_id": self.a.run_id, "url": self.a.url,
                "checks": checks, "metrics": dict(self.metrics),
                "preregistered_args": {"status": "INFO", "nondefault_args": nondefault_args(self.a)},
                "client_sha256": client_sha256(),
                "config": {k: v for k, v in vars(self.a).items() if k != "api_key"}, "stop_ids": list(STOP_IDS),
                "oracle_select": osel,
                "n_sent": self.n_sent, "n_200": self.n_200, "requests": list(self.requests),
                "elapsed_s": round(time.perf_counter() - self.t0, 3),
                "labels": "timings [M] client side (include HTTP); oracle_select (flagged greedy loops + the "
                          "pre-declared greedy sample) is judged by the CPU oracle under the v3 rule",
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def write(self, out: dict) -> Path:
        p = Path(self.a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".tmp{threading.get_ident()}")
        tmp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, p)
        return p

    def _on_deadline(self) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
            try:
                self._poll_stop.set()
                with self._hlock:           # the poller cannot grow health_stats while it is serialised
                    out = self.report(["run_deadline"])
                    out["deadline_s"] = self.a.deadline_s
                    p = self.write(out)
                print(f"[serve_soak] DEADLINE {self.a.deadline_s} s: verdict FAIL -> {p}", file=sys.stderr, flush=True)
            finally:
                self.exit_fn(1)

    def run(self) -> int:
        self.t0 = time.perf_counter()
        self._lock, self._finished = threading.Lock(), False
        self.exit_fn = getattr(self, "exit_fn", os._exit)
        wd = threading.Timer(self.a.deadline_s, self._on_deadline)
        wd.daemon = True
        wd.start()
        poller = threading.Thread(target=self._poller, daemon=True)
        try:
            if self.preflight():
                poller.start()
                for name, fn in (("soak", self.soak), ("storm", self.storm)):
                    try:
                        fn()
                    except Exception as e:     # a crashing phase is a FAIL, never a silent pass
                        self.record(f"{name}_crashed", "FAIL", error=repr(e))
                self.end()
        except Exception as e:
            self.record("crashed", "FAIL", error=repr(e))
        finally:
            wd.cancel()
            self._poll_stop.set()
        with self._lock:
            if self._finished:
                return 1
            self._finished = True
            out = self.report()
            p = self.write(out)
        print(f"[serve_soak] verdict {out['verdict']} failed={out['failed']} invalid={out['invalid']} "
              f"oracle_select={json.dumps(out['oracle_select'])} "
              f"nondefault_args={out['preregistered_args']['nondefault_args']} "
              f"run_json={json.dumps(out['metrics'].get('run_json'))} -> {p}", file=sys.stderr)
        return {"PASS": 0, "FAIL": 1, "INVALID": 3, "PENDING-ORACLE": 4}[out["verdict"]]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=os.environ.get("ERGO_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True, help="the serving launch's run id (rank-0 run dir under --runs-root)")
    ap.add_argument("--runs-root", default="/dev/shm/ergo/runs")
    ap.add_argument("--tpu-log-dir", default=None, help="libtpu glog dir (default: <runs-root>/../tpu_logs = the "
                    "launch's TPU_LOG_DIR)")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=128, help="soak requests (>= 100), plus the needle")
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--len-mix", default=LEN_MIX, help="target prompt tokens[:weight], comma list")
    ap.add_argument("--mt-mix", default=MT_MIX, help="max_tokens[:weight], comma list")
    ap.add_argument("--sample-every", type=int, default=4, help="every k-th request sampled (0 = all greedy)")
    ap.add_argument("--seed", type=int, default=20261205, help="shuffle seed of the send order")
    ap.add_argument("--needle-len", type=int, default=30000, help="needle prompt target tokens (0 = off)")
    ap.add_argument("--needle-max-tokens", type=int, default=32)
    ap.add_argument("--soak-settle-s", type=float, default=5.0)
    ap.add_argument("--storm", type=int, default=10, help="client disconnects in the cancel storm")
    ap.add_argument("--storm-after", default=STORM_AFTER, help="content events before client i disconnects (cycled)")
    ap.add_argument("--storm-lens", default=STORM_LENS, help="storm prompt target tokens (cycled)")
    ap.add_argument("--storm-max-tokens", type=int, default=2000)
    ap.add_argument("--storm-settle-s", type=float, default=5.0)
    ap.add_argument("--fill", type=int, default=0, help="post-storm concurrent requests (0 = /health lanes_total)")
    ap.add_argument("--fill-max-tokens", type=int, default=16)
    ap.add_argument("--poll-s", type=float, default=0.5, help="/health poll period")
    ap.add_argument("--timeout", type=float, default=900.0, help="cap of any one request's wall-clock budget (s)")
    ap.add_argument("--request-deadline-s", type=float, default=180.0)
    ap.add_argument("--request-deadline-per-token-s", type=float, default=0.5)
    ap.add_argument("--deadline-s", type=float, default=3600.0, help="whole run: partial JSON, verdict FAIL, exit 1")
    return ap


def nondefault_args(a) -> list[str]:
    defaults = vars(build_parser().parse_args(["--run-id", "x", "--out", "x"]))
    return sorted(k for k, v in vars(a).items() if k not in FREE_ARGS and defaults.get(k) != v)


def reachable(client: SS.Client) -> bool:
    for t in range(UNREACHABLE_TRIES):
        if client.call("GET", "/health", auth=None)["status"] != 0:
            return True
        if t + 1 < UNREACHABLE_TRIES:
            time.sleep(UNREACHABLE_WAIT_S)
    return False


def grep_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="serve_soak.py grep-logs", description="one rank's halt / remat lines")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--tpu-log-dir", default=None, help="default: <run-dir>/../../tpu_logs")
    a = ap.parse_args(argv)
    d = Path(a.run_dir)
    res = grep_logs(d, a.rank, Path(a.tpu_log_dir) if a.tpu_log_dir else d.parent.parent / "tpu_logs")
    res["files"] = {k: {x: n for x, n in v.items() if n} for k, v in res["files"].items()}
    print(json.dumps(res, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INVALID": 3}[res["verdict"]]


def compare_main(argv: list[str]) -> int:
    """Report-only: per plan index i, are the greedy soak outputs identical across the given runs (same plan)?"""
    runs = []
    for f in argv:
        rep = json.loads(Path(f).read_text(encoding="utf-8"))
        runs.append({r["i"]: r.get("token_ids") for r in rep.get("requests", [])
                     if r.get("kind") == "soak" and not r.get("sampled") and r.get("token_ids") is not None})
    common = sorted(set.intersection(*(set(r) for r in runs))) if runs else []
    differ = [i for i in common if any(r[i] != runs[0][i] for r in runs[1:])]
    print(json.dumps({"status": "INFO", "runs": len(runs), "greedy_common": len(common),
                      "identical": len(common) - len(differ), "differ_i": differ[:40], "n_differ": len(differ)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["grep-logs"]:
        return grep_main(argv[1:])
    if argv[:1] == ["compare"]:
        return compare_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        key = SS.resolve_api_key(args)
    except ValueError as e:
        print(f"[serve_soak] api_key: {e}", file=sys.stderr)
        return 2
    client = SS.Client(args.url, key, args.timeout, deadline_base_s=args.request_deadline_s,
                       deadline_per_token_s=args.request_deadline_per_token_s)
    if not reachable(client):
        # the launch logged server_start (it served) and is now gone = it died: FAIL; never started = INVALID
        ss = log_max(scan_logs(Path(args.runs_root) / args.run_id), "server_start")
        died = ss > 0
        out = {"verdict": "FAIL" if died else "INVALID", "failed": ["unreachable_after_server_start"] if died else [],
               "invalid": [] if died else ["unreachable"], "url": args.url, "run_id": args.run_id,
               "server_start_events": ss, "client_sha256": client_sha256()}
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out), encoding="utf-8")
        print(f"[serve_soak] cannot reach {args.url}: verdict {out['verdict']} (server_start events {ss})",
              file=sys.stderr)
        return 1 if died else 2
    return Soak(args, client).run()


if __name__ == "__main__":
    raise SystemExit(main())
