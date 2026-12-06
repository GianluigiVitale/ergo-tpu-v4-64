"""scripts/tpu/serve_soak.py (L5-4 soak + cancel storm) against the REAL OpenAI server (create_app + uvicorn) backed by
SimEngine, with a fake rank-0 run dir (run.json, rank0 logs, rank0.pid.json, a libtpu glog of that pid): PASS on a
correct server; must-FAIL engines (leaked lanes after cancel, live compile mid-soak, halt line in rank0.log, remat in
the libtpu log, /health red mid-run or at start, engine calls reset = restart, garbage tokens, server request counter
reset, unreachable after server_start, run deadline); INVALID when the run dir / pid file is missing, the arm is
wrong, the server is busy at start, foreign traffic, < 10 mid-stream cuts, unreachable before any server_start; pure
helpers (plan crossing, per-request id / usage rules, log scan, grep-logs, compare, missing_check, poller). The arm-Q
wrapper serve_soak_q.py (L5-4 soak v3-Q): serve_soak.py byte-identical at its pin, the wrapper passes a Q launch and
refuses an O one (and serve_soak.py the reverse), tags every JSON it writes "arm": "q" + its own sha, and leaves
serve_soak untouched outside its main."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from .sim_engine import SimEngine
from .test_serve_smoke import KEY, live_server, pod_like_metrics

ROOT = Path(__file__).resolve().parents[2]
RID = "l5s-test"
PID = 4242


def _load_soak():
    sys.path.insert(0, str(ROOT / "scripts" / "tpu"))
    spec = importlib.util.spec_from_file_location("serve_soak", ROOT / "scripts" / "tpu" / "serve_soak.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


soak = _load_soak()


def _load_soak_q():
    """The wrapper imports serve_soak by name (sys.path): its SK is that module, not `soak` above."""
    sys.path.insert(0, str(ROOT / "scripts" / "tpu"))
    spec = importlib.util.spec_from_file_location("serve_soak_q", ROOT / "scripts" / "tpu" / "serve_soak_q.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


soak_q = _load_soak_q()
SERVE_SOAK_PIN = "ad4230fc149bd9a4cff95dabd240c8f74941e4fd13fe22579a824bf3e1934a80"   # the O soak v3 rule's pin
Q_RUNTIME = {"compile_census_skip": ["kv_copy"], "prefill_interleave": True,
             "call_len_table": [["queued", 1, 1], ["free_lane", 4, 2]],
             "expert_placement": "configs/placement/rs1.json"}

# small but complete run on SimEngine (16 lanes, max_seq 4096): >= 100 requests at conc 8, needle, storm 10, fill 16
SIM_ARGS = ["--n", "100", "--len-mix", "40:2,120,400", "--mt-mix", "4,8,16", "--needle-len", "900",
            "--needle-max-tokens", "8", "--storm-lens", "40,200", "--storm-max-tokens", "400", "--poll-s", "0.05",
            "--timeout", "20", "--request-deadline-s", "6", "--request-deadline-per-token-s", "0.01",
            "--deadline-s", "300"]


class HookEngine(SimEngine):
    """SimEngine + a hook called with the submit count, optional leak of cancelled lanes, /health overrides, and the
    needle answer a real model gives (SimEngine prose otherwise)."""

    def __init__(self, tok, hook=None, leak=False, calls_reset_at=None, busy_at_start=False, unready=False,
                 needle=True, loop=None, **kw):
        kw.setdefault("step_s", 0.02)            # requests live long enough for /health polls to see conc 8 under host load
        super().__init__(tok, lanes=16, **kw)
        self.hook, self.leak, self.calls_reset_at, self.busy_at_start = hook, leak, calls_reset_at, busy_at_start
        self.n_sub, self.unready, self.needle = 0, unready, needle
        self.loop = loop          # "greedy" / "all": soak requests (Passage 1xxx) loop one sane sentence

    def submit(self, request):
        self.n_sub += 1
        if self.hook:
            self.hook(self, self.n_sub)
        return super().submit(request)

    def _plan(self, r):
        if self.needle and self.mutant is None and soak.NEEDLE_Q in self.tok.decode(list(r.prompt_ids)):
            return self.tok.encode(" The secret code word is PELICAN-47.") + [self.C100]
        if self.loop and "Passage 1" in self.tok.decode(list(r.prompt_ids))[:24] and (
                self.loop == "all" or not r.temperature):
            return (self.tok.encode(" The river bends twice.") * 400)[:r.max_new_tokens + 1]
        return super()._plan(r)

    def health(self) -> dict:
        h = super().health()
        if self.unready:
            h["ready"] = False
            h["failed"] = "RuntimeError('engine thread died')"
        if self.busy_at_start and self.n_sub == 0:
            h["lanes_busy"] = 1
        n = self.n_sub
        if self.calls_reset_at is not None and n >= self.calls_reset_at:
            n -= self.calls_reset_at
        h["calls"] = {"prefill": n, "decode": n, "spec_decode": 0}
        return h

    def _free(self, k: int) -> None:
        h = self.lanes[k]
        if self.leak and h is not None and h.cancelled.is_set():
            return                                    # a cancelled lane is never returned (leaked slot)
        super()._free(k)


def tpu_log(tmp_path: Path) -> Path:
    return tmp_path / "tpu_logs" / f"tpu_driver.host.user.log.INFO.20261205-000000.{PID}"


def run_dir(tmp_path: Path, rid: str = RID, runtime=None, pid=True) -> Path:
    d = tmp_path / "runs" / rid
    d.mkdir(parents=True)
    rt = dict(soak.EXPECTED_RUNTIME) if runtime is None else runtime
    run = {"run_id": rid, "commit": "abc123", "mode": "serve", "spec": {"enabled": False}, "runtime": rt,
           "control": {}, "server": {"port": 8000}, "paths": {"src": "/dev/shm/ergo/src/abc123"}}
    (d / "run.json").write_text(json.dumps(run), encoding="utf-8")
    ev = '{"ts":1.0,"event":"server_start","rank":0,"run_id":"%s","auth":"on"}\n' % rid
    (d / "rank0.jsonl").write_text('{"ts":0.5,"event":"phase","phase":"load"}\n' + ev, encoding="utf-8")
    (d / "rank0.log").write_text("starting\n" + ev, encoding="utf-8")
    if pid:
        (d / "rank0.pid.json").write_text(json.dumps({"pid": PID, "rank": 0}), encoding="utf-8")
    tpu_log(tmp_path).parent.mkdir(exist_ok=True)
    tpu_log(tmp_path).write_text("I1205 compile ok\n", encoding="utf-8")
    (tmp_path / "tpu_logs" / f"tpu_driver.other.log.INFO.20261205-000000.{PID}1").write_text(
        "W Involuntary full rematerialization (another pid: not ours)\n", encoding="utf-8")
    return d


def run_soak(tmp_path, eng, *extra, metrics="pod", make_dir=True, client=None, **dir_kw):
    if make_dir:
        run_dir(tmp_path, **dir_kw)
    out = tmp_path / "soak.json"
    with live_server(eng, eng.tok, metrics=metrics) as url:
        rc = (client or soak.main)(["--url", url, "--out", str(out), "--api-key", KEY, "--run-id", RID,
                        "--runs-root", str(tmp_path / "runs")] + SIM_ARGS + list(extra))
    return rc, json.loads(out.read_text(encoding="utf-8"))


def st(rep, name):
    return rep["checks"][name]["status"]


def test_stop_ids_pinned():
    from ergo_tpu.config import STOP_IDS
    assert tuple(soak.STOP_IDS) == tuple(STOP_IDS)


def test_default_plan_is_the_preregistered_mix():
    a = soak.build_parser().parse_args(["--run-id", "x", "--out", "x"])
    assert soak.nondefault_args(a) == []                          # the pre-registered invocation lists nothing
    plan = soak.build_plan(a)
    soakr = [p for p in plan if p["kind"] == "soak"]
    assert len(soakr) == 128 >= 100 and a.conc == 8 and a.storm == 10
    assert [p["kind"] for p in plan].index("needle") == 64 and plan[64]["target_len"] == 30000
    combos = {}
    for p in soakr:
        combos[(p["target_len"], p["max_tokens"])] = combos.get((p["target_len"], p["max_tokens"]), 0) + 1
    assert len(combos) == 7 * 4                                   # every length x max_tokens pair is sent
    lens = [p["target_len"] for p in soakr]
    assert {L: lens.count(L) for L in set(lens)} == {65: 24, 256: 24, 1000: 24, 2100: 16, 4200: 16, 8000: 16,
                                                     16000: 8}
    assert sum(p["sampled"] for p in soakr) == 32
    for key in ("max_tokens", "target_len"):                      # sampling crossed with both mixes
        for v in {p[key] for p in soakr}:
            assert {p["sampled"] for p in soakr if p[key] == v} == {True, False}, (key, v)
    assert sorted(p["i"] for p in soakr) == list(range(128))
    assert [p["i"] for p in soakr[:8]] != list(range(8))          # shuffled ...
    assert plan == soak.build_plan(a)                              # ... deterministically
    assert max(p["target_len"] + p["max_tokens"] for p in plan) < 32768 - 16   # inside runtime.max_seq
    assert len(soak.parse_mix(a.storm_after)) == 10 and max(soak.parse_mix(a.storm_after)) <= 34
    a2 = soak.build_parser().parse_args(["--run-id", "x", "--out", "x", "--n", "100", "--tpu-log-dir", "/t"])
    assert soak.nondefault_args(a2) == ["n"]


def _rec(**kw):
    r = {"status": 200, "done": True, "error": None, "finish_reason": "length", "max_tokens": 4,
         "token_ids": [5, 6, 7, 8], "n_prompt_ids": 10, "completion_tokens": 4, "prompt_tokens": 10,
         "text": "The river valley."}
    r.update(kw)
    return r


def test_request_problems():
    P = soak.request_problems
    assert P(_rec(), 4096) == {"whole": True, "ids": [], "sane": [], "blank_stop": False, "oracle_flag": False}
    assert P(_rec(finish_reason="stop", token_ids=[5, 1], completion_tokens=2), 4096)["ids"] == []
    assert P(_rec(finish_reason="stop", token_ids=[5, 248], completion_tokens=2), 4096)["ids"] == []
    assert not P(_rec(status=503), 4096)["whole"]
    assert not P(_rec(done=False), 4096)["whole"]
    assert not P(_rec(finish_reason="error"), 4096)["whole"]
    assert not P(_rec(error="boom"), 4096)["whole"]
    assert P(_rec(token_ids=None), 4096)["ids"] == ["ids_missing"]
    assert P(_rec(completion_tokens=None), 4096)["ids"][0].startswith("usage_missing")
    assert "!=" in P(_rec(completion_tokens=3), 4096)["ids"][0]
    assert "prompt ids" in P(_rec(prompt_tokens=11), 4096)["ids"][0]
    assert "finish length" in P(_rec(token_ids=[5, 6, 7], completion_tokens=3), 4096)["ids"][0]   # short
    assert P(_rec(token_ids=[5, 6], completion_tokens=2, n_prompt_ids=12, prompt_tokens=12), 14)["ids"] == []
    assert "finish stop" in P(_rec(finish_reason="stop", token_ids=[5, 6], completion_tokens=2), 4096)["ids"][0]
    assert P(_rec(token_ids=[], completion_tokens=0), 4096)["ids"] == ["empty_output"]
    assert P(_rec(text="!!!!!!!!!!!!"), 4096)["sane"]
    blank = P(_rec(finish_reason="stop", token_ids=[248], completion_tokens=1, text=""), 4096)   # immediate stop
    assert blank["sane"] == [] and blank["blank_stop"] and blank["ids"] == []
    assert P(_rec(text=""), 4096)["sane"] == ["empty"]            # blank by length is still garbage
    M = soak.prompt_mismatch
    assert M({"n_prompt_ids": 70, "exp_prompt_tokens": 65.0}) is None
    assert M({"n_prompt_ids": 1000, "exp_prompt_tokens": 1080.0}) is None
    assert "expected" in M({"n_prompt_ids": 256, "exp_prompt_tokens": 65.0})
    assert "expected" in M({"n_prompt_ids": 30000, "exp_prompt_tokens": 16000.0})


def _lrec(**kw):
    r = _rec(kind="soak", sampled=False, max_tokens=128, n_prompt_ids=1000, text="ab. ab. ab. ab.")
    r.update(kw)
    return r


def test_loop_flag_and_the_preregistered_oracle_sample():
    """v3: only a whole GREEDY soak request whose only sanity reason is the repeated unit, inside the oracle cap, is
    sent to the oracle; everything else stays a soak_sane FAIL. The sample is fixed by the plan (pre-registered)."""
    F, cap = soak.loop_flag, soak.SOAK_ORACLE_MAX_TOKENS
    assert F(_lrec()) and soak.SS.text_sanity("ab. ab. ab. ab.")[0].startswith(soak.LOOP_REASON)
    assert F(_lrec(n_prompt_ids=cap - 128)) and not F(_lrec(n_prompt_ids=cap - 127))   # over the cap: v2 FAIL
    O = soak.loop_over_cap                                          # ... listed apart (cannot be judged)
    assert O(_lrec(n_prompt_ids=cap - 127)) and not O(_lrec()) and not O(_lrec(n_prompt_ids=cap - 127, sampled=True))
    assert not O(_lrec(n_prompt_ids=cap, text="!!!!!!!!!!!!")) and not O(_lrec(n_prompt_ids=True))
    for kw in ({"sampled": True}, {"kind": "needle"}, {"kind": "fill"}, {"kind": "storm"},
               {"text": "The river valley."},                  # sane: nothing to judge
               {"text": "!!!!!!!!!!!!"},                       # repeated unit + distinct chars + char run: garbage
               {"text": ""}, {"status": 503}, {"done": False}, {"n_prompt_ids": None}, {"sampled": None}):
        assert not F(_lrec(**kw)), kw
    pr = soak.request_problems(_lrec(), 4096)
    assert pr["oracle_flag"] is True and pr["sane"]                 # the reason stays on record
    assert soak.request_problems(_lrec(sampled=True), 4096)["oracle_flag"] is False
    assert soak.request_problems(_rec(), 4096)["oracle_flag"] is False
    a = soak.build_parser().parse_args(["--run-id", "x", "--out", "x"])
    plan = soak.build_plan(a)
    order = soak.oracle_order(plan)
    byi = {p["i"]: p for p in plan if p["kind"] == "soak"}
    assert len(order) == 78 and all(not byi[i]["sampled"] and byi[i]["target_len"] <= 4200 for i in order)
    assert order[:8] == [39, 4, 45, 91, 13, 80, 42, 100] and order == soak.oracle_order(soak.build_plan(a))
    assert soak.oracle_sample(plan, []) == [39, 4, 45, 91]          # pre-registered (v3 rule)
    assert soak.oracle_sample(plan, [4, 91, 30]) == [39, 45, 13, 80]
    s = _bare_soak()                                                # flagged loops: never PASS without the oracle
    for k in soak.REQUIRED:
        s.record(k, "PASS")
    assert s.report()["verdict"] == "PASS" and s.report()["oracle_select"] is None
    s.oracle_select = {"flagged": [30], "sample": [39, 4, 45, 91]}
    assert s.report()["verdict"] == "PENDING-ORACLE" and s.report()["oracle_select"]["flagged"] == [30]
    s.record("soak_whole", "FAIL")
    assert s.report()["verdict"] == "FAIL"


def test_scan_and_grep_logs(tmp_path):
    d = run_dir(tmp_path)
    s = soak.scan_logs(d)
    assert soak.log_max(s, "server_start") == 1 and soak.log_max(s, "worker_error") == 0
    g = soak.grep_logs(d, 0, tmp_path / "tpu_logs")
    assert g["verdict"] == "PASS" and g["pid"] == PID and len(g["files"]) == 3, g   # 2 rank logs + 1 libtpu log
    with open(d / "rank0.log", "a", encoding="utf-8") as f:
        f.write("E external/xla: ... different launch id 7 vs 9\n")
        f.write("W Involuntary full rematerialization of logits\n")
        f.write('{"ts":2,"event":"live_compile","seconds":3.1}\n{"ts":3,"event": "worker_error","error":"x"}\n')
    s = soak.scan_logs(d)
    assert {k: soak.log_max(s, k) for k in soak.HALT_PATTERNS} == {
        "different_launch_id": 1, "involuntary_remat": 1, "worker_error": 1, "live_compile": 1, "server_start": 1}
    assert soak.scan_logs(tmp_path / "nope") == {}
    assert soak.metric_sum('a_total{x="1"} 2\na_total{x="2"} 3.5\nb 1\n', "a_total") == 5.5
    assert soak.metric_sum("b 1\n", "a_total") is None
    # a remat only in the libtpu glog of the rank's pid (warnings never reach stderr) is found
    d2 = run_dir(tmp_path / "b")
    with open(tpu_log(tmp_path / "b"), "a", encoding="utf-8") as f:
        f.write("W1205 Involuntary full rematerialization of a 2 GiB buffer\n")
    g = soak.grep_logs(d2, 0, tmp_path / "b" / "tpu_logs")
    assert g["verdict"] == "FAIL" and g["bad"] == {"involuntary_remat": 1}, g
    (d2 / "rank0.pid.json").unlink()
    assert soak.grep_logs(d2, 0, tmp_path / "b" / "tpu_logs")["verdict"] == "INVALID"
    assert soak.grep_logs(d2, 3, tmp_path / "b" / "tpu_logs")["verdict"] == "INVALID"    # no rank3 logs at all
    assert soak.main(["grep-logs", "--run-dir", str(d), "--rank", "0"]) == 1   # default tpu dir = <root>/tpu_logs


def test_compare(tmp_path, capsys):
    def rep(name, ids):
        p = tmp_path / name
        p.write_text(json.dumps({"requests": [{"kind": "soak", "i": i, "sampled": False, "token_ids": t}
                                              for i, t in enumerate(ids)]}), encoding="utf-8")
        return str(p)
    assert soak.main(["compare", rep("a", [[1], [2], [3]]), rep("b", [[1], [9], [3]])]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["greedy_common"] == 3 and out["identical"] == 2 and out["differ_i"] == [1]


def test_soak_passes_on_correct_server(tok, tmp_path):
    eng = HookEngine(tok).start()
    try:
        rc, rep = run_soak(tmp_path, eng)
    finally:
        eng.stop()
    bad = {k: v["detail"] for k, v in rep["checks"].items() if v["status"] not in ("PASS", "INFO")}
    assert rc == 0 and rep["verdict"] == "PASS", bad
    assert all(st(rep, k) == "PASS" for k in soak.REQUIRED)
    kinds = [r["kind"] for r in rep["requests"]]
    assert kinds.count("soak") == 100 and kinds.count("needle") == 1 and kinds.count("storm") == 10
    assert kinds.count("fill") == 16                              # = /health lanes_total
    s = [r for r in rep["requests"] if r["kind"] == "soak"]
    assert all(r["token_ids"] and len(r["token_ids"]) == r["completion_tokens"] and r["ttft_s"] > 0 for r in s)
    assert len({r["prompt_ids_sha"] for r in s}) == 100           # distinct prompts
    a = soak.build_parser().parse_args(["--run-id", "x", "--out", "x"] + SIM_ARGS)
    assert sum(r["sampled"] for r in s) == sum(p["sampled"] for p in soak.build_plan(a)) > 0
    assert rep["checks"]["storm_disconnects"]["detail"]["cut_mid_stream"] == 10
    assert rep["checks"]["storm_cancel_counted"]["detail"]["cancelled_delta"] >= 10
    assert rep["checks"]["soak_concurrency"]["detail"]["max_busy_queued"] >= 8
    assert eng.max_live >= 8
    end = rep["checks"]["rank0_logs"]["detail"]["end"]
    assert end["rank0.jsonl"]["server_start"] == 1 and f"tpu_logs/{tpu_log(tmp_path).name}" in end
    assert rep["metrics"]["run_json"]["runtime"] == soak.EXPECTED_RUNTIME
    assert rep["metrics"]["run_json"]["commit"] == "abc123" and rep["metrics"]["run_json"]["control"] == {}
    assert rep["n_200"] == rep["checks"]["server_continuity"]["detail"]["requests_delta"]
    assert rep["metrics"]["soak"]["agg_tok_s"] > 0 and rep["metrics"]["soak"]["ttft_s"]["p90"] is not None
    assert "n" in rep["preregistered_args"]["nondefault_args"]    # test args are not the pre-registered ones
    assert "run_id" not in rep["preregistered_args"]["nondefault_args"]
    assert set(rep["client_sha256"]) == {"serve_soak.py", "serve_smoke.py"}


def test_greedy_loops_are_pending_oracle_and_sampled_loops_fail(tok, tmp_path, monkeypatch):
    eng = HookEngine(tok, loop="greedy").start()
    try:
        rc, rep = run_soak(tmp_path, eng)
    finally:
        eng.stop()
    bad = {k: v["detail"] for k, v in rep["checks"].items() if v["status"] not in ("PASS", "INFO")}
    assert rc == 4 and rep["verdict"] == "PENDING-ORACLE" and rep["failed"] == rep["invalid"] == [], bad
    assert all(st(rep, k) == "PASS" for k in soak.REQUIRED)
    s = [r for r in rep["requests"] if r["kind"] == "soak"]
    sel = rep["oracle_select"]
    assert sel["flagged"] == sorted(r["i"] for r in s if soak.loop_flag(r)) and sel["flagged"]
    assert {r["i"] for r in s if r["problems"]["sane"]} == set(sel["flagged"])   # every loop listed, all greedy
    assert not any(r["sampled"] for r in s if r["i"] in sel["flagged"])
    a = soak.build_parser().parse_args(["--run-id", "x", "--out", "x"] + SIM_ARGS)
    assert sel["sample"] == soak.oracle_sample(soak.build_plan(a), sel["flagged"])
    assert rep["checks"]["soak_sane"]["detail"]["n_oracle_flagged"] == len(sel["flagged"])
    eng = HookEngine(tok, loop="all").start()           # sampled requests loop too: a FAIL, as in v2
    try:
        rc, rep = run_soak(tmp_path / "all", eng)
    finally:
        eng.stop()
    assert rc == 1 and rep["verdict"] == "FAIL" and "soak_sane" in rep["failed"]
    sampled = {r["i"] for r in rep["requests"] if r["kind"] == "soak" and r["sampled"]}
    assert {r["i"] for r in rep["checks"]["soak_sane"]["detail"]["bad"]} <= sampled
    assert rep["checks"]["soak_sane"]["detail"]["only_over_cap_loops"] is False
    monkeypatch.setattr(soak, "SOAK_ORACLE_MAX_TOKENS", 0)          # every greedy loop over the oracle cap
    eng = HookEngine(tok, loop="greedy").start()
    try:
        rc, rep = run_soak(tmp_path / "cap", eng)
    finally:
        eng.stop()
    d = rep["checks"]["soak_sane"]["detail"]
    assert rc == 1 and rep["failed"] == ["soak_sane"] and rep["oracle_select"]["flagged"] == []
    assert d["only_over_cap_loops"] is True and d["n_over_cap_loops"] == d["n_bad"] > 0


def _hook_at(n0, fn):
    def hook(eng, n):
        if n == n0:
            fn(eng)
    return hook


def _append(path, line):
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)


def _live_compile(metrics):
    metrics.inc("ergo_live_compiles_total")
    metrics.inc("ergo_backend_compiles_total")


@pytest.mark.parametrize("case,must_fail", [
    ("leak", {"storm_frees_lanes", "health_after"}),
    ("live_compile", {"live_compiles_zero"}),
    ("halt", {"rank0_logs"}),
    ("remat_tpu_log", {"rank0_logs"}),
    ("unready", {"health_green", "health_after"}),
    ("calls_reset", {"health_green"}),
    ("garbage", {"soak_sane", "post_storm_real_content", "needle_recall"}),
    ("requests_reset", {"server_continuity"}),
    ("no_needle", {"needle_recall"}),
])
def test_must_fail(tok, tmp_path, case, must_fail):
    metrics = pod_like_metrics()
    log = tmp_path / "runs" / RID / "rank0.log"
    kw = {"leak": {"leak": True},
          "live_compile": {"hook": _hook_at(30, lambda e: _live_compile(metrics))},
          "halt": {"hook": _hook_at(30, lambda e: _append(log, "F0000 ... collective with a different launch id\n"))},
          "remat_tpu_log": {"hook": _hook_at(30, lambda e: _append(tpu_log(tmp_path), "W Involuntary full "
                                                                   "rematerialization of logits\n"))},
          "unready": {"hook": _hook_at(30, lambda e: setattr(e, "unready", True))},
          "calls_reset": {"calls_reset_at": 40}, "garbage": {"mutant": "garbage"},
          "requests_reset": {"hook": _hook_at(30, lambda e: metrics.inc("ergo_server_requests_total", -1000))},
          "no_needle": {"needle": False}}[case]
    eng = HookEngine(tok, **kw).start()
    try:
        rc, rep = run_soak(tmp_path, eng, metrics=metrics)
    finally:
        eng.stop()
    failed = {k for k, v in rep["checks"].items() if v["status"] == "FAIL"}
    assert rc == 1 and rep["verdict"] == "FAIL", (case, failed)
    assert must_fail <= failed, (case, failed)


def test_red_health_at_start_is_fail(tok, tmp_path):
    eng = HookEngine(tok, unready=True).start()        # the engine failed closed after an earlier run
    try:
        rc, rep = run_soak(tmp_path, eng)
    finally:
        eng.stop()
    assert rc == 1 and rep["verdict"] == "FAIL" and rep["failed"] == ["start_idle"], rep["failed"]
    assert rep["checks"]["start_idle"]["detail"]["reason"] == "engine_unhealthy_at_start"
    assert rep["requests"] == [] and eng.n_sub == 0


@pytest.mark.parametrize("case,extra,dir_kw,want_invalid", [
    ("missing_run_dir", [], None, ["rank0_logs", "run_arm"]),
    ("missing_pid", [], {"pid": False}, ["rank0_logs"]),
    ("wrong_arm", [], {"runtime": {"compile_census_skip": ["kv_copy"], "allow_live_compile": True}}, ["run_arm"]),
    ("few_cuts", ["--storm-max-tokens", "2"], {}, ["storm_disconnects"]),
    ("foreign_traffic", [], {}, ["server_continuity"]),
])
def test_invalid(tok, tmp_path, case, extra, dir_kw, want_invalid):
    metrics = pod_like_metrics()
    hook = _hook_at(30, lambda e: metrics.inc("ergo_server_requests_total", 50)) if case == "foreign_traffic" else None
    eng = HookEngine(tok, hook=hook).start()
    try:
        rc, rep = run_soak(tmp_path, eng, *extra, metrics=metrics, make_dir=dir_kw is not None, **(dir_kw or {}))
    finally:
        eng.stop()
    assert rc == 3 and rep["verdict"] == "INVALID" and rep["invalid"] == want_invalid, (rep["failed"], rep["invalid"])


def test_busy_at_start_is_invalid(tok, tmp_path):
    eng = HookEngine(tok, busy_at_start=True).start()
    try:
        rc, rep = run_soak(tmp_path, eng, "--soak-settle-s", "0.3")
    finally:
        eng.stop()
    assert rc == 3 and rep["verdict"] == "INVALID" and rep["invalid"] == ["start_idle"]
    assert rep["requests"] == [] and eng.n_sub == 0             # nothing sent after an INVALID start


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("started", [False, True])
def test_unreachable(tmp_path, monkeypatch, started):
    monkeypatch.setattr(soak, "UNREACHABLE_WAIT_S", 0.0)
    if started:
        run_dir(tmp_path)              # the launch logged server_start, then went away = it died
    out = tmp_path / "u.json"
    rc = soak.main(["--url", f"http://127.0.0.1:{_closed_port()}", "--out", str(out), "--api-key", KEY,
                    "--run-id", RID, "--runs-root", str(tmp_path / "runs")])
    rep = json.loads(out.read_text(encoding="utf-8"))
    if started:
        assert rc == 1 and rep["verdict"] == "FAIL" and rep["failed"] == ["unreachable_after_server_start"]
    else:
        assert rc == 2 and rep["verdict"] == "INVALID" and rep["invalid"] == ["unreachable"]


def test_run_deadline_is_fail(tok, tmp_path):
    run_dir(tmp_path)
    eng = HookEngine(tok).start()
    exits = []
    try:
        with live_server(eng, eng.tok) as url:
            args = soak.build_parser().parse_args(["--url", url, "--out", str(tmp_path / "d.json"), "--api-key", KEY,
                                                   "--run-id", RID, "--runs-root", str(tmp_path / "runs")]
                                                  + SIM_ARGS + ["--deadline-s", "1.0"])
            client = soak.SS.Client(url, KEY, args.timeout, deadline_base_s=args.request_deadline_s,
                                    deadline_per_token_s=args.request_deadline_per_token_s)
            s = soak.Soak(args, client)
            s.exit_fn = exits.append
            rc = s.run()
    finally:
        eng.stop()
    rep = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    assert rc == 1 and exits == [1] and rep["verdict"] == "FAIL" and "run_deadline" in rep["failed"]
    assert "missing_check" in rep["failed"] and rep["deadline_s"] == 1.0


def _bare_soak(cls=None, **args):
    cls = cls or soak.Soak
    s = cls.__new__(cls)
    s.checks, s.metrics, s.requests, s.health_stats, s.health_bad, s._calls_decreased = {}, {}, [], {}, [], []
    s.n_200 = s.n_sent = 0
    s.t0, s.phase = time.perf_counter(), "soak"
    s._hlock, s._cnt, s._poll_stop = threading.Lock(), threading.Lock(), threading.Event()
    s.a = types.SimpleNamespace(**{"run_id": RID, "url": "u", "needle_len": 900, **args})
    s.record = lambda name, result, **d: s.checks.__setitem__(name, {"status": result, "detail": d})
    return s


def test_missing_check_and_poller(monkeypatch):
    s = _bare_soak()
    monkeypatch.setattr(soak, "nondefault_args", lambda a: [])
    s.record("start_idle", "PASS")
    s.record("soak_whole", "PASS")
    rep = s.report()
    assert rep["verdict"] == "FAIL" and "missing_check" in rep["failed"]
    assert "rank0_logs" in rep["checks"]["missing_check"]["detail"]["missing"]
    s2 = _bare_soak()
    s2.record("start_idle", "INVALID")
    assert s2.report()["failed"] == []                            # nothing else runs after a non-PASS start
    s3 = _bare_soak(poll_s=0.01)                                  # a malformed /health raises in the poller
    s3.health = lambda: (_ for _ in ()).throw(ValueError("invalid literal for int(): 'x'"))
    th = threading.Thread(target=s3._poller, daemon=True)
    th.start()
    time.sleep(0.1)
    s3._poll_stop.set()
    th.join(2)
    assert s3.health_stats["soak"]["bad"] >= 1 and "ValueError" in s3.health_bad[0]["error"]


def test_server_continuity_rules(tmp_path):
    s = _bare_soak()
    s.n_200, s.n_sent = 10, 12
    s.snap0 = {"requests": 100.0, "backend": 5.0, "live": None}
    s.run_dir, s.logs0, s.tpu_log_dir = tmp_path / "nonexistent", {}, tmp_path / "tpu_logs"
    for delta, want in ((10, "PASS"), (12, "PASS"), (9, "FAIL"), (13, "INVALID")):
        s.health = lambda: {"status": 200, "ready": True, "lanes_busy": 0, "queued": 0}
        s.snapshot = lambda d=delta: {"status": 200, "live": None, "backend": 5.0, "requests": 100.0 + d,
                                      "cancelled": None}
        s.end()
        assert s.checks["server_continuity"]["status"] == want, delta
        assert s.checks["live_compiles_zero"]["status"] == "PASS"


# ------------------------------------------------------------------------------------------------ arm Q (v3-Q)
def test_serve_soak_stays_at_the_v3_pin_and_the_wrapper_reuses_it():
    """serve_soak.py is byte-identical to the O soak v3 pin; importing the wrapper patches nothing; Q's runtime is O's
    plus exactly LC3 v3 arm Q's serving keys (no flight_recorder_path)."""
    assert hashlib.sha256((ROOT / "scripts" / "tpu" / "serve_soak.py").read_bytes()).hexdigest() == SERVE_SOAK_PIN
    SK = soak_q.SK
    assert SK.EXPECTED_RUNTIME == soak.EXPECTED_RUNTIME and SK.Soak is not soak_q.SoakQ
    assert SK.client_sha256 is soak_q._BASE_CLIENT_SHA256 and SK.reachable.__module__ == SK.__name__
    assert soak_q.Q_RUNTIME == Q_RUNTIME and soak_q.ARM == "q"
    extra = {k: v for k, v in Q_RUNTIME.items() if k not in soak.EXPECTED_RUNTIME}
    assert extra == {"prefill_interleave": True, "call_len_table": [["queued", 1, 1], ["free_lane", 4, 2]]}
    assert all(Q_RUNTIME[k] == v for k, v in soak.EXPECTED_RUNTIME.items())
    assert "flight_recorder_path" not in Q_RUNTIME
    cs = soak_q.client_sha256()
    assert set(cs) == {"serve_soak.py", "serve_smoke.py", "serve_soak_q.py"} and cs["serve_soak.py"] == SERVE_SOAK_PIN
    assert cs["serve_soak_q.py"] == hashlib.sha256((ROOT / "scripts" / "tpu" / "serve_soak_q.py").read_bytes()
                                                   ).hexdigest()
    with soak_q.q_arm({}):                                        # patched inside, restored after (even on error)
        assert SK.EXPECTED_RUNTIME == Q_RUNTIME and SK.Soak is soak_q.SoakQ and SK.client_sha256() == cs
    assert SK.EXPECTED_RUNTIME == soak.EXPECTED_RUNTIME and SK.Soak is not soak_q.SoakQ
    with pytest.raises(RuntimeError), soak_q.q_arm({}):
        raise RuntimeError("boom")
    assert SK.EXPECTED_RUNTIME == soak.EXPECTED_RUNTIME and SK.client_sha256 is soak_q._BASE_CLIENT_SHA256


@pytest.mark.parametrize("client,runtime,want", [
    ("q", Q_RUNTIME, "PASS"),
    ("q", None, "INVALID"),                                       # an O launch under the Q client
    ("q", dict(Q_RUNTIME, flight_recorder_path="flight.jsonl"), "INVALID"),    # LC3's Q, not the soak arm
    ("o", Q_RUNTIME, "INVALID"),                                  # a Q launch under the O client
])
def test_q_wrapper_judges_the_q_arm(tok, tmp_path, client, runtime, want):
    eng = HookEngine(tok).start()
    try:
        rc, rep = run_soak(tmp_path, eng, client=soak_q.main if client == "q" else None, runtime=runtime)
    finally:
        eng.stop()
    rt = rep["metrics"]["run_json"]["runtime"]
    assert rt == (soak.EXPECTED_RUNTIME if runtime is None else runtime)
    if want == "PASS":
        bad = {k: v["detail"] for k, v in rep["checks"].items() if v["status"] not in ("PASS", "INFO")}
        assert rc == 0 and rep["verdict"] == "PASS", bad
        assert all(st(rep, k) == "PASS" for k in soak.REQUIRED)
    else:
        assert rc == 3 and rep["verdict"] == "INVALID", (rep["failed"], rep["invalid"])
        assert rep["invalid"] == ["run_arm"] and rep["failed"] == []
        assert any("runtime" in x for x in rep["checks"]["run_arm"]["detail"]["invalid"])
    if client == "q":
        assert rep["arm"] == "q" and rep["expected_runtime"] == Q_RUNTIME and "v3-Q" in rep["rule"]
        assert rep["client_sha256"] == soak_q.client_sha256()
        assert rep["preregistered_args"]["nondefault_args"] == soak.nondefault_args(
            soak.build_parser().parse_args(["--run-id", "x", "--out", "x"] + SIM_ARGS))
    else:
        assert "arm" not in rep and set(rep["client_sha256"]) == {"serve_soak.py", "serve_smoke.py"}
    assert soak_q.SK.EXPECTED_RUNTIME == soak.EXPECTED_RUNTIME and soak_q.SK.Soak is not soak_q.SoakQ


@pytest.mark.parametrize("started", [False, True])
def test_q_wrapper_unreachable_is_tagged(tmp_path, monkeypatch, started):
    monkeypatch.setattr(soak_q.SK, "UNREACHABLE_WAIT_S", 0.0)
    if started:
        run_dir(tmp_path, runtime=Q_RUNTIME)
    out = tmp_path / "u.json"
    rc = soak_q.main(["--url", f"http://127.0.0.1:{_closed_port()}", "--out", str(out), "--api-key", KEY,
                      "--run-id", RID, "--runs-root", str(tmp_path / "runs")])
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rc == (1 if started else 2) and rep["verdict"] == ("FAIL" if started else "INVALID")
    assert rep["arm"] == "q" and rep["client_sha256"] == soak_q.client_sha256()
    assert soak_q.SK.reachable.__module__ == soak_q.SK.__name__


def test_q_wrapper_report_and_deadline_report_carry_the_arm(monkeypatch):
    s = _bare_soak(cls=soak_q.SoakQ)
    monkeypatch.setattr(soak_q.SK, "nondefault_args", lambda a: [])
    s.record("start_idle", "INVALID")
    with soak_q.q_arm({}):
        rep = s.report(["run_deadline"])                         # what _on_deadline writes
    assert rep["arm"] == "q" and rep["failed"] == ["run_deadline"] and rep["expected_runtime"] == Q_RUNTIME
    assert set(rep["client_sha256"]) == {"serve_soak.py", "serve_smoke.py", "serve_soak_q.py"}
    o = _bare_soak()
    o.record("start_idle", "INVALID")
    monkeypatch.setattr(soak, "nondefault_args", lambda a: [])
    assert "arm" not in o.report()                               # serve_soak.py alone: no arm field (= arm o)
