"""scripts/tpu/serve_smoke.py (L5 serving matrix) against the REAL OpenAI server (create_app + uvicorn on a socket):
backed by SimEngine (lanes + queue, real tokenizer and output grammar) for the whole matrix, with must-FAIL mutants
(lane-permuted / garbage / id-0 / nondeterministic tokens while /health stays green; auth off), and (slow) by the real
TINY engine on 32 CPU devices for the engine-dependent part (equality under concurrency + queueing, cancel, errors)."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from .sim_engine import SimEngine

ROOT = Path(__file__).resolve().parents[2]
KEY = "smoke-key-123"


def _load_smoke():
    spec = importlib.util.spec_from_file_location("serve_smoke", ROOT / "scripts" / "tpu" / "serve_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


smoke = _load_smoke()


def pod_like_metrics(live: float = 0.0, labels: dict | None = None):
    """A /metrics registry shaped like the pod's (worker.py create_app(metrics=observe.METRICS) with the compile watch
    installed): many families that sort before ergo_live_compiles_total, so the live line sits far past 500 chars."""
    from ergo_tpu.runtime.observe import SPEC_METRICS, Metrics
    m = Metrics()
    m.inc("ergo_backend_compiles_total", 412)
    m.inc("ergo_compile_cache_hits_total", 400)
    m.inc("ergo_decode_padded_lanes_total", 12345)
    m.inc("ergo_generated_tokens_total", 98765)
    for name in SPEC_METRICS:
        m.inc(name, 1.0, preset="serve-spec-2lane")
    for k in range(20):
        m.set("ergo_hbm_bytes", 1e9 + k, device=str(k))
    if live:
        m.inc("ergo_live_compiles_total", live, **(labels or {}))
    return m


@contextlib.contextmanager
def live_server(engine, tok, api_key=KEY, metrics="pod"):
    import uvicorn
    from ergo_tpu.serving.openai_server import create_app
    if metrics == "pod":
        metrics = pod_like_metrics()
    app = create_app(engine, tok, api_key=api_key, model_id="amazon-ergo", enable_ui=False, metrics=metrics)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(500):
            if server.started:
                break
            time.sleep(0.02)
        assert server.started
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        th.join(10)


# small but complete matrix: 16 lanes, conc16 / shuf8 / stag8 / conc32 (> lanes: queueing)
SIM_ARGS = ["--lens", "50,300,1000", "--conc-lens", "40,120", "--eq-max-tokens", "12", "--metrics-max-tokens", "16",
            "--chat-max-tokens", "64", "--stag-interval", "0.02", "--timeout", "60"]
GATING = {"health_ready", "models", "ready_real_completion", "greedy_rerun_equal", "stream_equals_buffered",
          "max_tokens_length", "stop_string", "seeded_sampling_repro", "chat_thinking", "chat_stream_equals_buffered",
          "chat_no_thinking", "chat_tool_call", "seq_complete", "distinct_outputs", "lengths_complete",
          "knowledge_facts", "seed_variation",
          "cancel_frees_lane", "health_after", "live_compiles_zero", "garbage_detector"} | {
    f"{s}_{k}" for s in ("conc16", "shuf8", "stag8", "conc32") for k in ("complete", "equality")} | {
    "error_auth_missing_401", "error_auth_bad_401", "error_oversize_prompt_400", "error_ctx_overflow_400",
    "error_temperature_400", "error_top_p_400", "error_n2_400", "error_logprobs_400", "error_max_tokens_zero_400",
    "error_unknown_model_404", "error_empty_messages_400", "error_malformed_json_400"}


def run_smoke(url, out: Path, *extra, key=KEY):
    argv = ["--url", url, "--out", str(out)] + (["--api-key", key] if key else []) + SIM_ARGS + list(extra)
    rc = smoke.main(argv)
    return rc, json.loads(out.read_text(encoding="utf-8"))


def status(rep, name):
    return rep["checks"][name]["status"]


def test_text_sanity():
    ok = ["The answer is 42.", " Paris.", "4", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10", "Über café — 東京 ok"]
    for t in ok:
        assert smoke.text_sanity(t) == [], t
    bad = {"": "empty", "   ": "empty", "!!!!!!!!!!!!": "repeated", "<unk><unk><unk><unk>": "repeated",
           "the the the the the ": "repeated", "���ab": "replacement", "ab\x00\x00\x00cd": "control",
           "abababababa x": None}
    for t, why in bad.items():
        r = smoke.text_sanity(t)
        if why is None:
            continue
        assert r and any(why in x for x in r), (t, r)
    assert smoke.text_sanity("abababababa x") == []        # not purely periodic: sane


def test_api_key_resolution(tmp_path, monkeypatch):
    f = tmp_path / "k"
    f.write_text(" filekey \n", encoding="utf-8")
    ns = smoke.build_parser().parse_args
    monkeypatch.delenv("ERGO_API_KEY", raising=False)
    monkeypatch.delenv("ERGO_API_KEY_FILE", raising=False)
    monkeypatch.setattr(smoke, "DEFAULT_KEY_FILE", str(tmp_path / "absent"))
    assert smoke.resolve_api_key(ns(["--out", "x", "--api-key", "a", "--api-key-file", str(f)])) == "a"
    assert smoke.resolve_api_key(ns(["--out", "x", "--api-key-file", str(f)])) == "filekey"
    monkeypatch.setenv("ERGO_API_KEY", "envkey")
    assert smoke.resolve_api_key(ns(["--out", "x"])) == "envkey"
    monkeypatch.setenv("ERGO_API_KEY_FILE", str(f))
    assert smoke.resolve_api_key(ns(["--out", "x"])) == "filekey"
    monkeypatch.delenv("ERGO_API_KEY_FILE")
    monkeypatch.delenv("ERGO_API_KEY")
    assert smoke.resolve_api_key(ns(["--out", "x"])) is None
    monkeypatch.setattr(smoke, "DEFAULT_KEY_FILE", str(f))      # pod default /dev/shm/ergo/state/api-key
    assert smoke.resolve_api_key(ns(["--out", "x"])) == "filekey"
    # an explicitly named key file that does not exist is an error, never a fall-through to another key
    missing = str(tmp_path / "missing")
    with pytest.raises(ValueError):
        smoke.resolve_api_key(ns(["--out", "x", "--api-key-file", missing]))
    monkeypatch.setenv("ERGO_API_KEY_FILE", missing)
    with pytest.raises(ValueError):
        smoke.resolve_api_key(ns(["--out", "x"]))
    rc = smoke.main(["--out", str(tmp_path / "o.json"), "--url", "http://127.0.0.1:9", "--api-key-file", missing])
    assert rc == 2 and json.loads((tmp_path / "o.json").read_text())["gating_failed"] == ["api_key"]


def test_unreachable_exits_2(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    rc = smoke.main(["--url", f"http://127.0.0.1:{port}", "--out", str(tmp_path / "o.json"), "--timeout", "2"])
    assert rc == 2
    assert json.loads((tmp_path / "o.json").read_text())["verdict"] == "FAIL"


def test_matrix_passes_on_correct_server(tok, tmp_path):
    eng = SimEngine(tok, lanes=16, step_s=0.01).start()      # 10 ms steps: conc16 arrivals overlap fully
    try:
        with live_server(eng, tok) as url:
            rc, rep = run_smoke(url, tmp_path / "smoke.json")
    finally:
        eng.stop()
    failed = {k: v["detail"] for k, v in rep["checks"].items() if v["status"] == "FAIL"}
    assert rc == 0 and rep["verdict"] == "PASS", failed
    assert rep["skipped"] == []
    assert GATING <= {k for k, v in rep["checks"].items() if v["gating"]}, GATING - set(rep["checks"])
    assert all(rep["checks"][k]["status"] == "PASS" for k in GATING)
    assert eng.max_live >= 8                                       # the client really overlaps requests
    assert eng.max_queued > 0                                      # conc32 queued on the engine side
    m = rep["metrics"]
    assert rep["checks"]["conc32_queueing"]["detail"]["exceeds_lanes"]
    assert rep["checks"]["live_compiles_zero"]["detail"]["compile_watch_present"]
    assert rep["checks"]["live_compiles_zero"]["detail"]["metrics_chars"] > 500
    for name in ("conc16_equality", "shuf8_equality", "stag8_equality", "conc32_equality"):
        d = rep["checks"][name]["detail"]
        assert d["exact"] == d["n"] and d["divergences"] == [] and d["cross_request"] == [], (name, d)
    for lvl in ("conc1_sequential", "conc16", "shuf8", "stag8", "conc32"):
        assert m[lvl]["ok"] == m[lvl]["n"] and m[lvl]["agg_tok_s"] > 0 and m[lvl]["ttft_s_median"] is not None
        # LC3+ A/B input: the largest stall between two streamed deltas (eq set: 32 tokens, several events)
        assert 0 < m[lvl]["inter_token_gap_s_median"] <= m[lvl]["max_inter_token_gap_s"], m[lvl]
    assert [r["target_tokens"] for r in m["lengths"]] == [50, 300, 1000]
    pt = [r["prompt_tokens"] for r in m["lengths"]]
    assert all(abs(p - t) <= max(20, 0.25 * t) for p, t in zip(pt, (50, 300, 1000))), pt   # measured lengths
    assert all(r["ttft_s"] > 0 and r["decode_tok_s"] > 0 for r in m["lengths"])
    assert rep["checks"]["cancel_frees_lane"]["detail"]["disconnected"]
    # the LC3 checks are opt-in: absent from the default matrix (L5 runs unchanged)
    assert not {"stall_complete", "stall_equality", "stall_covered", "cancel_prefill_frees_lane"} & set(rep["checks"])
    assert "stall" not in m
    assert "token_ids" not in rep                     # --token-ids is opt-in (L5 v2): the default JSON has no ids


def test_token_ids_opt_in_feeds_the_l5_oracle_todo(tok, tmp_path):
    """--token-ids (L5 v2 rule d'): every request of the equality sets, the stall set and their solo references is
    saved with its prompt ids and every generated id, consistent with the server's usage counts; the checks are the
    same as without the flag; l5_oracle builds a complete todo from the JSON (no prep_invalid reason)."""
    eng = SimEngine(tok, lanes=16, step_s=0.01).start()
    try:
        with live_server(eng, tok) as url:
            rc, rep = run_smoke(url, tmp_path / "l5x-r1.json", "--token-ids", *LC3_ARGS)
    finally:
        eng.stop()
    assert rc == 0 and rep["verdict"] == "PASS", rep["gating_failed"]
    sets = rep["token_ids"]["sets"]
    want = {"seq": 32, "conc16": 16, "shuf8": 8, "stag8": 8, "conc32": 32, "stall": 9, "stall_ref": 2}
    assert {k: len(v) for k, v in sets.items()} == want
    for name, recs in sets.items():
        for i, r in recs.items():
            assert r["status"] == 200 and r["done"] and r["finish_reason"] in ("stop", "length"), (name, i)
            assert len(r["token_ids"]) == r["completion_tokens"] > 0 and len(r["prompt_token_ids"]) == r["prompt_tokens"]
    assert sets["conc32"]["5"]["prompt_token_ids"] == sets["seq"]["5"]["prompt_token_ids"]
    assert sets["conc32"]["5"]["token_ids"] == sets["seq"]["5"]["token_ids"]      # correct engine: batched == solo
    spec = importlib.util.spec_from_file_location("l5_oracle_s", ROOT / "scripts" / "tpu" / "l5_oracle.py")
    L5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L5)
    sm = L5.load_smokes([str(tmp_path / "l5x-r1.json")], [])
    header = {"contract_sha": "x", "gate_spec": {}, "vocab_size": 10, "special_ids": [], "mxfp8_act": True,
              "round_route_weights_bf16": False, "shared_layout": "in_out", "key_params": {}}
    todo, res = L5.build(sm, header, "l5o-x", tokenizer=tok)
    assert res["prep_invalid_reasons"] == [] and res["serving_defects"] == [] and res["health"] is True
    # text_check on the real HTTP path: prompt ids == encode(prompt text), client text == parser(ids)
    assert res["text_check"]["ok"] is True and res["text_check"]["n_checked"] == len(todo["items"])
    assert len(todo["items"]) == 32 + 16 + 8 + 8 + 32 + 9 + 2     # every set, solo references included
    # a client text that is not the parse of the judged ids is a serving defect (FAIL), not INVALID
    j = json.loads((tmp_path / "l5x-r1.json").read_text(encoding="utf-8"))
    j["token_ids"]["sets"]["conc16"]["3"]["text"] = j["token_ids"]["sets"]["conc16"]["4"]["text"] + "x"
    (tmp_path / "l5x-r2.json").write_text(json.dumps(j), encoding="utf-8")
    _, res2 = L5.build(L5.load_smokes([str(tmp_path / "l5x-r2.json")], []), header, "l5o-x", tokenizer=tok)
    assert res2["text_check"]["ok"] is False and res2["health"] is False
    assert any("conc16/3" in d for d in res2["serving_defects"])
    assert all(r["n_equal"] == r["n"] for r in res["solo_vs_batched"])


LC3_ARGS = ["--stall-long-len", "2000", "--stall-n", "8", "--stall-max-tokens", "60", "--stall-interval", "0.02",
            "--stall-long-pos", "4", "--cancel-prefill-len", "1500", "--cancel-prefill-wait-s", "0.2",
            "--cancel-settle-s", "10"]


def test_lc3_opt_in_checks_pass_on_correct_server(tok, tmp_path):
    """Review fix (PLAN LC3 pass case in serve_smoke): the stall set (8 short count chats + one long prompt, staggered)
    and the cancel-before-first-token check PASS on a correct server, with their metrics."""
    eng = SimEngine(tok, lanes=16, step_s=0.01).start()
    try:
        with live_server(eng, tok) as url:
            rc, rep = run_smoke(url, tmp_path / "smoke.json", *LC3_ARGS)
    finally:
        eng.stop()
    failed = {k: v["detail"] for k, v in rep["checks"].items() if v["status"] == "FAIL"}
    assert rc == 0 and rep["verdict"] == "PASS", failed
    for name in ("stall_complete", "stall_equality", "stall_covered", "cancel_prefill_frees_lane"):
        assert rep["checks"][name]["status"] == "PASS" and rep["checks"][name]["gating"], name
    d = rep["checks"]["stall_equality"]["detail"]
    assert d["n"] == 9 and d["exact"] == 9 and d["group_exact_frac"] == {"stall": 1.0}
    st = rep["metrics"]["stall"]
    assert st["n_short"] == 8 and st["long_pos"] == 4 and st["covered"] is True
    assert abs(st["long_prompt_tokens"] - 2000) <= 500 and st["long_chunks"] == -(-st["long_prompt_tokens"] // 1024)
    assert st["chunk_s_est"] > 0 and st["max_inter_token_gap_s"] >= st["inter_token_gap_s_median"] > 0
    assert len(st["short_max_gap_s"]) == 8 and st["short_ttft_after_long_s_max"] is not None
    c = rep["checks"]["cancel_prefill_frees_lane"]["detail"]
    assert c["bg_status"] == 200 and c["settle_s"] is not None and c["next_status"] == 200
    assert c["mid_prefill"] is False                    # SimEngine has no prefill jobs (no `prefilling` in /health)


def test_lc3_stall_equality_catches_lane_permutation(tok, tmp_path):
    eng = SimEngine(tok, lanes=16, step_s=0.01, mutant="permute").start()
    try:
        with live_server(eng, tok) as url:
            rc, rep = run_smoke(url, tmp_path / "smoke.json", *LC3_ARGS)
    finally:
        eng.stop()
    assert rc == 1 and rep["checks"]["stall_equality"]["status"] == "FAIL"


def test_lc3_stall_covered_fails_when_shorts_end_before_the_long_prefill(tok, tmp_path):
    """stall_covered FAILs when no short chat is streaming during the long prompt's wait (the set did not measure the
    stall): every short ends long before the long prompt is submitted."""
    eng = SimEngine(tok, lanes=16, step_s=0.01).start()
    try:
        with live_server(eng, tok) as url:
            args = [a for a in LC3_ARGS]
            args[args.index("--stall-max-tokens") + 1] = "2"
            args[args.index("--stall-interval") + 1] = "0.5"
            rc, rep = run_smoke(url, tmp_path / "smoke.json", *args)
    finally:
        eng.stop()
    assert rep["checks"]["stall_covered"]["status"] == "FAIL", rep["checks"]["stall_covered"]
    assert rep["metrics"]["stall"]["covered"] is False


def test_lc3_bar_script(tmp_path):
    """scripts/tpu/lc3_bar.py: bar = chunk_s_est + largest chunks==0 call_ms + margin; both gaps must be within."""
    spec = importlib.util.spec_from_file_location("lc3_bar", ROOT / "scripts" / "tpu" / "lc3_bar.py")
    bar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bar)
    flight = [json.dumps(r) for r in (
        {"op": "decode", "chunks": 0, "call_ms": 900.0, "n_steps": 10},
        {"op": "decode", "chunks": 1, "call_ms": 1500.0, "n_steps": 10},
        {"op": "spec_decode", "chunks": 0, "call_ms": 1000.0, "n_steps": 10},
        {"op": "decode", "call_ms": 5000.0, "n_steps": 10})] + ["", "junk"]
    smoke_ok = {"metrics": {"stall": {"chunk_s_est": 0.5, "max_inter_token_gap_s": 1.6, "covered": True},
                            "conc16": {"max_inter_token_gap_s": 1.2}}}
    rc, out = bar.evaluate(smoke_ok, flight, 0.25)
    assert rc == 0 and out["verdict"] == "PASS" and out["call_s"] == 1.0 and out["n_call_records"] == 2
    assert out["bar_s"] == 1.75 and out["call_s_robust"] == 0.95 and out["verdict_robust"] == "PASS"
    # (h'): a host stall absorbed into one pipelined call inflates call_s (h passes) but not the robust bar
    stalled = flight + [json.dumps({"op": "decode", "chunks": 0, "call_ms": 20000.0, "n_steps": 10})]
    smoke_stall = json.loads(json.dumps(smoke_ok))
    smoke_stall["metrics"]["stall"]["max_inter_token_gap_s"] = 15.0
    rc, out = bar.evaluate(smoke_stall, stalled, 0.25)
    assert out["verdict_h"] == "PASS" and out["call_s_robust"] == 1.0 and out["verdict_robust"] == "FAIL"
    assert rc == 1 and out["verdict"] == "FAIL" and out["over_robust_s"] == {"stall": 13.25}
    rc, out = bar.evaluate(smoke_ok, [json.dumps({"op": "decode", "chunks": 0, "call_ms": 9.0})])   # no n_steps
    assert rc == 2 and out["missing"] == ["call_s_robust"]
    smoke_bad = json.loads(json.dumps(smoke_ok))
    smoke_bad["metrics"]["conc16"]["max_inter_token_gap_s"] = 2.3      # two chunks + one call
    rc, out = bar.evaluate(smoke_bad, flight, 0.25)
    assert rc == 1 and out["verdict"] == "FAIL" and out["over_s"] == {"conc16": 0.55}
    rc, out = bar.evaluate({"metrics": {"conc16": {"max_inter_token_gap_s": 1.0}}}, flight)
    assert rc == 2 and out["verdict"] == "MISSING" and "chunk_s" in out["missing"]
    rc, out = bar.evaluate(smoke_ok, [json.dumps({"op": "decode", "call_ms": 1.0})])     # no chunks field: fail closed
    assert rc == 2 and "call_s" in out["missing"]
    p, f = tmp_path / "s.json", tmp_path / "flight.jsonl"
    p.write_text(json.dumps(smoke_ok), encoding="utf-8")
    f.write_text("\n".join(flight), encoding="utf-8")
    assert bar.main(["--smoke", str(p), "--flight", str(f)]) == 0


@pytest.mark.parametrize("mutant,must_fail", [
    ("permute", {"conc16_equality", "conc32_equality", "shuf8_equality"}),
    ("garbage", {"ready_real_completion", "garbage_detector", "seq_complete", "chat_thinking"}),
    ("zero", {"ready_real_completion", "garbage_detector", "seq_complete"}),
    ("nondet", {"greedy_rerun_equal", "conc16_equality", "stream_equals_buffered", "seeded_sampling_repro"}),
    ("wrongfacts", {"ready_real_completion", "knowledge_facts", "chat_thinking", "chat_no_thinking",
                    "chat_tool_call"}),
    ("temp0", {"seed_variation"}),
    ("badlanes", {"conc32_equality"}),   # conc32 > 16 lanes always reaches lanes 8-15; conc16 may not under load
])
def test_mutants_fail_the_matrix(tok, tmp_path, mutant, must_fail):
    """Health stays green (the engine reports ready) while tokens are wrong: the matrix must FAIL (DR#16, DR#17)."""
    eng = SimEngine(tok, lanes=16, mutant=mutant).start()
    try:
        with live_server(eng, tok) as url:
            rc, rep = run_smoke(url, tmp_path / "smoke.json")
    finally:
        eng.stop()
    assert rc == 1 and rep["verdict"] == "FAIL"
    assert status(rep, "health_ready") == "PASS"                    # green health ...
    assert must_fail <= set(rep["gating_failed"]), (must_fail - set(rep["gating_failed"]), rep["gating_failed"])
    if mutant in ("permute", "badlanes"):                          # ... solo is right, only concurrency is wrong
        assert status(rep, "greedy_rerun_equal") == "PASS" and status(rep, "seq_complete") == "PASS"
    if mutant == "permute":
        assert rep["checks"]["conc16_equality"]["detail"]["cross_request"]
    if mutant == "badlanes":     # half the lanes wrong: not a lane swap (no cross match), but early + fraction bars
        d = rep["checks"]["conc32_equality"]["detail"]
        assert d["cross_request"] == [] and len(d["early_divergences"]) > d["max_early"], d
        assert set(d["needs_near_tie_check"]) == {r["i"] for r in d["divergences"]} and d["exact"] < d["n"]
    if mutant == "wrongfacts":   # fluent wrong text: the garbage detector alone would let it through
        assert status(rep, "garbage_detector") == "PASS"
    if mutant == "temp0":
        assert status(rep, "seeded_sampling_repro") == "PASS" and rep["gating_failed"] == ["seed_variation"]


def test_auth_off_server_fails(tok, tmp_path):
    eng = SimEngine(tok, lanes=16).start()
    try:
        with live_server(eng, tok, api_key=None) as url:
            rc, rep = run_smoke(url, tmp_path / "smoke.json", "--skip", "conc*,shuf*,stag*,lengths*", key=None)
    finally:
        eng.stop()
    assert rc == 1
    assert {"error_auth_missing_401", "error_auth_bad_401"} <= set(rep["gating_failed"])
    assert "conc16_complete" in rep["skipped"]


END_ONLY = ["--skip", "models,calibrate,ready_real_completion,knowledge_facts,greedy*,stream*,max_tokens*,stop*,"
            "seeded*,chat*,errors,concurrency,lengths*,cancel*"]


@pytest.mark.parametrize("live,labels,watch,want", [
    (0.0, None, True, "PASS"),
    (3.0, None, True, "FAIL"),
    (2.0, {"program": "decode"}, True, "FAIL"),
    (0.0, None, False, "FAIL"),            # no compile watch on /metrics: "absent" cannot be read as 0
])
def test_live_compiles_read_from_full_metrics(tok, tmp_path, live, labels, watch, want):
    """The live-compile line sits past char 500 of a pod-like /metrics: it must still be read (and with labels)."""
    from ergo_tpu.runtime.observe import Metrics
    metrics = pod_like_metrics(live, labels) if watch else Metrics()
    eng = SimEngine(tok, lanes=16).start()
    try:
        with live_server(eng, tok, metrics=metrics) as url:
            rc, rep = run_smoke(url, tmp_path / "smoke.json", *END_ONLY)
    finally:
        eng.stop()
    d = rep["checks"]["live_compiles_zero"]["detail"]
    assert status(rep, "live_compiles_zero") == want, d
    assert d["live_compiles"] == live and d["compile_watch_present"] == watch
    if watch:
        assert d["metrics_chars"] > 500


def _smoke_obj(*extra):
    args = smoke.build_parser().parse_args(["--out", "x", "--conc-lens", "65,256,1024,2100", *extra])
    s = smoke.Smoke(args, smoke.Client("http://127.0.0.1:9", None, 5.0))
    s.cpt = 4.0
    return s


def _r(text, finish="length", toks=32):
    return {"text": text, "finish_reason": finish, "completion_tokens": toks}


def test_equality_near_tie_is_not_cross_request():
    """A first-token batched-vs-solo flip that lands on another answer's generic opening is a divergence to verify,
    not a cross-request match (no false hard NO-GO); a real lane swap still is."""
    s = _smoke_obj()
    seq = {0: _r(" The farmers grew wheat, barley and grapes on the terraced hillsides of the valley."),
           1: _r(" The villagers dug new wells and shared the water between the farms."),
           2: _r(" Wheat, wool, pottery and honey were sold at the spring fair by the merchants.")}
    res = {0: _r(" The villagers grew wheat, barley and grapes on the terraced hillsides."),
           1: dict(seq[1]), 2: _r(" Wheat, barley and grapes were grown by the farmers on the hillsides.")}
    s._equality("t", res, seq)
    d = s.checks["t_equality"]["detail"]
    assert d["cross_request"] == [] and sorted(d["needs_near_tie_check"]) == [0, 2], d
    assert all(r.get("weak_cross") for r in d["divergences"] if r["i"] == 0)
    res_swap = {0: dict(seq[1]), 1: dict(seq[0]), 2: dict(seq[2])}
    s._equality("swap", res_swap, seq)
    assert sorted(s.checks["swap_equality"]["detail"]["cross_request"]) == [0, 1]
    assert s.checks["swap_equality"]["status"] == "FAIL"


def test_equality_bars_group_early_tokens():
    s = _smoke_obj()
    seq = {i: _r(f" Answer {i}: the passage is about topic number {i} and its long history in the region.")
           for i in range(16)}
    # (1) every 2100-token prompt (i % 4 == 3) wrong late in the text: 75 % exact overall, group 2100 at 0 %
    res = {i: dict(seq[i]) for i in range(16)}
    for i in (3, 7, 11, 15):
        res[i] = _r(seq[i]["text"][:60] + " and something else entirely happened afterwards.")
    s._equality("grp", res, seq)
    d = s.checks["grp_equality"]["detail"]
    assert d["exact_frac"] == 0.75 and d["bad_groups"] == ["2100"] and s.checks["grp_equality"]["status"] == "FAIL"
    assert len(d["divergences"]) == 4 and all(r["got"] and r["want"] for r in d["divergences"])   # full texts
    # (2) same text, different token count: not exact
    res = {i: dict(seq[i]) for i in range(16)}
    res[5] = dict(seq[5], completion_tokens=31)
    s._equality("tok", res, seq)
    d = s.checks["tok_equality"]["detail"]
    assert d["exact"] == 15 and d["needs_near_tie_check"] == [5] and d["early_divergences"] == []
    assert s.checks["tok_equality"]["status"] == "PASS"            # within the bars, but listed for verification
    # (3) three early divergences out of 16 (> max(1, 16 // 8) = 2) fail even with 81 % exact
    res = {i: dict(seq[i]) for i in range(16)}
    for i in (0, 1, 2):
        res[i] = _r(" Something unrelated was produced by this lane instead of the answer.")
    s._equality("early", res, seq)
    d = s.checks["early_equality"]["detail"]
    assert d["early_divergences"] == [0, 1, 2] and s.checks["early_equality"]["status"] == "FAIL"
    # (4) all divergences listed untruncated (conc32)
    seq32 = {i: _r(f" Reply {i} about passage {i} and its many details in full.") for i in range(32)}
    res32 = {i: _r(seq32[i]["text"][:30] + " diverged late here.") for i in range(32)}
    s._equality("all", res32, seq32)
    assert len(s.checks["all_equality"]["detail"]["divergences"]) == 32


def test_stream_deadline_beats_keepalives(tok):
    """A stuck engine (lanes admitted, no token ever) behind a green /health: the server sends a keepalive every
    5 s, which must not keep the request alive past its budget."""
    eng = SimEngine(tok, lanes=16, mutant="stuck").start()
    try:
        with live_server(eng, tok) as url:
            c = smoke.Client(url, KEY, 60.0, deadline_base_s=7.0, deadline_per_token_s=0.0)
            t0 = time.perf_counter()
            r = c.stream("/v1/completions", {"prompt": "hello there", "max_tokens": 8, "temperature": 0.0})
            dt = time.perf_counter() - t0
            t0 = time.perf_counter()
            b = c.call("POST", "/v1/completions", {"prompt": "hello there", "max_tokens": 8, "temperature": 0.0})
            db = time.perf_counter() - t0
    finally:
        eng.stop()
    assert r["status"] == 200 and "deadline" in str(r["error"]) and not r["done"], r
    assert 6.0 < dt < 12.0, dt                 # > one keepalive interval, bounded by the budget
    assert b["status"] == 0 and db < 12.0, (b, db)


def test_run_deadline_writes_partial_fail(tok, tmp_path):
    """The whole run is bounded: on a stuck engine the CLI writes the partial JSON with verdict FAIL and exits 1."""
    eng = SimEngine(tok, lanes=16, mutant="stuck").start()
    out = tmp_path / "smoke.json"
    try:
        with live_server(eng, tok) as url:
            t0 = time.perf_counter()
            p = subprocess.run([sys.executable, str(ROOT / "scripts" / "tpu" / "serve_smoke.py"), "--url", url,
                                "--out", str(out), "--api-key", KEY, "--deadline-s", "12",
                                "--request-deadline-s", "3", "--request-deadline-per-token-s", "0"],
                               capture_output=True, text=True, timeout=120)
            dt = time.perf_counter() - t0
    finally:
        eng.stop()
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert p.returncode == 1 and rep["verdict"] == "FAIL" and "run_deadline" in rep["gating_failed"], p.stderr[-500:]
    assert status(rep, "health_ready") == "PASS" and dt < 60, dt


# ---- the real TINY engine (32 CPU devices) behind the real server ------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("interleave,conc_lens", [(False, "16,30"), (True, "16,30,90")])
def test_serve_smoke_tiny_engine(tmp_path, tmp_path_factory, interleave, conc_lens):
    """Engine-dependent part of the matrix on the real Engine (TINY, 4 lanes, max_seq 128): greedy re-run,
    stream == buffered, stop string, conc4 / shuf4 / stag3 / conc8 (> 4 lanes: queueing) == sequential under the
    pre-registered rule (no cross-request match, >= 50 % exact: one TINY prompt's batched output diverges from its solo
    output after 2 chars, decode[4] vs decode[1], w5 CPU 2026-12-04; near tie not verified), cancel frees the lane, error cases, health after. Chat / tools skipped (the
    chat template prompt exceeds max_seq 128; random weights do not follow instructions). The random-weight text is
    garbage, so the matrix must FAIL on garbage_detector while /health is green.
    interleave: the same matrix with runtime.prefill_interleave (track LC3+, DR#17 equality under the interleaved
    scheduler); its eq set adds a 90-token prompt (2 prefill chunks: 64 + 32) so admissions really interleave."""
    from ergo_tpu.serving.tokenizer import ErgoTokenizer
    from tests.integration.test_tiny_e2e import _ckpt, _stack
    ckpt = _ckpt(str(tmp_path_factory.mktemp("tiny_ckpt_smoke")))
    cfg, mesh, w, progs, Engine, _ = _stack(ckpt, "xla")
    real = ErgoTokenizer.from_dir(ROOT / "fixtures" / "tokenizer")

    class Tok:   # the real tokenizer, with text mapped into the TINY vocab (V=512), as test_tiny_e2e
        vocab_size = cfg.model.vocab_size

        def encode(self, text, **kw):
            return [20 + (ord(c) % 400) for c in text]

        def __getattr__(self, name):
            return getattr(real, name)

    if interleave:
        import dataclasses
        cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, prefill_interleave=True))
    eng = Engine(cfg, progs, w, None, mesh=mesh).start()
    try:
        # the test process does not install the JAX compile watch: a pod-like registry stands in for it
        with live_server(eng, Tok()) as url:
            argv = ["--url", url, "--out", str(tmp_path / "smoke.json"), "--api-key", KEY,
                    "--lens", "20,40", "--conc-lens", conc_lens, "--eq-max-tokens", "6", "--metrics-max-tokens", "6",
                    "--conc", "4", "--shuf", "4", "--stag", "3", "--stag-interval", "0.05", "--over", "8",
                    # LC3 opt-in checks (pod A/B): stall set (3 short chats + one 2-chunk prompt) and cancel of a
                    # 2-chunk prompt while it prefills next to a decoding request
                    "--stall-long-len", "90", "--stall-n", "3", "--stall-max-tokens", "60", "--stall-interval", "0.05",
                    "--stall-long-pos", "2", "--prefill-cp", "64", "--cancel-prefill-len", "90",
                    "--cancel-prefill-wait-s", "3",
                    "--cancel-max-tokens", "80", "--cancel-after", "2", "--cancel-settle-s", "30",
                    "--timeout", "300", "--request-deadline-s", "300", "--deadline-s", "1800", "--skip", "chat_*",
                    # TINY 4-lane CPU: one known batched-vs-solo divergence (see doc); stag3 has a 1-prompt length
                    # group, so that one divergence is a 0 % group: the pod defaults stay 0.75 / 0.5
                    "--min-exact-frac", "0.5", "--min-group-exact-frac", "0"]
            rc = smoke.main(argv)
            rep = json.loads((tmp_path / "smoke.json").read_text(encoding="utf-8"))
            h = eng.health()
    finally:
        eng.stop()
    for name in ("health_ready", "models", "greedy_rerun_equal", "stream_equals_buffered", "max_tokens_length",
                 "stop_string", "cancel_frees_lane", "health_after", "live_compiles_zero",
                 "conc16_equality", "shuf8_equality", "stag8_equality", "conc32_equality",
                 "stall_equality", "cancel_prefill_frees_lane"):
        assert status(rep, name) == "PASS", (name, rep["checks"][name]["detail"])
        if name.endswith("_equality"):
            d = rep["checks"][name]["detail"]
            assert d["cross_request"] == [] and d["needs_near_tie_check"] == [r["i"] for r in d["divergences"]]
    for name in rep["checks"]:
        if name.startswith("error_"):
            assert status(rep, name) == "PASS", (name, rep["checks"][name]["detail"])
    # random TINY weights emit arbitrary byte / control ids: health is green, the garbage detector is not (DR#16)
    assert rc == 1 and status(rep, "garbage_detector") == "FAIL" and "garbage_detector" in rep["gating_failed"]
    assert rep["metrics"]["conc32"]["n"] == 8 and rep["metrics"]["conc32"]["max_queued"] > 0
    assert h["lanes_busy"] == 0 and h["queued"] == 0 and h["prefilling"] == 0 and h["prefill_interleave"] is interleave
    if interleave:
        assert max(rep["metrics"]["eq_prompt_tokens"]) > 64             # 2-chunk prompts in the eq set
    st = rep["metrics"]["stall"]
    assert st["long_prompt_tokens"] > 64 and st["long_chunks"] == 2 and st["chunk_s_est"] > 0
    assert isinstance(rep["checks"]["cancel_prefill_frees_lane"]["detail"]["mid_prefill"], bool)
