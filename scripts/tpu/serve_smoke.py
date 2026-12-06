"""L5 serving smoke / validation client (DESIGN §9.2; plan-track-bringup L5-0..L5-4; plan-checks #17; DR#16, DR#17).

Stdlib only (http.client + threads): runs ON the pod host w0 against the rank-0 server, no tunnel and no ergo_tpu
import (the staged source tree need not be on PYTHONPATH):

    python3 scripts/tpu/serve_smoke.py --url http://127.0.0.1:8000 --out results/<date>-L5/smoke.json

Auth: the bearer key is read like the server writes it and `ergo generate/bench` read it: --api-key, else
--api-key-file, else $ERGO_API_KEY_FILE, else $ERGO_API_KEY, else /dev/shm/ergo/state/api-key (launch default
`server.api_key_file`, created by worker._api_key on rank 0) when it exists.

Output: ONE JSON (--out) with per-check {gating, status PASS|FAIL|SKIP|INFO, detail} + metrics. Exit 0 iff every
gating check that ran is PASS (2 = could not reach the server at all, or a named key file is missing). Skipped checks
(--skip, CPU tests only) are listed under "skipped"; a pod L5 run uses no --skip.

Bounded run: every request has a wall-clock budget (--request-deadline-s + --request-deadline-per-token-s *
max_tokens, capped by --timeout) that SSE keepalives cannot extend; concurrent request threads are joined with a
bound (a thread still running is a failed request); --deadline-s (default 3600) bounds the whole run: on expiry the
partial JSON is written with verdict FAIL ("run_deadline") and the process exits 1.

PRE-REGISTERED CHECKS (written before any pod data, revised 2026-12-04 after review, still before any pod data;
thresholds are the CLI defaults)
GATING (any FAIL -> exit 1):
  health_ready            GET /health 200, ready true; if the body has "selftest" it must be ok/true.
  models                  GET /v1/models 200 with data[0].id (authenticated).
  ready_real_completion   one greedy /v1/completions (few-shot "... The capital of Spain is", 16 tokens): 200, finish
                          stop|length, >= 1 token, sane text, and "madrid" in it (case-insensitive) (DR#16: health must
                          not be green on garbage tokens, nor on fluent wrong text).
  knowledge_facts         5 few-shot fact completions (8 tokens, greedy; FACTS): >= 4 contain an accepted answer.
  greedy_rerun_equal      3 greedy prompts, each run twice solo: identical text, finish reason, token count.
  stream_equals_buffered  the same greedy request buffered and SSE-streamed: identical text; stream ends [DONE].
  max_tokens_length       max_tokens 4 -> finish "length" with 4 tokens (or "stop" with <= 4).
  stop_string             a stop string taken from a greedy output -> finish "stop", text == output before it.
  seeded_sampling_repro   temperature 0.8 top_p 0.95 seed 1234 twice -> identical, sane (open story prompt).
  seed_variation          greedy + seeds 1234 / 4321 / 777 / 99991 at 0.8 / 0.95 on that prompt: >= 2 distinct
                          outputs (a server that ignores temperature / top_p / seed returns one text).
  chat_thinking           chat (thinking default on) buffered: reasoning_content non-empty + sane; content non-empty
                          when finish is "stop"; "42" in content (finish stop) or in reasoning (finish length).
  chat_stream_equals_buffered  same chat streamed: identical reasoning + content, finish chunk, [DONE].
  chat_no_thinking        chat_template_kwargs.enable_thinking=false: no reasoning_content, sane content with "42".
  chat_tool_call          `tools` get_weather + an explicit ask: tool_calls[0] get_weather, arguments valid JSON object,
                          arguments.city contains "paris" (case-insensitive), finish "tool_calls".
  error_*                 clean 4xx with an OpenAI error body: missing / bad bearer -> 401; oversize prompt -> 400;
                          prompt + max_tokens > context -> 400; temperature 5, top_p 0, n 2, max_tokens 0, empty
                          messages, malformed JSON -> 400; logprobs true -> 400 (fail closed, protocol.py); unknown
                          model -> 404. Server healthy afterwards (health_after).
  seq_complete            sequential (solo) greedy baseline of the equality prompt set: all 200, sane.
  conc16_* / shuf8_* / stag8_* / conc32_*   the same prompts concurrently (all at once / submitted in a shuffled
                          order / arrivals staggered by --stag-interval / 32 > lane count: queueing):
     *_complete           all 200, no 5xx, finish stop|length, sane text.
     *_equality           (needs every baseline request back whole: 200, [DONE], finish stop|length; text sanity
                          is judged by *_complete / garbage_detector) vs the sequential baseline; exact = same text,
                          finish and completion_tokens. FAIL on any of: (a) a cross-request match (the output equals
                          another request's baseline, or tracks it >= max(own lcp + --cross-margin-tokens (6),
                          0.8 * shorter length) chars: lane permutation / leak; weaker overlaps are listed as
                          weak_cross); (b) exact fraction < --min-exact-frac (0.75); (c) a prompt-length group
                          (--conc-lens) with exact fraction < --min-group-exact-frac (0.5); (d) more than
                          max(1, n // 8) divergences before --early-div-tokens (8) tokens. EVERY divergence is listed
                          in full (needs_near_tie_check) for the post-hoc near-tie verification of L5-3, which GO needs
                          for each of them whatever the verdict (bf16 serving is not batch invariant, PB
                          serving-validation-matrix; b16 plain vs b1 (spec) decode may flip at near ties).
  lengths_complete        the ~100 / 2k / 8k token prompts (--lens) streamed solo: 200, sane.
  cancel_frees_lane       stream --cancel-max-tokens, disconnect after --cancel-after events -> /health lanes_busy 0
                          and queued 0 within --cancel-settle-s (2 s), next request 200 with >= 1 token.
  stall_complete / stall_equality / stall_covered   (only with --stall-long-len > 0; track LC3, PLAN LC3 pass case)
                          --stall-n short count prompts (--stall-max-tokens each) and ONE long prompt
                          (--stall-long-len target tokens) submitted --stall-interval apart, the long one at position
                          --stall-long-pos: all 200 + sane (complete); every output == its solo greedy reference under
                          the *_equality rule above, one group (equality); the shorts were streaming during the whole
                          long prefill, from its submit to its first token (covered: else the set did not measure the
                          stall). metrics.stall: the shorts' max / median inter-token gap, the long TTFT, chunk_s_est =
                          the long prompt's SOLO TTFT / ceil(prompt tokens / --prefill-cp) (an upper bound on one prefill
                          chunk incl. HTTP), TTFT of the shorts submitted after the long one. The absolute LC3 bar
                          (gap <= one chunk + one call + margin) is computed with the run's flight.jsonl by
                          scripts/tpu/lc3_bar.py.
  cancel_prefill_frees_lane  (only with --cancel-prefill-len > 0) a short count request decodes; a multi-chunk prompt
                          (--cancel-prefill-len target tokens) is submitted and its socket closed while /health shows it
                          prefilling (or after --cancel-prefill-wait-s): the decoding request completes whole, then
                          /health lanes_busy 0, queued 0, prefilling 0 within --cancel-settle-s, next request 200 with
                          >= 1 token. Detail: mid_prefill (prefilling seen before the disconnect),
                          prefill_cancelled_total (/metrics ergo_prefill_cancelled_total).
  health_after            /health 200 ready, lanes_busy 0, queued 0 after the whole matrix.
  live_compiles_zero      /metrics 200, the compile watch present (ergo_backend_compiles_total), and the sum of
                          ergo_live_compiles_total{...} == 0 (absent == 0 only with the watch present) (DR#15).
  garbage_detector        EVERY successful generated text of the run passes text_sanity (non-empty, valid UTF-8,
                          <= 5 % U+FFFD / control chars, not one unit looped >= 3 times, >= 3 distinct chars, no
                          single-char run over half the text).
  distinct_outputs        the sequential baseline has >= max(2, n/4) distinct outputs (the model reads its prompt).
INFORMATIVE (recorded, never gating): conc32_queueing (max queued / lanes seen on /health, polled every 50 ms,
  during conc32), timings: per request TTFT (first non-empty SSE delta), e2e latency, output tokens,
  decode tok/s ~ (tokens-1)/(t_end-t_first) (approximate: assumes 1 token in the first event; spec decode emits
  several); max inter-token gap per request = largest interval between two consecutive non-empty SSE deltas after
  the first (one decode call's tokens can arrive in one event, so this is the stall a streaming client sees; LC3+
  A/B, notes/lc3-handover.md (unpublished)) and per level its max / median over requests; aggregate tok/s per concurrency level
  (shuf8 / stag8 wall includes the submit stagger); prompt_tokens;
  server features (max_model_len, lanes_total, selftest presence). All timings are [M] client side (include HTTP).
REPORT-ONLY DATA (opt-in --token-ids, L5 v2 rule d', scripts/tpu/l5_oracle.py): the equality sets, the stall set and
  their solo references send `return_token_ids` (server extension) and the JSON gets `token_ids` = {max_seq, sets:
  {set: {i: prompt ids, every generated id, max_tokens, status, finish, usage counts, prompt text, text,
  reasoning}}}; no check reads it.
"""
from __future__ import annotations

import argparse
import fnmatch
import http.client
import json
import os
import random
import re
import socket
import statistics
import sys
import threading
import time
import unicodedata
import urllib.parse
from pathlib import Path

DEFAULT_KEY_FILE = "/dev/shm/ergo/state/api-key"

FILLER = [
    "The river valley was settled by farmers who grew wheat, barley and grapes on the terraced hillsides.",
    "In the winter months the mountain passes were closed by snow, so trade moved along the coast instead.",
    "A small library in the town kept records of every harvest, flood and market price for three centuries.",
    "Engineers later built a stone bridge with seven arches, which still carries traffic across the river.",
    "The local school taught arithmetic, geography and music, and its choir travelled to nearby festivals.",
    "Fishermen in the harbour used wooden boats painted in bright colours so they could be seen in the fog.",
    "During the spring fair merchants sold wool, pottery, honey and tools brought from distant cities.",
    "Scientists studying the lake measured its temperature every week and noticed a slow warming trend.",
    "The old railway station was converted into a museum about the history of transport in the region.",
    "Every autumn the forests turned red and gold, and visitors came from far away to walk the trails.",
    "A cooperative of bakers shared one large oven and took turns baking bread before sunrise.",
    "The castle on the hill had been rebuilt twice after fires, and its tower offered a view of the sea.",
    "Children learned to swim in the shallow bay where the water stayed calm throughout the summer.",
    "A weekly newspaper reported council decisions, sports results and letters from residents.",
    "Astronomers set up a small observatory above the village because the night sky was very dark there.",
    "The vineyard owners argued for years about whether to plant new grape varieties or keep the old ones.",
    "When the factory opened, many young people moved from the farms to work in the town.",
    "A long drought in the eighteenth century forced the villagers to dig new wells and share water.",
    "Musicians gathered in the square on summer evenings to play folk songs on violins and accordions.",
    "The regional hospital trained nurses and doctors who later worked in clinics across the province.",
]
QUESTIONS = [
    "What crops did the farmers grow?", "Why did trade move along the coast?", "What did the library record?",
    "How many arches does the bridge have?", "Which subjects did the school teach?",
    "Why were the boats painted in bright colours?", "What was sold at the spring fair?",
    "What trend did the scientists notice?", "What happened to the old railway station?",
    "Why did visitors come in autumn?", "How did the bakers share their oven?", "How often was the castle rebuilt?",
    "Where did the children learn to swim?", "What did the weekly newspaper report?",
    "Why was the observatory built above the village?", "What did the vineyard owners argue about?",
    "Why did young people move to the town?", "How did the villagers respond to the drought?",
    "What instruments did the musicians play?", "Where did the trained nurses work later?",
    "Summarize the passage in one sentence.", "Name two buildings mentioned in the passage.",
    "What is the main topic of the passage?", "Which season is described as calm in the bay?",
    "List three goods mentioned in the passage.", "Who took turns baking bread?",
    "What made the night sky useful for astronomers?", "What did the council decisions appear in?",
    "Which structure offered a view of the sea?", "What was converted into a museum?",
    "What did engineers build across the river?", "What closed the mountain passes?",
    "Give a title for the passage.", "Which workers trained at the hospital?",
    "What did the cooperative share?", "Describe the forests in autumn.",
]
READY_PROMPT = "The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is"
CHAT_Q = "What is 17 + 25? Answer with one short sentence."
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]}}}]
CANCEL_PROMPT = "Count: 1, 2, 3, 4, 5, 6, 7,"
STALL_PROMPT = "Count: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"   # short chat of the LC3 stall set (long greedy continuation)
PREFILL_CANCELLED_RE = re.compile(r"^ergo_prefill_cancelled_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", re.M)
TOOL_Q = "What is the weather in Paris right now? Use the get_weather tool."
SAMPLE_PROMPT = "Once upon a time, in a small village by the sea, there lived"
# knowledge probes (DR#16: fluent but wrong text must not pass): few-shot completions whose greedy continuation is a
# well-known fact; a probe passes when any accepted answer occurs in the output (case-insensitive)
FACT_SHOTS = "The capital of France is Paris. The capital of Italy is Rome. "
FACTS = [
    (FACT_SHOTS + "The capital of Japan is", ("tokyo",)),
    ("The chemical symbol for sodium is Na. The chemical symbol for gold is", ("au",)),
    ("Mercury is the smallest planet in the Solar System. The largest planet in the Solar System is", ("jupiter",)),
    ("The novel Don Quixote was written by Miguel de Cervantes. The play Romeo and Juliet was written by William",
     ("shakespeare",)),
    ("Three plus three equals six. Two plus two equals", ("four", "4")),
]
READY_ANSWER = "madrid"
CHAT_ANSWER = "42"
TOOL_CITY = "paris"


# /metrics: the live-compile counter (any labels) and the compile-watch family that proves the watch is installed
# (worker.py install_compile_watch -> ergo_backend_compiles_total on every compile; the live counter only appears
# after the first live compile, so its absence is 0 only when the watch is present)
LIVE_RE = re.compile(r"^ergo_live_compiles_total(?:\{[^}]*\})?\s+(\S+)\s*$", re.M)
WATCH_RE = re.compile(r"^ergo_backend_compiles_total(?:\{[^}]*\})?\s+\S+\s*$", re.M)


# ------------------------------------------------------------------------------------------------ text sanity
def text_sanity(text: str | None) -> list[str]:
    """Reasons the text looks like garbage ([] = sane). Model-agnostic: catches empty output, one repeated token,
    replacement / control characters (DR#16: earlier-port 28/29 tokens = id 0, GLM all-zero tokens)."""
    t = text or ""
    reasons = []
    if not t.strip():
        return ["empty"]
    try:
        t.encode("utf-8")
    except UnicodeEncodeError:
        reasons.append("invalid_utf8")
    n = len(t)
    bad = t.count("�")
    if bad / n > 0.05:
        reasons.append(f"replacement_chars {bad}/{n}")
    ctrl = sum(1 for c in t if unicodedata.category(c) in ("Cc", "Cs") and c not in "\n\r\t")
    if ctrl / n > 0.05:
        reasons.append(f"control_chars {ctrl}/{n}")
    s = t.strip()
    if len(s) >= 6:
        for u in range(1, len(s) // 3 + 1):     # s has period u iff s[u:] == s[:-u]; >= 3 repeats = one unit looped
            if s[u:] == s[:-u]:
                reasons.append(f"one repeated unit {s[:u][:40]!r}")
                break
        if len(set(s)) < 3:
            reasons.append(f"distinct chars {len(set(s))}")
        run = best = 1
        for a, b in zip(s, s[1:]):
            run = run + 1 if a == b else 1
            best = max(best, run)
        if best > 8 and best > len(s) / 2:
            reasons.append(f"char run {best}/{len(s)}")
    return reasons


def lcp(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ------------------------------------------------------------------------------------------------ HTTP client
def resolve_api_key(args) -> str | None:
    """--api-key, else --api-key-file, else $ERGO_API_KEY_FILE, else $ERGO_API_KEY, else DEFAULT_KEY_FILE if it
    exists. An explicitly named key file (flag or env) that does not exist is an error, never a silent fall-through
    to another key."""
    if args.api_key:
        return args.api_key
    for src, f in (("--api-key-file", args.api_key_file), ("$ERGO_API_KEY_FILE", os.environ.get("ERGO_API_KEY_FILE"))):
        if f:
            if not os.path.isfile(f):
                raise ValueError(f"{src} {f}: no such file")
            return Path(f).read_text(encoding="utf-8").strip() or None
    if os.environ.get("ERGO_API_KEY"):
        return os.environ["ERGO_API_KEY"]
    if os.path.exists(DEFAULT_KEY_FILE):
        return Path(DEFAULT_KEY_FILE).read_text(encoding="utf-8").strip() or None
    return None


class RequestDeadline(OSError):
    """A request exceeded its wall-clock budget (keepalives do not extend it)."""


class Client:
    def __init__(self, url: str, api_key: str | None, timeout: float, *, deadline_base_s: float = 180.0,
                 deadline_per_token_s: float = 0.5) -> None:
        u = urllib.parse.urlsplit(url)
        self.host, self.port = u.hostname or "127.0.0.1", u.port or 80
        self.base = u.path.rstrip("/")
        self.api_key, self.timeout = api_key, timeout
        self.deadline_base_s, self.deadline_per_token_s = deadline_base_s, deadline_per_token_s

    def budget(self, body) -> float:
        """Wall-clock budget of one request: base + per_token * max_tokens, capped by --timeout. The server sends an
        SSE keepalive every 5 s while no token comes, so a socket timeout alone never fires on a stuck engine."""
        mt = body.get("max_tokens") if isinstance(body, dict) else None
        b = self.deadline_base_s + self.deadline_per_token_s * (mt if isinstance(mt, int) and mt > 0 else 0)
        return max(1.0, min(self.timeout, b))

    def _headers(self, auth) -> dict:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        key = self.api_key if auth is True else auth   # auth: True (our key), None (no header), or a str (that key)
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def call(self, method: str, path: str, body=None, *, auth=True, raw: bytes | None = None) -> dict:
        """Buffered request -> {status, json|text, elapsed_s, error}. Never raises on HTTP status. `text` is the FULL
        body (callers that store it in the report truncate their own copy). The socket timeout is the request budget
        (a buffered response sends nothing until it is complete, so it bounds the whole request)."""
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.budget(body))
        try:
            data = raw if raw is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
            conn.request(method, self.base + path, body=data, headers=self._headers(auth))
            r = conn.getresponse()
            payload = r.read()
            out = {"status": r.status, "elapsed_s": time.perf_counter() - t0}
            try:
                text = payload.decode("utf-8")
            except UnicodeDecodeError as e:
                out["error"] = f"response is not valid UTF-8: {e}"
                return out
            try:
                out["json"] = json.loads(text)
            except ValueError:
                out["text"] = text
            return out
        except (OSError, http.client.HTTPException) as e:
            return {"status": 0, "elapsed_s": time.perf_counter() - t0, "error": repr(e)}
        finally:
            conn.close()

    def stream(self, path: str, body: dict, *, disconnect_after: int | None = None) -> dict:
        """SSE request -> {status, text, reasoning, tool_calls, finish_reason, usage, done, ttft_s, e2e_s, t_first,
        t_end, n_events, error}. ttft = first event carrying text / content / reasoning / tool_calls.
        disconnect_after: close the socket after that many such events (client cancel).
        The whole request is bounded by budget(body): before every line the socket timeout is set to the time left,
        so keepalive comments cannot keep a stuck request alive (error "deadline ...")."""
        body = dict(body, stream=True, stream_options={"include_usage": True})
        res = {"status": 0, "text": "", "reasoning": "", "tool_calls": [], "finish_reason": None, "usage": None,
               "done": False, "ttft_s": None, "n_events": 0, "error": None, "disconnected": False,
               "max_gap_s": None}
        t_prev = None
        t0 = time.perf_counter()
        budget = self.budget(body)
        end_at = t0 + budget
        conn = http.client.HTTPConnection(self.host, self.port, timeout=budget)
        try:
            conn.request("POST", self.base + path, body=json.dumps(body).encode("utf-8"),
                         headers=self._headers(True))
            r = conn.getresponse()
            res["status"] = r.status
            if r.status != 200:
                try:
                    res["error"] = r.read().decode("utf-8", "replace")[:500]
                except Exception as e:
                    res["error"] = repr(e)
                return res
            while True:
                left = end_at - time.perf_counter()
                if left <= 0:
                    raise RequestDeadline(f"deadline {budget:.0f} s exceeded")
                if conn.sock is not None:
                    conn.sock.settimeout(left)
                try:
                    line = r.readline()
                except (socket.timeout, TimeoutError):
                    if time.perf_counter() >= end_at:
                        raise RequestDeadline(f"deadline {budget:.0f} s exceeded") from None
                    raise
                if not line:
                    break
                line = line.decode("utf-8").rstrip("\r\n")
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    res["done"] = True
                    break
                obj = json.loads(data)
                if "error" in obj:
                    res["error"] = obj["error"]
                    continue
                if obj.get("usage"):
                    res["usage"] = obj["usage"]
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (ch.get("text") or "") + (d.get("content") or "")
                    reas = (ch.get("reasoning_content") or "") + (d.get("reasoning_content") or "")
                    tcs = (d.get("tool_calls") or []) + (ch.get("tool_calls") or [])
                    res["text"] += piece
                    res["reasoning"] += reas
                    res["tool_calls"] += tcs
                    if ch.get("finish_reason"):
                        res["finish_reason"] = ch["finish_reason"]
                    for k in ("prompt_token_ids", "token_ids"):     # return_token_ids (--token-ids): final chunk
                        if isinstance(ch.get(k), list):
                            res[k] = [int(t) for t in ch[k]]
                    if piece or reas or tcs:
                        now = time.perf_counter()
                        res["n_events"] += 1
                        if res["ttft_s"] is None:
                            res["ttft_s"], res["t_first"] = now - t0, now
                        elif t_prev is not None:
                            res["max_gap_s"] = max(res["max_gap_s"] or 0.0, now - t_prev)
                        t_prev = now
                if disconnect_after is not None and res["n_events"] >= disconnect_after:
                    res["disconnected"] = True
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    break
        except (OSError, http.client.HTTPException, ValueError, UnicodeDecodeError) as e:
            res["error"] = repr(e)
        finally:
            conn.close()
            res["t_end"] = time.perf_counter()
            res["e2e_s"] = res["t_end"] - t0
            res["t0"] = t0
        n = (res["usage"] or {}).get("completion_tokens")
        res["completion_tokens"] = n
        res["prompt_tokens"] = (res["usage"] or {}).get("prompt_tokens")
        if n and n > 1 and res.get("t_first") and res["t_end"] > res["t_first"]:
            # approximate: assumes the first content event carries 1 token (spec decode / held-back stop text can
            # carry several, which inflates this); informative only
            res["decode_tok_s"] = (n - 1) / (res["t_end"] - res["t_first"])
        return res


# ------------------------------------------------------------------------------------------------ the matrix
class Smoke:
    def __init__(self, args, client: Client) -> None:
        self.a, self.c = args, client
        self.checks: dict[str, dict] = {}
        self.metrics: dict = {}
        self.texts: list[tuple[str, str]] = []      # (where, text) of every successful generation (garbage detector)
        self.ids: dict[str, dict] = {}              # --token-ids: {set: {i: request ids record}} (report-only)
        self.skip = [s for s in (args.skip or "").split(",") if s]
        self.max_seq = 32768
        self.cpt = 4.0                                # chars per token (calibrated)

    # -- bookkeeping
    def skipped(self, name: str) -> bool:
        return any(fnmatch.fnmatch(name, p) for p in self.skip)

    def record(self, name: str, ok: bool | None, gating: bool = True, **detail) -> bool:
        status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        self.checks[name] = {"gating": gating, "status": status, "detail": detail}
        print(f"[serve_smoke] {name:32s} {status}{'' if gating else ' (informative)'} "
              f"{json.dumps(detail, default=str)[:200]}", file=sys.stderr, flush=True)
        return bool(ok)

    # checks recorded by one runner besides its own name (all SKIP together)
    ALSO = {"chat_thinking": ("chat_stream_equals_buffered",), "seeded_sampling_repro": ("seed_variation",),
            "concurrency": ("seq_complete", "distinct_outputs", "conc32_queueing") + tuple(
                f"{s}_{k}" for s in ("conc16", "shuf8", "stag8", "conc32") for k in ("complete", "equality")),
            "end": ("health_after", "live_compiles_zero", "garbage_detector"),
            "stall": ("stall_complete", "stall_equality", "stall_covered")}

    def run_check(self, name: str, fn, *a, **kw):
        if self.skipped(name):
            for n in (name,) + self.ALSO.get(name, ()):
                self.checks[n] = {"gating": True, "status": "SKIP", "detail": {}}
            return None
        try:
            return fn(*a, **kw)
        except Exception as e:   # a crashing check is a FAIL, never a silent pass
            self.record(name, False, error=repr(e))
            return None

    def keep(self, where: str, text: str) -> None:
        self.texts.append((where, text))

    # -- prompts
    def prompt(self, i: int, target_tokens: int, max_new: int) -> str:
        head, tail = f"Passage {i}: ", f"\n\nQuestion: {QUESTIONS[i % len(QUESTIONS)]}\nAnswer:"
        target = min(int(target_tokens), self.max_seq - max_new - 16)
        n_chars = max(0, int(target * self.cpt) - len(head) - len(tail))
        parts, k, size = [], i, 0
        while size < n_chars:
            s = FILLER[k % len(FILLER)]
            parts.append(s)
            size += len(s) + 1
            k += 7 if i % 2 else 3
        filler = " ".join(parts)[:n_chars]
        if " " in filler[-20:]:
            filler = filler[:filler.rfind(" ")]
        return f"{head}{filler}{tail}"

    def eq_prompts(self) -> list[str]:
        n = max(self.a.conc, self.a.over, self.a.stag, self.a.shuf)
        lens = [int(x) for x in self.a.conc_lens.split(",")]
        return [self.prompt(i, lens[i % len(lens)], self.a.eq_max_tokens) for i in range(n)]

    def cmpl_body(self, prompt, max_tokens, **kw) -> dict:
        b = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
        if self.a.model:
            b["model"] = self.a.model
        b.update(kw)
        return b

    def chat_body(self, messages, max_tokens, **kw) -> dict:
        b = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0}
        if self.a.model:
            b["model"] = self.a.model
        b.update(kw)
        return b

    def eq_body(self, prompt, max_tokens) -> dict:
        """A request of an equality set / its solo reference: cmpl_body, plus return_token_ids with --token-ids."""
        return self.cmpl_body(prompt, max_tokens, **({"return_token_ids": True} if self.a.token_ids else {}))

    def keep_ids(self, name: str, res: dict, max_tokens, prompts) -> None:
        """--token-ids (L5 v2 oracle judge, scripts/tpu/l5_oracle.py): per request of set `name` the prompt ids and
        every generated id the server returned (None when the server sent none), the request's max_tokens, status /
        finish / usage counts, and the prompt text sent + the text / reasoning received (the judge ties the ids to
        them: text_check). Report-only: no check reads it."""
        if not self.a.token_ids:
            return
        mt = max_tokens if isinstance(max_tokens, dict) else {i: max_tokens for i in res}
        pr = prompts if isinstance(prompts, dict) else dict(enumerate(prompts))
        self.ids[name] = {str(i): {"prompt_token_ids": r.get("prompt_token_ids"), "token_ids": r.get("token_ids"),
                                   "prompt_text": pr.get(i), "text": r.get("text"), "reasoning": r.get("reasoning"),
                                   "max_tokens": int(mt[i]), "status": r.get("status"), "done": r.get("done"),
                                   "finish_reason": r.get("finish_reason"), "error": r.get("error"),
                                   "completion_tokens": r.get("completion_tokens"),
                                   "prompt_tokens": r.get("prompt_tokens")}
                          for i, r in sorted(res.items())}

    def cmpl(self, prompt, max_tokens, **kw) -> dict:
        """Buffered greedy completion -> {status, text, finish, tokens, raw}."""
        r = self.c.call("POST", "/v1/completions", self.cmpl_body(prompt, max_tokens, **kw))
        j = r.get("json") or {}
        ch = (j.get("choices") or [{}])[0]
        return {"status": r["status"], "text": ch.get("text"), "finish": ch.get("finish_reason"),
                "tokens": (j.get("usage") or {}).get("completion_tokens"),
                "prompt_tokens": (j.get("usage") or {}).get("prompt_tokens"), "error": r.get("error") or j.get("error")}

    # -- checks
    def c_health(self) -> None:
        r = self.c.call("GET", "/health", auth=None)
        h = r.get("json") or {}
        st = h.get("selftest")
        st_ok = st is None or st is True or (isinstance(st, dict) and bool(st.get("ok")))
        self.metrics["health_initial"] = h
        self.record("health_ready", r["status"] == 200 and h.get("ready", False) is True and st_ok,
                    status=r["status"], ready=h.get("ready"), selftest=st, error=r.get("error"))
        self.record("selftest_present", None, gating=False, present=st is not None)

    def c_models(self) -> None:
        r = self.c.call("GET", "/v1/models")
        data = (r.get("json") or {}).get("data") or [{}]
        self.max_seq = int(data[0].get("max_model_len") or self.max_seq)
        self.metrics["server"] = {"model": data[0].get("id"), "max_model_len": data[0].get("max_model_len"),
                                  "lanes_total": (self.metrics.get("health_initial") or {}).get("lanes_total")}
        self.record("models", r["status"] == 200 and bool(data[0].get("id")), status=r["status"],
                    model=data[0].get("id"), max_model_len=data[0].get("max_model_len"))

    def calibrate(self) -> None:
        n = max(32, min(2000, self.max_seq - 16))
        text = " ".join(FILLER * 4)[:n]
        r = self.cmpl(text, 1)
        if r["status"] == 200 and r["prompt_tokens"]:
            self.cpt = max(0.5, len(text) / r["prompt_tokens"])
        self.metrics["chars_per_token"] = round(self.cpt, 3)

    def c_ready(self) -> None:
        r = self.cmpl(READY_PROMPT, 16)
        bad = text_sanity(r["text"])
        if r["status"] == 200:
            self.keep("ready_real_completion", r["text"])
        right = READY_ANSWER in (r["text"] or "").lower()
        self.record("ready_real_completion", r["status"] == 200 and r["finish"] in ("stop", "length")
                    and (r["tokens"] or 0) >= 1 and not bad and right, status=r["status"], finish=r["finish"],
                    tokens=r["tokens"], text=(r["text"] or "")[:120], sanity=bad, answer_ok=right,
                    want=READY_ANSWER, error=r["error"])

    def c_facts(self) -> None:
        rows, hits = [], 0
        for prompt, accept in FACTS:
            r = self.cmpl(prompt, 8)
            if r["status"] == 200 and r["text"]:
                self.keep("knowledge_facts", r["text"])
            ok = r["status"] == 200 and any(a in (r["text"] or "").lower() for a in accept)
            hits += ok
            rows.append({"want": accept, "ok": ok, "status": r["status"], "text": (r["text"] or "")[:60]})
        need = max(1, len(FACTS) - 1)
        self.record("knowledge_facts", hits >= need, hits=hits, need=need, rows=rows)

    def c_rerun(self) -> None:
        rows, ok = [], True
        for i in range(3):
            p = self.prompt(100 + i, 64, self.a.eq_max_tokens)
            a, b = self.cmpl(p, self.a.eq_max_tokens), self.cmpl(p, self.a.eq_max_tokens)
            same = a["status"] == b["status"] == 200 and (a["text"], a["finish"], a["tokens"]) == (
                b["text"], b["finish"], b["tokens"])
            ok &= same
            for x in (a, b):
                if x["status"] == 200:
                    self.keep("greedy_rerun_equal", x["text"])
            rows.append({"equal": same, "status": [a["status"], b["status"]], "first_div": lcp(a["text"] or "",
                                                                                               b["text"] or ""),
                         "a": (a["text"] or "")[:80], "b": (b["text"] or "")[:80]})
        self.record("greedy_rerun_equal", ok, rows=rows)
        self._stop_base = self.cmpl(self.prompt(100, 64, 32), 32)

    def c_stream_buffered(self) -> None:
        p = self.prompt(103, 64, self.a.eq_max_tokens)
        b = self.cmpl(p, self.a.eq_max_tokens)
        s = self.c.stream("/v1/completions", self.cmpl_body(p, self.a.eq_max_tokens))
        if s["status"] == 200:
            self.keep("stream_equals_buffered", s["text"])
        ok = (b["status"] == s["status"] == 200 and s["done"] and not s["error"] and s["text"] == b["text"]
              and s["finish_reason"] == b["finish"])
        self.record("stream_equals_buffered", ok, status=[b["status"], s["status"]], done=s["done"],
                    finish=[b["finish"], s["finish_reason"]], first_div=lcp(b["text"] or "", s["text"]),
                    error=s["error"])

    def c_max_tokens(self) -> None:
        r = self.cmpl(self.prompt(104, 64, 4), 4)
        ok = r["status"] == 200 and ((r["finish"] == "length" and r["tokens"] == 4)
                                     or (r["finish"] == "stop" and (r["tokens"] or 0) <= 4))
        self.record("max_tokens_length", ok, status=r["status"], finish=r["finish"], tokens=r["tokens"])

    def c_stop_string(self) -> None:
        base = getattr(self, "_stop_base", None) or self.cmpl(self.prompt(100, 64, 32), 32)
        t = base["text"] or ""
        stop = None
        for k in range(2, max(2, len(t) - 2)):
            cand = t[k:k + 3]
            if len(cand) == 3 and cand.strip() == cand and t.find(cand) == k:
                stop = cand
                break
        if base["status"] != 200 or stop is None:
            self.record("stop_string", False, reason="no usable baseline output", base=t[:80])
            return
        r = self.cmpl(self.prompt(100, 64, 32), 32, stop=[stop])
        want = t[:t.find(stop)]
        self.record("stop_string", r["status"] == 200 and r["finish"] == "stop" and r["text"] == want,
                    stop=stop, status=r["status"], finish=r["finish"], got=(r["text"] or "")[:80], want=want[:80])

    def c_sampling(self) -> None:
        p = SAMPLE_PROMPT       # open-ended continuation: high entropy at temperature 0.8
        n = self.a.eq_max_tokens
        kw = {"temperature": 0.8, "top_p": 0.95}
        a = self.cmpl(p, n, seed=1234, **kw)
        b = self.cmpl(p, n, seed=1234, **kw)
        others = [self.cmpl(p, n, seed=sd, **kw) for sd in (4321, 777, 99991)]
        g = self.cmpl(p, n)
        for x in (a, b, g, *others):
            if x["status"] == 200:
                self.keep("seeded_sampling", x["text"])
        self.record("seeded_sampling_repro", a["status"] == b["status"] == 200 and a["text"] == b["text"]
                    and not text_sanity(a["text"]), status=[a["status"], b["status"]],
                    first_div=lcp(a["text"] or "", b["text"] or ""), sanity=text_sanity(a["text"]))
        # a server that ignores temperature / top_p / seed returns the greedy text for every seed
        runs = [g, a, *others]
        distinct = len({x["text"] for x in runs if x["status"] == 200})
        self.record("seed_variation", all(x["status"] == 200 for x in runs) and distinct >= 2,
                    distinct=distinct, n=len(runs), status=[x["status"] for x in runs],
                    sampled_differs_from_greedy=any(x["text"] != g["text"] for x in (a, *others)))

    def _chat(self, body) -> dict:
        r = self.c.call("POST", "/v1/chat/completions", body)
        j = r.get("json") or {}
        ch = (j.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        return {"status": r["status"], "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                "tool_calls": m.get("tool_calls") or [], "finish": ch.get("finish_reason"),
                "error": r.get("error") or j.get("error")}

    def c_chat(self) -> None:
        msgs = [{"role": "user", "content": CHAT_Q}]
        body = self.chat_body(msgs, self.a.chat_max_tokens)
        r = self._chat(body)
        right = CHAT_ANSWER in r["content"] or (r["finish"] != "stop" and CHAT_ANSWER in r["reasoning"])
        ok = (r["status"] == 200 and bool(r["reasoning"]) and not text_sanity(r["reasoning"]) and right
              and (r["finish"] != "stop" or (bool(r["content"]) and not text_sanity(r["content"]))))
        for k in ("reasoning", "content"):
            if r[k]:
                self.keep("chat_thinking", r[k])
        self.record("chat_thinking", ok, status=r["status"], finish=r["finish"], answer_ok=right,
                    want=CHAT_ANSWER, reasoning=r["reasoning"][:120],
                    content=r["content"][:120], error=r["error"])
        if not self.skipped("chat_stream_equals_buffered"):
            s = self.c.stream("/v1/chat/completions", body)
            self.record("chat_stream_equals_buffered", s["status"] == 200 and s["done"] and not s["error"]
                        and s["reasoning"] == r["reasoning"] and s["text"] == r["content"]
                        and s["finish_reason"] == r["finish"], status=s["status"], done=s["done"],
                        finish=s["finish_reason"], reasoning_div=lcp(s["reasoning"], r["reasoning"]),
                        content_div=lcp(s["text"], r["content"]), error=s["error"])
        else:
            self.checks["chat_stream_equals_buffered"] = {"gating": True, "status": "SKIP", "detail": {}}

    def c_chat_nothink(self) -> None:
        r = self._chat(self.chat_body([{"role": "user", "content": CHAT_Q}], self.a.chat_max_tokens,
                                      chat_template_kwargs={"enable_thinking": False}))
        if r["content"]:
            self.keep("chat_no_thinking", r["content"])
        right = CHAT_ANSWER in r["content"]
        self.record("chat_no_thinking", r["status"] == 200 and not r["reasoning"] and r["finish"] in ("stop", "length")
                    and not text_sanity(r["content"]) and right, status=r["status"], finish=r["finish"],
                    answer_ok=right, want=CHAT_ANSWER,
                    content=r["content"][:120], reasoning=r["reasoning"][:60], error=r["error"])

    def c_tool(self) -> None:
        r = self._chat(self.chat_body([{"role": "user", "content": TOOL_Q}], self.a.chat_max_tokens, tools=TOOLS))
        tc = r["tool_calls"][0] if r["tool_calls"] else {}
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "")
            args_ok = isinstance(args, dict)
        except (TypeError, ValueError):
            args, args_ok = None, False
        city_ok = args_ok and TOOL_CITY in str(args.get("city", "")).lower()
        self.record("chat_tool_call", r["status"] == 200 and fn.get("name") == "get_weather" and args_ok and city_ok
                    and r["finish"] == "tool_calls", status=r["status"], finish=r["finish"], function=fn.get("name"),
                    city_ok=city_ok,
                    arguments=fn.get("arguments"), content=r["content"][:80], error=r["error"])

    def c_errors(self) -> None:
        big = " hello" * (self.max_seq + 16)
        msgs = [{"role": "user", "content": "hi"}]
        cases = [
            ("error_auth_missing_401", "POST", "/v1/completions", self.cmpl_body("hi", 2), None, None, {401}),
            ("error_auth_bad_401", "POST", "/v1/completions", self.cmpl_body("hi", 2), "wrong-key-x", None, {401}),
            ("error_oversize_prompt_400", "POST", "/v1/completions", self.cmpl_body(big, 4), True, None, {400}),
            ("error_ctx_overflow_400", "POST", "/v1/completions", self.cmpl_body("hi", self.max_seq), True, None,
             {400}),
            ("error_temperature_400", "POST", "/v1/completions", self.cmpl_body("hi", 2, temperature=5.0), True,
             None, {400}),
            ("error_top_p_400", "POST", "/v1/completions", self.cmpl_body("hi", 2, top_p=0.0), True, None, {400}),
            ("error_n2_400", "POST", "/v1/chat/completions", self.chat_body(msgs, 2, n=2), True, None, {400}),
            ("error_logprobs_400", "POST", "/v1/chat/completions", self.chat_body(msgs, 2, logprobs=True), True,
             None, {400}),
            ("error_max_tokens_zero_400", "POST", "/v1/completions", self.cmpl_body("hi", 0), True, None, {400}),
            ("error_unknown_model_404", "POST", "/v1/completions", self.cmpl_body("hi", 2, model="no-such-model"),
             True, None, {404}),
            ("error_empty_messages_400", "POST", "/v1/chat/completions", self.chat_body([], 2), True, None, {400}),
            ("error_malformed_json_400", "POST", "/v1/completions", None, True, b'{"prompt": "hi", ', {400}),
        ]
        for name, method, path, body, auth, raw, want in cases:
            if self.skipped(name):
                self.checks[name] = {"gating": True, "status": "SKIP", "detail": {}}
                continue
            r = self.c.call(method, path, body, auth=auth, raw=raw)
            err = (r.get("json") or {}).get("error")
            clean = isinstance(err, dict) and bool(err.get("message"))
            self.record(name, r["status"] in want and clean, status=r["status"], want=sorted(want),
                        message=(err or {}).get("message", "")[:100] if isinstance(err, dict) else None,
                        error=r.get("error"))

    # -- concurrency
    def _run_set(self, prompts: dict[int, str], mode: str, poll: bool = False, max_tokens: dict | None = None,
                 interval: float | None = None) -> tuple[dict, dict]:
        """Run prompts concurrently. mode: conc (all at once), shuf (shuffled submit order, 20 ms apart), stag
        (arrivals --stag-interval (or `interval`) apart, in dict order). max_tokens: per prompt (default
        --eq-max-tokens). Returns ({i: stream result}, {wall_s, max_busy, max_queued})."""
        res: dict[int, dict] = {}
        order = list(prompts)
        gap = self.a.stag_interval if interval is None else interval
        mt = {i: (max_tokens or {}).get(i, self.a.eq_max_tokens) for i in order}
        if mode == "shuf":
            random.Random(7).shuffle(order)
        barrier = threading.Barrier(len(order))
        seen = {"max_busy": 0, "max_queued": 0}
        stop = threading.Event()

        def poller():
            while not stop.is_set():
                h = self.c.call("GET", "/health", auth=None).get("json") or {}
                seen["max_busy"] = max(seen["max_busy"], int(h.get("lanes_busy") or 0))
                seen["max_queued"] = max(seen["max_queued"], int(h.get("queued") or 0))
                stop.wait(0.05)

        def one(pos, i):
            barrier.wait()
            if mode == "shuf":
                time.sleep(0.02 * pos)
            elif mode == "stag":
                time.sleep(gap * pos)
            try:
                res[i] = self.c.stream("/v1/completions", self.eq_body(prompts[i], mt[i]))
            except Exception as e:      # never lose a request from the tally
                res[i] = {"status": 0, "error": repr(e), "text": "", "e2e_s": 0.0}

        th = [threading.Thread(target=one, args=(k, i), daemon=True) for k, i in enumerate(order)]
        pt = threading.Thread(target=poller, daemon=True) if poll else None
        t0 = time.perf_counter()
        if pt:
            pt.start()
        for t in th:
            t.start()
        # every request is bounded by its own budget; the join bound adds the submit stagger and a margin, and a
        # thread still running after it is a failed request (never a hang of the whole run)
        stagger = (gap if mode == "stag" else 0.02 if mode == "shuf" else 0.0) * len(order)
        join_by = time.perf_counter() + max(self.c.budget(self.cmpl_body("", m)) for m in mt.values()) + stagger + 30.0
        for t in th:
            t.join(max(0.0, join_by - time.perf_counter()))
        wall = time.perf_counter() - t0
        stop.set()
        if pt:
            pt.join(10.0)
        for i in order:
            if i not in res:
                res[i] = {"status": 0, "error": "request thread still running after its deadline", "text": "",
                          "e2e_s": wall}
        last_submit = (gap if mode == "stag" else 0.02 if mode == "shuf" else 0.0) * (len(order) - 1)
        return dict(res), dict(seen, wall_s=wall, stagger_s=last_submit)

    def _summ(self, res: dict, wall: float, stagger_s: float = 0.0) -> dict:
        ok = [r for r in res.values() if r["status"] == 200]
        toks = sum(r.get("completion_tokens") or 0 for r in ok)
        ttft = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
        dec = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s")]
        e2e = [r["e2e_s"] for r in ok]
        gaps = [r["max_gap_s"] for r in ok if r.get("max_gap_s") is not None]
        q = lambda xs, f: round(f(xs), 4) if xs else None   # noqa: E731
        return {"n": len(res), "ok": len(ok), "wall_s": round(wall, 3), "completion_tokens": toks,
                "agg_tok_s": round(toks / wall, 3) if wall > 0 else None, "wall_includes_stagger_s": stagger_s,
                "ttft_s_median": q(ttft, statistics.median), "ttft_s_max": q(ttft, max),
                "e2e_s_median": q(e2e, statistics.median), "e2e_s_max": q(e2e, max),
                "decode_tok_s_median": q(dec, statistics.median),
                "max_inter_token_gap_s": q(gaps, max), "inter_token_gap_s_median": q(gaps, statistics.median),
                "label": "M client side; decode_tok_s approx (1 token assumed in the first event); inter-token gap = "
                         "largest interval between consecutive non-empty SSE deltas after the first; agg_tok_s wall "
                         "includes the submit stagger"}

    def _complete(self, name: str, res: dict) -> bool:
        """Records <name>_complete (transport + finish + sanity); returns True iff every request came back whole
        (200, [DONE], finish stop|length, no error), i.e. its text can serve as an equality reference (sanity is
        judged here and by garbage_detector, not by the equality checks)."""
        bad, whole = [], True
        for i, r in sorted(res.items()):
            why = []
            if r["status"] != 200:
                why.append(f"status {r['status']}")
            if r.get("error"):
                why.append(f"error {str(r['error'])[:80]}")
            if not r.get("done"):
                why.append("no [DONE]")
            if r.get("finish_reason") not in ("stop", "length"):
                why.append(f"finish {r.get('finish_reason')}")
            whole &= not why
            s = text_sanity(r.get("text"))
            if s:
                why.append(f"sanity {s}")
            if r["status"] == 200 and r.get("text"):
                self.keep(name, r["text"])
            if why:
                bad.append({"i": i, "why": why})
        self.record(f"{name}_complete", not bad, n=len(res), bad=bad[:8])
        return whole

    def _equality(self, name: str, res: dict, seq: dict, group_of: dict | None = None) -> None:
        """vs the sequential baseline. exact = same text, finish reason and completion_tokens. A divergent request is
        a CROSS-REQUEST match only when it reproduces another request's baseline well past its own divergence
        point: equal to it, or lcp_other >= max(own + cross_margin, 0.8 * min(len(got), len(other))) (a weaker
        overlap, e.g. a shared " The ..." opening after a near-tie flip, is listed as weak_cross, informative).
        FAIL on: any cross-request match; exact fraction < --min-exact-frac; any prompt-length group (eq prompt i uses
        --conc-lens[i % k]) with exact fraction < --min-group-exact-frac; more than max(1, n // 8) divergences before
        --early-div-tokens tokens (chars = tokens * calibrated chars/token: corruption diverges at once, a near tie
        anywhere). EVERY divergence is listed (untruncated, full texts): GO needs each verified as a near tie."""
        lens = [int(x) for x in self.a.conc_lens.split(",")]
        margin = int(self.a.cross_margin_tokens * self.cpt)
        early_chars = int(self.a.early_div_tokens * self.cpt)
        exact, div, cross = 0, [], []
        groups: dict[int, list[int]] = {}
        for i, r in sorted(res.items()):
            base = seq.get(i) or {}
            got, want = r.get("text") or "", base.get("text") or ""
            g = groups.setdefault(group_of[i] if group_of else lens[i % len(lens)], [0, 0])
            g[1] += 1
            same_tokens = (r.get("completion_tokens") is None or base.get("completion_tokens") is None
                           or r.get("completion_tokens") == base.get("completion_tokens"))
            if got == want and r.get("finish_reason") == base.get("finish_reason") and same_tokens:
                exact += 1
                g[0] += 1
                continue
            own = lcp(got, want)
            others = [(lcp(got, (seq[j].get("text") or "")), j) for j in seq if j != i
                      and (seq[j].get("text") or "") != want]
            best, bj = max(others) if others else (0, None)
            row = {"i": i, "prompt_len_target": group_of[i] if group_of else lens[i % len(lens)], "first_div_char": own,
                   "early": own < early_chars, "len": [len(got), len(want)],
                   "completion_tokens": [r.get("completion_tokens"), base.get("completion_tokens")],
                   "finish": [r.get("finish_reason"), base.get("finish_reason")],
                   "got": got, "want": want}
            if bj is not None and best > own:
                other = seq[bj].get("text") or ""
                strong = bool(got and got == other) or best >= max(own + margin, 0.8 * min(len(got), len(other)))
                row.update(matches_request=bj, other_lcp=best)
                if strong:
                    cross.append(row)
                elif best >= 4:
                    row["weak_cross"] = True
            div.append(row)
        n = len(res)
        frac = exact / n if n else 0.0
        group_frac = {str(L): round(e / t, 3) for L, (e, t) in sorted(groups.items())}
        bad_groups = [L for L, f in group_frac.items() if f < self.a.min_group_exact_frac]
        early = [d["i"] for d in div if d["early"]]
        max_early = max(1, n // 8)
        ok = not cross and frac >= self.a.min_exact_frac and not bad_groups and len(early) <= max_early
        self.record(f"{name}_equality", ok, exact=exact, n=n, exact_frac=round(frac, 3),
                    min_exact_frac=self.a.min_exact_frac, group_exact_frac=group_frac,
                    min_group_exact_frac=self.a.min_group_exact_frac, bad_groups=bad_groups,
                    early_divergences=early, max_early=max_early, early_chars=early_chars,
                    cross_request=[d["i"] for d in cross], needs_near_tie_check=[d["i"] for d in div],
                    divergences=div)

    def c_concurrency(self) -> None:
        prompts = self.eq_prompts()
        seq = {}
        t0 = time.perf_counter()
        for i, p in enumerate(prompts):
            seq[i] = self.c.stream("/v1/completions", self.eq_body(p, self.a.eq_max_tokens))
        wall = time.perf_counter() - t0
        self.metrics["conc1_sequential"] = self._summ(seq, wall)
        self.metrics["eq_prompt_tokens"] = [seq[i].get("prompt_tokens") for i in sorted(seq)]
        self.keep_ids("seq", seq, self.a.eq_max_tokens, prompts)
        seq_ok = self._complete("seq", seq)
        outs = [seq[i]["text"] for i in seq if seq[i]["status"] == 200]
        need = max(2, len(prompts) // 4)
        self.record("distinct_outputs", len(set(outs)) >= need, distinct=len(set(outs)), need=need, n=len(outs))
        if not seq_ok:
            for name in ("conc16", "shuf8", "stag8", "conc32"):
                self.record(f"{name}_equality", False, reason="sequential baseline incomplete")
        sets = [("conc16", self.a.conc, "conc"), ("shuf8", self.a.shuf, "shuf"), ("stag8", self.a.stag, "stag"),
                ("conc32", self.a.over, "conc")]
        for name, n, mode in sets:
            if self.skipped(f"{name}_*") or n <= 0:
                for s in ("complete", "equality"):
                    self.checks[f"{name}_{s}"] = {"gating": True, "status": "SKIP", "detail": {}}
                continue
            sub = {i: prompts[i] for i in range(n)}
            res, seen = self._run_set(sub, mode, poll=True)
            self.keep_ids(name, res, self.a.eq_max_tokens, sub)
            self.metrics[name] = dict(self._summ(res, seen["wall_s"], seen["stagger_s"]),
                                      max_lanes_busy=seen["max_busy"],
                                      max_queued=seen["max_queued"])
            self._complete(name, res)
            if seq_ok:
                self._equality(name, res, {i: seq[i] for i in sub})
            if name == "conc32":
                lanes = (self.metrics.get("health_initial") or {}).get("lanes_total")
                self.record("conc32_queueing", None, gating=False, n=n, lanes_total=lanes,
                            max_lanes_busy=seen["max_busy"], max_queued=seen["max_queued"],
                            exceeds_lanes=(n > lanes) if lanes else None)

    def c_lengths(self) -> None:
        rows, ok = [], True
        for L in [int(x) for x in self.a.lens.split(",")]:
            p = self.prompt(200 + L % 97, L, self.a.metrics_max_tokens)
            r = self.c.stream("/v1/completions", self.cmpl_body(p, self.a.metrics_max_tokens))
            good = (r["status"] == 200 and r["done"] and not r["error"] and r["finish_reason"] in ("stop", "length")
                    and not text_sanity(r["text"]))
            ok &= good
            if r["status"] == 200 and r["text"]:
                self.keep(f"len{L}", r["text"])
            rows.append({"target_tokens": L, "prompt_tokens": r.get("prompt_tokens"), "ok": good,
                         "status": r["status"], "ttft_s": r.get("ttft_s"), "e2e_s": round(r["e2e_s"], 4),
                         "completion_tokens": r.get("completion_tokens"), "decode_tok_s": r.get("decode_tok_s"),
                         "error": r.get("error")})
        self.metrics["lengths"] = rows
        self.record("lengths_complete", ok, rows=[{k: x[k] for k in ("target_tokens", "prompt_tokens", "ok",
                                                                      "status")} for x in rows])

    def c_stall(self) -> None:
        """LC3 stall set (PLAN LC3 pass case): short count chats decoding while one long prompt is prefilled."""
        a = self.a
        long_p = self.prompt(900, a.stall_long_len, a.eq_max_tokens)
        k_short = max(1, min(a.stall_max_tokens, self.max_seq - len(STALL_PROMPT) - 8))
        ref_s = self.c.stream("/v1/completions", self.eq_body(STALL_PROMPT, k_short))      # solo references
        ref_l = self.c.stream("/v1/completions", self.eq_body(long_p, a.eq_max_tokens))
        n = a.stall_n + 1
        li = max(0, min(a.stall_long_pos, n - 1))
        prompts = {i: (long_p if i == li else STALL_PROMPT) for i in range(n)}
        mts = {i: (a.eq_max_tokens if i == li else k_short) for i in range(n)}
        res, seen = self._run_set(prompts, "stag", poll=True, max_tokens=mts, interval=a.stall_interval)
        self.keep_ids("stall", res, mts, prompts)
        self.keep_ids("stall_ref", {0: ref_s, 1: ref_l}, {0: k_short, 1: a.eq_max_tokens}, {0: STALL_PROMPT, 1: long_p})
        shorts = [i for i in range(n) if i != li]
        L = res[li]
        ok_s = [res[i] for i in shorts if res[i]["status"] == 200]
        gaps = [r["max_gap_s"] for r in ok_s if r.get("max_gap_s") is not None]
        covered, hole = None, None
        if L["status"] == 200 and L.get("t_first"):
            lo, hi = L["t0"], L["t_first"]
            ivs = sorted((r["t_first"], r["t_end"]) for r in ok_s if r.get("t_first"))
            x = lo
            for s0, s1 in ivs:          # union of the shorts' streaming intervals must cover [long submit, first token]
                if s0 > x:
                    break
                x = max(x, s1)
            covered = x >= hi
            hole = None if covered else round(x - lo, 3)
        lp = ref_l.get("prompt_tokens") or 0
        nch = -(-lp // a.prefill_cp) if lp else None
        chunk = round(ref_l["ttft_s"] / nch, 4) if nch and ref_l.get("ttft_s") else None
        after = [res[i]["ttft_s"] for i in shorts if i > li and res[i].get("ttft_s") is not None]
        q = lambda xs, f: round(f(xs), 4) if xs else None   # noqa: E731
        self.metrics["stall"] = {
            "n_short": len(shorts), "long_pos": li, "short_max_tokens": k_short, "interval_s": a.stall_interval,
            "long_prompt_tokens": lp, "long_chunks": nch, "prefill_cp": a.prefill_cp,
            "long_solo_ttft_s": ref_l.get("ttft_s"), "chunk_s_est": chunk, "long_ttft_s": L.get("ttft_s"),
            "max_inter_token_gap_s": q(gaps, max), "inter_token_gap_s_median": q(gaps, statistics.median),
            "short_max_gap_s": [res[i].get("max_gap_s") for i in shorts],
            "short_ttft_after_long_s_max": q(after, max), "short_ttft_after_long_s_median": q(after, statistics.median),
            "covered": covered, "uncovered_after_s": hole, "max_lanes_busy": seen["max_busy"],
            "max_queued": seen["max_queued"], "wall_s": round(seen["wall_s"], 3)}
        refs = {i: (ref_l if i == li else ref_s) for i in range(n)}
        whole = self._complete("stall", res)
        ref_ok = all(r["status"] == 200 and r.get("done") and r.get("finish_reason") in ("stop", "length")
                     for r in (ref_s, ref_l))
        if whole and ref_ok:
            self._equality("stall", res, refs, group_of={i: "stall" for i in range(n)})
        else:
            self.record("stall_equality", False, reason="incomplete set or solo reference",
                        ref_status=[ref_s["status"], ref_l["status"]])
        self.record("stall_covered", bool(covered), covered=covered, uncovered_after_s=hole,
                    long_ttft_s=L.get("ttft_s"), long_status=L["status"], short_max_tokens=k_short)

    def c_cancel_prefill(self) -> None:
        """Cancel before the first token of a multi-chunk prompt being prefilled next to a decoding request (LC3:
        the cancel-mid-prefill path frees its reserved lane)."""
        a = self.a
        k_bg = max(1, min(256, self.max_seq - len(STALL_PROMPT) - 8))
        bg: dict = {}
        th = threading.Thread(target=lambda: bg.update(
            self.c.stream("/v1/completions", self.cmpl_body(STALL_PROMPT, k_bg))), daemon=True)
        th.start()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 60.0 and th.is_alive():       # the background request is on a lane
            h = self.c.call("GET", "/health", auth=None).get("json") or {}
            if int(h.get("lanes_busy") or 0) >= 1:
                break
            time.sleep(0.02)
        p = self.prompt(901, a.cancel_prefill_len, 8)
        body = dict(self.cmpl_body(p, 8), stream=True)
        conn = http.client.HTTPConnection(self.c.host, self.c.port, timeout=30)
        mid, peak = False, {}
        try:
            conn.request("POST", self.c.base + "/v1/completions", body=json.dumps(body).encode("utf-8"),
                         headers=self.c._headers(True))
            t_sub = time.perf_counter()
            while time.perf_counter() - t_sub < a.cancel_prefill_wait_s:
                h = self.c.call("GET", "/health", auth=None).get("json") or {}
                if int(h.get("prefilling") or 0) >= 1:
                    mid, peak = True, h
                    break
                time.sleep(0.02)
        finally:
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)
            except (OSError, AttributeError):
                pass
            conn.close()
        th.join(self.c.budget(self.cmpl_body("", k_bg)) + 30.0)
        bg_ok = bg.get("status") == 200 and bool(bg.get("done")) and not bg.get("error")
        t1 = time.perf_counter()
        settled, h = None, {}
        while time.perf_counter() - t1 < a.cancel_settle_s:
            h = self.c.call("GET", "/health", auth=None).get("json") or {}
            if all(int(h.get(k) or 0) == 0 for k in ("lanes_busy", "queued", "prefilling")):
                settled = time.perf_counter() - t1
                break
            time.sleep(0.05)
        nxt = self.cmpl(READY_PROMPT, 8)
        if nxt["status"] == 200 and nxt["text"]:
            self.keep("cancel_prefill_next", nxt["text"])
        mm = PREFILL_CANCELLED_RE.search(self.c.call("GET", "/metrics").get("text") or "")
        total = float(mm.group(1)) if mm else None
        self.record("cancel_prefill_frees_lane", bg_ok and settled is not None and nxt["status"] == 200
                    and (nxt["tokens"] or 0) >= 1, mid_prefill=mid, prefill_cancelled_total=total,
                    prefilling_seen=peak.get("prefilling"), bg_status=bg.get("status"), bg_tokens=bg.get("completion_tokens"),
                    settle_s=None if settled is None else round(settled, 3), health=h, next_status=nxt["status"])

    def c_cancel(self) -> None:
        p = CANCEL_PROMPT      # invites a long greedy continuation (no EOS before the disconnect)
        mx = max(1, min(self.a.cancel_max_tokens, self.max_seq - len(p) - 8))   # a token covers >= 1 char
        s = self.c.stream("/v1/completions", self.cmpl_body(p, mx), disconnect_after=self.a.cancel_after)
        t0 = time.perf_counter()
        settled, h = None, {}
        while time.perf_counter() - t0 < self.a.cancel_settle_s:
            h = self.c.call("GET", "/health", auth=None).get("json") or {}
            if int(h.get("lanes_busy") or 0) == 0 and int(h.get("queued") or 0) == 0:
                settled = time.perf_counter() - t0
                break
            time.sleep(0.05)
        nxt = self.cmpl(READY_PROMPT, 8)
        if nxt["status"] == 200 and nxt["text"]:
            self.keep("cancel_next", nxt["text"])
        self.record("cancel_frees_lane", s["status"] == 200 and s["disconnected"] and settled is not None
                    and nxt["status"] == 200 and (nxt["tokens"] or 0) >= 1, status=s["status"],
                    disconnected=s["disconnected"], events=s["n_events"], max_tokens=mx,
                    settle_s=None if settled is None else round(settled, 3), health=h, next_status=nxt["status"])

    def c_end(self) -> None:
        r = self.c.call("GET", "/health", auth=None)
        h = r.get("json") or {}
        self.metrics["health_final"] = h
        self.record("health_after", r["status"] == 200 and h.get("ready") is True
                    and int(h.get("lanes_busy") or 0) == 0 and int(h.get("queued") or 0) == 0,
                    status=r["status"], ready=h.get("ready"), lanes_busy=h.get("lanes_busy"), queued=h.get("queued"))
        m = self.c.call("GET", "/metrics")
        body = m.get("text") or ""
        live, found = 0.0, False
        for mm in LIVE_RE.finditer(body):
            found = True
            try:
                live += float(mm.group(1))
            except ValueError:
                live = float("nan")
        watch = bool(WATCH_RE.search(body))
        self.record("live_compiles_zero", m["status"] == 200 and watch and live == 0, status=m["status"],
                    live_compiles=live, live_metric_present=found, compile_watch_present=watch,
                    metrics_chars=len(body))
        bad = [{"where": w, "why": text_sanity(t), "text": t[:60]} for w, t in self.texts if text_sanity(t)]
        self.record("garbage_detector", bool(self.texts) and not bad, n_texts=len(self.texts), bad=bad[:8])

    def _report(self, extra_failed=()) -> dict:
        checks = dict(self.checks)
        gating_failed = sorted({k for k, v in checks.items() if v["gating"] and v["status"] == "FAIL"}
                               | set(extra_failed))
        return {"verdict": "PASS" if not gating_failed else "FAIL", "gating_failed": gating_failed,
                "skipped": sorted(k for k, v in checks.items() if v["status"] == "SKIP"),
                "url": self.a.url, "auth": self.c.api_key is not None, "checks": checks, "metrics": dict(self.metrics),
                "config": {k: v for k, v in vars(self.a).items() if k not in ("api_key",)},
                "labels": "timings [M] client side (include HTTP); equality is text-level on decoded outputs",
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **({"token_ids": {"max_seq": self.max_seq, "sets": dict(self.ids)}} if self.a.token_ids else {})}

    def _write(self, out: dict) -> Path:
        p = Path(self.a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".tmp{threading.get_ident()}")
        tmp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, p)
        return p

    def _on_deadline(self) -> None:
        """--deadline-s expired (a stuck server, or a request that outlived every bound): write the partial report
        with verdict FAIL ("run_deadline") and exit 1 at once, whatever the main thread is blocked on."""
        with self._lock:
            if self._finished:
                return
            self._finished = True
            try:
                out = self._report(["run_deadline"])
                out["deadline_s"] = self.a.deadline_s
                p = self._write(out)
                print(f"[serve_smoke] DEADLINE {self.a.deadline_s} s exceeded: verdict FAIL -> {p}", file=sys.stderr,
                      flush=True)
            finally:
                self.exit_fn(1)

    def run(self) -> int:
        self._lock, self._finished = threading.Lock(), False
        self.exit_fn = getattr(self, "exit_fn", os._exit)
        wd = threading.Timer(self.a.deadline_s, self._on_deadline)
        wd.daemon = True
        wd.start()
        try:
            for name, fn in (("health_ready", self.c_health), ("models", self.c_models),
                             ("calibrate", self.calibrate), ("ready_real_completion", self.c_ready),
                             ("knowledge_facts", self.c_facts), ("greedy_rerun_equal", self.c_rerun),
                             ("stream_equals_buffered", self.c_stream_buffered),
                             ("max_tokens_length", self.c_max_tokens), ("stop_string", self.c_stop_string),
                             ("seeded_sampling_repro", self.c_sampling), ("chat_thinking", self.c_chat),
                             ("chat_no_thinking", self.c_chat_nothink), ("chat_tool_call", self.c_tool),
                             ("errors", self.c_errors), ("concurrency", self.c_concurrency),
                             ("lengths_complete", self.c_lengths), ("stall", self.c_stall),
                             ("cancel_prefill_frees_lane", self.c_cancel_prefill),
                             ("cancel_frees_lane", self.c_cancel), ("end", self.c_end)):
                if (name == "stall" and self.a.stall_long_len <= 0) or (
                        name == "cancel_prefill_frees_lane" and self.a.cancel_prefill_len <= 0):
                    continue                    # opt-in (LC3 A/B): absent from the default matrix
                self.run_check(name, fn)
        finally:
            wd.cancel()
        with self._lock:
            if self._finished:
                return 1
            self._finished = True
            out = self._report()
            p = self._write(out)
        print(f"[serve_smoke] verdict {out['verdict']} gating_failed={out['gating_failed']} "
              f"skipped={out['skipped']} -> {p}", file=sys.stderr)
        return 0 if not out["gating_failed"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=os.environ.get("ERGO_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--model", default=None, help="model name sent in requests (default: none, server default)")
    ap.add_argument("--timeout", type=float, default=900.0, help="cap of any one request's wall-clock budget (s)")
    ap.add_argument("--request-deadline-s", type=float, default=180.0,
                    help="request budget = this + --request-deadline-per-token-s * max_tokens (capped by --timeout); "
                         "keepalives do not extend it")
    ap.add_argument("--request-deadline-per-token-s", type=float, default=0.5)
    ap.add_argument("--deadline-s", type=float, default=3600.0,
                    help="whole-run deadline: write the partial JSON with verdict FAIL (run_deadline), exit 1")
    ap.add_argument("--lens", default="100,2000,8000", help="target prompt tokens for the length/TTFT set")
    ap.add_argument("--conc-lens", default="65,256,1024,2100", help="cycled target prompt tokens of the eq set")
    ap.add_argument("--metrics-max-tokens", type=int, default=128)
    ap.add_argument("--eq-max-tokens", type=int, default=32)
    ap.add_argument("--chat-max-tokens", type=int, default=1024)
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--shuf", type=int, default=8)
    ap.add_argument("--stag", type=int, default=8)
    ap.add_argument("--stag-interval", type=float, default=0.5)
    ap.add_argument("--over", type=int, default=32, help="conc32: more requests than lanes (queueing)")
    ap.add_argument("--min-exact-frac", type=float, default=0.75)
    ap.add_argument("--min-group-exact-frac", type=float, default=0.5,
                    help="exact fraction bar of every prompt-length group (--conc-lens) of an equality set")
    ap.add_argument("--early-div-tokens", type=float, default=8.0,
                    help="a divergence before this many tokens (x calibrated chars/token) is early")
    ap.add_argument("--cross-margin-tokens", type=float, default=6.0,
                    help="a cross-request match must track the other request this many tokens past its own lcp")
    ap.add_argument("--cancel-max-tokens", type=int, default=2000)
    ap.add_argument("--cancel-after", type=int, default=20)
    ap.add_argument("--cancel-settle-s", type=float, default=2.0)
    ap.add_argument("--prefill-cp", type=int, default=1024, help="prefill chunk size (runtime.prefill_chunks) for "
                    "metrics.stall.chunk_s_est")
    ap.add_argument("--stall-long-len", type=int, default=0,
                    help="LC3 stall set: target tokens of the one long prompt (0 = off; clamped to max_seq)")
    ap.add_argument("--stall-n", type=int, default=8, help="LC3 stall set: number of short count chats")
    ap.add_argument("--stall-max-tokens", type=int, default=1024, help="LC3 stall set: max_tokens of each short chat")
    ap.add_argument("--stall-interval", type=float, default=0.5, help="LC3 stall set: submit interval (s)")
    ap.add_argument("--stall-long-pos", type=int, default=4, help="LC3 stall set: submit position of the long prompt")
    ap.add_argument("--cancel-prefill-len", type=int, default=0,
                    help="cancel_prefill_frees_lane: target tokens of the prompt cancelled while prefilling (0 = off)")
    ap.add_argument("--cancel-prefill-wait-s", type=float, default=3.0,
                    help="cancel_prefill_frees_lane: disconnect at the first /health prefilling >= 1, or after this")
    ap.add_argument("--token-ids", action="store_true",
                    help="report-only (L5 v2 oracle judge): send return_token_ids on the equality sets, the stall set "
                         "and their solo references, and save every request's prompt / generated ids under "
                         "`token_ids` (scripts/tpu/l5_oracle.py todo); off = requests and JSON unchanged")
    ap.add_argument("--skip", default="", help="comma list of check-name globs to SKIP (CPU tests only)")
    return ap


def _fail_early(args, gate: str, error: str, rc: int) -> int:
    print(f"[serve_smoke] {gate}: {error}", file=sys.stderr)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"verdict": "FAIL", "gating_failed": [gate], "url": args.url, "error": error}, indent=1),
                 encoding="utf-8")
    return rc


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        key = resolve_api_key(args)
    except ValueError as e:
        return _fail_early(args, "api_key", str(e), 2)
    client = Client(args.url, key, args.timeout, deadline_base_s=args.request_deadline_s,
                    deadline_per_token_s=args.request_deadline_per_token_s)
    probe = client.call("GET", "/health", auth=None)
    if probe["status"] == 0:
        return _fail_early(args, "unreachable", f"cannot reach {args.url}: {probe.get('error')}", 2)
    return Smoke(args, client).run()


if __name__ == "__main__":
    raise SystemExit(main())
