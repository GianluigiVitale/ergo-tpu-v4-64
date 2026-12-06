"""L5 v2 rule (d'): every serving output judged by the CPU oracle (notes/serve-smoke-handover.md (unpublished) "L5 v2").

serve_smoke.py --token-ids saves, per request of the equality sets (seq = the solo baseline, conc16, shuf8, stag8,
conc32) and of the stall set (+ its solo references stall_ref), the prompt ids the engine was fed and EVERY id it
emitted (server extension `return_token_ids`, stop id included), plus the prompt text and the text the client got.
This script turns those JSONs into the deferred oracle format of bucket_oracle and reads the merged verdict:

  todo     smoke JSONs -> <out-dir>/oracle_todo.json (gate "l5_oracle", one greedy_check item per judged request, the
           DeferOracle header: contract sha, vocab, special ids, mxfp8_act / route rounding of the serve run.json,
           oracle key params of the checkpoint, sha256 of this file) + <out-dir>/gate-l5_oracle.rank0.json (the result
           the seal re-judges: lane_prompt_lens / tokens / expected_tokens in item order, health,
           prep_invalid_reasons, serving_defects, text_check, report-only solo-vs-solo and solo-vs-batched).
           Inputs must be the rule's arms (else refused): 2 plain + 1 --spec smoke JSONs, distinct sha256, one
           run.json per launch (exactly one spec.enabled), smoke files named <run_id of their launch>-*.
           Judged on every launch: conc16 / shuf8 / stag8 / conc32 / seq (mandatory) and stall / stall_ref (if run).
  verdict  the merged oracle_verdict.json of `scripts/oracle_precompute.py --todo ... --merge-shards ...` -> prints
           the final status and its key fields; exit 0 only on PASS.

The oracle verdict is runtime.gates.bucket_oracle_verdict (GATES v2.12 §6 bucket_oracle, the run's contract values,
no new bar): identical (prompt, tokens) are one sequence; v2.4 per-sequence non-near-tie off-argmax count <=
seq_off_allowed(n, m = distinct sequences); v2.3 pooled #BAD (gap >= decode_max_gap or unknown) over DISTINCT oracle
rows <= binom_quantile; must-FAIL control (tokens shifted by one) must fail on every distinct sequence; n_compared ==
n_expected (expected = the request's max_tokens, checked against the smoke config, capped by max_seq, fewer only
after a stop id). Two classes of problem besides the oracle:
  serving_defects (FAIL, set health false; the reader returns FAIL whatever else the seal says): a request not whole,
    a request without ids while others have them, id counts != usage counts, usage missing, a short / overlong /
    empty output, a text_check mismatch (prompt ids != encode(prompt text); client text != the server parser's
    output of the judged ids).
  INVALID (prep_invalid_reasons or reader): a JSON / set without ids, no request with ids at all, a lost request, a
    bad recorded max_tokens, a mandatory set not run, a 1-token output (control undecidable), text_check not run or a
    text missing, sources that are not the rule's arms, an oracle miss, a todo that differs from the result, a
    control that does not fail.
Solo-vs-batched and solo-vs-solo divergences are report-only.
`--arms lc3v3` (todo and verdict; default l5v2 = the checks above, unchanged): the LC3 v3 O-vs-Q A/B
(notes/lc3-handover.md (unpublished) "PRE-REGISTERED LC3 v3"): 6 plain smoke JSONs (no --spec) named <run_id>.json with run ids
lc3v3-<o|q>-r<1..3>-<YYYYMMDD-HHMMSS> in the launch order O Q | Q O | O Q (by utc), and (todo) their 6 run.json: same
commit, mode serve, no spec, no --preset, runtime = exactly the arm's keys + the production placement (Q interleave
+ call_len_table; O neither), and todo must run from that commit's staged tree .../src/<commit[:12]>. stall /
stall_ref are mandatory; their 30K-prompt lane (prompt + max_tokens > ORACLE_MAX_TOKENS) is not sent to the oracle
(listed in not_oracle_judged; still defect- and text-checked); any other lane over the cap = INVALID. The result
records its arms; the reader refuses a result of the other arms (INVALID) and attributes failing lanes to O / Q.
`--arms soakmech | soakv3` (todo with `--soak` JSONs of scripts/tpu/serve_soak.py; verdict): L5-4 soak requests
(notes/serve-smoke-handover.md (unpublished) "MECHANISM TEST L5-4 attempt 1", "PRE-REGISTERED L5-4 soak v3"). Judged: every
greedy soak request serve_soak.loop_flag marks (whole, greedy, only sanity reason "one repeated unit", prompt +
max_tokens <= serve_soak.SOAK_ORACLE_MAX_TOKENS), recomputed from each record; soakv3 adds serve_soak.oracle_sample
(ORACLE_SAMPLE_N unflagged greedy requests in a plan-only seeded order) and requires the client's oracle_select to
agree. The soak saved prompt ids only as count + sha: each prompt is rebuilt from the JSON (config -> plan, max_seq,
calibration chars / prompt_tokens) and must match the recorded prompt_sha, and the served tokenizer's ids the
recorded n_prompt_ids / prompt_ids_sha, else INVALID (never judged). Generated ids = the saved token_ids. Same gate,
items, bucket_oracle_verdict (shifted control), serving defects and text_check as l5v2. soakmech: 1 soak JSON + its
run.json; soakv3: 3 JSONs <A>-s1, <A>-s2, <B>-s3 (verdict PASS / PENDING-ORACLE) + 2 run.json of the soak arm, todo
from the launch commit's staged tree; soakv3 also requires each JSON's client_sha256 == this tree's serve_soak.py /
serve_smoke.py. Every soak JSON's metrics.run_json must name its launch's run.json (run_id, commit). A 1-id output of
a SAMPLE lane (an immediate stop; the sample is plan-only) is not judged (soak_selection.not_judged); of a flagged
lane it is INVALID. Loop onset (gating, flagged lanes only): loop_onset(gen) = (s, p), the smallest offset s and then
the smallest token period p with gen[s:] repeating >= 2 times; window = rows [0, s + p] (the first unit and the
re-entry row s + p). Any BAD row (gap >= decode_max_gap or unknown) in the window = FAIL; the re-entry row off-argmax
(non-near-tie), or no token period at all, = INCONCLUSIVE (the oracle cannot tell a model loop from an engine-made
one). soakv3: more than SOAK_V3_FLAG_CAP flagged requests over the 3 runs = INCONCLUSIVE (the rule: not judged).
`--expect-flagged i,j,...` (soakmech; todo and verdict): the flagged lanes must be exactly these (else INVALID).
Soak arm (o | q; "PRE-REGISTERED L5-4 soak v3-Q"): a soak JSON's "arm" field ("q" = written by the wrapper
scripts/tpu/serve_soak_q.py; no field = o = serve_soak.py itself) picks the expected run.json runtime: o =
serve_soak.EXPECTED_RUNTIME, q = SOAK_Q_RUNTIME. All --soak JSONs of one todo share one arm (mixed / unknown =
INVALID, refused at todo); arm q needs client_sha256["serve_soak_q.py"] == SERVE_SOAK_Q_SHA256 (soakv3: the
launch tree's wrapper too), an arm-o JSON naming serve_soak_q.py is refused (ambiguous). The arm is recorded
(sources[].arm, soak_arm); the reader re-checks it; `--soak-arm o|q` (todo and verdict, optional) requires it.
The verdict adds report-only per_sequence rows (off_k / bad_k / mismatches) and the onset table.
Exit codes: todo 0 = written, 1 = written with serving defects (FAIL already), 3 = written but the verdict will be
INVALID, 2 = refused; verdict 0 PASS, 1 FAIL, 3 INVALID / missing, 4 INCONCLUSIVE (soak arms only).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GATE = "l5_oracle"
BATCHED_SETS = ("conc16", "shuf8", "stag8", "conc32", "stall")      # judged on every launch
SOLO_SETS = ("seq", "stall_ref")                                     # solo references: judged on every launch
# set -> serve_smoke config key of its request count (stall: stall_n shorts + the long one)
_N_KEY = {"seq": None, "conc16": "conc", "shuf8": "shuf", "stag8": "stag", "conc32": "over", "stall": "stall_n",
          "stall_ref": None}
DEFAULT_CKPT = "gs://YOUR_BUCKET/models/Ergo-mxfp4/"         # scripts/oracle_precompute.py DEFAULT_CKPT
# oracle cost calibration [E] (2 shards w0 + w6, --job-threads 8): hop 7033 tokens 68-71 min; bko (14 sequences)
# 85 min -> ~100-130 oracle tokens / min on 2 shards
TOK_PER_MIN_2SHARD = (100.0, 130.0)


MANDATORY_SETS = ("seq", "conc16", "shuf8", "stag8", "conc32")      # L5 r1 args run them all: missing = INVALID
# L5-4 soak (notes/serve-smoke-handover.md (unpublished) "MECHANISM TEST L5-4 attempt 1" / "PRE-REGISTERED L5-4 soak v3"):
# soakmech = the flagged greedy loops of ONE soak JSON; soakv3 = flagged + the pre-declared greedy sample of the
# rule's 3 soak JSONs (2 launches). Prompts are rebuilt from serve_soak's deterministic plan (prompt ids were saved
# only as count + sha): a rebuilt prompt whose text sha / id count / id sha differs from the record = INVALID.
SOAK_ARMS = ("soakmech", "soakv3")
SOAK_SOURCES = {"soakmech": 1, "soakv3": 3}         # soak JSONs
SOAK_RUN_JSONS = {"soakmech": 1, "soakv3": 2}       # one run.json per launch
SOAK_LABEL = re.compile(r"(.+)-(s[123])")             # <launch run id>-s<k> (the soak operator file names)
SOAK_V3_OK_VERDICTS = ("PASS", "PENDING-ORACLE")
# soak arm (notes/serve-smoke-handover.md (unpublished) "PRE-REGISTERED L5-4 soak v3-Q"): o = serve_soak.py (JSON without "arm"),
# q = the wrapper serve_soak_q.py (JSON "arm": "q"). q's run.json runtime as cli._preset_runtime writes it (LC3 v3
# arm Q's serving keys without flight_recorder_path + the production placement); the wrapper's sha256 is pinned.
SOAK_ARM_DEFAULT = "o"
SOAK_ARM_NAMES = ("o", "q")
SOAK_Q_RUNTIME = {"compile_census_skip": ["kv_copy"], "prefill_interleave": True,
                  "call_len_table": [["queued", 1, 1], ["free_lane", 4, 2]],
                  "expert_placement": "configs/placement/rs1.json"}
SERVE_SOAK_Q = "serve_soak_q.py"
SERVE_SOAK_Q_SHA256 = "e35338e365f21f571d62dd9065275167742bc5d428605fc9f4e220c526d1d28e"
SOAK_V3_FLAG_CAP = 24       # flagged greedy loops over the 3 v3 runs above which the rule does not run the oracle
#                             (NO-GO, not judged; chosen AFTER attempt 1's 5 of 96 greedy requests, disclosed)
VERDICT_EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 4}           # verdict exit codes; anything else = 3
ARMS_MODES = ("l5v2", "lc3v3") + SOAK_ARMS
# LC3 v3 (notes/lc3-handover.md (unpublished) "PRE-REGISTERED LC3 v3"): arm runtime keys, launch order, run ids
LC3V3_RUNTIME = {"o": {"compile_census_skip": ["kv_copy"], "flight_recorder_path": "flight.jsonl"},
                 "q": {"compile_census_skip": ["kv_copy"], "flight_recorder_path": "flight.jsonl",
                       "prefill_interleave": True, "call_len_table": [["queued", 1, 1], ["free_lane", 4, 2]]}}
# run.json `runtime` = exactly the arm's keys + the production placement `launch` adds (ergo_tpu/cli.py
# PRODUCTION_PLACEMENT; the CLI is not imported here). Any extra override = not the arm (refused).
LC3V3_PLACEMENT = {"expert_placement": "configs/placement/rs1.json"}
LC3V3_ORDER = (("o", 1), ("q", 1), ("q", 2), ("o", 2), ("o", 3), ("q", 3))   # O Q | Q O | O Q
LC3V3_ID = re.compile(r"lc3v3-([oq])-r([123])-(\d{8}-\d{6})")
LC3V3_MANDATORY = ("stall", "stall_ref")
# lc3v3: lanes with prompt + max_tokens above this are not sent to the CPU oracle. naive._attend_engine materializes
# f32 scores [64 heads, T, T] (+ mask / exp / bf16-P copies): T 4096 ~4.3 GB per tensor; the 30K stall prompt would
# be ~230 GB per tensor (infeasible). Only stall / stall_ref lanes may exceed it (else INVALID).
ORACLE_MAX_TOKENS = 4096


def _ran(j: dict, name: str) -> bool:
    """Did serve_smoke run set `name` (its *_complete check present and not SKIP)?"""
    key = {"seq": "seq_complete", "stall_ref": "stall_complete"}.get(name, f"{name}_complete")
    c = (j.get("checks") or {}).get(key)
    return isinstance(c, dict) and c.get("status") != "SKIP"


def _n_expected_requests(j: dict, name: str) -> int | None:
    cfg = j.get("config") or {}
    if name == "seq":
        n = [cfg.get(k) for k in ("conc", "over", "stag", "shuf")]
        return max(int(x) for x in n) if all(isinstance(x, int) for x in n) else None
    if name == "stall_ref":
        return 2
    k = _N_KEY[name]
    v = cfg.get(k)
    if not isinstance(v, int):
        return None
    return v + 1 if name == "stall" else v


def _max_tokens_problem(cfg: dict, name: str, mt) -> str | None:
    """The request's recorded max_tokens against the smoke config (an independent source for n_expected): the
    equality sets and seq ask eq_max_tokens; stall / stall_ref ask eq_max_tokens (long) or <= stall_max_tokens."""
    eq = cfg.get("eq_max_tokens")
    if not isinstance(eq, int) or eq <= 0:
        return f"config eq_max_tokens {eq!r} is not a positive int"
    if not isinstance(mt, int) or isinstance(mt, bool) or mt <= 0:
        return f"max_tokens {mt!r} is not a positive int"
    if name in ("stall", "stall_ref"):
        sm = cfg.get("stall_max_tokens")
        if mt != eq and not (isinstance(sm, int) and mt <= sm):
            return f"max_tokens {mt} is neither eq_max_tokens {eq} nor <= stall_max_tokens {sm!r}"
    elif mt != eq:
        return f"max_tokens {mt} != config eq_max_tokens {eq}"
    return None


def _has_any_ids(sets: dict) -> bool:
    return any(isinstance(r, dict) and isinstance(r.get("token_ids"), list) and
               isinstance(r.get("prompt_token_ids"), list)
               for recs in sets.values() if isinstance(recs, dict) for r in recs.values())


def collect(smokes: list[dict]) -> tuple[list[dict], list[str], list[str], dict]:
    """smokes: [{"label", "spec", "json"}] -> (lanes, prep_invalid_reasons, serving_defects, per-run solo sets).
    A lane = one judged request: run, set, i, spec, prompt ids, generated ids, n_new (its max_tokens), max_seq, whole,
    the client's texts. Two classes of problem (review fix): prep_invalid_reasons = the HARNESS / inputs (a JSON or
    set without ids, a lost or mis-recorded request, a mandatory set missing, an undecidable control; INVALID);
    serving_defects = anomalies in the SERVER's own output (a request without ids while others have them, id counts
    != usage, usage missing, a short / overlong / empty output, a request not whole; FAIL, never re-run away)."""
    from ergo_tpu.runtime import gates as G
    lanes, prep, defects, solos = [], [], [], {}
    for s in smokes:
        lab, j = s["label"], s["json"]
        spec = bool(s["spec"])
        ti = j.get("token_ids")
        if not isinstance(ti, dict) or not isinstance(ti.get("sets"), dict):
            prep.append(f"{lab}: no token_ids in the smoke JSON (run serve_smoke with --token-ids)")
            continue
        sets, max_seq, cfg = ti["sets"], int(ti.get("max_seq") or 32768), (j.get("config") or {})
        if not _has_any_ids(sets):
            prep.append(f"{lab}: no request carries ids (server without return_token_ids?)")
            continue
        solos[lab] = {k: sets.get(k) or {} for k in SOLO_SETS}
        for name in BATCHED_SETS + SOLO_SETS:            # review fix: solo sets judged on every launch
            if not _ran(j, name):
                if name in MANDATORY_SETS:
                    prep.append(f"{lab}/{name}: mandatory set did not run (its *_complete check missing or SKIP)")
                continue
            recs = sets.get(name)
            if not isinstance(recs, dict) or not recs:
                prep.append(f"{lab}/{name}: the set ran but has no saved ids")
                continue
            want = _n_expected_requests(j, name)
            if want is None:
                prep.append(f"{lab}/{name}: request count unknown (config)")
            elif len(recs) != want:
                prep.append(f"{lab}/{name}: {len(recs)} requests saved, {want} expected")
            for i, r in sorted(recs.items(), key=lambda kv: int(kv[0])):
                where = f"{lab}/{name}/{i}"
                mtp = _max_tokens_problem(cfg, name, r.get("max_tokens"))
                if mtp:
                    prep.append(f"{where}: {mtp}")
                    continue
                n_new = int(r["max_tokens"])
                whole = (r.get("status") == 200 and bool(r.get("done")) and not r.get("error")
                         and r.get("finish_reason") in ("stop", "length"))
                if not whole:
                    defects.append(f"{where}: request not whole (status {r.get('status')!r}, done "
                                   f"{r.get('done')!r}, finish {r.get('finish_reason')!r}, error {r.get('error')!r})")
                p, g = r.get("prompt_token_ids"), r.get("token_ids")
                if not isinstance(p, list) or not isinstance(g, list) or not p:
                    if whole:
                        defects.append(f"{where}: missing prompt / generated ids while other requests have them")
                    continue
                p, g = [int(x) for x in p], [int(x) for x in g]
                if whole:
                    ct, pt = r.get("completion_tokens"), r.get("prompt_tokens")
                    if ct is None or pt is None:
                        defects.append(f"{where}: usage counts missing (completion_tokens {ct!r}, "
                                       f"prompt_tokens {pt!r})")
                    if ct is not None and len(g) != int(ct):
                        defects.append(f"{where}: {len(g)} generated ids != usage completion_tokens {ct}")
                    if pt is not None and len(p) != int(pt):
                        defects.append(f"{where}: {len(p)} prompt ids != usage prompt_tokens {pt}")
                    exp = G.expected_tokens(p, g, n_new, max_seq)
                    if not g:
                        defects.append(f"{where}: empty output")
                    elif len(g) < exp:
                        defects.append(f"{where}: short output ({len(g)} ids, {exp} expected, no stop id)")
                    elif len(g) > n_new:
                        defects.append(f"{where}: {len(g)} ids > max_tokens {n_new}")
                    elif len(g) == 1:
                        prep.append(f"{where}: 1-token output: the shifted control cannot be decided (deterministic "
                                    "under greedy: a re-run repeats it)")
                lanes.append({"run": lab, "set": name, "i": int(i), "spec": spec, "prompt": p, "gen": g,
                              "n_new": n_new, "max_seq": max_seq, "whole": whole,
                              "prompt_text": r.get("prompt_text"), "text": r.get("text"),
                              "reasoning": r.get("reasoning")})
    return lanes, prep, defects, solos


def text_check(lanes: list[dict], tok) -> tuple[dict, list[str]]:
    """Ties the judged ids to what the client saw (review fix): the served tokenizer re-encodes each request's prompt
    text (encode(text, allow_special=False), as /v1/completions) to exactly prompt_token_ids, and the server's own
    output parser (OutputParser over the generated ids, thinking_open as the server) yields exactly the text and
    reasoning the client received. -> (report, serving_defects). ok: True = all checked and equal; False = a
    mismatch (each one a serving defect); None = not run (no tokenizer) or a text missing (INVALID at the reader)."""
    if tok is None:
        return {"ok": None, "error": "no served tokenizer (--tokenizer-dir none)"}, []
    from ergo_tpu.serving.parse import OutputParser
    bad, missing, n = [], [], 0
    for ln in lanes:
        where = f"{ln['run']}/{ln['set']}/{ln['i']}"
        if not isinstance(ln.get("prompt_text"), str) or not isinstance(ln.get("text"), str):
            missing.append(where)
            continue
        n += 1
        if [int(t) for t in tok.encode(ln["prompt_text"], allow_special=False)] != ln["prompt"]:
            bad.append(f"{where}: prompt_token_ids are not the served tokenizer's encoding of the prompt text")
        ps = OutputParser(bool(ln["prompt"]) and ln["prompt"][-1] == tok.control_ids["ctrl1"], tok)
        d, f = ps.feed(ln["gen"]), ps.finish()
        content, reasoning = d["content"] + f["content"], d["reasoning"] + f["reasoning"]
        if content != ln["text"] or (isinstance(ln.get("reasoning"), str) and reasoning != ln["reasoning"]):
            bad.append(f"{where}: the text the client received is not the server parser's output of the judged ids")
    ok = False if bad else (None if missing or not n else True)
    rep = {"ok": ok, "n_checked": n, "n_bad": len(bad), "bad": bad[:16], "n_missing_text": len(missing),
           "missing_text": missing[:16]}
    return rep, bad


def _first_div(a: list, b: list) -> int | None:
    """Index of the first differing token (None = identical; min(len) when one is a prefix of the other)."""
    if a == b:
        return None
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _ids(r) -> tuple | None:
    if not isinstance(r, dict) or not isinstance(r.get("prompt_token_ids"), list) or \
            not isinstance(r.get("token_ids"), list):
        return None
    return tuple(r["prompt_token_ids"]), list(r["token_ids"])


def solo_vs_solo(solos: dict) -> list[dict]:
    """Report-only: every pair of runs, per solo request index present in both: same prompt? identical output?
    first differing token (plain vs plain = run-to-run determinism; plain vs spec = the b1 paths)."""
    out = []
    for la, lb in itertools.combinations(sorted(solos), 2):
        for name in SOLO_SETS:
            A, B = solos[la].get(name) or {}, solos[lb].get(name) or {}
            rows, n_eq, n = [], 0, 0
            for i in sorted(set(A) & set(B), key=int):
                a, b = _ids(A[i]), _ids(B[i])
                if a is None or b is None:
                    rows.append({"i": int(i), "ids": "missing"})
                    continue
                if a[0] != b[0]:
                    rows.append({"i": int(i), "prompt_differs": True})
                    continue
                n += 1
                d = _first_div(a[1], b[1])
                n_eq += d is None
                if d is not None:
                    rows.append({"i": int(i), "first_div_token": d, "len": [len(a[1]), len(b[1])]})
            if A or B:
                out.append({"a": la, "b": lb, "set": name, "n": n, "n_equal": n_eq, "divergent": rows})
    return out


def solo_vs_batched(lanes: list[dict], solos: dict) -> list[dict]:
    """Report-only: per run and batched set, how many outputs equal the run's own solo reference (seq[i]; stall:
    stall_ref 0 for the shorts, 1 for the long prompt, matched by prompt ids) and the first differing token."""
    out = {}
    for ln in lanes:
        if ln["set"] in SOLO_SETS:
            continue
        sol = solos.get(ln["run"]) or {}
        if ln["set"] == "stall":
            refs = [_ids(r) for r in (sol.get("stall_ref") or {}).values()]
            ref = next((r for r in refs if r is not None and list(r[0]) == ln["prompt"]), None)
        else:
            ref = _ids((sol.get("seq") or {}).get(str(ln["i"])))
            ref = ref if ref is not None and list(ref[0]) == ln["prompt"] else None
        row = out.setdefault((ln["run"], ln["set"]), {"run": ln["run"], "set": ln["set"], "n": 0, "n_equal": 0,
                                                      "no_reference": 0, "divergent": []})
        row["n"] += 1
        if ref is None:
            row["no_reference"] += 1
            continue
        d = _first_div(ln["gen"], ref[1])
        if d is None:
            row["n_equal"] += 1
        else:
            row["divergent"].append({"i": ln["i"], "first_div_token": d})
    return list(out.values())


def oracle_cost(todo: dict) -> dict:
    """Distinct oracle sequences (prompt + gen[:-1], as oracle_precompute.todo_sequences) and their tokens, with the
    [E] 2-shard time range of the hop / bko calibration."""
    seqs = {tuple(it["prompt"]) + tuple(it["gen"][:-1]) for it in todo["items"]}
    tok = sum(len(s) for s in seqs)
    lo, hi = TOK_PER_MIN_2SHARD
    return {"n_items": len(todo["items"]), "n_oracle_sequences": len(seqs), "oracle_tokens": tok,
            "est_min_2_shards": [round(tok / hi), round(tok / lo)], "f32_logits_gb_approx": round(tok / 1024, 1),
            "label": "[E] from hop 7033 tok / ~70 min and bko 85 min on 2 shards (w0 + w6); ~1 MiB f32 per token"}


def _split_oracle_cap(lanes: list[dict], prep: list[str]) -> tuple[list[dict], list[dict]]:
    """lc3v3: (lanes for the oracle, lanes not sent to it). Over ORACLE_MAX_TOKENS: a stall / stall_ref lane is
    listed (not_oracle_judged); any other lane is also held back and makes the todo INVALID (prep)."""
    judged, held = [], []
    for ln in lanes:
        n = len(ln["prompt"]) + int(ln["n_new"])
        if n <= ORACLE_MAX_TOKENS:
            judged.append(ln)
            continue
        held.append(ln)
        if ln["set"] not in ("stall", "stall_ref"):
            prep.append(f"{ln['run']}/{ln['set']}/{ln['i']}: prompt + max_tokens {n} > ORACLE_MAX_TOKENS "
                        f"{ORACLE_MAX_TOKENS} outside stall / stall_ref (the oracle cannot judge it)")
    return judged, held


def build(smokes: list[dict], header: dict, run_id: str, tokenizer=None, arms: str = "l5v2") -> tuple[dict, dict]:
    """-> (oracle_todo, gate result to seal). Pure: header = the DeferOracle header fields (make_header); tokenizer =
    the served tokenizer for text_check (None: text_check ok None, which the verdict reader makes INVALID).
    arms "lc3v3": stall / stall_ref mandatory, lanes over ORACLE_MAX_TOKENS held back (_split_oracle_cap)."""
    from ergo_tpu.runtime import gates as G
    if arms not in ARMS_MODES:
        raise ValueError(f"arms {arms!r} not in {ARMS_MODES}")
    all_lanes, prep, defects, solos = collect(smokes)
    held = []
    if arms == "lc3v3":
        for s in smokes:
            for name in LC3V3_MANDATORY:
                if isinstance(s["json"].get("token_ids"), dict) and not _ran(s["json"], name):
                    prep.append(f"{s['label']}/{name}: mandatory set (lc3v3) did not run")
        lanes, held = _split_oracle_cap(all_lanes, prep)
    else:
        lanes = all_lanes
    tcheck, tbad = text_check(all_lanes, tokenizer)          # held-back lanes are text-checked too
    defects = defects + tbad
    if not lanes:
        prep.append("no judged request")
    exp = [G.expected_tokens(ln["prompt"], ln["gen"], ln["n_new"], ln["max_seq"]) for ln in lanes]
    todo = dict(header, version=1, run_id=run_id,
                items=[{"gate": GATE, "kind": "greedy_check", "prompt": ln["prompt"], "gen": ln["gen"]}
                       for ln in lanes])
    res = {"run_id": run_id, "n_new": max((ln["n_new"] for ln in lanes), default=0),
           "lanes": [{k: ln[k] for k in ("run", "set", "i", "spec", "whole")} for ln in lanes],
           "lane_prompt_lens": [len(ln["prompt"]) for ln in lanes], "tokens": [ln["gen"] for ln in lanes],
           "expected_tokens": exp,
           "health": bool(lanes) and all(ln["whole"] for ln in all_lanes) and not defects,
           "bars_overridden": [], "prep_invalid_reasons": prep, "serving_defects": defects, "text_check": tcheck,
           "l5_oracle_sha256": _self_sha(),
           "sources": [{k: s.get(k) for k in ("label", "path", "sha256", "spec", "verdict")} for s in smokes],
           "judged_sets": {"every launch": list(BATCHED_SETS + SOLO_SETS), "mandatory": list(MANDATORY_SETS)},
           "arms": arms, "launch_commit": header.get("launch_commit"),
           "not_oracle_judged": [{"run": ln["run"], "set": ln["set"], "i": ln["i"], "prompt_len": len(ln["prompt"]),
                                  "n_gen": len(ln["gen"]), "whole": ln["whole"]} for ln in held],
           "solo_vs_batched": solo_vs_batched(all_lanes, solos), "solo_vs_solo": solo_vs_solo(solos),
           "report_only": ["solo_vs_batched", "solo_vs_solo"],
           "oracle_rule": "bucket_oracle_verdict (GATES v2.12 §6 bucket_oracle) over every judged serving request",
           "status": "INVALID", "ok": None, "invalid_reasons": ["deferred: oracle_precompute --todo / --merge-shards"]}
    res["oracle_cost"] = oracle_cost(todo)
    return todo, res


# ------------------------------------------------------------------------------------------------ L5-4 soak arms
def _soak_mod():
    """scripts/tpu/serve_soak.py (stdlib sibling): the plan, prompt builder, loop_flag and oracle sample."""
    d = str(Path(__file__).resolve().parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    import serve_soak
    return serve_soak


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _json_arm(j):
    """The soak arm a serve_soak JSON records: its "arm" field; o when the field is absent (serve_soak.py itself)."""
    return j.get("arm", SOAK_ARM_DEFAULT) if isinstance(j, dict) else SOAK_ARM_DEFAULT


def _source_arm(s: dict):
    """A soak source's arm: from its JSON when loaded (todo), else the recorded sources[].arm (reader; a result
    written before the arm field existed has none = o)."""
    j = s.get("json")
    return _json_arm(j) if isinstance(j, dict) else s.get("arm", SOAK_ARM_DEFAULT)


def soak_arm_of(sources: list[dict]) -> tuple[str | None, list[str]]:
    """(the one soak arm of these sources, problems). An arm not in SOAK_ARM_NAMES or mixed arms = a problem
    (INVALID: one todo judges one arm); then the arm is None. No source: the default arm o."""
    got = [(str(s.get("label")), _source_arm(s)) for s in sources]
    bad = [f"soak {lab!r}: arm {a!r} is not one of {SOAK_ARM_NAMES}" for lab, a in got if a not in SOAK_ARM_NAMES]
    if len({repr(a) for _, a in got}) > 1:
        bad.append(f"mixed soak arms {dict(got)!r}: all soak JSONs of one todo must share one arm")
    if bad:
        return None, bad
    return (got[0][1] if got else SOAK_ARM_DEFAULT), []


def soak_arm_runtime(arm: str) -> dict:
    """The run.json runtime the soak arm must have: o = serve_soak.EXPECTED_RUNTIME, q = SOAK_Q_RUNTIME."""
    return _soak_mod().EXPECTED_RUNTIME if arm == SOAK_ARM_DEFAULT else SOAK_Q_RUNTIME


def _tree_sha(name: str) -> str | None:
    try:
        return hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
    except OSError:
        return None


def soak_collect(soaks: list[dict], arms: str, tok) -> tuple[list[dict], list[str], list[str], dict]:
    """soaks: [{"label", "json"}] -> (lanes, prep_invalid_reasons, serving_defects, selection per label).
    Selected = serve_soak.loop_flag requests (recomputed from each record), plus for soakv3 serve_soak.oracle_sample
    (the plan-only greedy sample); a v3 client's own oracle_select must agree. Each selected prompt is rebuilt from
    the JSON (config -> plan, metrics.max_seq, calibration chars / prompt_tokens -> chars per token) and must give
    the recorded prompt_sha; the served tokenizer's ids must give the recorded n_prompt_ids and prompt_ids_sha. Any
    mismatch = INVALID and the request is NOT judged. Generated ids = the saved token_ids. Serving defects as in
    collect (not whole, ids missing, ids != usage, short / overlong / empty)."""
    import types

    from ergo_tpu.runtime import gates as G
    SK = _soak_mod()
    lanes, prep, defects, selection = [], [], [], {}
    for s in soaks:
        lab, j = s["label"], s["json"]
        cfg, met = j.get("config") or {}, j.get("metrics") or {}
        try:
            plan = SK.build_plan(types.SimpleNamespace(**cfg))
        except (TypeError, ValueError, AttributeError, KeyError) as e:
            prep.append(f"{lab}: the soak plan cannot be rebuilt from config: {e!r}")
            continue
        cal = ((j.get("checks") or {}).get("calibrate") or {}).get("detail") or {}
        chars, cpt_pt, max_seq = cal.get("chars"), cal.get("prompt_tokens"), met.get("max_seq")
        if not (_is_int(chars) and chars > 0 and _is_int(cpt_pt) and cpt_pt > 0 and _is_int(max_seq) and max_seq > 0):
            prep.append(f"{lab}: calibration chars {chars!r} / prompt_tokens {cpt_pt!r} / max_seq {max_seq!r} missing")
            continue
        cpt = SK.calibrated_cpt(chars, cpt_pt)
        if met.get("chars_per_token") != round(cpt, 3):
            prep.append(f"{lab}: metrics chars_per_token {met.get('chars_per_token')!r} != calibration {cpt:.3f}")
        byi = {p["i"]: p for p in plan if p["kind"] == "soak"}
        recs: dict = {}
        for r in j.get("requests") or []:
            if isinstance(r, dict) and r.get("kind") == "soak":
                if r.get("i") in recs:
                    prep.append(f"{lab}/soak/{r.get('i')}: recorded twice")
                recs[r.get("i")] = r
        if set(recs) != set(byi):
            prep.append(f"{lab}: soak requests {len(recs)} recorded != plan {len(byi)} (lost or foreign records)")
        flagged = sorted(i for i, r in recs.items() if SK.loop_flag(r))
        sample = SK.oracle_sample(plan, flagged) if arms == "soakv3" else []
        client = j.get("oracle_select")
        if client is not None and sorted(client.get("flagged") or []) != flagged:
            prep.append(f"{lab}: the client's oracle_select.flagged {client.get('flagged')!r} != recomputed {flagged}")
        if arms == "soakv3" and (client is None or list(client.get("sample") or []) != sample):
            prep.append(f"{lab}: the client's oracle_select.sample "
                        f"{None if client is None else client.get('sample')!r} != the plan's {sample} (v3 client?)")
        selection[lab] = {"flagged": flagged, "sample": sample, "not_judged": []}
        for i in sorted(set(flagged) | set(sample)):
            where, r, p = f"{lab}/soak/{i}", recs.get(i), byi.get(i)
            if r is None or p is None:
                prep.append(f"{where}: selected request missing from the JSON / plan")
                continue
            if (r.get("target_len"), r.get("max_tokens"), r.get("sampled")) != (p["target_len"], p["max_tokens"],
                                                                                 p["sampled"]) or p["sampled"]:
                prep.append(f"{where}: record (target_len, max_tokens, sampled) != the plan's greedy item")
                continue
            text = SK.plan_prompt(p, max_seq, cpt)
            if SK.text_sha(text) != r.get("prompt_sha"):
                prep.append(f"{where}: rebuilt prompt text sha != recorded prompt_sha (never judged)")
                continue
            if tok is None:
                prep.append(f"{where}: no served tokenizer: the prompt ids cannot be rebuilt (never judged)")
                continue
            ids = [int(t) for t in tok.encode(text, allow_special=False)]
            if len(ids) != r.get("n_prompt_ids") or SK.ids_sha(ids) != r.get("prompt_ids_sha"):
                prep.append(f"{where}: served-tokenizer prompt ids ({len(ids)}, {SK.ids_sha(ids)}) != recorded "
                            f"({r.get('n_prompt_ids')!r}, {r.get('prompt_ids_sha')!r}) (never judged)")
                continue
            n_new = r["max_tokens"]
            if not _is_int(n_new) or n_new <= 0:
                prep.append(f"{where}: max_tokens {n_new!r} is not a positive int")
                continue
            whole = (r.get("status") == 200 and bool(r.get("done")) and not r.get("error")
                     and r.get("finish_reason") in ("stop", "length"))
            if not whole:
                defects.append(f"{where}: request not whole (status {r.get('status')!r}, done {r.get('done')!r}, "
                               f"finish {r.get('finish_reason')!r}, error {r.get('error')!r})")
            g = r.get("token_ids")
            if not isinstance(g, list):
                if whole:
                    defects.append(f"{where}: generated ids missing")
                continue
            g = [int(x) for x in g]
            if whole:
                ct, pt = r.get("completion_tokens"), r.get("prompt_tokens")
                if ct is None or pt is None:
                    defects.append(f"{where}: usage counts missing (completion_tokens {ct!r}, prompt_tokens {pt!r})")
                if ct is not None and len(g) != int(ct):
                    defects.append(f"{where}: {len(g)} generated ids != usage completion_tokens {ct}")
                if pt is not None and len(ids) != int(pt):
                    defects.append(f"{where}: {len(ids)} prompt ids != usage prompt_tokens {pt}")
                exp = G.expected_tokens(ids, g, n_new, max_seq)
                if not g:
                    defects.append(f"{where}: empty output")
                elif len(g) < exp:
                    defects.append(f"{where}: short output ({len(g)} ids, {exp} expected, no stop id)")
                elif len(g) > n_new:
                    defects.append(f"{where}: {len(g)} ids > max_tokens {n_new}")
                elif len(g) == 1:
                    if i not in flagged:        # plan-only sample lane that stopped at once: listed, not judged
                        selection[lab]["not_judged"].append(int(i))
                        continue
                    prep.append(f"{where}: 1-token output: the shifted control cannot be decided (deterministic)")
            if len(ids) + n_new > SK.SOAK_ORACLE_MAX_TOKENS:
                prep.append(f"{where}: prompt + max_tokens {len(ids) + n_new} > SOAK_ORACLE_MAX_TOKENS "
                            f"{SK.SOAK_ORACLE_MAX_TOKENS} (the oracle cannot judge it)")
                continue
            lanes.append({"run": lab, "set": "soak", "i": int(i), "spec": False,
                          "role": "flagged" if i in flagged else "sample", "prompt": ids, "gen": g, "n_new": n_new,
                          "max_seq": max_seq, "whole": whole, "prompt_text": text, "text": r.get("text"),
                          "reasoning": None})
    return lanes, prep, defects, selection


def build_soak(soaks: list[dict], header: dict, run_id: str, tokenizer=None, arms: str = "soakmech",
               expect_flagged: list[int] | None = None) -> tuple[dict, dict]:
    """-> (oracle_todo, gate result) for the soak arms: the same gate l5_oracle, item format, verdict
    (bucket_oracle_verdict, shifted control) and text_check as build(). expect_flagged (soakmech): the pre-registered
    flagged lanes; a different recomputed selection = INVALID."""
    from ergo_tpu.runtime import gates as G
    if arms not in SOAK_ARMS:
        raise ValueError(f"arms {arms!r} not in {SOAK_ARMS}")
    lanes, prep, defects, selection = soak_collect(soaks, arms, tokenizer)
    soak_arm, arm_bad = soak_arm_of(soaks)
    prep += arm_bad
    if expect_flagged is not None:
        exp_f = sorted(int(x) for x in expect_flagged)
        got_f = [i for v in selection.values() for i in v["flagged"]]
        if arms != "soakmech" or len(selection) != 1 or got_f != exp_f:
            prep.append(f"flagged lanes {got_f} != the pre-registered --expect-flagged {exp_f} ({arms})")
    n_flagged = sum(len(v["flagged"]) for v in selection.values())
    tcheck, tbad = text_check(lanes, tokenizer)
    defects = defects + tbad
    if not lanes:
        prep.append("no judged request")
    exp = [G.expected_tokens(ln["prompt"], ln["gen"], ln["n_new"], ln["max_seq"]) for ln in lanes]
    todo = dict(header, version=1, run_id=run_id,
                items=[{"gate": GATE, "kind": "greedy_check", "prompt": ln["prompt"], "gen": ln["gen"]}
                       for ln in lanes])
    res = {"run_id": run_id, "n_new": max((ln["n_new"] for ln in lanes), default=0),
           "lanes": [{k: ln[k] for k in ("run", "set", "i", "spec", "whole", "role")} for ln in lanes],
           "lane_prompt_lens": [len(ln["prompt"]) for ln in lanes], "tokens": [ln["gen"] for ln in lanes],
           "expected_tokens": exp, "health": bool(lanes) and all(ln["whole"] for ln in lanes) and not defects,
           "bars_overridden": [], "prep_invalid_reasons": prep, "serving_defects": defects, "text_check": tcheck,
           "l5_oracle_sha256": _self_sha(),
           "sources": [dict({k: s.get(k) for k in ("label", "path", "sha256", "spec", "verdict", "run_id")},
                             arm=_source_arm(s)) for s in soaks],
           "judged_sets": {"soak": "flagged greedy loops" + (" + pre-declared greedy sample" if arms == "soakv3"
                                                              else "")},
           "soak_selection": selection, "arms": arms, "soak_arm": soak_arm,
           "launch_commit": header.get("launch_commit"),
           "expect_flagged": None if expect_flagged is None else sorted(int(x) for x in expect_flagged),
           "n_flagged_total": n_flagged, "flag_cap": SOAK_V3_FLAG_CAP if arms == "soakv3" else None,
           "over_flag_cap": arms == "soakv3" and n_flagged > SOAK_V3_FLAG_CAP,
           "not_oracle_judged": [], "solo_vs_batched": [], "solo_vs_solo": [], "report_only": [],
           "oracle_rule": "bucket_oracle_verdict (GATES v2.12 §6 bucket_oracle) over the selected soak requests",
           "status": "INVALID", "ok": None, "invalid_reasons": ["deferred: oracle_precompute --todo / --merge-shards"]}
    res["oracle_cost"] = oracle_cost(todo)
    return todo, res


def load_soaks(paths: list[str]) -> list[dict]:
    out, seen = [], set()
    for p in paths or []:
        raw = Path(p).read_bytes()
        lab = Path(p).stem
        if lab in seen:
            raise ValueError(f"two soak JSONs with the label {lab!r}")
        seen.add(lab)
        j = json.loads(raw.decode("utf-8"))
        out.append({"label": lab, "path": str(p), "sha256": hashlib.sha256(raw).hexdigest(), "spec": False,
                    "verdict": j.get("verdict"), "run_id": j.get("run_id"), "arm": _json_arm(j), "json": j})
    return out


def soak_problems(arms: str, sources: list[dict], runs: list[dict] | None = None) -> list[str]:
    """Soak arms: soakmech = exactly 1 soak JSON; soakv3 = exactly 3, named <A>-s1, <A>-s2, <B>-s3 (A != B: two
    launches), each verdict PASS or PENDING-ORACLE. Distinct sha256, no --spec, each label <its JSON run_id>-s<k>.
    One soak arm over all sources (soak_arm_of: o / q, never mixed). (todo, runs given) one run.json per launch whose
    run_ids are the label prefixes, one commit, and the soak arm (mode serve, spec off, no preset, runtime ==
    soak_arm_runtime(arm): o serve_soak.EXPECTED_RUNTIME, q SOAK_Q_RUNTIME, control {}); arm q: each JSON's
    client_sha256 names the pinned wrapper SERVE_SOAK_Q_SHA256; arm o: none names the wrapper."""
    bad = []
    want = SOAK_SOURCES[arms]
    if len(sources) != want or any(s.get("spec") for s in sources):
        bad.append(f"{len(sources)} soak JSONs ({sum(bool(s.get('spec')) for s in sources)} --spec), {arms} needs "
                   f"{want} plain")
    shas = [s.get("sha256") for s in sources]
    if len(set(shas)) != len(shas) or any(not isinstance(x, str) or len(x) != 64 for x in shas):
        bad.append("soak JSONs without distinct sha256 (the same file passed twice?)")
    parsed = {}
    for s in sources:
        m = SOAK_LABEL.fullmatch(str(s.get("label", "")))
        if m is None or (s.get("run_id") is not None and s.get("run_id") != m[1]):
            bad.append(f"soak {s.get('label')!r} is not named <its run_id {s.get('run_id')!r}>-s<1-3>")
        else:
            parsed[s["label"]] = (m[1], m[2])
    arm, arm_bad = soak_arm_of(sources)
    bad += arm_bad
    if bad:
        return bad
    if arms == "soakv3":
        by = {k: rid for rid, k in parsed.values()}
        if sorted(by) != ["s1", "s2", "s3"] or by["s1"] != by["s2"] or by["s1"] == by["s3"]:
            bad.append(f"soak labels {sorted(parsed)} are not <A>-s1, <A>-s2, <B>-s3 with A != B")
        for s in sources:
            if s.get("verdict") not in SOAK_V3_OK_VERDICTS:
                bad.append(f"soak {s.get('label')!r} verdict {s.get('verdict')!r}: only {SOAK_V3_OK_VERDICTS} runs "
                           "go to the oracle (a FAIL / INVALID run is decided without it)")
    if runs is None or bad:
        return bad
    if len(runs) != SOAK_RUN_JSONS[arms]:
        return bad + [f"{len(runs)} --run-json given, {arms} needs {SOAK_RUN_JSONS[arms]} (one per launch)"]
    ids = sorted(str(r.get("run_id")) for r in runs)
    if ids != sorted({rid for rid, _ in parsed.values()}):
        return bad + [f"run.json run_ids {ids} are not the soak launches {sorted({r for r, _ in parsed.values()})}"]
    commits = {r.get("commit") for r in runs}
    if len(commits) != 1 or not all(isinstance(c, str) and c for c in commits):
        bad.append(f"run.json commits {sorted(map(str, commits))!r}: one launch commit needed")
    SK = _soak_mod()
    want_rt = soak_arm_runtime(arm)
    for r in runs:
        rid = r.get("run_id")
        if r.get("mode") != "serve" or (r.get("spec") or {}).get("enabled") or r.get("runtime_preset") \
                or (r.get("runtime") or {}) != want_rt or (r.get("control") or {}) != {}:
            bad.append(f"{rid}: not the soak arm (mode serve, spec off, no preset, runtime {want_rt!r}, control {{}})")
    commit_of = {str(r.get("run_id")): r.get("commit") for r in runs}
    pins = SK.client_sha256() if arms == "soakv3" else None
    if pins is not None and arm == "q":             # v3-Q: the launch tree's wrapper too
        pins = dict(pins, **{SERVE_SOAK_Q: _tree_sha(SERVE_SOAK_Q)})
    for s in sources:
        j = s.get("json")
        if not isinstance(j, dict):
            continue
        rid = parsed[s["label"]][0]
        rj = (j.get("metrics") or {}).get("run_json") or {}
        if rj.get("run_id") != rid or rj.get("commit") != commit_of.get(rid):
            bad.append(f"soak {s['label']!r}: metrics.run_json (run_id {rj.get('run_id')!r}, commit "
                       f"{rj.get('commit')!r}) != its launch's run.json ({rid!r}, {commit_of.get(rid)!r})")
        cs = j.get("client_sha256")
        q_sha = cs.get(SERVE_SOAK_Q) if isinstance(cs, dict) else None
        if arm == "q" and q_sha != SERVE_SOAK_Q_SHA256:
            bad.append(f"soak {s['label']!r}: arm q needs client_sha256[{SERVE_SOAK_Q!r}] == the pinned wrapper "
                       f"{SERVE_SOAK_Q_SHA256} (got {q_sha!r})")
        if arm == SOAK_ARM_DEFAULT and isinstance(cs, dict) and SERVE_SOAK_Q in cs:
            bad.append(f"soak {s['label']!r}: client_sha256 names {SERVE_SOAK_Q} but the JSON is not arm q "
                       "(ambiguous arm)")
        if pins is not None and j.get("client_sha256") != pins:
            bad.append(f"soak {s['label']!r}: client_sha256 {j.get('client_sha256')!r} != this tree's v3 client "
                       f"{pins!r} (the todo runs from the launch tree)")
    return bad


def soak_selection_problems(r: dict) -> list[str]:
    """Reader (soak arms): the judged lanes are exactly the recorded selection (flagged + sample per source)."""
    sel = r.get("soak_selection")
    if not isinstance(sel, dict):
        return ["result has no soak_selection (soak arms)"]
    bad = []
    for lab, v in sel.items():
        nj = set(v.get("not_judged") or [])
        if not nj <= set(v.get("sample") or []) - set(v.get("flagged") or []):
            bad.append(f"{lab}: not_judged {sorted(nj)} are not all unflagged sample lanes")
    want = sorted((lab, int(i)) for lab, v in sel.items()
                  for i in (set(v.get("flagged", [])) | set(v.get("sample", []))) - set(v.get("not_judged") or []))
    got = sorted((ln.get("run"), ln.get("i")) for ln in r.get("lanes") or [])
    roles_ok = all(ln.get("role") == ("flagged" if ln.get("i") in (sel.get(ln.get("run")) or {}).get("flagged", [])
                                      else "sample") for ln in r.get("lanes") or [])
    if want != got or not roles_ok:
        bad.append(f"judged lanes {got[:10]} != soak_selection {want[:10]} (or a lane role is wrong)")
    return bad


def loop_onset(gen: list[int]) -> tuple[int, int] | None:
    """(s, p): the smallest offset s, then the smallest period p, with gen[s:] repeating at least twice
    (2 p <= len(gen) - s and gen[s + p:] == gen[s:len(gen) - p]); None if there is none. The loop's first unit is
    rows [s, s + p) and s + p is the re-entry row (the token that starts repeating)."""
    g = [int(x) for x in gen]
    n = len(g)
    for st in range(n):
        for p in range(1, (n - st) // 2 + 1):
            if g[st + p:] == g[st:n - p]:
                return st, p
    return None


def soak_onset(r: dict) -> dict:
    """Gating onset check of every distinct sequence holding a flagged lane (soak arms): window = rows [0, s + p] of
    loop_onset; BAD rows (bad_k) in the window = fail; the re-entry row s + p in off_k (off-argmax, non-near-tie) or
    no token period = inconclusive; an oracle entry without its row lists = unknown (INVALID)."""
    lanes, lseq, orc, toks = (r.get("lanes") or [], r.get("lane_sequence") or [], r.get("oracle") or [],
                              r.get("tokens") or [])
    rows, fail, inconc, unknown = [], [], [], []
    for q in sorted({q for ln, q in zip(lanes, lseq) if ln.get("role") == "flagged"}):
        li = next(x for x, q2 in enumerate(lseq) if q2 == q)
        names = [f"{ln.get('run')}/soak/{ln.get('i')}" for ln, q2 in zip(lanes, lseq) if q2 == q]
        o = orc[q] if q < len(orc) else {}
        off, bk = o.get("off_k"), o.get("bad_k")
        if li >= len(toks) or o.get("ok") is None or not isinstance(off, list) or not isinstance(bk, list):
            unknown.append(f"sequence {q} ({names}): no oracle row lists / tokens for the onset check")
            continue
        on = loop_onset(toks[li])
        if on is None:
            rows.append({"sequence": q, "lanes": names, "onset": None, "entry": None, "verdict": "INCONCLUSIVE"})
            inconc.append(f"sequence {q} ({names}): no token period (the loop entry cannot be located)")
            continue
        st, p = on
        end = st + p
        bad_w = sorted(int(k) for k in bk if int(k) <= end)
        off_w = sorted(int(k) for k in off if int(k) <= end)
        entry = "bad" if end in bad_w else ("off" if end in off_w else "agree_or_near_tie")
        v = "FAIL" if bad_w else ("INCONCLUSIVE" if entry == "off" else "PASS")
        rows.append({"sequence": q, "lanes": names, "onset": {"s": st, "p": p}, "window_rows": [0, end],
                     "entry_row": end, "entry": entry, "off_in_window": off_w, "bad_in_window": bad_w,
                     "entry_gap": next((m.get("gap") for m in o.get("mismatches") or [] if m.get("k") == end), None),
                     "verdict": v})
        if bad_w:
            fail.append(f"sequence {q} ({names}): BAD rows {bad_w} in the onset window [0, {end}]")
        elif entry == "off":
            inconc.append(f"sequence {q} ({names}): re-entry row {end} off-argmax (non-near-tie)")
    return {"rows": rows, "fail": fail, "inconclusive": inconc, "unknown": unknown}


def make_header(run_jsons: list[dict], ckpt: str, tokenizer_dir: str | None, oracle_cache: str | None) -> dict:
    """The DeferOracle header for the serve runs (one oracle for every launch: their mxfp8_act and route rounding must
    agree): vocab from the checkpoint config, special ids as the worker builds them (tokenizer sampler mask, else the
    default ids), oracle key params of the checkpoint (index sha + oracle code sha of THIS tree), contract sha of THIS
    tree's docs/GATES.md (run todo, shards and merge from the same staged tree)."""
    import numpy as np

    from ergo_tpu.loader.source import open_byte_source
    from ergo_tpu.reference import cache as C
    from ergo_tpu.reference.naive import default_special_ids
    from ergo_tpu.runtime import gates as G
    from ergo_tpu.runtime.worker import runtime_config
    if not run_jsons:
        raise ValueError("at least one serve run.json is needed (--run-json)")
    rts = [runtime_config(r) for r in run_jsons]
    mx = {bool(rt.mxfp8_act) for rt in rts}
    rr = {bool(rt.round_route_weights_bf16) for rt in rts}
    if len(mx) != 1 or len(rr) != 1:
        raise ValueError(f"the serve runs disagree on mxfp8_act {sorted(mx)} / round_route_weights_bf16 {sorted(rr)}: "
                         "one oracle cannot judge both")
    mxfp8, rround = mx.pop(), rr.pop()
    bs = open_byte_source(ckpt)
    cfg = json.loads(bytes(bs.read("config.json", 0, bs.size("config.json"))).decode("utf-8"))
    vocab = int(cfg["vocab_size"])
    tdir = tokenizer_dir if tokenizer_dir is not None else ((run_jsons[0].get("model") or {}).get("tokenizer_dir"))
    mask = None
    if tdir and tdir != "none":
        from ergo_tpu.runtime.engine import special_mask_from_tokenizer
        from ergo_tpu.runtime.worker import load_tokenizer
        mask = special_mask_from_tokenizer(load_tokenizer(tdir), vocab)
    special = [int(i) for i in np.flatnonzero(mask)] if mask is not None else list(default_special_ids(vocab))
    layout = G.ORACLE_SHARED_LAYOUT
    kp = C.key_params(source=bs, mode="engine", mxfp8_act=mxfp8, shared_layout=layout, round_route_bf16=rround)
    return {"contract_sha": G.contract_info(None)["sha"],
            "gate_spec": {"oracle_cache": oracle_cache} if oracle_cache else {},
            "vocab_size": vocab, "special_ids": special, "mxfp8_act": mxfp8, "round_route_weights_bf16": rround,
            "shared_layout": layout, "key_params": kp,
            "serve_runs": [r.get("run_id") for r in run_jsons]}


def _self_sha() -> str:
    """sha256 of this file: pinned in the todo / result (the judged scope lives here, not in docs/GATES.md)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def load_smokes(plain: list[str], spec: list[str]) -> list[dict]:
    out, seen = [], set()
    for paths, is_spec in ((plain, False), (spec, True)):
        for p in paths or []:
            raw = Path(p).read_bytes()
            lab = Path(p).stem
            if lab in seen:
                raise ValueError(f"two smoke JSONs with the label {lab!r}")
            seen.add(lab)
            j = json.loads(raw.decode("utf-8"))
            out.append({"label": lab, "path": str(p), "sha256": hashlib.sha256(raw).hexdigest(), "spec": is_spec,
                        "verdict": j.get("verdict"), "json": j})
    return out


# the pre-registered arms of the L5 v2 rule: launch A (plain) r1 + r2, launch B (spec) r1
ARMS = {"plain_smokes": 2, "spec_smokes": 1, "run_jsons": 2}


def arms_problems(sources: list[dict], runs: list[dict] | None = None) -> list[str]:
    """The inputs must be the rule's arms (review fix): exactly 2 plain + 1 --spec smoke JSONs with distinct sha256,
    and (todo only, runs given) exactly 2 run.json, distinct run_ids, exactly one with spec.enabled; every plain smoke
    named <run_id of the spec-off launch>-*, the spec smoke <run_id of the spec-on launch>-* (the operator commands'
    file names: l5a2-$U-r1.json etc.)."""
    bad = []
    n_plain = sum(1 for s in sources if not s.get("spec"))
    n_spec = sum(1 for s in sources if s.get("spec"))
    if (n_plain, n_spec) != (ARMS["plain_smokes"], ARMS["spec_smokes"]):
        bad.append(f"{n_plain} plain + {n_spec} --spec smoke JSONs, the rule needs "
                   f"{ARMS['plain_smokes']} + {ARMS['spec_smokes']}")
    shas = [s.get("sha256") for s in sources]
    if len(set(shas)) != len(shas) or any(not isinstance(x, str) or len(x) != 64 for x in shas):
        bad.append("smoke JSONs without distinct sha256 (the same file passed twice?)")
    if runs is None:
        return bad
    if len(runs) != ARMS["run_jsons"]:
        bad.append(f"{len(runs)} --run-json given, the rule needs {ARMS['run_jsons']} (one per launch)")
        return bad
    ids = [r.get("run_id") for r in runs]
    if len(set(ids)) != len(ids) or not all(isinstance(x, str) and x for x in ids):
        bad.append(f"run.json run_ids {ids!r} are not distinct non-empty strings")
        return bad
    on = [r["run_id"] for r in runs if (r.get("spec") or {}).get("enabled")]
    off = [r["run_id"] for r in runs if not (r.get("spec") or {}).get("enabled")]
    if len(on) != 1 or len(off) != 1:
        bad.append(f"spec.enabled launches {on!r}, spec-off launches {off!r}: the rule needs one of each")
        return bad
    for s in sources:
        rid = on[0] if s.get("spec") else off[0]
        if not str(s.get("label", "")).startswith(f"{rid}-"):
            bad.append(f"smoke {s.get('label')!r} ({'--spec' if s.get('spec') else 'plain'}) is not named "
                       f"{rid}-* (its launch's run.json)")
    return bad


def lc3v3_problems(sources: list[dict], runs: list[dict] | None = None) -> list[str]:
    """LC3 v3 arms: exactly 6 plain smoke JSONs (no --spec), distinct sha256, each labelled with its launch run id
    lc3v3-<o|q>-r<r>-<utc>, launch order by utc = O Q | Q O | O Q (LC3V3_ORDER); and (todo only, runs given) exactly
    6 run.json whose run_ids are the smoke labels (one smoke per launch), one non-empty commit, mode serve, spec off,
    no runtime_preset, `runtime` == the arm's LC3V3_RUNTIME + LC3V3_PLACEMENT exactly (no extra override)."""
    bad = []
    n_plain = sum(1 for s in sources if not s.get("spec"))
    n_spec = len(sources) - n_plain
    if (n_plain, n_spec) != (len(LC3V3_ORDER), 0):
        bad.append(f"{n_plain} plain + {n_spec} --spec smoke JSONs, LC3 v3 needs {len(LC3V3_ORDER)} + 0")
    shas = [s.get("sha256") for s in sources]
    if len(set(shas)) != len(shas) or any(not isinstance(x, str) or len(x) != 64 for x in shas):
        bad.append("smoke JSONs without distinct sha256 (the same file passed twice?)")
    parsed = {}
    for s in sources:
        lab = str(s.get("label", ""))
        m = LC3V3_ID.fullmatch(lab)
        if m is None:
            bad.append(f"smoke {lab!r} is not named lc3v3-<o|q>-r<1-3>-<YYYYMMDD-HHMMSS> (its launch run id)")
        else:
            parsed[lab] = (m[1], int(m[2]), m[3])
    if bad:
        return bad
    utcs = [p[2] for p in parsed.values()]
    order = tuple((a, r) for a, r, _ in sorted(parsed.values(), key=lambda p: p[2]))
    if len(set(utcs)) != len(utcs) or order != LC3V3_ORDER:
        bad.append(f"launch order {order} (by utc) is not O Q | Q O | O Q {LC3V3_ORDER} with distinct utc")
    if runs is None:
        return bad
    if len(runs) != len(LC3V3_ORDER):
        return bad + [f"{len(runs)} --run-json given, LC3 v3 needs {len(LC3V3_ORDER)} (one per launch)"]
    ids = [r.get("run_id") for r in runs]
    if sorted(map(str, ids)) != sorted(parsed) or len(set(ids)) != len(ids):
        return bad + [f"run.json run_ids {ids!r} are not the smoke labels {sorted(parsed)!r} (one smoke per launch, "
                      "named <run_id>.json)"]
    commits = {r.get("commit") for r in runs}
    if len(commits) != 1 or not all(isinstance(c, str) and c for c in commits):
        bad.append(f"run.json commits {sorted(map(str, commits))!r}: LC3 v3 needs one launch commit")
    for r in runs:
        rid, arm = r["run_id"], parsed[r["run_id"]][0]
        rt = r.get("runtime") or {}
        if r.get("mode") != "serve":
            bad.append(f"{rid}: mode {r.get('mode')!r}, not serve")
        if (r.get("spec") or {}).get("enabled"):
            bad.append(f"{rid}: spec.enabled (LC3 v3 arms are plain)")
        if r.get("runtime_preset"):
            bad.append(f"{rid}: runtime_preset {r.get('runtime_preset')!r} (LC3 v3 arms use no --preset)")
        want = dict(LC3V3_RUNTIME[arm], **LC3V3_PLACEMENT)
        if rt != want:
            diff = sorted(k for k in set(rt) | set(want) if rt.get(k, "<absent>") != want.get(k, "<absent>"))
            bad.append(f"{rid}: runtime keys {diff} differ from arm {arm.upper()} exactly {want!r}")
    return bad


def lc3v3_tree_problem(commit, tree: Path | None = None) -> str | None:
    """todo --arms lc3v3: the tree running this script must be the launch commit's staged source
    /dev/shm/ergo/src/<commit[:12]> (launcher/launch.py), so the todo's l5_oracle_sha256 is the launch commit's."""
    tree = tree or Path(__file__).resolve().parents[2]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        return f"run.json commit {commit!r} is not a 40-hex sha"
    if tree.name != commit[:12]:
        return f"l5_oracle.py runs from {str(tree)!r}, not the launch commit's staged tree .../src/{commit[:12]}"
    return None


def arms_problems_for(arms: str, sources: list[dict], runs: list[dict] | None = None) -> list[str]:
    if arms == "l5v2":
        return arms_problems(sources, runs)
    if arms == "lc3v3":
        return lc3v3_problems(sources, runs)
    if arms in SOAK_ARMS:
        return soak_problems(arms, sources, runs)
    return [f"unknown arms {arms!r} (one of {ARMS_MODES})"]


def lc3v3_held_problems(sources: list[dict], held) -> list[str]:
    """Reader (lc3v3): the lanes held back from the oracle must be exactly each run's 30K-prompt stall lane and its
    solo reference stall_ref/1 (2 per run), nothing else."""
    if not isinstance(held, list):
        return ["result has no not_oracle_judged list (lc3v3)"]
    bad = []
    for s in sources:
        mine = sorted((h.get("set"), h.get("i")) for h in held if h.get("run") == s.get("label"))
        if len(mine) != 2 or mine[0][0] != "stall" or mine[1] != ("stall_ref", 1):
            bad.append(f"{s.get('label')}: not_oracle_judged {mine!r}, LC3 v3 allows exactly one stall lane + "
                       "stall_ref/1 (the 30K prompt)")
    if any(h.get("run") not in {s.get("label") for s in sources} for h in held):
        bad.append("not_oracle_judged names a run that is not a source")
    return bad


def write_todo(out_dir: Path, todo: dict, res: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tp, rp = out_dir / "oracle_todo.json", out_dir / f"gate-{GATE}.rank0.json"
    tp.write_text(json.dumps(todo), encoding="utf-8")
    rp.write_text(json.dumps(res, default=str), encoding="utf-8")
    return tp, rp


def summarize(v: dict, arms: str = "l5v2", expect_flagged: list[int] | None = None,
              soak_arm: str | None = None) -> tuple[str, dict]:
    """(status, key fields) of a merged oracle_verdict.json for gate l5_oracle. Rule (d') = this status:
    FAIL when the seal says FAIL or ANY serving defect was recorded (whatever else the seal says: a defect is never
    INVALID); else INVALID when the seal is not PASS, text_check is not ok, or the sources are not the rule's arms
    (`arms`: the result must record the same arms, a result without the field is l5v2; lc3v3 also checks the
    held-back lanes; soak arms also the soak arm: result soak_arm == its sources' one arm (absent = o) and, when
    given, == soak_arm); PASS only otherwise. Missing gate -> INVALID. lc3v3 adds failing_lanes / failing_arms."""
    st = (v.get("status") or {}).get(GATE)
    r = (v.get("results") or {}).get(GATE) or {}
    if st not in ("PASS", "FAIL", "INVALID"):
        return "INVALID", {"reason": f"no {GATE} status in the verdict (refused={v.get('refused')!r}, "
                                     f"pending={v.get('pending')!r})"}
    pooled = r.get("l4_pooled_bad") or {}
    defects = list(r.get("serving_defects") or [])
    tc = r.get("text_check") or {}
    sources = r.get("sources") or []
    reader_invalid = []
    if tc.get("ok") is not True:
        reader_invalid.append(f"text_check ok={tc.get('ok')!r} (must be True)")
    rarms = r.get("arms", "l5v2")
    if rarms != arms:
        reader_invalid.append(f"result arms {rarms!r} != the reader's --arms {arms!r}")
    reader_invalid += arms_problems_for(arms, sources)
    if arms == "lc3v3":
        reader_invalid += lc3v3_held_problems(sources, r.get("not_oracle_judged"))
    onset, inconclusive = None, []
    rsarm = r.get("soak_arm", SOAK_ARM_DEFAULT)
    if arms in SOAK_ARMS:
        sarm, _ = soak_arm_of(sources)          # its problems are in arms_problems_for already
        if sarm is not None and rsarm != sarm:
            reader_invalid.append(f"result soak_arm {rsarm!r} != its sources' arm {sarm!r}")
        if soak_arm is not None and rsarm != soak_arm:
            reader_invalid.append(f"result soak_arm {rsarm!r} != the reader's --soak-arm {soak_arm!r}")
        reader_invalid += soak_selection_problems(r)
        onset = soak_onset(r)
        reader_invalid += onset["unknown"]
        inconclusive = list(onset["inconclusive"])
        if arms == "soakv3":
            nf = sum(len((x or {}).get("flagged") or []) for x in (r.get("soak_selection") or {}).values())
            if nf > SOAK_V3_FLAG_CAP:
                inconclusive.append(f"{nf} flagged requests > SOAK_V3_FLAG_CAP {SOAK_V3_FLAG_CAP} (not judged)")
        if expect_flagged is not None:
            got_f = sorted(int(ln.get("i")) for ln in r.get("lanes") or [] if ln.get("role") == "flagged")
            exp_f = sorted(int(x) for x in expect_flagged)
            if arms != "soakmech" or got_f != exp_f or r.get("expect_flagged") != exp_f:
                reader_invalid.append(f"flagged lanes {got_f} (todo expect_flagged {r.get('expect_flagged')!r}) != "
                                      f"--expect-flagged {exp_f}")
    onset_fail = bool(onset and onset["fail"])
    final = "FAIL" if (st == "FAIL" or defects or onset_fail) else (
        "INVALID" if (st == "INVALID" or reader_invalid) else ("INCONCLUSIVE" if inconclusive else "PASS"))
    keep = {"status": final, "seal_status": st, "run_id": r.get("run_id"), "contract_sha": r.get("contract_sha"),
            "l5_oracle_sha256": r.get("l5_oracle_sha256"), "launch_commit": r.get("launch_commit"),
            "n_compared": r.get("n_compared"), "n_expected": r.get("n_expected"), "n_lanes": r.get("n_lanes"),
            "n_sequences": r.get("n_sequences"), "health": r.get("health"),
            "per_sequence_fail": [k for k, o in enumerate(r.get("oracle") or []) if o.get("ok") is False],
            "pooled": {k: pooled.get(k) for k in ("n_off_argmax", "n_bad", "bad_allowed", "counts_unknown", "ok")},
            "control": {k: (r.get("control") or {}).get(k) for k in ("bad", "ok")},
            "control_failing_sequences": sum(1 for x in (r.get("control") or {}).get("per_prompt_ok") or []
                                             if x is False),
            "serving_defects": defects[:20], "n_serving_defects": len(defects),
            "text_check": {k: tc.get(k) for k in ("ok", "n_checked", "n_bad", "n_missing_text", "error")},
            "sources": [{k: s.get(k) for k in ("label", "sha256", "spec", "verdict")} for s in sources],
            "reader_invalid": reader_invalid,
            "bars_overridden": r.get("bars_overridden"), "invalid_reasons": r.get("invalid_reasons"),
            "prep_invalid_reasons": r.get("prep_invalid_reasons")}
    if arms == "lc3v3":                 # attribution for the rule's O / Q outcome mapping (VOID vs Q NO-GO)
        fail = set(keep["per_sequence_fail"])
        if pooled.get("ok") is False:   # pooled #BAD over: the sequences that carry BAD rows are implicated
            fail |= {k for k, o in enumerate(r.get("oracle") or [])
                     if o.get("bad_k") or int(o.get("n_over_max_gap") or 0) > 0}
        lanes, lseq = r.get("lanes") or [], r.get("lane_sequence") or []
        fl = [dict(ln, sequence=q) for ln, q in zip(lanes, lseq) if q in fail]
        dl = sorted({d.split("/")[0] for d in defects})
        keep.update(arms=rarms, failing_lanes=fl[:40], n_failing_lanes=len(fl),
                    failing_arms=sorted({_lc3v3_arm(x["run"]) for x in fl}),
                    defect_arms=sorted({_lc3v3_arm(x) for x in dl}),
                    n_not_oracle_judged=len(r.get("not_oracle_judged") or []))
    if arms in SOAK_ARMS:               # report-only: which soak request each distinct sequence is, and its rows
        lanes, lseq, orc = r.get("lanes") or [], r.get("lane_sequence") or [], r.get("oracle") or []
        keep.update(onset=onset["rows"], onset_fail=onset["fail"], inconclusive=inconclusive,
                    n_flagged_total=r.get("n_flagged_total"), expect_flagged=r.get("expect_flagged"))
        keep.update(arms=rarms, soak_arm=rsarm, soak_selection=r.get("soak_selection"), per_sequence=[
            {"sequence": q, "lanes": [f"{ln.get('run')}/soak/{ln.get('i')} ({ln.get('role')})"
                                      for ln, q2 in zip(lanes, lseq) if q2 == q],
             **{k: (orc[q] if q < len(orc) else {}).get(k) for k in ("n", "agree", "excused", "n_bad",
                                                                    "n_over_max_gap", "off_k", "bad_k", "ok")},
             "mismatches": (orc[q] if q < len(orc) else {}).get("mismatches")}
            for q in sorted(set(lseq))])
    return final, keep


def _lc3v3_arm(label: str) -> str:
    m = LC3V3_ID.fullmatch(str(label))
    return m[1].upper() if m else "?"


def _expect_list(x: str | None) -> list[int] | None:
    if x is None:
        return None
    try:
        return sorted(int(t) for t in x.split(",") if t.strip())
    except ValueError:
        raise ValueError(f"--expect-flagged {x!r} is not a comma-separated list of ints") from None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("todo", help="smoke JSONs -> oracle_todo.json + gate-l5_oracle.rank0.json")
    t.add_argument("smokes", nargs="*", help="serve_smoke --token-ids JSONs of the plain launch (A r1, A r2)")
    t.add_argument("--spec", action="append", default=[], help="the serve_smoke JSON of the spec launch (B r1)")
    t.add_argument("--run-json", action="append", default=[], help="run.json of each serve launch (A, B)")
    t.add_argument("--out-dir", required=True, help="where oracle_todo.json + gate-l5_oracle.rank0.json go")
    t.add_argument("--run-id", required=True, help="label of this oracle judgement (todo run_id)")
    t.add_argument("--ckpt", default=DEFAULT_CKPT)
    t.add_argument("--tokenizer-dir", default=None, help="default: run.json model.tokenizer_dir; 'none' = default ids "
                   "and no text_check (the verdict is then INVALID)")
    t.add_argument("--oracle-cache", default=None, help="gate.oracle_cache recorded in the todo (gs:// prefix)")
    t.add_argument("--arms", choices=ARMS_MODES, default="l5v2", help="the rule's arms: l5v2 (2 plain + 1 --spec), "
                   "lc3v3 (6 plain O Q | Q O | O Q, notes/lc3-handover.md (unpublished)), soakmech (--soak: the flagged greedy "
                   "loops of one soak JSON) or soakv3 (--soak x3: flagged + the greedy sample)")
    t.add_argument("--soak", action="append", default=[], help="serve_soak JSON (soak arms only; <run_id>-s<k>.json)")
    v = sub.add_parser("verdict", help="read the merged oracle_verdict.json")
    v.add_argument("verdict_json")
    v.add_argument("--arms", choices=ARMS_MODES, default="l5v2", help="arms the result must have (as todo --arms)")
    for x in (t, v):
        x.add_argument("--expect-flagged", default=None, help="soakmech: comma-separated plan indices the flagged "
                       "lanes must be exactly (the pre-registered lanes); else INVALID")
        x.add_argument("--soak-arm", choices=SOAK_ARM_NAMES, default=None, help="soak arms: the soak arm the "
                       "inputs / result must be (o = serve_soak.py, q = serve_soak_q.py); default: not required")
    a = ap.parse_args(argv)
    if a.soak_arm is not None and a.arms not in SOAK_ARMS:
        print(f"[l5_oracle] refused: --soak-arm is only for the soak arms {SOAK_ARMS}", file=sys.stderr)
        return 3 if a.cmd == "verdict" else 2
    if a.cmd == "verdict":
        try:
            ef = _expect_list(a.expect_flagged)
        except ValueError as e:
            print(f"[l5_oracle] refused: {e}", file=sys.stderr)
            return 3
        st, keep = summarize(json.loads(Path(a.verdict_json).read_text(encoding="utf-8")), a.arms, ef, a.soak_arm)
        print(json.dumps(keep, indent=1, default=str))
        return VERDICT_EXIT.get(st, 3)
    soak = a.arms in SOAK_ARMS
    try:
        ef = _expect_list(a.expect_flagged)
        if ef is not None and a.arms != "soakmech":
            raise ValueError("--expect-flagged is only for --arms soakmech")
        if soak:
            if a.smokes or a.spec:
                raise ValueError(f"--arms {a.arms} takes only --soak JSONs (no smoke JSON, no --spec)")
            smokes = load_soaks(a.soak)
            if not smokes:
                raise ValueError("no --soak JSON given")
        else:
            if a.soak:
                raise ValueError(f"--soak is only for the soak arms {SOAK_ARMS}, not --arms {a.arms}")
            smokes = load_smokes(a.smokes, a.spec)
            if not smokes:
                raise ValueError("no smoke JSON given")
        runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.run_json]
        bad = arms_problems_for(a.arms, smokes, runs)
        if soak and a.soak_arm is not None and soak_arm_of(smokes)[0] != a.soak_arm:
            bad.append(f"soak arm {soak_arm_of(smokes)[0]!r} != --soak-arm {a.soak_arm!r}")
        if a.arms in ("lc3v3", "soakv3"):
            tp = lc3v3_tree_problem(runs[0].get("commit")) if runs else "no --run-json"
            bad += [tp] if tp else []
        if bad:
            raise ValueError("inputs are not the rule's arms: " + "; ".join(bad))
        header = make_header(runs, a.ckpt, a.tokenizer_dir, a.oracle_cache)
        if a.arms == "lc3v3" or soak:
            header["launch_commit"] = runs[0].get("commit")
        tdir = a.tokenizer_dir if a.tokenizer_dir is not None else ((runs[0].get("model") or {}).get("tokenizer_dir"))
        tok = None
        if tdir and tdir != "none":
            from ergo_tpu.runtime.worker import load_tokenizer
            tok = load_tokenizer(tdir)
    except (OSError, ValueError, KeyError) as e:
        print(f"[l5_oracle] refused: {e}", file=sys.stderr)
        return 2
    header = dict(header, l5_oracle_sha256=_self_sha())
    if soak:
        todo, res = build_soak(smokes, header, a.run_id, tokenizer=tok, arms=a.arms, expect_flagged=ef)
    else:
        todo, res = build(smokes, header, a.run_id, tokenizer=tok, arms=a.arms)
    tp, rp = write_todo(Path(a.out_dir), todo, res)
    print(json.dumps({"todo": str(tp), "result": str(rp), "run_id": a.run_id, "serve_runs": header["serve_runs"],
                      "l5_oracle_sha256": header["l5_oracle_sha256"],
                      "oracle_cost": res["oracle_cost"], "prep_invalid_reasons": res["prep_invalid_reasons"][:20],
                      "n_prep_invalid": len(res["prep_invalid_reasons"]),
                      "serving_defects": res["serving_defects"][:20], "n_serving_defects": len(res["serving_defects"]),
                      "arms": a.arms, "n_not_oracle_judged": len(res["not_oracle_judged"]),
                      "soak_arm": res.get("soak_arm"),
                      "soak_selection": res.get("soak_selection"), "n_flagged_total": res.get("n_flagged_total"),
                      "over_flag_cap": res.get("over_flag_cap"),
                      "lanes": [f"{x['run']}/{x['set']}/{x['i']}" for x in res["lanes"]][:40],
                      "text_check": {k: res["text_check"].get(k) for k in ("ok", "n_checked", "n_bad",
                                                                           "n_missing_text", "error")}}, indent=1))
    if res["serving_defects"]:
        return 1
    return 3 if (res["prep_invalid_reasons"] or res["text_check"].get("ok") is not True) else 0


if __name__ == "__main__":
    raise SystemExit(main())
