"""G-S6 speculative-decoding SPEED gate (SPEC-DECODE §8 G-S6, §9 S5): wall-clock tok/s of spec_decode[1] vs decode[1].

Why wall clock (PB dead-ends/mtp-on-collective-bound-step.md, incidents/.../023-mtp-no-speedup-on-latency-bound-step;
DONT-REPEAT #26): GLM MTP accepted 71-99 % of drafts and still ran 0.95-1.02x because its verify step cost 1.7-2.3x an
ordinary step. A per-round estimate (L x t(1) / t(round)) hides exactly that, so the verdict here is the measured
generated-tokens-per-wall-second of the PRODUCTION programs, as the engine calls them (decode[b] with
`decode_steps_per_call` steps, spec_decode[b] with `rounds_per_call` rounds, each call blocked and its outputs read),
on real text, greedy, interleaved A B A B (DR#20), with an A-vs-A noise floor.

Plan per context bucket (`speed_prompts` keys "2k" / "32k", real-text prompts from scripts/make_spec_speed_prompts.py):
  one lane per arm, every lane prefilled with the SAME prompt (a setup): A = ordinary decode[1] (lane 0), A' = the same
  program again (lane 1, A-vs-A), B_K = spec_decode[1] built with spec.k = K (lane 2 + i) for K in `ks` (default
  [4, 5, 7]; K = 8 is refused: SPEC_MAX_K 7). Per rep (arm order rotated every rep, reversed on odd reps, so no arm
  always follows the same program; the first call of each arm-rep = a program switch serving never makes is recorded
  as `lead_ms` and kept out of the wall sums, its tokens still advance the lane): A and A' generate exactly `n_gen`
  tokens (calls of decode_steps_per_call steps); each B_K generates until its lane reaches A's position (the SAME
  greedy text: B never runs ahead by more than one call), so every arm decodes the same tokens at the same context
  length. Then a slope tail (in-program, DR#18): A n_steps `slope_steps` (4, 16), B n_rounds `slope_rounds` (2, 8) ->
  device ms per step / per round + per-call overhead. A setup is re-prefilled every `reps_per_setup` reps (cycling the
  prompts of the bucket) or when the lane would run out of positions; no text is timed twice: a prompt reused by the
  rotation or re-prefilled for room is prefilled as the LAST len(prompt) tokens of prompt + the text generated on it
  so far (same context length, fresh positions; `timed_segments` counts the distinct timed segments). A lane that
  stops (stop id; mid-round: the commit cut emits <= tau + 1) drops the sample and re-prefills the window continued
  past the stop token; a health false re-prefills the original prompt one token shorter (decode_bench protocol); the
  rep is redone (decisions read replicated outputs only). b > 1 groups (fix after ml2-20261204-152720, 2k/b2 INVALID
  "4 re-prefills in a row, a lane stopped at prefill"): a continued window is prefilled with the strict-thinking state
  of its text (open until a generated ctrl2), not the serving rule ids[-1] == ctrl1 (which turned the mask off
  mid-reasoning, so stop ids serving never emits became the argmax), and the timed reps restart on the original
  prompts after the warmup (warmup text is never timed; same shift, retries-in-a-row count restarts); a health-false
  retry shortens a thinking prompt before its trailing ctrl1. b1 groups are unchanged (Setup.track_thinking).
  b > 1 prompt set (ml2p, after ml2 / ml2r gave up identically on 2k/b2): optional gate key `speed_prompts_lanes`
  {"<b>": {ctx: [[ids], ...]}} replaces speed_prompts[ctx] for the b-lane group only (b lanes rotate over the set:
  setup s puts lane j on prompt (s + j) % n, so with 3 prompts 2 lanes x 4 timed setups take two prompts 3 setups
  deep, past the end of their answers; 4 keep every prompt <= 2 setups deep, the depth the ml2 / ml2r b2 lanes passed
  on prompts 0-2; resolve refuses a set whose rotation goes deeper than MAX_PROMPT_DEPTH (rotation_depth), and a ctx
  other than gating_ctx[0], the only ctx the b-lane groups time); absent = the old behaviour, b1 groups always use
  speed_prompts. Every retry appends a `retry_detail` record (arm, lane, prompt, generated depth, stop id, thinking
  state at prefill, ctrl2 offset, prefill token): report only, no protocol change.

Per arm and bucket: wall ms per generated token (median over reps of sum(call ms) / tokens), tok/s, rounds, L (tokens
per target step = emitted / rounds, cross-checked EXACTLY against the spec_stats tau histogram: sum (tau+1) h[tau] ==
emitted, rounds == sum h == the program's `rounds` output), acceptance by position, wall ms per round, in-program ms per
round (draft + verify + accept + context write: not separable inside one program; verify-only cost = decode_bench R=K+1
arm) and per step, speedup = A / B (ratio of medians; paired per-rep median and q25 too), the device-time speedup and
the break-even L (spec wins iff L > B ms per round / A ms per token). A is the spec-ENABLED ordinary decode (decode[1]
of the spec launch); `A_vs_spec_off_ref_ms` = A ms/step slope - `spec_off_ref_ms` (spec-off decode, default 22.27 ms;
report only) and verdict.headline = best-K B tok/s vs 1000 / spec_off_ref_ms (report only). First divergence of each B
stream from A's greedy stream is recorded (DR#14: near ties may flip late; an early median divergence = spec emits
other tokens -> FAIL).

Same-text rule (pre-registered 2026-12-03 from an adversarial review, before any G-S6 data; agreement_cover): per
setup and B lane, over the overlap of A's and B's streams, `agree_frac` = fraction of equal tokens at equal positions
(report) and `cover` = (first UNEXCUSED divergence) / overlap. A divergence is excused only if B's token is within
`excuse_nat` nat of A's top-1 on the same prefix; after an excused one
B's own text is judged the same way, token by token. Gaps come from the production score program on B's text (only
when the streams diverge; gating-ctx score chunks are in the startup set). FAIL when the median cover of a K <
`min_agree_cover` (0.5). Without a scorer (excuse_scorer false, admission refusal, non-gating group without compiled
score chunks) the cover is report-only (`agree_report_only`). Catches a spec arm honest for 12 tokens that then
accepts every draft (its first divergence 12 >= 8 passes the older check).
excuse_nat history: 0.1 at 90b7301 (uncalibrated, chosen by the review fixer). Run s6b-20261203-192659 FAILED this
rule (median cover 0.07-0.08) with divergence gaps 0.0-1.19 nat, all inside the measured chaos; that run's verdict stays
FAIL (DR#1). From 2026-12-03 (this commit, before any later G-S6 run) excuse_nat = 3.8 = GATES `spec_s1_bad_gap` (B6a
flip-gap p99, pre-registered for G-S1 at 16dfbf0): the same BAD line the spec correctness gate uses.

Early-divergence rule (`prefix_rule`, PREFIX_RULES; GATES v2.11). v1 "median_first_div_v1" (DR#27, every run up to
prod1-20261204-021000): median first divergence >= min_prefix_agree (8). prod1 FAILED it on 2k/B4 (median 7.0;
divergences at top-2 gaps 0.0-0.2 nat: exact / near ties between two correct bf16 programs) and stays FAIL (DR#1).
v2 "median_first_unexcused_v2" (default from 2026-12-04, written AFTER prod1 failed; applies only to runs started
after its commit): the same median and bar over the first UNEXCUSED divergence (agreement_cover: the excuse_nat = 3.8
noise bar at the divergence and on B's own text after it); an unjudged entry keeps its raw first divergence.
Calibrated on pre-prod1 data only (s6 / s6b / s6c / kctx spec_speed, rsB / rsC / ho24 decode_parity batched-vs-solo;
scripts/spec_prefix_calibration.py): the 39 distinct honest divergences between two correct programs had top-2 gaps
AT the divergence of at most 2.34 nat (none >= 3.8; B's own later tokens did reach >= 3.8 in 3 of the 12 judged
entries, at tokens 253 / 441 / 645) and first divergences as early as token 1 (decode_parity; spec streams from token
3): 8 of 44 below 8, P[median of 5 < 8] = 0.045 per arm pooled, 0.104 spec streams only, so v1 fires on honest noise
(the one 32k/B4 setup, the same stream in all four pre-prod1 runs, report-only: fd 3 at gap 0.0). v2: 0 of 12 honest
first-unexcused values below 8 (one stream set, s6c == kctx; 9 of 12 censored at the overlap; smallest 253), i.e.
P[median of 5 < 8] <= 0.075 (95 % upper bound), not 0.
What v2 adds (review 2026-12-04, stated plainly): with every entry judged, v2 is IMPLIED by the cover rule. Both read
the same first_unexcused u, cover = u / n, and n >= 277 at 2k, so median cover >= min_agree_cover 0.5 already forces
median u >= 138 >> 8; v2 can fail where cover passes only on an unjudged entry (no scorer: the raw divergence counts,
fail closed). The early-divergence check is therefore not an independent check of the DR#27 kind any more: its
gating power on judged entries is the cover rule's. Must-FAIL control (`prefix_control`, every gating group, first
setup): A's stream with every token id + 1, judged as a spec lane by the score program, must FAIL the active rule,
else INVALID (`failed_as_expected` False). Scope: that stream leaves A's text at token 0 with a gap far above
excuse_nat, so the control shows the scorer is not blind and does not excuse everything; it does NOT test the band v2
excuses by design (a divergence to a token within excuse_nat of the argmax, e.g. a verify bug that picks the runner-up
whenever the top-2 margin is < 3.8 nat): that class passes v2 at every position and is left to G-S1 / G-S3 (verify vs
decode correctness) and the cover rule's later-token check. rejudge_prefix(result, rule) re-judges a recorded result
(old runs keep their own rule; another rule is information only). A non-default prefix_rule or excuse_nat is a bar
override (`bars_overridden`: INVALID unless allow_bar_override "TINY"): both loosen the gating rules.

Verdict (bars pre-registered in SPEC-DECODE §9 S5 before any G-S6 data: SPEED_BARS): the gating bucket "2k" PASSes when
the best admitted K has wall speedup >= 1.2 (ship that K); "32k" best K >= 1.1 or that bucket is auto-off (recorded,
never a FAIL); a 32K bucket that cannot run (admission, retries) is INVALID for that ctx with the reason, the gate goes
on. Quality (fail closed -> INVALID): n_compared == n_expected over the gating bucket(s), health on every call, A-vs-A
spread <= max_aa_spread, rel IQR of A ms/token and of B ms/round < max_rel_iqr, loadavg at the end < max_loadavg, HBM
SUM of the resident programs (startup + lazily compiled K programs) within budget. Must-FAIL control (seal kind
"parity"): the A-vs-A pseudo speedup must NOT reach the ship bar (else the bench cannot tell spec from noise).
FAIL: speed below the bar, spec_stats inconsistent with the emitted tokens (a live lane: sum (tau+1) h == emitted and
sum h == rounds; a lane that stopped mid-round: only emitted > sum (tau+1) h or sum h > rounds), spec stream !=
ordinary stream early, same-text cover below the bar. loadavg is rank 0's only: the gate framework has no all-host
loadavg read (`loadavg_scope`).

Programs: decode[1] and spec_decode[1] at the launch K (and at every spec.k_by_ctx K: reused, not rebuilt) are
startup programs (AOT); the other K are built in-process
(programs.build_programs on cfg with spec.k = K, same weights / state) and compiled lazily in gate mode with HBM
admission, ascending K, all BEFORE the first group; an AdmissionError / census refusal is RECORDED (that K INVALID),
never raised (DONT-REPEAT #40). Group order: gating buckets first, 32K and b > 1 (`spec_lanes`, needs b in both
runtime.decode_lane_buckets and spec.lane_buckets: else a note) last.

run.json `gate` keys (defaults): ks [4, 5, 7], speed_prompts {ctx: [[ids]...]}, speed_prompts_lanes (absent; {"<b>":
{ctx: [[ids]...]}} for the b-lane groups only), ctx (keys of speed_prompts, short first), gating_ctx ["2k"], n_gen {"2k": 256, "32k": 192}, reps {"2k": 8, "32k": 6}, warmups 1, reps_per_setup
{"2k": 2, "32k": 1000}, rounds_per_call (spec.rounds_per_call), steps_per_call (runtime.decode_steps_per_call),
slope_steps [4, 16], slope_rounds [2, 8], max_aa_spread 0.05, max_rel_iqr 0.10, max_loadavg 20, min_prefix_agree 8,
min_agree_cover 0.5, excuse_nat 3.8, excuse_scorer true, prefix_rule "median_first_unexcused_v2", spec_off_ref_ms
22.27 (report only), max_setup_retries 4, spec_lanes [], fallback_b null (track multilane-spec: arm "F" =
decode[fallback_b] over b lanes in every spec_lanes group; b>1 groups time spec_decode[b] at spec.k_call(b, ctx) and
report verdict.multilane = the pre-registered MULTILANE_BARS GO rule), speed_bars (pre-registered; an override is
INVALID unless allow_bar_override "TINY"), profile false,
profile_calls 2, profile_arms null (= "<gating ctx>/A" and "<gating ctx>/B<launch K>"; names "2k/B5", "2k/A2",
"2k/b<b>/B<launch K>"; an unknown name is refused at preflight), profile_max_bytes 500 MB, profile_total_max_bytes
1 GB, profile_min_free_bytes 4 GB. `profile: true` runs, AFTER a group's timed reps (untimed, never in the table),
`profile_calls` production-shaped calls of each named arm under jax.profiler (decode_bench.trace_calls: DR#30 caps,
free-space check, per-rank start/stop only) into <run_dir>/xprof/<name, / -> _>/ and writes
<run_dir>/xprof_manifest-spec_speed.json with the exact object paths (module_re "spec_decode" for B, "decode" for A;
n_steps = rounds resp. steps per call). A trace over profile_max_bytes = INVALID. Result:
<run_dir>/gate-spec_speed.rank0.json (`table`, `verdict`, `break_even`, `timed_segments`, `k_by_ctx_check`: report
only, the launch config's K and break-even per measured ctx vs the measured best, track spec-k-ctx).

track rpc (rounds per spec_decode call): rpc_arms null; e.g. [8, 8, 16, 32] times one B arm per K and value, all on
the same spec_decode executable (n_rounds is a runtime input; needs spec.rounds_per_call >= max, a compile-time output
size), interleaved and rotated with A / A' like every arm. The first value is the base (the G-S6 verdict, best_k and
headline read only base arms) and must be repeated: the repeat is the B-vs-B must-FAIL control. When
spec.rounds_per_call != the base, one more arm per K (B<K>r<base>p) runs the production-shaped executable (compiled
in-process at rounds_per_call = base) in the same rotation. verdict.rpc[group].by_k[K] = the pre-registered RPC_GO
rule on wall ms per round (report only; the gate's ok stays G-S6, but in an rpc run the group status behind it covers
every arm, so a test arm failing a quality check makes the G-S6 bucket FAIL / INVALID too). Exclusive with
rounds_per_call, spec_lanes, profile. Config: configs/ladder_spec_rpc.json (notes/spec-speed-handover.md (unpublished)
"PRE-REGISTERED rpc").

  ergo launch --mode gate:ladder --verify standard --spec-json '{"enabled":true,"k":7}' \\
      --gate-json @configs/ladder_spec_speed.json --runtime-json '{"compile_census_skip":["kv_copy","collectives"]}'
"""
from __future__ import annotations

import collections
import dataclasses
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True
NAME = "spec_speed"

# SPEC-DECODE §9 S5 "Pass: best K speedup >= 1.2x at 2K and >= 1.1x at 32K (else auto-off for that bucket)" (written
# with the v2 spec, before S3 / G-S6 data). Keyed by the speed_prompts context bucket.
SPEED_BARS = {"2k": 1.2, "32k": 1.1}
CTX_ORDER = ("2k", "32k")
DEFAULTS: dict[str, Any] = {
    "ks": [4, 5, 7], "ctx": None, "gating_ctx": ["2k"], "n_gen": {"2k": 256, "32k": 192}, "reps": {"2k": 8, "32k": 6},
    "warmups": 1, "reps_per_setup": {"2k": 2, "32k": 1000}, "rounds_per_call": None, "steps_per_call": None,
    "slope_steps": [4, 16], "slope_rounds": [2, 8], "max_aa_spread": 0.05, "max_rel_iqr": 0.10, "max_loadavg": 20.0,
    "min_prefix_agree": 8, "max_setup_retries": 4, "spec_lanes": [], "speed_bars": None,
    # track multilane-spec: decode bucket of today's fallback for b live greedy lanes (e.g. 5 = serve-buckets
    # decode[5]); adds arm "F" (lanes 2b..3b-1 padded with never-prefilled lanes) to every spec_lanes group
    "fallback_b": None,
    # same-text rule (agreement_cover), pre-registered 2026-12-03 from the review, before any G-S6 data
    "min_agree_cover": 0.5, "excuse_nat": 3.8, "excuse_scorer": True,
    # early-divergence rule of min_prefix_agree (PREFIX_RULES; GATES v2.11, 2026-12-04, written after prod1 failed the
    # v1 rule: prod1 stays FAIL, v2 applies to runs started after its commit only)
    "prefix_rule": "median_first_unexcused_v2",
    # report only: spec-off ordinary decode ms per step (A_vs_spec_off_ref_ms = A slope - this)
    "spec_off_ref_ms": 22.27,
    # xprof of chosen arms after a group's reps (decode_bench rules, DR#30: byte caps, free-space check, exact paths)
    "profile": False, "profile_calls": 2, "profile_arms": None, "profile_max_bytes": 500_000_000,
    "profile_total_max_bytes": 1_000_000_000, "profile_min_free_bytes": 4_000_000_000,
    # track rpc (rounds per spec_decode call A/B, notes/spec-speed-handover.md (unpublished) "PRE-REGISTERED rpc"): a list of n_rounds
    # values, one B arm per (K, value) in every b1 group, all on the SAME spec_decode executable (n_rounds is a runtime
    # input <= spec.rounds_per_call). The first value is the base (the G-S6 verdict reads only base arms); its
    # required repeat is the B-vs-B control; + B<K>r<base>p (production-shaped executable) when spec.rounds_per_call
    # != base. Arm names B<K>r<n> (repeats B<K>r<n>_2, ..). None = one B arm per K at
    # rounds_per_call (unchanged).
    "rpc_arms": None,
}
# rpc A/B GO rule (pre-registered 2026-12-05 before any rpc pod data, notes/spec-speed-handover.md (unpublished); v2 the same day from
# the review, still before any rpc data). Judged on wall ms per ROUND (arms with different n_rounds time different
# token subsets of one greedy text, so tok/s carries the subset's L; lossless greedy => L does not depend on n_rounds).
# m = max(margin, aa_mult x max(A-vs-A spread, B-vs-B control spread on ms/round and on ms/token)). A test arm r is GO
# iff (1) gain_round = base ms/round / r ms/round - 1 >= m; (2) paired per-rep q25 of base / r ms per round >= 1.0;
# (3) vs the production-shaped executable (arm B<K>r<base>p: compiled at rounds_per_call = base, the executable today's
# serving runs) prod ms/round / r ms/round - 1 >= m (== clause 1 when the base arm already runs it); (4) the group
# status PASS (every arm's L == spec_stats, prefix rule, same-text cover, A/A, rel IQR, health). INVALID: the
# repeated-base control |gain_round| or |gain_tok_s| >= margin (B-vs-B noise alone reaches the smallest effect the rule
# may call); no control arm; the production arm needed but missing; the group INVALID; more than max_stop_retries
# re-prefills after a lane stopped in the group (post-stop text timed). Choice: among GO arms, the smallest n_rounds
# whose gain_round is within tie_pp of the best (shorter calls admit new requests sooner). Reported, not judged:
# gain_tok_s, L_ratio, exe_confound, predicted_gain_round. Not overridable (constants).
RPC_GO = {"margin": 0.010, "aa_mult": 2.0, "tie_pp": 0.005, "max_stop_retries": 2}
QUALITY_KEYS = ("max_aa_spread", "max_rel_iqr", "max_loadavg", "min_prefix_agree", "min_agree_cover", "excuse_nat",
                "excuse_scorer", "prefix_rule")
# min_prefix_agree rules (versioned; a recorded result without `spec.prefix_rule` was judged by v1):
#   v1 (2026-12-03 and before, DR#27): median over setups of the first divergence of B's stream from A's (None ->
#      the overlap) >= min_prefix_agree. Fires on exact / near-tie flips between two correct bf16 programs (prod1).
#   v2 (GATES v2.11, 2026-12-04): median over setups of the first UNEXCUSED divergence (agreement_cover's
#      first_unexcused: the first token at or after the divergence whose gap to the argmax of its own prefix is >=
#      excuse_nat, i.e. a divergence at a top-2 gap below the noise bar is a tie flip, not an early divergence; None ->
#      the overlap) >= min_prefix_agree. An entry the scorer could not judge keeps its raw first divergence (v1 value:
#      fail closed). Calibrated on pre-prod1 data only (notes/spec-path-parity-handover.md (unpublished), GATES v2.11).
PREFIX_RULES = ("median_first_div_v1", "median_first_unexcused_v2")
# quality keys that act as bars (review 2026-12-04): a non-default value is recorded in bars_overridden
BAR_LIKE_QUALITY_KEYS = ("prefix_rule", "excuse_nat")
PREFIX_RULE_OLD = "median_first_div_v1"


def _db():
    """scripts/tpu/decode_bench.py (same loader as spec_verify_cost: scripts/ is not a package)."""
    name = "ergo_gate_decode_bench"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parent / "decode_bench.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ------------------------------------------------------------------------------------------------ spec / preflight
def _per_ctx(v, key: str, default):
    if isinstance(v, dict):
        return v.get(key, default.get(key) if isinstance(default, dict) else default)
    return v


def resolve(raw: dict, rt=None, spec_cfg=None) -> dict:
    """Gate keys + defaults; per-ctx dicts resolved into `per_ctx[ctx]`. Needs no devices (preflight)."""
    from ergo_tpu.config import SPEC_MAX_K
    sp = {k: raw.get(k, v) for k, v in DEFAULTS.items()}
    prompts = raw.get("speed_prompts") or {}
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("gate.speed_prompts must be {ctx: [[ids], ...]} (scripts/make_spec_speed_prompts.py)")
    unknown = sorted(set(prompts) - set(SPEED_BARS))
    if unknown:
        raise ValueError(f"speed_prompts keys {unknown} have no pre-registered bar (known: {sorted(SPEED_BARS)})")
    ctxs = list(sp["ctx"] or [c for c in CTX_ORDER if c in prompts])
    for c in ctxs:
        if c not in prompts or not prompts[c]:
            raise ValueError(f"ctx {c!r} has no speed_prompts")
    sp["ctx"] = sorted(ctxs, key=CTX_ORDER.index)            # short context first, 32K last (admission-prone)
    sp["gating_ctx"] = [c for c in (sp["gating_ctx"] or []) if c in sp["ctx"]]
    if not sp["gating_ctx"]:
        raise ValueError(f"no gating ctx among {sp['ctx']} (gating_ctx {raw.get('gating_ctx', DEFAULTS['gating_ctx'])})")
    ks = [int(k) for k in sp["ks"]]
    if not ks or len(set(ks)) != len(ks):
        raise ValueError(f"ks must be distinct and non-empty, got {ks}")
    bad = [k for k in ks if not 1 <= k <= SPEC_MAX_K]
    if bad:
        raise ValueError(f"ks {bad} outside [1, SPEC_MAX_K={SPEC_MAX_K}] (K = 8 needs the m=16 MXFP4 tile, §0.6)")
    sp["ks"] = sorted(ks)                                     # ascending: larger K (admission-prone) compiled last
    for key in ("slope_steps", "slope_rounds"):
        v = [int(x) for x in sp[key] or []]
        if v and (len(v) != 2 or v[0] == v[1] or min(v) < 1):
            raise ValueError(f"{key} must be two distinct counts >= 1 (or []), got {v}")
        sp[key] = v
    sp["spec_lanes"] = [int(b) for b in sp["spec_lanes"] or []]
    if sp["rpc_arms"] is not None:
        ra = [int(x) for x in sp["rpc_arms"]]
        if len(ra) < 2 or min(ra) < 1 or len(set(ra)) < 2:
            raise ValueError(f"rpc_arms must list >= 2 distinct n_rounds >= 1 (first = base), got {sp['rpc_arms']}")
        if ra.count(ra[0]) < 2:             # fail fast: rpc_go is INVALID without its B-vs-B control
            raise ValueError(f"rpc_arms must repeat its first value (the B-vs-B must-FAIL control), got {ra}")
        if sp["rounds_per_call"] is not None:
            raise ValueError("rpc_arms and rounds_per_call are exclusive (rpc_arms[0] is the base rounds per call)")
        if sp["spec_lanes"] or sp["profile"]:
            raise ValueError("rpc_arms times b1 groups only: no spec_lanes, no profile")
        sp["rpc_arms"] = ra
    sp["lane_prompt_lens"] = {b: {c: [len(p) for p in ps] for c, ps in v.items()}
                              for b, v in lane_prompts(raw, sp).items()}
    sp["fallback_b"] = None if sp["fallback_b"] is None else int(sp["fallback_b"])
    if sp["prefix_rule"] not in PREFIX_RULES:
        raise ValueError(f"prefix_rule {sp['prefix_rule']!r} unknown (known: {PREFIX_RULES})")
    if sp["profile"]:
        resolve_profile(sp, getattr(spec_cfg, "k", None))
    bars = dict(SPEED_BARS)
    sp["bars_overridden"] = []
    if sp["speed_bars"]:
        for k, v in dict(sp["speed_bars"]).items():
            if k not in SPEED_BARS:
                raise ValueError(f"speed_bars key {k!r} unknown")
            if float(v) != SPEED_BARS[k]:
                sp["bars_overridden"].append(k)
            bars[k] = float(v)
    # the early-divergence / same-text judges' rule and noise bar (GATES v2.11): a non-default value loosens the gating
    # cover AND prefix rules at once -> a bar override (INVALID unless allow_bar_override "TINY", gates.finish)
    for k in BAR_LIKE_QUALITY_KEYS:
        if sp[k] != DEFAULTS[k]:
            sp["bars_overridden"].append(k)
    sp["bars"] = bars
    sp["per_ctx"] = {}
    for c in sp["ctx"]:
        pc = {"n_gen": int(_per_ctx(sp["n_gen"], c, DEFAULTS["n_gen"])),
              "reps": int(_per_ctx(sp["reps"], c, DEFAULTS["reps"])),
              "reps_per_setup": int(_per_ctx(sp["reps_per_setup"], c, DEFAULTS["reps_per_setup"])),
              "prompt_lens": [len(p) for p in prompts[c]]}
        if pc["n_gen"] < 1 or pc["reps"] < 2 or pc["reps_per_setup"] < 1:
            raise ValueError(f"ctx {c}: n_gen >= 1, reps >= 2, reps_per_setup >= 1 needed, got {pc}")
        sp["per_ctx"][c] = pc
    sp["warmups"] = int(sp["warmups"])
    if rt is not None:
        _check_runtime(sp, rt, spec_cfg)
    return sp


MAX_PROMPT_DEPTH = 2     # setups one prompt's text may be decoded over in a timed b-lane group (ml2 / ml2r b2: passed)


def rotation_depth(n: int, b: int, setups: int) -> int:
    """Most timed setups any of n prompts is decoded in when timed setup s (s = 0.., after the post-warmup rewind) puts
    lane j on prompt (s + j) % n (Setup._pi). Only the clean rotation: a retry or room refresh continues the same
    prompt and goes deeper."""
    use = [0] * n
    for s in range(setups):
        for j in range(b):
            use[(s + j) % n] += 1
    return max(use)


def lane_prompts(raw: dict, sp: dict) -> dict[int, dict[str, list[list[int]]]]:
    """gate.speed_prompts_lanes {"<b>": {ctx: [[ids], ...]}} -> {b: {ctx: prompts}} (validated against the resolved
    spec_lanes / gating_ctx[0], the only ctx build_groups times b-lane groups at, and the rotation depth: at most
    MAX_PROMPT_DEPTH setups per prompt over the ceil(reps / reps_per_setup) timed setups). Read by the b-lane groups
    only (build_groups); absent -> {} (every group uses speed_prompts)."""
    lp = raw.get("speed_prompts_lanes")
    if lp is None:
        return {}
    if not isinstance(lp, dict) or not lp:
        raise ValueError("gate.speed_prompts_lanes must be {\"<b>\": {ctx: [[ids], ...]}}")
    out: dict[int, dict[str, list[list[int]]]] = {}
    for bk, per in lp.items():
        b = int(bk)
        if b not in sp["spec_lanes"]:
            raise ValueError(f"speed_prompts_lanes b {b} not in spec_lanes {sp['spec_lanes']} (b1 groups always use "
                             "speed_prompts)")
        if not isinstance(per, dict) or not per:
            raise ValueError(f"speed_prompts_lanes[{bk!r}] must be {{ctx: [[ids], ...]}}")
        out[b] = {}
        for c, ps in per.items():
            if c not in sp["ctx"]:
                raise ValueError(f"speed_prompts_lanes[{bk!r}] ctx {c!r} not among the measured ctx {sp['ctx']}")
            if c != sp["gating_ctx"][0]:
                raise ValueError(f"speed_prompts_lanes[{bk!r}] ctx {c!r}: b-lane groups are timed at gating ctx "
                                 f"{sp['gating_ctx'][0]!r} only, this set would be ignored")
            if not ps or any(not p for p in ps):
                raise ValueError(f"speed_prompts_lanes[{bk!r}][{c!r}] must be non-empty prompts")
            setups = -(-int(_per_ctx(sp["reps"], c, DEFAULTS["reps"]))
                       // int(_per_ctx(sp["reps_per_setup"], c, DEFAULTS["reps_per_setup"])))
            depth = rotation_depth(len(ps), b, setups)
            if depth > MAX_PROMPT_DEPTH:
                raise ValueError(f"speed_prompts_lanes[{bk!r}][{c!r}]: {len(ps)} prompts x {b} lanes x {setups} timed "
                                 f"setups drive a prompt {depth} setups deep (> MAX_PROMPT_DEPTH {MAX_PROMPT_DEPTH}): "
                                 "add prompts")
            out[b][c] = [[int(t) for t in p] for p in ps]
    return out


def profile_key(group: dict, arm: dict) -> str:
    """Profile name of an arm: "<ctx>/<arm>" in the b = 1 group (e.g. "2k/B5", "2k/A"), "<ctx>/b<b>/<arm>" in a
    spec_lanes group (e.g. "2k/b6/B5"). Also the trace dir: <run_dir>/xprof/<key, / -> _>/."""
    return f"{group['ctx']}/{arm['name']}" if group["b"] == 1 else f"{group['name']}/{arm['name']}"


def resolve_profile(sp: dict, launch_k: int | None) -> None:
    """profile_arms -> sp["profile_arms"] (a list). Unset: the A arm and the launch-K B arm of every gating ctx (b = 1).
    A name that cannot match an arm of this plan is refused here, before the weight load (a typo would silently trace
    nothing). b > 1 names need b in spec_lanes and the launch K (that group runs spec only at the launch K)."""
    from ergo_tpu.config import SPEC_MAX_K
    for k in ("profile_calls", "profile_max_bytes", "profile_total_max_bytes", "profile_min_free_bytes"):
        lo = 1 if k == "profile_calls" else 0
        if sp[k] is None and k == "profile_total_max_bytes":       # the only cap that may be off
            continue
        if sp[k] is None or int(sp[k]) < lo:          # None would raise a TypeError after the timed reps
            raise ValueError(f"{k} must be an int >= {lo}, got {sp[k]!r}")
    want = sp["profile_arms"]
    if want is None:
        if launch_k is None:
            raise ValueError("profile_arms unset needs the launch spec.k (or name the arms, e.g. [\"2k/B5\"])")
        if int(launch_k) not in [int(k) for k in sp["ks"]]:
            raise ValueError(f"profile_arms unset traces the launch-K B arm, but launch K {int(launch_k)} is not in ks "
                             f"{sp['ks']}: add it to ks or name profile_arms (e.g. [\"{sp['gating_ctx'][0]}/A\"])")
        want = [f"{c}/{a}" for c in sp["gating_ctx"] for a in ("A", f"B{int(launch_k)}")]
    if not isinstance(want, list) or not want or not all(isinstance(x, str) for x in want):
        raise ValueError(f"profile_arms must be a non-empty list of arm names like \"2k/B5\", got {want!r}")
    names = {f"{c}/{a}" for c in sp["ctx"] for a in ["A", "A2"] + [f"B{k}" for k in sp["ks"]]}
    if sp["gating_ctx"]:
        bk = [int(launch_k)] if launch_k is not None else list(range(1, SPEC_MAX_K + 1))
        names |= {f"{sp['gating_ctx'][0]}/b{b}/{a}" for b in sp["spec_lanes"] for a in ["A"] + [f"B{k}" for k in bk]}
    lost = [x for x in want if x not in names]
    if lost:
        raise ValueError(f"profile_arms {lost} match no arm of this plan (ctx {sp['ctx']}, ks {sp['ks']}, spec_lanes "
                         f"{sp['spec_lanes']}; names look like \"2k/B5\", \"2k/A\", \"2k/b2/B<launch K>\")")
    if len(set(want)) != len(want):
        raise ValueError(f"profile_arms has duplicates: {want}")
    sp["profile_arms"] = list(want)


def _check_runtime(sp: dict, rt, spec_cfg) -> None:
    rpc = int(max(sp["rpc_arms"]) if sp.get("rpc_arms") else
              (sp["rounds_per_call"] or getattr(spec_cfg, "rounds_per_call", 8) or 8))
    spc = int(sp["steps_per_call"] or rt.decode_steps_per_call)
    if spc > rt.decode_steps_per_call or (sp["slope_steps"] and max(sp["slope_steps"]) > rt.decode_steps_per_call):
        raise ValueError(f"steps per call > decode_steps_per_call {rt.decode_steps_per_call}")
    if spec_cfg is not None and (rpc > spec_cfg.rounds_per_call or
                                 (sp["slope_rounds"] and max(sp["slope_rounds"]) > spec_cfg.rounds_per_call)):
        raise ValueError(f"rounds per call > spec.rounds_per_call {spec_cfg.rounds_per_call}")
    for c, pc in sp["per_ctx"].items():
        if pc["n_gen"] < 2 * spc:
            raise ValueError(f"ctx {c}: n_gen {pc['n_gen']} < 2 calls of {spc} steps (the lead call is not timed)")
    n_b = len(sp.get("rpc_arms") or [1]) + int(rpc_prod_needed(sp, spec_cfg))
    n_arms = 2 + len(sp["ks"]) * n_b
    if n_arms > rt.batch_lanes:
        raise ValueError(f"{n_arms} arms (A, A', {len(sp['ks'])} K x {n_b} B arms (rounds per call values"
                         f"{' + the production-executable arm' if rpc_prod_needed(sp, spec_cfg) else ''})) need one "
                         f"lane each > batch_lanes {rt.batch_lanes}")
    for c, pc in sp["per_ctx"].items():
        need = rep_room(sp, pc["n_gen"], max(sp["ks"]), rpc, spc)
        for n in pc["prompt_lens"]:
            if rt.max_seq - 1 - n < need:
                raise ValueError(f"ctx {c}: prompt {n} tokens leaves {rt.max_seq - 1 - n} positions < one rep {need} "
                                 f"(max_seq {rt.max_seq}; shorter prompt or n_gen)")
    fb = sp.get("fallback_b")
    for b in sp["spec_lanes"]:
        if b < 2 or 2 * b > rt.batch_lanes:
            raise ValueError(f"spec_lanes b {b}: needs 2 <= b and 2b <= batch_lanes {rt.batch_lanes}")
        if fb is not None and (int(fb) <= b or int(fb) not in tuple(rt.decode_lane_buckets)
                               or 2 * b + int(fb) > rt.batch_lanes):
            raise ValueError(f"fallback_b {fb} for spec_lanes b {b}: needs b < fallback_b in decode_lane_buckets "
                             f"{tuple(rt.decode_lane_buckets)} and 2b + fallback_b <= batch_lanes {rt.batch_lanes}")


def rpc_prod_needed(sp: dict, spec_cfg) -> bool:
    """track rpc: the B arms run the spec_decode executable compiled at spec.rounds_per_call (>= max rpc_arms); when
    that differs from the base value rpc_arms[0], one more arm per K runs the PRODUCTION-shaped executable (compiled
    at rounds_per_call = rpc_arms[0], called with rpc_arms[0] rounds) in the same rotation (RPC_GO clause 3)."""
    ra = sp.get("rpc_arms")
    if not ra:
        return False
    return spec_cfg is None or int(getattr(spec_cfg, "rounds_per_call", 8) or 8) != int(ra[0])


def rep_room(sp: dict, n_gen: int, k_max: int, rpc: int, spc: int) -> int:
    """Positions one rep may consume on a B lane: n_gen + two calls of overshoot (B runs >= 2 calls) + the tails."""
    spc_r = -(-n_gen // spc) * spc
    tail_b = sum(sp["slope_rounds"]) * (k_max + 1)
    tail_a = sum(sp["slope_steps"])
    return spc_r + 2 * rpc * (k_max + 1) + max(tail_a, tail_b) + 1


def preflight(run: dict) -> None:
    """Before the weight load: spec on, prompts / ks / bars / room against run.runtime."""
    from ergo_tpu.config import SpecConfig
    from ergo_tpu.runtime.worker import runtime_config
    run = run or {}
    if not (run.get("spec") or {}).get("enabled"):
        raise ValueError("spec_speed needs --spec-json '{\"enabled\":true,\"k\":7}'")
    sc = SpecConfig.from_json({k: v for k, v in (run.get("spec") or {}).items()
                               if k in {f.name for f in dataclasses.fields(SpecConfig)}})
    resolve(dict(run.get("gate") or {}), runtime_config(run), sc)


def startup_programs(cfg, spec: dict) -> list[list]:
    """decode[1] + the prefill chunks of every speed prompt + (excuse_scorer on) the score chunks of every text of a
    gating-ctx prompt up to max_seq (the same-text excusal scores B's text; production prefill_chunks (1024,) -> one
    score_1024). spec_decode[b] at the launch K is in the spec startup set already; the other K are gate-only builds,
    compiled lazily in the step."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    rt = cfg.runtime
    keys: set[tuple] = {("decode", 1)}
    for b in [int(x) for x in spec.get("spec_lanes") or []]:
        if b in rt.decode_lane_buckets:
            keys.add(("decode", b))
    fb = spec.get("fallback_b")
    if spec.get("spec_lanes") and fb is not None and int(fb) in rt.decode_lane_buckets:
        keys.add(("decode", int(fb)))
    gating = spec.get("gating_ctx", DEFAULTS["gating_ctx"]) or []
    scorer = bool(spec.get("excuse_scorer", DEFAULTS["excuse_scorer"]))
    for c, ps in (spec.get("speed_prompts") or {}).items():
        for p in ps:
            keys |= {("prefill", c_) for c_, _ in plan_prompt_chunks(len(p), rt)}
            if scorer and c in gating:      # chunk sets repeat with period max(chunks): one period covers them all
                for m in range(len(p) + 1, min(rt.max_seq, len(p) + max(rt.prefill_chunks)) + 1):
                    keys |= {("score", c_) for c_, _ in plan_prompt_chunks(m, rt)}
    for per in (spec.get("speed_prompts_lanes") or {}).values():    # b > 1 groups: prefill only (non-gating)
        for ps in per.values():
            for p in ps:
                keys |= {("prefill", c_) for c_, _ in plan_prompt_chunks(len(p), rt)}
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], k[1]))]


# ------------------------------------------------------------------------------------------------ programs
def _admission_like(e: Exception) -> bool:
    from ergo_tpu.runtime import hlo_checks
    from ergo_tpu.runtime.compile import AdmissionError
    return isinstance(e, (AdmissionError, hlo_checks.HloAdmissionError)) or "RESOURCE_EXHAUSTED" in repr(e)


def spec_program(ctx: dict, K: int, b: int = 1) -> dict:
    """{"cfg", "prog", "call(state, inp) -> (state, out)", "startup", "compile_s"}: spec_decode[b] with spec.k = K.
    The launch K reuses the production program; any other K is built in-process (same weights / state) and compiled
    now with HBM admission (raises on a refusal: the caller records it). Tests monkeypatch this (draft hooks,
    mutants)."""
    from ergo_tpu.runtime import programs as pg
    cfg, ex = ctx["cfg"], ctx["executor"]
    served = getattr(cfg.spec, "all_ks", lambda: (int(cfg.spec.k),))()
    if int(K) in served:            # the launch K, or a spec.k_by_ctx K: the production (startup) program
        prog = ctx["programs"].spec_program(int(K), b)
        startup = getattr(prog, "compiled", None) is not None
        cfg_k = cfg if int(K) == int(cfg.spec.k) else dataclasses.replace(
            cfg, spec=dataclasses.replace(cfg.spec, k=int(K)))
        return {"cfg": cfg_k, "prog": prog, "startup": startup, "compile_s": 0.0,
                "call": lambda st, inp: prog(ex.weights, st, inp)}
    cfg_k = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k=int(K), k_by_ctx=()))
    cfg_k.validate(int(np.prod(ctx["mesh"].devices.shape)))
    progs = ctx["programs"]
    dec = progs.decode[min(cfg.runtime.decode_lane_buckets)]
    t0 = time.perf_counter()
    prog = pg.build_programs(cfg_k, ctx["mesh"], dec.consts, receipts=ctx.get("receipt"),
                             admit=bool(getattr(dec, "admit", True))).spec_decode[b]
    prog.compile(ex.weights, ex.state, pg.abstract_spec_input(cfg_k, ctx["mesh"], b))
    return {"cfg": cfg_k, "prog": prog, "startup": False, "compile_s": round(time.perf_counter() - t0, 2),
            "call": lambda st, inp: prog(ex.weights, st, inp)}


def spec_program_rounds(ctx: dict, kp: dict, rounds: int) -> dict:
    """track rpc: the production-shaped spec_decode[1] of kp's K compiled at spec.rounds_per_call = `rounds` (its
    output buffer rounds x (K+1) tokens, as the production config compiles it), built in-process on the same weights
    / state, with HBM admission (raises on a refusal: the caller records it). Program name suffixed _rpc<rounds> (its
    compile receipt never overwrites the launch program's). Tests may monkeypatch this."""
    from ergo_tpu.runtime import programs as pg
    cfg, ex = ctx["cfg"], ctx["executor"]
    cfg_k = dataclasses.replace(kp["cfg"], spec=dataclasses.replace(kp["cfg"].spec, rounds_per_call=int(rounds)))
    cfg_k.validate(int(np.prod(ctx["mesh"].devices.shape)))
    dec = ctx["programs"].decode[min(cfg.runtime.decode_lane_buckets)]
    t0 = time.perf_counter()
    prog = pg.build_programs(cfg_k, ctx["mesh"], dec.consts, receipts=ctx.get("receipt"),
                             admit=bool(getattr(dec, "admit", True))).spec_decode[1]
    prog.name = f"{prog.name}_rpc{int(rounds)}"
    prog.compile(ex.weights, ex.state, pg.abstract_spec_input(cfg_k, ctx["mesh"], 1))
    return {"cfg": cfg_k, "prog": prog, "startup": False, "compile_s": round(time.perf_counter() - t0, 2),
            "call": lambda st, inp: prog(ex.weights, st, inp)}


def decode_call(ctx: dict, b: int):
    ex, prog = ctx["executor"], ctx["programs"].decode[b]
    return lambda st, inp: prog(ex.weights, st, inp)


# ------------------------------------------------------------------------------------------------ pure stats
def emitted_from_hist(hist) -> int:
    """Tokens a lane emitted over the rounds of a tau histogram (no commit cut): sum over tau of (tau + 1) h[tau]."""
    h = np.asarray(hist, np.int64)
    return int(((np.arange(h.shape[-1]) + 1) * h).sum())


def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token of two streams over their common length (None: identical)."""
    n = min(len(a), len(b))
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    return None


def agree_fraction(a: list[int], b: list[int]) -> float | None:
    """Fraction of positions of the common length where the two streams hold the same token (report)."""
    n = min(len(a), len(b))
    return float(np.mean(np.asarray(a[:n]) == np.asarray(b[:n]))) if n else None


def agreement_cover(first_div: int | None, gaps, n: int, excuse_nat: float) -> dict:
    """Pre-registered same-text rule (review: a spec arm honest for 12 tokens, then accepting every draft, passed the
    median-first-divergence >= 8 check). Over the overlap of n tokens of A's and B's streams of one setup:
      - no divergence: cover 1.0;
      - divergence at d: excused only if B's token there is within `excuse_nat` nat of A's top-1 on the same prefix
        (=> A's top-2 margin < excuse_nat: a near tie, DR#14); after an excused divergence B's own text is judged the
        same way (each B token within `excuse_nat` of the argmax of its prefix). gaps[t] = that gap of B's token t
        (score program on B's text; inf = a token the strict-thinking mask bans);
      - first unexcused divergence u = first t >= d with gaps[t] >= excuse_nat; cover = u / n.
    gaps None (no scorer): the divergence cannot be excused -> u = d, `judged` False (report only)."""
    if not n:
        return {"first_unexcused": None, "cover": None, "judged": False}
    if first_div is None:
        return {"first_unexcused": None, "cover": 1.0, "judged": True}
    if gaps is None:
        return {"first_unexcused": int(first_div), "cover": int(first_div) / n, "judged": False}
    g = np.asarray(gaps, np.float64)[:n]
    bad = [t for t in range(int(first_div), len(g)) if not g[t] < float(excuse_nat)]
    u = bad[0] if bad else None
    return {"first_unexcused": u, "cover": (u if u is not None else n) / n, "judged": True,
            "gap_at_div": float(g[first_div]) if first_div < len(g) else None}


def prefix_value(e: dict, rule: str) -> int | None:
    """The early-divergence value of one divergence entry under `rule` (PREFIX_RULES): v1 = first divergence, v2 =
    first unexcused divergence when the entry was judged by the scorer, else the first divergence (fail closed);
    None in either (no divergence / all excused) -> the overlap `compared`."""
    if rule not in PREFIX_RULES:
        raise ValueError(f"prefix_rule {rule!r} unknown (known: {PREFIX_RULES})")
    d, n = e.get("first_div"), e.get("compared")
    if rule == "median_first_unexcused_v2" and e.get("judged") and d is not None:
        d = e.get("first_unexcused")
    return n if d is None else int(d)


def prefix_median(entries: list[dict], rule: str) -> float | None:
    """Median over the entries (setups x lanes of one arm) of prefix_value."""
    return _med([prefix_value(e, rule) for e in entries])


def prefix_fail(entries: list[dict], rule: str, min_prefix_agree) -> tuple[bool, float | None]:
    """(fails, median): the arm FAILS min_prefix_agree under `rule` when the median is missing or below the bar."""
    if min_prefix_agree is None:
        return False, prefix_median(entries, rule)
    m = prefix_median(entries, rule)
    return (m is None or m < float(min_prefix_agree)), m


def rejudge_prefix(result: dict, rule: str | None = None) -> dict:
    """Re-judge the min_prefix_agree check of a RECORDED spec_speed result (gate JSON, or the divergence-only test
    fixture) under `rule` (default: the rule the run used, `spec.prefix_rule`, absent -> v1). Gating groups decide
    (non-gating groups are listed, never gating). -> {"rule", "fail" (any gating arm fails), "fail_reasons",
    "arms": {group/arm: {"median", "fail", "values", "gating"}}}. Old runs stay judged by their own rule (DR#1); a
    different rule here is information only."""
    spec = result.get("spec") or {}
    used = spec.get("prefix_rule") or PREFIX_RULE_OLD
    rule = rule or used
    bar = spec.get("min_prefix_agree", DEFAULTS["min_prefix_agree"])
    arms, reasons = {}, []
    for g in result.get("groups") or []:
        for arm, dv in (g.get("divergence") or {}).items():
            if not arm.startswith("B"):
                continue
            fails, m = prefix_fail(dv, rule, bar)
            key = f"{g['name']}/{arm}"
            arms[key] = {"median": m, "fail": fails, "values": [prefix_value(e, rule) for e in dv],
                         "gating": bool(g.get("gating"))}
            if fails and g.get("gating"):
                reasons.append(f"{key}: prefix median {m} < {bar} ({rule})")
    return {"rule": rule, "rule_of_run": used, "fail": bool(reasons), "fail_reasons": reasons, "arms": arms}


def score_gaps(ctx: dict, prompt: list[int], toks: list[int], *, thinking_open: bool | None = None) -> np.ndarray:
    """gap of every token of `toks` (generated after `prompt`) = argmax logprob - its logprob on its prefix, from the
    production score program (teacher-forced prefill path, gates.run_score: resets the executor state); a token the
    strict-thinking mask bans in its state -> inf; a position whose unmasked argmax is itself banned (the masked
    argmax is unknown to the score program) -> 0 (not judged). `thinking_open`: the state the window was prefilled
    with (default the serving rule prompt[-1] == ctrl1)."""
    from ergo_tpu.config import CTRL
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime.spec_gates import banned, gap_of, thinking_states
    ids = [int(t) for t in prompt] + [int(t) for t in toks]
    sc = gates.run_score(ctx, ids)
    n, m = len(prompt), len(toks)
    rows = slice(n - 1, n - 1 + m)
    am = np.asarray(sc["argmax"][rows])
    g = gap_of(toks, am, sc["argmax_logprob"][rows], sc["target_logprob"][rows])
    special = ctx.get("mask")
    if special is not None:
        special = np.asarray(special, bool)
        th, tl = thinking_states(toks, int(prompt[-1]) == CTRL["ctrl1"] if thinking_open is None else thinking_open)
        g = np.where(banned(am, th, tl, special), 0.0, g)
        g = np.where(banned(toks, th, tl, special), np.inf, g)
    return g


def _score_ready(ctx: dict, n: int) -> bool:
    """Every score chunk program a text of n tokens needs is compiled already (no live compile)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    sc = getattr(ctx["programs"], "score", None)
    if not isinstance(sc, dict):
        return False
    return all(getattr(dict.get(sc, c), "compiled", None) is not None
               for c, _ in plan_prompt_chunks(n, ctx["cfg"].runtime))


def same_text_entry(ctx: dict, sp: dict, group: dict, prompt: list[int], a: list[int], b: list[int], *,
                    judge: bool, scorer: dict, thinking_open: bool | None = None) -> dict:
    """One (setup, lane) of one arm vs A: first divergence, agreement fraction and, for a spec arm, the excusal of
    agreement_cover (the score program runs only when the streams diverge; gating groups may compile it lazily: their
    score chunks are in the startup set; other groups only use already compiled ones, else report only)."""
    n = min(len(a), len(b))
    d = first_divergence(a, b)
    e: dict[str, Any] = {"first_div": d, "compared": n, "agree_frac": agree_fraction(a, b)}
    if not judge:
        return e
    gaps, why = None, None
    if d is not None and n:
        if not scorer["on"]:
            why = "excuse_scorer off"
        elif scorer["error"]:
            why = scorer["error"]
        elif not (scorer["lazy"] or _score_ready(ctx, len(prompt) + n)):
            why = "score programs not compiled (non-gating group: no live compile)"
        else:
            try:
                gaps = (score_gaps(ctx, prompt, b[:n]) if thinking_open is None else
                        score_gaps(ctx, prompt, b[:n], thinking_open=thinking_open))
                scorer["calls"] += 1
            except Exception as ex:  # noqa: BLE001
                if not _admission_like(ex):
                    raise
                scorer["error"] = why = f"score program: admission: {ex!r}"[:300]
    e.update(agreement_cover(d, gaps, n, float(sp["excuse_nat"])))
    if why:
        e["not_judged"] = why
    return e


def prefix_control_entry(ctx: dict, sp: dict, group: dict, prompt: list[int], a: list[int], scorer: dict) -> dict:
    """Must-FAIL control of the early-divergence judge (first setup of a gating group): a mutant spec stream that
    leaves A's text at token 0 with large gaps (every token id + 1 mod V: off the argmax of its prefix) is judged
    exactly like a B lane (same_text_entry: score program, excuse_nat); the active prefix_rule must FAIL it
    (`failed_as_expected` True; False -> the gate is INVALID).
    Scope (review 2026-12-04): it detects only a divergence whose gap is >= excuse_nat (the scorer is not blind / not
    excusing everything). Divergences to a token within excuse_nat of the argmax (a near-tie bias, e.g. a verify row
    that picks the runner-up whenever the top-2 margin is < 3.8 nat) are excused BY DESIGN and pass v2 at any
    position; that class relies on G-S1 / G-S3 (tests/spec/test_spec_prefix_judge.py pins it)."""
    V = int(ctx["cfg"].model.vocab_size)
    m = [(int(t) + 1) % V for t in a]
    e = same_text_entry(ctx, sp, group, prompt, a, m, judge=True, scorer=scorer)
    fails, med = prefix_fail([e], sp["prefix_rule"], sp["min_prefix_agree"] if sp["min_prefix_agree"] is not None
                             else DEFAULTS["min_prefix_agree"])
    return dict(e, what="A's stream with every token id + 1 (mod V), judged as a spec lane: must FAIL the prefix rule",
                scope=f"detects divergences at a gap >= excuse_nat {sp['excuse_nat']} only (near ties are excused by "
                      "design: G-S1 / G-S3)", rule=sp["prefix_rule"], median=med, failed_as_expected=bool(fails))


def _sha(x) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(x, separators=(",", ":"), default=int).encode()).hexdigest()[:16]


def _med(x) -> float | None:
    x = [float(v) for v in x if v is not None]
    return float(np.median(x)) if x else None


def _rel_iqr(x) -> float | None:
    x = [float(v) for v in x if v is not None]
    if len(x) < 2:
        return None
    q1, m, q3 = np.percentile(x, [25, 50, 75])
    return float((q3 - q1) / m) if m > 0 else None


def _slope(t: dict, ns: list[int]) -> tuple[float | None, float | None]:
    if not ns or any(str(n) not in t for n in ns):
        return None, None
    lo, hi = sorted(ns)
    s = (t[str(hi)] - t[str(lo)]) / (hi - lo)
    return s, t[str(lo)] - lo * s


def arm_summary(arm: dict, kind_ns: list[int]) -> dict:
    """Medians over the valid rep samples of one arm."""
    ss = arm["samples"]
    out: dict[str, Any] = {"n_samples": len(ss)}
    if not ss:
        return out
    mpt = [s["wall_ms"] / s["tokens"] for s in ss if s["tokens"] > 0]
    out.update(ms_per_token=_med(mpt), ms_per_token_rel_iqr=_rel_iqr(mpt),
               tokens=int(sum(s["tokens"] for s in ss)), wall_ms=float(sum(s["wall_ms"] for s in ss)),
               calls=int(sum(s["calls"] for s in ss)), loop_ms_per_token=_med(
                   [s["loop_ms"] / s["tokens"] for s in ss if s["tokens"] > 0]))
    out["tok_s"] = 1000.0 / out["ms_per_token"] if out["ms_per_token"] else None
    sl = [_slope(s["tail"], kind_ns) for s in ss if s.get("tail")]
    if sl:
        out["slope_ms"] = _med([a for a, _ in sl])
        out["slope_rel_iqr"] = _rel_iqr([a for a, _ in sl])
        out["overhead_ms"] = _med([b for _, b in sl])
    if arm["kind"] == "B":
        rounds = int(sum(s["rounds"] for s in ss))
        hist = np.sum([s["hist"] for s in ss], axis=0)
        mpr = [s["wall_ms"] / s["rounds"] for s in ss if s["rounds"] > 0]
        out.update(rounds=rounds, L=(out["tokens"] / rounds / len(arm["lanes"])) if rounds else None,
                   ms_per_round=_med(mpr), ms_per_round_rel_iqr=_rel_iqr(mpr), hist=hist.tolist())
        from ergo_tpu.runtime.spec_gates import acceptance
        out["acceptance"] = acceptance(hist)
        out["L_from_stats"] = out["acceptance"]["L"]
    return out


# ------------------------------------------------------------------------------------------------ device driving
class _GiveUp(RuntimeError):
    pass


class Setup:
    """Every arm's lanes hold the same prompt(s) (prompt index `pidx` cycles per setup; `shift` shortens them after a
    lane stopped). `streams[arm][j]` = tokens emitted on the arm's j-th lane since the prefill, `ids[arm][j]` = the
    ids it was prefilled with.

    No text is timed twice (review: 3 prompts x reps > 6 replayed earlier text): `hist[i]` = prompt i followed by the
    text generated on it in its earlier setups (A's lane); a setup prefills the LAST len(prompt i) tokens of hist[i]
    (same context length, fresh positions of the text), so a prompt reused by the rotation, or re-prefilled because the
    lane ran out of positions, continues where its previous setup stopped. A retry after a lane stopped (stop id) also
    advances, with the stopped arm's text INCLUDING the stop token (a window ending in greedy text before the stop
    would regenerate the same stop; the old one-token-shorter prompt replayed the text before it); a retry after a
    health false resets hist[i] to prompt i and shortens it by `shift` (decode_bench protocol).

    Strict thinking (b > 1 groups, `track_thinking`; ml2-20261204-152720 fix): the speed prompts end with ctrl1 (thinking
    on), so their text is reasoning that the strict-thinking sampler keeps free of special ids (stop ids included)
    until ctrl2 closes it. A continued window ends in generated text, so the serving rule ids[-1] == ctrl1 would prefill
    it with thinking OFF: stop ids become selectable mid-reasoning (text serving can never produce) and a retry
    continues past the stop, still unmasked, into post-stop text that keeps stopping. `think[i]` = the thinking state
    at the end of hist[i] (open after the prompt iff it ended with ctrl1; closed by a generated ctrl2, never reopened:
    sampler.update_thinking); every lane is prefilled with its window's state (`thinking_at`), and the same-text
    scorer judges with it. b1 groups keep the serving rule (byte-identical to the certified b1 protocol)."""

    def __init__(self, ctx: dict, group: dict):
        self.ctx, self.group = ctx, group
        self.shift, self.pidx, self.prefills, self.reps_done = 0, -1, 0, 0
        self.pos: dict[int, int] = {}
        self.streams: dict[str, list[list[int]]] = {}
        self.ids: dict[str, list[list[int]]] = {}
        self.hist: dict[int, list[int]] = {}
        self.gen: dict[int, int] = {}        # tokens generated on prompt i over its earlier setups
        self.prefill_health = True
        self.track_thinking = int(group.get("b", 1)) > 1
        self.think: dict[int, bool] = {}     # strict-thinking state at the end of hist[i] (track_thinking only)
        self.thinking_at: list[bool | None] = []    # per lane j: the thinking state its window was prefilled with
        # report only (retry_detail): generated offset of the first ctrl2 on prompt i, per-lane prefill outcome
        self.ctrl2_at: dict[int, int] = {}
        self.prefill_out: list[dict] = []

    def _pi(self, j: int) -> int:
        return (self.pidx + j) % len(self.group["prompts"])

    def prompt(self, j: int) -> list[int]:
        pi = self._pi(j)
        base = self.group["prompts"][pi]
        win = list(self.hist.get(pi, base))[-len(base):]
        if self.shift and self.track_thinking and pi not in self.hist and len(win) > 1:
            from ergo_tpu.config import CTRL
            if int(win[-1]) == CTRL["ctrl1"]:
                # b > 1 health-false retry on an original thinking prompt: shorten BEFORE its trailing ctrl1, so the
                # prompt still opens the reasoning (dropping ctrl1 would prefill thinking off and, never reopened,
                # leave the stop ids unmasked in all its later continued windows: the ml2 cascade)
                body = win[:-1]
                return body[: max(1, len(body) - self.shift)] + [int(win[-1])]
        return win[: max(1, len(win) - self.shift)]

    def where(self, j: int) -> list[int]:
        """[prompt index, tokens generated on it before this setup, shift] of lane j's current prefill."""
        pi = self._pi(j)
        return [pi, self.gen.get(pi, 0), self.shift]

    def thinking_open(self, j: int) -> bool | None:
        """Strict-thinking state lane j's window is prefilled with: None = the serving rule (ids[-1] == ctrl1, b1
        groups); track_thinking: the prompt's own rule until text was generated on it, then the tracked state."""
        if not self.track_thinking:
            return None
        from ergo_tpu.config import CTRL
        pi = self._pi(j)
        if pi in self.hist:
            return bool(self.think[pi])
        return int(self.prompt(j)[-1]) == CTRL["ctrl1"]

    def advance(self, ref_name: str) -> None:
        """Append the text A generated in this setup to hist (first lane per prompt index): the next setup on these
        prompts starts where this one stopped."""
        from ergo_tpu.config import CTRL
        seen = set()
        for j, st in enumerate(self.streams.get(ref_name) or []):
            pi = self._pi(j)
            if pi in seen or not st:
                continue
            seen.add(pi)
            if pi not in self.ctrl2_at and CTRL["ctrl2"] in [int(t) for t in st]:
                self.ctrl2_at[pi] = self.gen.get(pi, 0) + [int(t) for t in st].index(CTRL["ctrl2"])
            self.hist[pi] = list(self.ids[ref_name][j]) + list(st)
            self.gen[pi] = self.gen.get(pi, 0) + len(st)
            if self.track_thinking:     # decode only closes thinking (ctrl2), never reopens it
                self.think[pi] = bool(self.thinking_at[j]) and CTRL["ctrl2"] not in [int(t) for t in st]
        self.shift = 0

    def restart(self) -> None:
        """Retry after a health false: back to the original prompts (shortened by `shift`)."""
        for j in range(max(len(a["lanes"]) for a in self.group["arms"])):
            self.hist.pop(self._pi(j), None)
            self.gen.pop(self._pi(j), None)
            self.think.pop(self._pi(j), None)
            self.ctrl2_at.pop(self._pi(j), None)

    def rewind(self) -> None:
        """b > 1 after the warmup reps: back to the original prompts (warmup text is never timed, so timing it later
        times no text twice); each prompt's text then lasts one setup longer (2 lanes over 3 prompts drive every
        prompt about twice as deep as b1). `shift` is kept: a warmup that ran on prompts shortened after a health false
        re-prefills those same prompts (not the originals that already failed health), so the timed reps replay
        exactly the warmup text."""
        self.hist, self.gen, self.think, self.ctrl2_at = {}, {}, {}, {}

    def prefill(self, *, next_prompt: bool) -> bool:
        from ergo_tpu.runtime import gates
        from ergo_tpu.runtime import programs as pg
        if next_prompt:
            self.pidx += 1
            self.shift = 0
        S = self.ctx["cfg"].runtime.max_seq
        gates._reset(self.ctx["executor"])
        ok = True
        self.prefill_health = True
        self.pos, self.streams, self.ids = {}, {}, {}
        self.prefill_out = []
        self.thinking_at = [self.thinking_open(j) for j in range(max(len(a["lanes"]) for a in self.group["arms"]))]
        for arm in self.group["arms"]:
            self.streams[arm["name"]] = []
            self.ids[arm["name"]] = []
            for j, ln in enumerate(arm["lanes"]):
                ids = self.prompt(j)
                th = self.thinking_at[j]
                if th is None:
                    out = gates._prefill(self.ctx, ids, ln, max(1, S - len(ids)))
                else:
                    out = gates._prefill(self.ctx, ids, ln, max(1, S - len(ids)), thinking_open=th)
                hl = bool(pg.read_replicated(out.health))
                fn = bool(pg.read_replicated(out.finished))
                self.prefill_health &= hl
                ok &= not fn and hl
                self.prefill_out.append({"arm": arm["name"], "lane": j, "finished": fn, "health": hl})
                self.pos[ln] = len(ids)
                self.ids[arm["name"]].append(ids)
                self.streams[arm["name"]].append([int(pg.read_replicated(out.token))])
        self.prefills += 1
        self.reps_done = 0
        return ok

    def room(self) -> int:
        return self.ctx["cfg"].runtime.max_seq - 1 - max(self.pos.values())

    def retry_records(self, reason: str, arm_name: str | None, fin: list[int] | None) -> list[dict]:
        """Report only (ml2p): what the lanes that forced a retry looked like, read BEFORE the retry moves hist.
        One record per lane: the stopped lanes of `arm_name` on a "lane stopped" retry whose call reported finished
        lanes (`fin`); every lane of the arm on a health false (finish "health") and on any other retry, also a "lane
        stopped" one with no finished lane (a short call / round count) or "spec arm emits no tokens" (finish "other",
        the reason says why); or the lanes whose prefill finished / failed health. Fields: arm, lane, prompt index,
        gen_before (tokens generated on that prompt in earlier setups), stream_len (this setup, prefill token and
        stop token included), depth = gen_before + stream_len, stop token (last token) and finish ("stop_id" /
        "length" / "health"), thinking state the window was prefilled with (tracked for b > 1, the serving rule
        ids[-1] == ctrl1 for b1), ctrl2_at (generated offset on that prompt of its first ctrl2, None = none yet),
        prefill token (first token of the stream) and the window's last 4 ids."""
        from ergo_tpu.config import CTRL, STOP_IDS
        prefill_reason, known = reason.endswith("at prefill"), False
        if prefill_reason:
            lanes = [(o["arm"], o["lane"]) for o in self.prefill_out if o["finished"] or not o["health"]]
        else:
            name = arm_name or ""
            n = len(self.streams.get(name) or [])
            known = bool(fin) and reason.startswith("lane stopped") and "health" not in reason
            lanes = [(name, j) for j in (fin if known else range(n)) if j < n]
        out = []
        for name, j in lanes:
            st = [int(t) for t in self.streams[name][j]]
            ids = self.ids[name][j]
            pi = self._pi(j)
            g0 = self.gen.get(pi, 0)
            th = self.thinking_at[j] if j < len(self.thinking_at) else None
            c2 = self.ctrl2_at.get(pi)
            if c2 is None and CTRL["ctrl2"] in st:
                c2 = g0 + st.index(CTRL["ctrl2"])
            last = st[-1] if st else None
            out.append({"reason": reason, "setup": self.prefills, "pidx": self.pidx, "shift": self.shift,
                        "arm": name, "lane": j, "prompt": pi, "gen_before": g0, "stream_len": len(st),
                        "depth": g0 + len(st), "stop_token": last,
                        "finish": ("health" if "health" in reason else "other" if not prefill_reason and not known
                                   else "stop_id" if last in STOP_IDS else "length"),
                        "thinking_at_prefill": bool(int(ids[-1]) == CTRL["ctrl1"]) if th is None else bool(th),
                        "thinking_rule": "serving" if th is None else "tracked", "ctrl2_at": c2,
                        "prefill_token": st[0] if st else None, "prefill_tail": [int(t) for t in ids[-4:]]})
        return out


def _call(ctx, arm, n: int, setup: Setup) -> dict:
    """One production-shaped call of `arm` (n steps / rounds) on its lanes; timed around call + block (the reads
    follow). -> {ms, tokens, full, health, rounds, hist, consistent, counts}."""
    import jax
    from ergo_tpu.runtime import programs as pg
    ex, mesh, cfg = ctx["executor"], ctx["mesh"], arm["cfg"]
    lanes = arm["call_lanes"]
    if arm["kind"] == "B":
        inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=int(n))
    else:
        inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=int(n))
    t0 = time.perf_counter()
    ex.state, out = arm["call"](ex.state, inp)
    jax.block_until_ready(out)
    ms = (time.perf_counter() - t0) * 1e3
    counts = pg.read_replicated(out.counts)
    toks = pg.read_replicated(out.tokens)
    fin = pg.read_replicated(out.finished)
    health = bool(pg.read_replicated(out.health))
    r: dict[str, Any] = {"ms": ms, "health": health, "tokens": 0, "rounds": 0, "consistent": True}
    full = True
    hist = None
    if arm["kind"] == "B":
        rounds = int(pg.read_replicated(out.rounds))
        stats = pg.read_replicated(out.spec_stats)
        hist = np.zeros(stats.shape[1], np.int64)
        full &= rounds == int(n)
        r["rounds"] = rounds                              # program rounds (each lane ran them all)
        for ln in arm["lanes"]:
            h = stats[ln].astype(np.int64)
            hist += h
            # fail closed bookkeeping: every round of a live lane emits tau + 1 tokens (no commit cut while the lane
            # stays live); its histogram must count exactly the program's rounds
            if bool(fin[ln]):   # stopped mid-round (stop id / length): the commit cut emits <= tau + 1 (engine.py
                # check); the sample is dropped below (full &= not fin), only gross inconsistency is a failure
                if int(counts[ln]) > emitted_from_hist(h) or int(h.sum()) > rounds:
                    r["consistent"] = False
            elif emitted_from_hist(h) != int(counts[ln]) or int(h.sum()) != rounds:
                r["consistent"] = False
    for j, ln in enumerate(arm["lanes"]):
        c = int(counts[ln])
        if arm["kind"] == "A":
            full &= c == int(n)
        full &= not bool(fin[ln])
        r["tokens"] += c
        setup.pos[ln] += c
        setup.streams[arm["name"]][j] += [int(t) for t in toks[ln][:c]]
    r["full"] = bool(full)
    r["hist"] = hist
    r["fin"] = [j for j, ln in enumerate(arm["lanes"]) if bool(fin[ln])]
    return r


def run_arm_rep(ctx, arm, setup: Setup, sp: dict, target: dict[int, int] | None, n_gen: int, rep: int) -> dict:
    """Wall phase + slope tail of one arm in one rep -> sample (or {"invalid": reason})."""
    s: dict[str, Any] = {"rep": rep, "tokens": 0, "wall_ms": 0.0, "calls": 0, "rounds": 0, "health": True,
                         "consistent": True}
    hist = None
    t_loop = time.perf_counter()
    if arm["kind"] == "A":
        n, todo = arm["per_call"], -(-n_gen // arm["per_call"])
        for i in range(todo):
            r = _call(ctx, arm, n, setup)
            s, hist = _acc(s, r, hist, lead=i == 0)
            if not (r["full"] and r["health"]):
                return dict(s, invalid="lane stopped" if r["health"] else "health false", fin=r.get("fin"))
    else:
        guard = 0
        while guard < 2 or any(setup.pos[ln] < target[j] for j, ln in enumerate(arm["lanes"])):
            r = _call(ctx, arm, arm["per_call"], setup)
            s, hist = _acc(s, r, hist, lead=guard == 0)
            guard += 1
            if not (r["full"] and r["health"]):
                return dict(s, invalid="lane stopped" if r["health"] else "health false", fin=r.get("fin"))
            if r["tokens"] == 0 or guard > 4 * n_gen + 4:
                return dict(s, invalid="spec arm emits no tokens")
    s["loop_ms"] = (time.perf_counter() - t_loop) * 1e3
    s["hist"] = hist.tolist() if hist is not None else None
    tail_ns = sp["slope_rounds"] if arm["kind"] == "B" else sp["slope_steps"]
    if tail_ns:
        ns = tail_ns if rep % 2 == 0 else list(reversed(tail_ns))
        t = {}
        for n in ns:
            r = _call(ctx, arm, n, setup)
            s["health"] &= r["health"]
            s["consistent"] &= r["consistent"]
            if not (r["full"] and r["health"]):
                return dict(s, invalid="lane stopped in the slope tail" if r["health"] else "health false",
                            fin=r.get("fin"))
            t[str(n)] = r["ms"]
        s["tail"] = t
    return s


def _acc(s: dict, r: dict, hist, *, lead: bool = False):
    """Add one call to the rep sample. The lead call of an arm-rep (the first after another program ran: a program
    switch the serving loop never makes) is recorded apart (`lead_ms`, `lead_tokens`) and kept out of the wall sums;
    its tokens still advance the lane. Consistency / health cover every call."""
    s["health"] &= r["health"]
    s["consistent"] &= r["consistent"]
    if lead:
        s["lead_ms"], s["lead_tokens"] = r["ms"], r["tokens"]
        return s, hist
    s["tokens"] += r["tokens"]
    s["wall_ms"] += r["ms"]
    s["calls"] += 1
    s["rounds"] += r["rounds"]
    if r["hist"] is not None:
        hist = r["hist"].copy() if hist is None else hist + r["hist"]
    return s, hist


RETRY_DETAIL_PER_GROUP = 60      # report only: an earlier group's retries never crowd out a later group's records


def cap_per_group(records: list[dict], per_group: int) -> list[dict]:
    """The first `per_group` records of each group, in order (retry_detail_total keeps the uncut counts)."""
    seen: dict = {}
    out = []
    for d in records:
        g = d.get("group")
        seen[g] = seen.get(g, 0) + 1
        if seen[g] <= per_group:
            out.append(d)
    return out


def run_group(ctx: dict, group: dict, sp: dict, log: dict) -> None:
    """Warm up and time every arm of one context bucket, interleaved (arm order rotated per rep)."""
    pc = sp["per_ctx"][group["ctx"]]
    n_gen, reps, rps = pc["n_gen"], pc["reps"], pc["reps_per_setup"]
    arms = group["arms"]
    ref = arms[0]                                   # A: the position reference of every B lane
    setup = Setup(ctx, group)
    need = group["room"]
    in_row = 0
    phase = "warmup"                                # report only (retry_detail)
    scorer = group.setdefault("scorer", {"on": bool(sp["excuse_scorer"]), "calls": 0, "error": None,
                                         "lazy": bool(group.get("gating"))})

    def fresh(reason: str | None, *, next_prompt: bool, arm_name: str | None = None,
              fin: list[int] | None = None) -> None:
        nonlocal in_row
        while True:
            if reason is not None:
                in_row += 1
                # report only (ml2p): the forcing lanes, read before the retry moves the text on
                try:
                    recs = setup.retry_records(reason, arm_name, fin)
                except Exception as e:      # noqa: BLE001 - report only: a bad record never costs the step
                    recs = [{"reason": reason, "arm": arm_name, "error": repr(e)[:200]}]
                for d in recs:
                    log.setdefault("retry_detail", []).append(dict(d, group=group["name"], phase=phase,
                                                                   retry=log["setup_retries"] + 1, in_row=in_row))
                if "health" in reason:
                    setup.restart()
                    setup.shift += 1
                else:                       # a lane stopped: continue the text after the stop token
                    setup.advance(arm_name or ref["name"])
                log["setup_retries"] += 1
                log["retry_reasons"].append(f"{group['name']}: {reason}")
                if in_row > sp["max_setup_retries"]:
                    raise _GiveUp(f"group {group['name']}: {in_row - 1} re-prefills in a row without a valid rep "
                                  f"(last: {reason})")
            if setup.prefill(next_prompt=next_prompt):
                if setup.room() < need:
                    raise ValueError(f"group {group['name']}: {setup.room()} positions left < one rep {need}")
                return
            next_prompt = False
            arm_name = None
            fin = None
            reason = "a lane stopped at prefill" if setup.prefill_health else "health false at prefill"

    def close_setup() -> None:
        """Divergence of every arm's stream from A's (same prompt, greedy) for the setup just finished, the agreement
        of each B stream with A's (excusal judged by the score program: same_text_entry), then hist advances."""
        if setup.pidx < 0 or not setup.streams:
            return
        a = setup.streams[ref["name"]]
        for arm in arms[1:]:
            for j, st in enumerate(setup.streams[arm["name"]]):
                e = {"setup": setup.prefills, "prompt": setup.pidx, "lane": j}
                th = setup.thinking_at[j] if j < len(setup.thinking_at) else None
                kw = {} if th is None else {"thinking_open": th}
                e.update(same_text_entry(ctx, sp, group, setup.ids[arm["name"]][j], a[j], st,
                                         judge=arm["kind"] == "B", scorer=scorer, **kw))
                arm["divergence"].append(e)
        if group.get("gating") and "prefix_control" not in group and a and a[0]:
            group["prefix_control"] = prefix_control_entry(ctx, sp, group, setup.ids[ref["name"]][0], a[0], scorer)
        setup.advance(ref["name"])

    def one_rep(rep: int, record: bool) -> bool:
        order = arms[rep % len(arms):] + arms[: rep % len(arms)]
        if rep % 2:                         # reversed on odd reps: every arm follows a different program over reps
            order = order[::-1]
        target = {j: setup.pos[ln] + -(-n_gen // ref["per_call"]) * ref["per_call"]
                  for j, ln in enumerate(ref["lanes"])}
        seg0 = [len(s) for s in setup.streams[ref["name"]]]
        got = {}
        for arm in order:
            s = run_arm_rep(ctx, arm, setup, sp, target if arm["kind"] == "B" else None, n_gen, rep)
            log["health"].append(bool(s["health"]))
            if not s["consistent"]:      # checked on every sample, kept or not: a gross mismatch is a wiring bug
                log["inconsistent"].append(f"{group['name']}/{arm['name']} rep {rep}")
            if "invalid" in s:
                log["invalid_samples"] += 1
                fresh(s["invalid"], next_prompt=False, arm_name=arm["name"], fin=s.get("fin"))
                return False
            got[arm["name"]] = s
        if record:
            # the text segment this rep timed (A's lanes; every arm decodes the same text): key = position in the
            # text of each lane's prompt (prompt index, tokens generated on it before this setup, shift, offset in
            # this setup's stream: a replayed prompt repeats it), text = the tokens themselves (a looping model
            # repeats text at distinct positions)
            toks = [setup.streams[ref["name"]][j][seg0[j]:] for j in range(len(seg0))]
            got[ref["name"]]["segment"] = {"key": _sha([setup.where(j) + [seg0[j]] for j in range(len(seg0))]),
                                           "text": _sha(toks)}
            for arm in arms:
                arm["samples"].append(got[arm["name"]])
        setup.reps_done += 1
        return True

    try:
        fresh(None, next_prompt=True)
        for w in range(sp["warmups"]):
            while not one_rep(w, record=False):
                pass
        phase = "timed"
        if setup.track_thinking and sp["warmups"]:
            # b > 1: the timed reps start on the original prompts again (warmup text is never timed). The warmup
            # reps were valid reps, so the retries-in-a-row count restarts: the timed reps replay the warmup text
            # (greedy) and with it any stop / health retry the warmup already counted (max_setup_retries unchanged).
            in_row = 0
            setup.rewind()
            fresh(None, next_prompt=False)
        rep = 0
        while rep < reps:
            if setup.reps_done >= rps or setup.room() < need:
                close_setup()
                in_row = 0
                fresh(None, next_prompt=setup.reps_done >= rps)
            if one_rep(rep, record=True):
                in_row = 0
                rep += 1
        close_setup()
        if sp["profile"]:
            profile_group(ctx, group, sp, setup, log)
    except _GiveUp as e:
        group["error"] = str(e)
    except Exception as e:  # noqa: BLE001
        if not _admission_like(e):
            raise
        group["error"] = f"admission: {e!r}"[:600]
    group["setup"] = {"shift": setup.shift, "prefills": setup.prefills, "last_prompt": setup.pidx}


def profile_group(ctx: dict, group: dict, sp: dict, setup: Setup, log: dict) -> None:
    """After the group's timed reps (never inside them): `profile_calls` production-shaped calls of every wanted arm
    (A: steps_per_call steps, B: rounds_per_call rounds, as the wall phase calls them) bracketed by jax.profiler via
    decode_bench.trace_calls (same DR#30 caps, exact-path manifest). The calls run on every rank whatever happens to
    the trace; a setup without room for them is re-prefilled first (replicated decision) and the arm is skipped with a
    reason if the re-prefill fails or still leaves no room. Untimed: the speed table never sees these calls, and a
    profile failure never touches the group's timing: an admission-like error of an arm's calls is a `skipped` entry
    (not group["error"]; replicated: the same compile / HBM event on every rank)."""
    want = sp["profile_arms"]
    calls = int(sp["profile_calls"])
    prof = log["profile"]
    for arm in group["arms"]:
        key = profile_key(group, arm)
        if key not in want:
            continue
        need = calls * arm["per_call"] * ((arm["K"] or 0) + 1 if arm["kind"] == "B" else 1)
        try:
            if setup.room() < need:
                if not setup.prefill(next_prompt=False):
                    prof["skipped"].append({"arm": key, "reason": "re-prefill before the profile calls finished or "
                                                                  "was unhealthy: not traced"})
                    continue
                room = setup.room()
                if room < need:
                    prof["skipped"].append({"arm": key, "reason": f"room {room} < {need} positions for "
                                                                  f"{calls} profile calls after a re-prefill "
                                                                  "(max_seq): lower profile_calls"})
                    continue
            _profile_arm(ctx, group, sp, setup, prof, arm, key, calls)
        except Exception as e:  # noqa: BLE001
            if not _admission_like(e):
                raise
            prof["skipped"].append({"arm": key, "reason": f"profile calls not admitted: {e!r}"[:600]})


def _profile_arm(ctx: dict, group: dict, sp: dict, setup: Setup, prof: dict, arm: dict, key: str, calls: int) -> None:
    def run_calls() -> bool:
        ok = True
        for _ in range(calls):
            r = _call(ctx, arm, arm["per_call"], setup)
            ok &= r["full"] and r["health"] and r["consistent"]
        return ok

    _db().trace_calls(ctx, sp, prof, key, run_calls, {
        "group": group["name"], "ctx": group["ctx"], "b": group["b"], "kind": arm["kind"], "K": arm["K"],
        "lanes": len(arm["lanes"]), "calls": calls, "n_steps": arm["per_call"],
        "unit": "round" if arm["kind"] == "B" else "step", "steps": calls * arm["per_call"],
        "slope_ms": None, "module_re": "spec_decode" if arm["kind"] == "B" else "decode"})


# ------------------------------------------------------------------------------------------------ plan
def _arm(name: str, kind: str, lanes: list[int], call, cfg, per_call: int, *, K=None, call_lanes=None) -> dict:
    return {"name": name, "kind": kind, "K": K, "lanes": list(lanes), "call_lanes": list(call_lanes or lanes),
            "call": call, "cfg": cfg, "per_call": int(per_call), "samples": [], "divergence": []}


def build_groups(ctx: dict, sp: dict, kprogs: dict[int, dict], prompts: dict,
                 lane_sets: dict[int, dict] | None = None,
                 pprogs: dict[int, dict] | None = None) -> tuple[list[dict], list[str]]:
    """b1 groups per ctx on speed_prompts[ctx]; b-lane groups on lane_sets[b][ctx] (gate.speed_prompts_lanes) when
    given, else on speed_prompts[ctx]. `pprogs` (track rpc): {K: production-shaped program (spec_program_rounds)}
    -> one more arm B<K>r<base>p per K, called with the base n_rounds."""
    cfg = ctx["cfg"]
    rt = cfg.runtime
    ra = sp.get("rpc_arms")
    rpc = int(ra[0] if ra else (sp["rounds_per_call"] or cfg.spec.rounds_per_call))
    spc = int(sp["steps_per_call"] or rt.decode_steps_per_call)
    notes = []
    groups = []
    ks = [k for k in sp["ks"] if k in kprogs]
    for c in sp["ctx"]:
        arms = [_arm("A", "A", [0], decode_call(ctx, 1), cfg, spc), _arm("A2", "A", [1], decode_call(ctx, 1), cfg, spc)]
        for k in ks:
            if not ra:
                arms.append(_arm(f"B{k}", "B", [len(arms)], kprogs[k]["call"], kprogs[k]["cfg"], rpc, K=k))
                continue
            seen: collections.Counter = collections.Counter()
            for j, r in enumerate(ra):          # track rpc: one arm per n_rounds, same executable (runtime input)
                seen[r] += 1
                a = _arm(f"B{k}r{r}" + (f"_{seen[r]}" if seen[r] > 1 else ""), "B", [len(arms)], kprogs[k]["call"],
                         kprogs[k]["cfg"], r, K=k)
                a.update(rpc=int(r), rpc_base=j == 0, rpc_control=j > 0 and r == ra[0], rpc_prod=False)
                arms.append(a)
            if k in (pprogs or {}):             # the production-shaped executable at the base n_rounds
                a = _arm(f"B{k}r{ra[0]}p", "B", [len(arms)], pprogs[k]["call"], pprogs[k]["cfg"], ra[0], K=k)
                a.update(rpc=int(ra[0]), rpc_base=False, rpc_control=False, rpc_prod=True)
                arms.append(a)
        groups.append({"name": f"{c}/b1", "ctx": c, "b": 1, "prompts": prompts[c], "arms": arms,
                       "gating": c in sp["gating_ctx"], "room": rep_room(sp, sp["per_ctx"][c]["n_gen"],
                                                                         max(ks or [1]), max(ra or [rpc]), spc)})
    for b in sp["spec_lanes"]:
        if b not in tuple(cfg.spec.lane_buckets) or b not in tuple(rt.decode_lane_buckets):
            notes.append(f"spec_lanes b={b}: needs b in spec.lane_buckets {tuple(cfg.spec.lane_buckets)} AND in "
                         f"runtime.decode_lane_buckets {tuple(rt.decode_lane_buckets)} (an A bucket > b would decode "
                         "the other arms' live lanes): not timed")
            continue
        c = sp["gating_ctx"][0]
        ps = (lane_sets or {}).get(b, {}).get(c) or prompts[c]
        # the K the engine runs for b live lanes at this bucket's context (k_by_ctx capped by k_by_lanes; the launch
        # K without tables), from the startup program set
        k_of = getattr(cfg.spec, "k_call", None)
        K = int(k_of(b, max(len(p) for p in ps))) if k_of else int(cfg.spec.k)
        cfg_k = cfg if K == int(cfg.spec.k) else dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k=K))
        ex = ctx["executor"]
        prog = ctx["programs"].spec_program(K, b)
        arms = [_arm("A", "A", list(range(b)), decode_call(ctx, b), cfg, spc),
                _arm(f"B{K}", "B", list(range(b, 2 * b)), lambda st, inp, p=prog: p(ex.weights, st, inp), cfg_k, rpc,
                     K=K)]
        fb = sp.get("fallback_b")
        if fb is not None:
            # today's path for b live greedy lanes: decode[fallback_b] over the b lanes + never-prefilled pad lanes
            lanes_f = list(range(2 * b, 3 * b))
            arms.append(_arm("F", "A", lanes_f, decode_call(ctx, int(fb)), cfg, spc,
                             call_lanes=lanes_f + list(range(3 * b, 2 * b + int(fb)))))
        groups.append({"name": f"{c}/b{b}", "ctx": c, "b": b, "prompts": ps, "arms": arms, "gating": False,
                       "room": rep_room(sp, sp["per_ctx"][c]["n_gen"], K, rpc, spc)})
    if not sp["spec_lanes"]:
        notes.append(f"b > 1 spec not timed: launch spec.lane_buckets {tuple(cfg.spec.lane_buckets)}, max_lanes "
                     f"{cfg.spec.max_lanes} (the engine runs spec only while <= max_lanes lanes are live); set "
                     "gate.spec_lanes with a matching spec.lane_buckets / decode bucket to time it")
    return groups, notes


# ------------------------------------------------------------------------------------------------ verdict
def group_table(group: dict, sp: dict) -> dict:
    """Per arm summaries + per K speedups / break-even of one group."""
    arms = {a["name"]: a for a in group["arms"]}
    summ = {n: arm_summary(a, sp["slope_rounds"] if a["kind"] == "B" else sp["slope_steps"]) for n, a in arms.items()}
    A = summ["A"]
    rows = []
    for a in group["arms"]:
        if a["kind"] != "B":
            continue
        B = summ[a["name"]]
        row: dict[str, Any] = {"K": a["K"], "arm": a["name"], "lanes": len(a["lanes"]),
                               "rounds_per_call": a.get("per_call")}
        if "rpc" in a:
            row.update(rpc_base=a["rpc_base"], rpc_control=a["rpc_control"], rpc_prod=a.get("rpc_prod", False))
        if not B.get("n_samples") or not A.get("n_samples"):
            rows.append(dict(row, error="no samples"))
            continue
        bl = len(a["lanes"])
        # ms per token = the arm's wall ms over the tokens of all its lanes (tok/s = aggregate over the b lanes)
        a_ms, b_ms = A["ms_per_token"], B["ms_per_token"]
        paired = []
        by_rep = {s["rep"]: s for s in a["samples"]}
        for s in arms["A"]["samples"]:
            t = by_rep.get(s["rep"])
            if t and t["tokens"] and s["tokens"]:
                paired.append((s["wall_ms"] / s["tokens"]) / (t["wall_ms"] / t["tokens"]))
        divs = [d["first_div"] for d in a["divergence"]]
        comp = [d["compared"] for d in a["divergence"]]
        row.update(
            L=B.get("L"), L_from_stats=B.get("L_from_stats"), rounds=B.get("rounds"), tokens=B.get("tokens"),
            accepted_per_round=(B["L"] - 1.0) if B.get("L") else None,
            by_position=(B.get("acceptance") or {}).get("by_position"),
            A_ms_per_token=a_ms, B_ms_per_token=b_ms, A_tok_s=A.get("tok_s"), B_tok_s=B.get("tok_s"),
            A_tok_s_per_lane=(A.get("tok_s") or 0) / bl, B_tok_s_per_lane=(B.get("tok_s") or 0) / bl,
            speedup=(a_ms / b_ms) if (a_ms and b_ms) else None,
            speedup_paired_median=_med(paired), speedup_paired_q25=(float(np.percentile(paired, 25)) if paired
                                                                    else None),
            B_ms_per_round_wall=B.get("ms_per_round"), B_ms_per_round_slope=B.get("slope_ms"),
            B_overhead_ms=B.get("overhead_ms"), A_ms_per_step_slope=A.get("slope_ms"),
            A_kind="spec-enabled ordinary decode (decode[1] of the spec launch: also writes the draft context)",
            spec_off_ref_ms=float(sp["spec_off_ref_ms"]),
            A_vs_spec_off_ref_ms=(A["slope_ms"] - float(sp["spec_off_ref_ms"])) if A.get("slope_ms") is not None
            else None,
            A_overhead_ms=A.get("overhead_ms"),
            draft_ms="not separable in-program (draft + verify + accept + context in one while_loop); verify-only "
                     "cost = decode_bench R=K+1 arm",
            first_divergence=divs, first_divergence_median=_med([d if d is not None else c
                                                                 for d, c in zip(divs, comp)]))
        dv = a["divergence"]
        row.update(prefix_rule=sp["prefix_rule"], prefix_values=[prefix_value(d, sp["prefix_rule"]) for d in dv],
                   prefix_median=prefix_median(dv, sp["prefix_rule"]),
                   first_unexcused_median=prefix_median(dv, "median_first_unexcused_v2"))
        row.update(agree_frac=[d.get("agree_frac") for d in dv], agree_frac_median=_med(
                   [d.get("agree_frac") for d in dv]), agree_cover=[d.get("cover") for d in dv],
                   agree_cover_median=_med([d.get("cover") for d in dv]),
                   agree_judged=bool(dv) and all(d.get("judged") for d in dv),
                   agree_not_judged=sorted({d["not_judged"] for d in dv if d.get("not_judged")}))
        if row["B_ms_per_round_slope"] and row["A_ms_per_step_slope"] and B.get("L"):
            row["verify_round_cost_ratio"] = row["B_ms_per_round_slope"] / row["A_ms_per_step_slope"]
            row["speedup_device"] = row["A_ms_per_step_slope"] / (row["B_ms_per_round_slope"] / B["L"])
        # break-even L on wall clock: spec wins iff L > (B wall ms per round) / (A wall ms per token), per lane: a
        # round of a b-lane call emits L tokens on each lane, a decode[b] step one per lane, and a_ms is the
        # aggregate ms per token (step ms / b), so the per-lane break-even (the engine's EMA of L) is
        # B_ms_per_round / (a_ms * b) (== the b1 formula at b = 1)
        if row["B_ms_per_round_wall"] and a_ms:
            row["break_even_L_wall"] = row["B_ms_per_round_wall"] / (a_ms * bl)
        F = summ.get("F")
        if F is not None:                   # track multilane-spec: vs today's fallback decode[fallback_b]
            f_ms = F.get("ms_per_token")
            row.update(F_ms_per_token=f_ms, F_tok_s=F.get("tok_s"),
                       speedup_vs_fallback=(f_ms / b_ms) if (f_ms and b_ms) else None,
                       A_vs_fallback=(f_ms / a_ms) if (f_ms and a_ms) else None)
        rows.append(row)
    segs = [s["segment"] for s in group["arms"][0]["samples"] if s.get("segment")]
    seg = {"timed": len(segs), "distinct": len({x["key"] for x in segs}),
           "distinct_text": len({x["text"] for x in segs})}
    return {"arms": summ, "rows": rows, "segments": seg}


def group_checks(group: dict, tab: dict, sp: dict) -> tuple[list[str], list[str]]:
    """(invalid reasons, fail reasons) of one group."""
    inv, fail = [], []
    if group.get("error"):
        inv.append(group["error"])
    pc = sp["per_ctx"][group["ctx"]]
    for a in group["arms"]:
        n = len(a["samples"])
        if n != pc["reps"]:
            inv.append(f"{group['name']}/{a['name']}: {n} samples != reps {pc['reps']}")
    summ = tab["arms"]
    a1, a2 = summ.get("A", {}), summ.get("A2")
    db = _db()
    if a2 is not None:
        aa = db.rel_spread(a1.get("ms_per_token"), a2.get("ms_per_token"))
    else:                                   # b > 1 groups: even vs odd reps of A
        sl = [s["wall_ms"] / s["tokens"] for s in group["arms"][0]["samples"] if s["tokens"]]
        aa = db.rel_spread(_med(sl[0::2]), _med(sl[1::2])) if len(sl) >= 2 else None
    tab["aa_spread"] = aa
    if sp["max_aa_spread"] is not None and (aa is None or aa > float(sp["max_aa_spread"])):
        inv.append(f"{group['name']}: A-vs-A spread {aa} > {sp['max_aa_spread']}")
    if sp["max_rel_iqr"] is not None:
        for name, s in summ.items():
            key = "ms_per_round_rel_iqr" if name.startswith("B") else "ms_per_token_rel_iqr"
            ri = s.get(key)
            if s.get("n_samples") and (ri is None or ri >= float(sp["max_rel_iqr"])):
                inv.append(f"{group['name']}/{name}: {key} {ri} >= {sp['max_rel_iqr']}")
    for row in tab["rows"]:
        if row.get("error"):
            inv.append(f"{group['name']}/{row['arm']}: {row['error']}")
            continue
        # two independent readings of L: emitted / rounds (counts + the program's `rounds`) and the tau histogram
        if row["L"] is None or row["L_from_stats"] is None or abs(row["L"] - row["L_from_stats"]) > 1e-3:
            fail.append(f"{group['name']}/{row['arm']}: L from counts {row['L']} != L from spec_stats "
                        f"{row['L_from_stats']}")
        arm = next(a for a in group["arms"] if a["name"] == row["arm"])
        bad, m = prefix_fail(arm["divergence"], sp["prefix_rule"], sp["min_prefix_agree"])
        if bad:
            what = ("first divergence" if sp["prefix_rule"] == PREFIX_RULE_OLD else
                    f"first divergence not excused by a near tie < {sp['excuse_nat']} nat")
            fail.append(f"{group['name']}/{row['arm']}: spec stream leaves the ordinary greedy stream at median token "
                        f"{m} < {sp['min_prefix_agree']} ({what}, {sp['prefix_rule']}; DR#27: speed of a different "
                        "output)")
        cv = row.get("agree_cover_median")
        if sp["min_agree_cover"] is not None and row.get("agree_judged"):
            if cv is None or cv < float(sp["min_agree_cover"]):
                fail.append(f"{group['name']}/{row['arm']}: spec stream agrees with the ordinary greedy stream (up to "
                            f"the first divergence not excused by a near tie < {sp['excuse_nat']} nat) over a median "
                            f"{cv} of the overlap < {sp['min_agree_cover']} (spec emits other tokens)")
        elif sp["min_agree_cover"] is not None:
            row["agree_report_only"] = (f"divergence not judged ({row.get('agree_not_judged')}): agreement cover is "
                                        "report-only for this arm")
    return inv, fail


def verdict(groups: list[dict], tabs: dict, sp: dict, spec_cfg=None) -> dict:
    out: dict[str, Any] = {"bars": sp["bars"], "by_ctx": {}}
    for g in groups:
        if g["b"] != 1:
            continue
        c = g["ctx"]
        rows = [r for r in tabs[g["name"]]["rows"] if r.get("speedup") is not None and r.get("rpc_base", True)]
        best = max(rows, key=lambda r: r["speedup"]) if rows else None
        bar = float(sp["bars"][c])
        e = {"bar": bar, "status": g.get("status"), "speedups": {r["K"]: r["speedup"] for r in rows},
             "best_k": best["K"] if best else None, "best_speedup": best["speedup"] if best else None,
             "pass": bool(best and best["speedup"] >= bar), "break_even_L_wall": best.get("break_even_L_wall")
             if best else None, "break_even_by_k": {r["K"]: r.get("break_even_L_wall") for r in rows}, "L": best.get("L") if best else None, "ctx_len": max(len(p) for p in g["prompts"])}
        if e["status"] == "INVALID":          # no verdict from a bucket that failed its quality checks
            e["pass"] = None
        e["auto_off"] = None if e["pass"] is None else not e["pass"]
        out["by_ctx"][c] = e
    gate = [out["by_ctx"][c] for c in sp["gating_ctx"] if c in out["by_ctx"]]
    out["ship_k"] = gate[0]["best_k"] if gate and gate[0]["pass"] else None
    # report only (interpretation rule, notes/spec-speed-handover.md (unpublished)): the headline is the best K's spec wall tok/s
    # against the spec-OFF ordinary decode reference (1000 / spec_off_ref_ms), not against A (spec-enabled decode)
    g0 = sp["gating_ctx"][0]
    hb = next((g for g in groups if g["b"] == 1 and g["ctx"] == g0), None)
    bk = (out["by_ctx"].get(g0) or {}).get("best_k")
    brow = next((r for r in tabs[hb["name"]]["rows"] if r.get("K") == bk and r.get("rpc_base", True)), None) \
        if hb and bk is not None else None
    ref = float(sp["spec_off_ref_ms"])
    out["headline"] = {"group": hb["name"] if hb else None, "K": bk, "B_tok_s": brow.get("B_tok_s") if brow else None,
                       "spec_off_ref_tok_s": 1000.0 / ref if ref > 0 else None,
                       "A_tok_s_spec_enabled": brow.get("A_tok_s") if brow else None}
    out["multilane"] = {g["name"]: multilane_go(g, tabs[g["name"]], spec_cfg) for g in groups if g["b"] > 1}
    if sp.get("rpc_arms"):
        out["rpc"] = {g["name"]: rpc_go(g, tabs[g["name"]]) for g in groups if g["b"] == 1}
    return out


def rpc_go(group: dict, tab: dict) -> dict:
    """track rpc: the pre-registered RPC_GO evaluation of one b1 group, per K (report only: the gate's ok stays the
    G-S6 rule read on the base arm, but in an rpc run the group status it uses covers EVERY arm). Judged on wall ms per
    ROUND (L-free: arms with different n_rounds time different token subsets of the same greedy text, so tok/s mixes
    in the subset's L; gain_tok_s and L_ratio are reported next to it). -> {"rule", "group_status", "by_k": {K:
    {"status": GO / NO-GO / INVALID, "choice": n_rounds or None, "margin", "aa_spread", "bb_spread",
    "bb_spread_tok", "prod", "exe_confound", "stop_retries", "arms": {name: gains, clauses, go}, "invalid": [..]}}}."""
    db = _db()
    summ = tab["arms"]
    out: dict[str, Any] = {"rule": dict(RPC_GO), "group_status": group.get("status"), "by_k": {}}
    stops = group.get("stop_retries")
    for K in sorted({a["K"] for a in group["arms"] if "rpc" in a}):
        arms = [a for a in group["arms"] if a.get("K") == K and "rpc" in a]
        base = next(a for a in arms if a["rpc_base"])
        prod = next((a for a in arms if a.get("rpc_prod")), None)
        b_s = summ.get(base["name"]) or {}
        p_s = (summ.get(prod["name"]) or {}) if prod is not None else {}
        e: dict[str, Any] = {"base": base["name"], "base_rounds": base["rpc"], "arms": {}, "status": None,
                             "choice": None, "invalid": [], "stop_retries": stops,
                             "prod": prod["name"] if prod is not None else None,
                             "prod_needed": bool(group.get("rpc_prod_needed", prod is not None))}
        ctl = [a for a in arms if a["rpc_control"]]
        bb = [db.rel_spread(b_s.get("ms_per_round"), (summ.get(a["name"]) or {}).get("ms_per_round")) for a in ctl]
        bbt = [db.rel_spread(b_s.get("ms_per_token"), (summ.get(a["name"]) or {}).get("ms_per_token")) for a in ctl]
        aa = tab.get("aa_spread")
        m = max([RPC_GO["margin"]] + [RPC_GO["aa_mult"] * x for x in bb + bbt + [aa] if x is not None])
        e.update(bb_spread=max(bb) if bb and None not in bb else None,
                 bb_spread_tok=max(bbt) if bbt and None not in bbt else None, aa_spread=aa, margin=m)
        # report only: how much faster (> 0) the base arm's executable runs than the production-shaped one at the
        # same n_rounds (the disclosed output-buffer confound; clause 3 guards the verdict against it)
        e["exe_confound"] = (p_s["ms_per_round"] / b_s["ms_per_round"] - 1.0
                             if p_s.get("ms_per_round") and b_s.get("ms_per_round") else None)
        if not ctl:
            e["invalid"].append("no repeated-base control arm (rpc_arms must repeat its first value)")
        elif None in bb:
            e["invalid"].append("B-vs-B control spread unavailable (no samples)")
        if e["prod_needed"] and not p_s.get("ms_per_round"):
            e["invalid"].append("production-executable arm unavailable (not admitted / no samples): clause 3 cannot be "
                                "judged")
        if stops is not None and stops > RPC_GO["max_stop_retries"]:
            e["invalid"].append(f"{stops} stop re-prefills in the group > {RPC_GO['max_stop_retries']} (post-stop "
                                "text timed)")

        def per_rep_round(ref: dict, t: dict) -> float | None:
            return ((ref["wall_ms"] / ref["rounds"]) / (t["wall_ms"] / t["rounds"])
                    if ref.get("rounds") and t.get("rounds") and t["wall_ms"] > 0 else None)

        by_rep = {s["rep"]: s for s in base["samples"]}
        for a in arms:
            if a is base or a is prod:
                continue
            s = summ.get(a["name"]) or {}
            r: dict[str, Any] = {"rounds": a["rpc"], "control": a["rpc_control"], "tok_s": s.get("tok_s"),
                                 "ms_per_token": s.get("ms_per_token"), "ms_per_round": s.get("ms_per_round"),
                                 "L": s.get("L"), "overhead_ms": s.get("overhead_ms"), "slope_ms": s.get("slope_ms")}
            # per rep: base ms/round over this arm's ms/round (> 1: the arm's rounds are cheaper)
            paired = [x for x in (per_rep_round(by_rep[t["rep"]], t) for t in a["samples"] if t["rep"] in by_rep)
                      if x is not None]
            if b_s.get("ms_per_round") and s.get("ms_per_round") and b_s.get("ms_per_token") and s.get("ms_per_token"):
                r.update(gain_round=b_s["ms_per_round"] / s["ms_per_round"] - 1.0,
                         gain_tok_s=b_s["ms_per_token"] / s["ms_per_token"] - 1.0,
                         L_ratio=(s["L"] / b_s["L"]) if (s.get("L") and b_s.get("L")) else None,
                         paired_q25=float(np.percentile(paired, 25)) if paired else None,
                         gain_round_vs_prod=(p_s["ms_per_round"] / s["ms_per_round"] - 1.0
                                             if p_s.get("ms_per_round") else None))
                vs_prod = r["gain_round_vs_prod"] if e["prod_needed"] else r["gain_round"]
                r["clauses"] = {"gain_round": r["gain_round"] >= m,
                                "paired_q25": r["paired_q25"] is not None and r["paired_q25"] >= 1.0,
                                "vs_prod": vs_prod is not None and vs_prod >= m,
                                "group_pass": group.get("status") == "PASS"}
                r["go"] = all(r["clauses"].values())
            else:
                r.update(go=False, error="no samples")
            # report only: the gain the base arm's slope tail predicts (per-call overhead oh spread over n rounds
            # instead of the base rounds): (oh / n_base - oh / n) / (slope + oh / n_base)
            oh, sl = b_s.get("overhead_ms"), b_s.get("slope_ms")
            if oh is not None and sl:
                r["predicted_gain_round"] = (oh / base["rpc"] - oh / a["rpc"]) / (sl + oh / base["rpc"])
            e["arms"][a["name"]] = r
            if a["rpc_control"]:
                big = [f"{k} {abs(r[k]):.4f}" for k in ("gain_round", "gain_tok_s")
                       if r.get(k) is not None and abs(r[k]) >= RPC_GO["margin"]]
                if big:
                    e["invalid"].append(f"must-FAIL control {a['name']} (same n_rounds as the base) |{', '.join(big)}| "
                                        f">= floor {RPC_GO['margin']}: the A/B cannot resolve the effect")
        if group.get("status") == "INVALID":
            e["invalid"].append("group INVALID")
        go = [r for r in e["arms"].values() if r.get("go") and not r["control"]]
        if e["invalid"]:
            e["status"] = "INVALID"
        elif go:
            best = max(r["gain_round"] for r in go)
            e["choice"] = min(r["rounds"] for r in go if r["gain_round"] >= best - RPC_GO["tie_pp"])
            e["status"] = "GO"
        else:
            e["status"] = "NO-GO"
        out["by_k"][K] = e
    return out


# track multilane-spec GO rule, pre-registered 2026-12-04 before any multi-lane TPU data
# (notes/multilane-spec-handover.md (unpublished)). Aggregate tok/s of spec_decode[b] at the served K over the b lanes:
#   G1  >= MULTILANE_BARS["vs_decode_b"] x decode[b] (A; ratio of medians) AND the paired per-rep q25 >= 1.0
#   G2  >= MULTILANE_BARS["vs_fallback"] x today's fallback decode[fallback_b] (F)
#   decode[b] alone (the preset's b2 bucket) is worth keeping iff A / F >= MULTILANE_BARS["decode_b_vs_fallback"]
#   G3  (review fix, pre-registered before TPU data) the auto-off table the engine uses for that bucket covers the
#       measurement: measured per-lane break_even_L_wall <= spec.break_even_at(ctx, b) (break_even_by_lanes[b]); a
#       config without auto-off (break_even and break_even_by_lanes ()) -> None (no verdict)
# with the group's own quality checks PASS (same-text cover, L == spec_stats, A-vs-A spread, rel IQR). Report only
# here (the gate's ok stays the b1 G-S6 rule); G-S1 multi-lane (spec_greedy spec_lanes) and the HBM SUM are read
# separately (handover).
MULTILANE_BARS = {"vs_decode_b": 1.2, "vs_fallback": 1.5, "decode_b_vs_fallback": 1.05}


def multilane_go(group: dict, tab: dict, spec_cfg=None) -> dict:
    """Report-only GO evaluation of one spec_lanes group against MULTILANE_BARS (+ G3 against spec_cfg)."""
    row = next((r for r in tab["rows"] if r.get("speedup") is not None), None)
    st = group.get("status")
    g = (lambda k: row.get(k)) if row else (lambda k: None)
    e: dict[str, Any] = {"bars": dict(MULTILANE_BARS), "status": st, "b": group["b"], "K": g("K"),
                         "B_tok_s": g("B_tok_s"), "A_tok_s": g("A_tok_s"), "F_tok_s": g("F_tok_s"),
                         "vs_decode_b": g("speedup"), "vs_decode_b_paired_q25": g("speedup_paired_q25"),
                         "vs_fallback": g("speedup_vs_fallback"), "decode_b_vs_fallback": g("A_vs_fallback"),
                         "break_even_L_wall": g("break_even_L_wall"), "L": g("L")}
    ctx_len = max((len(p) for p in group.get("prompts") or []), default=None)
    has_be = spec_cfg is not None and bool(spec_cfg.break_even or spec_cfg.break_even_by_lanes)
    e["ctx_len"] = ctx_len
    e["break_even_cfg"] = (float(spec_cfg.break_even_at(ctx_len, group["b"]))
                           if has_be and ctx_len is not None else None)
    if row is None or st != "PASS":
        e.update(g1=None, g2=None, g3=None, decode_b_keep=None, go=None,
                 why="no spec row" if row is None else f"group status {st}: no verdict")
        return e
    e["g1"] = bool(e["vs_decode_b"] >= MULTILANE_BARS["vs_decode_b"]
                   and (e["vs_decode_b_paired_q25"] or 0.0) >= 1.0)
    e["g2"] = None if e["vs_fallback"] is None else bool(e["vs_fallback"] >= MULTILANE_BARS["vs_fallback"])
    e["decode_b_keep"] = None if e["decode_b_vs_fallback"] is None else bool(
        e["decode_b_vs_fallback"] >= MULTILANE_BARS["decode_b_vs_fallback"])
    meas = e["break_even_L_wall"]
    e["g3"] = None if (e["break_even_cfg"] is None or meas is None) else bool(meas <= e["break_even_cfg"])
    e["go"] = None if (e["g2"] is None or e["g3"] is None) else bool(e["g1"] and e["g2"] and e["g3"])
    if e["g3"] is False:      # pre-registered remedy (handover rule 6): host-side table record, then re-evaluate
        e["why"] = (f"G3: measured break_even_L_wall {meas:.4f} > configured {e['break_even_cfg']:.4f} for bucket "
                    f"{group['b']}: record break_even_by_lanes[{group['b']}] = measured rounded UP to 3 dp")
        e["break_even_record"] = math.ceil(meas * 1000.0) / 1000.0
    return e


def break_even_table(v: dict, max_seq: int) -> list:
    """SpecConfig.break_even form ((ctx_max, L_break_even), ...) from the measured buckets [M at the measured ctx,
    E between]: bucket upper edge = the next bucket's measured context (the last: max_seq)."""
    rows = sorted(((e["ctx_len"], e["break_even_L_wall"]) for e in v["by_ctx"].values()
                   if e.get("break_even_L_wall") is not None and e.get("status") != "INVALID"), key=lambda x: x[0])
    out = []
    for i, (n, be) in enumerate(rows):
        hi = rows[i + 1][0] if i + 1 < len(rows) else max_seq
        out.append([int(hi), round(float(be), 3)])
    return out


def k_ctx_check(v: dict, spec_cfg) -> dict:
    """Report only (track spec-k-ctx; no bar, DR#1): per measured ctx bucket, the K the launch config serves there
    (spec.k_at(ctx_len); spec.k without k_by_ctx) vs the measured best K, the served K's speedup / the best one, and
    the configured break-even (spec.break_even_at) vs the measured wall break-even of the served K. `agrees` = the
    served K is the measured best and the configured break-even is >= the measured one (conservative auto-off)."""
    out = {}
    for c, e in (v.get("by_ctx") or {}).items():
        n = e.get("ctx_len")
        if n is None:
            continue
        served = int(spec_cfg.k_at(n)) if hasattr(spec_cfg, "k_at") else int(spec_cfg.k)
        sps = e.get("speedups") or {}
        best = e.get("best_speedup")
        be_cfg = float(spec_cfg.break_even_at(n)) if spec_cfg.break_even else None
        be_meas = (e.get("break_even_by_k") or {}).get(served)
        out[c] = {"ctx_len": n, "served_k": served, "best_k": e.get("best_k"),
                  "served_speedup": sps.get(served), "best_speedup": best,
                  "served_over_best": (sps[served] / best) if (sps.get(served) and best) else None,
                  "break_even_cfg": be_cfg, "break_even_measured": be_meas,
                  "agrees": bool(e.get("best_k") == served and be_cfg is not None and be_meas is not None
                                 and be_cfg >= be_meas)}
    return out


# ------------------------------------------------------------------------------------------------ gate entry
def spec_speed(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates, observe
    db = _db()
    cfg = ctx["cfg"]
    raw = gates.gate_spec(ctx)
    sp = resolve(raw, cfg.runtime, cfg.spec)
    prompts = {c: [[int(t) for t in p] for p in raw["speed_prompts"][c]] for c in sp["ctx"]}
    lane_sets = lane_prompts(raw, sp)
    log = {"health": [], "setup_retries": 0, "retry_reasons": [], "retry_detail": [], "invalid_samples": 0,
           "inconsistent": [],
           "loadavg_start": db.loadavg(), "loadavg_end": None, "profile": {"traces": [], "skipped": []}}
    t0 = time.perf_counter()
    kprogs: dict[int, dict] = {}
    k_info: dict[int, dict] = {}
    for K in sp["ks"]:                              # ascending: larger K (admission-prone) last
        try:
            kp = spec_program(ctx, K)
            kprogs[K] = kp
            k_info[K] = {"startup": kp["startup"], "compile_s": kp["compile_s"]}
        except Exception as e:  # noqa: BLE001
            if not _admission_like(e):
                raise
            k_info[K] = {"error": f"admission: {e!r}"[:600]}
            observe.log("spec_speed_k", k=K, error=k_info[K]["error"], alarm=True)
    pprogs: dict[int, dict] = {}
    if rpc_prod_needed(sp, cfg.spec):           # track rpc: the production-shaped executable per K (RPC_GO clause 3)
        for K in sorted(kprogs):
            try:
                pp = spec_program_rounds(ctx, kprogs[K], sp["rpc_arms"][0])
                pprogs[K] = pp
                k_info[K]["prod_rpc"] = {"rounds_per_call": int(sp["rpc_arms"][0]), "compile_s": pp["compile_s"]}
            except Exception as e:  # noqa: BLE001
                if not _admission_like(e):
                    raise
                k_info[K]["prod_rpc"] = {"error": f"admission: {e!r}"[:600]}
                observe.log("spec_speed_k_prod_rpc", k=K, error=k_info[K]["prod_rpc"]["error"], alarm=True)
    groups, notes = build_groups(ctx, sp, kprogs, prompts, lane_sets, pprogs)
    tabs: dict[str, dict] = {}
    inv_all, fail_all = [], []
    ctx_status: dict[str, dict] = {}
    for g in groups:
        if not any(a["kind"] == "B" for a in g["arms"]):
            g["error"] = "no spec arm admitted"
        else:
            run_group(ctx, g, sp, log)
        tabs[g["name"]] = tab = group_table(g, sp)
        inv, fail = group_checks(g, tab, sp)
        g["status"] = gates.INVALID if inv else (gates.FAIL if fail else gates.PASS)
        ctx_status[g["name"]] = {"status": g["status"], "invalid_reasons": inv, "fail_reasons": fail}
        if g["gating"]:
            inv_all += inv
            fail_all += fail
        # track rpc (RPC_GO validity): re-prefills after a lane stopped (post-stop text gets timed), every phase
        g["stop_retries"] = sum(1 for x in log["retry_reasons"] if x.startswith(f"{g['name']}: ") and "health" not in x)
        g["rpc_prod_needed"] = rpc_prod_needed(sp, cfg.spec) and g["b"] == 1
        observe.log("spec_speed_group", group=g["name"], status=g["status"],
                    speedups={r["arm"]: r.get("speedup") for r in tab["rows"]})
        gates.gate_progress(ctx, NAME, group=g["name"], status=g["status"],
                            rows=[{k: r.get(k) for k in ("K", "L", "speedup", "A_ms_per_token", "B_ms_per_token")}
                                  for r in tab["rows"]])
    log["loadavg_end"] = db.loadavg()
    gates._reset(ctx["executor"])
    # must-FAIL control of the early-divergence judge (prefix_control_entry), every gating group
    prefix_ctl = {g["name"]: g.get("prefix_control") for g in groups if g["gating"]}
    for name, c in prefix_ctl.items():
        g = next(x for x in groups if x["name"] == name)
        if c is None and not g.get("error"):
            inv_all.append(f"{name}: prefix-judge control not run (no setup closed)")
        elif c is not None and not c["failed_as_expected"]:
            inv_all.append(f"{name}: prefix-judge must-FAIL control did not fail ({c['rule']}: median {c['median']} "
                           f">= {sp['min_prefix_agree']}): the early-divergence judge cannot discriminate")
    for name, t in tabs.items():
        sg = t.get("segments") or {}
        if sg.get("timed") and sg["distinct"] < sg["timed"]:
            notes.append(f"{name}: {sg['timed'] - sg['distinct']} of {sg['timed']} timed segments repeat a "
                         "prefilled window + offset (text timed twice)")
    if not all(log["health"]):
        inv_all.append(f"health false on {log['health'].count(False)} of {len(log['health'])} calls")
    if log["inconsistent"]:
        fail_all.append(f"spec_stats inconsistent with emitted tokens / rounds on {log['inconsistent'][:8]}")
    la = log["loadavg_end"]
    if sp["max_loadavg"] is not None and la and la[0] >= float(sp["max_loadavg"]):
        inv_all.append(f"loadavg at end {la} >= {sp['max_loadavg']} on rank 0 (DR#20)")
    for K in sp["ks"]:
        if "error" in k_info[K] and int(K) == int(cfg.spec.k):
            inv_all.append(f"launch K={K} spec program unavailable: {k_info[K]['error']}")
    hbm = hbm_after(ctx, kprogs, pprogs)
    if hbm.get("error"):
        inv_all.append(hbm["error"])
    manifest = None
    if sp["profile"]:
        prof = log["profile"]
        seen = {t["arm"] for t in prof["traces"]} | {s["arm"] for s in prof["skipped"]}
        for key in sp["profile_arms"]:          # K not admitted / group error / spec_lanes group not built
            if key not in seen:
                prof["skipped"].append({"arm": key, "reason": "arm not run (K program not admitted, group error or "
                                                             "spec_lanes group not built: see notes)"})
        manifest = db.write_manifest(ctx, prof, NAME)
        over = [t["arm"] for t in prof["traces"] if t["over_cap"]]
        if over:
            inv_all.append(f"trace bytes over profile_max_bytes for {over} (DR#30)")
    v = verdict(groups, tabs, sp, cfg.spec)
    gate_ok = all(v["by_ctx"].get(c, {}).get("pass") for c in sp["gating_ctx"])
    # must-FAIL control: the A-vs-A pair read as if A' were the spec arm must NOT clear the ship bar
    ctl = {"name": "A_vs_A_as_spec", "bar": min(sp["bars"][c] for c in sp["gating_ctx"]), "pseudo_speedup": None}
    for g in groups:
        if g["gating"] and g["b"] == 1:
            a1, a2 = tabs[g["name"]]["arms"].get("A", {}), tabs[g["name"]]["arms"].get("A2", {})
            if a1.get("ms_per_token") and a2.get("ms_per_token"):
                x = max(a1["ms_per_token"] / a2["ms_per_token"], a2["ms_per_token"] / a1["ms_per_token"])
                ctl["pseudo_speedup"] = max(ctl["pseudo_speedup"] or 0.0, x)
    ctl["ok"] = None if ctl["pseudo_speedup"] is None else bool(ctl["pseudo_speedup"] >= ctl["bar"])
    n_cmp = sum(len(a["samples"]) for g in groups if g["gating"] for a in g["arms"])
    n_exp = sum(len(g["arms"]) * sp["per_ctx"][g["ctx"]]["reps"] for g in groups if g["gating"])
    res: dict[str, Any] = {
        "kind_note": "G-S6 wall-clock speed of the production spec_decode[1] vs decode[1] (DR#20 interleaved, "
                     "A-vs-A floor); speedup = A ms/token / B ms/token",
        "label": f"[M {db._backend()}] rank {ctx.get('rank', 0)}", "rank": ctx.get("rank", 0),
        "launch_k": int(cfg.spec.k), "ks": sp["ks"], "k_programs": {str(k): x for k, x in k_info.items()},
        "spec": {k: v_ for k, v_ in sp.items() if k not in ("per_ctx",)}, "per_ctx": sp["per_ctx"],
        "prompts": {c: {"lens": [len(p) for p in prompts[c]], "sha": db.prompts_sha(prompts[c])} for c in prompts},
        "prompts_lanes": {f"b{b}/{c}": {"lens": [len(p) for p in ps], "sha": db.prompts_sha(ps)}
                          for b, per in lane_sets.items() for c, ps in per.items()},
        "rounds_per_call": int(sp["rpc_arms"][0] if sp.get("rpc_arms") else
                               (sp["rounds_per_call"] or cfg.spec.rounds_per_call)),
        "rpc_arms": sp.get("rpc_arms"), "spec_rounds_per_call": int(cfg.spec.rounds_per_call),
        "steps_per_call": int(sp["steps_per_call"] or cfg.runtime.decode_steps_per_call),
        "table": {name: t["rows"] for name, t in tabs.items()},
        "arms": {name: t["arms"] for name, t in tabs.items()},
        "aa_spread": {name: t.get("aa_spread") for name, t in tabs.items()},
        "timed_segments": {name: t.get("segments") for name, t in tabs.items()},
        "loadavg_scope": "rank 0 only: the gate framework offers no all-host loadavg read (decode_bench.loadavg is "
                         "local); each rank's own value is in its result file",
        "groups": [{"name": g["name"], "ctx": g["ctx"], "b": g["b"], "gating": g["gating"], "error": g.get("error"),
                    "setup": g.get("setup"), "status": g["status"], "segments": tabs[g["name"]].get("segments"),
                    "scorer": {k: v_ for k, v_ in (g.get("scorer") or {}).items()},
                    "samples": {a["name"]: [{k: s.get(k) for k in ("rep", "tokens", "wall_ms", "calls", "rounds",
                                                                   "lead_ms", "lead_tokens", "tail")}
                                            for s in a["samples"]]
                                for a in g["arms"]},
                    "divergence": {a["name"]: a["divergence"] for a in g["arms"] if a["divergence"]}}
                   for g in groups],
        "ctx_status": ctx_status, "verdict": v, "break_even": break_even_table(v, cfg.runtime.max_seq),
        "k_by_ctx_check": k_ctx_check(v, cfg.spec),
        "notes": notes, "health": all(log["health"]), "n_calls": len(log["health"]),
        "setup_retries": log["setup_retries"], "retry_reasons": log["retry_reasons"][:50],
        "retry_detail": cap_per_group(log["retry_detail"], RETRY_DETAIL_PER_GROUP),
        "retry_detail_total": dict(collections.Counter(d.get("group") for d in log["retry_detail"])),
        "invalid_samples": log["invalid_samples"], "loadavg": [log["loadavg_start"], la],
        "seconds": time.perf_counter() - t0, "hbm_after": hbm, "control": ctl,
        "prefix_rule": sp["prefix_rule"], "prefix_control": prefix_ctl,
        "xprof_manifest": manifest, "profile": log["profile"] if sp["profile"] else None,
        "bars_overridden": sp["bars_overridden"],
        "quality_vs_default": {k: {"used": sp[k], "default": DEFAULTS[k]} for k in QUALITY_KEYS
                               if sp[k] != DEFAULTS[k]},
        "n_compared": n_cmp, "n_expected": n_exp, "invalid_reasons": inv_all, "fail_reasons": fail_all,
        "ok": bool(gate_ok and not fail_all)}
    return gates.finish(ctx, NAME, res, kind="parity")


def hbm_after(ctx: dict, kprogs: dict[int, dict], pprogs: dict[int, dict] | None = None) -> dict:
    """HBM SUM over the resident executables (production + the lazily built K programs + track rpc's
    production-shaped programs) after the step (DR#6)."""
    from ergo_tpu.runtime import compile as cmp
    exes = dict(ctx["programs"].compiled_programs()) if hasattr(ctx["programs"], "compiled_programs") else {}
    for K, kp in kprogs.items():
        c = getattr(kp.get("prog"), "compiled", None)
        if c is not None and not kp["startup"]:
            exes[f"spec_k{K}"] = c
    for K, kp in (pprogs or {}).items():
        c = getattr(kp.get("prog"), "compiled", None)
        if c is not None:
            exes[f"spec_k{K}_prod_rpc"] = c
    out: dict = {}
    try:
        out = dict(cmp.hbm_sum_admission(exes, ctx["cfg"]))
    except cmp.AdmissionError as e:
        out = {"error": f"HBM sum after the step: {e}"}
    except Exception as e:  # noqa: BLE001
        out = {"available": False, "note": repr(e)[:200]}
    return out


def run_gate(ctx: dict) -> dict:
    return spec_speed(ctx)


def main(argv: list[str] | None = None) -> int:
    print("spec_speed needs the loaded model: run it with `ergo launch --mode gate:ladder --spec-json ... "
          "--gate-json @configs/ladder_spec_speed.json` (see the module docstring)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
