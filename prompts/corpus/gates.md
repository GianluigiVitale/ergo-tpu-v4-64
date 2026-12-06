# ergo-tpu parity contract (GATES.md)

> Public release note: redacted copy of the internal contract (setup names replaced by placeholders, task ids
> masked; no bar or §0 value changed). Its `git hash-object` therefore differs from the `contract_sha` recorded in
> the historical results. The cited `notes/*-handover.md` pre-registrations are not published: their rules live in
> `ergo_tpu/runtime/gates.py`, the gate scripts and the tests. `PLAN.md` / `PLAN <id>`, `R1`, `DR#n` and playbook
> ids (`PB ...`, `numerics-parity/0xx`) refer to the unpublished development plan and log and to the separate TPU
> porting playbook release. Short commit hashes (e.g. the v2.1 "committed before any W4 parity number"
> provenance) refer to the unpublished development history and cannot be resolved in this repository.

This file is the authority for every parity gate (L0b, L1, L2, L3, L4, spec G-S*) in every track (bring-up, perf,
spec-decode). PLAN.md §2 B1 fixed these rules **before** any new L3 number is read (DR#1: the authority and the bars
never change after data is seen). Every gate result JSON records `contract_sha` = `git hash-object docs/GATES.md`
(computed in-process by `ergo_tpu.runtime.gates.git_blob_sha`, CRLF normalized to LF). A result whose sha is not
the sha of the committed contract it is reported against is not evidence.

Changing this file: allowed only to (a) write measured values into §8 (F, F_sglang, MXFP8 delta: the RULE that
turns them into bars is already fixed here), (b) add a section for a new gate before its first data exists,
(c) fix a typo that changes no number. Any other change needs the maintainer's sign-off and a new version line in §10.
Labels: [M] measured (run id), [E] estimate, [U] untested.

## 0. Machine-readable values (read by `gates.contract_values`; the prose below explains them)

```json contract-values
{
 "version": 2.4,
 "near_tie": 0.1,
 "p90_min_bar": 0.1,
 "bar_factor_F": 1.5,
 "F": 1.00643,
 "top1": 0.83,
 "decode_top1": 0.83,
 "decode_max_gap": 3.8,
 "bucket_edges": [0, 512, 1024, 2048],
 "bucket_ratio": 2.0,
 "bucket_floor": 0.01,
 "hard_flip_localize_frac": 0.05,
 "hard_flip_localize_nat": 1.0,
 "added_bar_dense": 0.005,
 "added_bar_moe": 0.02,
 "orientation_ratio": 10.0,
 "router_margin_excuse": 0.001,
 "tap_validity_tol": 0.01,
 "decode_reprefill_gap": 0.1,
 "batched_solo_gap": 0.1,
 "decode_bad_rate": 0.01,
 "decode_bad_conf": 0.99,
 "reprefill_near_tie": 0.1,
 "reprefill_top1": 0.83,
 "reprefill_bad_gap": 3.8,
 "reprefill_bad_rate": 0.01,
 "reprefill_bad_conf": 0.99,
 "decode_off_rate": 0.12,
 "decode_seq_conf": 0.99,
 "reprefill_off_rate": 0.12,
 "reprefill_seq_conf": 0.99,
 "oracle_topk": 20,
 "spec_near_tie": 0.1,
 "spec_s1_top1": 0.83,
 "spec_s1_bad_gap": 3.8,
 "spec_s1_bad_rate": 0.01,
 "spec_s1_bad_conf": 0.99,
 "spec_s3_p90": 1.51,
 "spec_s3_top1": 0.83,
 "spec_s0_accept": 2.0,
 "spec_s0_floor": 0.5,
 "spec_s0_hidden_rel": 0.02,
 "spec_s5_chi2_p": 0.001,
 "spec_s5_se": 2.0
}
```

A gate spec may override a value only through `gate.bars_override`; the override is recorded in the result
(`bars_overridden`) and makes the result **INVALID** unless `gate.allow_bar_override == "TINY"` (CPU tests on the
TINY synthetic model only). A missing key in the block makes every result INVALID.

## 1. Oracle

- Oracle = `StreamOracle(mode="engine")`: fp32 on dequantized MXFP4 experts, MXFP8 activation rounding ON (as the
  engine, `runtime.mxfp8_act`), shared expert read as **[in, out]** (`ORACLE_SHARED_LAYOUT`, u6 B3; never the runtime
  layout), `round_route_weights_bf16` as the runtime, the **same strict-thinking mask** (same special ids) for L4.
- Independent check of the oracle itself: B4b `ergo_tpu/reference/fp64.py` (numpy + ml_dtypes only; import-isolation tested) agrees
  with StreamOracle on layers 0 and 1 of the real checkpoint within the f32-vs-f64 bound before W4.
- Real model: oracle results come from the B4 cache (`gate.oracle_cache`, key = index sha, ids sha, mode, mxfp8,
  shared layout, route-weight rounding, oracle code sha). **A cache miss is INVALID; there is no inline fallback on
  rank 0** (DR#4, DR#8). Inline oracle only on TINY / SMALL models, or with an explicit `gate.oracle: "inline"`
  (a partial-layer real run needs it). L4 (decode_parity) on the real model cannot be precomputed (the generated
  tokens are not known in advance): run it with `gate.oracle: "defer"` (writes `oracle_todo.json`, result INVALID
  until checked) and then `scripts/oracle_precompute.py --todo` on a host CPU, which seals the final verdict.
- A bundle with both (W4 `configs/ladder_b1.json`) sets `"oracle": "defer"` AND `gate.oracle_cache` (audit A3):
  DeferOracle answers every cache hit at once (L3 on the B6a cache: engine x {65, 987, 1030, 2100, 70}, MXFP8 on) and
  records everything else in `oracle_todo.json` (L3 misses, every L4 greedy check); layer taps are never deferred.
  L3 also reads the engine-pert entries (65, 987; `gate.pert_prompts`, seed `gate.pert_seed` 1234) for a report-only
  `noise_floor.F_cache`; F enters BAR only through §8.
- Before the first oracle call every parity gate emits a `gate_progress` event with its device-side evidence (L3:
  health, replicas_equal, determinism, absolute scores; L4: health, batched == solo, re-prefill, tokens; L2: tap
  validity), so stopping a long oracle loses nothing measured on the pod (audit B6). Evidence only, never a verdict.

## 2. Status semantics (fail closed)

Every gate result is sealed by `gates.finish()` / `gates.seal()` with:

| field | meaning |
|---|---|
| `contract_sha` | git blob sha of this file as shipped with the run (run.json `contract_sha`, when set, must match) |
| `n_compared`, `n_expected` | units actually compared vs units the gate had to compare (defined per gate below) |
| `control` | the must-FAIL control: the same comparison on deliberately misaligned input; `control.ok` must be `false` |
| `status` | `PASS` / `FAIL` / `INVALID`; `ok` = true / false / null respectively |
| `invalid_reasons` | why a result is INVALID |

A result is **INVALID** when any of: `ok` is null; `n_compared` or `n_expected` missing; `n_compared != n_expected`
(short count, missing prompt, missing step); `n_expected <= 0`; the must-FAIL control is missing or did not fail;
an oracle-cache miss; tap validity failed (L2); a contract bar overridden outside TINY; this file missing / without
the values block / sha mismatch with run.json. Followers adopt rank 0's sealed status.

**INVALID is never a pass.** A ladder step with `requires: X` runs only if X has status PASS; INVALID or FAIL of X
blocks it (status `SKIPPED`). Exception, opt-in only (`gate.requires_deferred: "provisional"`, default "block";
maintainer decision, PLAN v3.1 keeps "block"): X INVALID only by deferred oracle requests (`deferred.provisional_ok`:
device-side checks ok, no compared unit failed, no hard miss; every invalid reason on the allowlist `ladder.
PROVISIONAL_REASONS`: deferred prompt, short count, control undecided for want of a compared prompt) lets the dependent
run PROVISIONALLY (`provisional` in its result and summary). A provisional dependent that passes is sealed INVALID
("provisional on X", `provisional_status` PASS), never PASS; its own dependents run only provisionally too. It is kept
only if X's deferred verdict is PASS. A ladder (bundle) is PASS only if every step is
PASS; FAIL if any step FAILED; else INVALID. Worker exit code: PASS 0, FAIL 1, INVALID 3. An INVALID result means "fix the gate (count, cache,
determinism), not the model" (PLAN §3).

Must-FAIL controls (one per gate; they prove the comparison can fail on this input):

| gate | control (must FAIL) |
|---|---|
| L1 rounding_gate | `rnd(x)*3` compared bitwise with the UNROUNDED f32 `x*3` must mismatch |
| L0b replica_gate | psum over all chips with one flipped bit on chip 0 must show mismatched copies |
| L2 layer_parity | runtime taps shifted by one token row vs the oracle must fail an added_rel_err bar |
| L3 prefill_parity | engine rows vs oracle rows shifted by one position must fail the L3 verdict |
| L4 decode_parity | generated tokens shifted by one (token k+1 judged against oracle row k) must have a non-near-tie mismatch; v2.3 also: the solo sequences shifted by one must FAIL the re-prefill judge (§6), v2.4: EACH shifted sequence on its own per-sequence rule |
| bucket_parity | v2.3: the solo sequences shifted by one must FAIL the re-prefill judge (§6), v2.4: EACH shifted sequence on its own per-sequence rule; v1: a shifted token 0 must reach `batched_solo_gap` on >= 1 prompt |
| bucket_oracle | v2.12: every distinct batched sequence's tokens shifted by one (token k+1 judged against oracle row k, the same rows) must have a non-near-tie mismatch, on EVERY distinct sequence (§6 bucket_oracle) |

## 3. L0b / L1 (weight-free)

- L0b `replica_gate`: psum / all_gather / psum_scatter+all_gather per mesh axis (expert, feature, all chips) and payload
  size: every participant's copy bitwise identical. n_compared = cases run; n_expected = cases planned.
- L1 `rounding_gate`: up()/rnd and a fused chain equal numpy RNE bitwise; reduce-precision ops present; the compiled
  prefill program has >= 4 reduce-precision ops per layer. Exact pin (audit L13): the LOWERED production prefill
  program's `reduce_precision` count per layer kind equals `gates.ROUNDING_POINTS` (key: mxfp8_act, kernel signature;
  [M] CPU 2026-12-03: base+dense/local 7, moe/local 18 (16 MXFP8 off), moe/global-NoPE 16 (14)); the lowered count of
  the compiled program equals its pinned total and the compiled count is >= the lowered one (fusion may duplicate,
  nothing may be dropped). No pinned entry for the kernel signature (e.g. Pallas on TPU) -> INVALID with the measured
  counts to record. n = cases (+1 with the prefill program).

## 4. L2 layer parity (B2)

- Gating metric per layer (v2, audit A6): `own_rel_err = ||b_out - O(b_in)|| / ||O(b_in)||`, O = the engine-mode
  oracle layer (§1) run on the ENGINE's input tap b_in (layer 0: the embedding, identical on both sides): the error
  this layer adds, nothing propagated (`gate.l2_metric` "own", default). Minimum alternative `gate.l2_metric: "rc"`:
  `added_rel_err_rc = ||(b_out - a_out) - rc*(b_in - a_in)|| / ||a_out||`, rc = rc_attn*rc_ffn per channel (identity
  part removed exactly; the branch response to dIn stays). Bars [E]: dense layers <= `added_bar_dense` (5e-3), MoE
  layers <= `added_bar_moe` (2e-2), the same for every layer index.
- The v1 metric `added_rel_err = ||(b_out - b_in) - (a_out - a_in)|| / ||a_out||` is report-only: with the gated
  residual out = rc_f*(rc_a*h + s_a*A) + s_f*F (rc < 1) it keeps (rc - 1)*dIn and the branch's response to dIn (R1 L2:
  layer 3 input 1.27e-2 -> added 1.465e-2). No re-base of the gating bars from B6: the oracle-vs-perturbed-oracle own
  error is 0 by construction, so the §8 "L2 re-based bars" row (legacy metric, 4x engine-vs-engine-pert) is
  report-only and is NOT copied into the values block.
- Report-only: `added_rel_err`, `residual_rel_err`, `branch_rel_err` (they carry the propagated input error; the gated sandwich
  residual makes branch noise residual-level, R1 L2 [M]), `input_rel_err`, `growth` = residual/input rel err,
  layer kind (`dense|moe` / `local|global-NoPE`), router top-8 sets + margins sel[8]-sel[9] (route_taps; a set flip
  is excused when the margin < `router_margin_excuse`, DR#9), the shared-expert RMS vote (`shared_orientation_vote`,
  never a fail reason: it voted wrong on TPU, R1 L2 [M]).
- Orientation discriminated = the runtime layout passes every layer AND every other loaded layout's max
  added_rel_err >= `orientation_ratio` (10x) the runtime one (R1 L2 [M]: layer-1 residual 0.0039 in_out vs 0.68
  out_in). `layouts` defaults to [runtime] when more than 8 layers are compared (no second 94 GB load).
- Tap validity (DR#7): the head applied to the last tap must equal the production `score` program's target
  logprobs within `tap_validity_tol` nat (max |d|); else INVALID.
- Oracle taps from the B4 cache on the real model (miss = INVALID); O(b_in) is computed on rank 0's host CPU (one
  layer per compared (layout, layer)). The taps program runs only up to max(layers)
  (all loaded layers when tap validity needs the head), gathers only the needed layers and passes the HBM admission
  (audit L8). n = (layout, layer) pairs compared.
- Replay of old results: `python scripts/tpu/layer_parity.py --replay <gate-layer_parity.rank0.json>` (a v1 file is
  replayed on the v1 metric and flagged `legacy`: not a v2 verdict).
- Power (audit B11, tests/integration/test_fault_injection.py, TINY CPU [M], not TPU evidence): one-layer faults
  (2 busiest experts of a layer swapped, shared expert x1.05, 16-ulp norm bias) raise that layer's own_rel_err >= 5x
  (to 4.5e-3 - 1.2e-2; faithful <= 9e-4) but stay under the MoE bar 2e-2, and L3 (p90 <= 0.052) and L4 PASS them;
  L3 / L4 FAIL from a 64-ulp bias. A RoPE offset from a chunk wrap on is caught only by the position-bucket rule
  (6 of 69 rows: p90 is blind below 10 % of the rows). Re-basing the L2 bars for own_rel_err is a maintainer decision.

## 5. L3 prefill parity

Per prompt (prompts v2 §7: 65 / 987 / 1030 / 2100 / 70 tokens), rows = positions predicting ids[1:]:
- p90 |dlogprob(target)| **< BAR**, `BAR = max(p90_min_bar, bar_factor_F * F) = max(0.1, 1.5 F)`; F from §8
  (null -> BAR = 0.1). This rule was fixed before F is known.
- top-1 agree-or-near-tie >= `top1` (v2.1: 0.83 = A_pert - 0.05, see §10; v1/v2: 0.95); near tie = oracle gap(top-1, engine argmax) < 0.1 nat. With cached top-k oracle rows
  an engine argmax outside the oracle top-k is never a near tie.
- Position buckets [0,512) [512,1024) [1024,2048) [2048,..): p90 of every later bucket <= `bucket_ratio` (2x) x
  max(p90 of bucket 0, `bucket_floor` 0.01 nat) (cross-chunk / window bugs, DR#5; the floor keeps the ratio defined
  when bucket 0 is ~exact).
- Hard flips (non-near-tie top-1 disagreements) are localized only if > 5 % of rows or any gap > 1 nat; max |dlogprob|
  is reported, never gating.
- `replicas_equal` (check_replicas), prefill `health`, determinism (`gate.determinism` {"prompt": 987, "repeats": 2}:
  scored twice, bitwise equal, LS 8.20).
- n_compared = rows compared over all prompts; n_expected = sum(len(prompt) - 1).
- Report-only (audit B1; the oracle convention check engine == oracle is circular on the shared-expert orientation):
  `absolute.engine` / `absolute.oracle` = mean NLL (nats/token) of ids[1:] and top-1 accuracy (argmax == next token)
  on the natural-text prompts, per prompt and pooled. Never a fail reason; the rows are kept in the result (and in
  `oracle_todo.json` under defer) so W4 produces the absolute row.
- Time-box: 1 day of numerics hunting with no model-level result -> stop and report (DR#1).

## 6. L4 greedy decode parity

- Prompts v2 decode set (65 / 480 / 600 / 1000 / 1030 / 1250 / 2100 + the thinking/non-thinking pair), n_new 64,
  solo in the smallest lane bucket and batched in the largest.
- v2.1: per prompt, the share of greedy tokens equal to the oracle teacher-forced argmax (same strict-thinking mask) or
  a near tie (< 0.1 nat) >= `decode_top1` (0.83), and no mismatch with oracle gap >= `decode_max_gap` (3.8 nat = p99
  of the oracle's own +-1-ulp flip gaps, B6a). v1/v2 (`decode_top1` null): every greedy token agrees or is a near tie.
- v2.3 oracle part (audit #12; `decode_bad_rate` set; null = the v2.1 max-over-n rule above): per prompt the share
  rule of v2.1 (unchanged); a mismatch is fragile when its oracle gap is < `decode_max_gap`, BAD when it is >= 3.8 or
  unknown (a top-k lower bound: fail closed); pooled over every prompt of the gate, #BAD <= the `decode_bad_conf`
  (0.99) quantile of Binomial(#fragile + #BAD, `decode_bad_rate` 0.01). 3.8 is the p99 of the reference's own chaos
  flips, so a max-over-n rule fails a correct engine with probability 1 - 0.99^n (about 16 % at n = 17); the count
  rule fails it with probability <= 1 % IF the reference's tail rate above 3.8 is <= 0.01. That rate is estimated
  from 1-2 of 148 B6a flips (exact 95 % CI about 0.02 %-4.8 %), and 22 of the 148 are near ties that the binomial
  denominator excludes (consistent rate about 0.012) [E]: at a true rate of 0.02 the false FAIL is 0.4 % / 5 % / 15 %
  at n_off = 16 / 100 / 300, at 0.03 1 % / 18 % / 55 %. Not proven; an open calibration risk (more pert flips needed).
- v2.4 oracle part, per prompt (`decode_off_rate` and `decode_top1` set; null = the v2.1 share rule): n > 0 and #non-near-tie mismatches
  <= the (1 - (1 - `decode_seq_conf`) / m) quantile of Binomial(n, `decode_off_rate` 0.12), m = compared prompts
  (Bonferroni: a correct engine whose rows are off with probability <= 0.12 fails ANY prompt with probability <= 1 %
  under row independence). n = 64, m = 8: <= 16 off (share 0.75). The pooled BAD count of v2.3 is unchanged.
- Re-prefill judge (v2.3, `reprefill_top1` set; the same judge and numbers as G-S1's P path, §9): a token sequence
  g greedy-generated from prompt p is scored by ONE pass of the production score program over p + g (fresh state,
  lane 0, engine chunks: the solo prefill path); every token g_j is judged on its OWN prefix, gap_j = max logprob -
  logprob(g_j) at its row (0 when g_j is the argmax). Classes: agree, near tie (< `reprefill_near_tie` 0.1), fragile
  (< `reprefill_bad_gap` 3.8), BAD (>= 3.8). Strict thinking (the score program has no mask, so its gap is >= the
  masked gap): a token the strict-thinking masks ban in its state is BAD; a row whose score argmax is banned is at
  most fragile (its masked gap is unknown from the score rows). PASS iff (1) per sequence n > 0 and, v2.4
  (`reprefill_off_rate` set), #off-argmax (fragile + BAD) <= the (1 - (1 - `reprefill_seq_conf` 0.99) / m) quantile
  of Binomial(n, `reprefill_off_rate` 0.12), m = the sequences of that verdict (n = 64: <= 16 off at m = 8, <= 17 at
  m = 16 / 21); v2.3 (rate null): (agree + near tie) / n >= `reprefill_top1` 0.83; (2) pooled over the sequences of
  the verdict, #BAD <= the `reprefill_bad_conf` (0.99) quantile of Binomial(#fragile + #BAD, `reprefill_bad_rate`
  0.01). Must-FAIL control: every solo sequence shifted by one (token j+1 judged at the row of token j; a second score
  pass over the same ids with shifted targets) must FAIL rule (1) ON ITS OWN, else INVALID; a sequence that cannot
  fail (< 2 tokens, or allowance >= n) leaves the control undecided -> INVALID (review:0 #3 precedent).
- decode vs re-prefill: v2.3 = the re-prefill judge on every solo sequence (thinking prompts included). v1
  (`reprefill_top1` null): score program over prompt + generated, non-thinking prompts, max gap < 0.1 nat.
- batched vs solo: v2.3 = the re-prefill judge on every batched lane (decode_parity: the `batch_lanes` of the largest
  bucket; bucket_parity: every lane of every (b, k) check, pooled across checks). After a near-tie flip two correct
  lanes continue differently, so no free-running comparison with the solo tokens gates; the first divergence and
  the two tokens' score-program logprob gap are report-only (`first_divergence_ok_v1` = the v1 rule). v1: batched ==
  solo; at a first divergence the two tokens' score-program logprobs differ by < `batched_solo_gap` 0.1 nat. Long
  bitwise greedy equality is never a gate (DR#14, PB dead-ends/long-greedy-equality-as-gate).
- Calibration of v2.3 (pre-registered; no new number, only B6a / B6b oracle-vs-oracle-pert noise): 0.83 =
  floor2(0.880 - 0.05), the B6a agree-or-near-tie of the oracle against itself with +-1 bf16 ulp on the layer-0 input
  (v2.1, b496d0b, committed before any W4 parity number); 3.8 = the p99 of the B6a +-1-ulp flip gaps (3.78, v2.1);
  rate 0.01 = the tail mass above that p99 (definitional); conf 0.99 and the binomial count = the G-S1 rule of v2.2
  (16dfbf0, calibrated from B6a only). B6b (oracle-pert on 1030 / 2100: agree-or-near-tie 0.881 / 0.897) confirms the
  0.880 level on prompts B6a did not use. The judge is the solo prefill path, so the ordinary engine's own decode is
  held to the bar the spec engine is held to (§9). NOT used for any value: the batched-vs-solo and re-prefill gaps of
  W4 L4 (l3b1-20261203-064233) and of bkt-20261203-153853, and the sealed W4 L4 oracle counts (the data these rules
  judge; their verdicts under v2.3 are stated only in a later commit, notes/gate-calib-handover.md).
- Calibration of v2.4 (pre-registered; B6a / B6b only): the v2.3 per-sequence 0.83 was the per-prompt PREFILL-row bar
  (n = 65-2100 rows, one prompt at a time) moved to 64-token sequences judged 8-24 at a time with no multiplicity
  correction: under the declared noise (agree-or-near-tie 0.880 per row) a correct 64-token sequence falls below 0.83
  with probability 0.140, so a 24-sequence verdict false-FAILs 97 % of the time (21 lanes: 96 %; 8 prompts: 70 %)
  [E, binomial]. v2.4 keeps the model and derives the bar from it: rate 0.12 = 1 - min(B6a 0.880, B6b 0.881 / 0.897)
  (the largest measured off-argmax rate), conf 0.99 = the G-S1 conf, family-wise by Bonferroni over the verdict's
  sequences: false FAIL <= 1 % per verdict at rate 0.12 (0.9 % / 0.6 % / 0.8 % for m = 8 / 16 / 21 at n = 64). Risk
  kept: rows are not independent (a flip moves its continuation); at a true rate of 0.15 the false FAIL is 8-12 %.
- Held-out prompts (audit #12): the v2 decode set is not held out (W4, pert1, diag1, B6b and the row-613/655 hunt all
  read it). The v2.4 sign-off of L4 / bucket_parity is the first run on the held-out decode set of §7
  (`configs/ladder_heldout_v23.json`); a v2.3 / v2.4 verdict on the v2 set is reported, never a sign-off.
- No drift at 511-513 / 1023-1025 / 639-641 / 1279-1281 (covered by the prompt lengths); finish reasons valid; health.
- n_compared = oracle-judged tokens; n_expected = n_new per prompt (capped by max_seq), fewer only when the generation
  ended on a stop id (a valid finish). Anything shorter is INVALID.
- bucket_oracle (v2.12; opt-in ladder step, `gates.bucket_oracle` / `bucket_oracle_verdict`; CPU-oracle sign-off of
  the mid decode buckets): bucket_parity's lane checks (`bucket_lane_checks`), prompts, lane -> prompt map and call
  order (solo pass first; `solo_equal` per lane report-only). Every batched lane's (prompt, generated tokens) is
  judged by the oracle teacher-forced greedy check (the L4 oracle part above, the run's §0 values, no new value).
  Unit: lanes with the same prompt AND the same tokens are ONE sequence (judged once); m = the distinct compared
  sequences in the v2.4 per-sequence bar; the v2.3 pooled #BAD <= q0.99 Binomial(#fragile + #BAD, 0.01) counts each
  DISTINCT oracle row once, a row = (prompt, gen[:k+1]) (so the shared prefix of two lanes of one prompt before they
  diverge counts once; per-sequence sums are report-only). Device part = health only: neither batched == solo nor the
  re-prefill judge is part of this verdict (they are bucket_parity's, unchanged). Control: §2 row (must fail on every
  distinct sequence, else INVALID). n_compared / n_expected over the distinct sequences (§6 n_expected rule); an
  oracle miss / deferral, a todo that differs from the result's lanes, or an oracle entry without its full row lists
  is INVALID. A sign-off verdict is on the held-out decode set (audit #12 above), never on the v2 set.

## 7. Prompt sets v2 (B3)

`python scripts/make_gate_prompts.py --tokenizer fixtures/tokenizer --out scratch/gate_prompts_v2.json
--long-lengths 480,600,1000,1030,1250,2100 --bench-lanes 16 --spec-prompts 21` (deterministic; real non-repeating
text from docs/DESIGN.md + docs/reference/ERGO-REFERENCE-MATH.md; `_sha` = sha256 of the ids, recorded with every result).
prefill [65, 987, 1030, 2100, 70]; decode [65, 480, 600, 1000, 1030, 1250, 2100, 66 (non-thinking variant of 65)];
layer [987]; 16 bench prompts 500-1000 tokens; 21 spec prompts (incl. 600 and 1100).

Held-out decode set (v2.3, audit #12): `python scripts/make_gate_prompts.py --tokenizer fixtures/tokenizer --out
scratch/gate_prompts_v2.json --long-lengths 480,600,1000,1030,1250,2100 --heldout-ladder-out
configs/ladder_heldout_v23.json`: the same decode geometry (a short thinking / non-thinking pair + exact lengths 480,
600, 1000, 1030, 1250, 2100; windows 511-513 / 1023-1025 / 639-641 / 1279-1281 covered) from a corpus and questions
no v2 prompt uses (`HELDOUT_CORPUS`, `HELDOUT_QUESTIONS`, `HELDOUT_SHORT` in the script; text disjoint from the v2
corpus by construction, tested). Its `_sha` is fixed by the commit that adds the file; no parity number on it may be
read before the v2.4 contract commit.

## 8. Measured floors (written by B6; bars derive from them by the rules above)

| quantity | value | run |
|---|---|---|
| F = p90 \|d(engine, engine-pert)\| (65 + 987, MXFP8 on) | 1.006 [M] | b6a-2026-12-03 |
| F_sglang = p90 \|d(engine, sglang-mode)\| | — [M] | b6a-2026-12-03 |
| MXFP8 on/off delta | — [M] | b6a-2026-12-03 |
| L2 re-based bars (4x oracle-vs-perturbed added err, per kind) | dense 0.02104, moe 1.532 [M] | b6a-2026-12-03 |

## 9. Speculative decoding (SD §8; lossless definition)

- Lossless (v2.2): with greedy sampling every token the spec engine emits is the ordinary engine's greedy choice on
  the SAME prefix, up to the numerics of the two paths. Judged token by token, teacher-forced on the spec output: no
  free-running comparison, so after a near-tie flip both sides re-anchor on the spec prefix by construction. With
  sampling, the law of the emitted prefix equals the target chain law (incl. top_p + masks).
- Why v2.2 (audit 2026-12-03 #4): the v2.1 TPU bars ("0 BAD" over 10,752 free-running tokens; G-S3 max |dlogprob|
  <= 0.05) cannot pass under the measured noise. +-1 bf16 ulp on the layer-0 input moves the oracle's own target
  logprobs by p90 F = 1.006 nat and leaves only 0.880 of top-1 agree-or-near-tie (B6a, §8 / §10 v2.1); single rows
  move up to 8.7 nat inside the oracle (B6b, notes/r1-tpu-results.md row "B6b"); the engine's decode vs re-prefill
  already differs by 0.27-1.12 nat and batched vs solo by 0.2-2.2 nat (W4 L4, same file, row "W4 L4"). PB
  dead-ends/long-greedy-equality-as-gate, proven-paths/pre-declared-gate-from-reference-noise,
  incidents/numerics-parity/020, incidents/serving-api-engine/003.
- G-S1 TPU (`gate:spec_greedy`, scripts/tpu/spec_greedy.py): the 21 `spec_prompts` (§7) x `n_new` 512, greedy,
  spec_decode[1] at the launch K. Every emitted token t_j is scored on the same prefix by two ordinary paths:
  (P) the production score program over prompt + spec tokens (prefill path, no strict-thinking mask, so gap_P >= the
  masked gap) and (D) a teacher-forced one-row decode-step replay of the same tokens (decode path, strict-thinking
  masks); gap = max logprob - logprob(t_j). gap_j = min(gap_P, gap_D): a token one ordinary path itself emits is not
  off-argmax (the S2 check_greedy rule). Token 0 is emitted by the prefill program in both engines and must equal the
  ordinary prefill's token. Classes: agree (gap_j = 0), near tie (< `spec_near_tie` 0.1), fragile
  (< `spec_s1_bad_gap` 3.8), BAD (>= 3.8, or a token the strict-thinking masks ban).
  PASS iff (1) per prompt, (agree + near tie) / n >= `spec_s1_top1` 0.83; (2) pooled #BAD <= the
  `spec_s1_bad_conf` (0.99) quantile of Binomial(#fragile + #BAD, `spec_s1_bad_rate` 0.01); (3) health on every
  call; (4) n_compared = n_expected (21 x 512 = 10,752 unless a prompt ends on a stop id).
  Calibration (pre-registered, from data on disk before any S3 run; no S3 number used): 0.83 = floor2(0.880 - 0.05),
  the L4 v2.1 rule on the oracle's own +-1-ulp agree-or-near-tie (B6a; B6b gives 0.881 / 0.897); 3.8 = the p99 of
  the B6a +-1-ulp flip gaps (3.78), so by construction 1 % of the reference's own chaos flips exceed it: the BAD
  count is judged by a binomial bound on that rate, never by max-over-n (audit #12: a max rule fails a correct
  engine). Report-only: the ordinary decode[1] free-running from the same prompt, its first divergence and that
  token's class (DR#14: never a gate); the acceptance histogram. Must-FAIL control: every spec token replaced by its
  successor, scored on the same rows by the same two paths (P: score program with shifted targets; D: the replay's
  alternate targets). Program mutants (slack 0 without the window gather, tau + 1) are CPU tests.
- G-S1 CPU (TINY, `tests/spec/test_spec_greedy.py`, S2c): spec tokens == non-spec greedy; the first divergence is
  excused only at a teacher-forced near tie (top-2 margin < 0.05 nat, as test_tiny_e2e: CPU R-row vs 1-row numerics
  differ at near ties, DR#14), and every spec token is scored teacher-forced: BAD (> 0.05 nat below the masked argmax)
  = 0. Mutants (no window gather with slack 0; tau + 1) must FAIL with a BAD token or a non-tie divergence.
- G-S3 same-prefix replay (same step as G-S1): at anchors every 64 spec tokens (8 per prompt; `gs3_anchors` adds
  positions, e.g. the first BAD token), on IDENTICAL state (prompt prefilled, then teacher-forced decode steps), the
  verify-shaped forward of R = K+1 rows (decode layer path, lane repeated, taps) vs R sequential one-row steps of
  the same tokens. d_r = |logprob_rows(t) - logprob_step(t)| at the spec token t. PASS iff p90 of d over all rows
  <= `spec_s3_p90` 1.51 and the share of rows whose argmax agrees (or either top-2 margin < 0.1) >= `spec_s3_top1`
  0.83; n_rows = R per anchor that fits (fewer anchors only when the generation stopped). Calibration: 1.51 = the
  L3 rule 1.5 x F (F = 1.00643, B6a), 0.83 = the `top1` rule (B6a); both fixed before S3 data. Report-only: max d,
  d by row index r, the prefill-vs-step delta on the same rows (in-run reference noise, never gating). Must-FAIL
  control: rows paired off by one (row r vs step r+1).
- G-S0 TPU (`gate:spec_wiring` + `gate:spec_wiring_variants`): acceptance per draft position k (P(tau >= k)) and mean
  accepted drafts per round at K = 7 over 8 spec prompts x 256 tokens; variants (block_causal, embed_cast,
  query_rows) = (true, bf16, block) [startup program], (true, f32, block), (false, bf16, block), (false, bf16, k).
  PASS iff the best variant >= `spec_s0_accept` 2.0 accepted drafts / round; < `spec_s0_floor` 0.5 = wiring wrong
  (SPEC-DECODE §9 S3, [E], pre-declared). Off-pod: draft hidden of one block vs the fp32 reference on the dumped taps
  (scripts/spec_wiring_ref.py), rel err <= `spec_s0_hidden_rel` 2e-2. Compiled collective counts of spec_decode[1]
  and decode[1] == the SPEC-DECODE §3 table (`programs.spec_collective_table`; a `spec.collective_table` override is
  recorded and must be copied into §3). Must-FAIL control: the acceptance of drafts = the emitted tokens shifted by
  one (host replay) stays < 2.0.
- G-S4 block-verification exactness (CPU, `tests/spec/test_block_verify.py`, S4): (a) the JAX accept
  (`spec/verify.block_verify` on the sampler's own `target_dist`, 32 fake devices, V 512, fast and exact nucleus
  paths, strict-thinking masks, K_eff < K and dead lanes) == the float64 NumPy ref (`spec/verify_ref.block_round_ref`)
  on the same uniforms / Gumbel noise: h within 2e-5, tau and the emitted token equal (a lane is excused only when
  some |u_i - h_i| < 1e-4); mutant "Q shifted by one step" must FAIL. (b) analytic, u and the residual draw
  integrated: V=5 K=3 (K_eff 3 and 1) and V=12 K=2 (ctrl2 reachable): for every prefix y of 1..K_eff+1 tokens, the
  stream law (this round's block, then the target chain) == the target chain law incl. top_p + masks, max abs err
  <= 1e-6; the Q-shift mutant FAILS. (c) TINY e2e (programs, b = 16 lanes): joint law of the first 2 decoded tokens
  after a fixed prefix, spec_decode vs decode, 4000 seeds each, chi^2 homogeneity on the pooled top-20 + other
  p > 1e-3, at mid sequence and at the S_max edge (K_eff < K) at T 1, and at mid sequence at T 0.7 (v2.6: the lane
  temperature must reach the verify target law); must-FAIL: the "every sampling lane verifies at T 1" program mutant
  at T 0.7. (d) 32 fake devices: Markov draft draws vs Q and
  residual draws vs the residual law (chi^2 goodness of fit on the top-20 + other, 4000 draws, p > 1e-3); mutant no
  chip fold FAILS. Plus: greedy lanes in a sampling program emit the greedy program's tokens.
- G-S5 sampling on TPU (`gate:spec_sampling`, scripts/tpu/spec_sampling.py, `ergo_tpu/runtime/spec_gates_s5.py`):
  T = 1, top_p 0.99, strict thinking (the spec prompts end on ctrl1), launch K, `spec.sampling` true.
  (1) Law (v2.10; v2.9 / v2.6 judges below for the record): per law prompt (2, evenly spaced over the 21 spec
  prompts) and per law temperature (1.0 and 0.7), the prefix = prompt + the prefill's sampled anchor (fixed seed),
  prefilled once; per seed (2000) the lane scalars are restored (rows >= pos are never read before they are
  rewritten, SPEC §5) and the gate-only probe builds of spec_decode[1] (one round; spec arm) and decode[1] (two
  steps; ordinary arm) run: the production bodies + one output (the raw logit rows the tokens are drawn from, a
  per-chip int32 bit checksum of each row, the round's drafts and, with `spec.sampling`, Q_1 (the draft law of
  d_1, + its checksum; (h)); no collective added; with the probe off the production HLO is byte-identical,
  test_probe_off_spec_programs_keep_the_pre_probe_hlo). Every token is judged
  against the law of the row that drew it, P = the sampler's law of those logits (T, top_p, the row's strict-thinking
  mask; spec/verify_ref `target_law_ref`): y_1 (spec: verify row 0 -> P_v; ordinary: decode step 0 -> P_d) and
  y_2 | y_1 = v* (v* = the argmax of the arm's own y_1 law, fixed before the seeds: a fixed sequence index and value,
  no selection on acceptance; spec: verify row 1 when the round emitted >= 2 tokens, else the next call's verify row
  0, each such y_2 against its own row (block verification is lossless, so given y_1 = v* each continuation follows
  its row); ordinary: decode step 1). An entry PASSes iff all of:
  (a) calibrated fit: for each of the four samples (spec y_1, ordinary y_1, spec y_2 | v*, ordinary y_2 | v*), the
      Monte-Carlo p-value of Pearson's statistic on Cochran bins (a token gets its own bin iff its expected count is
      >= 5, the rest pool into "other", merged into the smallest bin while "other" expects < 5; bins from the laws,
      never from the data) under the exact multinomial null of 100,000 draws (seed 20261204 + prompt, T, arm) is >
      `spec_s5_chi2_p` 1e-3. Why MC and not Cochran + chi^2 alone: P is known exactly, so the null is exact at any n
      with no asymptotic approximation; Cochran's bins only choose a powerful statistic. CPU simulation of an EXACT
      sampler at n 2000, top_p 0.99, peaked long-tail laws at the lane temperature (V 151552 / 262144, top1
      0.73-0.98, Zipf tails, T 1 and 0.7; scripts/gs5_v210_calibration.py, 20,000 replicates per law): false-FAIL
      rate 0.00075-0.00140 (sd 0.00022 per law) vs the v2.9 top-20 chi^2 0.0064-0.157 (nominal 1e-3).
  (b) no token of zero probability under the drawing row's own nucleus and no call that emitted no token (OTHER):
      hard FAIL. The device compares the mass before (fast path, f32 cumsum over the C k = 2048 candidates) or the
      strictly-larger mass (exact path, f32 tree sums + psum) with top_p in f32; a sampled token excluded by the f64
      law whose compared mass is within the band 1e-5 + C k 2^-24 (= 1.32e-4 at 32 x 64; worst-case sequential f32
      scan over the candidates + the z, lse, exp roundings with |lse| <= 64) of top_p is "edge": INVALID, not FAIL; a
      law whose band holds > 1e-3 of softmax mass is ambiguous: INVALID. The margin is reported. (A device-style f32
      nucleus drawn 100,000 times per law in the simulation gave 0 hard FAILs.)
  (c) cross-program TOLERANCE (not a noise bound; amended 2026-12-04, adversarial review): TV(P_v, P_d) <= tv_bound(T,
      top_p) = 0.9 (1 - e^-q90/T) + 0.1 (1 - e^-2.57/T) + (1 - top_p), q90 = 0.123 (verify row 0): 0.206 at T 1,
      0.252 at T 0.7 (top_p 0.99); TV(verify row 1, decode step 1), when both arms condition on the same v*, with q90
      = 0.134 (the all-row p90; row-0 numbers do not describe row 1): 0.215 / 0.263. Inputs: s4-20261203-205451 G-S3
      (verify row vs ordinary step |dlogprob| row 0 p90 0.123, all rows p90 0.134, max 2.57 nat), i.e. the run whose
      G-S5 FAIL v2.10 re-judges, whose cause is "plausible, not proven" and whose logits were never saved: the
      tolerance is CIRCULAR for verify-forward defects (whatever made P_v != P_d there passes by construction), its
      0.9 / 0.1 split, the row-0 p90 + all-row max and the 1/T scaling are researcher choices that all loosen it, and
      the p90 has no confidence interval. These choices are FIXED by this text (no number of the v2.10 run enters
      tv_bound). Derivation as written in v2.10: |P_v(t) - P_d(t)| = max(P_v, P_d)(1 - e^-|d_t|), so TV <= 1/2 (E_Pv +
      E_Pd)[1 - e^-|d|]; |d| at a drawn token <= q90 w.p. 0.9 and <= 2.57 always, scaled 1/T, plus (1 - top_p) for
      the two truncations; 0.092 of the 0.206 is the single-sample max weighted 10 %. max |dlogit| is reported, not
      barred. What a G-S5 PASS therefore means: the production spec sampler emits exactly the law of ITS OWN verify
      rows (y_1, y_2, residual: (a), (b), (h)) and those rows agree with the decode rows within the tolerance. It is
      NOT a "lossless vs non-spec decode" result for cross-program gaps below the tolerance: a verify-forward defect
      of TV <= 0.206 (T 1) / 0.252 (T 0.7) passes (CPU, TINY: a draft-independent sigma 0.5 offset on the VERIFY
      forward gives TV 0.175 / 0.312 under the TINY tolerance 0.297 / 0.342 and PASSes both entries), and the v2.9
      hypothesized cause (a decode-only offset; test_spec_sampling_law_judges_own_program_under_decode_offset, TINY TV
      ~0.19 / ~0.23) is admitted by design; that test ENCODES this blind spot (its mirror case passes too). G-S3 (p90
      <= 1.51 nat) stays the other forward-path bound. The non-circular cross-program comparison (verify row 0 and the
      decode row each against an independent f32 reference at the law prefixes, a bar from a quantile with a
      confidence bound of a known-good source) is OPEN: it needs its own pre-registration; until then the serve
      decision reads a G-S5 PASS with this limit. Expected false-FAIL of (c) on an exact engine [E]: for peaked laws
      TV ~ |d| at the argmax (~ |d|/T tempered), so per entry ~P(|d| > T tv_bound): 0.6 % (half-normal fit to p90
      0.123) to 2.1 % (exponential fit) at T 1, 1.8-3.7 % at T 0.7; ~5-11 % per 4-entry run (no per-row data was
      saved to do better; reported, and counted in the budget below).
  (d) probe == production: over the first 200 seeds (`law_agree_seeds` >= 1, preflight) the production
      spec_decode[1] / decode[1] from the same state and seed emit every token of the probe's call, and for a seed
      among them whose spec y_2 came from a next call ("c2") the production continuation emits every token of the
      probe's next call: agreement 1.0 per arm (and c2 when it occurred), else (or missing) INVALID (same state +
      seed is deterministic; a mismatch proves the judged program is not the production one). Reported: the
      one-sided 95 % Clopper-Pearson upper bound of the flip rate (0 of 200: 1.5 %; the bar bounds the probe vs
      production flip rate only to that). The probe-OFF HLO is pinned (CPU TINY lowering, not the TPU geometry).
  (e) draft independence, non-vacuous: the row-0 checksums (verify and decode) and the Q_1 checksum equal on EVERY
      seed; full row-0 logits bit-identical on the first 16 seeds (`law_logit_checks` >= 2, preflight) and on every
      seed with a new draft vector (up to 48 more), with >= 2 distinct draft vectors among them (else INVALID:
      vacuous). Law-row variants (amended, adversarial review): every law row (verify row 0, decode row 0, Q_1, each
      y_2 row kind) depends on the prefix only and must be bitwise the first; a variant whose logits differ from the
      first row by more than 4 bf16 ulps (per token, of max(|x|, |x'|); a finiteness mismatch counts as infinite) is
      FAIL evidence (a draft- / seed-dependent law row is a losslessness violation, e.g. a stale-KV read); a variant
      within 4 bf16 ulps is INVALID (ULP-level, re-run). (Was: within the (c) tolerance INVALID, which left a TV-0.2
      stale-KV class INVALID with no fail reason forever.)
  (f) informative: y_1 test df >= 1 on BOTH arms, y_2 test n >= 50 and df >= 1, else "uninformative" (INVALID,
      never PASS). Degenerate laws (amended): after seed 0 of an entry (laws only, never tokens) the y_1 df of P_v and
      P_d at law_seeds is computed; if either is < 1 (e.g. a T 0.7 law with top1 >= 0.99 collapses to a one-token
      nucleus at top_p 0.99) the entry moves to the next spec prompt in index order not among the law prompts
      (`law_alternates` 3, pre-registered here; the skipped prompts are reported); all alternates degenerate =
      INVALID. What a df tells: at df 1 (every long-tail law of the v2.10 calibration: Zipf <= 1 tails over ~150k
      tokens, only the top-1 token expects >= 5) the y_1 / y_2 tests are a binomial test of the top-1 frequency, blind
      to any defect that keeps P(top1) (power = alpha); concentrated tails (Zipf 1.1-1.2, top1 0.3-0.9) give df
      5-29 (section 2 of scripts/gs5_v210_calibration.py). The minimum-detectable binned TV at 90 % power (noncentral
      chi^2 approximation at the MC threshold; deviations inside one pooled bin are invisible) is reported per
      sample, not barred; power is barred by (h) and (g).
  (g) device power control (must FAIL; amended, adversarial review: the v2.10 lane-temperature mutant certified only
      that tokens reach the judge, a temperature change moves the top-1 mass that a df-1 test sees): a third gate-only
      probe build, spec_decode[1] with the resample-on-reject verifier (build_programs(probe_resample=True):
      block_verify draws the correction from P_{tau+1} instead of the residual; the production and law-probe HLO
      unchanged), runs 1000 first rounds (`law_power_seeds`, seed_base + 10^6) from the entry's prefix at the lane
      temperature, judged by the residual test (h) against the entry's own r (and the y_1 fit). It runs at every entry
      whose PRE-RUN simulated power (residual_mutant_power from the recorded P_v and Q_1 at the entry's rejected
      fraction x 1000 rounds) is >= 0.9 (reported); the run needs >= 1 such entry (else INVALID: uncalibrated); every
      run control must be detected (residual zero-weight token or p <= 1e-3, or y_1 p <= 1e-3), else the gate is
      INVALID (cannot discriminate); its verify row-0 / Q_1 checksums must equal the entry's (else INVALID).
  (h) residual test (amended, adversarial review: the y_1 fit has almost no power against resample-on-reject at
      production acceptance; the reviewer measured per-entry power 0.002-0.08 at top1 0.9-0.98, acceptance 0.7-0.9):
      the spec probe also returns Q_1 (the draft law of d_1: z = draft logits / T over the full vocab, Markov step 1,
      no top_p / mask, as block_verify reads it) and d_1 per seed. Block verification emits y_1 = d_1 iff tau >= 1
      (P_1(d_1) >= Q_1(d_1) forces h_1 = 1; else the residual weight of d_1 is 0), and on tau = 0 draws y_1 from
      r = norm((P_v - Q_1)+) with noise independent of the selection. So the rejected rounds (y_1 != d_1) are judged
      against r: a token of zero residual weight beyond the f32 band (Q_1 - P_v > 1e-4 max(P_v, Q_1), outside the
      nucleus band) = hard FAIL, within it = INVALID; the calibrated fit (a) of those tokens vs r at p <= 1e-3 = FAIL.
      (The token-level acceptance frequency min(1, P/Q) does NOT hold under block verification, whose tau = 0 rate
      depends on later rows; it is not tested.) Power: per entry the simulated power of this test against
      resample-on-reject at the observed rejected count (d_1 | tau = 0 ~ norm((Q_1 - P_v)+), token-level [E]; y_1 ~
      P_v; visible only when y_1 != d_1) is reported, and the run's combined power 1 - prod(1 - power) over its
      entries must be >= 0.99, else INVALID ("underpowered", more law_seeds): the defect is one code path present at
      every prefix, and on a very peaked law with an underconfident draft the mutant is nearly harmless there (TV
      ~2e-4, power ~0.37 at top1 0.98). CPU evidence (scripts/gs5_v210_calibration.py section 2, V 151552, n 2000,
      Zipf 1.1-1.2 tails, Q_1 = target logits + N(0, sigma^2), sigma 0.3-1.0, acceptance 0.65-0.99): exact-sampler
      false-FAIL of the residual test 0-0.002 at alpha 1e-3 (exact MC null); power vs resample-on-reject 1.000 on
      every law with top1 <= 0.9 (y_1 fit: 0.006-1.0, e.g. 0.007 at top1 0.9, bug TV 0.006) and 0.37 / 1.0 / 0.97 at
      top1 0.98 (bug TV 0.0002-0.006; y_1 fit 0.000-0.023).
  INVALID outranks FAIL in the sealed status (gates.seal); an entry's `fail_reasons` are kept and an INVALID run
  with any of them counts as FAIL evidence for the serve decision (spec.sampling stays off). Reported, not barred:
  max |dlogit|, the v2.6 two-sample homogeneity p, TV(verify row 1, next-call row 0), every seed's tokens, per-entry
  seconds (probe calls, c2 calls, agreement, judge incl. host MC and power simulation, power control). Gate wall
  (law part) [E] (amended): ~0.25 s per seed pair (2-step decode; per-seed multi-host gathers of the row / Q_1
  checksums and drafts on 8 hosts, +10-30 % over v2.9) x 2000 + ~100-600 c2 calls (2000 P(y_1 = v*) P(tau = 0)) +
  200 production pairs + 1000 mutant control calls + ~1 min host MC and power simulation ~ 12-15 min per entry, x 4
  ~ 50-60 min, plus three probe compiles (CPU TINY: ~105-135 s per entry at 600 seeds incl. the mutant compile).
  Expected false-FAIL / false-INVALID of an exact engine (amended, full list): <= 4 entries x 5 fits (4 + residual)
  x 1e-3 = 2 % (Bonferroni; FAIL); (c) ~5-11 % per run [E] (FAIL, see (c)); run power controls not detected <= 10 %
  each by their pre-run power (INVALID; simulated ~1 on the section-2 laws); law-row variants 0 on a deterministic
  engine (FAIL / INVALID); edge / ambiguous nucleus or residual tokens (INVALID; 0 hard FAILs in 1.2M f32-device
  draws); uninformative / degenerate after alternates and "underpowered" (INVALID; law-dependent, not estimable
  before the run's laws are read).
  (v2.9, never run: chi^2 of each arm vs its own law on the top-20 + other, chi^2_df tail, report-only TV and
  agreement. v2.6, the judge of s4-20261203-205451: the two-sample chi^2 homogeneity of the two arms on the pooled
  top-20 + other, p > 1e-3.) (2) Mean target logprob: 16
  prompts x 512 tokens per arm (same prefill seed: same anchor), every token after the anchor scored teacher-forced by
  the production score program (raw T = 1 logprob, same scorer for both arms); d_i = per-prompt mean (spec) - mean
  (ordinary); PASS iff |mean d| <= `spec_s5_se` 2 x sd(d)/sqrt(16). (3) residual fallback count 0, health on every
  call, n_compared = n_expected. Must-FAIL controls: the spec sample with the most probable tokens of P_v (>= 10 % of
  its mass; v2.9, was: the ordinary arm's most frequent token) relabelled "other" (law; a wiring check, judged by
  (1a)), the v2.10 device power control (1g), and the spec tokens scored against their successors (logprob); all must
  FAIL. By construction (2) fails a
  correct engine with probability P(|t_15| > 2) ~ 6 % (a 2-SE rule, as written in v1): a single FAIL of (2) with (1)
  and (3) passing is re-run once with `seed_base` + 10^6 before it is chased (DR#31 spirit; pre-registered here).
  What a PASS of (2) means (v2.6, reported not re-barred): the result carries `detectable` = 2 SE, the smallest
  per-token mean bias this run could flag (CPU sd(d) ~0.3 nat -> ~0.15 nat/token at n = 16 [E]); a smaller bias
  passes. (1) is the losslessness evidence (first decoded token, two temperatures); (2) is a cross-check.
- G-S1 / G-S3 on the sampling program (v2.6): with `spec.sampling` true every spec call, all-greedy ones included,
  runs a different compiled program than the S3-gated greedy one (extra consumers of the logits, 1 all-reduce + 1
  all-gather + Gumbel draws per round: playbook compiler-xla-compile/020, a different compile is a perturbation).
  The S4 ladder therefore runs `spec_greedy` (the §9 G-S1 / G-S3 judge and bars, unchanged) on that program before
  serve may use it; "greedy lanes bitwise == the greedy program" is a CPU-only result [CPU].
- prompt_logprobs + spec is rejected; the verify program is AOT-compiled and counted (DR#28, DR#10, DR#15).
- G-S6 early-divergence rule (v2.11, scripts/tpu/spec_speed.py `prefix_rule`): FAIL when the median over setups of
  the first UNEXCUSED divergence of the spec stream from the ordinary greedy stream is < `min_prefix_agree` 8. A
  divergence is excused when the spec token's gap to the argmax of its own prefix (production score program) is <
  `excuse_nat` 3.8 (= `spec_s1_bad_gap`), and B's own text after it is judged the same way (agreement_cover's
  `first_unexcused`); an entry without a score keeps its raw first divergence (fail closed). Rule name
  "median_first_unexcused_v2"; the v1 rule "median_first_div_v1" (median raw first divergence >= 8) judged every run
  up to prod1-20261204-021000 and still judges those runs. Must-FAIL control per gating group: A's stream with every
  token id + 1, judged as a spec lane, must FAIL the rule, else INVALID (`prefix_control[g].failed_as_expected`).
  What the rule adds, stated plainly (amended 2026-12-04 after review, before any v2 run): with every entry judged,
  v2 is IMPLIED by `min_agree_cover`: both read the same first_unexcused u and cover = u / n, so at 2k (n 277 / 553)
  median cover >= 0.5 already forces median u >= 138 >> 8. The prefix rule fails where the cover rule passes only on
  an unjudged entry (fail closed); it is no longer an independent raw-divergence check of the DR#27 kind, and its
  gating power on judged entries is the cover rule's. The control's scope: its stream leaves A's text at token 0 at a
  gap far above `excuse_nat`, so it shows the scorer is not blind and does not excuse everything; it detects only
  divergences at gaps >= `excuse_nat`. Divergences to a token within 3.8 nat of the argmax (a near-tie bias, e.g. a
  verify row that picks the runner-up whenever the top-2 margin is < 3.8) are excused BY DESIGN and pass at any
  position (tests/spec/test_spec_prefix_judge.py pins it); that class relies on G-S1 / G-S3 (verify vs decode
  correctness) only. A non-default `prefix_rule` or `excuse_nat` is a bar override (INVALID unless
  allow_bar_override "TINY"): either one loosens the cover and prefix rules at once.
- Spec-path variant parity (v2.11, scripts/tpu/variant_parity.py `spec: true`): a runtime variant adopted in the spec
  path needs, on a spec launch, bitwise production == variant through spec_decode at every served K and spec lane
  bucket: tokens (one-round and rounds_per_call calls), tau per round, per-call spec_stats, the verify logits of rows
  0..K of EVERY round of a probe stream (gate-only probe build run over the whole stream, `probe_rounds` rounds per
  call: per round and verify row the sha256 of the f32 logits, and the full f32 arrays of the first call; amended
  2026-12-04 after review, before any run: the first `probe_rounds` rounds alone saw ~10-20 % of a 64-token stream,
  and realistic bundle faults showed only in the logits), drafts and tau of every round; spec A-vs-A equal (else
  INVALID); control (mxfp8_act false) differs. Score / plain decode parity alone does not cover the spec path. CPU
  evidence for mxfp8_input_kernel / moe_row_gather needs kernels.moe "pallas" (the XLA MoE path ignores both flags).

## 10. Version log

- v1 (2026-12-03): initial contract (PLAN v2 B1/B2/B3).
- v2 (2026-12-03, audit 2026-12-03 A3/A6/B1/B6/L8/L13; needs the maintainer's sign-off under the change rule): L2 gates
  own_rel_err (oracle layer on the engine input) instead of added_rel_err, no B6 re-base of the L2 bars; L1 pins
  exact lowered rounding-point counts; L3 reports absolute NLL / top-1 and F_cache; `gate_progress` before the
  oracle; ladder `requires_deferred` (opt-in). No value in the block changed. Day2 integration (same v2, review
  findings): provisional dependents sealed INVALID + reason allowlist (§2); the L2 own-metric layer oracle obeys the
  inline policy (synthetic or partial-layer run only, else INVALID); `--apply-floors` never rewrites added_bar_*.
- v2.1 (2026-12-03 05:45 UTC, committed BEFORE any W4 parity number was read; W4 l3b1-20261203-053742 was still loading
  weights; maintainer-approved): calibration of the top-1 rules from B6a
  [M]. The oracle against ITSELF with +-1 bf16 ulp on the layer-0 input (engine vs engine-pert, MXFP8 on, prompts 65 +
  987) agrees on top-1 for only 904/1052 rows = 0.859; agree-or-near-tie 0.880; flip gaps p50 0.39 / p90 1.67 / p99
  3.78 / max 5.46 nat (22 of 148 flips are near ties); target |dlogprob| p90 1.89 (65) / 0.91 (987) = F. A fixed 0.95
  bar is stricter than the reference's own reproducibility and would fail a correct engine; "every greedy token
  matches" over 64 tokens likewise. New values: `top1` 0.83 = floor2(A_pert_agree_or_near_tie - 0.05);
  `decode_top1` 0.83 (same rule, per decode prompt); `decode_max_gap` 3.8 (p99 flip gap, rounded up). Power comes from
  the must-FAIL controls and the graded fault-injection tests (tests/integration/test_fault_injection.py). Per-layer
  noise of the perturbation (added_rel_err): 0.004-0.03 on layers 0-16, 0.11-0.29 on 17-24, 0.36-0.38 on 61-63 (open
  question: MXFP8 amplification? B6b mxfp8-off will tell).
- v2.2 (2026-12-03; maintainer-approved, pre-registered, calibrated from B6a (§8 and v2.1
  above: agree-or-near-tie 0.880, flip-gap p99 3.78, F = 1.00643) and B6b / W4 L4 (notes/r1-tpu-results.md);
  committed BEFORE any S3 code that produces data, no spec number exists on the pod): audit 2026-12-03 #4. §9 G-S1
  TPU "0 BAD over 10,752 free-running tokens" -> teacher-forced same-prefix judge (prefill-path AND decode-path
  opinion, near tie 0.1, per-prompt share >= 0.83, BAD gap >= 3.8 counted against the 0.99 binomial bound at rate
  0.01); G-S3 "max |dlogprob| <= 0.05" -> p90 <= 1.51 (1.5 F) and top-1 share >= 0.83; G-S0 TPU bars written out
  (SPEC-DECODE §9 S3 values, unchanged). New `spec_*` keys in §0, so spec bars do not move with an L3/L4
  recalibration. No L0b-L4 value changed. Not done here: the L4 0.1-nat recalibration the audit pairs with it.
- v2.3 (2026-12-03; maintainer-approved, pre-registered: committed before any pod run of the
  code it judges; no L0b-L4 or spec value changed). (a) audit #13 (DR#10): the compile-time CC0 census of EVERY
  production program (prefill, decode[b], score[cp], check_replicas) now pins the LOWERED `stablehlo.reduce_precision`
  count (`programs.ROUNDING_PINS`, key program kind / kernel signature / mxfp8_act / top-k). Values are measurements,
  not bars: TINY (top-k 4) and SMALL + real dims (top-k 8) on CPU, every row consistent across 1..4 layers
  (scripts/rounding_pins.py). Asserted (fail closed) for kernel signature "hlo" (CPU); "pallas-tpu" rows (real dims
  lowered for the TPU platform from the CPU host, equal to the real-dim XLA rows) are RECORD-ONLY until one pod
  launch shows observed == pinned in the receipt (`census.rounding.match`), then a separate commit adds "pallas-tpu"
  to `ROUNDING_ASSERTED`. Hatch: `compile_census_skip: ["rounding"]`. (b) audit #7 perf decision rule for
  `kernels.kv_take_fast` (configs/ladder_kvtake.json, notes/kv-take-handover.md), calibrated from the measured A/A
  spreads (perf1 and bkt runs: <= 0.3 %, b16 0.16 ms; psl2b <= 0.9 %): GO = variant_parity PASS, no census fail, and
  at b1 or b16 the variant slope below BOTH production arms by more than max(2 x the in-run A/A spread, 0.3 % of the
  production slope), with no bucket slower by more than the same margin. Otherwise keep the flag off.
- v2.4 (2026-12-03; maintainer-approved, pre-registered: still before any pod run of the
  code it judges; review of track kv-take; no L0b-L4, spec or v2.3 timing value changed). (a) kv_take census: at
  b = B a production decode with 0 compiled KV-shape gathers makes the census `uninformative` (not a FAIL, not a
  pass): the v2.3 "no census fail" clause then rests on variant_parity alone. (b) variant_parity
  `permute_lanes` (replaces `reverse_lanes`, an involution): rotation 1..b-1, 0 at b > 1, the last lane at b = 1;
  the receipt records the lanes sent. (c) rounding census: compiled reduce-precision >= lowered, asserted with the
  "hlo" pins, record-only (alarm) on pallas-tpu; adding "pallas-tpu" to `ROUNDING_ASSERTED` now needs every
  receipt `census.rounding.match` AND `compiled_ok` true.
- v2.5 (was the S4 track's v2.3; 2026-12-03; maintainer-approved; written with the S4 CPU code, BEFORE any S4/S5 run on
  the pod; no S5 number exists): §9 G-S4 and G-S5 spelled out (tests, statistics, binning, controls) with the SPEC
  §8 values unchanged (chi^2 p > 1e-3, 4000 / 2000 seeds, analytic err <= 1e-6, 2 SE); new §0 keys
  `spec_s5_chi2_p` 0.001 and `spec_s5_se` 2.0 carry them. Definitions added, not calibrations: two-sample chi^2
  homogeneity on the pooled top-20 + other (the ordinary arm is a sample, not a law), the logprob SE paired by prompt
  (prompt = the independent unit), the one-re-run rule for a lone logprob FAIL (the 2-SE rule's ~6 % false-FAIL rate
  is analytic, not measured). No G-S0 / G-S1 / G-S3 value and no L0b-L4 value changed.
- v2.6 (was the S4 track's v2.4; 2026-12-03; maintainer-approved; review of the S4 CPU code, BEFORE any S4/S5 run on
  the pod; no S4/S5 number exists): checks ADDED, no bar or value changed (§0 untouched). G-S4 (c) gains a T 0.7
  case and the "verify at T 1" wiring mutant (a reviewer mutant passed every T 1 test); G-S5 (1) is judged at T 1.0
  AND T 0.7 per law prompt (same bar, same seeds; +2 x 2000 seed pairs [E] ~10 min); G-S5 (2) reports its
  detectable bias; the S4 ladder re-runs G-S1 / G-S3 (spec_greedy) on the sampling program. CPU plumbing tests of
  the 2-SE rule use n = 8 and the TINY-only bar override (P(|t_2| > 2) ~ 18 % at the former n = 3).
- v2.7 (named "v2.3" in the gate-calib track's code, configs and tests, e.g. configs/ladder_heldout_v23.json,
  "GATES v2.3 §7"; 2026-12-03; maintainer-approved, pre-registered; audit 2026-12-03 #12 + the
  batched-vs-solo bar that bkt-20261203-153853 showed uncalibrated): (1) L4 oracle part: the max-over-n rule "no
  mismatch gap >= 3.8" becomes a pooled count, #BAD <= q0.99 Binomial(#fragile + #BAD, 0.01) (`decode_bad_rate`,
  `decode_bad_conf`); the per-prompt share rule 0.83 is unchanged. (2) decode vs re-prefill (v1: max gap < 0.1 nat,
  never calibrated) and batched vs solo (v1: first-divergence gap < 0.1 nat, never calibrated) become the re-prefill
  judge of §6 (`reprefill_*`), implemented in decode_parity and bucket_parity, with its own must-FAIL control (§2).
  (3) Held-out decode set (§7) for the v2.3 sign-off. Calibration: B6a / B6b only, the v2.1 / v2.2 numbers (§6
  "Calibration of v2.3"); no value of W4 L4, bkt or any batched / re-prefill measurement entered. A null key keeps
  the previous rule in code (gates.CONTRACT_DEFAULTS), so v2.2 results replay unchanged. The verdicts of existing
  runs under v2.3 are written only after this commit (notes/gate-calib-handover.md; commit order is the evidence).
- v2.8 (named "v2.4" in the gate-calib track's code and tests; 2026-12-03; maintainer-approved, pre-registered, before ANY held-out number exists
  and before any re-prefill-judge share was measured on any run; gate-calib review findings #1 / #4-#7): (1) the
  per-sequence bar of the re-prefill judge and of the L4 oracle part becomes the binomial off-argmax count of §6
  (`reprefill_off_rate` / `reprefill_seq_conf`, `decode_off_rate` / `decode_seq_conf`; null = the v2.3 / v2.1 share
  rule), because 0.83 per 64-token sequence without a multiplicity correction false-FAILs a correct engine 70-97 % of
  the time under the declared B6a model (§6 "Calibration of v2.4"); rate 0.12 and conf 0.99 are B6a / B6b / G-S1
  values, no W4 / bkt number entered. Known when this was written: the W4 L4 per-prompt oracle shares 0.9375-1.0
  (<= 4 off of 64; they pass both rules, no verdict changes) and the v2.3 verdicts of notes/gate-calib-handover.md.
  (2) The re-prefill control must fail on EVERY shifted sequence by rule (1) alone (was: the pooled verdict). (3) §6
  "<= 1 % by construction" for the BAD count is corrected to a conditional claim with its sensitivity. Disclosure for
  v2.3 (finding #6): the L4 count-rule FORM was chosen with W4's single 6.2-nat failing row already in
  notes/r1-tpu-results.md, and under v2.3 that exact FAIL becomes a PASS; commit order proves only that the verdict
  text came later. The count rule is audit #12's proposal (written before), and no v2.3 / v2.4 verdict on the v2 set
  is a sign-off; audit #12's "derive near_tie from the pert flip-gap distribution" is NOT done (near ties stay 0.1;
  the per-flip B6a gaps are not in the repo). Correction to the v2.3 entry: a v2.2 GATES.md did NOT replay under the
  v2.3 code (its missing keys made `contract_info` report values_missing -> INVALID); since v2.4 a key newer than the
  file's `version` (gates.CONTRACT_KEY_SINCE) is None, not missing, so an older contract file (gate.contract_path)
  runs its own rules. Sealing a todo still needs the contract sha the run launched with.
- v2.9 (2026-12-04; maintainer-approved; written AFTER the S4 run s4-20261203-205451, whose
  G-S5 (1) FAILED 3 of 4 entries (p 4.2e-5, 2.25e-7, 2.19e-15; one passed at 1.2e-3) under the v2.6 judge. That FAIL
  STANDS: no verdict of that run is re-read (DR#1, INC-021); v2.9 applies to runs launched after this commit). No bar
  or §0 value changed (`spec_s5_chi2_p` 1e-3, 2000 seeds, T 1.0 / 0.7, 2 SE). Changed: WHAT G-S5 (1) compares. v2.6
  compared the spec arm with the ordinary decode[1] arm (two-sample homogeneity), i.e. asked P_v == P_d; but the
  spec's first token follows the verify forward's row-0 law P_v (b*R rows) and the ordinary arm the 1-row decode law
  P_d, two different bf16 programs on TPU (same run, G-S3: verify row vs ordinary step |dlogprob| p90 0.134 nat, row 0
  0.123, max 2.57), so a lossless sampler can fail it (simulation: per-logit offsets of 0.2-0.35 nat reproduce the
  observed statistics; notes/gs5-law-fix-handover.md; plausible, not proven: P_v and P_d at the law prefixes were
  never saved). v2.9 judges each arm against the law of the program that drew it (probe builds return the logits),
  adds the ordinary-vs-own-law control (must pass), the drafts-independence of row 0 (bit-identical over 16 seeds)
  and a stronger relabel control (>= 10 % of P_v's mass; the top-1 token alone was weak on flat laws), and reports
  TV(P_v, P_d) and the v2.6 statistic. Disclosure: the judge was chosen knowing that the v2.6 judge had failed; its
  evidence is the CPU regression (decode-only logit offset: v2.9 PASS, v2.6 FAIL) and the must-FAIL mutants
  (resample-on-reject verifier, spec arm at another T, the T 0.7 entry verified at T 1), not the TPU data.
- v2.10 (2026-12-04; maintainer-approved; a PRE-REGISTRATION: written before any run of v2.9 or
  v2.10. The S4 FAIL s4-20261203-205451 STANDS (DR#1, INC-021); v2.10 applies to runs launched after this commit).
  Why: two adversarial reviews REFUTED v2.9 as a sound exactness test: (i) its top-20
  chi^2 with expected counts far below 1 false-FAILs an exact sampler at 1-21 % on peaked long-tail laws (nominal
  0.1 %; reproduced: 0.6-15.7 %, scripts/gs5_v210_calibration.py); (ii) zero-probability tokens folded into "other"
  (power 0 against a sampler that ignores top_p); (iii) the verdict judged the probe executables while probe ==
  production was report-only; (iv) TV(P_v, P_d) report-only, so any draft-independent verify-forward defect passed by
  construction (the v2.9 decode-offset regression passes any own-law judge); (v) the 16-seed bitwise check could be
  vacuous (identical drafts) and law_logit_checks 0 / 1 crashed / passed vacuously; (vi) only y_1 was tested on TPU;
  (vii) no power figure, and the relabel control cannot fail to FAIL. What v2.10 changes in G-S5 (1) (§9 (a)-(g)):
  the judge is a Monte-Carlo p-value under the exact multinomial null on Cochran bins (same bar `spec_s5_chi2_p`
  1e-3, same 2000 seeds and temperatures); hard FAIL on zero-probability tokens and empty calls (f32 band -> INVALID);
  TV(P_v, P_d) barred at tv_bound(T, top_p) derived from recorded noise only (G-S3 row 0 p90 0.123 / max 2.57 nat);
  probe agreement barred at 1.0 (fail closed); y_2 | y_1 = v* tested on both arms (decode[1] probe runs two steps;
  the spec probe returns verify rows 0 and 1, the next call supplies row 0 when tau = 0); draft independence on every
  seed (checksums) with >= 2 distinct drafts among the bitwise checks; df / n minimums ("uninformative" = INVALID);
  a device power control (calibrated lane-temperature mutant, power >= 0.999 at 500 seeds) that must FAIL; the
  minimum-detectable TV reported. This LOOSENS nothing that v2.6 barred except as stated: v2.9 removed the barred
  spec-vs-ordinary comparison (P_v == P_d); v2.10 restores a barred spec-vs-ordinary bound, but only at the size of
  the recorded cross-program noise (TV <= 0.206 / 0.252), not equality: a served law that drifts from non-spec
  decode by less than that is not caught by G-S5 (G-S3's p90 1.51 nat is the other bound). Known blind spots,
  disclosed: deviations confined inside one pooled bin (e.g. a 5 % leak of the untruncated law: binned power
  <= 0.3 %, caught by the zero-probability check with probability 0.63 at n 2000 in the simulation); defects at
  sequence positions >= 3 (CPU G-S4(b)/(c) only). New constants live in ergo_tpu/runtime/spec_gates_s5.py (echoed in
  every result as `bars_v210`), not as §0 keys: the §0 `version` is a float and "2.10" == 2.1 < 2.3 would make
  gates.CONTRACT_KEY_SINCE mis-replay older contract files; §0 is unchanged. Evidence (CPU, TINY + 32 fake devices,
  tests/spec/test_spec_s5_gates.py): unmutated gate PASS with every part (agreement 1.0, power controls FAIL);
  verify-only logit offset (sigma 2) FAILs by (c) while both own-law fits pass (FAILS on v2.9); decode-only offset
  (sigma 0.5, TV ~0.2 within the TINY bound 0.30 at top_p 0.9) PASSes while the v2.6 homogeneity judge FAILs;
  resample-on-reject verifier in the probe only: y_1 fit FAIL + INVALID by (d); synthetic-entry tests of (b)-(f);
  probe-off spec_decode[1] / decode[1] lowered HLO == the pre-probe sha256s. Upstream note (vllm-project
  tpu-inference @ 56fa4c6, tests/layers/jax/sample/test_rejection_sampler.py): its statistical test of the rejection
  sampler is uncalibrated (L2 distance to the target vs to random references shrinking >= 20x over n 10 -> 1e5, V 10,
  top_p 1, T 1) and never judges a nucleus law or a specific position; its padded-draft test (never accept -1 / wrap
  to V-1) is the analog of (b)'s sentinel, and test_host_flags_bit_exact (top_k / top_p host flags bit-exact) the
  analog of (d). Playbook rules applied: numerics-parity/021 (every bar from measured noise of the same comparison:
  (c)), numerics-parity/015 (M < 8 takes another dot path: the 8-row verify vs the 1-row decode differ by design,
  hence own-row laws + a noise-sized TV bar rather than equality).
- v2.10 amendment (2026-12-04, adversarial review, maintainer-approved; still a PRE-REGISTRATION: written before
  any TPU run of v2.10, so v2.10 means this amended text). An adversarial CPU review REFUTED parts of v2.10: (1) the
  y_1 fit has almost no power against the textbook resample-on-reject verifier at production acceptance (the
  gate's own must-FAIL mutant; per-entry power 0.002-0.08 at top1 0.9-0.98, acceptance 0.7-0.9; the TINY test caught
  it only because the TINY draft is poor); (2) the lane-temperature power control could not fail on a sound pipeline
  and said nothing about realistic defects; (3) the calibration laws all had df 1 (top-1 frequency only); (4)-(7) the
  (c) bound is circular (sized from the run under explanation, whose logits were never saved), loose (0.092 of 0.206
  from one sample max), applied to row 1 and to within-program variants without data, admits the v2.9 hypothesized
  mechanism (TINY decode offset TV ~0.19 / ~0.23) and lets a same-size verify-forward defect pass (reproduced by the
  reviewer: sigma 0.5 verify offset, TV 0.175 / 0.312, both entries PASS); the v2.10 text called it "derived from
  recorded noise only" and the handover / log presented v2.10 as a sound exactness test; (8) law-row variants within
  the bound were INVALID with no fail reason forever; (9) only the spec y_1 test was checked for df, degenerate laws
  were INVALID by construction, and the false-INVALID budget omitted most outcomes; (10) the agreement bar bounds the
  flip rate only to ~1.5 % and never checked the c2 continuation; (11) the wall estimate omitted c2 calls and
  per-seed gathers. Changes (§9 G-S5 (c)-(h)): NEW (h) residual test (rejected first rounds vs norm((P_v - Q_1)+),
  the probe returns Q_1 and d_1; zero residual weight = hard FAIL; combined simulated power vs resample-on-reject >=
  0.99 over the run's entries, else INVALID); (g) the device power control is now the resample-on-reject verifier on
  device (gate-only probe_resample build), run where its pre-run simulated power >= 0.9, >= 1 entry required, must be
  detected (the temperature control is removed); (c) renamed a TOLERANCE, its circularity and blind spot disclosed,
  its free choices fixed by the text, row 1 barred with the all-row p90 (0.215 / 0.263), and an [E] exact-engine
  false-FAIL of 5-11 % per run added to the budget; a G-S5 PASS is NOT "lossless vs non-spec decode" for
  cross-program gaps below the tolerance, and the non-circular cross-program comparison (independent f32 reference at
  the law prefixes, quantile + confidence bound from a known-good source) is open and needs its own
  pre-registration; (d) the c2 production continuation compared, flip-rate upper bound reported; (e) law-row
  variants beyond 4 bf16 ulps of the first row FAIL, within INVALID; (f) both arms' y_1 df, pre-registered alternate
  law prompts for degenerate laws (law_alternates 3), the df-1 = top-1-frequency limit stated; full false-FAIL /
  false-INVALID list and an amended wall estimate (~50-60 min for 4 entries [E], per-entry seconds logged). This
  TIGHTENS: it adds the residual test and its power bar, turns within-tolerance variants into FAIL evidence and adds
  the c2 agreement; nothing barred in v2.10 is loosened (the row-1 tolerance rises 0.206 -> 0.215 at T 1 with its
  input changed from the row-0 to the all-row p90, a disclosed +0.009). Playbook numerics-parity/021 is NOT met by
  (c) (its input is not the same quantity from a non-suspect source); that is stated, not claimed. Evidence (CPU):
  scripts/gs5_v210_calibration.py section 2; tests/spec/test_spec_s5_gates.py (the unmutated gate PASSes with the
  residual test and the on-device resample-on-reject control detected; the resample-on-reject probe mutant FAILs the
  residual test at BOTH temperatures; new pure tests for the residual test at a production-like law, ULP variants,
  c2 agreement, ordinary df; a gate test of the degenerate-law alternate); notes/gs5-v210-handover.md.
- Sign-off record (2026-12-04; maintainer sign-off; no bar or value
  changed): the v2.4 / v2.8 held-out sign-off of L4 + bucket_parity (§7, configs/ladder_heldout_v23.json) is
  ho24-20261203-224633 (commit a43bd8f, contract bf53a971): bucket_parity PASS (device, end of launch); L4
  decode_parity PASS after the off-device seal (2 CPU oracle shards w0 + w6, merged from the run's own tree 2026-12-04
  03:52): 488 / 488 rows compared, pooled BAD 0 of 21 off-argmax (allowed 2), shifted-token control failed on all 8
  prompts. Record: notes/r1-tpu-results.md.
- v2.11 (2026-12-04; maintainer-approved; written AFTER the spec_speed run
  prod1-20261204-021000 FAILED the v1 early-divergence rule: "2k/b1/B4: spec stream leaves the ordinary greedy stream
  at median token 7.0 < 8" (first divergences 26, 7, 7, 124, 3 at top-2 gaps 0.201, 0.0, 0.018, 0.086, 0.0 nat).
  That FAIL STANDS: prod1 is judged by the rule it ran under (DR#1, INC-021); the v2 rule applies only to spec_speed
  runs launched after this commit, and no verdict of an earlier run is re-read (spec_speed.rejudge_prefix reproduces
  every recorded v1 verdict: tests/spec/test_spec_prefix_judge.py). No bar or §0 value changed (`min_prefix_agree` 8,
  `excuse_nat` 3.8 = `spec_s1_bad_gap`, `min_agree_cover` 0.5). Changed: WHAT counts as an early divergence (§9 "G-S6
  early-divergence rule"): an exact / near-tie flip between two correct bf16 programs (spec verify at K+1 rows vs the
  one-row decode) is not one. Calibration, from runs recorded BEFORE prod1 only (spec_speed s6, s6b, s6c, kctx;
  decode_parity rsB, ho24, rsC batched-vs-solo; scripts/spec_prefix_calibration.py over
  tests/fixtures/spec_div/recorded_runs.json, prod1 excluded by construction): 39 distinct honest divergences had
  top-2 gaps AT the divergence of 0.0-2.34 nat (p50 0.40, p90 1.87, 5 exact ties, none >= 3.8: at the divergence the
  bar is 1.6x the honest max; B's own LATER tokens, which v2 also judges, did reach >= 3.8 in 3 of the 12 judged
  honest entries, at tokens 253 / 441 / 645, and kctx 2k/B5 setup 2 has cover 253 / 553 = 0.457 < 0.5); honest first
  divergences start at token 1 (decode_parity b16 vs b1; the earliest spec-stream one is token 3): 8 of 44 < 8 with
  streams deduplicated by content (s6 setups 4 / 5 repeat setups 1 / 2), resampled P[median of 5 < 8] = 0.045 per arm
  pooled, 0.104 spec streams only (0.059 spec 2k only); v1 already failed the one 32k/B4 setup, the same stream in all
  four pre-prod1 runs (fd 3, gap 0.0; report-only group); the honest first-unexcused values (runs at excuse_nat 3.8)
  are 0 of 12 below 8 (one stream set, s6c == kctx; 9 of 12 censored at the overlap; smallest 253): treated as iid,
  the 95 % upper bound is per-setup p <= 0.22, P[median of 5 < 8] <= 0.075, not 0. Disclosure: the rule was chosen
  knowing that prod1 failed v1; its evidence is the pre-prod1 pool above and the must-FAIL control (CPU: a stream
  leaving A's text at a large gap FAILs v2; the in-run control must fail on the pod, else INVALID). Information only,
  never a verdict: prod1 under v2 would have no early unexcused divergence (2k medians 553 of 553). Same commit:
  variant_parity spec mode (§9 "Spec-path variant parity"), the evidence required before the glue bundle (or any
  runtime variant) is adopted in the spec path. Amended 2026-12-04 after review, BEFORE any run of the v2 rule or of
  spec mode (no bar changed): the figures above corrected (were "8 of 48, 0.036", "v1 failed in all four runs",
  "P = 0", "1.6x the honest max" unqualified); §9 now states that on judged entries v2 is implied by the cover rule and
  that the control detects only gaps >= excuse_nat (near ties excused by design, left to G-S1 / G-S3); a non-default
  prefix_rule / excuse_nat is a bar override; spec mode probes the verify logits of every round, not the first P.
  Renumbered at integration (2026-12-04, merge of spec-path-parity-fixes into main): written as "v2.10" on a branch
  parallel to main's v2.10 (G-S5 pre-registration); the text above is unchanged and its pre-registration statement
  holds as written (prod1 stays FAIL; the v2 rule applies to spec_speed runs started after the commit that introduced
  it). Same integration, because main made the glue bundle (mxfp8_input_kernel, moe_row_gather, sampler_one_sort,
  plan_slots_kernel) the production default: configs/ladder_spec_variant_parity.json now compares production (=
  bundle) against the OLD path (variant = the four flags explicitly false, which selects the old programs
  byte-identically); the GO rule reads "bundle (production) vs old path, bitwise in the spec path". No bar changed.

- 2026-12-04 decisions (maintainer-approved; no version bump, no bar changed; rules
  pre-registered in notes/mxfp8-rs1-handover.md before each run): (1) production plain decode at rs1 + glue bundle +
  rope_roll CERTIFIED at b 1 / 16 by the merged CPU-oracle verdict of hop-20261204-110505 (decode_parity PASS, v2.3
  held-out prompts and bars), replacing bitwise-vs-old-path for that placement; svp's FAIL stands as a record.
  (2) config.SPEC_BUNDLE_PIN lifted after hop PASS and the spec-only variant parity PASS greedy (svo-20261204-123107)
  and sampled (svos-20261204-124803); spec launches compile the production defaults.

- v2.12 (2026-12-04; maintainer-approved; a PRE-REGISTRATION: written before any run of the
  bucket_oracle gate, adversarial review): gate bucket_oracle ADDED (§6 bucket_oracle, §2 control row); no
  bar or §0 value changed, decode_parity / bucket_parity unchanged. Its counting unit is set here, before its first
  data: distinct sequences for m and distinct oracle rows for the pooled #BAD, because per-lane counting would count
  one BAD row once per lane that shares it (false-FAIL bias) and inflate m (looser per-sequence bar). Disclosed: the
  bkt2 / bkt2o / bkt2r re-prefill-judge counts (pooled bad 4 > 3, v2 decode set, notes/mxfp8-rs1-handover.md) were
  read before this rule and are its motivation; the rule is not applied to them and no bkt2 verdict changes. The
  sign-off run bko uses the held-out decode set (configs/ladder_bucket_oracle.json, sha c9957beb...).
