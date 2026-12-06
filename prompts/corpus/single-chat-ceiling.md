<!-- 3 analyses (round cost, tokens/round incl. trees+MTP, base step latency), each cross-checked -->
# Can one chat reach 200 or 300 tok/s with speculative decoding or MTP on this v4-64?

**Short answer: no for 300. 200 is not reachable with the current draft or with any step-time lever we know of. The only paper path to about 200 needs two long shots to land together: a retrained draft (the small model that proposes tokens) and every open step-time lever.** The realistic target is about 109-116 tok/s on device for one chat at 2k context, up from 102 today. Over HTTP on short prompts that is roughly 120-127.

## Why: the physics
- **Speed formula.** One chat's speed = L / round time, where L is the number of tokens accepted per round. 200 tok/s needs L = 0.2 per ms of round. Today the round is 33.76 ms and L is 3.384 (measured, ml2p-20261205-003018). So 200 needs L of 6.64, but K=5 can produce at most 6. Or it needs a 16.9 ms round, which is faster than today's plain 1-token step (18.5 ms).
- **The verify forward is about 90% of the round** (6 rows, 30.44 ms). Speculative decoding and MTP only raise L. They do not make the round cheaper.
- **The step is limited by latency, not by memory bandwidth.** It runs at about 11x its weight-streaming floor (estimate). Each token goes through about 130 all-reduces across all 32 chips, one after another. Each one costs a fixed 45-55 µs, plus waiting for the busiest expert row (2.5-3.4 ms per step). The MXFP4 kernel is limited by its decode arithmetic, not memory. Every collective lever tried so far is closed:
  - the Pallas all-reduce (P7)
  - the XLA-level psum variants
  - hot-expert replicas (rs1r8)
  - mesh changes
  - pipeline parallelism
  - two-microbatch ping-pong
- **At L = 3.38, 200 tok/s needs the 6-row verify at or below 13.6 ms (estimate). 300 needs about 8 ms.**
- **What 200 or 300 needs from the draft alone, at today's round cost.** Acceptance here is the chance each next drafted token is accepted. Today it averages about 0.78. The released draft can propose at most 8 tokens per round.
  - K=7: 200 needs about 0.965.
  - K=15 (16 verify rows): 200 needs about 0.93. This needs a new block-16 draft.
  - 300 needs about 0.988 at K=15, which is unrealistic for any draft.
- **MTP is not an option here.** The checkpoint has no MTP heads (1275 tensors, none of them MTP), so adding MTP means training a new draft. GLM MTP on this same hardware gave 0.95-1.02x (playbook dead-ends/mtp-on-collective-bound-step.md).

## Ranked plan (2k context, one chat, device numbers, cumulative; all [estimate] unless marked measured)
| # | Lever | tok/s after | Effort | Confidence | Experiment that proves it first |
|---|---|---|---|---|---|
| 0 | Today, K5 | 102 (measured) | - | - | - |
| 1 | More rounds per call (8 to 32) | ~102-104 (rpc INVALID; <= ~2% unjudged), ~0 over HTTP | 0.1 day, config only | done | A/B in the spec_speed gate (rpc-20261205-083143) |
| 2 | P7 diagnostic, then Pallas all-reduce for the attention output only | ~107-109 | 1 pod-day, then ~1 week | p ≈ 0.3 | xprof: does the in-program attention-output all-reduce run at ≤20 µs? |
| 3 | MXFP4 kernel audit, rework only if spills are found | ~108-111 | 0.5 day + 3 days | p ≈ 0.25 | Kernel audit for register spills |
| 4 | Pallas megafusion of the small per-layer ops between collectives | ~109-116 | 2-3 weeks | medium; not bitwise, needs CPU-oracle re-certification | 1-layer microbench, then decode_bench b6 |
| - | All step levers succeed | 124-127 (K7: 126-131) | 5-6 weeks | joint p < 0.1 | - |
| 5 | Retrained draft, acceptance 0.85 / 0.90 at K7 | 137 / 161 at today's round | weeks of training compute | low, unproven | Offline: measure the draft's acceptance and top-2 coverage on target-generated thinking traces |
| 6 | Acceptance 0.90 at K7 plus all step levers | **~197** | months | very low | Needs both 4 and 5 to succeed |
| 7 | n-gram / prompt-lookup drafting for repetitive text (code edits, quoting) | unknown, could be high on such text | days | unmeasured | Offline replay of real chats to estimate L |

**Not worth doing, already measured or modelled:**
- K6/K7: 0-3%, measured flat in every K sweep.
- K8: about 89, because 9 rows fall into the 16-row tile.
- Tree verify: equal to the plain chain at 8 rows; 90-95 at 16 rows.
- Smaller or fewer-chip draft: slower or no gain.
- Removing the draft cost entirely: at most about 108, and it is physically impossible because each draft depends on the previous verify.
- Batching chats: 141 tok/s in total with 2 chats, but each chat gets only 70.7.

## What is measured and what is estimated
- **Measured:**
  - Round time, L and acceptance per position (ml2p run).
  - Decode cost by rows: b1 18.55, b2 22.55, b5 28.16, b6 30.44, b8 32.76, b16 46.34 ms.
  - Collective census and wire/wait split (xprof).
  - The K sweeps.
  - The P7, rs1r8 and psum-variant NO-GOs.
  - 32k context: 78.4 tok/s; scale everything above by about 0.75.
- **Estimated:**
  - The draft/accept share of the round (about 1.95 ms, a residual).
  - The b6 breakdown (interpolated).
  - Every lever delta and probability.
  - The tok/s curve against acceptance (assumes flat acceptance per position).
  - Top-2 coverage (r = 0.4-0.7, never measured).
  - The 9-row verify cost (scaled from old ratios).
- **HTTP vs bench.** The 116-117 tok/s over HTTP comes mostly from a short prompt and easier text. Host effects alone add only about 3%.

## What to do next
1. Done: the rounds-per-call A/B (rpc-20261205-083143) is INVALID and stands; the unjudged gain is <= ~2%
   (rows 2-4 above were estimated on top of the original ~105, so they shift down by up to ~2 tok/s); rpc v3 is low
   priority.
2. Not run: the one-pod-day P7 diagnostic.
3. Done (see Follow-up measurements below): top-2 coverage of the real draft, and a prompt-lookup replay on
   synthetic gate sequences (a replay on real chats is still not done).
4. Conclusion: 200-300 tok/s for one chat is not achievable on this pod with spec decoding or MTP. A realistic goal is about 109-116 on device and about 120-127 over HTTP (the estimate at the top).

Sources:
- the internal measurement log and notes (unpublished; curated in docs/RESULTS.md)
- docs/SPEC-DECODE.md
- ergo_tpu/config.py
- TPU porting playbook (separate release): dead-ends/mtp-on-collective-bound-step.md
- the ml2p-20261205-003018 gate-spec_speed result (not published)

## Follow-up measurements (2026-12-05, both adversarially re-run)
- Prompt-lookup / n-gram drafting (docs/analysis/prompt-lookup-replay-2026-12-05.md): exact replay on 25 synthetic gate
  sequences (1361 tokens): n-gram alone L 1.06-1.24, best 57.4 tok/s (vs plain 53.9, DSpark 97); n-gram/DSpark hybrid
  <= +1% (upper bound; the verifier found the "extractive QA +15%" case was run-on text). Not worth building; needs a
  replay on real chat logs (code edits, quoting, multi-turn) before any decision.
- DSpark headroom (real draft model on CPU over tapped target hidden states, no-leakage check passed): top-2 coverage
  of the rejected mass 0.21-0.33; a width-2 tree is NO-GO at the measured verify cost (8-row tree ~97.6 vs K5 chain
  100.3 tok/s); even a chain at the top-2 coverage bound is ~117 tok/s. Conclusion unchanged: one chat ~109-116 tok/s [E]
  is the realistic ceiling on this pod (measured today: ~102); 200+ needs a much better draft AND a much faster step.
