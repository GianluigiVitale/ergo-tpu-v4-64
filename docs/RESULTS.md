# Results (TPU v4-64, 32 chips / 8 hosts)

Curated from the internal measurement log of the project (one row per claim). Labels: **[M]** measured (run id),
**[E]** estimate. Status words follow [GATES.md](GATES.md): PASS / FAIL / INVALID, GO / NO-GO for pre-registered
decision rules. Environment: jax/jaxlib 0.11.2, libtpu 0.0.48.1, Python 3.12.

## Read this first (disclosures)

1. **Most headline runs have no raw artifact in this repo.** Only the files under `results/` listed in the last
   column are included; for the other rows (for example `hop`, `ho24`, `specrr`, `ml2p`, `bko`, `s4c`) only the run id
   is cited. The raw run directories lived on the project's private bucket.
2. **`contract_sha` mismatch.** Every verdict records `contract_sha` = `git hash-object docs/GATES.md` of the internal
   contract. The published `docs/GATES.md` is a redacted copy (no bar or value changed), so its sha differs.
3. **Prompt sets were regenerated.** The verdicts were measured on prompt sets built from an internal text corpus.
   The published `configs/` carry prompts rebuilt from the public corpus in `prompts/corpus/` with the same builders,
   lengths and geometry ([prompts/README.md](../prompts/README.md)), so the prompt shas recorded in `results/` do not
   match the published configs. Model outputs on the old prompts were removed: token arrays from
   `results/2026-12-05-cp2b2/oracle_verdict.json`, `text_head` from `results/2026-12-05-prompt-lookup/result.json`; the
   DSpark-headroom rank arrays (`ranks-*.npz`, which hold prompt ids and model outputs) are not published.
4. **Commits.** `launch_commit` / `main @ <sha>` values point to the private development history, not to this repo.

Setup-specific names (bucket, host names, internal IPs) in the included files are replaced by placeholders.

## Correctness (CPU oracle, pre-registered gates)

| claim | run id | verdict | evidence in repo |
|---|---|---|---|
| All 73 production `pallas_call`s AOT-compile on TPU v4 (L1a) | L1a | PASS 73/73 [M] | - |
| MXFP4 kernel gate (MX1) | MX1 r2 | PASS 100/100 [M] | - |
| L0b replica gate; L1 attention / cache-write / rounding gates | L0b, L1 | PASS [M] | - |
| Held-out L4 decode parity (prompts no calibration run saw) | ho24-20261203-224633 | PASS 488/488, 0 BAD [M] | - |
| rs1 placement correctness seal (decode_parity + prefill_parity) | rsB-20261203-215727 | PASS (CPU oracle 13/13) [M] | - |
| Production plain decode (rs1 + glue bundle + rope_roll, b1 / b16) vs the CPU oracle | hop-20261204-110505 | PASS [M] | - |
| Mid buckets b 2/5/8 vs the CPU oracle (bucket_oracle, GATES v2.12) | bko | PASS 886/886 [M] | - |
| DSpark S3 greedy speculative decoding | S3 | PASS [M] | - |
| G-S5 sampling exactness (GATES v2.10) at K5 | s4c-20261204-035305 | PASS [M] | - |
| Sharded CPU oracle real-weight cross-check (bitwise equal to single-host seal) | seal-l3b1 re-seal | PASS 13/13 [M] | - |
| L5 v2: serving over HTTP vs the CPU oracle | l5a2 / l5b2-20261205-044301, oracle l5o | GO, 869/869 rows, 49 sequences [M] | `results/2026-12-05-l5v2/oracle_verdict.json` |
| 2-lane DSpark serve preset (ml2p) | ml2s3-20261205-021113 | GO [M] | - |
| LC3 v3 arm Q (prefill_interleave + call_len_table) | lc3v3-{o,q}-r{1,2,3}, oracle lc3v3o | GO: 6/6 smoke PASS, oracle PASS 1599/1599 over 37 sequences (both arms, 6 runs) [M] | `results/2026-12-05-lc3v3/{verdict,lc3v3_eval,oracle_verdict}.json` |
| L5-4 mechanism test (oracle on the 5 flagged greedy loops) | l5m-20261205-141219 | PASS 768/768 rows, 0 BAD: loops are model behaviour, not an engine defect [M] | `results/2026-12-05-l5m/{verdict,oracle_verdict}.json` |

Records that stand (failures are kept, never re-labelled):

| claim | run id | verdict |
|---|---|---|
| W4 L3 / L4 under contract v2.1 (engine within the oracle's own +-1 ulp noise, F = 1.006) | W4 | FAIL [M] |
| Production DSpark spec_speed under the v1 prefix rule | prod1-20261204-021000 | FAIL (spec_speed v2 later PASS) [M] |
| Spec-path parity, bundle vs old path | svp-20261204-061009 | FAIL [M] (spec pin later lifted: svo / svos spec-only variant parity PASS) |
| bucket_parity v2.3 on b 2/5/8 (bad 4 > 3), later certified by bucket_oracle | bkt2-20261204-162005 | FAIL [M] |
| Cp256 tail prefill bucket (cp1b2) | cp1b2-20261205-022014 | FAIL [M] |
| Cp256 tail prefill bucket, paired (cp2b2): arm B prompts 65 / 70 p90 1.522 / 1.541 vs bar 1.5096; decode PASS | cp2b2-20261205-082345 | FAIL, Cp256 stays off [M] (`results/2026-12-05-cp2b2/`) |
| L5 GO (d) divergence judge | l5d-20261205-002301 | FAIL [M] (superseded by the L5 v2 GO, l5a2 / l5b2) |
| L5-4 soak attempt 1 (soak_sane: 5/129 greedy length-capped outputs looped) | l5s1-20261205-110954 | FAIL [M] |
| Rounds per spec call 8/16/32 (rpc): 5 stop re-prefills > 2; unjudged r16 +1.4%, r32 +2.1% | rpc-20261205-083143 | INVALID, stands [M] |
| Soak v3 / v3-Q (re-registered after the mechanism test), for either arm | - | NOT RUN: long-run serving stability is unmeasured |

## Speed

| claim | run id | number |
|---|---|---|
| First pod decode measurement, b1 | perf1 | 22.25 ms/step (44.9 tok/s) [M] |
| Fused relu^2 + MXFP8 qdq epilogue | - | -5.9% b1 / -6.8% b16, bitwise [M] |
| Glue bundle (mxfp8_input_kernel + moe_row_gather + sampler_one_sort + plan_slots_kernel), third run | glue3np-20261204-015533 | b1 20.90 -> 18.93 ms (-9.4%) GO [M] |
| rs1 expert placement | rsB-20261203-215727 | b16 52.43 -> 50.80 ms (-3.1%), b1 unchanged [M] |
| rope_roll ON | rr1 / rr2-20261204 | GO (all 5 pre-registered clauses) [M] |
| Plain decode at production defaults | glue2 / bkt2 / rr1 | b1 18.55 ms (53.9 tok/s), b2 22.55, b5 28.16, b8 32.76 (244 tok/s total), b16 46.34 ms with rope_roll (338 tok/s total at 47.32 ms before) [M] |
| Cumulative decode levers vs first measurement | - | about -17% at b1 [M] |
| DSpark K5, b1, 2k context (production bundle + rs1 + rope_roll) | specrr / specrrb-20261204 | 101.8 tok/s vs plain 51.1 (1.99x, accepted length 3.38) [M] |
| DSpark K5, b1, 32k context | specrr / specrrb-20261204 | 78.4 tok/s vs plain 49.9 (1.57x, accepted length 2.88) [M] |
| DSpark K5, b1, 2k context (b1 group of the 2-lane ladder) | ml2-20261204-152720 | 102.2 tok/s [M]; single-chat round 33.76 ms, L 3.384 (ml2p-20261205-003018) [M] |
| 2 concurrent chats, 2-lane DSpark K3, 2k context (device bench, gate:spec_speed) | ml2p-20261205-003018 | 141.35 tok/s aggregate vs decode[2] 86.46 (1.635x, ~70.7 per chat) [M] |
| Prefill device time per chunk (pm0) | pm0-20261204-222653 | 187.9 / 301.4 / 540.2 ms for 256 / 512 / 1024 tokens; cost model 79.12 + 0.4598*Cp ms [M] |
| Full 64-layer load (LD1 knobs) | diag2-20261203-222302 | 81 s on every rank (94.3-94.6 GB/host, 9.28 GB/s aggregate; was ~9 min) [M] |
| Compile at startup | L3 attempt 3, perf1 | warm ~45 s with the persistent cache, cold 380-618 s [M] |
| Serve startup HBM (L5 / ml2p serve startup) | - | sum 27.64e9 <= 29.0e9 per chip [M] |

Evidence in repo: prefill model `results/2026-12-04-pm0/`; load path `results/2026-12-03-load-audit/`; decode step
breakdown and collective census `results/2026-12-03-diag1/xprof_*.json`; measured floors behind GATES §8
`results/2026-12-03-B6a/b6a.json`; placement simulation `results/2026-12-03-expert-balance/`.

## Serving (HTTP, OpenAI-compatible server)

| claim | run id | number |
|---|---|---|
| L5 smoke, plain decode | l5a-20261204-191406 | 53 tok/s decode; TTFT 0.47 / 1.14 / 4.6 s at 106 / 2005 / 7991 prompt tokens (prefill ~1.75k tok/s) [M] |
| L5 smoke, serve-spec-2lane preset | l5b-20261204-192426 | 116-117 tok/s decode (short prompt, easier text); all-in 82 tok/s on a 106-token prompt [M] |
| Concurrency, LC3 v3 smoke workload, 16 concurrent | lc3v3 | baseline O: max decode gap 12.4-13.6 s, TTFT median 6.7-7.4 s, aggregate 12.8 tok/s; arm Q: max gap 0.61-0.62 s, TTFT median 4.5-5.2 s, aggregate ratio 0.983 [M] (`results/2026-12-05-lc3v3/lc3v3_eval.json`) |

## NO-GO and parked levers

Pallas all-reduce (P7: micro win, no end-to-end gain); XLA psum variants; hot-expert replicas `rs1r8` (rsC-20261204-003126);
`router_onehot` (not bitwise at b16); `kv_take_fast`; KV1 `local_ring_k_lhs`; Pallas local-ring decode (halted a TPU
core); prefill interleave arms L / LS (LC3+); Cp256 tail bucket. Also closed for one chat: mesh changes, pipeline
parallelism, two-microbatch ping-pong, tree verify, K6-K8, n-gram / prompt-lookup drafting (no gain on synthetic gate prompts; a replay on real chats was not done).

## Why one chat is capped near 109-116 tok/s on device at 2k context [E] (measured today: ~102)

The decode step is latency-bound: about 130 sequential all-chip all-reduces per token at ~45-55 us each, about 11x the
weight-streaming floor [E]; verify is about 90% of a speculative round. 200-300 tok/s for one chat is not reachable on
this slice; the single-chat analysis puts the realistic ceiling at about 109-116 tok/s on device at 2k context
(about 120-127 over HTTP on short prompts) [E], reached only if the open step-time levers land. Analyses: [single-chat ceiling](analysis/single-chat-ceiling-2026-12-05.md),
[DSpark headroom](analysis/dspark-headroom-2026-12-05.md) (`results/2026-12-05-dspark-headroom*/`),
[prompt-lookup replay](analysis/prompt-lookup-replay-2026-12-05.md) (`results/2026-12-05-prompt-lookup/result.json`).
