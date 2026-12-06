# DSpark acceptance headroom: top-2 coverage and width-2 trees (2026-12-05)

Asked by docs/analysis/single-chat-ceiling-2026-12-05.md (rows 5 and "Top-2 coverage, never measured"). Labels: [M] measured,
[E] estimate. Script: scripts/dspark_headroom.py (run / report / predict); tests: tests/spec/test_dspark_headroom.py.
Outputs: results/2026-12-05-dspark-headroom/ (rep-*.json = report, predict.json; the per-position rank arrays ranks-*.npz and run.log are not published:
they hold prompt ids and model outputs of the internal corpus).

**Short answer: a width-2 tree does not pay at the measured verify cost per row. The best 8-row tree gives ~97.6
tok/s vs 100.3 for today's K=5 chain, and 16 rows gives ~77 [E]. The rank-2 draft token catches only 21-33% of the
rejected mass [M, CPU], which is below the 0.4-0.7 the ceiling note assumed. If the chain's acceptance rose to the
top-2 coverage with no extra rows (a better draft, not a tree), L would be 3.95 and speed ~117 tok/s [E].**

## What data existed before this run
- TPU, counts only: acceptance `hist` / `by_position` per gate run. ml2p 2k/b1 K5: 528 rounds, by_position [0.7595,
  0.5568, 0.4356, 0.3523, 0.2803], so the conditional acceptance per depth is 0.760 / 0.733 / 0.782 / 0.809 / 0.796 [M].
  ml2p G-S1 (K3, 2 lanes): 21 prompts x 512 tokens, per-prompt L from 2.42 to 3.62 [M]. All of these prompts are one
  text family (corpus prose + a question, thinking on), so **no per-text-type TPU data exists**.
- No gate logs the draft's top-k or the emitted tokens per round. The only draft logits ever saved are one block
  (spec_wiring_dump.npz, the s3 run, about 6 rows). The serve_smoke JSONs in scratch/ have no token ids.
- CPU: an oracle cache entry has `argmax` / top-20 target logprobs per position. Only **two entries hold target
  residual taps** (all 64 layers, engine MXFP8 mode): `engine-656` (a 656-token review prompt: markdown + Python)
  and `engine-pert-987` (a 987-token prose prompt, layer-0 input perturbed by one bf16 ulp). Both are prompt text,
  not target-generated text.

## What ran (one CPU host, nice 19, 120 cores, ~10 min wall in total; /dev/shm copies removed)
The real draft (6.5 GB, f32 NumPy, draft_ref VLLM math) was run at every anchor of both sequences, K up to 7, with
taps h_out of layers 1/16/31/46/61 rounded to bf16 and the target tok_embeddings / output read from Ergo-mxfp4. Self-check:
the batched block matches draft_ref.draft_round per anchor (hidden rel <= 4.4e-6, identical drafts). At depth k the
target token is the target argmax of row p+k-1. A depth counts only while the true text equals the target's greedy
tokens (decode-faithful; censored after that), and only anchors that are themselves the target's token are used.

## Results [M, CPU, real draft on prompt text; n = anchors]
| | 656 review+code (n 309) | 987 prose (n 406) |
|---|---|---|
| depth-1 accept / top-2 / top-4 / top-8 | 0.693 / 0.783 / 0.851 / 0.896 | 0.623 / 0.756 / 0.840 / 0.904 |
| conditional accept, depths 2-5 | 0.72 0.75 0.72 0.76 | 0.65 0.67 0.71 0.77 |
| conditional top-2, depths 2-5 | 0.77 0.78 0.77 0.82 | 0.75 0.79 0.82 0.82 |
| chain K5 L (Kaplan-Meier) | 3.04 | 2.65 |

- Rank-2 share of the rejected mass, pooled: depth 1 0.33, depths 2-5 0.24 / 0.24 / 0.25 / 0.21. Ranks 2-4 together
  catch 0.41-0.55 of it [M].
- (a) Text type: code lines accept 0.79 at depth 1 and 0.80-0.85 conditionally at depths 2-5 (n 101 -> 30). Prose
  accepts 0.62-0.64 at depth 1 [M]. So text type matters more than tree width does.
- (c) Where acceptance collapses, depth 1, by the class of the target token: word-start 0.48-0.55 and word-piece
  0.59-0.64 are worst; newline 0.58-0.62 (n 12-13); punctuation 0.69-0.79; numbers 0.79-0.92 (n 28-39) [M]. Thinking
  close tags: **not measurable**, because there is no thinking in these sequences.
- The draft's confidence is well calibrated. When its depth-1 top-1 probability is >= 0.9, acceptance is 0.90-0.93
  (n 135-136); below 0.3 it is 0.09-0.18 [M]. This is a usable signal for adaptive K.
- Transfer caveat: on prompt text the depth-1 acceptance (0.62-0.69) is below the TPU decode value (0.76), because
  the target agrees with the true text only 42-49% of the time. predict therefore keeps the TPU conditional
  acceptance and transfers only the CPU rank-2 / rank-4 share of the rejected mass [E].

## Prediction [E] (predict.json; round = 3.32 ms draft overhead (33.76 - 30.44, by difference) + verify ms(rows))
Verify cost [M]: b6 30.44, b8 32.76, b16 46.34. Rows 7 -> b8, 9-16 -> b16 (tile rule). Tree-mask cost is not included.

| design | rows | L | round ms | tok/s |
|---|---|---|---|---|
| chain K5 today | 6 | 3.384 [M] | 33.76 [M] | 100.3 |
| chain K5, acceptance = top-2 coverage (0.84/0.80/0.84/0.86/0.84) | 6 | 3.95 | 33.76 | **116.9** (bound; needs a better draft) |
| best 7-row tree (chain + rank-2 at depth 1) | 7 | 3.46 | 36.08 | 96.0 |
| best 8-row tree (+ rank-2 at depth 1 and its child) | 8 | 3.52 | 36.08 | 97.6 |
| caterpillar (chain + rank-2 sibling at every depth) | 11 | 3.58 | 49.66 | 72.1 |
| best 16-row tree | 16 | 3.81 | 49.66 | 76.7 |
| full width-2 tree, depth 5 | 63 | 3.95 | unmeasured (> 49.66) | < 79.5 |

## What is missing and the cheapest way to get it
1. **Target-generated traces with draft ranks.** These are what (a) and (c) need over real decode text (code, math,
   JSON, thinking close tags). Cheapest is one TPU gate step. In the spec round, log per round the draft's top-4 ids
   at each depth (local top-4 per vocab shard, then a gather) plus the emitted tokens. A depth that is still on the
   target path has free-running logits equal to the teacher-forced ones, so this gives the exact rank-2/4 coverage at
   every depth up to and including the first rejection. Run it in one spec_speed / spec_greedy launch on a mixed
   prompt set. The cost is a [K, 4] int32 output per round and no new program shape.
2. Offline alternative (exact, any tree): a CPU oracle teacher-forced pass with taps of only layers 1/16/31/46/61.
   This needs a small `Job` change, because today's taps keep all 64 layers, about 2 MB per token. Cost: ~20 host-min
   per 1k tokens (from the bucket-oracle 7033 tokens / 2 hosts / 70 min), so 30 traces x ~1.5k tokens is ~15 host-hours,
   ~5 h on three CPU hosts [E]. Each host needs ~240 GB MemAvailable at the start, more than the hosts usually had
   free on a shared slice (the oracle script refuses below 120 GB).
   Then dspark_headroom.py run/report applies unchanged.
3. Decision value: the tree question is answered NO-GO whatever item 1 shows. Rank-2 would need to catch more than
   ~0.56 of the rejected mass at depth 1 before an 8-row tree beat the chain (gain 0.24 x 1.733 x share > the 0.233
   that L must rise by to cover the 2.32 ms longer round). Item 1 matters for draft retraining (the 117
   bound) and for adaptive K driven by the draft's confidence.
