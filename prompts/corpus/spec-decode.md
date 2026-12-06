# ergo-tpu: speculative decoding with the official DSpark draft (design v2, 2026-12-03)

> Public release note: design document kept as written (setup names redacted), except that the operator
> workflow sentences of the §9 conventions (who launches pod jobs, agent handovers) were shortened to
> "long pod jobs run detached". `notes/*` references point to unpublished development files; measured results
> are in `docs/RESULTS.md`. The §9 plan and the §10 open items are as of 2026-12-03. Outcomes: S3 PASS (block-causal
> bf16 chosen: accepted tokens per round at K7 were 3.010 causal bf16, 3.018 causal f32, 1.92-2.06 bidirectional, so
> the f32 embedding cast gave no gain), G-S5 sampling PASS at K5, K-by-context GO, 2-lane GO; L measured 3.38 (2k) /
> 2.88 (32k) at K5.

Scope: lossless speculative decoding for `ergo_tpu` on the v4-64 (32 chips, (8,4) mesh) with `Amazon-FMR/Ergo-dspark`.
It is a project requirement. Sources: `docs/reference/DSPARK-FACTS.md` (S1), `notes/s2-prior-specdec.md` (S2),
`notes/r1-tpu-results.md` (R1, TPU measurements), `notes/DONT-REPEAT.md` (DR#n), DESIGN §3.4/§4/§6/§8-9, and the code.
v2 applies the critiques in `notes/s3-specdec-critiques.md`; see the Review log (§11). Labels: **[M]** measured (where),
**[E]** estimate, **[U]** untested/unknown. "Step" = one ordinary b=1 decode step. "Round" = draft + verify + accept.

## 0. Decisions

1. **Draft placement:** 32-way sharded, same geometry as target attention (2 q heads/chip, kv head `c // 4`, MLP /
   `fc` / `o_proj` sliced by chip). 0.22 GB/chip of weights [E]. Replication (6.48 GB/chip) does not fit (§1).
2. **Taps:** bf16 residual output of layers [1,16,31,46,61] (= entering 2/17/32/47/62, vLLM +1 rule). Free in
   decode/verify (replicated `h`); prefill pays 6 all_gathers per chunk (§2).
3. **Verify = the ordinary decode layer path on R = K+1 rows of one lane** (rows repeat the lane at `pos..pos+K`).
   No per-row special code (GLM lesson). The only shape change allowed later is a "rows share a lane" global attention
   kernel (§4, S5).
4. **Rollback needs no copy:** local KV ring gets `ring_slack` = 128 extra slots, **unconditionally** (spec on or off,
   one layout; S2c: unconditional within a spec-enabled run, `local_ring_slack` stays 0 in spec-off runs so their
   programs are byte-identical to the pre-spec ones; slack 128 vs 0 is bitwise-equal ordinary decode, tested). Local attention gathers exactly today's 512 window slots in today's order, so ordinary decode stays
   bitwise unchanged (§5). Global and draft caches are length-masked. Commit = advance `pos`.
5. **Sampling:** greedy by argmax equality; stochastic by block verification (Sun et al. 2024) using the *same*
   `target_dist` code as the non-spec sampler. All on device in the `while_loop` (§6).
6. **K:** start K = 4 (R = 5, m=8 MXFP4 tile). Compile K ∈ {3,4,5,7} for S5. K = 8 needs the m=16 tile (R = 9 >
   8, `model/moe.py` pads to round_up(b, 8)) and is [U].
7. **Scope:** spec when ≤ `spec.max_lanes` (default 1) lanes are live, else ordinary `decode[b]`; every target
   forward keeps the draft context current. Not used: confidence head / adaptive verification (slower at c=1), trees.
8. **Order (DR#10/#26):** S0 measures verify cost on real weights first; spec is a MUST, so S0 picks K and levers (no
   go/no-go). K-independent CPU work (S2) may start in parallel.

## 1. Draft placement, HBM, staging

**Draft (S1 §2-3):** 3,238,110,721 BF16 params in one `model.safetensors` (6,476,228,114 B). `fc` [8192,40960],
`hidden_norm`; 5 Qwen3 layers (H 8192, 64 q / 8 kv heads x 128, SiLU MLP 16384, QK-norm, RoPE θ 1e6 rotate-half,
eps 1e-12, window 32768); `norm`; `markov_w1`/`markov_w2` [262144,256]; confidence head (not loaded). Embedding and
LM head are the target's `tok_embeddings` (f32) and `output` (bf16), both already vocab-sharded.

**Sharded layout** (chip c = e*4 + f; per chip, [E] arithmetic):

| draft tensor | chip block | MB/chip |
|---|---|---|
| `fc` [8192, 40960] | output rows `[256c, 256c+256)` | 21.0 |
| `layers.i.q_proj` [8192, 8192] | rows of q heads `[2c, 2c+2)` | 4.2 x5 |
| `layers.i.{k,v}_proj` [1024, 8192] | rows of kv head `c // 4` (dup. on the 4 feature chips) | 4.2 x5 |
| `layers.i.o_proj` [8192, 8192] | cols `[256c, 256c+256)`: f32 partial, then CHIP psum | 4.2 x5 |
| `layers.i.mlp.{gate,up}_proj` [16384, 8192] | rows `[512c, 512c+512)` | 16.8 x5 |
| `layers.i.mlp.down_proj` [8192, 16384] | cols `[512c, 512c+512)`: f32 partial, then CHIP psum | 8.4 x5 |
| `markov_w1`, `markov_w2` | vocab rows `[8192c, 8192c+8192)` (same as `output`) | 8.4 |
| norms, q/k norms | replicated | 0.2 |
| RoPE | **reuse** the target `rope_cos/rope_sin` f32 [S_max, 64] (same θ 1e6, D 128, per-frequency table); only the pairing differs (rotate-half vs interleaved). CPU test asserts table equality with the draft ref | 0 |

Weights total **218.6 MB/chip** [E] (235.4 with a separate RoPE table).

**HBM [E unless marked]:** draft KV = 5 layers x (k+v) x 128 x 2 B = 2.5 KiB/token/chip (20 KiB over 8 kv heads).
- Default (B=16, S=32768): KV 1.342 GB + weights 0.219 + ring slack 16x48x128x512 B = 0.050 -> **+1.61 GB**.
  `hbm_report`: 26.56 -> 28.17 GB, headroom 4.83 GB (≥ 4 GB rule OK). Measured programs are smaller: args 25.06 GB,
  prefill_1024 peak 25.59 GB/chip [M, R1 L3] -> ~27.2 GB with spec, ~5.8 GB free [E]; S3 admits the SUM (DR#6).
- (B=8, S=65536): draft ring 32768+128 slots: 8 x 32896 x 2.5 KiB = **0.674 GB**. Fits.
- (B=1, S=524288): draft ring 0.084 GB + weights; no extra RoPE table (reused). Fits.
- (B=16, S=49152): headroom ~2.7 GB -> spec **refused** by `validate()`. No `draft_kv_lanes < B` option (it would
  need a lane-to-slot map and a full re-prefill to refill; dropped).

**Staging:** S1 (§9). Loader: `GcsSource` allowlists `models/Ergo-dspark/`; `plan.py` plans a second single-shard
checkpoint (2 ranged header reads); each host reads only its chips' slices (~0.9 GB/host [E]); the receipt records
revision `dd6ea892…` and sha `810d1b73…87efae84`. License: MaaS above US$20M revenue needs an Amazon agreement.

## 2. Target hidden-state taps

`aux_L = bf16(residual OUTPUT of layer L)` for L ∈ (1,16,31,46,61) (= residual entering layers 2/17/32/47/62),
concatenated in increasing L to [T, 40960] (S1 §5.1). `decoder_layers_{decode,prefill}(..., tap_layers=())` returns `(kv, h, taps)`,
appending `h.astype(bf16)` *after* layer L in the unrolled loop (static tuple; empty = today's HLO). The existing
`taps=` debug hook stays for gates.
[V] Corrected in the S2 review (2026-12-03; the S1/S2 text said "entering L = output of L-1", one layer early): vLLM
`eagle3_utils.get_eagle3_aux_layers_from_config` maps `dflash_config.target_layer_ids` to aux layers id+1 ("Add 1 to
convert DFlash's aux layer id semantics"; `dspark_target_layer_ids` and top-level `target_layer_ids` too, only
deepseek_v41 exempt), and the Ergo model (EM l.155-159) captures the residual entering each aux layer. Ergo-dspark has
no `eagle_aux_hidden_state_layer_ids`, so vLLM feeds the outputs of layers 1/16/31/46/61. Gate:
tests/spec/test_taps.py (reference built from that rule; mutant = the old offset).

**Decode / verify** (`h` replicated f32 [R, H]; no collective for the taps):
1. `ctx_c = taps @ fc[c rows].T` -> [R, 256] local; 2. one CHIP all_gather -> [R, 8192] bf16 (exact: each element is
computed whole on one chip); 3. `hidden_norm`; 4. per draft layer `k = rope_half(k_norm(k_proj(ctx)), pos)`,
`v = v_proj(ctx)` for the chip's kv head; 5. write at `(lane, pos+r)`. Cost ≈ 42 MB weight reads (~0.04 ms) + one
4 KiB all_gather (88 µs [M, M1]) ≈ 0.13 ms per target call.

**Prefill** (token-sharded residual): at each tap layer all_gather `bf16(h)` [Cp, H] over CHIP, accumulate the local f32
[Cp, 256] fc partial; after layer 61 all_gather [Cp, 256] -> [Cp, 8192], norm, k/v. Cost by bytes: 5 x 16 MiB-out
all_gathers at ~853 µs/MiB-per-chip-in [M, M1] ≈ 0.43 ms each, plus the fc gather ≈ **2.6 ms per 1024-token chunk**
[E]; TTFT only. S3 compares it with the measured chunk time.

**Writers of draft context:** every target forward when `spec.enabled` (draft cache covers `[0, pos)` of every live
lane). Prefill writes follow `ring_write_prefill`: rows ≥ `n_valid` dropped; ring draft cache keeps the last W_d rows.

## 3. The spec round (on device, one `lax.while_loop`)

**Index conventions (single definition; `spec/verify_ref.py`, the JAX code and the tests use exactly these):**
- `pos` = position of the anchor `tok` (sampled, not yet in target KV). Drafts `d_1..d_K` sit at `pos+1..pos+K`.
- Verify row r (r = 0..K) has input `x_0 = tok`, `x_r = d_r`, position `pos+r`; its logits define **P_{r+1}**, the
  target distribution of the token at `pos+r+1`. Markov step k (k = 0..K-1, `logits_k`) defines **Q_{k+1}**, the law
  `d_{k+1}` was drawn from. So for i = 1..K: P_i = row i-1, Q_i = step i-1; P_{K+1} = row K (bonus).
- **τ = number of accepted drafts** ∈ [0, K]. Emitted = `d_1..d_τ, c` (n = τ+1 tokens); `pos' = pos+τ+1`, `tok' = c`.

```
carry: kv, dkv, tok[b], pos, live, gen, thinking, tl, out[b, N_out], counts, fin, reason, stats[b, K+1], chk
A draft   x = [tok, M x7] (M = 4) at pos..pos+7; embed(tok) (target table, 1 CHIP psum also carrying
          markov_w1[tok], owner-masked, exact); 5 layers on [8b, H]; attention = draft cache [0,pos) ++ block K/V
          (causal in block: `spec.block_causal`; block K/V never written); 2 CHIP psums/layer; draft `norm`;
          U = h @ output_local.T -> [8b, V/C]. Markov k = 0..K-1: logits_k = U_k + W2_local @ e_prev; local winner
          (argmax, or Gumbel-max on logits_k/T with chip-folded key) -> 1 CHIP all_gather [score, id, local lse,
          W1[local best] (256)] -> d_{k+1}, log Q_{k+1}(d_{k+1}), e_prev = W1[d_{k+1}]; keep local logits_k
B verify  rows r = 0..K_eff (K_eff = min(K, S_max-pos-1)); tokens x_r, positions pos+r, lane repeated;
          embed_decode -> decoder_layers_decode(rows, tap_layers) -> final_logits [R*b, V/C];
          per-row (thinking_r, tl_r) = update_thinking applied in order over d_1..d_r (lane state already has tok)
C accept  greedy: τ = leading count of d_i == masked argmax P_i, c = argmax P_{τ+1} (sampler's one all_gather)
          sampling: block verification (§6): 1 all_gather (+ exact-path collectives when needed)
          emitted cut at the first STOP id (reason 1, wins over reason 2 on the same token), at max_new-gen, S_max-pos
D commit  pos += n; tok = c; gen += n; thinking/tl scanned over emitted; out/counts/stats;
          draft context of rows 0..K_eff (taps from B) written at pos_old + r
```

`N_out = n_rounds x (K+1)`; `spec_stats` int32 [B, K+1] = histogram of τ; host reads one call behind (DESIGN §6.5).
The "distinct lanes" contract (`DecodeInput.lanes`, `decoder_layers_decode`) becomes "distinct (lane, position)
pairs"; `_decode_body`'s per-lane `.at[lanes].set(...)` must not be reused per row (test in S2).

**Collective table (b=1; the single source for `test_spec_program_collectives` and the compile-time census of
`spec_decode[1]` / spec-enabled `decode[1]`: `programs.spec_census`, fail closed; maintainer hatch
`compile_census_skip: ["collectives"]`; b > 1 has no table yet):**

| program / part | all-reduce | all-gather | note |
|---|---|---|---|
| `decode[1]`, spec off | 138 | 2 | [M, R1 L3 HLO] |
| `decode[1]`, spec enabled | 138 | 3 | + draft-context gather |
| spec round: verify part | 138 | 3 | same count as spec-enabled decode, R-row payloads |
| spec round: draft part | 11 | K | 1 embed + 2x5 layers; K Markov gathers |
| spec round: stochastic accept | 0 (+9 exact path) | 1 (+1 exact) | exact: 8 search psums + 1 [R,2] psum + draw gather |
| **greedy round total, K=4** | 149 | 7 | = 156 vs 140 per ordinary token |

S2c (implemented, `programs.spec_collective_table`, asserted on the compiled TINY programs by
`test_spec_program_collectives`): the greedy verify reads `target_dist` only, so it has no sampler exact-path branch
(8 key-search psums + 1 draw gather): **greedy round = 141 all-reduce / 6 all-gather at K=4** (130 + 11; 2 + K). The
stochastic accept of S4 adds its own collectives on top. Spec-enabled decode = 138 / 3 as above.

S4 (implemented behind `spec.sampling`, default false; `spec_collective_table`, asserted on the compiled TINY program
by `test_sampling_collective_table_is_the_compiled_census`): the sampling round adds 1 all-reduce (the [R, 2] psum of
the kept mass / need flag), the 8 key-search psums when the exact nucleus path exists statically (k < V/C), and 1
all-gather (the [C, b, R, 5] residual / bonus Gumbel winners): **sampling round = 150 all-reduce / 7 all-gather at
K=4** [E] (TINY, cand 4: 30 / 7, compiled). G-S5 reports `census_check` against the compiled TPU program.

## 4. Verify cost model and expected speed

**Rule** (PB coll-023): speedup = L x T_step / (T_verify(K) + T_draft), L = E[accepted drafts + 1]. GLM accepted
2.924/3 [M] and gained nothing because its verify cost grew with rows.

**Inputs.** Measured: 140 collectives per decode step [M, R1]; ~55 µs per all-32 collective at ≤ 64 KiB, 83.7 µs
psum at 1 MiB (slope > 200 GB/s/chip) [M, M1]; HBM ~1.2 TB/s/chip. The L1 MXFP4 bench (m=8 G=8 295 µs, m=16 G=32
660 µs, m=32 G=95 1609 µs [M]) is **wall clock per host-dispatched call** (`bench_mxfp4.py` l.107-113, DR#20): its
~177 µs intercept is most likely dispatch/sync, not in-step cost. v1's H-prop (36.9 µs/group) and H-aff (+177 µs/call)
are therefore withdrawn. v2 uses c_g = per active expert group per projection, in-program: **15 µs** (the slope
across the three points [E]) or **30 µs** (pessimistic [E]), plus 10 µs fixed per kernel call [U]. S0 replaces all of
this with an in-program slope on real weights.

Per MoE layer (63 layers): collectives as today (C2 [R,9,H] f32 = R x 295 KB grows by ≤ 7 µs at R=9 using the measured
slope); experts 2 x (10 + D(R) x c_g) where D(R) = busiest expert-row distinct experts; other work 75 + 3(R-1) µs;
+0.4 ms head/sampler/embed (+0.1 ms on verify); attention KV reads **grow with R x context**: the global kernel maps
each row to its lane's whole KV, 16 layers x 512 B per token per row per chip = 8 KiB x ctx per row.
D(R) from a uniform top-8 simulation (256 experts, 8 rows of 32, 20k trials) [E; S0 measures real routing]:

| rows R | 1 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|
| busiest-row distinct experts, mean / p95 | 2.56 / 4 | 6.59 / 9 | 7.68 / 10 | 8.73 / 11 | 9.73 / 12 | 10.64 / 13 | 11.52 / 14 |

T_draft ≈ **1.8 ms** [E]: 0.22 GB weights ≈ 0.18 ms; 11+K small collectives ≈ 1.2-1.4 ms; 8-row head (134 MB
`output` slice) ≈ 0.11 ms; draft attention ≤ 0.1 ms at 32K.

**Result at ctx 4K [E, all cells]:** ordinary step **18.9 ms (53 tok/s)** at c_g 15, **23.8 ms (42 tok/s)** at c_g 30
(DESIGN: 20-22 ms; R1 first-run guess 25-40 tok/s). tok/s at b=1 (speedup) vs acceptance length L:

| c_g | K (R) | verify / step | L = 2.0 | L = 2.5 | L = 3.0 | L = 3.4 | L = 4.0 |
|---|---|---|---|---|---|---|---|
| 15 | 3 (4) | 27.3 ms / 1.44x | 69 (1.30x) | 86 (1.62x) | 103 (1.95x) | 117 (2.21x) | 137 (2.60x) |
| 15 | 4 (5) | 29.7 ms / 1.57x | 64 (1.20x) | 79 (1.50x) | 95 (1.80x) | 108 (2.04x) | 127 (2.40x) |
| 15 | 5 (6) | 32.0 ms / 1.69x | 59 (1.12x) | 74 (1.40x) | 89 (1.68x) | 101 (1.91x) | 118 (2.24x) |
| 15 | 7 (8) | 36.2 ms / 1.91x | 53 (1.00x) | 66 (1.25x) | 79 (1.50x) | 90 (1.69x) | 105 (1.99x) |
| 30 | 3 (4) | 39.8 ms / 1.67x | 48 (1.14x) | 60 (1.43x) | 72 (1.71x) | 82 (1.94x) | 96 (2.29x) |
| 30 | 4 (5) | 44.2 ms / 1.86x | 43 (1.03x) | 54 (1.29x) | 65 (1.55x) | 74 (1.76x) | 87 (2.07x) |
| 30 | 7 (8) | 56.3 ms / 2.37x | 34 (0.82x) | 43 (1.02x) | 52 (1.23x) | 59 (1.39x) | 69 (1.64x) |

L ≤ K+1 and grows with K, so compare K at the L the draft really reaches (S3/S5). GPU: L ≈ 3.4 at γ=8, 1 user (S1 §9);
T=1 with thinking may be lower [U]. **Expected range at K=4: ~55-110 tok/s (L 2.5-3.4), ~1.3-2.0x** [E].
**Re-quote (audit 2026-12-03, B8; PLAN v3.1 MS10): DSpark b=1 70-95 tok/s [E] at ctx 4K, K=4, dependent on L measured
in S3.** 2.88 tok/step / (29.7 + 1.5 ms) = 92; the official block-7 "~2.9/step" gives α 0.669 -> 84-95; L = 2.5 gives
71-85. The L = 3.4 column uses a third-party GPU acceptance and is optimistic; the ordinary step under it (18.9 ms) is
itself [E] (PLAN quotes b=1 45-60 tok/s [E] at ctx 4K, A5). At 512K the gain shrinks to ~1.37x (below).

**Context (K=4, c_g 15, L=3) [E]:** 4K: step 18.9 / verify 29.7 ms, 1.80x; 32K: 19.1 / 30.7, 1.77x; 128K: 19.8 /
34.0, 1.66x; 512K (B=1 preset): 22.5 / 47.4, 1.37x. A "rows share a lane" global decode kernel (q tile [R*G, D],
per-row length mask pos+r+1, KV streamed once) restores ~1.8-1.9x at all lengths (S5 option). Break-even is
therefore context-dependent: auto-off uses a measured table by context bucket, not one constant.

**Runtime auto-off:** per-lane EMA of L from `spec_stats`; below break-even(K, ctx bucket) the lane runs ordinary
decode for `spec.backoff_calls` calls, then probes spec again. Below 0.5 accepted drafts/round over 64 rounds:
`spec_acceptance_collapse` alarm (a wiring bug signature: GPU CUDA-graph bug, Qwen swapped concat, S2 §1/§3).

**K by context (track spec-k-ctx, `spec.k_by_ctx`; preset `configs/spec_kctx.json`).** The engine runs the spec program
of K = `k_at(max live ctx at dispatch)`, where ctx is an upper bound of the position when the call starts on device
(`Engine._ctx_bound`): with pipelining (the serve default) the previous call is still in flight, so its per-lane maximum
(n_rounds x (K+1), or n_steps) is added; K never runs late past an edge and can switch at most one call early (exact under
full acceptance; test `test_engine_k_pipelined_never_lags_the_real_position`). The break-even bucket (`_Pending.ctx`)
still uses the position known at dispatch (one call behind when pipelined: <= rounds_per_call x (K+1) tokens; preset
break-even 1.646 vs 1.648 at the 4096 edge: immaterial; the kctx GO run later set 1.649 / 1.648); every K of the table is a startup program (AOT, DR#15) in the HBM SUM (DR#6);
`k` (the launch K) must be in the table; `()` = one K, programs and commands unchanged (lowered text equal, test).
Measured on v4-64, run s6b-20261203-192659 (r1 DSpark rows, [M]): ordinary b1 step slope 21.48 ms (2K);

| ctx | K | L | round slope ms | device break-even L = round / 21.48 | wall tok/s |
|---|---|---|---|---|---|
| 2K (2100) | 4 | 3.05 | 33.4 | 1.555 | 88.7 |
| 2K | **5** | 3.43 | 35.2 | 1.639 | **92.1 (2.02x)** |
| 2K | 7 | 3.69 | 38.9 | 1.811 | 88.1 |
| 32K (30720) | **4** | 2.52 | 35.4 | 1.648 | **73.0 (1.63x)** |
| 32K | 5 | 2.74 | 37.5 | 1.746 | 69.1 |
| 32K | 7 | 2.86 | 41.8 | 1.946 | 64.9 |

Gate-printed wall break-even (best K per bucket): [[30720, 1.646], [32768, 1.625]]. Derivation of the preset:
- K = the wall-clock best K per measured bucket (the gate's authority): K5 at 2K, K4 at 32K. On device slopes alone
  K5 would edge K4 at 32K (13.69 vs 14.05 ms/token, 2.6 %, inside the wall spread): the pod check re-decides it.
- Step function, no interpolation: only two contexts are measured and L falls with the text, not smoothly with ctx.
  Edge 4096: just above the 2K bucket's measured span (2100 + 256 generated + one call); past it the lower-regret K
  (K4 everywhere loses at most 3.7 % at 2K; K5 everywhere loses 5.3 % at 32K). Round costs grow only ~2 ms from 2K
  to 32K, so the 2K costs hold up to 4K.
- break_even per bucket = max(device round/step, wall) of the served K over the measured contexts it covers, with the
  2K step at 32K too (the 32K step is >= it: conservative): <= 4096: max(1.639, 1.646) = 1.646; > 4096:
  max(1.555, 1.648, 1.625) = 1.648. Margin L / break-even: 2.08 (2K, K5), 1.53 (32K, K4). The kctx GO run
  (kctx-20261204-005113) re-measured the 2K value: the shipped preset uses 1.649 (<= 4096) / 1.648.
- Cost of the second program [M TINY CPU, E TPU]: spec_decode lowered text 1.30x decode[1], +1.2 % per K; temp +0.6 %
  per K (the HBM SUM takes max(temp), so K4 next to K5 adds only its code); s6b compiled K4, K5 and K7 into one
  process and ran all three (its result's `hbm_after` holds that SUM). Compile: one more spec program at startup
  (cold ~ a decode-class compile; warm from the compile cache).

**Several live lanes (track multilane-spec, `spec.lane_buckets` / `max_lanes` / `spec.k_by_lanes`; presets
`configs/spec_2lane.json` + runtime preset `serve-spec-2lane`).** Up to `max_lanes` live greedy lanes run ONE
`spec_decode[b]` call (b = smallest spec lane bucket >= live) at K = `spec.k_call(b, ctx)` = min(`k_at(ctx)`,
`k_cap(b)`), ctx = the largest live context (the longest lane still picks the K row, then the bucket cap). The cap keeps
the verify block b*(K+1) inside one MXFP4 row tile: 2 lanes x K3 = 8 rows (the b1 K7 tile). Only the reachable
(K, b) pairs (`served_pairs`) are startup programs (AOT DR#15, HBM SUM DR#6): the 2-lane preset compiles spec b1 K5,
b1 K4, b2 K3 plus decode b1/b2/5/8/16. `validate()` refuses a multi-lane spec config whose verify rows
round_up(b*(K+1), 8) have no gated tile (`kernels/mxfp4/configs.required_tile_keys` lists them with spec on). More
live lanes, a sampling lane (spec.sampling off) or a lane in back-off -> the ordinary decode for all of them (decode[2]
under the preset, not decode[5]). Lanes join and leave between calls; a lane finishing inside a call is a dead row.
The per-lane EMA of a lane in a bucket-b spec call is compared with `spec.break_even_by_lanes[b]`
(`break_even_at(ctx, b)`; b1 keeps `break_even`); validate() refuses `break_even` with a spec lane bucket > min that
has no table. spec_2lane.json carries the b2 table measured by the GO rule's G3 (ml2p: 1.786 at <= 4096, 1.785 above; it
started as a provisional copy of the b1 values); G3 checks it against
the b2 group's per-lane `break_even_L_wall` (B ms per round / (A aggregate ms per token x b)).
`()` = the pre-track K choice (startup set and launch
program text unchanged, tests/spec/test_spec_multilane.py). Estimate [E, audit #15], made before bucket 2 existed: 2 lanes then ran decode[5]
(~33.7 ms per 2 tokens, ~59 tok/s aggregate); decode[2] ~70 tok/s; spec 2 x K3 ~150 tok/s. Measured (ml2p-20261205-003018): decode[2] 86.5 tok/s, 2-lane K3 141.4 tok/s
aggregate (1.64x); serve-spec-2lane GO. Pre-registered GO rule:
notes/multilane-spec-handover.md (scripts/tpu/spec_speed.py MULTILANE_BARS).

## 5. KV commit and rollback: none needed

Verify writes rows r = 0..K_eff at `pos+r` *before* attention, as decode does. With τ accepted, rows 0..τ are valid.

**Local layers (48, window 512 incl. the current token).** Ring arrays have **W_ring = 512 + 128** slots,
slot = position mod W_ring, in every mode. `attend_decode_local` / `ring_context` first **gather the 512 window slots in
today's order**: for s = 0..511, `p_s = p - mod(p - s, 512)`, `idx[s] = p_s mod W_ring`; the visibility mask is
today's. Same keys, same order, same length -> ordinary decode and prefill are bitwise unchanged by construction.
- *Inside one verify:* row i (position p+i) reads positions in [p+i-511, p+i]; a later row j > i wrote p+j, which can
  alias one of them only if (p+j) - q = 640m for q in that range, i.e. j-i+511 ≥ 640: impossible for K < 129.
  With W_ring = 512 row j would overwrite position p+j-512 that rows i < j still need (S2 §6 trap; DR#27).
- *Later rounds:* a rejected position r ∈ [pos', pos_old+K] aliases a read position q ≥ pos'-511 only if r-q = 640,
  but r-q ≤ K+511 < 640. Committed rows only overwrite positions already outside every future window.
- *Prefill / lane reuse:* `ring_write_prefill` keeps the last W_ring rows; the gather reads the last 512 in order.
- *Fallback* (if the gather costs > 1% of a step in S5): read all 640 slots (critic variant: slot order changes,
  ordinary decode no longer bitwise; slack stays unconditional and L3/L4 are re-run on that layout).

**Global layers (16, NoPE):** rows written at `pos..pos+K_eff` (≥ S_max dropped, FILL_OR_DROP); row i reads
`[0, pos+i+1)`; rejected rows sit at ≥ pos' and are rewritten by the next verify/step before any length-bounded read
(the GLM argument: 1,344 clean full-vs-written-span checks [M, S2 §2]).

**Draft cache** (5 layers; contiguous [B, S_d, 128] per chip; ring of 32768+128 slots when S_max > 32768). Context of
rows 0..K_eff is written at `pos+r`; the draft reads keys **< pos only**. For the ring variant the read uses
`ring_positions(pos)` (positions relative to the round's `pos`, keys < pos), *not* the per-query reconstruction of
`decode_local_xla`, which would expose rejected rows at [pos', pos'+K] to block queries. Block K/V live only inside
the round (concat attention, as tpu-inference `dflash_concat_attention`).

**Per-lane scalars** (pos, tok, gen, thinking, think_len, live) change only in D. Commit = emit (S2 §2.3).

## 6. Lossless sampling on device

**One target distribution.** `sampler.py` gets `target_dist(logits_local, consts, lane_rows) -> TargetDist(z, lse,
cand, keep_rule, exact_rows)`; `z` = strict-thinking-masked logits / T. Fast path: today's C*k gathered candidates
(a **superset** of the nucleus), sorted-prefix rule `cum - p < top_p`, ties chip-major / lower id; each chip derives
its local keep with the (v_c, id_c) threshold: x kept iff `z_x > v_c` or (`z_x == v_c` and `id_x ≤ id_c`). Exact path
(`_needs_exact`): `nucleus_key_threshold` cutoff s, keep iff key ≥ s. P(x) = exp(z_x - lse)/mass on kept ids, else 0.
`sample()` keeps its fast-path draw (replicated Gumbel over the sorted candidate list, `sampler.py` l.213-216), so
`test_sample_unchanged_after_refactor` is token-identical; spec only *reads* `target_dist`.
- P_i(d_i) on the fast path: `exp(z_d - lse)/mass` if d is a kept candidate, else 0 (no collective).
- Exact path: the kept mass and the owner's P(d) need s, known only after the 8 search psums -> **one extra psum of
  [R, 2]** (kept mass, owner P(d)); counted in the collective table.

**Per-row strict thinking (S1 §8):** row r uses `(thinking_r, tl_r)` from `update_thinking` over d_1..d_r starting at
the lane state (which already includes `tok`, programs.py l.281). A ctrl2 among the drafts closes thinking for later
rows; a masked draft has P = 0 and is rejected. Target rows only (draft unmasked, as vLLM).

**Greedy (T = 0):** τ = leading count of `d_i == argmax P_i`; c = argmax P_{τ+1}. Equals non-spec greedy whenever the
R-row and 1-row logits have the same argmax (near-tie rule, §8).

**Stochastic: block verification** (Sun et al. 2024; S1 §7; vLLM `rejection_sampler_utils` l.338-420, 600-690, 975-1015):
- Draft: d_i ~ Q_i = softmax(logits_{i-1}/T) over the full vocab (temperature only, per the recipe), exact distributed
  Gumbel-max; gathered local lse values give a replicated `log Q_i(d_i)`. Local Q_{i+1}(x) comes from kept local
  `logits_k` [K, V/C] + global lse (256 KB carry at K=8).
- Weights (replicated, log space): π_0 = 1, π_i = min(π_{i-1} P_i(d_i)/Q_i(d_i), 1); **h_i := 0 whenever π_i = 0**.
- One CHIP all_gather of per-chip [R, 3]: local partial of ρ_i = Σ_x max(π_i P_{i+1}(x) - Q_{i+1}(x), 0) and the
  local Gumbel-max winner (score, id) of that residual (of P_{K+1} for the bonus). Partials summed in chip order on
  every chip (identical results).
- h_i = ρ_i/(ρ_i + 1 - π_i) (1 if the denominator ≤ 0), h_K = π_K. **τ = largest i with u_i < h_i** (strict: jax
  uniform can return exactly 0), else 0. Correction = row τ's residual winner (π_0 = 1 for τ = 0); bonus if τ = K.
  If ρ_τ = 0 (all scores -inf; argmax would return id 0), draw from P_{τ+1} instead and count
  `spec_residual_fallback` in health.
- Rows beyond K_eff never enter π/ρ/h (no garbage or NaN from dead rows at the S_max edge).

**Randomness.** `spec_key(purpose, row) = fold_in(fold_in(PRNGKey(seed), TAG_SPEC + gen0), purpose*64 + row)`,
purpose ∈ {draft, u, residual}, gen0 = `gen` at round start (strictly increasing). **Every per-vocab-slice draw uses
`fold_in(spec_key, chip_index())`** (as `_sample_exact` does, sampler.py l.138); u_i is replicated (no chip fold).
TAG_SPEC = 2^30; `validate()` requires S_max < 2^30 and the engine caps gen < 2^30, so spec keys never collide with
ordinary `fold_in(PRNGKey(seed), pos)`. Mixed greedy/sampling lanes use `jnp.where` on temperature as `sample()` does.

**Stop ids / budget:** cut after the first STOP id (reason 1 beats reason 2 on the same token, as programs.py
l.282-288), at `max_new - gen` and `S_max - pos` (reason 2). Cancel as in decode.

## 7. Engine, state, observability

- `DecodeState.dkv`: 5 k + 5 v leaves, bf16 [C, B, S_d, 128], P(CHIP); empty tuple when spec is off.
  `Weights.draft: DraftWeights | None`. `SpecConfig`: `enabled=False, k=4, block_size=8, target_layer_ids=(1,16,31,46,61),
  mask_token_id=4, block_causal=True, embed_cast="bf16", lane_buckets=(1,), max_lanes=1, rounds_per_call=8,
  backoff_calls=8, markov_mode="exact"`. `RuntimeConfig.local_ring_slack=128` (not under `spec`: one layout).
- Engine: `{"op": "spec_decode", "b": 1, "n_rounds": …}` when ≤ max_lanes live and EMA above break-even; else
  `decode[b]`. Executor + followers learn the op. `compile_startup` AOT-compiles `spec_decode[1]` at `cfg.spec.k`
  and at every other K of `spec.k_by_ctx` / served (K, b) of `spec.k_by_lanes` (§4; the command then carries
  `"k"`); in serve mode other K values are
  refused (no live compile after READY, DR#15); K sweeps run in gate/bench mode.
- Self-check per call (fail closed): `counts ≤ n_rounds x (K+1)`, ids in vocab, no -1 within counts, `spec_stats` rows
  sum to rounds run. API rejects `prompt_logprobs` with spec (PB serve-004/005).
- Metrics (`/metrics` + JSON log): `ergo_spec_rounds_total`, `_drafted_tokens_total`, `_accepted_tokens_total`,
  `_emitted_per_round` (histogram 0..K+1), `_accept_by_position{k}`, `_round_seconds`, `_tokens_per_second`,
  `_mode_switches_total{reason}`, `_acceptance_collapse_total`, `_residual_fallback_total`.
- Receipt: draft sha, K, slack, break-even table, compiled collective counts vs the §3 table, reduce-precision op
  count of `spec_decode` == `decode` (DR#10). `--profile` splits a call into draft / verify / accept / context.

## 8. Parity gates (fail closed: assert `n_compared`; each has a mutant that must FAIL)

| gate | where | criterion |
|---|---|---|
| G-S0 draft wiring | CPU TINY + TPU real | CPU: sharded draft == fp32 NumPy ref (`spec/draft_ref.py`) == torch transcription of vLLM VD/VQ, TINY draft. TPU: real draft hidden/logits for one block vs the ref off-pod (taps dumped); per-position acceptance at K=7 greedy over 8 real prompts x 256 tokens with variants causal/bidirectional, embed cast f32/bf16, block = 8 rows vs K rows (bidirectional only: equal only under causal). Expect ≥ 2.0 accepted/round [E]; < 0.5 = wiring wrong |
| G-S1 spec greedy == non-spec greedy | CPU TINY (token-identical) + TPU | drafts: random, oracle (τ=K), always-wrong, real draft; ctx > W (wrap), stop inside a block, max_new mid-block, ctrl2 among drafts, S_max edge, lane reuse. TPU (GATES v2.2 §9): 21 prompts x 512 tokens, every spec token scored teacher-forced on the SAME prefix by the score program (prefill path) AND a one-row decode-step replay (decode path); BAD = off-argmax by ≥ 3.8 nat under both; per prompt agree-or-near-tie (< 0.1) ≥ 0.83, #BAD ≤ 0.99-quantile of Bin(#off-argmax, 0.01); free-running divergence report-only (DR#14). Mutants: no 512-slot gather with slack 0, τ off by one (CPU); successor-token control (TPU) |
| G-S2 KV / draft-context oracle | CPU | after N random-acceptance rounds: in-window ring slots, global `[0,pos)`, draft `[0,pos)` == teacher-forced prefill of the emitted sequence (bf16-ulp tol). Poison rows ≥ pos: **K = NaN** (absorbed by `where(vis, s, -inf)`), **V = ±3e4 finite** (0·NaN = NaN in P·V would fail correct code); outputs unchanged. Includes ctx > draft window on TINY (scaled W_d) for the draft ring |
| G-S3 same-prefix replay | TPU | verify-row (K+1 rows) vs ordinary-step logprobs from identical state at 8 anchors per prompt: p90 \|Δlogprob\| at the spec token ≤ 1.51 (1.5 F, B6a), top-1 agree-or-near-tie ≥ 0.83 (GATES v2.2; the v1 "≤ ~0.02" expectation was below the measured ±1-ulp floor F = 1.006); max, per-row-index Δ and the prefill-vs-step delta reported. Separates multi-row numerics from logic bugs (GLM lesson). Control: rows off by one |
| G-S4 block-verification exactness | CPU | (a) JAX == NumPy `spec/verify_ref.py`, mutant **Q shifted by one step** must fail; (b) analytic V=5, K=3, u integrated: law of the emitted prefix == target chain law incl. top_p + masks, err ≤ 1e-6; (c) TINY e2e, 4000 seeds, joint law of first 2 tokens spec vs non-spec, χ² p > 1e-3, incl. an S_max-edge case; (d) **32 fake devices**: draft and residual draws vs Q / residual law, χ² p > 1e-3, mutant = no chip fold must fail |
| G-S5 sampling on TPU | TPU | T=1, top_p 0.99, thinking: first-token law over 2000 seeds (top-20 + other, χ² p > 1e-3); mean target logprob of 16 x 512 sampled tokens spec vs non-spec within 2 SE |
| G-S6 speed | TPU | interleaved A B A B spec/ordinary, profiling off, ctx 2K and 32K: L, verify ms, draft ms, distinct experts per chip, wall tok/s. Ship the K with measured speedup ≥ 1.2x at 2K; auto-off table per ctx bucket |

`docs/GATES.md` gets the spec criteria (lossless definition, near-tie rule, G-S1/S4/S5 bars) committed by sha before
S3 data exists (DR#1, DR#28).

## 9. Staged implementation plan

Conventions. CPU: `export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=32` and
`PY=.venv/Scripts/python`. TPU: `scripts/ergo.sh launch …` (= `python -m ergo_tpu launch`); real flags only:
`--mode gate:<name>` (= `scripts/tpu/<name>.py` with `run_gate(ctx)`), `--gate-json @file`, `--runtime-json <json|file>`,
`--layers N`, `--mesh 8x4`, `--allow-dirty`. **Commit NEW files first** (untracked files are not shipped). Long pod jobs run
detached: launch, then poll in the background with `until scripts/ergo.sh logs --run-id $ID --rank 0 --tail 5 | grep -qE 'gate_done|worker_error|artifacts_upload'; do sleep 120; done`.
Results: `<run_dir>/gate-<name>.rank0.json`, uploaded to
`gs://YOUR_BUCKET/ergo-tpu/runs/<run_id>/rank0/`; summarized in `notes/r2-spec-results.md` (NEW, [M] labels).

**S0 — verify cost on real weights (no spec code)**
- Goal: in-program T_step(b=1) and T(R) for R ∈ {4,5,8,9} with real routing; D(R) per MoE layer from real consecutive
  tokens. Proxy for a verify of R rows: decode bucket R over R lanes holding prefixes `prompt[:n0+r]`, r = 0..R-1, of
  one real prompt (same rows, same routing, same per-row KV reads, same collectives as the v1 verify).
- NEW: `scripts/tpu/spec_verify_cost.py` (`run_gate` -> `gates.spec_verify_cost`); `ergo_tpu/runtime/gates.py`
  (`spec_verify_cost`: R prefills per bucket, decode calls with `n_steps` 4, 8, 16, least-squares slope, 5 reps
  interleaved with R=1, max_new 4096 so lanes stay live; `prefill_routes`: gate-only program returning top-8 ids per
  MoE layer); `model/moe.py` + `model/layers.py` + `model/forward.py` (optional `route_taps` list, static None in
  production); `scripts/spec_cost_model.py` (S0 JSON -> §4 tables); `tests/integration/test_px0_tooling.py::test_spec_verify_cost_tiny_8x4_and_cost_model` (TINY run
  of the gate; production decode HLO text identical with `route_taps=None`).
- Commands: `$PY -m pytest tests/integration/test_px0_tooling.py::test_spec_verify_cost_tiny_8x4_and_cost_model -q`; then
  `scripts/ergo.sh launch --mode gate:spec_verify_cost --runtime-json '{"decode_lane_buckets":[1,4,5,8,9,16]}' --gate-json @scratch/gate_prompts.json`;
  afterwards `gcloud storage cp gs://YOUR_BUCKET/ergo-tpu/runs/<id>/rank0/gate-spec_verify_cost.rank0.json scratch/`
  and `$PY scripts/spec_cost_model.py --in scratch/gate-spec_verify_cost.rank0.json`.
- Pass: n_compared = 3 prompts x 6 buckets x 5 reps; A-vs-A spread of the R=1 slope ≤ 3%; health true on all calls;
  slope fit R² ≥ 0.99. Decision: K = argmax of predicted tok/s at L(α = 0.72); record whether T(5)/T(1) ≤ 1.6.
- Budget: CPU 0.5 day; pod ~35 min (load ≤ 11 min [M 651 s], 4 extra decode compiles ~95 s each [M], measurement
  ~10 min) after the operator's L3 is done.
- Record: T_step, T(R) ms, D(R) mean/p95 per layer vs the uniform table, max routes per owner (DR#21), hosts' loadavg,
  updated §4 table in `notes/r2-spec-results.md`.
- Fallback: if T(5)/T(1) > 2.0, keep K = 3 and move S5's shared-lane attention + fused expert kernel (DESIGN P3) ahead
  of the K sweep; if routes are strongly correlated (D(5) < 5), try K = 5-7 first.
- Known problems: DR#26 (this step is the fix), DR#20 / PB coll-018, coll-017 (in-program slope, real weights, A-vs-A,
  loadavg), DR#7 (route taps only in a gate-only program; timings from production programs), DR#15 (extra buckets are
  in the startup set), DR#29 (detached + waiter).

**S1 — stage the draft weights once**
- Goal: `gs://YOUR_BUCKET/models/Ergo-dspark/` = `model.safetensors`, `config.json`, `SHA256SUMS`,
  `LICENSE.md`, `README.md` at revision `dd6ea892381880c614a3b6167efb37ebd6dc781f`.
- Commands (controller machine preferred: no pod impact; `hf` CLI availability there [U]; else a pod host
  `/dev/shm/ergo/stage-dspark` between operator jobs):
  `gcloud storage ls gs://YOUR_BUCKET/models/Ergo-dspark/` (non-recursive; skip all if complete);
  `hf download Amazon-FMR/Ergo-dspark --revision dd6ea892381880c614a3b6167efb37ebd6dc781f --local-dir $D`;
  `cd $D && sha256sum -c SHA256SUMS`;
  `gcloud storage cp model.safetensors config.json SHA256SUMS LICENSE.md README.md gs://YOUR_BUCKET/models/Ergo-dspark/`;
  `gcloud storage ls -l gs://YOUR_BUCKET/models/Ergo-dspark/`; delete `$D`.
- Pass: sha256sum OK for both files; listed size 6,476,228,114 B; header re-read by NEW `scripts/check_draft_ckpt.py
  --source gs://YOUR_BUCKET/models/Ergo-dspark` lists 62 BF16 tensors, 3,238,110,721 params (S1 §2).
- Budget: 15-60 min (upload speed of the controller [U]). Record: date, revision, sha, object sizes in
  `notes/r2-spec-results.md` and the loader allowlist commit.
- Fallback: pod host download (fast egress) between jobs, `/dev/shm` only, removed afterwards.
- Known problems: bucket guard (no recursive ls/du, only this bucket); DR#30 (no root-disk staging); DR#2 (sha before
  use; the loader verifies again at load).

**S2 — CPU TINY: draft, taps, ring gather, greedy spec == greedy**
- Goal: the whole greedy spec path on 32 fake devices, token-identical to non-spec greedy on TINY.
- NEW / changed files: `config.py` (`SpecConfig`, `local_ring_slack`, `validate`, `hbm_report` +3 lines);
  `synthetic/make_ckpt.py` (`make_draft_checkpoint`: TINY draft, real names/dtypes, single safetensors + config);
  `model/draft_weights.py`; `loader/layout.py`, `plan.py`, `source.py` (allowlist); launcher `--spec-json` (NEW flag in
  `cli.py`, `launcher/launch.py`, run.json `spec`); `model/forward.py` (`tap_layers`); `cache/kv.py` (W_ring);
  `model/attention.py` + `kernels/attention/api.py` (512-slot gather); `spec/draft_ref.py`, `spec/verify_ref.py`,
  `spec/draft.py`, `spec/markov.py`, `spec/verify.py` (greedy part); `runtime/sampler.py` (`target_dist`);
  `runtime/state.py` (`dkv`, `spec_stats`, lanes docstring); `runtime/programs.py` (`_spec_decode_body`,
  `mk_spec_decode`, collective table); `runtime/engine.py` (op, mode switch, EMA auto-off); `runtime/observe.py`;
  `tests/spec/*`; `docs/GATES.md` (spec section).
- Command: `$PY -m pytest tests/spec -q`, then the full suite `$PY -m pytest -q`.
- Pass: full suite 628 + new, 0 failed; `test_ring_slack_bitwise_no_change_nonspec` (ctx > W) bitwise; G-S1 CPU cases
  all token-identical; both G-S1 mutants FAIL; G-S2 passes with the K-NaN / V-finite poison; G-S0 CPU (sharded ==
  ref == torch transcription, max abs ≤ 1e-5 rel in f32 mode); `test_draft_plan_bit_exact_8_hosts`;
  `test_spec_program_collectives` == §3 table; reduce-precision count of `spec_decode` == `decode`;
  `test_engine_switches_spec_ordinary` (1 -> 2 -> 1 live lanes); `test_hbm_report_with_draft` == §1 numbers.
- Budget: 3-4 days [E]; suite ~8 min [E from 394 s M]. Record: test counts, HLO collective counts in STATUS.
- Fallback: if the 512-slot gather blocks the bitwise test, use the §5 fallback layout and schedule an L3/L4 re-run.
- Known problems: DR#27 / PB serve-003 (slack + mutant), DR#13 (k-row writes are a new write pattern: flat scatter,
  `mode="drop"`, re-run `gate_cache_write` in S3), DR#10, DR#19 (count table), PB proc-007 (every gate has a mutant),
  PB proc-019 (vLLM-source claims checked by the torch transcription and, on TPU, by acceptance).

**S3 — TPU greedy spec parity + wiring**
- Goal: G-S0 (real weights), G-S1, G-S3 on the pod, greedy, K = 7 for wiring then the S0 K for parity.
- NEW: `scripts/tpu/spec_wiring.py` (G-S0: acceptance per position, variants compiled lazily in gate mode, taps +
  draft hidden of one block dumped to the run dir), `scripts/tpu/spec_greedy.py` (G-S1 + G-S3, device `score` for
  margins), `scripts/spec_wiring_ref.py` (off-pod fp32 draft ref on the dumped taps, real draft weights).
- Commands: `scripts/tpu/run_single_host.sh your-tpu-w2 spec-cw scripts/tpu/gate_cache_write.py --mesh 1,4 --rows-per-lane 5 --out OUT`
  (`--rows-per-lane` NEW: the k-row write pattern); then ONE launch (as built, notes/spec-s3-handover.md):
  `scripts/ergo.sh launch --mode gate:ladder --verify standard --spec-json '{"enabled":true,"k":7}' --gate-json @configs/ladder_spec_s3.json --runtime-json '{"compile_census_skip":["kv_copy","collectives"]}' --run-id <id>`
  (steps spec_wiring -> spec_greedy -> spec_wiring_variants; G-S1 / G-S3 at K = 7, the K with the most verify rows;
  the census runs inside spec_wiring on the compiled programs, so a merged collective FAILS that step instead of
  killing the launch); then off-pod `$PY scripts/spec_wiring_ref.py --run <run_dir> --draft-dir <local Ergo-dspark>`.
  Prompts: `make_gate_prompts.py --spec-prompts 21 --spec-ladder-out configs/ladder_spec_s3.json` (21 real prompts,
  lengths incl. 600 and 1100 to cross 512/1024).
- Pass: G-S0 best variant ≥ 2.0 accepted drafts/round at K=7 (≥ 0.5 hard floor), draft hidden vs ref rel err
  ≤ 2e-2 (bf16 level); G-S1 and G-S3 by GATES v2.2 §9 (teacher-forced same-prefix judge over 21 x 512 tokens,
  n_compared = 10,752: per-prompt agree-or-near-tie ≥ 0.83, BAD (≥ 3.8 nat under both ordinary paths) within the
  0.99 binomial bound at rate 0.01; G-S3 p90 |Δlogprob| ≤ 1.51, top-1 share ≥ 0.83; the v1 "0 BAD" / "≤ 0.05"
  bars could not pass under the measured ±1-ulp chaos, audit #4); health true; compiled collective counts == §3
  table; HBM sum of startup programs + draft ≤ 33.0 - 4 GB.
- Budget: 2 launches x ~45 min (load 11 + compile ~12 + gates ~20) [E]; prefill tap cost vs chunk time recorded.
- Record: acceptance histogram per position and variant, chosen `block_causal` / `embed_cast`, G-S1 table (agree /
  near-tie / fragile / BAD), G-S3 per-layer Δ, compile times of `spec_decode[1]`, HBM.
- Fallback: acceptance < 0.5 -> run the off-pod ref first (wiring vs code), then the variants; BAD > 0 -> G-S3 on the
  first BAD prefix to split numerics from logic; never chase a near tie (DR#1, PB num-002; 1-day time box).
- Known problems: DR#3 (time each compile; judge by compiler CPU), DR#5/#12 (lengths crossing 512/1024, real text),
  DR#6 (admit the sum), DR#14 (near-tie excuse, no bitwise across shapes), DR#31 (3 clean repeats before closing a
  failure), DR#8 (MemAvailable ≥ 120 GB on rank 0 before the ref dump).

**S4 — stochastic lossless test**
- Goal: block verification + chip-folded draws exact on CPU, then law-level checks on TPU.
- NEW: `spec/verify.py` (block verification, residual fallback), `runtime/sampler.py` (exact-path [R,2] psum),
  `tests/spec/test_block_verify.py`, `scripts/tpu/spec_sampling.py` (G-S5).
- Commands: `$PY -m pytest tests/spec/test_block_verify.py tests/spec/test_spec_sampling.py -q`; then
  `scripts/ergo.sh launch --mode gate:ladder --spec-json '{"enabled":true,"k":7,"sampling":true}' --gate-json @configs/ladder_spec_s4.json`
  (steps spec_sampling (law at T 1.0 and 0.7), then spec_greedy = G-S1 / G-S3 on the sampling program, then the
  audit #14 K sweep spec_ksweep, see S5).
- Status (2026-12-03, CPU): implemented. `spec.verify.block_verify` (one [T,2] psum + one gather), Gumbel-max Markov
  drafts (`spec.markov.markov_sample`), `spec_decode` takes sampling lanes when `spec.sampling` (greedy lanes keep the
  greedy accept, bitwise == the greedy program [CPU]: on the TPU `spec.sampling` true is a different compiled program
  for every spec call, all-greedy ones included (extra logits consumer + 1 AR + 1 AG + Gumbel draws; playbook
  compiler-xla-compile/020), so the S4 ladder re-runs G-S1 / G-S3 `spec_greedy` on it and reports its greedy
  spec_seconds next to S3's). G-S4: (a) 47 lanes == ref, Q-shift 32 mismatches; (b) V=5 K=3 err
  5e-9 (keff 3) / 3e-9 (keff 1), V=12 ctrl2 2e-8, Q-shift 9e-3; (c) TINY χ² p 0.44 mid / 0.36 S_max edge at T 1, plus
  a T 0.7 mid case whose "verify at T 1" wiring mutant must FAIL (review spec-s4 W1), control p < 1e-30; (d) draft
  p 0.50 / 0.47, residual p 0.95, no-chip-fold p = 0.
- Pass: G-S4 a-d (analytic err ≤ 1e-6; χ² p > 1e-3; Q-shift and no-chip-fold mutants FAIL; S_max-edge case passes);
  G-S5 χ² p > 1e-3 over 2000 seeds at T 1.0 and 0.7 and mean target logprob within 2 SE (a low-power cross-check:
  `detectable` = 2 SE is reported); `spec_residual_fallback` = 0 in G-S5; G-S1 / G-S3 PASS on the sampling program.
- Budget: CPU 1.5 days [E]; pod ~45 min (2000 short prefills + rounds ≈ 10 min [E]).
- Record: χ² stats, logprob means/SE, fallback counter, exact-path frequency at top_p 0.99.
- Fallback: G-S5 fail with G-S4 pass -> compare the TPU `target_dist` vs `sample()` candidates on the same logits
  (sampler regression), then the per-row thinking masks.
- Known problems: DR#28 (losslessness criterion fixed in GATES.md before data), PB proc-007 (mutants), DR#14.

**S5 — tuning K, acceptance metrics, serving**
- Goal: pick K and levers by measured speed; enable spec in serve with auto-off.
- Commands: `scripts/ergo.sh launch --mode gate:spec_speed --spec-json '{"enabled":true,"k":4}' --gate-json @scratch/spec_prompts.json`
  (NEW `scripts/tpu/spec_speed.py`: G-S6, K ∈ {3,4,5,7} compiled in gate mode, ctx 2K and 32K, interleaved with
  ordinary decode, `--profile` once for the draft/verify/accept split); then serve:
  `scripts/ergo.sh launch --mode serve --spec-json '{"enabled":true,"k":<best>}'` and
  `scripts/ergo.sh bench --url http://<rank0>:8000 --concurrency 1 --requests 16 --max-tokens 512 --temperature 1.0`.
- K pick first (audit 2026-12-03 #14, implemented): `scripts/tpu/spec_ksweep.py` (measurement, last step of
  `configs/ladder_spec_s4.json`, or greedy-only `configs/ladder_spec_ksweep.json`): K ∈ {4,5,7} in ONE launch (launch
  K = startup program, others compiled lazily, admission recorded), L_K per temperature, T_round(K) and T_step by
  slope, decision argmax L_K / T_round (when a fit is noisy: r1 prior at R = K + 1, K4 R5 1.54 [M] / K5 R6 1.61 [E]
  / K7 R8 1.75 [M] × b1, verify-only (no draft cost: leans to a larger K; never a PASS)),
  `recommended_spec_json`; G-S6 then runs at that K.
- Pass: best K speedup ≥ 1.2x at 2K and ≥ 1.1x at 32K (else auto-off for that bucket); /metrics exports the §7
  counters; ordinary-step A/B with vs without the 512-slot gather ≤ 1% apart; serve soak n ≥ 100 with
  `ergo_live_compiles_total` = 0.
- Budget: ~1 h pod per sweep; each perf option ≤ 1 day CPU + 1 launch.
- Options (each kept only if measured faster and G-S1 still passes): (a) shared-lane global decode kernel (§4);
  (b) `markov_mode="candidates"` (top-16 per chip, W1/W2 replicated +0.27 GB/chip, saves K-1 gathers ≈ 0.3-0.6 ms
  [E]; lossless because verification uses the restricted q'); (c) fuse the anchor-embed psum into the context gather;
  (d) `max_lanes` 2-4; (e) K = 8 after an m=16 tile measurement; re-tune K after every DESIGN P2/P3/P4 lever.
- Record: L by position and prompt type (thinking vs answer), tok/s per K and ctx, break-even table, chosen config in
  the receipt.
- Fallback: speedup < 1.2x at the best K -> implement (a) and DESIGN P3 first, re-sweep.
- Known problems: DR#18/#21 (decide by step breakdown, straggler wait), DR#22 (re-run G-S1 after each lever), DR#23
  (log effective bucket), DR#15 (only the shipped K is AOT in serve), DR#16 (readiness = one real spec completion).

## 10. Open items and risks

1. Block causality, embedding cast, L at T=1 with thinking [U] (G-S0); real D(R) and expert cost [U] (S0; §4 is [E]).
2. Near ties between R-row and 1-row logits are excused, never chased bitwise. Paged draft cache for big presets: later.
3. Flagged, outside this file: "4.4 µs/Mweight, VPU-decode-bound" (STATUS/R1/DR) and S1 §11 "9-token verify ≈
   1-token decode, 2.3-3x" are superseded by §4 (wall-clock artifact; verify cost grows with rows).

## 11. Review log (v1 -> v2; critiques in `notes/s3-specdec-critiques.md`, each checked against code)

| critique | verdict | where / reason |
|---|---|---|
| c0-1 / c2-11 index conventions | applied | §3 single convention; G-S4(a) Q-shift mutant |
| c0-2 no chip index in keys | applied | §6 (`sampler.py` l.138 folds c); G-S4(d) |
| c0-3 / c2-1 slack breaks bitwise decode | applied | verified `_attend` reduces over all W slots in slot order. §5: c2's 512-slot gather + unconditional slack; c0's re-baseline as fallback |
| c0-4 NaN poison fails correct code | applied | G-S2: K NaN, V finite |
| c0-5 `u ≤ h` emits P=0 token; ρ=0 | applied | §6 strict `<`, h=0 if π=0, P fallback + counter |
| c0-6 / c2-4 fast/exact-path P(d) | applied | §6 (`sample()` sorted-candidate draw kept; +1 [R,2] psum on exact path, verified 8 psums precede s) |
| c0-7 stop precedence, K_eff | applied | §3 C, §6 |
| c0-8 / c2-8 draft ring writes/reads | applied | §2, §5 |
| c1-1 kernel bench is wall clock | applied | verified `bench_mxfp4.py` l.107-113; §4 rewritten, S0 measures in-program. STATUS/R1 text not edited (outside this file's write scope; §10.6) |
| c1-2 / c2-2 KV reads grow with R x ctx | applied | verified `decode.py` kv_map per slot; §4 context table, ctx-bucket auto-off, S5 option (a) |
| c1-3 C2 slope | applied | §4 uses the measured > 200 GB/s slope |
| c1-4 K=8 uses m=16 | applied | verified `moe.py` round_up(b, 8); K=8 [U] |
| c1-5 prefill tap cost by bytes | applied | §2: ~2.6 ms per chunk [E] |
| c1-6 / c2-7 HBM numbers, RoPE reuse | applied | §1: 0.674 GB at S=65536, 218.6 MB weights, target RoPE reused (verified [S_max, D/2] table, θ 1e6) |
| c1-7 / c2-5 collective counts | applied | §3 one table, baseline = spec-enabled decode, 140 [M] |
| c2-3 8-row block vs vLLM N rows | applied | G-S0 variant; equivalence only under causal |
| c2-6 `draft_kv_lanes < B` | applied | option dropped; spec refused at that preset |
| c2-9 lanes-distinct contract | applied | §3 docstring change + S2 test |
| c2-10 offline G-S0 needs 13 GB of target tensors | applied differently | real-weight acceptance runs on device (S3); off-pod ref needs only dumped taps + the draft weights |
| rejected | none | every critique held when checked against the code; c1's "1.4-1.9x" kept only as [E] (§4) |
