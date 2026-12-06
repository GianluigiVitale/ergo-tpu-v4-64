# S1: Ergo DSpark speculative decoding: facts for the TPU implementation (researched 2026-12-03)

Scope: everything needed to implement DSpark speculative decoding for Ergo on the v4-64 engine. Every fact has a source.
Labels: **[VERIFIED]** = read from the file or code itself. **[DOC]** = read in prose (blog, model card, paper).
**[INFERRED]** = my own deduction. **[UNKNOWN]** = not found.
Local copies of the fetched code are not in the repo. They can be fetched again from the URLs given.

> Public release note: researched 2026-12-03, before any measurement. Superseded by the TPU runs
> (`docs/RESULTS.md`): the speedup measured 1.99x at 2k / 1.57x at 32k context (not 2.3-3x); K5 (up to 4096
> tokens) and K4 ship, K6-K8 gave no gain; block-causal attention and the bf16 embedding cast were confirmed on
> TPU (S3), so §12 items 1-2 are closed.

Source keys:
- HF = https://huggingface.co/Amazon-FMR/Ergo-dspark (revision `dd6ea892381880c614a3b6167efb37ebd6dc781f`, lastModified 2026-12-01)
- VQ = vLLM main `vllm/model_executor/models/qwen3_dspark.py`
- VD = vLLM main `vllm/model_executor/models/qwen3_dflash.py`
- VS = vLLM main `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`
- VF = vLLM main `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`
- VR = vLLM main `vllm/v1/worker/gpu/spec_decode/rejection_sampler{,_utils}.py`
- VC = vLLM main `vllm/config/speculative.py`
- SG = SGLang main `python/sglang/srt/models/{dspark,dflash}.py`
- P = arXiv 2607.05147 (DSpark paper, html v1)
- LM = https://www.lmsys.org/blog/2026-12-01-amazon-ergo
- CB = https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo
- RC = vLLM main `recipes/models/Amazon-FMR/Ergo.yaml` (vLLM recipe, PR #71113/#71118)
- EM = vLLM PR #71117 `vllm/models/ergo/nvidia/model.py`
- ST = vLLM PR #71117 `vllm/models/ergo/strict_thinking.py`

## 1. Repository, files, license
- Repo id **`Amazon-FMR/Ergo-dspark`**: public, not gated, created 2026-11-30.
  - Tags: `qwen3`, `speculative-decoding`, `custom_code`. `base_model: Amazon-FMR/Ergo`. [VERIFIED HF API `/api/models/Amazon-FMR/Ergo-dspark`]
- Files (HF tree API) [VERIFIED]:

  | file | bytes | notes |
  |---|---|---|
  | `model.safetensors` | 6,476,228,114 | LFS sha256 `810d1b73…87efae84`, single file, **all 62 tensors BF16** |
  | `config.json` | 1,569 | sha256 `38942926…10c5c7` |
  | `README.md` | 1,577 | model card |
  | `LICENSE.md` | 6,416 | Amazon Ergo Open-Weights License |
  | `SHA256SUMS` | 162 | covers model.safetensors + config.json |
  | `.gitattributes` | 1,519 | |

- **No `dspark.py` in the repo**, even though `auto_map: {"AutoModel": "dspark.DSparkDraftModel"}`.
  - The README says: "The serving runtime must provide the `DSparkDraftModel` implementation". [VERIFIED HF README]
- **No tokenizer, embedding or LM head in the draft.** Use the tokenizer from `Amazon-FMR/Ergo`. [VERIFIED README + header]
- Parameters: 3,238,110,721, all BF16. [VERIFIED HF API safetensors.parameters, and a sum over the header]
- License: Amazon Ergo Open-Weights License, permissive (use, modify, distribute) with these conditions:
  - include the license with copies;
  - follow the AUP (Exhibit A);
  - a "Model as a Service" business with more than US$20M gross revenue in 12 months needs a separate agreement with Amazon (internal and research use are exempt);
  - no reconstruction of the training data. [VERIFIED LICENSE.md §1-4]

## 2. Tensor inventory (safetensors header, 6,664-byte JSON, fetched by HTTP Range) [VERIFIED]
| tensor | shape | role |
|---|---|---|
| `fc.weight` | [8192, 40960] | context fusion: Linear(5x8192 -> 8192), no bias (335.5M params, 0.67 GB) |
| `hidden_norm.weight` | [8192] | RMSNorm on the fused context |
| `layers.{0..4}.input_layernorm.weight` | [8192] | Qwen3 pre-attention RMSNorm |
| `layers.i.self_attn.q_proj.weight` | [8192, 8192] | 64 q heads x 128 |
| `layers.i.self_attn.k_proj.weight` / `v_proj.weight` | [1024, 8192] | 8 kv heads x 128 |
| `layers.i.self_attn.q_norm.weight` / `k_norm.weight` | [128] | per-head QK RMSNorm |
| `layers.i.self_attn.o_proj.weight` | [8192, 8192] | |
| `layers.i.post_attention_layernorm.weight` | [8192] | |
| `layers.i.mlp.{gate,up}_proj.weight` | [16384, 8192] | SiLU-gated MLP |
| `layers.i.mlp.down_proj.weight` | [8192, 16384] | |
| `norm.weight` | [8192] | final RMSNorm, applied before the (target) LM head |
| `markov_head.markov_w1.weight` | [262144, 256] | W1: previous-token -> rank-256 embedding |
| `markov_head.markov_w2.weight` | [262144, 256] | W2: rank-256 -> vocab bias (stored as [V, r], like an LM head) |
| `confidence_head.proj.weight` | [1, 8448] | 8448 = 8192 (hidden) + 256 (Markov embedding) |
| `confidence_head.proj.bias` | [1] | |

- Size breakdown: the 5 layers = 2.768B (5.54 GB); fc = 0.67 GB; markov = 134M (0.27 GB); the rest is tiny. [VERIFIED]
- No bias on the q/k/v/o projections or the MLP (`attention_bias: false`). [VERIFIED config]
- No `embed_tokens`, `lm_head`, `d2t`/`t2d` or `mask_embedding` tensors.
  - The draft therefore uses the **target's `tok_embeddings` and `output` (LM head)**.
  - The vocabulary is the full 262144, so there is no draft-to-target id mapping. [VERIFIED VQ `load_weights` + header]

## 3. config.json (verbatim values) [VERIFIED HF config.json]
- `architectures ["DSparkDraftModel"]`, `model_type "qwen3"`, `dtype bfloat16`, `transformers_version 5.12.1`.
- `num_hidden_layers 5`, `hidden_size 8192`, `intermediate_size 16384`, `hidden_act silu`.
- Attention: `num_attention_heads 64`, `num_key_value_heads 8`, `head_dim 128`.
- `rms_norm_eps 1e-12`, `rope_theta 1e6` (`rope_type default`), `max_position_embeddings 1048576`.
- `layer_types`: 5 x `"sliding_attention"`, `sliding_window 32768`, `use_sliding_window true`, `max_window_layers 5`.
- `vocab_size 262144`, `draft_vocab_size 262144`, `tie_word_embeddings false`.
- Special ids: `bos 2`, `eos 1`, `pad 0`.
- `block_size 8`, `num_target_layers 64`.
- `enable_confidence_head true`, `confidence_head_with_markov true`, `markov_head_type "vanilla"`, `markov_rank 256`.
- `dflash_config`:
  ```
  {attention_mode:"gqa", projector_type:"dspark", mask_token_id:4,
   target_layer_ids:[1,16,31,46,61], enable_confidence_head:true,
   confidence_head_alpha:1.0, confidence_head_with_markov:true,
   markov_head_type:"vanilla", markov_rank:256}
  ```
- Not present in the config: `is_causal`, `dflash_config.causal`, `sample_from_anchor`, `dspark_draft_topk`, `logit_scale`. Their defaults apply (see §5 and §6).
- vLLM remaps `DSparkDraftModel` + `model_type qwen3` to `Qwen3DSparkModel` (`qwen3_dspark.Qwen3DSparkForCausalLM`).
  - The plain name `DSparkDraftModel` maps to the DeepSeek-V4 DSpark. [VERIFIED VC l.795-802, registry l.705/714]

## 4. Algorithm class: semi-autoregressive block drafter (DFlash backbone + Markov head), NOT MTP/EAGLE
- DSpark = a **DFlash parallel block drafter** plus a **light sequential Markov head**, with an optional confidence head.
  - The backbone runs **one forward** for the whole block.
  - Only the Markov bias and the sampling loop run per position (8 tiny sequential steps). [VERIFIED VS/VQ docstrings; DOC P]
- Paper: "DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation", arXiv 2607.05147, 2026-07-06.
  - Authors: Cheng, Yu, Shao, … Wenfeng Liang. Deployed in the DeepSeek-V4 serving system. [DOC P abs]
- DFlash base: arXiv 2602.06036 (Z Lab, https://github.com/z-lab/dflash).
  - DFlash drafts a block in a single forward of a small block-diffusion model that is conditioned on target hidden states. [DOC]
- The draft is trained against a frozen target, with the embedding and LM head frozen too. [DOC P §3]
  - Loss: `0.1 CE + 0.9 TV(||p_d - p_t||_1) + 1.0 BCE_conf`, position-weighted by `w_k = exp(-(k-1)/γ)`.
  - Training used non-thinking mode in the paper. **[UNKNOWN]** for the Ergo draft: Ergo always thinks.

## 5. Draft forward, exactly (anchor-first layout, γ = block_size = 8)
Notation: the target has verified tokens up to position p. `b` is the bonus/anchor token (the last token the target sampled, at position p+1, not yet run through the target).

1. **Target aux states** [VERIFIED EM l.155-169; VQ]
   - At DSpark ids L = [1,16,31,46,61], take `aux_L = residual OUTPUT of layer L .to(bf16)` (= entering layers 2,17,32,47,62).
   - [V, corrected 2026-12-03; was "entering L = output of L-1", one layer early] vLLM `get_eagle3_aux_layers_from_config` adds 1 to `dflash_config.target_layer_ids` ("Add 1 to convert DFlash's aux layer id semantics"); EM l.155-159 then captures the residual entering aux layer A ("The aux state of layer i is the output of layer i - 1"). Net: output of layer L.
   - They are appended in increasing layer order and concatenated on the feature axis, giving [T, 40960].
   - `ErgoForCausalLM` implements `SupportsEagle3` / `aux_hidden_state_layers` for this.
   - The ids match `round(1 + i*(64-4)/4)` from tpu-inference `_build_target_layer_ids(64,5)`. [VERIFIED u4 §6]
2. **Context fusion** [VERIFIED VD `combine_hidden_states`, `precompute_and_store_context_kv`; DOC P eq. "H_ctx = RMSNorm(W_c[H^(l1);…;H^(lm)])"]
   - `ctx = fc(concat_aux)` gives [T, 8192]. Then `ctx_n = hidden_norm(ctx)` (RMSNorm, eps 1e-12).
   - For **each** of the 5 draft layers ℓ: `K_ctx,ℓ = k_norm_ℓ(k_proj_ℓ(ctx_n))` with RoPE at the token's **absolute target position**, and `V_ctx,ℓ = v_proj_ℓ(ctx_n)`.
   - Both are written into draft layer ℓ's KV cache at those positions.
   - The context does **not** pass through the draft layers or `input_layernorm`. It only supplies K/V to every layer.
3. **Query block** (vLLM anchor-first, the default for DSpark checkpoints) [VERIFIED VF kernel l.894-932, dspark/config `sample_from_anchor` default True]
   - Inputs are 8 tokens: `[b, M, M, M, M, M, M, M]` with M = `mask_token_id` 4 (`<mask>`-like id).
   - Positions are `p+1 … p+8`.
   - Embedding = the **target's** `tok_embeddings` (Ergo: f32 table, no scaling).
     - The cast to bf16 for the draft is **[INFERRED]** (vLLM aliases the target embedding).
   - The block runs through 5 Qwen3 layers: pre-norm attention with q_norm/k_norm + RoPE θ=1e6, then a SiLU-gated MLP, with fused add+RMSNorm residual. Then the final `norm`. [VERIFIED VD decoder layer + model forward]
   - The query tokens' own K/V are also written at positions p+1..p+8 (`q_slot`). The target's context K/V overwrites them later, after verification. [VERIFIED VF]
   - **Hidden state h_k at query k predicts the token at position p+2+k** (k=0..7), so **8 drafts per round**.
   - The target then verifies `[b, d1..d8]` = **9 tokens** per step ("block_size 8, gamma=8, verifying 9 draft tokens per step"). [DOC CB]
4. **Base logits**: `U_k = target_output_weight @ h_k`, the target LM head, BF16 [262144, 8192]. vLLM scales logits by `logit_scale` = 1.0 by default. [VERIFIED VQ]
5. **Markov head (sequential, k = 0..7)** [VERIFIED VQ `DSparkMarkovHead`, VS `_sample_markov_chain`; DOC P "B(x_{k-1},·)=W1[x_{k-1}]W2"]
   - Start with `prev = b`.
   - For each k: `e_k = markov_w1[prev]` (r=256); `logits_k = U_k + markov_w2 @ e_k` ([V,256]@[256]); sample `d_{k+1}` from `logits_k`; set `prev = d_{k+1}`.
   - The sum is rounded to the logits dtype. The temperature is applied inside the sampler, after the bias.
6. **Confidence head** [VERIFIED VQ `compute_confidence`; DOC P]
   - `c_k = sigmoid(w · [h_k ; e_k] + b)`, computed in fp32. It estimates P(token k survives | the prefix was accepted).
   - It is used only for adaptive verification.
   - `confidence_head_alpha 1.0`: no use found in the vLLM code paths read. **[UNKNOWN]**
7. **Causality inside the block**: **CONFLICT, needs checking.**
   - Both engines treat Ergo-dspark's layers as **causal**:
     - vLLM `_dflash_layer_causal`: `is_causal` absent, `dflash_config.causal` absent, so causal = `layer_types[i]=="sliding_attention"` = True;
     - SGLang `_get_dflash_layer_attention_params`: sliding_attention defaults to `AttentionType.DECODER`. [VERIFIED VD l.88-100, SG dflash.py l.325-357]
   - The paper says the DFlash backbone is bidirectional within the block. The vLLM announcement tweet says "non-causal sliding-window attention" (for the DeepSeek drafts).
   - **Use causal (match both production engines).** Validate by comparing acceptance (or a torch reference run) for causal vs bidirectional on a few prompts.
8. **Sliding window 32768** on all 5 draft layers: the draft attends at most 32768 positions back. Contexts shorter than 32K are effectively full attention.
   - vLLM: the draft KV gets its own block pool (`--draft-kv-pool`). [VERIFIED config; RC l.52]
   - SGLang: the draft KV pool is about 24% of the KV budget; draft KV is BF16 even with an FP8 target KV. [DOC CB]
   - The GPU recipe uses FP8 draft KV on B300/GB300, while noting that FP8 *queries* lower acceptance. [RC l.152]

## 6. Draft KV / context maintenance across rounds [VERIFIED VF `_prepare_dflash_inputs_kernel` comments + code]
- **Prefill**: the target prefill must also emit the 5 aux states for **every prompt token**.
  - Their context K/V are precomputed and stored in the draft cache (one fused GEMM for all layers in vLLM).
  - Then the first draft round runs with b = the first sampled token.
- **Decode**: after verifying `[b, d1..dγ]`, the target emits aux states for all 9 rows.
  - Rows for b and the accepted drafts are valid context: positions p+1 … p+1+τ. Rejected rows get `PAD_SLOT_ID` and write nothing.
  - The new bonus token becomes the next anchor, at `last_valid_pos + 1`.
  - Writing context K/V at those positions overwrites the stale query-block K/V.
- Per-token draft KV = 5 layers x 2 x 8 x 128 x 2 B = **20 KiB** (BF16). The 32K window gives 640 MiB per sequence. Aux states are 80 KiB/token, transient. [INFERRED arithmetic]
- No draft-side KV for rejected positions survives. The draft never needs a rollback beyond masking slots. [VERIFIED VF]

## 7. Verification
- **Greedy (T=0)**: the draft takes `argmax(U_k + B_k)` sequentially. The target accepts while `d_i == argmax(target_logits_i)`.
  - The target logits must already have the **strict-thinking mask** (§8).
  - On the first mismatch, emit the target argmax. If all 8 are accepted, emit the bonus = target argmax at the 9th row. [VERIFIED VR `_rejection_kernel` greedy branch]
- **Stochastic, Ergo recipe** = `draft_sample_method "probabilistic"`, `rejection_sample_method "block"`. [VERIFIED RC l.56]
  - **Draft**: Gumbel-max sampling from `q_k = softmax((U_k+B_k)/T)`. Only temperature is applied to the draft (`apply_temperature=True`), not top-p.
    - The full draft logits per position are cached (`draft_logits` cache) for the ratio test. [VERIFIED VS `_sample_logits`]
  - **Target**: `p_i = softmax` of the target logits after `apply_sampling_params`: temperature 1.0, top_p 0.99, logits processors including strict thinking. [VERIFIED VR `_verify`]
  - **Block verification** (Sun et al. 2024, arXiv 2403.10444) [VERIFIED VR utils l.338-420, 600-690, 975-1015]:
    - Weights: `π_0 = 1`, `π_i = min(π_{i-1} · p_i(d_i)/q_i(d_i), 1)`, computed in log space with the per-position target/draft logprobs.
    - Residual mass: `ρ_i = Σ_x max(π_i · p_{i+1}(x) − q_{i+1}(x), 0)`, which looks one position ahead.
    - Acceptance probability: `h_i = ρ_i / (ρ_i + 1 − π_i)`, or 1 if the denominator ≤ 0. At the last draft, `h_γ = π_γ`.
    - Draw an independent `u_i` per position (seeded per step). The accepted length τ = the largest i with `u_i ≤ h_i`.
    - If τ<γ: resample position τ+1 from `max(π_τ · p_{τ+1} − q_{τ+1}, 0)` normalized (π_0 = 1).
    - If τ=γ: sample the bonus from the target `p_{γ+1}`.
    - This is lossless and accepts at least as many tokens as token-wise rejection.
  - Plain token-wise alternative (`"standard"`): accept if `log p(x) > log u + log q(x)`. Residual `max(p−q,0)`. (Leviathan et al.)
- **Adaptive verification** (`enable_adaptive_verification`, DSpark only) [VERIFIED VC l.628; DOC P §scheduler; RC l.53]:
  - The prefix-survival product `a_j = Π_{i≤j} c_i` selects a per-request verify length.
  - Paper objective: maximize `τ·SPS(B)` over a batch token budget, with throughput profiled once at engine start.
  - Per the recipe: +4-13% throughput at c32-128, **slower at c=1**. **Skip it for b=1 on TPU.**
  - The paper calibrates `c` with sequential temperature scaling (STS). Calibration params for Ergo: **[UNKNOWN]** (SGLang ships `benchmark/dspark_sts_fit.py`).
- **Tree drafting**: none. Chain drafting only, in the paper and in both engines. [DOC P §7]
- **Existing TPU code**: tpu-inference has DFlash (JAX):
  - `spec_decode/jax/dflash.py`, `models/jax/qwen3_dflash.py`, `layers/common/dflash_attention_interface.py` (`dflash_concat_attention`: concatenates context and noise K/V, with GQA repeat).
  - Its `layers/jax/sample/rejection_sampler.py` docstring says it "currently only supports greedy sampling".
  - It has **no** Markov head, confidence head or block verification. [VERIFIED tpu-inference main]

## 8. Strict-thinking mask during speculation [VERIFIED ST l.76-102, 163-185]
- Mask rule: on every target row still inside reasoning, set the special ids (except `<ctrl2>`=9) to −inf. On a row where the reasoning block is still empty, set `<ctrl2>` to −inf too.
- "Thinking" state per verified row = (the committed-token state is not closed) AND (no `<ctrl2>` among *this step's draft tokens* before the row).
  - Computed as `cumsum` over `input_ids == end_id & local_pos > 0`.
- The rule `empty = thinking & (pos + 1 == prompt_len)`: only the first generated token can be an empty block.
- The mask is applied to the **target** logits only. That keeps verification lossless: a masked draft token has p=0 and is rejected.
- Masking the draft logits too would only raise acceptance. vLLM does not do it **[INFERRED: no draft-side hook found]**.

## 9. Published acceptance / speed for Ergo (all GPU)
- Released block_size=8 draft, BF16 draft KV, 8x GB300 TP8/EP8 MXFP4, synthetic greedy bs=1: **8.70 → 3.78 ms/token** (2.30x). [DOC LM]
- An earlier block_size=7 draft: "about 2.9 accepted tokens per step", 2.04x single-request throughput, 1.33-1.98x at 8-128 concurrency, 5.19 ms/token. [DOC LM]
- Third-party (vLLM, 8x H200, γ=8): mean acceptance length **3.4 at 1 user**, 1.6-1.9 under load; 170 tok/s/user. [DOC https://computingforgeeks.com/run-amazon-ergo-locally/, unverified third party]
- The vLLM recipe headline is about 200 tok/s/GPU at 100 tok/s/user with DSpark (DP2xTP4 GB300). [RC l.12]
- u4 §6 cites "2.9-3x at bs=1, 1.66-1.89x at c=256". Treat the source as **[UNVERIFIED]**.
- SGLang Pareto points use block 6-7 at most concurrencies. Block 3 on 2x DGX Station. [DOC CB]
- Official acceptance length at T=1.0 / top_p 0.99 with thinking: **[UNKNOWN]**. Expect about 3-3.5 (incl. bonus) from the above.
- Paper, other targets, T=1.0, block 7, non-thinking: τ = 3.3-6.2 (Qwen3-8B: GSM8K 6.17, MT-Bench 3.72).
  - The sequential Markov loop adds 0.2-1.3% to round latency on GPU. [DOC P]

## 10. Ergo MTP heads? NO
- `tests/fixtures/ergo_index.json`: 1275 tensors = `layers.0..63.*` (1272) + `norm.weight` + `output.weight` + `tok_embeddings.weight`.
  - No `mtp`/`nextn`/`eh_proj`/`enorm`/`hnorm`/draft tensors. [VERIFIED]
- `hf-Ergo/config.json` and the transformers `configuration_ergo.py` have no MTP/nextn keys. [VERIFIED]
- **The only official speculator is Ergo-dspark.**

## 11. TPU implementation implications [INFERRED unless marked]
- **Target changes**:
  - the forward returns the bf16 residual output of layers 1,16,31,46,61 (entering 2,17,32,47,62) for every token (prefill and verify);
  - the verify step processes **9 tokens** per sequence (b + 8) and needs logits at all 9 rows;
  - the KV/ring-cache write must handle a rejected suffix (only τ+1 rows commit).
  - The local layers' 512-window ring is affected: rejected writes must not evict valid entries. Write the 9 rows into slots then roll back, or commit after acceptance.
- **Draft weights**: 6.48 GB BF16. TP-shard over 32 chips, as in the u4 §6 estimate of about 0.17 ms of weight-read per round when fully sharded.
  - Shard the heads: 64 q heads / 8 kv heads. KV heads (8) < 32 chips, so either replicate KV or combine head sharding with MLP-feature sharding. Same issue as the target.
- **Shared LM head**: 8 rows x [262144 x 8192] per round. Reuse the target's vocab-sharded `output` and fp32 logits path.
- **Markov loop**:
  - W2 = 134 MB. Replicated (as vLLM does), it costs about 8 x 134 MB of HBM reads per round, about 0.9 ms on one v4 chip.
  - Better: vocab-shard W2 like the LM head. Each step: a local bias on the vocab shard, then a sharded Gumbel-max/argmax, then a global max-reduce (1 small collective x 8 sequential steps).
  - W1 is a 134 MB gather table. Replicate it or shard by row with a one-hot all-reduce.
- **Ergo b=1 decode estimate**: collectives (~55 µs each) dominate. A 9-token verify costs about the same number of collectives as a 1-token decode.
  - With τ≈3-3.5 tokens/round, expect roughly 2.3-3x tok/s if the draft round (5 layers + 8 Markov steps) stays under about 30% of a target step.
- **Bring-up order**:
  1. greedy DSpark with fixed γ=8 (exact-match parity vs non-spec greedy decode: the output must be identical);
  2. probabilistic draft + block verification at T=1.0/top_p 0.99 with strict thinking;
  3. tune γ (the SGLang Pareto suggests 6-7);
  4. adaptive verification only for batched serving.
- **Lossless check**: greedy spec output == L4 greedy output token-for-token (modulo bf16 batch-shape nondeterminism of a 9-row vs 1-row target forward: measure it).

## 12. Open items / UNKNOWN
1. Block-internal causality (§5.7): engines say causal, the paper says bidirectional. Validate empirically.
2. Exact draft input-embedding dtype: Ergo embeddings are f32, the draft is bf16. Cast point unknown.
3. `confidence_head_alpha` semantics and any STS calibration temperatures for Ergo.
4. Whether the Ergo draft was trained with thinking-mode data. This affects acceptance on reasoning tokens.
5. Official Ergo acceptance length at T=1.0 / top_p 0.99.
6. Amazon's `dspark.py` (auto_map target) is not public. The vLLM `qwen3_dspark.py` + `qwen3_dflash.py` and SGLang `models/dspark.py` are the de-facto references.
