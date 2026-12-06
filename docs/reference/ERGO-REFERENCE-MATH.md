# U3: Amazon Ergo exact reference forward pass (for a bit-faithful JAX port)

Date: 2026-12-02. Researcher: u3. Everything below is quoted from source code that was fetched today.
Local copies were kept in an unpublished notes directory (the "Local copy" column below names those files);
every source can be fetched again from the URLs / commits in §0.

## 0. Sources (in priority order)

| # | Source | What | Local copy |
|---|---|---|---|
| S1 | vLLM PR #71117 "[Model] Add Ergo support" (open; head commit `a1bca04c1c112060baaf16ae229e24e028482338`) | model code `vllm/models/ergo/{configs.py,nvidia/{model,attention,moe,norm}.py,nvidia/ops/norm.py,strict_thinking.py}`, renderer, tokenizer, MXFP8 act-quant, RELU2 MoE kernels | `u3-sources/vllm-pr71117/` (+ `patches2.txt` = diffs of the kernel/support files) |
| S2 | vLLM main: `recipes/models/Amazon-FMR/Ergo.yaml` (PR #71113/#71118, merged) | architecture prose, serving config | `u3-sources/vllm-pr71117/ergo_recipe.yaml` |
| S3 | HF transformers main `src/transformers/models/ergo/` (PR #51575 merged 2026-12-01) + `conversion_mapping.py` "ergo" entry | reference PyTorch modeling, checkpoint name mapping/orientation | `u3-sources/transformers/` |
| S4 | SGLang PR #54467 (head commit `d87fc00d`) `python/sglang/test/ergo_naive_reference.py` ("Independent, from-scratch Ergo forward"), `test_ergo_correctness.py`, `quantize_ergo_checkpoint.py` | 2nd independent reference + accuracy thresholds | `u3-sources/sglang-pr54467/` |
| S5 | HF `Amazon-FMR/Ergo` repo: `config.json`, `generation_config.json`, `tokenizer_config.json`, `chat_template.jinja`, `README.md`, `tokenizer.json` | config, chat format, sampling | `u3-sources/hf-Ergo/` |
| S6 | vLLM main `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py` (`dequantize_mxfp4_e8m0`) | MXFP4 layout | `u3-sources/vllm-pr71117/mxfp4_utils.py` |

No HF transformers support for the MXFP4 checkpoint: the README says "For inference or fine-tuning with Hugging Face Transformers, please use the BF16 checkpoint (`Amazon-FMR/Ergo-bf16`)". No `modeling_*.py` ships in any HF repo (Ergo, Ergo-bf16 and Ergo-mxfp8 have no auto_map). No Amazon tech report found (only a launch blog link, aboutamazon.com/amazon-ergo, not fetched). The SGLang naive reference and the vLLM comments refer to Amazon's internal `ergo.py` reference (`ErgoBlock`, `ErgoMoEFeedForward`, `ErgoDenseReluFeedForward`, `_apply_rotary_emb_complex`, `_relu2`), which is not public.

## 1. config.json (S5, verbatim values)

```
hidden_size 8192, num_hidden_layers 64, num_attention_heads 64, num_key_value_heads 8, head_dim 128
first_dense_intermediate_size 32768, num_dense_blocks 1, intermediate_size 4096, moe_intermediate_size 4096
shared_intermediate_size 8192, num_experts 256, num_experts_per_tok 8, moe_latent_size 0
moe_routing_method "sigmoid_topk", moe_load_balance_strategy "deepseek", moe_expert_output_rms_norm true
moe_routed_scaling_factor 2.8284271247461903 (= sqrt 8)
global_attention_every_n_layers 4, global_attention_scale null, local_attention_window 512
max_position_embeddings 1048576, rope_theta 1e6, rms_norm_eps 1e-12
vocab_size 262144, tie_word_embeddings false, torch_dtype bfloat16
bos 2, eos 1, pad 0, quantization_config {"quant_method": "mxfp4"}, source_tp_size 1, model_flavor "55b"
```

Layer types (S1 `configs.py`, S3, S4 all agree):
- `is_local_layer(i) = (i + 1) % 4 != 0`. **Global layers = 3, 7, 11, ..., 63 (16 layers)**; local (sliding window + RoPE) = the other 48, including layer 0.
- `is_moe_layer(i) = num_experts > 0 and i >= num_dense_blocks`. **Layer 0 = dense ReLU² FFN (32768)**; layers 1..63 = MoE.

## 2. Embedding (no scaling, fp32)

- S1 `ErgoModel`: `VocabParallelEmbedding(..., params_dtype=torch.float32)`; `residual = inputs_embeds.float()`.
- S3: `nn.Embedding(..., dtype=torch.float32)`; `hidden_states = inputs_embeds` (no multiplier).
- S4: `h = F.embedding(ids, state["tok_embeddings.weight"]).float()`.
- **No sqrt(d) scaling. Residual stream is fp32 for the whole network.** Table `tok_embeddings.weight` F32 [262144, 8192] (8 GiB in f32).

## 3. Block structure (sandwich norms + gated residual), exact dtypes

Per layer (S3 `ErgoDecoderLayer.forward`, identical math in S1 `residual_norm` kernel and S4 naive):

```
branch_dtype = bf16
# attention sublayer
x   = bf16( rmsnorm_f32(h, attention_norm.weight) )          # attention_norm = input_layernorm
a   = Attention(x)                                            # bf16 out (wo GEMM output bf16)
a   = rmsnorm_f32(f32(a), post_attention_norm.weight)         # fp32
h   = sigmoid(s_a) * a + c(s_a) * h                           # s_a = post_attention_residual.scale (F32[8192]); fp32
# ffn sublayer
x   = bf16( rmsnorm_f32(h, ffn_norm.weight) )                 # ffn_norm = pre_feedforward_layernorm
f   = FFN(x)                                                  # bf16 out (dense / MoE incl. shared)
f   = rmsnorm_f32(f32(f), post_ffn_norm.weight)
h   = sigmoid(s_f) * f + c(s_f) * h                           # s_f = post_ffn_residual.scale
```
After the last layer: `bf16(rmsnorm_f32(h, norm.weight))` -> lm_head.

RMSNorm everywhere: `y = x * rsqrt(mean(x^2) + eps) * w`, computed in fp32, eps = 1e-12, weight F32, no `(1 + w)` offset (S3 `ErgoRMSNorm`: `F.rms_norm(hidden_states.float(), shape, self.weight.float(), self.eps)`; S1 Triton: `rstd = tl.rsqrt(tl.sum(branch * branch) / hidden_size + eps); branch = branch * rstd * post_weight`).

### Gated residual coefficient c(s) (three equivalent forms)
- S1 `ErgoResidual` docstring: `sigmoid(s) * branch + sqrt(1 - sigmoid(s)²) * residual`, implemented stably as
  ```python
  sigmoid = torch.sigmoid(scale)
  residual_coefficient = torch.where(scale < 1.0, torch.sqrt(1.0 - sigmoid * sigmoid),
                                     sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)))
  ```
- S3 `ErgoResidualGate`: `residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(weight))` (same quantity since 1 - sigmoid(s) = exp(-softplus(s))).
- S4 uses the S1 form. **Use the S1 form** (constants per layer, precompute once at load in fp32: `branch_coef[8192]`, `residual_coef[8192]`).
- Note the mix is variance-preserving (b² + r² = 1), so no extra residual scaling.

### Fused boundary order in vLLM (S1 `ops/norm.py` docstring)
`branch = rms_norm(bf16(branch + bf16(shared / rms(shared) * shared_scale)))`; `residual = branch_coef * branch * post_weight + residual_coef * residual`; next input `bf16(rms_norm(residual) * next_weight)`. The shared expert's norm is applied at the boundary (see section 5).

## 4. Attention

### 4.1 wqkv split
`attention.wqkv.weight` BF16 [10240, 8192] = nn.Linear [out, in]. Output split **[q 8192 | k 1024 | v 1024]** (S1: `qkv.split([self.q_size, self.kv_size, self.kv_size])`; S3: view `(..., 80, 128)` then split heads `(64, 8, 8)`; S4: `qkv.split([n_heads*hd, n_kv*hd, n_kv*hd])`). Within q: head-major (head h = columns h*128 .. h*128+127). GQA: query head h uses kv head `h // 8` (S4 `repeat_interleave(n_rep=8, dim=heads)`; S3 `repeat_kv`).
`attention.wo.weight` BF16 [8192, 8192] = nn.Linear [out, in] (no transpose; S3 mapping renames only).

### 4.2 QK-norm
Per-head RMSNorm over head_dim=128 on q and on k (not v), fp32 compute, F32[128] weights, eps 1e-12, applied BEFORE RoPE, on ALL layers (local and global).
- S1: `ops.fused_qk_norm_rope(qkv, ..., eps, q_norm.weight, k_norm.weight, cos_sin_cache or None, is_neox=False, positions or None)` - norm and RoPE in fp32 registers, single bf16 rounding at the end (written back into the bf16 qkv buffer).
- S3: `q_norm(q)` returns bf16 (rounding), then RoPE in fp32 (`q.float()`), round to bf16 again. S4 same as S3 (two roundings).
- Difference S1 vs S3 is one extra bf16 rounding; the JAX port can fuse (S1 behaviour). Either is within reference tolerance.

### 4.3 RoPE
- **Only local (sliding-window) layers. Global layers (3,7,...,63) are NoPE** (S1 attention.py docstring "global layers use no position encoding"; `rotary_emb = get_rope(...) if is_local else None`; S3 `rope_parameters = {"sliding_attention": ..., "full_attention": None}`; S4 `if config.is_local_layer(layer): q, k = _apply_rope(...)`; recipe: "every fourth layer is global and NoPE").
- **Full rotary dim 128 (no partial rotary), INTERLEAVED pairs (GPT-J style, is_neox_style=False)**: pair (2i, 2i+1) rotated by angle `pos * inv_freq[i]`, i = 0..63.
  - S3: `rotate_half(x)`: `x1 = x[..., ::2]; x2 = x[..., 1::2]; stack([-x2, x1], -1).flatten(-2)` with `emb = repeat_interleave(freqs, 2)`.
  - S4: `view_as_complex(q.float().reshape(..., -1, 2)) * freqs_cis`.
  - Formula: `out[2i] = x[2i]*cos - x[2i+1]*sin; out[2i+1] = x[2i]*sin + x[2i+1]*cos`.
- `inv_freq[i] = 1 / (1e6 ** (2i/128))` computed in fp32 (vLLM `_compute_inv_freq`: `1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))`; HF same).
- **Positions are absolute** (position id of the token in the sequence), not relative to the window.
- Angle precision: vLLM (S1) builds the cos/sin cache in fp32: `freqs = einsum(t_f32, inv_freq_f32)` then `cos/sin` (fp32 cache, "fp32 cos/sin and rotation, as in the reference implementation"). S4 naive also fp32 (`torch.outer(t, freqs).float()`). S3 (HF) deliberately computes angles in **float64** ("float32 angles lose their phase at the positions a long context reaches") then casts cos/sin to fp32. At pos ~1e6, fp32 angle error up to ~0.03 rad for the highest frequency. For matching the serving engines, `angle = f32(pos) * f32(inv_freq)` (one IEEE fp32 multiply), cos/sin in fp32. Optional quality improvement (HF style): f64 angles on host / split pos = hi*2^k + lo with angle-addition. Decision for the port: fp32 product (matches vLLM/SGLang reference); UNVERIFIED which one Amazon's trainer used (S4 says the internal `_apply_rotary_emb_complex` uses fp32 polar).

### 4.4 Masks / window
- Causal on all layers.
- Local layers: **window 512 INCLUDING the current token**: query at position p sees keys at positions p-511 ... p.
  - S1: `per_layer_sliding_window=config.local_attention_window if is_local` with comment "vLLM's window counts the current token".
  - S4: `window_left = local_window - 1`, `allowed &= cols >= rows - window_left`.
  - SGLang model: `sliding_window_size=config.local_attention_window - 1` (left window).
  - HF: `create_sliding_window_causal_mask` with sliding_window=512 (same semantics).
- Global layers: full causal, no window.

### 4.5 Softmax
- Scale `head_dim ** -0.5 = 1/sqrt(128)` on all layers.
- `global_attention_scale` = null -> nothing. If set (context-extended checkpoints): global layers multiply logits by it (S1: `scale *= global_attention_scale`; S3: q and k each multiplied by `bf16(sqrt(global_attention_scale))`). Not used by this checkpoint.
- **No logit softcap, no attention sinks, no attention bias, no output gate.** (None of S1/S3/S4 has them.)
- S4 computes attention in fp32 from bf16 q/k/v (math SDPA); engines use flash attention with bf16 inputs, fp32 softmax/accumulation, bf16 output. Output `[T, 64*128]` bf16 -> `wo`.
- KV cache: reference bf16. (vLLM B300 recipe uses FP8 KV on global layers only as a perf option; not part of the reference math.)

## 5. FFN / MoE

### 5.1 Activation: non-gated ReLU² everywhere (dense, shared, routed)
- `relu2(x) = relu(x)^2`. S1: `ReLUSquaredActivation()`, MoE `activation="relu2_no_mul"`; S3: `ACT2FN["relu2"]`; S4 `_relu2 = torch.square(F.relu(x.float()))` then `.to(bf16)`.
- Precision: GEMM1 output bf16 -> relu² computed in fp32 -> rounded to bf16 -> GEMM2 (S4 comment "The up projection is rounded to compute dtype before the down projection, mirroring ergo.py"; S1 fused kernel "Round through bf16 like the unfused activation").
- Recipe: "256 non-gated ReLU² experts". FFNs are 2-matrix, no gate matrix. CONFIRMED.

### 5.2 Dense FFN (layer 0)
`feed_forward.up.weight` BF16 [32768, 8192] and `feed_forward.down.weight` BF16 [8192, 32768], both nn.Linear [out, in]: `down(bf16(relu(up(x))^2))`. No output norm (only post_ffn_norm of the block).

### 5.3 Router
- `feed_forward.gate_kernel` BF16 **[8192, 256] = [in, out]** (S3 mapping: "The router's weight is stored as (hidden_size, num_experts)" -> Transpose; S1 `_transpose_in_out` for `.gate_kernel`). So `logits = x_bf16 @ gate_kernel` -> [T, 256].
- Logits in **fp32** from bf16 x bf16 (S1: `GateLinear(out_dtype=torch.float32, params_dtype=torch.bfloat16)`; SGLang comment: "The trainer routes in fp32 with bf16-rounded router weights ... bf16 x bf16 products are exact in fp32").
- `scores = sigmoid(logits)` (fp32).
- Selection: `topk(scores + router_bias, 8)` where `router_bias` F32[256] ("deepseek" aux-free load balance). **Bias only for selection.** No expert groups (num_expert_groups = 1, no group-limited routing).
- Weights: `w = scores.gather(topk_idx)` (unbiased), `w = w / (sum(w) + 1e-20) * sqrt(8)` (S3; S1 `renormalize=True, routed_scaling_factor=..., RoutedScaleMode.ROUTER` folds sqrt 8 into the top-k weights; S4 identical without the 1e-20).
- S3 then rounds the weights to bf16: `topk_weights.to(hidden_states.dtype).float()` (hidden_states is bf16). S4 keeps fp32. vLLM fused top-k: UNVERIFIED whether it rounds. Tiny effect; recommend matching S3 (round to bf16) or keep fp32 - both inside tolerance.
- Tie-breaking of topk: not specified (sorted=False in S3).

### 5.4 Routed experts (MXFP4 weights, MXFP8 activations in the reference serving)
Per route (t, k) with expert e:
```
x_q   = mxfp8_qdq(x_bf16)                 # QAT activation rounding (see 5.6) along hidden (K=8192), groups of 32
u     = x_q @ W_up[e]^T                   # W_up[e]: [4096 out, 8192 in], bf16 output (fp32 accum)
a     = bf16(relu(u)^2)
a_q   = mxfp8_qdq(a)                      # along intermediate (K=4096), groups of 32
y     = a_q @ W_down[e]^T                 # W_down[e]: [8192 out, 4096 in], bf16 output
yn    = bf16( rmsnorm_f32(y, expert_output_norm.scale[e]) )   # per-expert F32[8192] scale, eps 1e-12
routed[t] = bf16( sum_k f32(yn_k) * w_k )                       # fp32 accumulation, one bf16 rounding
```
- **Per-expert RMSNorm is applied to each expert's output BEFORE weighting and summing** (S1 `fused_post_expert_finalize(... round_routes=True)`: `out[t] = sum_k tw[t,k] * norm(routed[t,k])`; with `ROUND_ROUTES`, `y = y.to(out_dtype).to(fp32)` before `acc += y * tw`; S3 `ErgoExperts.forward`: post_expert_norm per route then `(current * top_k_weights).sum(1)`; S4 `routed[rows] += weights * rms_norm(out, scale)`).
- The norm weight is applied after normalization (`WEIGHT_FIRST=False`, `gain_center=0.0` in S1: `y = x * rsqrt(var+eps); y = y * w`).

### 5.5 Shared expert
- `shared_up_proj` BF16 [8192, 8192] and `shared_down_proj` BF16 [8192, 8192] are stored **[in, out]** (transpose needed; shapes are square so orientation cannot be inferred from shape! S3 mapping: "The shared expert's weights are stored as (in_features, out_features)"; S1 `_transpose_in_out` for `.shared_up_proj`, `.shared_down_proj`). So `s = bf16(relu(x @ shared_up_proj)^2) @ shared_down_proj` (bf16 out).
- BF16 weights, BF16 activations (no MXFP8 rounding on the shared expert).
- `shared_n = bf16(rmsnorm_f32(s, shared_expert_output_norm.scale))` (F32[8192]).
- **Not multiplied by any routing weight or scaling factor.**

### 5.6 Combine
`ffn_out = bf16(routed_bf16 + shared_n_bf16)` (S1 kernel: `shared = (shared / rms * shared_scale).to(bf16).to(f32); branch = (branch + shared).to(bf16).to(f32)`; S3: `hidden_states + self.shared_experts(residuals)` with both bf16). S4 adds in fp32 then rounds once (slightly different; within tolerance). Then post_ffn_norm etc. (section 3).

### 5.7 MXFP8 activation emulation (QAT) - important for faithfulness of the MXFP4 checkpoint
S1 `moe.py`: `qat_activation_key=kMxfp8Dynamic if is_prequant_experts else None` with comment "**The reference runs its MXFP8 and MXFP4 experts on MXFP8 activations.**" On Marlin (W4A16, H200) vLLM emulates it: `hidden_states = mxfp8_e4m3_quant_dequant(hidden_states)` before GEMM1 and `mxfp8_e4m3_quant_dequant(output, out=output)` after the activation (before GEMM2): "Round the inputs of both GEMMs to MXFP8 values when the experts were trained against MXFP8 activations." On TPU v4 (no fp8 MXU) do the same fake quant in bf16 (cheap elementwise):
```
blocks of 32 contiguous elements along the GEMM's K dim (last dim), x in f32:
amax = max(|x_block|), clamped to >= FLT_MIN (1.17549435e-38)
sb   = clamp(ceil(log2(amax / 448.0)) + 127, 0, 254)          # UE8M0 biased exponent
q    = float8_e4m3fn_RNE( x * 2^(127 - sb) )                  # |.| <= 448 guaranteed
x_qdq = q * 2^(sb - 127)                                       # exact in bf16 (<= 4 mantissa bits)
```
(S1 `_mxfp8_e4m3_quantize_torch` / Triton `_kernel` with DEQUANT.) The fused relu² variant computes the scale as `ceil-to-power-of-two` on the float bits of `amax * (1/448)` (`scale_byte = exp_bits + (mantissa != 0)`), with amax clamped to 1e-10: identical except at 1-ulp edge cases. `jnp.float8_e4m3fn` cast exists in JAX (ml_dtypes) and works on TPU as a type conversion even without fp8 MXU. SGLang test notes: MXFP4 engine-vs-reference 90th pct logprob diff 0.06 on GB300, "the rest is the experts' FP8 activations, which the reference does not round" - so skipping act-quant costs ~0.05 nats p90 per token on toy models; implement it behind a flag (default ON for faithfulness).

## 6. MXFP4 checkpoint layout

- `feed_forward.up_proj` U8 [256, 4096, 4096] = **[E, out=4096 (moe_intermediate), in/2 = 8192/2]**, `up_proj_scale` U8 [256, 4096, 256] = [E, out, 8192/32].
- `feed_forward.down_proj` U8 [256, 8192, 2048] = **[E, out=8192 (hidden), in/2 = 4096/2]**, `down_proj_scale` U8 [256, 8192, 128] = [E, out, 4096/32].
- S1: "Pre-quantized experts are stored `[E, out, in]`, others `[E, in, out]`" (`is_fused_checkpoint_transposed=not is_prequant_experts`); S4 `quantize_ergo_checkpoint.py`: bf16 `[E, in, out]` -> `transpose(1, 2)` -> quantize -> `[num_experts, out, in / per-element count]`.
- **Group size 32 along the input (K) dim**, one UE8M0 scale byte per (expert, out row, 32-block of K).
- **Nibble order: low nibble = even K index, high nibble = odd K index** (S6 `dequantize_mxfp4_e8m0` docstring "two E2M1 values per byte, the even element in the low nibble"; code `stack((lut[raw & 0xF], lut[raw >> 4]), -1)`; SGLang `_dequant_mxfp4_to_bf16_torch` identical).
- **E2M1 table by 4-bit code** (sign = bit 3): `[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`.
- **E8M0 scale**: value = 2^(s - 127); s = 255 -> NaN (SGLang sets NaN; vLLM uses torch float8_e8m0fnu). SGLang builds the float as `(s << 23)` bit pattern, so s = 0 -> 0.0 (edge case, not expected in data).
- Dequant `W[e, n, k] = E2M1[nib(e, n, k)] * 2^(scale[e, n, k // 32] - 127)`; exact in bf16 (2-bit mantissa x power of two, within bf16 range).
- JAX: `lo = packed & 0xF; hi = packed >> 4; vals = stack([lut[lo], lut[hi]], -1).reshape(E, N, K)`.
- `quantization_config` is just `{"quant_method": "mxfp4"}`; only routed experts are quantized; everything else BF16 (attention, dense, shared, router, lm head) or F32 (embedding, norms, residual scales, router_bias, expert norms).

## 7. Final norm, LM head, logits

- `norm.weight` F32[8192]: `bf16(rmsnorm_f32(h, norm.weight))`.
- `output.weight` BF16 [262144, 8192] = [vocab, hidden], untied. Logits = **bf16 x bf16 GEMM with fp32 accumulation and fp32 output** (S1 config: `kwargs.setdefault("head_dtype", "float32")` - "The reference serves logits from a bf16 x bf16 GEMM accumulated into fp32"; S3 `ErgoLinearWithFP32Output(cast_input_to_weight_dtype=True)` -> `torch.mm(..., out_dtype=torch.float32)`).
- **No logit softcap, no final scaling, no temperature in model.** (Recipe "FP32 embedding and LM head" refers to the fp32 logits/head dtype; checkpoint `output` is BF16.)

## 8. Chat format, thinking, stop tokens (S5 chat_template.jinja + tokenizer_config + S1 tokenizer/renderer)

Token ids (from tokenizer.json): `<pad>`=0, `<eos>`=1, `<bos>`=2, `<unk>`=3, `<ctrl0>`=7, `<ctrl1>`=8, `<ctrl2>`=9, `<ctrl3>`=10, `<ctrl4>`=11, `<ctrl100>`=248. Mask token for DSpark = 4.
- Turn = `Label<ctrl0>body<ctrl100>`, turns joined with `\n`. Labels: system/developer -> `System`, user -> `User`, assistant -> `Assistant`, tool/function -> `CodeExecutor`.
- **No BOS** ever (`add_bos_token: false`; S1 tokenizer: "Ergo prompts never start with BOS.").
- If no system message: default system turn `You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.`
- Tools appended at end of the first System turn: `\nThe tool definition is:\n\n```json\n[...]\n```` (compact JSON, separators (',', ':')).
- Assistant history turn: `Assistant<ctrl0><ctrl1>{reasoning}<ctrl2>{content}<ctrl3>{"name":..,"arguments":..}<ctrl4>...<ctrl100>` (every assistant turn has a reasoning block, possibly empty).
- Generation prompt: `\nAssistant<ctrl0><ctrl1>` (thinking ON by default; "Fixed reasoning effort: Amazon Ergo always reasons"). `enable_thinking=false` appends `<ctrl2>`.
- Output parse: reasoning between `<ctrl1>`..`<ctrl2>`; tool calls `<ctrl3>`JSON`<ctrl4>` (repeatable); content until `<ctrl100>` or `<eos>`.
- **Stop tokens: [1 (`<eos>`), 248 (`<ctrl100>`)]** (generation_config eos_token_id [1, 248]; S1 `stop_token_ids=[eos, ctrl100]`).
- Strict thinking (S1 `strict_thinking.py`, always on in vLLM for Ergo): while inside the reasoning block, the only special id that may be sampled is `<ctrl2>`, and `<ctrl2>` is forbidden as the first token of the block (no empty block). Implement as a logits mask in the sampler for parity.
- `sanitize_control_tokens: true` / `split_special_tokens`: control-token strings in user text never encode to control ids.
- Tokenizer: SentencePiece (`tokenizer.model`; `tokenizer.json` for Rust/HF fast).

## 9. Recommended sampling (README + generation_config)
`temperature 1.0`, `top_p 0.99`, `do_sample true`, `max_new_tokens` up to 131072, context 1,048,576.

## 10. Reference numerical test vectors
- None published for the real checkpoint. SGLang `test_ergo_correctness.py` builds tiny random checkpoints (hidden 256/512, 4 layers, 2 heads/1 kv head, window 16, global every 2, 8 experts top-2, scaling 2.0) and checks engine vs `ergo_naive_reference.naive_forward_logits` with **90th-percentile |logprob diff| < 0.1 (bf16, mxfp4) / 0.2 (mxfp8)** over a 48-token random prompt + 8 greedy tokens; measured p90 0.02 (H100 bf16), 0.06 (GB300 MXFP4), 0.12 (MXFP8). Use the same protocol for the TPU port: port `ergo_naive_reference.py` (417 lines, plain torch, copied to `u3-sources/sglang-pr54467/`) to run on CPU for 1-2 real layers or a tiny random config, and compare JAX layer outputs.
- Suggested real-checkpoint check: run the naive reference (torch CPU, f32) for layers 0-1 on a short prompt using dequantized MXFP4 weights and compare residual after each block (expect bf16-level relative error ~1e-2 on branch, much smaller on residual).

## 11. Spec-decoding draft (speed-relevant, out of scope for math but noted)
`Amazon-FMR/Ergo-dspark`: 3.24B BF16 (single 6.48 GB safetensors), model_type qwen3-like, 5 layers, hidden 8192, FFN 16384 SiLU, 64/8 heads, sliding window 32768, block_size 8 draft tokens, target_layer_ids [1, 16, 31, 46, 61] (aux hidden states = residual of layer i-1 output per S1 `aux_hidden_states`), confidence head with rank-256 Markov head, mask_token_id 4, auto_map `dspark.DSparkDraftModel` (code not in repo). vLLM: `{"method":"dspark","num_speculative_tokens":8,"draft_sample_method":"probabilistic","rejection_sample_method":"block"}`.

## 12. Compact JAX pseudo-code (reference semantics)

```python
def rms(x, w, eps=1e-12):                      # x f32
    return x * jax.lax.rsqrt(jnp.mean(x*x, -1, keepdims=True) + eps) * w

def block(i, h, pos):                          # h f32 [T, 8192]
    x = rms(h, attn_norm[i]).astype(bf16)
    qkv = x @ wqkv[i].T                        # bf16 [T, 10240]
    q, k, v = split(qkv, [8192, 1024, 1024]); q = q.reshape(T,64,128); k = k.reshape(T,8,128); v = v.reshape(T,8,128)
    q = rms(q.astype(f32), q_norm[i]); k = rms(k.astype(f32), k_norm[i])
    if (i+1) % 4 != 0:                         # local
        q, k = rope_interleaved(q, k, pos)     # fp32, theta 1e6, full 128 dims
        mask = causal & (pos_q - pos_k < 512)
    else:
        mask = causal                           # NoPE
    q, k = q.astype(bf16), k.astype(bf16)
    o = attention(q, k, v, scale=128**-0.5, mask=mask, gqa=8)   # bf16 out
    a = (o.reshape(T, 8192) @ wo[i].T).astype(f32)
    h = bc_a[i] * rms(a, post_attn_norm[i]) + rc_a[i] * h
    x = rms(h, ffn_norm[i]).astype(bf16)
    f = dense_relu2(x) if i == 0 else moe(i, x)   # bf16
    h = bc_f[i] * rms(f.astype(f32), post_ffn_norm[i]) + rc_f[i] * h
    return h

def moe(i, x):
    logits = jnp.dot(x, gate_kernel[i], preferred_element_type=f32)       # [T,256], gate_kernel [8192,256]
    s = jax.nn.sigmoid(logits)
    idx = jax.lax.top_k(s + router_bias[i], 8)[1]
    w = jnp.take_along_axis(s, idx, -1); w = w / (w.sum(-1, keepdims=True) + 1e-20) * jnp.sqrt(8.)
    w = w.astype(bf16).astype(f32)                                         # HF rounding (optional)
    xq = mxfp8_qdq(x)
    y_k = expert(idx, xq)                     # relu2, mxfp8_qdq on intermediate, bf16 outputs [T,8,8192]
    y_k = rms(y_k.astype(f32), expert_norm[i][idx]).astype(bf16)
    routed = jnp.einsum('tk,tkd->td', w, y_k.astype(f32)).astype(bf16)
    sh = relu2(x @ shared_up[i]).astype(bf16) @ shared_down[i]             # [in,out] storage, no transpose here
    sh = rms(sh.astype(f32), shared_norm[i]).astype(bf16)
    return (routed.astype(f32) + sh.astype(f32)).astype(bf16)

logits = jnp.dot(rms(h, norm_w).astype(bf16), output_w.T, preferred_element_type=f32)
```
(residual coefficients `bc = sigmoid(s)`, `rc = where(s < 1, sqrt(1 - bc^2), bc*sqrt(2 e^-s + e^-2s))`.)

## 13. Open items / UNVERIFIED
1. Whether vLLM's fused top-k rounds the routing weights to bf16 (HF does; S4 does not). Effect negligible.
2. RoPE angle precision used by Amazon's trainer (fp32 per S1/S4 comments; HF uses f64). Matters only at very long positions.
3. Top-k tie-breaking order (irrelevant unless exact ties).
4. Amazon launch blog / tech report not read (no extra math expected; all three implementations agree).
5. Checkpoint per-layer norm tensor names: vLLM maps `attention_norm.weight` etc. (RMSNorm `.weight`), residual gates `.scale`, expert norms `.scale` - confirm against the safetensors index when the download finishes. Resolved: the loader's expected tensor
   names match all 1275 tensors of the real index (`tests/loader/test_index_layout.py`).
