# ergo-tpu: design (v2, after the performance and correctness reviews)

> Public release note: this is the PRE-bring-up design contract, kept as written (apart from redaction of
> setup-specific names: `YOUR_TPU_NAME`, `YOUR_ZONE`, `YOUR_BUCKET`, `YOUR_W0_INTERNAL_IP`, `your-tpu-wN`). The
> final measured state is in `docs/RESULTS.md`. Deviations adopted later: the glue-bundle runtime defaults,
> `rope_roll` ON, MoE expert placement `rs1` (`configs/placement/rs1.json`), the loader knobs of the load audit,
> the K-by-context speculative preset (`configs/spec_kctx.json`). References to `BRIEF.md`, `docs/MODULES.md`,
> `docs/PLAN.md` and `notes/*` point to unpublished development files. One behaviour edit: the shared-slice
> pause-file preflight (§8) was generalized to an optional `ERGO_PAUSE_FILE` / `ERGO_PAUSE_WORKERS` check
> (off by default), as in the published code. The `Status:` line below is historical (the notes it ranks above
> this file are unpublished; `notes/u3` = `docs/reference/ERGO-REFERENCE-MATH.md`). Later additions not covered
> here: DSpark speculative decoding (`docs/SPEC-DECODE.md`; §9.3 still lists it as out of v1 scope), the serve
> presets, and `prefill_interleave` / `call_len_table` (arm Q, not the default).

Status: authoritative build contract for the 7 module groups A-G (see `docs/MODULES.md`). `BRIEF.md` decisions and
`notes/u3`, `notes/u6` numerics take precedence over anything here; if this file contradicts them, the notes win and this
file is fixed. Every number is labelled **[M]** measured (by someone, cited), **[E]** estimate, or **[U]** untested.
The review decisions (accepted / changed / rejected) are in §11.

Model: Amazon Ergo MXFP4 (`Amazon-FMR/Ergo`), 64 layers, hidden H=8192, 64 q / 8 kv heads x 128, 256 experts top-8,
ReLU² non-gated FFNs, layer 0 dense (32768), 48 local layers (window 512, interleaved RoPE) + 16 global NoPE layers
(`(i+1)%4==0`), vocab 262144. Target: TPU v4-64 `YOUR_TPU_NAME`, 32 chips, 8 hosts, mesh `(expert=8, feature=4)`.

Notation used everywhere below:

| symbol | meaning | real | tiny test |
|---|---|---|---|
| ME, MF | mesh sizes of axes `expert`, `feature` | 8, 4 | 8, 4 (also 32,1) |
| C = ME*MF | chips | 32 | 32 (fake CPU devices) |
| c = e*MF + f | flat chip index of mesh coord (e, f) | | |
| H | hidden | 8192 | 512 |
| D | head_dim | 128 | 32 |
| Hq, Hkv | q heads, kv heads | 64, 8 | 64, 8 |
| G = Hq/C | q heads per chip | 2 | 2 |
| E, K_top | experts, top-k | 256, 8 | 32, 4 |
| E_loc = E/ME | experts per expert-row | 32 | 4 |
| I | moe_intermediate_size | 4096 | 512 |
| I_f = I/MF | the chip's slice of I (N of GEMM1, K of GEMM2) | 1024 | 128 |
| S_sh | shared_intermediate_size | 8192 | 1024 |
| I_d | first_dense_intermediate_size | 32768 | 2048 |
| V | vocab | 262144 | 512 |
| W | local_attention_window | 512 | 16 |
| L | num_hidden_layers | 64 | 8 |
| B | lanes held in the decode state (`batch_lanes`) | 16 (default) | 4 |
| b | lanes of one compiled decode program (`decode_lane_buckets`) | 1, 16 | 1, 4 |
| S_max | max_seq per lane | 32768 (default) | 128 |
| Cp | prefill chunk (tokens) | 1024 (default) | 32, 64 |
| Tc = Cp/C | prefill tokens owned by one chip (token-sharded residual) | 32 | 1, 2 |
| T | rows in flight (b in decode, Cp in prefill) | | |

`P(CHIP)` is shorthand for `PartitionSpec(("expert", "feature"))` on the leading dim (block index = c).
Rounding notation: `bf16(x)` = cast to bfloat16 (value continues as bf16); `rnd(x)` = `lax.reduce_precision(x, 8, 7)`
(f32 value rounded to the nearest bf16, RNE, stays f32). Both are rounding points; `rnd` is used wherever the
reference writes `x.to(bf16).float()` (u6 critic item: XLA may drop f32->bf16->f32 convert pairs, §9.2 L1 gate).
In code a bf16 rounding point consumed only by f32 math is upcast with `up(x) = rnd(f32(x))` (layers.py), never a bare
`.astype(F32)`: the reduce-precision op survives an XLA convert-pair fold. Covered: GEMM1 before relu^2, qkv before
QK-norm, QK-norm before RoPE, GEMM2 before the per-expert norm, branch outputs before the post-norms, routed + shared
combine, weighted-sum inputs, MXFP8 qdq inputs. `tests/model/convert_lint.py` (test_forward) asserts that every
`convert bf16 -> f32` in the lowered prefill / decode programs feeds only `reduce_precision`.

---------------------------------------------------------------------------------------------------------------------
## 0. The core decision: replicated decode residual, chip-sliced dense weights, EP x K-split experts ("layout R-K")

**Decode.** The fp32 residual stream `h [b, H]` is **replicated on all 32 chips**. Every norm, residual gate, router and
top-k is computed redundantly and identically on every chip (no collective). Each chip owns:

- 2 query heads (`G = Hq/C`) and computes the k/v of their kv head locally (kv head `= (c*G) // (Hq/Hkv)`, which is
  `e` on the (8,4) mesh); its own KV cache copy (kv data duplicated over the 4 feature chips of a row);
- a `1/C` slice of every dense matrix (attention out-proj columns, shared expert, dense layer 0, embedding and head
  vocab rows);
- for routed experts: experts `[e*E_loc, (e+1)*E_loc)` (expert axis) and the slice `[f*I_f, (f+1)*I_f)` of their
  intermediate dim, for **both** projections: GEMM1 (`up`, K=H, N=I) is split along **N**, GEMM2 (`down`, K=I, N=H) is
  split along **K**. The whole expert FFN chain `up -> relu² -> MXFP8 -> down` is therefore **chip-local**; each chip
  produces an f32 partial of the expert output over the full H, and the 4 feature partials of a route are summed by
  the same collective that sums the shared expert.

Per decode MoE layer this needs **2 collectives** (any b, default `moe_decode_combine="route_psum"`):

| # | collective | axis | payload (f32) | purpose |
|---|---|---|---|---|
| C1 | `psum` | all 32 | [b, H] | attention out-proj partials -> `a` |
| C2 | `psum` | all 32 | [b, K_top+1, H] | per-route GEMM2 K-partials (slot j < K_top; nonzero only on the owner row's 4 chips) + shared-expert down partials (slot K_top) |

After C2 every chip holds the exact f32 GEMM2 sums of all b*K_top routes, so `y = bf16(.)`, the per-expert norm
(exact over all of H), the route weighting and the shared-expert norm are computed replicated, in reference order.
For large b the alternative `moe_decode_combine="scatter"` (same weights) uses the prefill combine (§2.5): FEATURE
`psum_scatter` of route rows + FEATURE sum-of-squares psum + CHIP psum of `[b, 2, H]` — 3 collectives with a smaller
CHIP payload; L1/P0 benchmarks pick the crossover b (§4.1).

Dense layer 0 needs C1 and one `psum` f32 over all 32 of [b, H]. Per step: one embedding `psum` [b, H] (all 32) and the
sampler's `all_gather` of candidates (all 32). Per decode call: one health `pmax` (§6.2).

**Prefill** uses a **token-sharded residual** (`h [Cp, H]` sharded over CHIP on tokens, Tc rows per chip): norms and
residual updates are local on the chip's Tc tokens; `xa` and `xf` are all-gathered (bf16) before the attention and FFN
sublayers; out-proj and FFN partials are reduce-scattered over tokens. Routed experts use the same weights as decode;
route rows are reduced with a FEATURE `psum_scatter` in chunks of owned routes (§2.5, §4.2).

**Why R-K (decision recorded as measured, M1/M1b):** with R-K a decode MoE layer costs 2 CHIP collectives
(≈ 2 x 55-85 µs [M]); prior GLM engine's feature-sharded residual ("layout S") needs >= 9 single-axis collectives per layer
(6 norm psums + qkv/router/up psums + o all-gather + 2 expert psums; ≥ 9 x 13-39 µs [M] = 120-350 µs). The old
§0 rule ("keep R unless a 32-chip psum costs > 3x a 4-chip psum") is retired: it compared 1 vs 3 collectives, but S
needs 9. Keep R-K.

Mesh shape is a config knob: `(4,8)` (I_f = 512) and `(32,1)` (pure EP32, feature collectives become no-ops, same
code) are benchmarkable; `(1,32)` needs `tk_down = 128` (outside the production tile rules, `allow_untested_tiles`).

---------------------------------------------------------------------------------------------------------------------
## 1. Package layout and ownership

Groups: **A** reference + synthetic ckpt, **B** JAX model layers + sharded forward, **C** MXFP4 Pallas kernels,
**D** attention kernels + KV caches, **E** loader, **F** runtime/launcher/CLI, **G** tokenizer/chat/parsing/OpenAI server.

```
pyproject.toml                              F   (deps below)
THIRD_PARTY_NOTICES.md (headers in-file)    F   (every group appends its copied-code entries)
ergo_tpu/__init__.py                        F
ergo_tpu/config.py                          F   §2.1 verbatim (everyone imports; nobody else edits without F)
ergo_tpu/numerics.py                        B   numpy-only shared constants: residual_coefs, inv_freq, rope_table (§2.7)
ergo_tpu/reference/__init__.py              A
ergo_tpu/reference/mxfp.py                  A   numpy: E2M1 table, dequant_mxfp4, mxfp8_qdq_np, e8m0
ergo_tpu/reference/naive.py                 A   torch oracle, modes "sglang" | "engine" (port of SGLang ergo_naive_reference.py)
ergo_tpu/reference/stream.py                A   layer-streamed oracle for the real checkpoint (TensorSource)
ergo_tpu/synthetic/__init__.py              A
ergo_tpu/synthetic/configs.py               A   TINY / SMALL HF-style config dicts + TINY_RUNTIME
ergo_tpu/synthetic/quantize.py              A   bf16 -> MXFP4 (real scaling rule) numpy
ergo_tpu/synthetic/make_ckpt.py             A   write a multi-shard safetensors checkpoint in the real format
ergo_tpu/model/__init__.py                  B
ergo_tpu/model/weights.py                   B   ErgoWeights pytrees + weight_specs(cfg) (§2.3)
ergo_tpu/model/layers.py                    B   rmsnorm, gated residual, rope (table), qk-norm, relu2, mxfp8_qdq, dot_f32, rnd
ergo_tpu/model/attention.py                 B   attention sublayer, decode (replicated) + prefill (token-sharded) (calls D)
ergo_tpu/model/moe.py                       B   router, ownership, MoE sublayer decode + prefill (calls C)
ergo_tpu/model/dense.py                     B   layer-0 FFN
ergo_tpu/model/embed_head.py                B   embedding lookup, final norm, head logits
ergo_tpu/model/forward.py                   B   embed / decoder_layers_{prefill,decode} / final_logits (§2.5)
ergo_tpu/kernels/__init__.py                C
ergo_tpu/kernels/mxfp4/__init__.py          C
ergo_tpu/kernels/mxfp4/format.py            C   PackedMxfp4 + repack (numpy and on-device jnp, chunked) + dequant
ergo_tpu/kernels/mxfp4/panels.py            C   GroupMeta; prefill Panels planner + pack/unpack; decode Slots planner (no sort)
ergo_tpu/kernels/mxfp4/kernel.py            C   Pallas mxfp4_group_matmul
ergo_tpu/kernels/mxfp4/xla.py               C   XLA fallback (lax.map over groups)
ergo_tpu/kernels/mxfp4/api.py               C   routed_projection(): backend dispatch
ergo_tpu/kernels/mxfp4/configs.py           C   production tile table + VMEM estimator
ergo_tpu/kernels/attention/__init__.py      D
ergo_tpu/kernels/attention/decode.py        D   Pallas flash-decoding over the global cache, traced (slot, kv-block) pair grid
ergo_tpu/kernels/attention/prefill.py       D   Pallas flash prefill, causal, global cache, traced kv bound
ergo_tpu/kernels/attention/xla.py           D   XLA versions of all four attention ops (incl. local ring, blocked)
ergo_tpu/kernels/attention/api.py           D   attend_* dispatch
ergo_tpu/kernels/attention/configs.py       D   production block sizes + VMEM estimates
ergo_tpu/cache/__init__.py                  D
ergo_tpu/cache/kv.py                        D   KVCache pytree, specs, init, ring/global writes (lane-indexed), ring context
ergo_tpu/loader/__init__.py                 E
ergo_tpu/loader/safetensors_index.py        E   index json + ranged header parse -> TensorInfo
ergo_tpu/loader/source.py                   E   ByteSource protocol, LocalFileSource, GcsSource, TensorSource
ergo_tpu/loader/layout.py                   E   placement table: ckpt tensor -> device target/spec/chip blocks (§3)
ergo_tpu/loader/plan.py                     E   per-host byte-range plan + merging
ergo_tpu/loader/convert.py                  E   host conversions (bf16 views, gathers, column slices, residual coefs via numerics)
ergo_tpu/loader/load.py                     E   load_weights(), load_from_state_dict()
ergo_tpu/loader/verify.py                   E   dtype/shape/finite/scale-range checks, checksums, manifests
ergo_tpu/loader/shm_cache.py                E   optional /dev/shm/ergo/cache raw-slice cache
ergo_tpu/runtime/__init__.py                F
ergo_tpu/runtime/mesh.py                    F   build_mesh(cfg, devices) from coords
ergo_tpu/runtime/distributed.py             F   jax.distributed init, rank, control channel
ergo_tpu/runtime/state.py                   F   DecodeState + program I/O dataclasses (§6)
ergo_tpu/runtime/sampler.py                 F   distributed sampler, strict-thinking mask, stop logic
ergo_tpu/runtime/programs.py                F   build_programs(): prefill / decode[b] / score / init / check_replicas
ergo_tpu/runtime/compile.py                 F   AOT compile, persistent cache, memory admission, lazy compile
ergo_tpu/runtime/hlo_checks.py              F   collective admission, weight/cache copy rejection, f32-dot precision lint
ergo_tpu/runtime/observe.py                 F   JSON logs, run receipts, phase timers, /metrics registry
ergo_tpu/runtime/engine_api.py              F   §2.6 verbatim (G codes against it)
ergo_tpu/runtime/engine.py                  F   lane scheduler, pipelined rank-0 command loop, streaming
ergo_tpu/runtime/worker.py                  F   per-host main (gate:<name> fails fast without run_gate; run-dir upload at exit)
ergo_tpu/runtime/gates.py                   F   §9.2 gate bodies (rounding, replica, layer/prefill/decode parity)
ergo_tpu/launcher/__init__.py               F
ergo_tpu/launcher/hosts.py                  F   host list (ssh aliases / gcloud --worker)
ergo_tpu/launcher/stage.py                  F   git archive -> /dev/shm/ergo/src/<sha>
ergo_tpu/launcher/launch.py                 F   preflight, start, stop, status, logs
ergo_tpu/launcher/remote/__init__.py        F
ergo_tpu/launcher/remote/preflight.py       F   stdlib-only helper run on hosts
ergo_tpu/cli.py, ergo_tpu/__main__.py       F   `python -m ergo_tpu <cmd>`
ergo_tpu/serving/__init__.py                G
ergo_tpu/serving/tokenizer.py               G   ErgoTokenizer (tokenizers + spm control ids)
ergo_tpu/serving/chat.py                    G   render_chat() == chat_template.jinja, ids with sanitize
ergo_tpu/serving/parse.py                   G   streaming reasoning/content/tool-call parser
ergo_tpu/serving/protocol.py                G   OpenAI request/response models
ergo_tpu/serving/openai_server.py           G   FastAPI app
ergo_tpu/serving/ui.py                      G   browser chat page served at `/` (embedded HTML)
tests/conftest.py                           F   force JAX_PLATFORMS=cpu, 32 host devices, interpret flag
tests/fixtures/topology.py                  F   synthetic v4-64 device coords
tests/<group dirs mirroring the package>    each group
tests/integration/test_tiny_e2e.py          F   A ckpt -> E load -> F programs -> tokens == A oracle
tests/integration/test_e2e_parity.py        -   integration: 8-host load -> engine 16 tokens vs A fp32/engine oracle
tests/integration/test_real_lowering.py     -   integration: real-size programs lowered for TPU v4 from CPU
scripts/tpu/lower_real.py                   -   real-size TPU lowering + CPU memory_analysis (no pod needed)
scripts/tpu/*.py                            F (C, D contribute gates)   TPU bring-up gates and benchmarks
```

Import rules (tested by `tests/test_import_boundaries.py`, F): `config`, `numerics`, `launcher`, `serving`,
`runtime/engine_api` import no JAX; `numerics` imports only numpy (everyone may import it); `reference` and `synthetic`
import no `ergo_tpu.model|kernels|runtime|loader` except `loader.source` (TensorSource, for `stream.py`); `model` imports
`kernels`, `cache`, `config`, `numerics` only; `kernels` and `cache` import only `config`; `loader` imports `config`,
`numerics`, `kernels.mxfp4.format`, `model.weights`; nothing imports `serving` except `runtime/worker.py`.

Dependencies (`pyproject.toml`): `jax==0.11.2, jaxlib==0.11.2` (pod: `jax[tpu]==0.11.2` -> libtpu 0.0.48), `numpy`,
`ml_dtypes`, `safetensors`, `tokenizers`, `jinja2`, `fastapi`, `uvicorn`, `pydantic`; extra `[pod]`:
`google-cloud-storage`; extra `[test]`: `pytest`, `torch` (CPU, reference only), `httpx2`. Python 3.12.

---------------------------------------------------------------------------------------------------------------------
## 2. Interfaces (the contract)

### 2.1 `ergo_tpu/config.py` (verbatim; F writes it on day 0)

```python
from __future__ import annotations
import dataclasses, json, math
from pathlib import Path
from typing import Any, Literal

EXPERT, FEATURE = "expert", "feature"
CHIP = (EXPERT, FEATURE)                      # PartitionSpec entry for "all chips, c = e*MF + f"
CTRL = {"pad": 0, "eos": 1, "bos": 2, "unk": 3, "mask": 4,
        "ctrl0": 7, "ctrl1": 8, "ctrl2": 9, "ctrl3": 10, "ctrl4": 11, "ctrl100": 248}
STOP_IDS = (1, 248)

@dataclasses.dataclass(frozen=True)
class ModelConfig:
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 262144
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 2.8284271247461903
    global_attention_every_n_layers: int = 4
    local_attention_window: int = 512
    global_attention_scale: float | None = None
    rope_theta: float = 1.0e6
    rms_norm_eps: float = 1e-12
    max_position_embeddings: int = 1048576
    quant_method: str = "mxfp4"

    @classmethod
    def from_hf(cls, cfg: dict[str, Any] | str | Path) -> "ModelConfig":
        if not isinstance(cfg, dict):
            cfg = json.loads(Path(cfg).read_text(encoding="utf-8"))
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in cfg.items() if k in names}
        kw["quant_method"] = (cfg.get("quantization_config") or {}).get("quant_method", "none")
        assert cfg.get("moe_routing_method", "sigmoid_topk") == "sigmoid_topk"
        assert cfg.get("moe_expert_output_rms_norm", True) and cfg.get("moe_latent_size", 0) == 0
        assert cfg.get("moe_load_balance_strategy", "deepseek") == "deepseek"
        assert cfg.get("global_attention_scale") is None, "global_attention_scale is not implemented"
        return cls(**kw)

    def is_local(self, i: int) -> bool:  return (i + 1) % self.global_attention_every_n_layers != 0
    def is_moe(self, i: int) -> bool:    return self.num_experts > 0 and i >= self.num_dense_blocks
    def local_index(self, i: int) -> int:   # index into the local-layer cache tuple
        assert self.is_local(i); return i - (i + 1) // self.global_attention_every_n_layers
    def global_index(self, i: int) -> int:  # index into the global-layer cache tuple
        assert not self.is_local(i); return (i + 1) // self.global_attention_every_n_layers - 1
    @property
    def num_local(self) -> int:  return sum(self.is_local(i) for i in range(self.num_hidden_layers))
    @property
    def num_global(self) -> int: return self.num_hidden_layers - self.num_local

Backend = Literal["pallas", "xla"]

@dataclasses.dataclass(frozen=True)
class KernelConfig:
    moe: Backend = "pallas"
    attn_decode: Backend = "pallas"           # global layers; local ring decode is always XLA
    attn_prefill: Backend = "pallas"          # global layers; local prefill is always XLA
    mxfp4_pack_tk: int = 1024                 # K tile baked into the on-device layout (tk_up; tk_down = min(tk, I_f))
    mxfp4_grid: Literal["n_first", "group_first"] = "n_first"   # n_first = gmm_fp4 measured order (§5.1)
    moe_prefill_pm: int = 32                  # rows per expert panel in prefill (decode uses round_up(b, 8))
    moe_tn: int = 512                         # N tile (>= 512 in production: v4 256-wide tile bug)
    attn_decode_block_kv: int = 1024
    attn_prefill_block_kv: int = 512
    attn_block_q: int = 128                   # rows of (token, head) pairs per prefill q block
    allow_untested_tiles: bool = False        # permit tk/tn/bkv outside the production rules (CPU tests, (1,32))
    vmem_limit_bytes: int | None = None
    interpret: bool = False                   # True on CPU

@dataclasses.dataclass(frozen=True)
class RuntimeConfig:
    mesh_shape: tuple[int, int] = (8, 4)      # (expert, feature); product must equal device count
    batch_lanes: int = 16                     # B: lanes in the decode state / KV cache
    decode_lane_buckets: tuple[int, ...] = (1, 16)   # compiled decode programs; max must equal batch_lanes
    max_seq: int = 32768                      # S_max per lane (global cache length)
    prefill_chunks: tuple[int, ...] = (1024,) # compiled prefill sizes (first compiled at startup, rest lazily)
    decode_steps_per_call: int = 16           # N_max of the on-device loop
    moe_decode_combine: Literal["route_psum", "scatter"] = "route_psum"
    moe_decode_scatter_min_lanes: int = 0     # > 0: decode programs with b >= this use "scatter" (set from P0 bench)
    moe_prefill_route_chunk: int | None = None    # owned routes per chunk; None -> round_up(2*Cp*K_top/ME, pm)
    mxfp8_act: bool = True                    # MXFP8 qdq on routed-expert GEMM inputs
    mxfp8_impl: Literal["int", "cast"] = "int"
    round_route_weights_bf16: bool = False
    shared_expert_layout: Literal["in_out", "out_in"] = "in_out"   # orientation of shared_{up,down}_proj (u6 B3)
    sample_candidates_per_chip: int = 64      # effective value = min(this, V/C)
    num_layers_override: int | None = None    # reduced-layer bring-up runs (loads layers < n)
    hbm_usable_bytes: int = 33_000_000_000
    hbm_headroom_bytes: int = 4_000_000_000
    activation_reserve_bytes: int = 1_500_000_000
    xla_flags: tuple[str, ...] = ()           # exported as XLA_FLAGS by the launcher (recorded in the receipt)
    libtpu_init_args: tuple[str, ...] = ()    # exported as LIBTPU_INIT_ARGS
    kernels: KernelConfig = KernelConfig()

@dataclasses.dataclass(frozen=True)
class Config:
    model: ModelConfig
    runtime: RuntimeConfig

    # derived geometry (all asserted in validate())
    @property
    def me(self) -> int: return self.runtime.mesh_shape[0]
    @property
    def mf(self) -> int: return self.runtime.mesh_shape[1]
    @property
    def chips(self) -> int: return self.me * self.mf
    @property
    def num_layers(self) -> int: return self.runtime.num_layers_override or self.model.num_hidden_layers
    @property
    def q_per_chip(self) -> int: return self.model.num_attention_heads // self.chips
    @property
    def experts_per_row(self) -> int: return self.model.num_experts // self.me
    @property
    def inter_per_chip(self) -> int: return self.model.moe_intermediate_size // self.mf      # I_f
    @property
    def tk_up(self) -> int: return self.runtime.kernels.mxfp4_pack_tk
    @property
    def tk_down(self) -> int: return min(self.runtime.kernels.mxfp4_pack_tk, self.inter_per_chip)
    @property
    def sample_candidates(self) -> int:
        return min(self.runtime.sample_candidates_per_chip, self.model.vocab_size // self.chips)
    def route_chunk(self, cp: int) -> int: ...      # moe_prefill_route_chunk or round_up(2*cp*K_top/ME, pm), <= cp*K_top
    def decode_combine(self, b: int) -> str: ...    # "scatter" if 0 < moe_decode_scatter_min_lanes <= b else moe_decode_combine
    def kv_head_of_chip(self, c: int) -> int:
        return (c * self.q_per_chip) // (self.model.num_attention_heads // self.model.num_key_value_heads)

    def validate(self, device_count: int | None = None) -> None: ...   # §3.1 rules + §3.4 budget; raises ValueError
    def hbm_report(self) -> dict[str, int]: ...   # §3.4 table computed from the config

    @classmethod
    def load(cls, hf_config: str | Path | dict, **runtime_overrides: Any) -> "Config": ...
```

`Config.load` accepts nested overrides (`kernels={...}`); `RuntimeConfig` and `KernelConfig` also round-trip through
JSON (`to_json()/from_json()`, tuples restored) because the launcher ships them to the hosts as `run.json`.

### 2.2 MXFP4 container (owned by C, imported by B and E): `ergo_tpu/kernels/mxfp4/format.py`

Format = `gmm_fp4` **`fp4_bf16`, axis `"k"`** (tests/fixtures/third_party/gmm_fp4.py), with the checkpoint's [E, out, in]
transposed to [E, K, N] at repack. Checkpoint facts (u6 B1): `[E, out, in/2]` U8, low nibble = even K, E8M0 bias 127,
scale bytes 99..126 (well inside the format's valid 2..252).

```python
@dataclasses.dataclass(frozen=True)          # registered pytree: data/scale are leaves, k/n/tk static
class PackedMxfp4:
    data:  jax.Array   # int32 [E, K/8, N]       8 e2m1 per word, fp4_bf16 slot/sign fields (gmm_fp4 _pack_bf16_fields)
    scale: jax.Array   # int32 [E, K/tk, tk/128, N]  UE8M0 bytes packed 4 per word (gmm_fp4 axis-"k" scale layout
                       #                              with the singleton pieces//4 axis squeezed)
    k: int; n: int; tk: int                  # GLOBAL logical K, N and the packing tile (inside shard_map the
                                             # kernels take K/N from the local array shapes; k/n are for validation)

def repack_np(weight_u8: np.ndarray, scale_u8: np.ndarray, *, tk: int) -> tuple[np.ndarray, np.ndarray]:
    """checkpoint [E, N, K/2] u8 + [E, N, K/32] u8 -> (data int32 [E, K/8, N], scale int32 [E, K/tk, tk/128, N])."""
def repack_device(weight_u8: jax.Array, scale_u8: jax.Array, *, tk: int, expert_chunk: int = 4) -> tuple[jax.Array, jax.Array]:
    """Same function in jnp int ops, lax.map over chunks of `expert_chunk` experts (bounded temporaries);
    runs on TPU per local shard; bit-identical to repack_np."""
def dequant_np(data, scale, *, tk) -> np.ndarray:            # f32 [E, K, N]  (tests, oracle cross-check)
def dequant_jnp(data, scale, *, tk) -> jax.Array:            # bf16 [E, K, N] (XLA fallback; exact in bf16)
def check_scale_range(scale_u8) -> tuple[int, int]           # raises if min < 2 or max > 252 (255 = NaN never valid)
```

Sharding: `up` (K=H, N=I) is sharded on E (expert axis) and N (feature axis); `down` (K=I, N=H) on E (expert axis) and
K (feature axis). Since `tk_down` divides I_f, a K-slice on tk boundaries of the checkpoint is exactly the chip's block
of the global container (data word rows `[f*I_f/8, (f+1)*I_f/8)`, scale tiles `[f*I_f/tk, ...)`), so repacking a chip's
checkpoint slice `[E_loc, N_slice, K_slice/2]` gives its block directly; no cross-chip data movement at load.

### 2.3 Device weights (owned by B, produced by E): `ergo_tpu/model/weights.py`

All classes are frozen dataclasses registered as pytrees. Global shapes / dtypes / PartitionSpecs below are exact; the
local shape inside `shard_map` is the global shape divided per the spec.

```python
@dataclass class AttnWeights:
    wqkv: Array     # bf16 [C, G*D + 2*D, H]    P(CHIP)        rows = [q heads of chip | k of its kv head | v of it], [out,in]
    wo:   Array     # bf16 [C, H, G*D]          P(CHIP)        wo[:, cols of the chip's q heads], [out,in]
    q_norm: Array   # f32 [D]  P()
    k_norm: Array   # f32 [D]  P()
@dataclass class BlockNorms:                      # all f32 [H] P()
    attention_norm; post_attention_norm; ffn_norm; post_ffn_norm
    attn_bc; attn_rc; ffn_bc; ffn_rc              # numerics.residual_coefs(post_*_residual.scale) (§2.7)
@dataclass class DenseFFN:
    up:   Array     # bf16 [C, I_d/C, H]   P(CHIP)    rows of feed_forward.up.weight [I_d, H]
    down: Array     # bf16 [C, H, I_d/C]   P(CHIP)    cols of feed_forward.down.weight [H, I_d]
@dataclass class MoEWeights:
    gate_kernel: Array   # bf16 [H, E]  P()              [in, out] as stored
    router_bias: Array   # f32 [E]      P()
    up:   PackedMxfp4    # K=H, N=I : data [E, H/8, I] P(EXPERT, None, FEATURE); scale [E, H/tk_up, tk_up/128, I] P(EXPERT, None, None, FEATURE)
    down: PackedMxfp4    # K=I, N=H : data [E, I/8, H] P(EXPERT, FEATURE, None); scale [E, I/tk_down, tk_down/128, H] P(EXPERT, FEATURE, None, None)
    expert_norm: Array   # f32 [E, H]   P()   expert_output_norm.scale, REPLICATED (norm runs after C2 on full H)
    shared_up:   Array   # bf16 [C, H, S_sh/C]  P(CHIP)  column block c of shared_up_proj as [H(in), S_sh(out)]
    shared_down: Array   # bf16 [C, S_sh/C, H]  P(CHIP)  row block c of shared_down_proj as [S_sh(in), H(out)]
    shared_norm: Array   # f32 [H] P()
@dataclass class LayerWeights:
    attn: AttnWeights; norms: BlockNorms; ffn: DenseFFN | MoEWeights
@dataclass class ErgoWeights:
    embed:   Array       # f32  [C, V/C, H]  P(CHIP)   tok_embeddings rows (kept F32: u6 A2)
    layers:  tuple[LayerWeights, ...]          # len = cfg.num_layers; Python-unrolled (no stacking, §6.4)
    final_norm: Array    # f32 [H] P()
    lm_head: Array       # bf16 [C, V/C, H] P(CHIP)   output.weight rows
    rope_cos: Array      # f32 [S_max, D/2] P()      numerics.rope_table (host-computed, §2.7)
    rope_sin: Array      # f32 [S_max, D/2] P()

def weight_specs(cfg: Config) -> ErgoWeights          # same tree, leaves = PartitionSpec
def weight_shapes(cfg: Config) -> ErgoWeights         # same tree, leaves = jax.ShapeDtypeStruct (global)
def local_view(w: ErgoWeights) -> ErgoWeights         # inside shard_map: drop the leading size-1 chip dim of P(CHIP) leaves
```
With `shared_expert_layout="out_in"` the loader transposes the two shared tensors on the host so the device layout
above is unchanged; A's oracle honours the same switch.

### 2.4 Kernel APIs (all callable inside `shard_map` on local blocks; all have an XLA twin selected by `cfg.runtime.kernels`)

**C: MXFP4 grouped projection** (`ergo_tpu/kernels/mxfp4/{panels,api}.py`)

```python
@dataclass class GroupMeta:              # pytree; what the kernel needs
    expert:     Array  # int32 [G_cap]  local expert of group g (0 when inactive)
    num_groups: Array  # int32 []       active groups (traced grid extent)

# ---- prefill: owned-route panels (sorting is fine at prefill sizes)
@dataclass class Panels:                 # pytree, all int32/bool device arrays
    meta: GroupMeta    # groups = panels of pm rows; G_cap = P
    row_start: Array   # int32 [P]   start of the panel in the expert-sorted owned-route order
    live:      Array   # int32 [P]   live rows in the panel (0..pm)
    order:     Array   # int32 [Rc]  chunk-route ids sorted by (not owned, local expert, route id) - stable
    restore:   Array   # int32 [Rc]  flat panel row (p*pm + i) of each chunk route (valid where owned)
    owned:     Array   # bool  [Rc]
def panel_capacity(r: int, pm: int, e_loc: int) -> int:   # static P = min(r, ceil(r/pm) + e_loc - 1), >= 1
def plan_panels(local_expert: Array, owned: Array, *, pm: int, num_local_experts: int) -> Panels
def pack_rows(src: Array, src_row: Array, panels: Panels, *, pm: int) -> Array    # -> [P, pm, K], padding rows 0
def unpack_rows(out: Array, panels: Panels) -> Array                              # [P, pm, N] -> [Rc, N], unowned = 0

# ---- decode: distinct selected experts ("slots"), no sort, no row gathers
@dataclass class Slots:
    meta: GroupMeta    # groups = distinct owned experts; G_cap = S_cap = min(E_loc, T*K_top)
    route_slot: Array  # int32 [T, K_top]  slot of route (t, j) (0 where not owned)
    owned:      Array  # bool  [T, K_top]
def plan_slots(local_expert: Array, owned: Array, *, num_local_experts: int) -> Slots
    # used[k] = any(owned & local_expert == k) (one-hot compare [T*K_top, E_loc]); slot_of[k] = cumsum(used)-1;
    # expert[s] = the k with used[k] & slot_of[k] == s (compare + masked sum); num_groups = sum(used)

def routed_projection(lhs: Array, w: PackedMxfp4, meta: GroupMeta, *, cfg: KernelConfig,
                      out_dtype=jnp.bfloat16, shared_lhs: bool = False) -> Array
    # shared_lhs=False: lhs [G_cap, m, K_loc] bf16 (group g uses lhs[g]);  shared_lhs=True: lhs [m, K_loc] for every group
    # w = LOCAL container (data [E_loc, K_loc/8, N_loc]) -> [G_cap, m, N_loc] out_dtype
    # = for every active group g: out_dtype(lhs_g @ dequant(w)[expert[g]]) with f32 accumulation; inactive groups = 0
```
Decode uses `m = Tp = round_up(b, 8)` (all rows computed for every slot, selection after the kernel);
prefill uses `m = pm`. For GEMM2 the K_loc of the container is I_f (K-split) and `out_dtype=f32` (partials).

**D: attention + caches** (`ergo_tpu/cache/kv.py`, `ergo_tpu/kernels/attention/api.py`)

```python
@dataclass class KVCache:                 # pytree; tuples indexed by ModelConfig.local_index / global_index
    local_k:  tuple[Array, ...]   # num_local  x bf16 [C, B, W, D]      P(CHIP)  ring, slot = pos % W
    local_v:  tuple[Array, ...]
    global_k: tuple[Array, ...]   # num_global x bf16 [C, B, S_max, D]  P(CHIP)  contiguous, index = pos
    global_v: tuple[Array, ...]
def kv_specs(cfg) -> KVCache; def kv_shapes(cfg) -> KVCache; def init_kv(cfg, mesh) -> KVCache  # zeros, sharded

# inside shard_map, on local arrays with the chip dim squeezed ([B, W, D], [B, S, D]); `lanes` int32 [b] are DISTINCT
# state-lane ids of the b program slots; `mask` bool [b] (False => no write)
def ring_write_decode(ring, new: Array[b, D], lanes, pos: Array[b], mask) -> ring
def global_write_decode(cache, new: Array[b, D], lanes, pos: Array[b], mask) -> cache
def ring_context(ring, lane: Array[], start: Array[]) -> tuple[Array[W, D], Array[W] int32]
    # BEFORE writing a prefill chunk: the lane's ring rows and the absolute position held by each slot
    # p_s = start - 1 - ((start - 1 - s) mod W); p_s < 0 means empty (masked)
def ring_write_prefill(ring, lane, chunk: Array[Cp, D], start, n_valid) -> ring
    # writes only rows j in [max(0, n_valid - W), n_valid) to slot (start + j) % W (<= W rows, no duplicate slots);
    # all other rows are dropped (scatter mode="drop"). Any Cp (Cp > W allowed).
def global_write_prefill(cache, lane, chunk: Array[Cp, D], start) -> cache   # rows past n_valid may be written (harmless)

def attend_decode_local(q: Array[b, G, D], k_ring, v_ring, lanes, pos: Array[b], *, window, scale) -> Array[b, G, D]   # XLA
def attend_decode_global(q: Array[b, G, D], k, v, lanes, lengths: Array[b], *, scale, cfg: KernelConfig) -> Array[b, G, D]
def attend_prefill_local(q: Array[Cp, G, D], k_ctx: Array[W + Cp, D], v_ctx, q_pos: Array[Cp],
                         k_pos: Array[W + Cp], *, window, scale) -> Array[Cp, G, D]
    # XLA, blocked over q blocks of Bq = min(W, Cp) rows: keys = k_ctx[s : s + W + Bq] (memory O(G*Bq*(W+Bq)))
def attend_prefill_global(q: Array[Cp, G, D], k: Array[S, D], v, start: Array[], *, scale,
                          cfg: KernelConfig) -> Array[Cp, G, D]      # keys [0, start + i] visible to query row i
```
Attention numerics (all variants identical, u6 B10.2): scores `f32(q·k)` (bf16 operands, f32 accumulation) `* scale`;
mask -> `-inf`; softmax in f32; `P` cast to bf16; `P·V` with f32 accumulation; output bf16. Window rule: key visible iff
`0 <= q_pos - k_pos <= W - 1` (window includes the current token). `scale = D**-0.5` (`global_attention_scale` null,
asserted). Slots with `lengths == 0` return zeros and cost no kv blocks.

### 2.5 Model forward (owned by B): `ergo_tpu/model/forward.py`

All four functions run **inside** `shard_map(mesh, check_vma=False)` on local blocks (`local_view` applied), with
collectives on axis names `EXPERT`, `FEATURE`, `CHIP`. They never touch sampling.

```python
def embed_decode(cfg, w, ids: Array[b] int32) -> Array[b, H] f32
    # local rows: where(owner, embed_local[ids - c*V/C], 0) -> psum over CHIP (exact: one nonzero term)
def embed_prefill(cfg, w, ids: Array[Cp] int32) -> Array[Tc, H] f32
    # same masked rows for all Cp tokens -> psum_scatter over CHIP on tokens (exact); chip c gets tokens [c*Tc, (c+1)*Tc)
def decoder_layers_prefill(cfg, w, kv: KVCache, h: Array[Tc, H] f32, lane: Array[] int32,
                           start: Array[] int32, n_valid: Array[] int32) -> tuple[KVCache, Array[Tc, H] f32]
def decoder_layers_decode(cfg, w, kv: KVCache, h: Array[b, H] f32, lanes: Array[b] int32, pos: Array[b] int32,
                          live: Array[b] bool) -> tuple[KVCache, Array[b, H] f32]
    # dead slots: no cache write, no owned routes (zero expert work), attention length 0; their h is garbage
    # (prefill likewise: rows >= n_valid own no routes and are not written to the ring; their h is garbage)
def final_logits(cfg, w, h: Array[T, H] f32) -> Array[T, V/C] f32
    # xo = bf16(rms(h) * final_norm); logits_local = dot_f32(xo, lm_head_local^T)
def gather_row(cfg, h_sh: Array[Tc, H] f32, row: Array[] int32) -> Array[1, H] f32
    # prefill -> sampler: psum_CHIP(where(this chip owns `row`, h_sh[row - c*Tc], 0)) (exact)
```

**Precision rules (hard; lint test in §9.1).** `dot_f32(a, b)` = `lax.dot_general` with **bf16 operands** and
`preferred_element_type=f32` (exact products, f32 accumulation; DEFAULT precision is exact for bf16 operands). No
`dot_general`/`einsum` may have an f32 operand unless it carries `precision=HIGHEST`; weighted sums with f32 weights
are written as elementwise multiply + `sum`. `rms(x, w) = x * rsqrt(mean(x², -1) + eps) * w`, all f32.

Per-layer math (exact rounding points; u3 §3-§7 + u6 B5/B8/B9):

```
# ---- attention sublayer, DECODE (layer i), h f32 [b, H] replicated
xa  = bf16(rms(h, attention_norm))
qkv = bf16(dot_f32(xa, wqkv_loc.T))                      # [b, G*D + 2D]
q   = bf16(rms(f32 q_h, q_norm)) per head; k = bf16(rms(f32 k, k_norm))      # rounding #1 (two-rounding QK-norm)
if is_local(i): q, k = bf16(rope(f32 q, pos)), bf16(rope(f32 k, pos))          # rounding #2
    rope: cos, sin = rope_cos[pos], rope_sin[pos] (host table, §2.7); pairs (2j, 2j+1):
          y0 = x0*cos_j - x1*sin_j ; y1 = x0*sin_j + x1*cos_j   (f32)
write k, v to the layer cache at (lanes, pos) where live   -> then attend (current token included)
o   = attend_decode_*(q, cache, lanes, ...)              # bf16 [b, G, D]
a   = bf16(psum_CHIP(dot_f32(o.reshape(b, G*D), wo_loc.T)))          # C1
h   = attn_bc * rms(f32 a, post_attention_norm) + attn_rc * h

# ---- ffn sublayer, DECODE
xf  = bf16(rms(h, ffn_norm))
layer 0:   f = bf16(psum_CHIP(dot_f32(bf16(relu(f32 bf16(dot_f32(xf, up_loc.T)))²), down_loc.T)))
MoE layer:
  logits = dot_f32(xf, gate_kernel); s = sigmoid(logits)                     # f32 [b, E], identical on all chips
  idx = top_k(s + router_bias, K_top)[1]                                     # lax.top_k: ties -> lower index
  w0 = take_along(s, idx); wt = w0 / (sum_j w0 + 1e-20) * scaling            # f32 elementwise
  (optional wt = rnd(wt) behind round_route_weights_bf16)
  owned = (idx // E_loc == e) & live[:, None];  local = clip(idx - e*E_loc, 0, E_loc-1)
  xq  = mxfp8_qdq(xf) if mxfp8_act else xf; xq = pad rows to Tp = round_up(b, 8) (zeros)
  sl  = plan_slots(local, owned, E_loc)                                      # no sort, no gathers
  u   = routed_projection(xq, up_loc, sl.meta, shared_lhs=True)             # bf16 [S_cap, Tp, I_f]
  act = bf16(relu(f32 u)²); act = mxfp8_qdq(act) if mxfp8_act                # 32-blocks inside the chip's I-slice
  yp  = routed_projection(act, down_loc, sl.meta, out_dtype=f32)            # f32 [S_cap, Tp, H] K-partial (I-slice f)
  ypr = where(owned[..., None], yp[sl.route_slot, t], 0)                     # f32 [b, K_top, H] (gather, mode="clip")
  sp  = dot_f32(bf16(relu(f32 bf16(dot_f32(xf, shared_up_loc)))²), shared_down_loc)   # f32 [b, H] partial
  if decode_combine(b) == "route_psum":
    comb = psum_CHIP(concat([ypr, sp[:, None]], 1))                          # C2: f32 [b, K_top+1, H]
    y    = bf16(comb[:, :K_top])                                             # = bf16(full-K GEMM2)
    yn   = bf16(f32 y * rsqrt(mean(f32 y², -1) + eps) * expert_norm[idx])   # per-expert norm BEFORE weighting
    routed = bf16(sum_j(wt[:, j, None] * f32 yn[:, j]))                      # multiply, then f32 sum j = 0..K_top-1
    shared_raw = comb[:, K_top]
  else ("scatter"):  routed, shared_raw = SCATTER_COMBINE(ypr rows, sp)      # below; 3 collectives
  shared_n = bf16(rms(rnd(shared_raw), shared_norm))
  f   = bf16(f32 routed + f32 shared_n)
h   = ffn_bc * rms(f32 f, post_ffn_norm) + ffn_rc * h

# ---- PREFILL (token-sharded residual; h_sh f32 [Tc, H] = tokens [c*Tc, (c+1)*Tc); routes R = Cp*K_top)
xa  = all_gather_CHIP(bf16(rms(h_sh, attention_norm)), tokens)              # P1: bf16 [Cp, H]
qkv, q/k norms, rope, k/v as decode on all Cp rows; local: ctx = ring_context(lane, start) ++ chunk k/v;
  o = attend_prefill_local(...); ring_write_prefill(...) AFTER attention. global: global_write_prefill, then attend.
a_sh = bf16(psum_scatter_CHIP(dot_f32(o.reshape(Cp, G*D), wo_loc.T), tokens))   # P2: [Tc, H]
h_sh = attn_bc * rms(f32 a_sh, post_attention_norm) + attn_rc * h_sh
xf  = all_gather_CHIP(bf16(rms(h_sh, ffn_norm)), tokens)                    # P3: bf16 [Cp, H]
layer 0: f_sh = bf16(psum_scatter_CHIP(dot_f32(bf16(relu(f32 bf16(dot_f32(xf, up_loc.T)))²), down_loc.T), tokens))
MoE: router/top-k/wt/owned on all Cp rows (owned also requires row < n_valid); xq = mxfp8_qdq(xf)
  rank[r] = rank of owned route r among this row's owned routes (route order); n_own[e'] for every row e'
  (computable on every chip: routing is replicated); n_chunks = ceil(max_e' n_own[e'] / Rc)  (identical everywhere)
  yroute = zeros bf16 [Cp, K_top, H/MF]
  for ci in fori_loop(0, n_chunks):                                          # traced trip count
     sel = owned & (rank // Rc == ci)  -> Rc chunk routes (compacted: position rank % Rc)
     pan = plan_panels(local of sel, sel, pm, E_loc)
     u   = routed_projection(pack_rows(xq, token of route, pan), up_loc, pan.meta)    # bf16 [P, pm, I_f]
     act = mxfp8_qdq(bf16(relu(f32 u)²))
     yp  = unpack_rows(routed_projection(act, down_loc, pan.meta, out_dtype=f32), pan)   # f32 [Rc, H]
     SCATTER_COMBINE route part:
       ys = psum_scatter_FEATURE(yp, dim=H, tiled)                         # P4: f32 [Rc, H/MF] (full-K sums)
       y  = bf16(ys); ss = psum_FEATURE(sum(f32 y², -1))                    # P5: f32 [Rc]
       yn = bf16(f32 y * rsqrt(ss / H + eps) * expert_norm[idx, cols f])
       yroute[(t, j) of each chunk route] = yn                               # scatter by route id
  rp  = sum_j(wt[:, j, None] * f32 yroute[:, j])                            # f32 [Cp, H/MF]; other rows' routes are 0
  routed_buf = zeros f32 [Cp, H] with rp at columns [f*H/MF, (f+1)*H/MF)
  sp  = shared partial as decode, on all Cp rows                            # f32 [Cp, H]
  comb_sh = psum_scatter_CHIP(stack([routed_buf, sp], 1), tokens)           # P6: f32 [Tc, 2, H]
  routed = bf16(comb_sh[:, 0]); shared_n = bf16(rms(rnd(comb_sh[:, 1]), shared_norm))
  f_sh = bf16(f32 routed + f32 shared_n)
h_sh = ffn_bc * rms(f32 f_sh, post_ffn_norm) + ffn_rc * h_sh
```
Decode `"scatter"` combine = the prefill route part with Rc = b*K_top (one chunk, rows = `ypr` flattened) followed by
`comb = psum_CHIP(stack([routed_buf, sp], 1))` (f32 [b, 2, H]) and `routed = bf16(comb[:, 0])`.

Numerics notes: (1) in "route_psum" the routed weighted sum is computed in reference order (j = 0..K_top-1); in
"scatter"/prefill the f32 sum is reassociated across expert rows before its single bf16 rounding (within tolerance;
decode == re-prefill tested at 1e-2). (2) The f32 K-partial sum of GEMM2 over 4 chips is an f32 accumulation-order
change only (u6 B9 accepts the same for any tiled matmul). (3) psum over CHIP of a route slot adds exact zeros from
the 28 non-owner chips.

`mxfp8_qdq` (B, `model/layers.py`) implements u3 §5.7 and matches the torch reference
(`mxfp8_utils.py:61-64`: `amax = max(amax, 2^-126)`, `sb = clamp(ceil(log2(amax/448)) + 127, 0, 254)`, `x / 2^(sb-127)`
-> e4m3fn RNE -> `* 2^(sb-127)`) bit-exactly, division-free from bits: blocks of 32 on the last dim, `amax` in f32
(bf16 inputs), `a = max(amax, 2^-126)`, `sb = clamp(expbits(a) - 8 + (mantbits(a) > 0x600000), 0, 254)` (verified
equal to the torch formula on all 32640 finite bf16 magnitudes, [M] CPU), `y = x * 2^(127-sb)` with the factor built
from bits (normal for all sb), e4m3fn RNE with the u6 B8 integer fallback (`mxfp8_impl="int"`) or
`astype(float8_e4m3fn)` (`"cast"`, gated on TPU), result `q * 2^(sb-127)` -> bf16 (exact).

### 2.6 Engine API (verbatim; F writes `ergo_tpu/runtime/engine_api.py` day 0, G codes against it with a fake)

```python
from __future__ import annotations
import dataclasses
from typing import Iterator, Literal, Protocol

FinishReason = Literal["stop", "length", "cancelled", "error"]

@dataclasses.dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    prompt_ids: tuple[int, ...]          # already rendered by serving.chat (no BOS)
    max_new_tokens: int
    temperature: float = 1.0             # 0.0 => greedy
    top_p: float = 0.99
    seed: int | None = None
    want_logprobs: bool = False
    # strict thinking is NOT a request field: the engine sets it from the prompt
    # (thinking = prompt_ids[-1] == CTRL["ctrl1"]), exactly as vLLM's strict-thinking logic.

@dataclasses.dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token_ids: tuple[int, ...]           # new tokens since the previous event (stop token included when it occurs)
    finished: bool = False
    finish_reason: FinishReason | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

class RequestHandle(Protocol):
    def events(self) -> Iterator[TokenEvent]: ...      # blocking iterator; ends after the finished event
    def cancel(self) -> None: ...

class EngineClient(Protocol):
    def submit(self, request: GenerationRequest) -> RequestHandle: ...   # thread-safe; raises if queue full
    def health(self) -> dict: ...                                        # {"ready": bool, "lanes_busy": int, ...}
    def model_info(self) -> dict: ...                                    # {"id": "amazon-ergo", "max_seq": ...}
```

### 2.7 Shared numerics (owned by B): `ergo_tpu/numerics.py` (numpy only; imported by A, B, E)

```python
def residual_coefs(scale_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]
    # f32 throughout, S1/S4 op order: s = sigmoid(scale) (f32); bc = s;
    # rc = where(scale < 1, sqrt(1 - s*s), s * sqrt(2*exp(-scale) + exp(-2*scale)))
def inv_freq(head_dim: int, theta: float) -> np.ndarray    # f32 [D/2] = 1 / theta ** (arange(0, D, 2, f32) / D)
    # must equal torch `1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float) / D))` bitwise (test)
def rope_table(max_seq: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]
    # angle = f32(pos) * inv_freq (one f32 multiply, u3 §4); cos/sin evaluated in f64 of the f32 angle, rounded to f32
```
`numerics` never uses JAX; TPU never evaluates `pow`, `sin`, `cos` for RoPE (host table; u1 §7 practice). A's
`mode="engine"` uses the same table; `mode="sglang"` uses torch's own cos/sin (differences are 1-ulp level).

---------------------------------------------------------------------------------------------------------------------
## 3. Device weight layout, MXFP4 container, HBM budget

### 3.1 Mesh and divisibility

Mesh (BRIEF, measured M1b): the **feature axis = the 4 chips of one host** (2x2 in `x` and `y%2`), the **expert axis =
(y//2, z) across the 8 hosts**, so each host owns exactly one expert group. On the v4-64 (physical 2x4x4, no wrap):
sort devices by the key `(y//2, z, y%2, x)`, reshape to `(ME, MF)`: for (8,4) `e = (y//2)*4 + z`, `f = (y%2)*2 + x`.
The same order gives `(4,8)` (feature = 2 hosts adjacent in z), `(32,1)` (`e = c`), `(1,32)`. `build_mesh` asserts that
for MF <= 4 every feature group lies on one process (warns otherwise) and logs the host of every axis group. Never use
process order (u6 A4; `jax.process_index()` != worker number, M1). Fake CPU devices (tests) use the synthetic coords of
`tests/fixtures/topology.py`: device d -> `(x, y, z) = (d%2, 2*(d//16) + (d//2)%2, (d//4)%4)`, host = `d//4`.

`Config.validate()` enforces:
- mesh: `ME*MF == device count`; `E % ME == 0`; `Hq % C == 0`; `(Hq/Hkv) % G == 0`;
- MoE: `I % MF == 0`, `I_f % 128 == 0`, `H % (MF*128) == 0`; `moe_tn` divides `I_f` and `H`; `H % tk_up == 0`,
  `I_f % tk_down == 0`; production tile rules (`tk_up % 512 == 0`, `tk_down % 512 == 0`, `moe_tn % 512 == 0`, no tile
  dim == 256) unless `allow_untested_tiles`;
- dense: `S_sh % C == 0`; `I_d % C == 0`; `V % C == 0`;
- prefill: every chunk `Cp % C == 0`, `Cp % 8 == 0`, `(Cp*G) % attn_block_q == 0`, `route_chunk(Cp) % moe_prefill_pm == 0`;
- attention: `max_seq % attn_decode_block_kv == 0`, `max_seq % attn_prefill_block_kv == 0`,
  `max_seq <= max_position_embeddings`;
- decode: `decode_lane_buckets` strictly increasing, `max == batch_lanes`; `decode_steps_per_call >= 1`;
- sampler: (clamped, not an error) `sample_candidates = min(sample_candidates_per_chip, V/C)`;
- HBM budget (§3.4).

### 3.2 Per-tensor placement (E implements this table in `loader/layout.py`; B's `weight_specs` must agree)

`x = layer`, ckpt names from the real index (u6 B2). "chip block" is what chip (e, f) / c receives.

| ckpt tensor (dtype, shape) | target | chip block (source slice) | device global / spec | host transform |
|---|---|---|---|---|
| `tok_embeddings.weight` F32 [V,H] | `embed` | rows `[c*V/C, (c+1)*V/C)` | f32 [C,V/C,H] P(CHIP) | none |
| `output.weight` BF16 [V,H] | `lm_head` | rows as above | bf16 [C,V/C,H] P(CHIP) | u16 view -> bf16 |
| `norm.weight` F32 [H] | `final_norm` | all | f32 [H] P() | none |
| (derived) | `rope_cos`, `rope_sin` | all | f32 [S_max, D/2] P() | `numerics.rope_table` |
| `layers.x.attention.wqkv.weight` BF16 [Hq*D+2*Hkv*D, H] | `attn.wqkv` | rows `[c*G*D,(c+1)*G*D)` ++ `Hq*D + kv*D +[0,D)` ++ `Hq*D + Hkv*D + kv*D + [0,D)`, kv = kv_head_of_chip(c) | bf16 [C,G*D+2D,H] P(CHIP) | row gather |
| `layers.x.attention.wo.weight` BF16 [H, Hq*D] | `attn.wo` | cols `[c*G*D,(c+1)*G*D)` | bf16 [C,H,G*D] P(CHIP) | col slice |
| `layers.x.attention.{q,k}_norm.weight` F32 [D] | `attn.{q,k}_norm` | all | f32 [D] P() | none |
| `layers.x.{attention,post_attention,ffn,post_ffn}_norm.weight` F32 [H] | `norms.*` | all | f32 [H] P() | none |
| `layers.x.post_attention_residual.scale` F32 [H] | `norms.attn_bc`, `norms.attn_rc` | all | f32 [H] P() x2 | `numerics.residual_coefs` (f32) |
| `layers.x.post_ffn_residual.scale` | `norms.ffn_bc`, `norms.ffn_rc` | same | same | same |
| `layers.0.feed_forward.up.weight` BF16 [I_d,H] | `ffn.up` | rows `[c*I_d/C, ...)` | bf16 [C,I_d/C,H] P(CHIP) | row slice |
| `layers.0.feed_forward.down.weight` BF16 [H,I_d] | `ffn.down` | cols `[c*I_d/C, ...)` | bf16 [C,H,I_d/C] P(CHIP) | col slice |
| `layers.x.feed_forward.gate_kernel` BF16 [H,E] | `ffn.gate_kernel` | all | bf16 [H,E] P() | none |
| `layers.x.feed_forward.router_bias` F32 [E] | `ffn.router_bias` | all | f32 [E] P() | none |
| `layers.x.feed_forward.up_proj` U8 [E, I, H/2] + `up_proj_scale` U8 [E, I, H/32] | `ffn.up` (K=H, N=I) | experts `[e*E_loc,(e+1)*E_loc)`, rows (N) `[f*I_f, (f+1)*I_f)`, all K bytes | raw u8 device_put, then on-device `repack_device(tk_up)` -> data int32 [E,H/8,I] P(EXPERT,None,FEATURE); scale int32 [E,H/tk_up,tk_up/128,I] P(EXPERT,None,None,FEATURE) | none (repack on TPU) |
| `layers.x.feed_forward.down_proj` U8 [E, H, I/2] + `down_proj_scale` U8 [E, H, I/32] | `ffn.down` (K=I, N=H) | experts as above, all H rows, K **byte columns** `[f*I_f/2, (f+1)*I_f/2)` and scale columns `[f*I_f/32, (f+1)*I_f/32)` | `repack_device(tk_down)` -> data int32 [E,I/8,H] P(EXPERT,FEATURE,None); scale [E,I/tk_down,tk_down/128,H] P(EXPERT,FEATURE,None,None) | column slice (host memory: the host reads whole expert rows once, since its 4 feature chips are local) |
| `layers.x.feed_forward.expert_output_norm.scale` F32 [E,H] | `ffn.expert_norm` | all | f32 [E,H] P() | none |
| `layers.x.feed_forward.shared_up_proj` BF16 [H(in), S_sh(out)] | `ffn.shared_up` | cols `[c*S_sh/C, ...)` | bf16 [C,H,S_sh/C] P(CHIP) | col slice (`out_in`: transpose first) |
| `layers.x.feed_forward.shared_down_proj` BF16 [S_sh(in), H(out)] | `ffn.shared_down` | rows `[c*S_sh/C, ...)` | bf16 [C,S_sh/C,H] P(CHIP) | row slice (`out_in`: transpose first) |
| `layers.x.feed_forward.shared_expert_output_norm.scale` F32 [H] | `ffn.shared_norm` | all | f32 [H] P() | none |

Orientation facts used: wqkv/wo/dense = nn.Linear [out,in]; gate_kernel and shared_* = [in,out] (u3 §5.3/5.5, u6 B3);
routed experts = [E, out, in] (u6 B1). The shared-expert orientation is still empirically UNVERIFIED (u6 B3): the L2
gate (§9.2) runs the ENGINE with `shared_expert_layout` = `in_out` and `out_in` (square tensors: shapes pass either
way) against an oracle whose orientation is FIXED at [in, out] (`gates.ORACLE_SHARED_LAYOUT`, sources S1/S3/S4; it
never follows the runtime layout, round-3 review fix), and passes only if exactly the runtime layout matches.

### 3.3 MXFP4 on-device container (C)

- **Words**: `fp4_bf16` packing (gmm_fp4): one int32 holds 8 e2m1 codes = 4 "pieces" x 2 halves; the two 16-bit halves
  are K rows `2r` and `2r+1` (confirmed in interpret mode: `pltpu.bitcast` int32->bf16 gives rows 2r low, 2r+1 high
  [M, reviewer CPU]); piece q of a K tile of `tk` rows covers rows `q*tk/4 .. (q+1)*tk/4`. Codes are re-encoded
  ("slot": magnitude 0 <-> 1) so a half decodes to bf16 bits `sign | ((slot<<6) + ((S-1)<<7))`, zero masked
  carry-free (`_fp4_bf16_bits`, ~12 int ops per 2 weights, no float op touches the weights).
- **Scales**: UE8M0 bytes, 4 per int32 word (byte b = piece b), layout `[E, K/tk, tk/128, N]` (one word per
  (32-row group within a piece, column)). Int32 everywhere because v4 Mosaic handles 8-bit tiles slowly (u2 §2.2).
- **tk**: `tk_up = kernels.mxfp4_pack_tk` = 1024; `tk_down = min(tk, I_f)` = 1024 on (8,4), 512 on (4,8), 128 on (1,32)
  [U]. tk is baked at load (re-load, not re-code, to change it); the L1 tile sweep decides it before L3 (§9.2):
  ONE packing tk per mesh (tk_down = min(tk, I_f)) chosen by the weighted sum of up + down time over every m, then
  (tn, grid order) per key at that tk (`bench_mxfp4.select_tiles`, round-3 review fix: per-(shape, m) winners mixed
  tk values that no container can hold).
- **Sizes per chip** (real, (8,4)): up data `32*1024*1024*4` = 134.2 MB, down data `32*128*8192*4` = 134.2 MB, up scale
  `32*8*8*1024*4` = 8.39 MB, down scale `32*1*8*8192*4` = 8.39 MB -> **285.2 MB/MoE layer, 17.97 GB for 63 layers**
  (same bytes as the checkpoint share; no expansion).
- Each per-layer, per-matrix global array is 4.29 GB data + 0.27 GB scale across the slice (1.07e9 int32 elements for
  data, < 2^31) and 134 MB + 8.4 MB per chip; layers are not stacked (§6.4).

### 3.4 HBM budget per chip (real model, `(8,4)` mesh) — `Config.hbm_report()` must reproduce this table

| item | formula (per chip) | bytes |
|---|---|---|
| routed experts (data+scales) | 63 x 285.2 MB | 17.97 GB |
| attention wqkv + wo | 64 x (512*8192*2 + 8192*256*2) | 0.805 GB |
| router gate_kernel (replicated) | 63 x 8192*256*2 | 0.264 GB |
| shared expert up + down | 63 x 2 x 8192*256*2 | 0.528 GB |
| expert output norms (replicated) | 63 x 256*8192*4 | 0.528 GB |
| dense layer 0 | 2 x 1024*8192*2 | 0.034 GB |
| block norms + residual coefs + q/k norms + final norm (replicated) | 64 x 9 x 8192*4 + 64 x 2 x 128*4 + 8192*4 | 0.019 GB |
| embedding F32 (vocab/32) | 8192*8192*4 | 0.268 GB |
| lm_head BF16 (vocab/32) | 8192*8192*2 | 0.134 GB |
| **weights total** | | **20.55 GB** |
| RoPE table (cos+sin) | S_max x 64 x 2 x 4 B = S_max x 512 B | S=32768: 0.017 GB |
| local KV ring (48 layers) | 48 x B x 512 x 128 x 2 (k,v) x 2 B = B x 12.58 MB | B=16: 0.201 GB |
| global KV (16 layers) | 16 x B x S_max x 128 x 2 x 2 B = B x S_max x 8 KiB | B=16, S=32768: 4.295 GB |
| activations + program temps (reserve; memory_analysis of every program must stay below) | | 1.50 GB |
| load-time repack transient (before `init_state`; chunks of 4 experts) | | (<= 0.6 GB [E], load only; checked by `memory_analysis` of the repack program) |
| **total (default B=16, S_max=32768)** | | **26.56 GB** |
| **headroom vs 33.0e9 usable** | | **6.44 GB (>= 4 GB required)** |

KV capacity rule: `B*S_max*8192 + S_max*512 + B*12.58e6 <= 33.0e9 - 4.0e9 - 20.55e9 - 1.5e9 = 6.95e9`.
Validated presets: `(B=16, S_max=32768)` 4.51 GB (default); `(B=1, S_max=524288)` 4.58 GB; `(B=8, S_max=65536)`
4.43 GB; `(B=32, S_max=16384)` 4.71 GB; `(B=16, S_max=49152)` 6.67 GB; `(B=32, S_max=24576)` 6.86 GB. The full
1,048,576 context does not fit at B=1 (9.14 GB); a paged global cache shared by lanes is the v2 follow-up.

---------------------------------------------------------------------------------------------------------------------
## 4. Collective plan and latency budget

Latency model (replaces the v1 guesses; to be refined by L0b, §9.2):

| op | axis | 4 KiB | 64 KiB | 1 MiB | source |
|---|---|---|---|---|---|
| psum | CHIP (32) | 55.5 µs (M1b) / 63.0 (M1) | 79.5 (M1) | 83.7 (M1) | [M] |
| psum | FEATURE (4, intra-host) | 13.1 (M1b) / 38.6 (M1) | 18.8 (M1b) / 31.5 (M1) | 76.0 (M1) | [M] |
| psum | EXPERT (8) | 23.0 (M1b) / 45.0 (M1) | 37.9 (M1b) / 47.1 (M1) | 71.0 (M1) | [M] |
| all_gather | CHIP | 88.0 (M1) | 124.7 (M1) | 853 (M1) | [M] |

M1 = first run, prior GLM engine mapping (feature across hosts), cold; M1b = second run, chosen mapping, warm. M1 timed one jit
of 50 dependent collectives with a multiply per step (loop overhead included). Planning values: CHIP psum <= 1 MiB =
55-85 µs; FEATURE psum 13-39 µs; payloads > 1 MiB [U] (plan ~40 GB/s per chip [E]). Never all_gather large tensors
over CHIP in decode.

### 4.1 Decode (per MoE layer)

| # | op | axis | bytes/chip b=1 | b=16 | est. b=1 | est. b=16 |
|---|---|---|---|---|---|---|
| C1 | psum f32 attention out | CHIP | 32 KB | 512 KB | 55-80 µs | 80-85 µs |
| C2 | psum f32 route K-partials + shared | CHIP | 288 KB | 4.6 MB | 80-85 µs | 150-250 µs [U] |
| | **per MoE layer ("route_psum")** | | | | **~135-165 µs** | **~230-335 µs** |
| C2' | "scatter": RS f32 [8b, H] FEATURE + psum [8b] FEATURE + psum f32 [b, 2, H] CHIP | | | 4.2 MB + 512 B + 1 MB | | ~40-80 [U] + 13-39 + 84 |

Layer 0: C1 + one CHIP psum [b, H]. Per step: embedding CHIP psum [b, H] + sampler CHIP all_gather (~0.5 KB/row/chip
with 64 candidates). Per call: one health pmax. **Collectives per decode step ≈ 130 (63 x 2 + 4) ≈ 9-11 ms at b=1 [E
from M]** (v1 design: 4 per layer, ≈ 14 ms with M1 numbers).

Per-token budget [E] (labels: collectives from M; experts from the 1.9 µs per M weights fp4 decode rate [M, u2 §2.1 on
earlier-model shapes]; simulation of uniform top-8 routing over 8 expert rows: busiest row holds 2.56 experts on average at
b=1 (p95 4), 16.8 at b=16 — real routing may be correlated, L2 measures it):

| item | b=1 | b=16 |
|---|---|---|
| C1 + C2 | ~150 µs | ~230-335 µs |
| routed experts, busiest row (16.8M weights per expert per chip: up 8192x1024 + down 1024x8192) | ~81 µs + ~10 µs grid | ~536 µs |
| router, slot planning, MXFP8, relu², gathers, glue | ~25 µs | ~35 µs |
| weight-read-bound matmuls (qkv, wo, shared, router: ~25 MB/layer/chip) | ~30 µs | ~30 µs |
| attention (local XLA; global traced pair grid, real lengths) | ~6 µs | ~10-25 µs |
| norms, residual, other XLA glue | ~15 µs | ~20 µs |
| **per MoE layer** | **~310 µs** | **~0.9-1.0 ms** |
| **per token / step** (x63 + layer 0, embed, lm_head 134 MB, sampler, launch) | **~20-22 ms -> ~45-50 tok/s** | **~60 ms -> ~270 tok/s total (~17/lane)** |

Levers already in v1: K-split (2 collectives), lane buckets (b=1 program for single requests), traced attention grid,
no sort/gather in decode MoE, host pipelining. Next levers (perf ladder §9.3): P2 per-collective latency (target <= 25
µs would give ~10-12 ms/token at b=1 [U]); mesh (4,8)/(32,1) and static expert permutation for row load balance (b=1:
(1,32) busiest-chip work 16.8M weights, ~32 µs, deterministic [E]); fused single-call expert kernel (P3); faster fp4
decode tiles at b >= 8 (fp4_bf16 runs ~4.3x its HBM floor [M, u2 §2.1]).

### 4.2 Prefill (per chunk of Cp tokens, one lane; R = Cp*K_top, token-sharded residual)

| # | op | axis | bytes/chip at Cp=1024 |
|---|---|---|---|
| P1 | all_gather bf16 xa (tokens) | CHIP | 0.5 MB in, 16 MB out |
| P2 | psum_scatter f32 attention partials (tokens) | CHIP | 32 MB in, 1 MB out |
| P3 | all_gather bf16 xf (tokens) | CHIP | 0.5 MB in, 16 MB out |
| P4 | psum_scatter f32 route rows, per chunk of Rc = 2048 owned routes | FEATURE | 64 MB in, 16 MB out |
| P5 | psum f32 route sum-of-squares, per chunk | FEATURE | 8 KB |
| P6 | psum_scatter f32 [routed cols, shared] (tokens) | CHIP | 64 MB in, 2 MB out |

Typical `n_chunks` = 1 (mean owned routes per row = R/ME = 1024 at Cp=1024; Rc = 2x mean). Bandwidth of > 1 MiB
collectives is unmeasured [U]: at ~40 GB/s per chip [E] comms ≈ 3-4 ms/layer, experts ≈ 1.5-2 ms/layer (each chip
decodes all 32 local experts, ~537M weights, some twice when an expert spans 2 panels) -> **~2-3k tok/s [E]**. A
lane's prefill pauses decode for its duration (P7 interleaves).

### 4.3 Sharding decisions (summary)

- **Attention heads**: chip c computes q heads `[c*G, (c+1)*G)` (G=2) and k/v of kv head `c*G // 8` (= e on (8,4)).
  q/k/v for those heads are computed locally from the full `xa` (replicated in decode, all-gathered in prefill). The 4
  feature chips of a row compute identical k/v and each keeps its own copy (512 B/token/global layer/chip). Out-proj:
  chip holds the 256 `wo` columns of its heads, produces an f32 partial, C1 / P2.
- **KV caches**: local layers = per-lane ring of W=512 slots (slot = pos % W, positions implicit, never cleared);
  global layers = per-lane contiguous `[S_max, D]` (index = pos, read `[0, len)`). Both per chip, `P(CHIP)` on dim 0.
  Decode programs address lanes through `lanes [b]` (scalar-prefetched in kernels): no cache copy.
- **Shared expert**: 32-way on the intermediate dim: up columns / down rows block c; down partial joins C2 / P6;
  its output RMSNorm runs after the reduction on the full H (exact).
- **Routed experts**: EP over the expert axis, intermediate-dim split over feature (GEMM1 N-split, GEMM2 K-split),
  chip-local FFN chain, f32 K-partials reduced by C2 (decode) or P4 (prefill).
- **Dense layer 0**: 32-way on the intermediate dim (1024 per chip); one CHIP psum (decode) / psum_scatter (prefill).
- **Embedding / lm_head**: vocab-sharded 32-way (8192 rows/chip). Embedding = owner-masked gather + CHIP psum (decode)
  or psum_scatter (prefill). Head logits stay vocab-sharded into the sampler (never all-gather 262144 logits).
- **Router + top-k**: gate_kernel replicated (4 MB/layer/chip); logits, sigmoid, biased top-k and weights computed
  identically on every chip. Replicas must be bitwise identical (§6.2 health flag; L0b gate).
- **Per-expert output RMSNorm**: decode — on the replicated full-H `y` after C2 (exact); prefill — FEATURE
  sum-of-squares psum (P5) on the reduce-scattered rows.

---------------------------------------------------------------------------------------------------------------------
## 5. Kernel specs

General rules: every Pallas kernel has an XLA twin (selected by `KernelConfig`) with the same formula and rounding points;
MXFP4 twins are bitwise equal off-TPU, the flash-attention twins only within 2 bf16 ulp once a slot spans more than one
kv block (the kernel rounds bf16(exp(s - running max)) per block and its bits depend on bkv; review fix); production
tile configs are listed in `ergo_tpu/kernels/*/configs.py` and each must pass its bit-exact TPU gate (§9.2 L1) before
use; no tile dim of 256 (v4 Pallas "some 256-wide tiles wrong" bug, jax 0.11.x [M] u2 §1.2); VMEM estimate x 3 < 16
MiB; grid steps cost ~0.35 µs [M] so prefer few large steps; megacore = only an axis marked "parallel" splits over v4's
2 TensorCores [M u2 §2.1]: it must have an even extent >= 2 in every production config (L1 checks both TCs busy).

### 5.1 `mxfp4_group_matmul` (C) — one kernel for decode slots and prefill panels

Skeleton = prior GLM engine `fp8_routed_projection` (traced grid over compacted work, scalar prefetch, zero output aliased
in, mandatory empty-row write) + gmm_fp4 `_tile_dot` (fmt `fp4_bf16`, axis `k`) and gmm_fp4's measured grid order.

```
inputs : meta int32 [G_cap + 1] = [expert[0..G_cap), num_groups]   (PrefetchScalarGridSpec, num_scalar_prefetch=1)
         lhs  bf16 [G_cap, m, K] block (None, m, tk) index (g, 0, ki)   | shared_lhs: [m, K] block (m, tk) index (0, ki)
         data int32 [E_loc, K/8, N] block (None, tk/8, tn)          index (expert[g], ki, ni)
         scale int32 [E_loc, K/tk, tk/128, N] block (None, None, tk/128, tn) index (expert[g], ki, 0, ni)
         zeros out_dtype [G_cap, m, N] (aliased to output: input_output_aliases={zeros: 0})
grid   : mxfp4_grid="n_first" (default, gmm_fp4 order): (N/tn, max(num_groups, 1), K/tk),
         dimension_semantics ("parallel", "arbitrary", "arbitrary")
         mxfp4_grid="group_first" (alternative): (max(num_groups, 1), N/tn, K/tk), ("arbitrary", "parallel", "arbitrary")
scratch: acc f32 [m, tn]
body   : ki == 0 -> acc = 0
         g < num_groups -> for piece q in 0..3: w_q = bitcast(_fp4_bf16_bits(c, q, base(S)), bf16) [tk/4, tn];
                           acc += dot(lhs[:, q*tk/4:(q+1)*tk/4], w_q, f32)
         ki == last -> out[g] = acc.astype(out_dtype)   (ALWAYS, also for the forced group when num_groups == 0:
                           acc is 0 there; prior GLM engine "write_empty_slot" lesson)
name   : f"mxfp4_group_m{m}_k{K}_n{N}_tk{tk}_tn{tn}_g{G_cap}_{grid}"
```

- Decode: m = Tp = round_up(b, 8); groups = slots (distinct owned experts of the row), `G_cap = min(E_loc, b*K_top)`
  (b=1: 8, b=16: 32). Up: shared_lhs (the whole `xq [Tp, H]`, no pack); down: lhs = `act [S_cap, Tp, I_f]`,
  out f32. Work per chip = distinct owned experts x 16.8M weights; each expert's tiles are decoded exactly once per
  call (Tp rows ride along for free: the kernel is VPU-bound on fp4 decode).
- Prefill: m = pm = 32 (P1 sweeps 64/128), groups = panels, `G_cap = panel_capacity(Rc, pm, E_loc)` (Rc=2048: 95).
- Real shapes (8,4): up K=8192, N_loc=1024 (tk 1024, tn 512: 2 parallel N tiles, 8 k-steps); down K_loc=1024,
  N=8192 (tk 1024, tn 512: 16 parallel N tiles, 1 k-step). (4,8): up N_loc=512 gives a single N tile, so the up
  projection runs on one TensorCore unless tn=128 passes its gate (`allow_untested_tiles`); down K_loc=512 (tk_down
  512). The L2 layer benchmark includes this cost.
- VMEM estimate (decode, m 16, tk 1024, tn 512): data 256 KB x2 + scale 16 KB x2 + lhs 32 KB x2 + out f32 32 KB x2 +
  acc 32 KB + decode temporaries ~1.8 MB ≈ 2.5 MB -> x3 = 7.5 MB OK. Prefill pm 32 ≈ 2.6 MB. tk 2048 ≈ 4.8 MB -> 14.4
  MB: borderline, only behind its gate.
- Expected cost [E]: §4.1 (≈ 1.9 µs per M weights; b=1 busiest row ≈ 43M weights ≈ 81 µs per layer on (8,4)).
- Epilogue fusion (relu² + MXFP8 into the up kernel) and the single-call fused up->down kernel are P3; the kernel
  signature reserves `epilogue: Literal["none"] = "none"` so P3 is not an interface change.

`panels.py`: `plan_panels` generalizes prior GLM engine `build_expert_panels` from 32 to `pm` rows with route ownership: order
= stable argsort of `(~owned, local_expert)`, per-expert counts via `segment_sum`, panels per expert = `ceil(count/pm)`,
`expert[p]` by `searchsorted` on panel prefix ends, `restore[r] = panel_start[e]*pm + rank_within_expert`. `plan_slots`
uses no sort (one-hot compare + cumsum, §2.4). Gathers use `jnp.take(..., mode="clip")` + masks.

XLA fallback (`xla.py`): `lax.map` over groups: `w = dequant_jnp(take(data, expert[g]), ...)` (bf16 [K, N]) ->
`out_dtype(dot_f32(lhs[g], w))`, zero where `g >= num_groups`. Memory = one decoded expert slice (16 MB real).

### 5.2 Attention kernels (D)

- `attend_decode_global` (Pallas, flash-decoding) — **traced flattened grid over live (slot, kv-block) pairs**:
  XLA builds `pair_slot, pair_blk` int32 [P_max] (P_max = b * S_max/bkv, static; ordered by slot then block; padded
  with slot 0 / block 0) and `n_pairs = sum_i ceil(len_i / bkv)`; scalar prefetch `(lanes [b], lengths [b], pair_slot,
  pair_blk, n_pairs)`; grid `(max(n_pairs, 1),)` "arbitrary"; q block `(pair_slot[p], 0, 0)` of `[b, 8, D]` (G rows
  padded to 8); k/v block `(None, bkv, D)` of the lane's cache at `(lanes[pair_slot[p]], pair_blk[p], 0)`; out block
  `(pair_slot[p], 0, 0)` (consecutive pairs of a slot keep it resident); init m/l/acc at the slot's first block,
  finalize `bf16(acc / l)` at its last; key mask `blk*bkv + col < lengths`; `p >= n_pairs` (forced step) writes
  zeros. Zero buffer aliased into the output so slots with length 0 return zeros. bkv = 1024 (2048 behind its gate).
  Steps = Σ ceil(len/bkv) (b=16 at 4K context: 64 steps, ~22 µs) instead of `b * S_max/bkv`. VMEM ≈ k,v 2 x 256 KB
  x 2 + small ≈ 1.1 MB. Megacore: optional leading "parallel" axis of 2 splitting the pair list (gate, D's choice).
- `attend_prefill_global` (Pallas, flash): q rows = `Cp*G` (token-major, row i -> position start + i//G), grid
  `(Cp*G/bq, n_kv)` with `n_kv = ceil((start + Cp)/bkv)` traced (scalar prefetch), dims ("parallel", "arbitrary");
  causal mask on positions, online softmax as above; bq = 128, bkv = 512. VMEM ≈ q 32 KB + k,v 256 KB x2 + s/p
  [128, 512] f32 256 KB + acc 64 KB ≈ 1.2 MB.
- Local layers use XLA only (decode: `[b, G, W]` scores on the lanes' rings; prefill: §2.4 blocked context
  ring (W) + chunk (Cp) with explicit positions, scores `[G, Bq, W+Bq]` f32 per block = 2 MB at W=512).
- XLA fallbacks for the two global ops: masked einsum over the full `S_max` (correct at any length; memory
  `G*Cp*S_max*4` B in prefill: use `kernels.attn_prefill="xla"` only up to S_max = 32768 and Cp <= 1024).

### 5.3 Exact-gate design (C and D write them; F runs them on TPU)

- MXFP4: `lhs` = one-hot rows (row i selects K index k_i, values exactly 1.0) -> output must equal the dequantized
  weight rows **bit-exactly** (bf16 out) for every (m, tk, tn, K, N, grid order, shared_lhs) production config; plus
  random lhs vs XLA fallback max |Δ| <= 1 bf16 ulp of the f32 result and vs numpy f32 reference rel err < 1e-2.
  Real-bytes gate: layer 1 experts {0, 137, 200} through `repack_device` (both tk_up and K-split tk_down slices) +
  identity kernel == `dequant_np` of the checkpoint bytes.
- Attention: (a) "one-hot softmax" inputs (one key with score margin > 100, so P is exactly 0/1) -> output equals that
  v row bit-exactly; (b) random inputs vs the XLA twin max |Δ| <= 2 bf16 ulp; for every production (bkv, bq) and
  lengths {0, 1, bkv-1, bkv, bkv+1, S_max} mixed across slots, lanes permuted (`lanes` != arange).
- MXFP8: `mxfp8_impl="int"` vs `"cast"` vs `ml_dtypes`/torch formula on CPU over all bf16 bit patterns (65536 values in
  each block position). On TPU (flush-to-zero for f32/bf16 subnormals): compare against an FTZ'd reference (inputs and
  outputs with |x| < 2^-126 flushed), or exclude such inputs and blocks with sb <= 1.
- Rounding points: a jitted fused computation with `f32 -> bf16 -> f32` chains (`rnd` and plain converts) is bit-exact
  vs numpy on TPU and the compiled HLO keeps the converts / reduce-precision ops (§9.2 L1).
- Cache writes: 64-iteration `lax.while_loop` writing ring/global rows at permuted lanes inside `shard_map` with
  donation, read back == numpy model (re-test of the prior GLM engine v4 "dropped sublane rows" defect, u2 §4).

---------------------------------------------------------------------------------------------------------------------
## 6. Programs and the serving data path (F)

### 6.1 State and I/O (`ergo_tpu/runtime/state.py`)

```python
@dataclass class SamplerConsts:      # built once from the tokenizer (G provides the id lists)
    special_mask: Array   # bool [V]  P(CHIP) -> local [V/C]; True for spm CONTROL+UNKNOWN pieces except ctrl2
@dataclass class DecodeState:        # every leaf except kv is replicated P(); lane space B
    kv: KVCache
    pos: Array        # int32 [B]  position of last_token (next KV write)
    last_token: Array # int32 [B]
    live: Array       # bool  [B]
    generated: Array  # int32 [B]  tokens emitted so far (incl. the prefill-sampled one)
    max_new: Array    # int32 [B]
    temperature: Array# f32   [B]  0 => greedy
    top_p: Array      # f32   [B]
    seed: Array       # uint32 [B]
    thinking: Array   # bool  [B]
    think_len: Array  # int32 [B]  tokens since <ctrl1>
@dataclass class PrefillInput:       # all replicated scalars except tokens
    lane: int32[]; tokens: int32[Cp]; start: int32[]; n_valid: int32[]; finalize: bool[]
    max_new: int32[]; temperature: f32[]; top_p: f32[]; seed: uint32[]
    thinking_open: bool[]            # set by the ENGINE: prompt_ids[-1] == CTRL["ctrl1"] (never from the request)
@dataclass class PrefillOutput:  token: int32[]; finished: bool[]; finish_reason: int32[]; health: bool[]
@dataclass class DecodeInput:    n_steps: int32[]; cancel: bool[B]; lanes: int32[b]   # b distinct lane ids
@dataclass class DecodeOutput:   tokens: int32[B, N_max] (-1 = none); counts: int32[B]; finished: bool[B];
                                 finish_reason: int32[B]; health: bool[]
@dataclass class ScoreOutput:    target_logprob: f32[Cp]; argmax: int32[Cp]; argmax_logprob: f32[Cp]
# finish_reason codes: 0 none, 1 stop token, 2 length (max_new or max_seq), 3 cancelled
```

### 6.2 Programs (`build_programs(cfg, mesh, consts) -> Programs`)

All are `jax.jit(jax.shard_map(body, mesh=mesh, in_specs, out_specs, check_vma=False), donate_argnums=(state,))`,
AOT-compiled (`compile.py`: `lower(...).compile()`; `memory_analysis()` admission: argument + output + temp - alias <=
usable - headroom, else refuse; `hlo_checks` admission below), persistent compile cache
`JAX_COMPILATION_CACHE_DIR=/dev/shm/ergo/jax-cache`. **Startup compiles only** `init_state`, `decode[b]` for every
`b in decode_lane_buckets` (default 1 and 16) and `prefill[prefill_chunks[0]]`; other prefill sizes, `score[Cp]` and
`check_replicas` compile lazily on first use. Cold compile time is recorded per program (L3); P6 (`lax.scan` groups)
only if the startup set exceeds 10 min.

- `init_state() -> DecodeState` (zeros, caches allocated, all lanes dead). Called after `load_weights`.
- `prefill[Cp](w, state, PrefillInput) -> (state, PrefillOutput)`: `embed_prefill` -> `decoder_layers_prefill` -> if
  `finalize`: `gather_row(n_valid-1)` -> `final_logits` -> sample -> set the lane's fields (`pos = start + n_valid`,
  `last_token`, `live = not stop`, `generated = 1`, `thinking = thinking_open` then the sampler's update). Host splits
  a prompt into chunks of the compiled size(s), the last padded; `finalize` on the last.
- `decode[b](w, state, DecodeInput) -> (state, DecodeOutput)`: gather the b lanes' scalars from the state by `lanes`;
  `lax.while_loop` over `step < n_steps and any(live)`: `h = embed_decode(last_token)`;
  `decoder_layers_decode(..., lanes, pos, live)`; `final_logits`; `sample`; record token for live slots; `pos += live`;
  stop if token in `STOP_IDS` (reason 1), `generated >= max_new` or `pos >= S_max` (the next token's KV write would be
  out of range; reason 2); `cancel` lanes are killed before the first step (reason 3). Scatter the lanes' scalars back
  (distinct lanes: safe); outputs in state-lane space. N_max = `decode_steps_per_call` (static); `n_steps` traced.
  The engine picks the smallest bucket >= live lanes.
- **Health flag** (every prefill and decode call, after the loop; one collective): `v` = int32 vector of the call's
  emitted tokens and a bit-checksum (wrapping int32 sum of the bit patterns) of the final `h`; `health =
  all(pmax_CHIP([v, -v]) == [v, -v])` evaluated as `pmax(v) == pmin(v)` on all chips. `health == False` -> the engine
  fails the affected requests with `error`, logs, and refuses new work (fail closed). Fallback if L0b shows non-identical
  psum replicas: `psum` -> `psum_scatter` + `all_gather` (each element reduced once) behind a runtime switch.
- `score[Cp](w, state, PrefillInput + targets int32[Cp]) -> (state, ScoreOutput)`: prefill, all_gather `h_sh` over
  CHIP, full-vocab log-softmax (local logsumexp all-gathered over CHIP; target logit psum from its owner chip).
- `check_replicas(w, state) -> uint32[C]` debug: per-chip hash of a decode step's residual; all must be equal.

**HLO admission (`runtime/hlo_checks.py`, run on every compiled program; violation = refuse to run):**
- collectives per program match the table: decode MoE layer = 2 all-reduce over all 32 (route_psum) or the §4.1 C2'
  set; prefill per §4.2; plus embed / layer 0 / sampler / health; replica groups and byte counts logged;
- no `copy`/`transpose` whose operand is a weight parameter; no copy of a `[C, B, S, D]` / `[C, B, W, D]` cache buffer
  inside the while body; `memory_analysis().temp_size_in_bytes <= activation_reserve_bytes`;
- precision lint: no `dot_general`/`convolution` with an f32 operand at DEFAULT precision.

### 6.3 Sampler (`runtime/sampler.py`, inside shard_map)

```python
def sample(logits_local: Array[T, V/C] f32, consts_local, lane: LaneParams, key_pos: Array[T] int32) -> Array[T] int32
```
1. Strict thinking (vLLM `strict_thinking.py`): where `thinking`, mask `special_mask` ids to `-inf`; where
   `thinking & think_len == 0`, also mask ctrl2 (9). After sampling: `ctrl2 -> thinking = False`; `think_len += 1`.
   Lane starts with `thinking = (prompt_ids[-1] == ctrl1)` (vLLM: closed = last prompt id != start id). special ids =
   SentencePiece CONTROL + UNKNOWN pieces (G derives them from `tokenizer.model`).
2. Greedy lanes (`temperature == 0`): local max/argmax -> all_gather (value, id) over CHIP -> global max, ties -> lowest
   id (== argmax over the full vocab).
3. Sampling lanes: `z = logits / temperature`; local `top_k(z, k)` with `k = cfg.sample_candidates` (= min(64, V/C)) +
   local logsumexp -> all_gather over CHIP -> `C*k` candidates + exact global logsumexp; candidate probs
   `exp(z - lse)`; sort desc, keep the smallest prefix with cumulative >= top_p; sample by Gumbel-max over kept
   candidates with `key = fold_in(PRNGKey(seed), pos)` — identical on every chip. Greedy and sampling share one
   all_gather per step. **Exactness (round-3 review fix):** the candidates are the union of per-chip top-k lists, not
   the global top C*k (ids are frequency-ordered, so chip 0 can hold > k nucleus tokens). They contain every token
   with z > M = max over chips of the k-th value, so the candidate nucleus is exact iff its cutoff v_c > M. Otherwise
   (any sampling row with v_c <= M) all chips take an exact path under `lax.cond`: 16-ary search of the nucleus
   threshold over the full vocab on the order-preserving uint32 key of z (8 psums of [T, 15] masses), then local
   Gumbel-max over every kept id + one all_gather of (score, id). Fast path cost unchanged; exact path +8 small
   all-reduces + 1 all-gather [E: ~0.5 ms/step, untested on TPU]. top_p >= 1 keeps every finite id (vLLM semantics);
   ids tied exactly at the cutoff are all kept.

### 6.4 Layer loop structure

Python-unrolled loop over layers (prior GLM engine proven) with per-layer weight arrays and per-layer cache arrays: no
dynamic-slicing of stacked weights in front of Pallas calls (would copy), no >2^31-element buffers. Compile time is
handled by lazy compilation + the persistent cache. Alternative (one line): `lax.scan` over 15 identical 4-layer
groups with the expert kernels indexing a stacked array via scalar prefetch — perf-ladder item P6 if cold compile of
the startup set > 10 min.

### 6.5 Multi-host request delivery and results

Every host runs the same `worker.py` loop; all 8 processes must call the same programs with identical host inputs.

- **Control channel** (`runtime/distributed.py: ControlChannel`): the JAX coordination-service key-value store
  (`jax._src.distributed.global_state.client`: `key_value_set_bytes`, `blocking_key_value_get_bytes`,
  `key_value_delete`), keys `ergo/<run_id>/cmd/<seq>`. Rank 0 publishes command `seq` then executes it; ranks 1-7
  block on `get(seq)` (timeout 60 s, loop; heartbeat key `ergo/<run_id>/hb/<rank>` every 10 s; rank 0 deletes
  `seq-64`). Commands are JSON+zlib: `{"op": "prefill", "cp": 1024, "input": {...}}`, `{"op": "decode", "b": 16,
  "n_steps": 16, "lanes": [...], "cancel": [...]}`, `{"op": "score", ...}`, `{"op": "shutdown"}`. Host input arrays
  are made with `jax.make_array_from_callback(shape, NamedSharding(mesh, P()), ...)` from the command payload.
  "Rank 0" duties go to worker 0 by worker number (not `jax.process_index()`, M1).
- **Pipelining** (rank 0): JAX dispatch is asynchronous; rank 0 publishes and dispatches decode call k+1 **before**
  reading the outputs of call k (state is donated and stays on device; stopping is decided on device), so host-side
  stream/finish handling lags one call and the ~3-5 ms per-call host costs (KV-store gRPC, launch skew across hosts,
  D2H read) overlap device work [E]. A lane freed in call k is reused from call k+2.
- **Results**: program outputs are replicated; only rank 0 reads them (`np.asarray(out.addressable_shards[0].data)`),
  one small D2H per call (`DecodeOutput` ≈ B x N_max x 4 B). No per-token host votes (prior GLM engine's 2/token removed).
- **Engine** (`runtime/engine.py`, rank 0): FIFO queue -> free lane -> prefill chunks (one command each) -> lane live;
  then loops `decode[b](n_steps)` while any lane is live (b = smallest bucket >= live lanes, `lanes` = live lanes then
  free lanes), streaming `TokenEvent`s per lane; new requests are inserted between decode calls (prefill of one lane
  pauses the others; P7 interleaves). Followers run `ControlChannel.follow(executor)`.
- **HTTP**: rank 0 starts `serving.openai_server` (uvicorn thread, `127.0.0.1:8000`, bearer key file
  `/dev/shm/ergo/state/api-key`, mode 600) with the `EngineClient`; operators tunnel with `ssh -L`.
- **Observability** (BRIEF): `runtime/observe.py` JSON log lines per host, run receipt (config, commit, versions,
  xla_flags, timings, HBM report, compile times, HLO admission summary), per-phase timers, `/metrics` (Prometheus
  text) on the server, optional `--profile` xprof capture; artifacts under `/dev/shm/ergo/runs/<run_id>/`.

---------------------------------------------------------------------------------------------------------------------
## 7. Loader (E)

### 7.1 Sources

```python
class ByteSource(Protocol):
    def size(self, file: str) -> int: ...
    def read(self, file: str, offset: int, length: int) -> bytes: ...     # thread-safe
class LocalFileSource(ByteSource)      # os.pread on a directory (tests, /dev/shm copies)
class GcsSource(ByteSource)            # google-cloud-storage; bucket/prefix allowlist: only
                                       # gs://YOUR_BUCKET/models/Ergo-mxfp4/ ; never lists (names from the index)
                                       # blob.download_as_bytes(start=o, end=o+n-1, raw_download=True), 5 retries w/ backoff;
                                       # records object generation + crc32c metadata once; refuses if generation changes
class TensorSource(Protocol):          # used by the A oracle and tests
    def info(self, name: str) -> TensorInfo: ...
    def get(self, name: str, index: tuple[slice, ...] = ()) -> np.ndarray: ...   # leading-dim slices -> ranged reads
def open_tensor_source(spec: str) -> TensorSource   # "local:/dir" | "gs://YOUR_BUCKET/models/Ergo-mxfp4/"
```
`safetensors_index.py`: read `model.safetensors.index.json` + `config.json`; per shard read 8 bytes (header length N)
then N bytes JSON (two ranged reads) -> `TensorInfo(name, file, dtype in {U8, BF16, F32}, shape, data_offset (absolute),
nbytes)`; validate that every tensor in the index exists, sizes match dtype x shape, no overlaps; cache to
`/dev/shm/ergo/cache/headers-<index_sha>.json`.

### 7.2 Plan (`plan.py`)

```python
@dataclass class ChipBlock: target: str; chip: tuple[int, int]; device_id: int; parts: tuple[Segment, ...]
@dataclass class Segment:   file: str; offset: int; length: int; dst_offset: int   # bytes into the block buffer
@dataclass class HostPlan:  rank: int; blocks: tuple[ChipBlock, ...]; reads: tuple[Read, ...]; total_bytes: int
@dataclass class Read:      file: str; offset: int; length: int        # merged, <= 64 MiB each
def plan_host(cfg, infos: dict[str, TensorInfo], layout: Layout, mesh_devices_of_host) -> HostPlan
```
Rules: blocks come from `layout.py` (§3.2) for the host's 4 local devices only; segments are row runs of the source
tensor (contiguous rows -> 1 segment; column slices -> one segment per row); reads = union of segments per file,
merged when the gap <= 4 MiB, split at 64 MiB. With the BRIEF mesh the host's 4 chips are one feature group, so the
down-projection K-column slices (512-byte segments per row) of the 4 chips tile whole rows: the reads merge into
whole contiguous expert-row reads (no read amplification). Expected per-host volume (real): experts 71.9 GB +
non-expert ~20 GB ≈ 92 GB/host [E] -> ~77 s at 1.2 GB/s per host [M single host, u5 §7] if 8 hosts read in parallel
without bucket throttling [U].

### 7.3 Load pipeline (`load.py`)

```python
def load_weights(cfg: Config, mesh, source: ByteSource, *, verify: VerifyLevel = "standard",
                 shm_cache: Path | None = None, threads: int = 32, max_inflight_bytes: int = 8 << 30) -> ErgoWeights
def load_from_state_dict(cfg: Config, mesh, state: dict[str, np.ndarray]) -> ErgoWeights   # tests (same layout code)
```
Per layer (layer-major order, prefetch next layer while converting the current one): thread-pool ranged reads into
per-block numpy buffers -> host transform (§3.2) -> checks -> `jax.device_put(block, device)` per local device ->
`jax.make_array_from_single_device_arrays(global_shape, NamedSharding(mesh, spec), blocks)`. Experts: raw u8 blocks
go to device; a per-layer jitted `shard_map(repack_device)` (lax.map over chunks of 4 experts) produces the
PackedMxfp4 leaves; raw arrays deleted. The repack program is AOT-compiled once and admitted by `memory_analysis()`
(temp <= 1 GB). Loading happens **before** `init_state` (KV not yet allocated). Peak host RSS ≈ 2 layers of raw
blocks (~2.5 GB) + prefetch window. bf16 is read as u16 and viewed as `ml_dtypes.bfloat16` (no float conversion).
`rope_cos/sin` come from `numerics.rope_table(S_max, D, theta)`; residual coefficients from `numerics.residual_coefs`.

### 7.4 Verification (`verify.py`)

- Header: dtype/shape per tensor equals the expected table derived from `ModelConfig` (exact names, u6 B2).
- Finite: every BF16/F32 block `np.isfinite` (vectorized via u16/u32 exponent-bit test).
- MXFP4: scale bytes in [2, 252] (error), outside [90, 130] (warning; Ergo is 99..126 [M] u6 B1); **no check on nibble
  bytes** — 0x7F/0xFF are legal e2m1 pairs (prior GLM engine's U8 0x7F/0xFF rejection must not be copied).
- Checksums: crc32 of every ChipBlock (pre-transform bytes) -> `logs/load_manifest.rank<r>.json`; compared with a
  golden manifest when given (`--golden-manifest`), written as golden by the first run that passes L3.
- Post-load device check: per leaf, jitted sum of int32-bit-patterns per local shard vs the host-computed value
  (catches silently zeroed/misplaced device buffers, the glm "engine lottery" class).

### 7.5 Optional `/dev/shm` cache (`shm_cache.py`)

`/dev/shm/ergo/cache/<index_sha>/<plan_sha>/rank<r>/layer<x>.bin` + `.json` (segments, crc32): raw chip blocks exactly
as read. On load, a present and crc-valid file replaces GCS reads for that layer. Off by default; requires Linger
(u6 C2) or a live tmux session on the host; the launcher warns when Linger=no.

---------------------------------------------------------------------------------------------------------------------
## 8. Launcher (F)

- **Controller** runs on the operator machine (Windows, Git Bash) — `python -m ergo_tpu launch --run run.json`.
  Hosts: `--hosts ssh:your-tpu-w0,...,your-tpu-w7` (default; aliases proven, u6 A9) or
  `--hosts gcloud:YOUR_TPU_NAME:YOUR_ZONE` (`gcloud compute tpus tpu-vm ssh NAME --zone Z --worker=N --command ...`).
  Rank = worker number = alias index; verified on the host by hostname regex `-w-(\d+)$`. Fan-out via
  `ThreadPoolExecutor(8)`, `ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30`.
- **Stage**: `git archive --format=tar <commit>` (clean tree required unless `--allow-dirty` for dev) -> pipe over ssh
  stdin -> `/dev/shm/ergo/src/<sha12>/` (sha256 of the tar checked on host) -> `ln -sfn <sha12> /dev/shm/ergo/src/current`.
  The tokenizer is NOT in the archive (`fixtures/tokenizer/` is gitignored): `stage.stage_tokenizer` ships a
  deterministic tar of the tokenizer files to **rank 0 only** -> `/dev/shm/ergo/tokenizer/<digest12>/` (pinned in
  run.json; `current` link). Only rank 0 loads it; followers get the sampler special-id list from rank 0 through the
  KV store (`ControlChannel.share_special_ids`).
- **Preflight** (stdlib `remote/preflight.py`, JSON report per host; all 8 must agree): python 3.12 venv at
  `/dev/shm/ergo/venv`, `jax == jaxlib == 0.11.2`, libtpu version, `sudo -n fuser /dev/accel*` empty (refuse launch
  otherwise; never touch foreign processes; a failing `sudo -n fuser` is a problem too: fail closed), other-tenant TPU
  jobs paused (optional: the `ERGO_PAUSE_FILE` exists on the `ERGO_PAUSE_WORKERS` hosts), rank 0's `tokenizer.json` present, `/dev/shm` free >= configured
  need (shm cache: 94 GB estimate + 64 GB reserve), `loginctl show-user` Linger (warn), clock skew < 2 s (computed on
  the controller, ssh round trip excluded), coordinator port reachable from rank 0. Every host's report goes to
  `<run_dir>/preflight.rank<N>.json` and into the worker's run receipt. `start` re-checks fuser (fail closed) and
  `~/pause/STOP` right before `tmux new-session`.
- **Liveness**: every rank runs a heartbeat thread from right after `jax.distributed.initialize`; rank 0 waits for
  `ready/<rank>` of all ranks (startup barrier, abort-aware) before serving; the engine checks the abort key and
  follower heartbeats (idle loop + watchdog thread) and fails closed (`/health` ready=false, all requests errored,
  abort key written) when a dispatch + result read exceeds `dispatch_deadline_s`; followers wait with a finite
  timeout so the leader-staleness rule applies; `Engine.stop()` publishes `shutdown` only after the engine thread has
  exited (else it writes the abort key), and `ControlChannel.send` is serialized. Knobs: run.json `control`.
- **Env** (every rank): `JAX_PLATFORMS=tpu`, `TMPDIR=/dev/shm/ergo/tmp`, `JAX_COMPILATION_CACHE_DIR=/dev/shm/ergo/jax-cache`,
  `TPU_LOG_DIR=/dev/shm/ergo/tpu_logs`, `PYTHONPATH=/dev/shm/ergo/src/current`, `ERGO_RUN_ID`, `ERGO_PROCESS_ID=N`,
  `ERGO_COORDINATOR=YOUR_W0_INTERNAL_IP:8476`; `XLA_FLAGS` / `LIBTPU_INIT_ARGS` only from `RuntimeConfig.xla_flags` /
  `libtpu_init_args` (e.g. `--xla_allow_excess_precision=false` if the L1 rounding gate requires it), recorded in the
  receipt.
- **Start**: per host, inside a detached tmux session `ergo-<run_id>` (keeps a login session alive on w6/w7 where
  Linger=no): `/dev/shm/ergo/venv/bin/python -u -m ergo_tpu.runtime.worker --run /dev/shm/ergo/runs/<run_id>/run.json`
  with stdout/stderr to `/dev/shm/ergo/runs/<run_id>/rank<N>.log`; worker writes `rank<N>.pid.json` (pid, boot_id,
  start ticks). Worker: `jax.distributed.initialize(coordinator_address, num_processes=8, process_id=N)` (explicit;
  auto-detect failed, M1) -> assert 32 devices, 4 local, backend tpu -> `build_mesh` from coords -> `load_weights` ->
  AOT compile (startup set) -> `init_state` -> rank 0: engine + HTTP server; others: follow. Modes: `--mode serve` /
  `--mode gate:<name>` (bring-up scripts) / `--mode bench`.
- **Stop/status/logs**: `ergo stop` stops rank 0 FIRST (SIGTERM to its recorded PID; the worker's SIGTERM handler
  makes uvicorn shut down within `server.graceful_shutdown_s` = 10 s, then `engine.stop()` publishes `shutdown` to
  the followers; SIGKILL after 60 s), then the followers in parallel (each waits up to 30 s for its worker to exit on
  that shutdown, then SIGTERM, SIGKILL after 20 s). Only recorded PIDs are signalled (boot id + start ticks verified;
  never `pkill -f`). There is no admin HTTP endpoint (round-3 review: SIGTERM is the shutdown request). `ergo status`
  (pid alive, last log line, fuser); `ergo logs --rank N --tail 50` (never cat whole logs).
- **Worker env and artifacts (round-3 review)**: the tmux command starts the worker with `env -i` (HOME, PATH, USER,
  LOGNAME, LANG + `worker_env`), because a new tmux session inherits the tmux server's global environment (single-host
  TPU_* variables of other sessions); `distributed.initialize` also refuses every TPU_*BOUNDS / TPU_VISIBLE_* /
  TPU_WORKER_* / TPU_PROCESS_* / TPU_MESH_CONTROLLER_* / TPU_SKIP_MDS_QUERY / TPU_ACCELERATOR_TYPE variable on a
  multi-process launch. The command is a shell wrapper, not `exec`: after the worker exits for any reason (exit code,
  signal, JAX quick exit) it runs `worker --upload-only` (copies the run dir to `artifacts.upload`), and exits with
  the worker's code. SIGTERM / SIGHUP in the worker raise `WorkerTerminated` (abort key, final receipt).
- **Liveness authority (round-3 review)**: `jax.distributed.initialize(..., heartbeat_timeout_seconds=
  control.jax_heartbeat_timeout_s)` (default 600 s; jax's own default is 100 s). When a task stops heartbeating that
  long the JAX service terminates every surviving process (C++ quick exit, no Python teardown), so it must exceed
  2 x the largest ControlChannel threshold + 60 s (checked; defaults 120 s), otherwise rank 0's fail-closed path and
  the followers' `leader_dead` path never run.
- **Venv bootstrap** (`ergo bootstrap-venv`): build with uv's CPython 3.12.15 on w0, tar to
  `gs://YOUR_BUCKET/ergo/env/venv-<hash>.tar.zst`, restore on all hosts (u5 §8).

---------------------------------------------------------------------------------------------------------------------
## 9. Test plan, bring-up ladder, perf ladder

### 9.1 CPU tests (all groups; `JAX_PLATFORMS=cpu`, `XLA_FLAGS=--xla_force_host_platform_device_count=32`, interpret)

Fixtures (A): `TINY` config = H 512, L 8 (globals 3, 7; layer 0 dense), Hq/Hkv 64/8, D 32, W 16, E 32 top-4,
I 512, S_sh 1024, I_d 2048, V 512, real names/dtypes/layouts/MXFP4 packing, 9 shards = L + 1 (shard 1 = norm/output/embed,
shard x+2 = layer x), deterministic from a seed (`profile="stable"`: damped residual gates + wide router margins for end-to-end parity; the default random TINY is chaotic under bf16-level differences, A note 4). Runtime for tests (`ergo_tpu/synthetic/configs.py: TINY_RUNTIME`):
mesh (8,4) and (32,1), B 4, decode_lane_buckets (1, 4), S_max 128, prefill_chunks (32, 64) (both > W: exercises the
large-chunk local path), tk 512 (tk_down = 128 on (8,4), 512 on (32,1)), tn 128, prefill pm 32, attn_decode_block_kv
32, attn_prefill_block_kv 32, attn_block_q 32, sample candidates -> 16 (clamped), allow_untested_tiles True,
interpret True. (Small tiles are CPU-only; production tiles are §5.)

| group | tests (summary; full list in MODULES.md) |
|---|---|
| A | oracle `mode="sglang"` == SGLang `ergo_naive_reference` on TINY (bitwise, torch); `mode="engine"` taps follow §2.5 rounding points; mxfp helpers vs gmm_fp4 `dequant_reference`, ml_dtypes and the torch MXFP8 formula; quantizer reproduces the real scale rule; generated names == real index names for layers < L; stream oracle == full oracle; shared_expert_layout both ways |
| B | numerics vs torch (inv_freq bitwise, residual coefs, rope table); each layer op vs numpy/A (rms, gated residual, rope, qk-norm two roundings, router, mxfp8 exact); sharded prefill on 32 CPU devices vs A `engine`: TINY p90 \|Δlogprob\| < 0.01, max < 0.05, top-1 equal; vs A `sglang`: p90 < 0.1; decode (b=1 and b=4 programs, permuted lanes) == re-prefill; route_psum == scatter combine; mesh (8,4) == (32,1) within tolerance; lowered StableHLO lint: no f32-operand dot at DEFAULT |
| C | repack_np == repack_device bitwise (N-split and K-split slices, chunked); panels and slots properties (every owned route restored once, capacity bound, empty / all-one-expert / all-unowned cases, R=1); kernel identity exact for both grid orders and shared_lhs; kernel == XLA fallback; zero groups writes zeros |
| D | decode/prefill global kernels == XLA twin == numpy; one-hot exactness; traced pair grid with lengths {0, 1, bkv±1, S_max} and permuted lanes; ring semantics (pos < W, wrap, pad rows dropped, Cp > W writes last W rows, chunk then decode == full-sequence attention) |
| E | header parse on synthetic + on `notes/u6-scripts` real headers; union of all hosts' blocks reconstructs every tensor (incl. K-split down slices); merge rules; LocalFileSource and an in-memory fake GCS (thread safety, retries); load on 32 CPU devices == `load_from_state_dict`; verify catches bad scale / NaN / truncated file; 0x7F/0xFF accepted; shm cache round trip |
| F | mesh from synthetic v4 coords (feature group = one host, expert axis spans 8 hosts; (4,8), (32,1)); Config.validate + hbm_report == §3.4; sampler (greedy == full argmax, candidate top-p == full-vocab reference when mass reached, strict thinking from prompt, stop ids); decode loop == host-stepped loop; buckets: b=1 program on lane 3 == b=4 program; health flag; HLO checks on CPU-lowered programs (collective counts, no weight copies); control channel with a fake KV store; pipelined engine == unpipelined; launcher command strings (no ssh executed); import boundaries; TPU lowering smoke on CPU (`.trace(...).lower(lowering_platforms=("tpu",))`, marked slow) |
| G | tokenizer vs fixtures (encode/decode round trip, special ids == spm CONTROL+UNKNOWN); `render_chat` text == jinja2 render of `chat_template.jinja` for a message matrix; control strings in user text never become control ids; streaming parser; server with a FakeEngine (SSE, tools, reasoning_content, errors, auth); raw `/v1/completions` prompt not ending in ctrl1 is not in thinking mode |
| integration | TINY ckpt -> LocalFileSource -> load -> programs on 32 CPU devices -> greedy 8 tokens == A oracle greedy; 3 lanes batched == solo |

### 9.2 TPU bring-up ladder (each rung = one job; results JSON in `results/<date>-<rung>/`, labelled [M])

0. **L0 env + ICI — done** (M1/M1b, `docs/reference/TOPOLOGY-COLLECTIVES.md`): venv on 8 hosts, distributed init, mapping
   chosen. **L0b** (re-measure + correctness): xprof per-op collective times (more reps, several calls; no loop
   overhead) for psum / psum_scatter / all_gather over FEATURE, EXPERT, CHIP at 32 B .. 64 MB; **replica gate**: every
   psum / all_gather / psum_scatter+all_gather result bitwise identical on all participants for every axis and
   payload used (32 B .. 32 MB); mixed-dtype tuple psum lowering (one all-reduce?).
1a. **L1a AOT compile** (1 host, no weights, no data; FIRST pod rung after L0): `scripts/tpu/aot_compile_kernels.py`
   runs `jax.jit(fn).lower(...).compile()` on TPU for every production pallas_call (every MXFP4 `TILES` entry with
   both `zero_inactive` modes, shared-lhs decode variants, decode/prefill flash attention). The CPU lowering tests are
   Pallas -> Mosaic MLIR emission only (the Mosaic layout passes and compile run inside libtpu), so this rung is the
   first proof that the kernels compile.
1. **L1 kernel gates + tile sweep** (1 host, 1 chip; before any full load): §5.3 gates for every candidate config;
   **tile sweep** (tk 1024/2048 for up, tk_down per mesh incl. 512 for (4,8), tn 512/1024, both grid orders, decode m
   8/16, prefill pm 32/64/128), each config must keep both TensorCores busy (profile) — winner fixes `mxfp4_pack_tk` and
   `mxfp4_grid`; MXFP8 cast vs int (FTZ-aware); rounding-point gate (§5.3; if it fails set
   `xla_flags=("--xla_allow_excess_precision=false",)` or rely on `rnd` and record it); cache-write gate; attention
   traced-grid gates; kernel microbench (µs per call at real shapes, E_loc 32, b 1/16).
2. **L2 one real layer each kind** (full pod, partial load of layers 0, 1, 3): per sublayer outputs vs A stream oracle
   (`mode="engine"`, fp32 on dequantized MXFP4): attention/FFN branch rel err ~1e-2 (bf16 level), residual rel err
   < 1e-3; shared-expert orientation decided by running the engine's `shared_expert_layout` both ways against the
   fixed [in, out] oracle (u6 B3; ok only if exactly the runtime layout passes); **router statistics**:
   max-row load histogram from real router outputs (layers 1-3, real prompts) for meshes (8,4), (4,8), (32,1);
   benchmark one real MoE layer at decode b=1/16 and prefill Cp=1024 for (8,4), (4,8), (32,1) (and `scatter` vs
   `route_psum`), which sets `moe_decode_scatter_min_lanes` and the mesh default.
3. **L3 full prefill**: full load (time it), cold compile of the startup set (time it), 64- and 1024-token prompts:
   `score` program vs layer-streamed oracle: p90 |Δlogprob| < 0.1, top-1 agreement >= 95% with near-tie excuse
   (margin < 0.1); `check_replicas` equal; health flags true.
4. **L4 greedy decode**: 64 greedy tokens == oracle teacher-forced argmax (near-tie excused) with the oracle applying
   the same strict-thinking mask (or prompts not ending in ctrl1); decode == re-prefill logits; batched (b=16) == solo
   (b=1) greedy.
5. **L5 serving**: OpenAI chat with thinking + tool call parse, stop ids, cancel, 16 concurrent chats, needle at 32K.

### 9.3 Perf ladder (after L4; every number labelled)

- P0 xprof trace of one decode call (b=1, 16): per-layer breakdown (MoE kernels, attention, each collective, XLA
  glue, host gap between calls); tok/s and ms/step; prefill tok/s at 1024/8192 tokens.
- P2 per-collective latency (biggest lever at b=1: ~128 collectives/token): libtpu/XLA all-reduce algorithm options
  via `libtpu_init_args`; one-shot Pallas all-reduce with remote DMA for payloads <= 300 KB [U on v4]; async/overlap
  of C1 with independent work. Target <= 25 µs per collective.
- P3 kernel fusion: relu² + MXFP8 epilogue in the up kernel, then the single-call decode expert kernel
  (up -> relu² -> MXFP8 -> down per slot, K-split makes it chip-local).
- P4 mesh (4,8)/(32,1)/(1,32) as decided by L2 data + static expert permutation in the loader (experts often chosen
  together spread across rows; permute `gate_kernel` columns, `router_bias`, `expert_norm` and expert tensors
  consistently; note: changes the top-k tie order of exactly equal biased scores, verify on L3 prompts).
- P5 decode lane buckets beyond (1, 16) (e.g. 4, 8) if P0 shows payload-bound collectives in between.
- P6 lax.scan layer groups (compile time) only if needed; P7 prefill/decode interleave; P8 prefill Cp 2048/4096 and
  pm sweep; P9 `decode_steps_per_call` 8/16/32; P10 fp4 decode speed at b >= 8 (tile shapes, decode_cache variants).
- Out of v1 scope: DSpark speculative decoding (u3 §11, u4 §6), FP8 KV.

Expected first numbers [E]: decode b=1 ≈ 20-22 ms/token (~45-50 tok/s) as specified, ≈ 16 ms after P3/P4, ≈ 10-12 ms
if P2 reaches ~25 µs per collective [U]; b=16 ≈ 60 ms/step (~270 tok/s total); prefill ≈ 2-3k tok/s. prior GLM engine GLM-5.3
13.6 tok/s [M] is the floor to beat.

---------------------------------------------------------------------------------------------------------------------
## 10. Third-party code

Copied code keeps its header and gets a `THIRD_PARTY_NOTICES.md` entry (path in this repo, origin repo + commit,
license): prior GLM engine (Apache-2.0, same author; executor/launch, fp8 routed-projection skeleton, panels, mesh, sampler, serving
pieces), gmm_fp4 (Apache-2.0, Google LLC header; `tests/fixtures/third_party/gmm_fp4.py`; the author's kernel, written in a tpu-inference fork),
SGLang `ergo_naive_reference.py` (Apache-2.0, PR #54467 d87fc00d), vLLM strict thinking logic and MXFP8 scale formula
(Apache-2.0, PR #71117, re-implemented), tpu-inference attention ideas (Apache-2.0, reference only).

---------------------------------------------------------------------------------------------------------------------
## 11. Review log (v1 -> v2)

Performance critic (PC) and correctness critic (CC). "Accepted" items are applied in the sections cited.

| item | decision | where / one-line reason |
|---|---|---|
| PC1 K-split `down`, one combined psum | **Accepted** | §0, §2.3, §2.5, §3.2: 4 -> 2 collectives per decode MoE layer; also covers CC7's "decide K-split now". Prefill uses a FEATURE reduce-scatter in owned-route chunks (measure in L2). The "norm after psum" minimum fallback and CC7 `moe_combine="gather"` are superseded. |
| PC1 numbers (72-84 µs CHIP psum) | **Partly** | M1 first-run numbers used by both critics are cold and on the old mapping; M1b (chosen mapping, warm) gives 55 µs CHIP / 13-19 µs FEATURE. §4 now lists both. |
| PC2 mesh for load balance | **Accepted as gate** | (8,4) stays default until L2 router histograms + layer benchmarks (§9.2 L2); (4,8)/(32,1)/(1,32) supported by config; static expert permutation = P4. |
| PC3 per-collective latency | **Accepted** | L0b re-measure (xprof) + P2 lever. |
| PC4 / CC9 traced attention grid | **Accepted** | §5.2: flattened live (slot, kv-block) pair grid, bkv 1024; prefill kv bound traced. |
| PC5 decode MoE glue | **Accepted except one-call fusion** | §2.4/§5.1: whole `xq`, one-hot+cumsum slots, Tp = round_up(b,8), selection after the kernel. Single fused up->down call deferred to P3: needs phase-dependent index maps in one grid; ~1 launch/layer saving does not justify blocking L1; the API reserves `epilogue`. |
| PC6 decode programs per lane count | **Accepted** | `decode_lane_buckets=(1,16)`, `lanes` indirection, b=1 numbers only from the b=1 program. |
| PC7 HLO copy check | **Accepted** | §6.2 `hlo_checks`. |
| PC8 host pipelining | **Accepted** | §6.5. |
| PC9 prefill throughput | **Accepted** | Cp > W allowed (default 1024), token-sharded residual (old P5) and owned-route compaction (old P4) in v1. |
| PC10 compile time | **Accepted** | §6.2 startup set; prefill[128] dropped; P6 only if > 10 min. |
| PC11 fp4 speed at b >= 8 | **Accepted** | tile sweep moved into L1 (before tk is frozen); P10. |
| PC12 correct §4/§9.3 | **Accepted** | §4, §9.3 rewritten; §0 rule retired (R-K vs >= 9 collectives for layout S). |
| PC "not worth doing" list | **Agreed** | router 32-way split, 8-way head sharding, replicated embedding: not adopted. |
| CC1 f32 dot precision | **Accepted** | §2.5 rule + StableHLO lint (B test) + HLO admission (F). |
| CC2 replica identity | **Accepted** | L0b replica gate, per-call health flag, psum_scatter+all_gather fallback switch. |
| CC3 strict thinking from prompt | **Accepted** | `thinking_open` removed from `GenerationRequest`; engine derives it; L4 oracle applies the mask. |
| CC4 oracle modes | **Accepted** | A `mode="sglang"` / `"engine"`; tight B bar only vs `engine`; explicit f32 norms in A. |
| CC5 rounding points may be dropped | **Accepted** | `rnd()` = `reduce_precision` for f32->bf16->f32 chains + L1 gate; `xla_flags` allowed via run config. |
| CC6 MXFP8 scale spec | **Accepted, different bits form** | §2.5: `sb = clamp(expbits(a) - 8 + (mant(a) > 0x600000), 0, 254)` with `a = max(amax, 2^-126)`; equals torch on all finite bf16 magnitudes [M CPU]; the critic's `(amax*2^64)/448` form overflows f32 for amax >= 2^64. TPU gate FTZ-aware. |
| CC7 §4 model / combine options | **Accepted** | see PC1/PC12; `"scatter"` combine kept as the large-b alternative; L0-ICI marked done. |
| CC8 §5.1 cost arithmetic | **Accepted** | 16.8M weights per expert per chip; b=1 busiest row ≈ 81 µs. |
| CC10 kernel grid order | **Accepted** | default `mxfp4_grid="n_first"` (gmm_fp4 order); `group_first` only if L1 shows both TCs busy and it is faster. |
| CC11 TINY breaks interfaces | **Accepted** | candidates clamped to V/C; `(Cp*G) % attn_block_q` rule; TINY_RUNTIME updated. |
| CC12 import conflict / coef precision | **Accepted** | `ergo_tpu/numerics.py` (numpy only), f32 in S1/S4 op order. |
| CC13 shared-expert orientation switch | **Accepted** | `RuntimeConfig.shared_expert_layout`. |
| CC14 load transient | **Accepted** | chunked `repack_device`, memory admission of the repack program, load before `init_state`. |
| CC15 RoPE on host | **Accepted** | `numerics.rope_table` passed as weights; no TPU pow/sin/cos. |
| CC16 small fixes | **Accepted** | `owned` includes `live`; `from_hf` asserts; stop at `pos >= S_max`; §3.3 sizes. |
| BRIEF mesh mapping (found during revision) | **Fixed** | §3.1 used the prior GLM engine mapping (feature along z across hosts); now feature = intra-host per BRIEF/M1b. |
