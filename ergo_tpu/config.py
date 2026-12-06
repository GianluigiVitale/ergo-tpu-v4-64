"""Shared configuration for ergo-tpu (DESIGN §2.1; day-0 file, owned by group F).

Imports no JAX. Everyone imports this module; nobody edits it without F and the affected owners.
`Config.validate()` enforces DESIGN §3.1 and the HBM budget of §3.4; `Config.hbm_report()` reproduces the §3.4 table.
"""
from __future__ import annotations

import dataclasses
import json
import math
import warnings
from pathlib import Path
from typing import Any, Literal

EXPERT, FEATURE = "expert", "feature"
CHIP = (EXPERT, FEATURE)                      # PartitionSpec entry for "all chips, c = e*MF + f"
CTRL = {"pad": 0, "eos": 1, "bos": 2, "unk": 3, "mask": 4,
        "ctrl0": 7, "ctrl1": 8, "ctrl2": 9, "ctrl3": 10, "ctrl4": 11, "ctrl100": 248}
STOP_IDS = (1, 248)
CHIP_PSUM_IMPLS = ("flat", "hier", "hier_ob", "rd", "hier_rd")            # RuntimeConfig.chip_psum_impl values (model/layers.py psum_chip)


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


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

    def is_local(self, i: int) -> bool:
        return (i + 1) % self.global_attention_every_n_layers != 0

    def is_moe(self, i: int) -> bool:
        return self.num_experts > 0 and i >= self.num_dense_blocks

    def local_index(self, i: int) -> int:     # index into the local-layer cache tuple
        assert self.is_local(i)
        return i - (i + 1) // self.global_attention_every_n_layers

    def global_index(self, i: int) -> int:    # index into the global-layer cache tuple
        assert not self.is_local(i)
        return (i + 1) // self.global_attention_every_n_layers - 1

    @property
    def num_local(self) -> int:
        return sum(self.is_local(i) for i in range(self.num_hidden_layers))

    @property
    def num_global(self) -> int:
        return self.num_hidden_layers - self.num_local


Backend = Literal["pallas", "xla"]


@dataclasses.dataclass(frozen=True)
class KernelConfig:
    moe: Backend = "pallas"
    attn_decode: Backend = "pallas"           # global layers
    # local ring decode (KV1): "xla" = gather the lane's ring + masked softmax (production until measured);
    # "pallas" = flash_decode_global over the ring with lengths = min(pos + 1, W) (W == window: the filled slots are
    # a prefix and all inside the window; attention is order-invariant over keys, RoPE is baked into K at write)
    attn_decode_local: Backend = "xla"
    # audit 2026-12-03 #7 (XLA decode attention only): no per-layer jnp.take of the KV ring rows. b == batch_lanes
    # (the lane set is every lane, a permutation): attend on the ring in place in lane order, the tiny q / pos /
    # output rows are permuted instead; b == 1: a dynamic_slice of the one lane. Bitwise equal on CPU (rows are
    # independent). False = the production HLO (golden).
    kv_take_fast: bool = False
    # KV1 layout (notes/kv1-layout-handover.md; XLA local-ring decode only): the score product q.k^T is computed as
    # k.q^T with the ring K as the dot's LHS in its stored [b, W, D] form (non-contracting W, contracting minor D)
    # and the tiny f32 scores [b, W, G] transposed back to [b, G, W]; softmax and P.V are unchanged. Aims at the
    # XLA:TPU relayout ("transpose" of every [B, W, D] K ring per step, census kv_copy) that the production form
    # (K as the RHS with its contracting dim minor) needs. Bitwise equal on CPU. False = the production HLO (golden).
    local_ring_k_lhs: bool = False
    attn_prefill: Backend = "pallas"       # global layers; local prefill is always XLA
    mxfp4_pack_tk: int = 1024                 # K tile baked into the on-device layout (tk_up; tk_down = min(tk, I_f))
    mxfp4_grid: Literal["n_first", "group_first"] = "n_first"   # n_first = gmm_fp4 measured order (§5.1)
    moe_prefill_pm: int = 32                  # rows per expert panel in prefill (decode uses round_up(b, 8))
    moe_tn: int = 512                         # N tile (>= 512 in production: v4 256-wide tile bug)
    attn_decode_block_kv: int = 1024
    attn_prefill_block_kv: int = 512
    attn_block_q: int = 128                   # rows of (token, head) pairs per prefill q block
    allow_untested_tiles: bool = False        # permit tk/tn/bkv outside the production rules (CPU tests, (1,32))
    vmem_limit_bytes: int | None = None
    # DMA shape of the Pallas row gather (ergo_tpu/kernels/gather.py; used only with runtime.moe_row_gather):
    # "row" = one [1, D] DMA per output row (exact bytes; sublane-granular on the tiled HBM layout), "tile" = aligned
    # [8, D] tile DMAs + in-VMEM row pick (reads 8x; the fallback if Mosaic refuses the row DMA). Bitwise the same.
    row_gather_dma: Literal["row", "tile"] = "row"
    interpret: bool = False                   # True on CPU


_TUPLE_FIELDS = ("mesh_shape", "decode_lane_buckets", "prefill_chunks", "prefill_chunk_cost_ms", "xla_flags",
                 "libtpu_init_args", "compile_census_skip")


@dataclasses.dataclass(frozen=True)
class RuntimeConfig:
    mesh_shape: tuple[int, int] = (8, 4)      # (expert, feature); product must equal device count
    batch_lanes: int = 16                     # B: lanes in the decode state / KV cache
    decode_lane_buckets: tuple[int, ...] = (1, 16)   # compiled decode programs; max must equal batch_lanes
    max_seq: int = 32768                      # S_max per lane (global cache length)
    prefill_chunks: tuple[int, ...] = (1024,) # compiled prefill sizes (first compiled at startup, rest lazily)
    # track CP: the chunk planner (engine.plan_prompt_chunks) runs full chunks of the largest size, then covers the
    # tail with the cost-minimal set of sizes under this per-call model, ms = fixed + per_row * Cp (pm0 pod fit).
    # Serve compiles every prefill_chunks entry before READY; keep the production size first, e.g. (1024, 256).
    prefill_chunk_cost_ms: tuple[float, float] = (79.12, 0.4598)
    decode_steps_per_call: int = 16           # N_max of the on-device loop
    moe_decode_combine: Literal["route_psum", "scatter"] = "route_psum"
    moe_decode_scatter_min_lanes: int = 0     # > 0: decode programs with b >= this use "scatter" (set from P0 bench)
    moe_prefill_route_chunk: int | None = None    # owned routes per chunk; None -> round_up(2*Cp*K_top/ME, pm)
    # decode/prefill psum over all chips (PLAN PX1/P1): "flat" = one psum over (EXPERT, FEATURE) (production HLO);
    # "hier" = psum over FEATURE (intra-host ICI) then over EXPERT. Same math, f32 summation order differs.
    chip_psum_impl: Literal["flat", "hier", "hier_ob", "rd", "hier_rd"] = "flat"
    mxfp8_act: bool = True                    # MXFP8 qdq on routed-expert GEMM inputs
    mxfp8_impl: Literal["int", "cast"] = "int"
    # audit 2026-12-03 #5 (PLAN P3(c)): relu^2 + the MXFP8 qdq of the routed down-GEMM input run in the up-kernel
    # epilogue (epilogue "relu2_mxfp8"; "relu2" when mxfp8_act is off) instead of separate XLA ops after it. Bitwise
    # equal on CPU for both mxfp8_impl values (the kernel uses the exact int32 RNE either way: no fp8 type in Mosaic
    # v4). The up-GEMM input qdq (token rows, once per call) stays in XLA. DEFAULT ON since 2026-12-03: TPU A/B
    # epi-20261203-181142-r1 b1 22.30 -> 20.99, b16 56.61 -> 52.75 ms/step [M], variant_parity bitwise PASS on real weights.
    mxfp8_fused_epilogue: bool = True
    # track qdq-kernel (glue lever 2): the MXFP8 qdq of the routed up-GEMM input (token rows [Tp, H], once per MoE call;
    # XLA cost 1.01 / 2.71 ms per step at b1 / b16, diag2-20261203-222302) runs as one standalone Pallas kernel
    # (kernels/mxfp4/qdq.py, the epilogue's block-32 int32 math) instead of ~20 XLA ops. In effect only with mxfp8_act
    # and the Pallas MoE (kernels.moe == "pallas"); decode pads to Tp BEFORE the qdq (qdq(0) = +0: same values).
    # Bitwise on CPU for both mxfp8_impl values (finite inputs; inf blocks follow "int"; a NaN poisons its whole
    # 32-block in the kernel: the other 31 elements flush to +-0, the XLA path keeps them). Moves 1 lowered rounding
    # point per MoE layer into the kernel (ROUNDING_PINS key field 6). DEFAULT ON since 2026-12-04: glue-bundle GO
    # glue3np-20261204-015533 (the four bundle flags as one unit: b1 20.90 -> 18.93, b16 52.69 -> 48.23 ms/step [M],
    # variant_parity PASS; notes/bundle-cfg-handover.md). False = the old path (XLA qdq, key field 6 False).
    mxfp8_input_kernel: bool = True
    round_route_weights_bf16: bool = False
    # track row-gather (glue levers 3+4): decode route_psum MoE with the Pallas MoE kernel (kernels.moe == "pallas";
    # the XLA MoE path keeps the XLA gathers) does its two row gathers with the scalar-prefetch row-DMA kernel
    # (kernels/gather.py): the expert_norm take (XLA:TPU streams the whole 8 MB table per layer) and the route gather
    # yp[route_slot, row] masked by ownership, written straight into the [b, K+1, H] C2 psum payload together with the
    # shared partial (no XLA concat; payload shape / bytes unchanged). Pure copies: bitwise equal on CPU (interpret).
    # DEFAULT ON since 2026-12-04 (glue-bundle GO, see mxfp8_input_kernel). False = the old path (XLA gathers).
    moe_row_gather: bool = True
    # track expert-balance: path (repo-relative or absolute) to a static per-layer routed-expert placement JSON
    # (ergo_tpu/placement.py; scripts/perf/make_placement.py). None = the production identity layout (row e owns
    # experts [e*E_loc, (e+1)*E_loc)), byte-identical programs. Set: the loader stores expert slot_expert[s] at slot s
    # and the MoE ownership maps router ids to slots; router / weights / norms stay logical (decode route_psum bitwise
    # on CPU; prefill re-associates the per-chip route sum when experts change rows -> L3/L4 re-gate, DR#22).
    # A v2 file adds hot-expert replicas (track hot-expert-rep): X extra slots per row hold copies of hot experts
    # (same bytes, copy-checked at load; hbm_report "expert_replicas"), decode route_psum moves a replicated expert
    # to its least busy copy per step (bitwise on CPU); prefill uses the primary copy. Needs route_psum decode.
    expert_placement: str | None = None
    # DIAGNOSTIC ONLY (W4 follow-up): +-1 bf16 ulp on the layer-0 input (embedding rows), sign from a hash of
    # (value bits, column, seed); every gate result of such a run is sealed INVALID (gates.seal). None = production.
    embed_pert_seed: int | None = None
    shared_expert_layout: Literal["in_out", "out_in"] = "in_out"   # orientation of shared_{up,down}_proj (u6 B3)
    sample_candidates_per_chip: int = 64      # effective value = min(this, V/C)
    # track sampler-slots (lever 5, diag2 traces: the two [T, C*k] take_along_axis gathers after the candidate argsort
    # cost ~0.53 ms/step at b16): sort the candidates with ONE multi-operand stable lax.sort((-vals, vals, ids)) and
    # reuse its svals in the exact-path predicate. Same key / comparator / stability as the argsort -> bitwise equal
    # (tests/runtime/test_sampler_one_sort.py). DEFAULT ON since 2026-12-04 (glue-bundle GO, see mxfp8_input_kernel).
    # False = the old path (argsort + gathers; tests/spec/golden_production_hlo.json flags_off / exact_sampler pins).
    sampler_one_sort: bool = True
    # track sampler-slots (lever 6): the decode MoE slot metadata (plan_slots: ~5 tiny XLA fusions per MoE layer,
    # ~0.39 ms/step b1 in diag2) as ONE Pallas SMEM scalar kernel (kernels/mxfp4/slots_pallas.py; interpret mode with
    # kernels.interpret). Integer-only, bitwise equal (tests/kernels/mxfp4/test_slots_pallas.py). DEFAULT ON since
    # 2026-12-04 (glue-bundle GO, see mxfp8_input_kernel). False = the old path (the XLA plan_slots).
    plan_slots_kernel: bool = True
    # review fix: the kernel walks serial scalar loops over n = rows * K_top routes, and spec_decode block verify runs
    # moe_decode on b*(K+1) rows (n = 640 at b16, spec.k 4). Above this static route count moe_decode keeps the XLA
    # plan_slots (bitwise either way). 128 = the plain decode max (batch_lanes 16 x K_top 8).
    plan_slots_kernel_max_routes: int = 128
    # track glue2 (synthesis rank 1; PB compiler-xla-compile/012): interleaved RoPE without any array whose minor dim
    # is 2. The [T, D/2] cos / sin rows become [T, D] lane tables (row take + a constant lane take, C[t, l] =
    # cos[p_t, l // 2]); with xn = roll(x, -1): y = where(even, x*C - xn*S, roll(x*S + xn*C, +1)), the products, operand
    # order and fsub / fadd of the reshape-[.., D/2, 2] form, each product single-use (XLA:CPU FMA contraction) ->
    # bitwise (tests/model/test_rope_roll.py). Target attention (local layers) and the draft's interleaved variant.
    # DEFAULT ON since 2026-12-04: rope_roll-only GO rr1-20261204-074857 + rr2-20261204-080318 (all 5 pre-registered
    # clauses, notes/glue2-handover.md 'rope_roll-only pre-registration'; notes/r1-tpu-results.md). False = the old
    # path (reshape-[.., D/2, 2] form; tests/spec/golden_production_hlo.json rope_off pins). Speculative launches
    # get the default too (their pin, SPEC_BUNDLE_PIN below, is only the four bundle flags): rr3-20261204-091250
    # PASSED (rope_roll in the spec path on the pinned old-path base, all 16 spec cases bitwise; r1-tpu-results.md).
    rope_roll: bool = True
    # track glue2 (synthesis rank 2, step 0): the router's w0 = take_along_axis(s, top_k idx) as a one-hot
    # select-reduce on the bits, OR_e where(idx[..., None] == iota(E), bits(s), 0): one selected term, every other term
    # 0 -> bitwise for every value incl. +-0, denormals (a float add-reduce would flush them), inf, NaN payloads
    # (tests/model/test_router_onehot.py). lax.top_k and the _seq_sum order are unchanged. Off = production HLO.
    router_onehot: bool = False
    num_layers_override: int | None = None    # reduced-layer bring-up runs (loads layers < n)
    hbm_usable_bytes: int = 33_000_000_000
    hbm_headroom_bytes: int = 4_000_000_000
    activation_reserve_bytes: int = 1_500_000_000
    xla_flags: tuple[str, ...] = ()           # exported as XLA_FLAGS by the launcher (recorded in the receipt)
    libtpu_init_args: tuple[str, ...] = ()    # exported as LIBTPU_INIT_ARGS
    compile_census: bool = True               # CC0 census + KV copy check on every program compile (audit A7)
    # maintainer-only narrow hatch (review-prod MED 1): skip only the named census checks, keep the others; any of
    # "reducer_f32", "max_all_gather_bytes", "donated_args", "kv_copy", "collectives" (runtime/programs.CENSUS_CHECKS)
    compile_census_skip: tuple[str, ...] = ()
    allow_live_compile: bool = False          # serve: False -> a compile after READY fails the engine closed (B3)
    # SPEC-DECODE §0.4 / §5: extra slots of the local KV ring (W_ring = window + slack; cache/kv.py allocates them and
    # the local attention gathers the `window` slots in the no-slack order, so ordinary decode / prefill are bitwise
    # unchanged). One layout for spec and ordinary decode WITHIN a run; 0 (the default) keeps the spec-off programs
    # byte-identical to the pre-spec ones (no gather). spec.enabled requires slack >= spec.k (DR#27); the launcher
    # sets 128 (§7) when --spec-json enables spec and the runtime does not set it.
    local_ring_slack: int = 0
    # value health (audit 2026-12-03 #3, PB serving-api-engine/015): besides replica agreement, the prefill/decode
    # health flag needs the final hidden row of every live lane finite with max|h| <= health_max_abs_hidden and its
    # logits finite with max|logit| <= health_max_abs_logit (a NaN / garbage value identical on all chips used to pass)
    health_max_abs_hidden: float = 1e6
    health_max_abs_logit: float = 1e6
    # audit 2026-12-03 #8: compile the startup set (+ gate / serve keys) from abstract weight/state specs in a
    # background thread DURING the weight load; after the load the concrete trees are checked against the specs
    # (mismatch -> discard + compile as before). False = the old serial compile after the load.
    # OFF by default: the compile overlaps the load, the phase where host RAM ran away once (DONT-REPEAT #8); turn it
    # on only for an explicit TPU A/B that watches MemAvailable + load time (receipt aot_load.host_mem, aot_mem rows).
    aot_compile_during_load: bool = False
    aot_min_mem_available_gb: float = 120.0   # flag on: MemAvailable below this at start -> serial compile (alarm)
    aot_mem_floor_frac: float = 0.15          # flag on: MemAvailable < frac * MemTotal while it runs -> abort (fatal)
    aot_mem_sample_s: float = 2.0             # host-RAM watch period while the compile thread / the load runs
    # track serve-policy (1), synthesis rank 6(a): queue-aware decode call length. ((condition, n_steps, n_rounds), ...)
    # checked in order at every decode / spec_decode dispatch; the first matching condition sends a SHORT call of
    # n_steps decode steps (capped at decode_steps_per_call) or n_rounds spec rounds (capped at spec.rounds_per_call).
    # Conditions: "queued" (a request waits in the queue, or, with prefill_interleave, a prefill job is unfinished),
    # "free_lane" (fewer live lanes than batch_lanes, so a new request is admitted at the next call boundary). n_steps / n_rounds are runtime inputs of the same executables
    # (no recompile, programs unchanged) and the sampler keys on position, so tokens are bitwise identical across call
    # splits (tests/runtime/test_serve_policy.py) with spec off, or with one K and break_even=(). With several K
    # (spec.k_by_ctx) or an auto-off table (break_even) the policy acts per call, so the engine keeps spec calls, and
    # decode calls while a lane is in back-off, at full length (reason "spec_guard"). Switches between decode and spec
    # caused by the live-lane count still happen at call boundaries.
    # () = the fixed decode_steps_per_call / spec.rounds_per_call calls.
    call_len_table: tuple = ()
    # track serve-policy (4): host-only flight recorder, one JSON record per decode / spec_decode call (bucket, live
    # lanes, K, n_steps / n_rounds, positions, compile count, wall ms, queue depth) in a ring of this many records
    # (Engine.flight; 0 = none kept) and, when flight_recorder_path is set, appended as one line to that file. Outside
    # jit: the executables are unchanged (HLO identity test).
    flight_recorder_ring: int = 1024
    flight_recorder_path: str | None = None
    # track LC3+ (PLAN LC3, judge plan item 2): bounded, interleaved prefill admission. Host-only scheduler policy: the
    # prefill / decode / spec_decode executables and their inputs are unchanged (no new shape, no HLO change).
    # False (default, the pre-LC3 scheduler): every queued request that gets a free lane is prefilled to completion,
    # back to back, before the next decode call, so live lanes stall for the whole burst (conc16 r1: TTFT max 13.3 s
    # with ~0.5 s per 1024-token chunk). True: admission reserves a lane per queued request (it stays live=False on
    # device until its finalize chunk, so decode never writes its KV / DSpark context: write = live) and keeps a
    # resumable prefill job (chunk plan, next chunk); between two decode calls at most prefill_budget_chunks chunks
    # run, picked fewest-remaining-chunks first; while a request has waited >= prefill_aging_s since submit, every
    # other pick is the oldest such request, so no request starves. While NO lane is decoding there is no budget
    # (nothing stalls). Default OFF until the pre-registered pod A/B (notes/lc3-handover.md) says GO.
    prefill_interleave: bool = False
    # 1: a decoding lane waits at most one prefill chunk (~0.5 s at Cp 1024 on the pod) + one decode call between
    # tokens; 2+ trades that gap for faster admission of a long prompt under load. Total prefill work is unchanged.
    prefill_budget_chunks: int = 1
    prefill_aging_s: float = 5.0
    kernels: KernelConfig = KernelConfig()

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "RuntimeConfig":
        d = dict(d)
        kern = d.pop("kernels", None)
        for k in _TUPLE_FIELDS:
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        if d.get("call_len_table") is not None:      # JSON lists -> ((str, int, int), ...)
            d["call_len_table"] = tuple((str(c), int(n), int(r)) for c, n, r in d["call_len_table"])
        if isinstance(kern, KernelConfig):
            d["kernels"] = kern
        elif kern is not None:
            d["kernels"] = KernelConfig(**kern)
        return cls(**d)


SPEC_TAG_LIMIT = 1 << 30                     # SPEC-DECODE §6: spec keys fold TAG_SPEC + gen0, so S_max, gen < 2^30
SPEC_MAX_K = 7                               # §0.6: K = 8 needs R = 9 > 8 rows, the m=16 MXFP4 tile [U]
EMBED_CASTS = ("bf16", "f32")                # §8 G-S0 variant: draft input embedding = cast(target f32 row)
QUERY_ROWS = ("block", "k")                  # §8 G-S0 variant: block_size query rows (§3 A) or K rows (vLLM VS l.10-15)
MARKOV_MODES = ("exact", "candidates")       # §3 A exact distributed Markov loop; §9 S5 option (b)


@dataclasses.dataclass(frozen=True)
class DraftModelConfig:
    """Geometry of the DSpark draft `Amazon-FMR/Ergo-dspark` (its config.json; docs/reference/DSPARK-FACTS.md §3).

    Fields the config does not carry follow the vLLM defaults read in s1 (vLLM main `qwen3_dflash.py`):
    `is_neox_style` True (rotate-half RoPE, l.366), `causal_override` None = per-layer `layer_types[i] ==
    "sliding_attention"` (`_dflash_layer_causal`, l.88-100)."""
    hidden_size: int = 8192
    num_hidden_layers: int = 5
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 16384
    vocab_size: int = 262144
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1.0e6
    sliding_window: int = 32768
    markov_rank: int = 256
    block_size: int = 8
    mask_token_id: int = 4
    target_layer_ids: tuple[int, ...] = (1, 16, 31, 46, 61)
    num_target_layers: int = 64
    layer_types: tuple[str, ...] = ("sliding_attention",) * 5
    is_neox_style: bool = True
    causal_override: bool | None = None
    enable_confidence_head: bool = True
    confidence_head_with_markov: bool = True

    @classmethod
    def from_hf(cls, cfg: dict[str, Any] | str | Path) -> "DraftModelConfig":
        """Parse the draft config.json; fails closed on any feature the engine does not implement."""
        if not isinstance(cfg, dict):
            cfg = json.loads(Path(cfg).read_text(encoding="utf-8"))
        dfc = dict(cfg.get("dflash_config") or {})
        bad = []
        if cfg.get("architectures") != ["DSparkDraftModel"] or cfg.get("model_type") != "qwen3":
            bad.append(f"architectures/model_type {cfg.get('architectures')}/{cfg.get('model_type')}")
        if cfg.get("hidden_act", "silu") != "silu":
            bad.append(f"hidden_act {cfg.get('hidden_act')}")
        if cfg.get("attention_bias", False):
            bad.append("attention_bias")
        if dfc.get("projector_type", "dspark") != "dspark" or dfc.get("attention_mode", "gqa") != "gqa":
            bad.append(f"projector/attention_mode {dfc.get('projector_type')}/{dfc.get('attention_mode')}")
        if cfg.get("markov_head_type", dfc.get("markov_head_type", "vanilla")) != "vanilla":
            bad.append("markov_head_type")
        for k in ("use_swa", "attention_sink_bias", "attention_value_scale", "swa_window_size"):
            if dfc.get(k):
                bad.append(f"unsupported dflash_config.{k}")
        if float(cfg.get("logit_scale", 1.0)) != 1.0:
            bad.append("unsupported logit_scale != 1")
        rp = cfg.get("rope_parameters") or {}
        if rp.get("rope_type", "default") != "default":
            bad.append(f"rope_type {rp.get('rope_type')}")
        v = int(cfg["vocab_size"])
        if int(cfg.get("draft_vocab_size") or v) != v:
            bad.append("draft_vocab_size != vocab_size (d2t mapping not implemented)")
        if bad:
            raise ValueError("unsupported draft config: " + "; ".join(bad))
        causal = cfg.get("is_causal", dfc.get("causal"))
        n = int(cfg["num_hidden_layers"])
        return cls(
            hidden_size=int(cfg["hidden_size"]), num_hidden_layers=n,
            num_attention_heads=int(cfg["num_attention_heads"]), num_key_value_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg["head_dim"]), intermediate_size=int(cfg["intermediate_size"]), vocab_size=v,
            rms_norm_eps=float(cfg["rms_norm_eps"]), rope_theta=float(rp.get("rope_theta", cfg.get("rope_theta"))),
            sliding_window=int(cfg.get("sliding_window") or 0), markov_rank=int(cfg.get("markov_rank",
                                                                                         dfc.get("markov_rank"))),
            block_size=int(cfg["block_size"]), mask_token_id=int(dfc.get("mask_token_id", cfg.get("mask_token_id"))),
            target_layer_ids=tuple(int(x) for x in dfc["target_layer_ids"]),
            num_target_layers=int(cfg["num_target_layers"]),
            layer_types=tuple(cfg.get("layer_types") or ("full_attention",) * n),
            is_neox_style=bool(cfg.get("is_neox_style", True)),
            causal_override=None if causal is None else bool(causal),
            enable_confidence_head=bool(cfg.get("enable_confidence_head", dfc.get("enable_confidence_head", False))),
            confidence_head_with_markov=bool(cfg.get("confidence_head_with_markov",
                                                     dfc.get("confidence_head_with_markov", False))))

    def layer_causal(self, i: int) -> bool:
        """vLLM `_dflash_layer_causal`: explicit override, else causal iff the layer is sliding (s1 §5.7)."""
        if self.causal_override is not None:
            return self.causal_override
        return self.layer_types[i] == "sliding_attention"

    def layer_window(self, i: int) -> int | None:
        """Sliding window of layer i (keys with q_pos - k_pos < window), None = full attention."""
        return self.sliding_window if self.layer_types[i] == "sliding_attention" and self.sliding_window else None


@dataclasses.dataclass(frozen=True)
class SpecConfig:
    """SPEC-DECODE §7. Defaults = the design; `block_causal` / `embed_cast` / `query_rows` are the §8 G-S0 variants
    (`block_causal=True` = what vLLM and SGLang run for Ergo-dspark, s1 §5.7; the paper says bidirectional)."""
    enabled: bool = False
    k: int = 4
    block_size: int = 8
    target_layer_ids: tuple[int, ...] = (1, 16, 31, 46, 61)
    mask_token_id: int = 4
    block_causal: bool = True
    embed_cast: Literal["bf16", "f32"] = "bf16"
    query_rows: Literal["block", "k"] = "block"
    lane_buckets: tuple[int, ...] = (1,)
    max_lanes: int = 1
    rounds_per_call: int = 8
    backoff_calls: int = 8
    markov_mode: Literal["exact", "candidates"] = "exact"
    draft_ring_slack: int = 128               # §5: draft ring = window + slack when S_max > window
    # §4 runtime auto-off: ((ctx_max, L_break_even), ...) by context bucket (the S5-measured table); a lane whose EMA
    # of L = accepted drafts + 1 per round falls below the break-even of its context runs ordinary decode for
    # `backoff_calls` calls, then probes spec again. () = never auto-off (S2: no measured table yet).
    break_even: tuple = ()
    # Per spec lane bucket auto-off (multilane-spec review fix): ((b, ((ctx_max, L), ...)), ...) for b > min
    # (lane_buckets). A spec call in bucket b backs a lane off against its own table: `break_even` was measured at b1
    # against decode[1] and is not the break-even of spec_decode[b] against decode[b]. With `break_even` set, every
    # spec lane bucket above the minimum needs an entry (validate). () = the b1 table for every call (pre-fix).
    break_even_by_lanes: tuple = ()
    ema_alpha: float = 0.25
    # Per-context K (track spec-k-ctx, SPEC-DECODE §4 "K by context"): ((ctx_max, K), ...) with increasing ctx_max;
    # a spec call runs the spec_decode program of K = k_at(ctx), ctx = the largest position of the call's live lanes
    # at dispatch (past the last ctx_max: the last K). Every K of the table is a startup program (AOT, DR#15; HBM SUM
    # DR#6) and `k` must be one of them (the launch K: spec_decode[b], gates, the collective-table override). () = one
    # K (`k`) everywhere: the programs are then exactly the single-K ones (tests/spec/test_spec_k_ctx.py).
    k_by_ctx: tuple = ()
    # Multi-lane spec (track multilane-spec, SPEC-DECODE §4 "Several live lanes"): ((b, K_max), ...) per spec lane
    # bucket b > min(lane_buckets): a spec call in bucket b runs K = min(k_at(ctx), K_max) (ctx = the largest live
    # context, so the longest lane still picks the K row first), keeping the verify block b*(K+1) inside one MXFP4 row
    # tile (2 lanes x K3 = 8 rows). A bucket without an entry is uncapped. Only the reachable (K, b) pairs are startup
    # programs (served_pairs; AOT DR#15, HBM SUM DR#6). () = today's K choice: programs, startup set and engine
    # commands are exactly the pre-track ones (tests/spec/test_spec_multilane.py).
    k_by_lanes: tuple = ()
    # §3 collective table override (S3, S2 open issue 2): ((program, ((kind, count), ...)), ...) replacing the counts
    # of `programs.spec_collective_table` for that program ("decode_spec" | "spec_round"); JSON form
    # {"spec_round": {"all-reduce": n, "all-gather": m}}. Measured counts come from the receipt
    # (scripts/spec_census_table.py); recorded in the receipt, and SPEC-DECODE §3 must be updated to match.
    collective_table: tuple = ()
    # S4 (SPEC-DECODE §6): False = today's greedy-only spec (sampling lanes run the ordinary decode, the spec program
    # is the S2/S3 greedy one). True = spec_decode also serves lanes with temperature > 0 by block verification
    # (Gumbel-max Markov drafts, the sampler's own target law incl. top_p + strict-thinking masks); greedy lanes keep
    # the greedy accept in the same program.
    sampling: bool = False

    def to_json(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["collective_table"] = {p: dict(c) for p, c in self.collective_table}
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any] | None) -> "SpecConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown spec keys {sorted(unknown)}")
        for k in ("target_layer_ids", "lane_buckets"):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        if d.get("break_even") is not None:
            d["break_even"] = tuple((int(c), float(x)) for c, x in d["break_even"])
        if d.get("break_even_by_lanes") is not None:
            d["break_even_by_lanes"] = tuple((int(b), tuple((int(c), float(x)) for c, x in t))
                                             for b, t in d["break_even_by_lanes"])
        if d.get("k_by_ctx") is not None:
            d["k_by_ctx"] = tuple((int(c), int(k)) for c, k in d["k_by_ctx"])
        if d.get("k_by_lanes") is not None:
            d["k_by_lanes"] = tuple((int(b), int(k)) for b, k in d["k_by_lanes"])
        if d.get("collective_table") is not None:
            ct = d["collective_table"]
            items = ct.items() if isinstance(ct, dict) else ct
            out = []
            for prog, counts in items:
                if str(prog) not in ("decode_spec", "spec_round"):
                    raise ValueError(f"spec.collective_table program {prog!r} not in ('decode_spec', 'spec_round')")
                cs = counts.items() if isinstance(counts, dict) else counts
                out.append((str(prog), tuple(sorted((str(k), int(n)) for k, n in cs))))
            d["collective_table"] = tuple(sorted(out))
        return cls(**d)

    def break_even_at(self, ctx: int, b: int | None = None) -> float:
        """Break-even L for a lane at context `ctx` of a spec call in lane bucket `b` (0.0 = no auto-off there):
        the bucket's break_even_by_lanes table if it has one, else `break_even` (the b1 table)."""
        table = self.break_even
        for bb, t in self.break_even_by_lanes:
            if b is not None and int(bb) == int(b):
                table = t
        for c, x in table:
            if ctx <= c:
                return float(x)
        return float(table[-1][1]) if table else 0.0

    def k_at(self, ctx: int) -> int:
        """K of the spec program for a call whose largest live-lane context is `ctx` (k_by_ctx; () -> k)."""
        for c, k in self.k_by_ctx:
            if ctx <= c:
                return int(k)
        return int(self.k_by_ctx[-1][1]) if self.k_by_ctx else int(self.k)

    def all_ks(self) -> tuple[int, ...]:
        """Every K the context table can pick: (k,) or the distinct K of k_by_ctx, ascending (before the lane cap)."""
        return tuple(sorted({int(self.k), *(int(k) for _, k in self.k_by_ctx)}))

    def k_cap(self, b: int) -> int | None:
        """K_max of spec lane bucket b (k_by_lanes; None = uncapped)."""
        for bb, k in self.k_by_lanes:
            if int(bb) == int(b):
                return int(k)
        return None

    def k_call(self, b: int, ctx: int) -> int:
        """K of a spec call in lane bucket b whose largest live-lane context is ctx: k_at(ctx) capped by k_cap(b)."""
        k = self.k_at(ctx)
        cap = self.k_cap(b)
        return k if cap is None else min(k, cap)

    def served_pairs(self) -> tuple[tuple[int, int], ...]:
        """Every (K, b) a spec call can run: min(K, k_cap(b)) for K in all_ks(), b in lane_buckets. Without
        k_by_lanes = all_ks() x lane_buckets (the pre-track startup set)."""
        out = set()
        for b in self.lane_buckets:
            cap = self.k_cap(b)
            out |= {(k if cap is None else min(k, cap), int(b)) for k in self.all_ks()}
        return tuple(sorted(out))

    def served_ks(self) -> tuple[int, ...]:
        """Every K with a resident spec program (served_pairs; == all_ks() without k_by_lanes)."""
        return tuple(sorted({k for k, _ in self.served_pairs()}))


# Named run.json `runtime` override sets (`ergo launch --preset NAME`). A preset never changes the RuntimeConfig
# defaults: the gate / correctness launches keep their startup set (DR#6 HBM sum, DR#15 AOT set) unless the preset's
# mode list allows them.
#   serve-buckets (audit 2026-12-03 #1): decode buckets (1, 5, 8, 16) instead of (1, 16): 2-5 live lanes run
#     decode[5] (33.7 ms/step [M]) instead of decode[16] (56.5 ms [M]); 6-8 lanes decode[8] (~39 ms [E]). b8, not b9
#     (R9 = 2.22x b1 [M]). Cost: 2 more resident decode programs (HBM sum admitted at startup, fail closed) and
#     +70-190 s cold compile [E]. Validate with configs/ladder_buckets.json (decode_bench b8 + bucket_parity).
#   serve-short-calls (track serve-policy, synthesis rank 6(a)): queue-aware call length, 4 decode steps / 2 spec
#     rounds per call while a request is queued or a lane is free (TTFT under load ~1.2 s -> ~0.1-0.3 s at b16 [E]),
#     else the full 16 / 8. Same executables (runtime inputs), no extra HBM; costs the per-call host overhead.
#   serve-spec-2lane (track multilane-spec, synthesis rank 5): serve-buckets + a decode b2 bucket, (1, 2, 5, 8, 16),
#     for the 2-live-lane periods: with `--spec-json @configs/spec_2lane.json` (spec.lane_buckets (1, 2), max_lanes
#     2, k_by_lanes ((2, 3),): 2 greedy lanes run spec_decode[2] at K3 = 8 verify rows) the 2-lane fallback (a
#     sampling lane, back-off) is decode[2] instead of decode[5]. Cost: one more resident decode program + the
#     spec_decode b2 K3 program (HBM SUM admitted at startup, fail closed). Validate with
#     configs/ladder_spec_2lane.json (GO rule: notes/multilane-spec-handover.md).
RUNTIME_PRESETS: dict[str, dict[str, Any]] = {
    "serve-buckets": {"decode_lane_buckets": (1, 5, 8, 16)},
    "serve-short-calls": {"call_len_table": (("queued", 4, 2), ("free_lane", 4, 2))},
    "serve-spec-2lane": {"decode_lane_buckets": (1, 2, 5, 8, 16)},
}
PRESET_MODES: dict[str, tuple[str, ...]] = {
    "serve-buckets": ("serve", "bench"),     # never gate:*: the correctness startup set stays (1, 16) (DR#6)
    "serve-short-calls": ("serve", "bench"),
    "serve-spec-2lane": ("serve", "bench"),
}
CALL_LEN_CONDITIONS = ("queued", "free_lane")

# Spec-path pin of the glue bundle (pre-registered GO rule, notes/spec-path-parity-handover.md clause (a)): the
# spec-path parity run svp-20261204-061009 (+ svps-20261204-071602) FAILED (b16 plain decode under the rs1 placement
# not bitwise vs the old path; notes/r1-tpu-results.md) -> "spec launches pin the four flags false until fixed".
# A run whose `spec.enabled` is true gets each of these runtime keys set to the value here unless run.json `runtime`
# names it explicitly (explicit values win, e.g. a re-run of the spec variant_parity gate with the flags true).
# Applied by launch.make_run (visible in run.json) and again by the worker's config merge (worker.runtime_config /
# build_config), like the spec local_ring_slack default. Spec-off launches keep the RuntimeConfig defaults (bundle ON).
# rope_roll is NOT pinned: a spec launch gets its default (ON). The former SPEC_ROPE_ROLL_PIN ({rope_roll: False},
# pre-registered "until rr3 (spec path, old-path base) passes") was removed after rr3-20261204-091250 PASSED.
# LIFTED (2026-12-04, pre-registered rule notes/mxfp8-rs1-handover.md): hop-20261204-110505 merged CPU-oracle
# decode_parity PASS (rs1 + bundle + rope_roll certified at b 1 / 16) AND the fresh spec-only variant parity (bundle
# vs the pinned old path) PASSED greedy (svo-20261204-123107) and sampled (svos-20261204-124803): every K4/K5 x lane
# bucket case bitwise incl. verify logits, A-vs-A equal, control differs. The pin was the four flags false
# (tests/spec/hlo_golden.py GLUE_OFF, programs `spec_pin_sha256`); it is now empty, so a spec launch gets the
# RuntimeConfig defaults (bundle ON, rope_roll ON) = the production programs (`sha256`). The merge machinery stays
# (an empty pin is a no-op) for any future spec-only pin.
SPEC_BUNDLE_PIN: dict[str, bool] = {}


def apply_spec_bundle_pin(runtime: dict[str, Any] | None, spec: dict[str, Any] | None) -> dict[str, Any]:
    """`runtime` (run.json overrides) with SPEC_BUNDLE_PIN filled in when `spec` is enabled (a copy; explicit keys of
    `runtime` are kept as given). Spec off -> an unchanged copy."""
    out = dict(runtime or {})
    if (spec or {}).get("enabled"):
        for k, v in SPEC_BUNDLE_PIN.items():
            out.setdefault(k, v)
    return out


def _deep_tuple(x):
    return tuple(_deep_tuple(y) for y in x) if isinstance(x, (list, tuple)) else x


def apply_runtime_preset(runtime: dict[str, Any] | None, preset: str | None, mode: str) -> dict[str, Any]:
    """`runtime` (run.json overrides) merged with preset `preset` for launch mode `mode` (None -> a copy). Raises
    ValueError on an unknown preset, a mode the preset is not for, or an explicit override that contradicts it."""
    out = dict(runtime or {})
    if preset is None:
        return out
    if preset not in RUNTIME_PRESETS:
        raise ValueError(f"unknown runtime preset {preset!r}; known: {sorted(RUNTIME_PRESETS)}")
    modes = PRESET_MODES[preset]
    if mode not in modes:
        raise ValueError(f"preset {preset!r} is for modes {list(modes)}, not {mode!r} (gate launches keep the "
                         "correctness startup set, DR#6)")
    for k, v in RUNTIME_PRESETS[preset].items():
        if k in out and out[k] is not None:
            have, want = _deep_tuple(out[k]), _deep_tuple(v)
            if have != want:
                raise ValueError(f"runtime override {k}={out[k]!r} contradicts preset {preset!r} ({k}={v!r})")
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


@dataclasses.dataclass(frozen=True)
class Config:
    model: ModelConfig
    runtime: RuntimeConfig
    spec: SpecConfig = SpecConfig()
    draft: DraftModelConfig | None = None

    # ---- derived geometry (all asserted in validate())
    @property
    def me(self) -> int:
        return self.runtime.mesh_shape[0]

    @property
    def mf(self) -> int:
        return self.runtime.mesh_shape[1]

    @property
    def chips(self) -> int:
        return self.me * self.mf

    @property
    def num_layers(self) -> int:
        return self.runtime.num_layers_override or self.model.num_hidden_layers

    @property
    def q_per_chip(self) -> int:
        return self.model.num_attention_heads // self.chips

    @property
    def experts_per_row(self) -> int:
        return self.model.num_experts // self.me

    @property
    def inter_per_chip(self) -> int:          # I_f
        return self.model.moe_intermediate_size // self.mf

    @property
    def tk_up(self) -> int:
        return self.runtime.kernels.mxfp4_pack_tk

    @property
    def tk_down(self) -> int:
        return min(self.runtime.kernels.mxfp4_pack_tk, self.inter_per_chip)

    @property
    def sample_candidates(self) -> int:
        return min(self.runtime.sample_candidates_per_chip, self.model.vocab_size // self.chips)

    def route_chunk(self, cp: int) -> int:
        """Owned routes per prefill MoE chunk (DESIGN §2.5): explicit value or round_up(2*Cp*K_top/ME, pm)."""
        r = cp * self.model.num_experts_per_tok
        if self.runtime.moe_prefill_route_chunk is not None:
            return min(self.runtime.moe_prefill_route_chunk, r)
        pm = self.runtime.kernels.moe_prefill_pm
        return min(_round_up(-(-2 * r // self.me), pm), _round_up(r, pm))

    def decode_combine(self, b: int) -> str:
        m = self.runtime.moe_decode_scatter_min_lanes
        return "scatter" if 0 < m <= b else self.runtime.moe_decode_combine

    def kv_head_of_chip(self, c: int) -> int:
        return (c * self.q_per_chip) // (self.model.num_attention_heads // self.model.num_key_value_heads)

    # ---- draft (SPEC-DECODE §1: 32-way sharded, same geometry as the target attention)
    def _need_draft(self) -> DraftModelConfig:
        if self.draft is None:
            raise ValueError("no draft model config (Config.load(..., draft_hf_config=...))")
        return self.draft

    @property
    def draft_q_per_chip(self) -> int:
        return self._need_draft().num_attention_heads // self.chips

    def draft_kv_head_of_chip(self, c: int) -> int:
        d = self._need_draft()
        return (c * self.draft_q_per_chip) // (d.num_attention_heads // d.num_key_value_heads)

    @property
    def draft_cache_len(self) -> int:
        """Draft KV slots per lane (§5): contiguous S_max when every layer's window covers S_max, else a ring of
        window + spec.draft_ring_slack slots (full-attention layers: S_max)."""
        d, s = self._need_draft(), self.runtime.max_seq
        wins = [d.layer_window(i) for i in range(d.num_hidden_layers)]
        if any(w is None for w in wins) or s <= max(wins):
            return s
        return max(wins) + self.spec.draft_ring_slack

    def draft_weight_bytes(self) -> int:
        """Per-chip bytes of the sharded draft (§1 table; confidence head not loaded, RoPE table reused)."""
        d, c = self._need_draft(), self.chips
        H, D, I, V, r = d.hidden_size, d.head_dim, d.intermediate_size, d.vocab_size, d.markov_rank
        g = self.draft_q_per_chip
        fc = (H // c) * len(d.target_layer_ids) * self.model.hidden_size * 2
        per_layer = (g * D * H + 2 * D * H + H * g * D            # q rows, k + v rows of the chip's kv head, o cols
                     + 3 * (I // c) * H) * 2 + (2 * H + 2 * D) * 2   # gate/up rows + down cols; 4 norms (bf16)
        return fc + d.num_hidden_layers * per_layer + 2 * (V // c) * r * 2 + 2 * H * 2

    def _layer_kinds(self) -> tuple[int, int, int, int]:
        """(n_moe, n_dense, n_local, n_global) over the loaded layers."""
        m = self.model
        idx = range(self.num_layers)
        n_moe = sum(m.is_moe(i) for i in idx)
        n_local = sum(m.is_local(i) for i in idx)
        return n_moe, self.num_layers - n_moe, n_local, self.num_layers - n_local

    # ---- checks
    def validate(self, device_count: int | None = None) -> None:
        m, rt, k = self.model, self.runtime, self.runtime.kernels
        errs: list[str] = []

        def req(cond: bool, msg: str) -> None:
            if not cond:
                errs.append(msg)

        me, mf, c = self.me, self.mf, self.chips
        H, I, E, K = m.hidden_size, m.moe_intermediate_size, m.num_experts, m.num_experts_per_tok
        req(me >= 1 and mf >= 1, "mesh dims must be >= 1")
        if device_count is not None:
            req(c == device_count, f"mesh {rt.mesh_shape} needs {c} devices, have {device_count}")
        req(E % me == 0, "num_experts % ME")
        req(m.num_attention_heads % c == 0, "Hq % C")
        g = max(self.q_per_chip, 1)
        req((m.num_attention_heads // m.num_key_value_heads) % g == 0, "(Hq/Hkv) % G")
        req(I % mf == 0, "I % MF")
        i_f = I // mf
        req(i_f % 128 == 0, "I_f % 128")
        req(H % (mf * 128) == 0, "H % (MF*128)")
        req(i_f % k.moe_tn == 0 and H % k.moe_tn == 0, "moe_tn must divide I_f and H")
        req(H % self.tk_up == 0, "H % tk_up")
        req(i_f % self.tk_down == 0, "I_f % tk_down")
        req(self.tk_up % 128 == 0 and self.tk_down % 128 == 0, "tk % 128")
        if not k.allow_untested_tiles:
            req(self.tk_up % 512 == 0 and self.tk_down % 512 == 0, "production tk % 512 (allow_untested_tiles)")
            req(k.moe_tn % 512 == 0, "production moe_tn % 512 (allow_untested_tiles)")
            for name, v in (("moe_tn", k.moe_tn), ("tk_up", self.tk_up), ("tk_down", self.tk_down),
                            ("attn_decode_block_kv", k.attn_decode_block_kv),
                            ("attn_prefill_block_kv", k.attn_prefill_block_kv), ("attn_block_q", k.attn_block_q)):
                req(v != 256, f"{name} == 256 (v4 Pallas 256-wide tile bug)")
            for name, n in (("up", i_f), ("down", H)):
                if n % k.moe_tn == 0 and ((n // k.moe_tn) < 2 or (n // k.moe_tn) % 2):
                    warnings.warn(f"{name}: N/tn = {n // k.moe_tn} is not an even extent >= 2 (megacore idle)")
        req(m.shared_intermediate_size % c == 0, "S_sh % C")
        req(m.first_dense_intermediate_size % c == 0, "I_d % C")
        req(m.vocab_size % c == 0, "V % C")
        req(len(rt.prefill_chunks) >= 1, "prefill_chunks empty")
        req(len(set(rt.prefill_chunks)) == len(rt.prefill_chunks), "prefill_chunks has a duplicate size")
        pcc = rt.prefill_chunk_cost_ms
        req(len(pcc) == 2 and float(pcc[0]) > 0 and float(pcc[1]) > 0,
            "prefill_chunk_cost_ms must be (fixed_ms > 0, ms_per_row > 0)")
        for cp in rt.prefill_chunks:
            req(cp % c == 0 and cp % 8 == 0, f"prefill chunk {cp} % C and % 8")
            req((cp * g) % k.attn_block_q == 0, f"(Cp*G) % attn_block_q for Cp={cp}")
            req(self.route_chunk(cp) % k.moe_prefill_pm == 0, f"route_chunk({cp}) % moe_prefill_pm")
        req(rt.max_seq % k.attn_decode_block_kv == 0, "max_seq % attn_decode_block_kv")
        req(rt.max_seq % k.attn_prefill_block_kv == 0, "max_seq % attn_prefill_block_kv")
        req(rt.max_seq <= m.max_position_embeddings, "max_seq > max_position_embeddings")
        bk = rt.decode_lane_buckets
        req(len(bk) >= 1 and all(a < b for a, b in zip(bk, bk[1:])), "decode_lane_buckets strictly increasing")
        req(len(bk) >= 1 and bk[0] >= 1 and bk[-1] == rt.batch_lanes, "max(decode_lane_buckets) == batch_lanes")
        req(rt.decode_steps_per_call >= 1, "decode_steps_per_call >= 1")
        for row in rt.call_len_table:
            ok = isinstance(row, (tuple, list)) and len(row) == 3 and row[0] in CALL_LEN_CONDITIONS
            req(ok and 1 <= int(row[1]) <= rt.decode_steps_per_call and 1 <= int(row[2]) <= self.spec.rounds_per_call,
                f"call_len_table row {row!r}: (condition in {CALL_LEN_CONDITIONS}, 1 <= n_steps <= "
                f"decode_steps_per_call, 1 <= n_rounds <= spec.rounds_per_call)")
        req(rt.flight_recorder_ring >= 0, "flight_recorder_ring >= 0")
        req(int(rt.prefill_budget_chunks) >= 1, "prefill_budget_chunks >= 1")
        req(float(rt.prefill_aging_s) > 0, "prefill_aging_s > 0")
        req(rt.health_max_abs_hidden > 0 and rt.health_max_abs_logit > 0, "health_max_abs_* > 0")
        req(rt.chip_psum_impl in CHIP_PSUM_IMPLS, f"chip_psum_impl {rt.chip_psum_impl!r} not in {CHIP_PSUM_IMPLS}")
        req(rt.num_layers_override is None or 1 <= rt.num_layers_override <= m.num_hidden_layers,
            "num_layers_override range")
        req(rt.local_ring_slack >= 0, "local_ring_slack >= 0")
        if self.spec.enabled:
            errs.extend(self._spec_errors())
        if rt.expert_placement:
            from ergo_tpu.placement import placement_errors
            errs.extend(placement_errors(self))
        if not errs:
            rep = self.hbm_report()
            req(rep["total"] + rt.hbm_headroom_bytes <= rt.hbm_usable_bytes,
                f"HBM budget: total {rep['total']/1e9:.2f} GB + headroom {rt.hbm_headroom_bytes/1e9:.2f} GB "
                f"> usable {rt.hbm_usable_bytes/1e9:.2f} GB")
        if errs:
            raise ValueError("invalid config: " + "; ".join(errs))

    def _spec_errors(self) -> list[str]:
        """SPEC-DECODE §0/§1/§5/§6 preconditions of spec.enabled (fail closed; each has a mutant in tests/spec)."""
        m, rt, sp, d, c = self.model, self.runtime, self.spec, self.draft, self.chips
        errs: list[str] = []

        def req(cond: bool, msg: str) -> None:
            if not cond:
                errs.append("spec: " + msg)

        if d is None:
            return ["spec: enabled without a draft model config (draft_hf_config)"]
        req(1 <= sp.k <= min(SPEC_MAX_K, sp.block_size), f"1 <= k <= {SPEC_MAX_K} and <= block_size (k={sp.k})")
        req(sp.block_size == d.block_size, f"block_size {sp.block_size} != draft {d.block_size}")
        req(sp.mask_token_id == d.mask_token_id, f"mask_token_id {sp.mask_token_id} != draft {d.mask_token_id}")
        ids = tuple(sp.target_layer_ids)
        req(ids == tuple(d.target_layer_ids), f"target_layer_ids {ids} != draft {d.target_layer_ids}")
        req(len(ids) >= 1 and all(a < b for a, b in zip(ids, ids[1:])), "target_layer_ids strictly increasing")
        req(all(0 <= i < self.num_layers for i in ids), f"target_layer_ids {ids} outside the loaded layers "
                                                          f"[0, {self.num_layers}) (tap = output of layer id, §2)")
        req(d.num_target_layers == m.num_hidden_layers, f"draft num_target_layers {d.num_target_layers} != target "
                                                         f"{m.num_hidden_layers}")
        req(d.hidden_size == m.hidden_size, "draft hidden_size != target (shared embedding / LM head)")
        req(d.vocab_size == m.vocab_size, "draft vocab_size != target")
        req(d.head_dim == m.head_dim and d.rope_theta == m.rope_theta,
            "draft head_dim / rope_theta != target (RoPE table reuse, §1)")
        req(d.num_attention_heads % c == 0, "draft Hq % C")
        g = max(d.num_attention_heads // c, 1)
        req(d.num_key_value_heads >= 1 and (d.num_attention_heads // d.num_key_value_heads) % g == 0,
            "draft (Hq/Hkv) % G")
        req(d.hidden_size % c == 0 and d.intermediate_size % c == 0, "draft H % C and I % C")
        req(d.vocab_size % c == 0, "draft V % C")
        kt = tuple(sp.k_by_ctx)
        req(all(len(x) == 2 for x in kt) and all(a[0] < b[0] for a, b in zip(kt, kt[1:]))
            and all(x[0] >= 1 and 1 <= x[1] <= min(SPEC_MAX_K, sp.block_size) for x in kt),
            f"k_by_ctx = ((ctx_max, 1 <= K <= {SPEC_MAX_K} and <= block_size), ...) with increasing ctx_max")
        req(not kt or int(sp.k) in {int(x[1]) for x in kt if len(x) == 2},
            f"k {sp.k} not in k_by_ctx {kt} (the launch K must be one of the served K: no dead startup program)")
        kl = tuple(sp.k_by_lanes)
        lb = tuple(sp.lane_buckets)
        kl_ok = (all(len(x) == 2 for x in kl) and all(a[0] < b[0] for a, b in zip(kl, kl[1:]))
                 and all(x[0] in lb and lb and x[0] > lb[0] and 1 <= x[1] <= min(SPEC_MAX_K, sp.block_size)
                         for x in kl))
        req(kl_ok, f"k_by_lanes = ((b, 1 <= K_max <= {SPEC_MAX_K} and <= block_size), ...) with increasing b, each b "
                   f"in lane_buckets {lb} and > its minimum (the solo bucket keeps the K table)")
        multi_k = len({int(x[1]) for x in kt if len(x) == 2} | ({int(x[1]) for x in kl} if kl_ok else set())
                      | {int(sp.k)}) > 1
        req(not (multi_k and any(p == "spec_round" for p, _ in sp.collective_table)),
            "collective_table spec_round override with several K in k_by_ctx / k_by_lanes: the override is measured "
            "at one K (all-gather count grows with K, §3); measure per K first")
        k_max = max([int(sp.k)] + [int(x[1]) for x in kt if len(x) == 2])
        req(rt.local_ring_slack >= k_max, f"local_ring_slack {rt.local_ring_slack} < k {k_max}: rejected verify rows "
                                          "would overwrite live window slots (DR#27)")
        req(sp.draft_ring_slack >= k_max, "draft_ring_slack < k")
        req(rt.max_seq < SPEC_TAG_LIMIT, "max_seq >= 2^30 (spec PRNG tag)")
        req(sp.embed_cast in EMBED_CASTS, f"embed_cast {sp.embed_cast!r} not in {EMBED_CASTS}")
        req(sp.query_rows in QUERY_ROWS, f"query_rows {sp.query_rows!r} not in {QUERY_ROWS}")
        req(sp.markov_mode in MARKOV_MODES, f"markov_mode {sp.markov_mode!r} not in {MARKOV_MODES}")
        req(not sp.sampling or sp.markov_mode == "exact", "sampling needs markov_mode 'exact' (the candidates chain "
                                                          "has no stochastic draw / restricted Q yet)")
        lb = tuple(sp.lane_buckets)
        req(len(lb) >= 1 and all(a < b for a, b in zip(lb, lb[1:])) and lb[0] >= 1 and lb[-1] <= rt.batch_lanes,
            f"lane_buckets {lb} strictly increasing within [1, batch_lanes]")
        req(1 <= sp.max_lanes <= (lb[-1] if lb else 0), "1 <= max_lanes <= max(lane_buckets)")
        if (kl_ok and lb and lb[-1] > 1 and not errs and rt.kernels.moe == "pallas"   # multi-lane spec only
                and not rt.kernels.allow_untested_tiles):
            from ergo_tpu.kernels.mxfp4.configs import missing_tiles    # tile preflight: round_up(b*(K+1), 8)
            miss = sorted({mm for mm, _, _ in missing_tiles(self)})
            req(not miss, f"verify rows round_up(b*(K+1), 8) = {miss} of served (K, b) {sp.served_pairs()} (or a "
                          "decode bucket) have no gated MXFP4 tile (kernels/mxfp4/configs.TILES); gate it or set "
                          "allow_untested_tiles")
        req(sp.rounds_per_call >= 1 and sp.backoff_calls >= 0, "rounds_per_call >= 1, backoff_calls >= 0")
        be = tuple(sp.break_even)
        req(all(len(x) == 2 and x[1] >= 0 for x in be) and all(a[0] < b[0] for a, b in zip(be, be[1:])),
            "break_even = ((ctx_max, L >= 0), ...) with increasing ctx_max")
        bl = tuple(sp.break_even_by_lanes)
        req(all(len(x) == 2 for x in bl) and all(a[0] < b[0] for a, b in zip(bl, bl[1:]))
            and all(lb and x[0] in lb and x[0] > lb[0] and len(x[1]) >= 1
                    and all(len(y) == 2 and y[1] >= 0 for y in x[1])
                    and all(a[0] < b[0] for a, b in zip(x[1], x[1][1:])) for x in bl),
            f"break_even_by_lanes = ((b, ((ctx_max, L >= 0), ...)), ...) with increasing b, each b in lane_buckets "
            f"{lb} and > its minimum, each table non-empty with increasing ctx_max")
        if be and lb and sp.max_lanes > lb[0]:
            have = {int(x[0]) for x in bl if len(x) == 2}
            lost = [int(b) for b in lb[1:] if int(b) not in have]
            req(not lost, f"break_even set but spec lane buckets {lost} have no break_even_by_lanes table: the b1 "
                          "table (spec_decode[1] vs decode[1]) is not their break-even; measure spec_decode[b] vs "
                          "decode[b] (spec_speed spec_lanes group, break_even_L_wall) and record it")
        req(0.0 < sp.ema_alpha <= 1.0, "0 < ema_alpha <= 1")
        return errs

    def _replica_bytes(self) -> int:
        if not self.runtime.expert_placement:
            return 0
        from ergo_tpu.placement import PlacementError, replica_hbm_bytes
        try:
            return replica_hbm_bytes(self)
        except PlacementError:
            return 0                       # validate() reports the broken file (placement_errors)

    def hbm_report(self) -> dict[str, int]:
        """Per-chip HBM bytes (DESIGN §3.4)."""
        m, rt = self.model, self.runtime
        H, D, E, V, c = m.hidden_size, m.head_dim, m.num_experts, m.vocab_size, self.chips
        e_loc, i_f, g = self.experts_per_row, self.inter_per_chip, self.q_per_chip
        n_moe, n_dense, n_local, n_global = self._layer_kinds()
        L, B, S, W = self.num_layers, rt.batch_lanes, rt.max_seq, m.local_attention_window
        per_moe = (e_loc * (H // 8) * i_f * 4 + e_loc * (H // 128) * i_f * 4       # up data + scale
                   + e_loc * (i_f // 8) * H * 4 + e_loc * (i_f // 128) * H * 4)     # down data + scale
        r = {
            "routed_experts": n_moe * per_moe,
            # hot-expert replicas (runtime.expert_placement v2): X extra expert slots per row and MoE layer
            "expert_replicas": self._replica_bytes(),
            "attention": L * ((g * D + 2 * D) * H * 2 + H * g * D * 2),
            "router": n_moe * (H * E * 2 + E * 4),                                  # gate_kernel bf16 + router_bias f32
            "shared_expert": n_moe * 2 * H * (m.shared_intermediate_size // c) * 2,
            "expert_norms": n_moe * E * H * 4,
            "dense_layer0": n_dense * 2 * (m.first_dense_intermediate_size // c) * H * 2,
            # 4 RMSNorm weights + 4 residual coefs per layer, + shared-expert output norm on MoE layers; q/k norms; final
            "norms": (L * 8 + n_moe) * H * 4 + L * 2 * D * 4 + H * 4,
            "embedding": (V // c) * H * 4,
            "lm_head": (V // c) * H * 2,
        }
        r["weights_total"] = sum(r.values())
        r["rope_table"] = S * (D // 2) * 2 * 4
        r["kv_local"] = n_local * B * W * D * 2 * 2
        r["kv_global"] = n_global * B * S * D * 2 * 2
        r["activations_reserve"] = rt.activation_reserve_bytes
        # SPEC-DECODE §1: ring slack (spec on or off), sharded draft weights and draft KV (spec on only)
        r["kv_local_slack"] = n_local * B * rt.local_ring_slack * D * 2 * 2
        spec_on = self.spec.enabled and self.draft is not None
        r["draft_weights"] = self.draft_weight_bytes() if spec_on else 0
        r["draft_kv"] = (self.draft.num_hidden_layers * B * self.draft_cache_len * self.draft.head_dim * 2 * 2
                         if spec_on else 0)
        r["total"] = (r["weights_total"] + r["rope_table"] + r["kv_local"] + r["kv_global"] + r["activations_reserve"]
                      + r["kv_local_slack"] + r["draft_weights"] + r["draft_kv"])
        r["headroom"] = rt.hbm_usable_bytes - r["total"]
        return r

    @classmethod
    def load(cls, hf_config: str | Path | dict, *, spec: SpecConfig | dict | None = None,
             draft_hf_config: str | Path | dict | DraftModelConfig | None = None,
             **runtime_overrides: Any) -> "Config":
        model = ModelConfig.from_hf(hf_config)
        base = dataclasses.asdict(RuntimeConfig())
        kern = dict(base.pop("kernels"))
        kern.update(runtime_overrides.pop("kernels", None) or {})
        base.update(runtime_overrides)
        base["kernels"] = kern
        sp = spec if isinstance(spec, SpecConfig) else SpecConfig.from_json(spec)
        if draft_hf_config is None or isinstance(draft_hf_config, DraftModelConfig):
            draft = draft_hf_config
        else:
            draft = DraftModelConfig.from_hf(draft_hf_config)
        return cls(model=model, runtime=RuntimeConfig.from_json(base), spec=sp, draft=draft)


__all__ = ["EXPERT", "FEATURE", "CHIP", "CHIP_PSUM_IMPLS", "CTRL", "STOP_IDS", "ModelConfig", "KernelConfig",
           "RUNTIME_PRESETS", "PRESET_MODES", "CALL_LEN_CONDITIONS", "apply_runtime_preset",
           "RuntimeConfig", "Config", "Backend", "SpecConfig", "DraftModelConfig", "SPEC_TAG_LIMIT", "SPEC_MAX_K",
           "EMBED_CASTS", "QUERY_ROWS", "MARKOV_MODES"]
_ = math  # imported by the verbatim contract (DESIGN §2.1)
