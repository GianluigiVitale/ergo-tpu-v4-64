"""build_programs (group F, DESIGN §6.2): init_state, prefill[Cp], decode[b] per lane bucket, score[Cp],
check_replicas; health flag (replica agreement AND finite, bounded values) on every prefill/decode call.

Every program is `jax.jit(jax.shard_map(body, mesh, in_specs, out_specs, check_vma=False), donate_argnums=(1,))`
(argument 1 = the DecodeState). Programs are called as `prog(w, state, inp)`; the SamplerConsts are bound at build
time. The first call compiles AOT through `runtime.compile.compile_program` (memory + HLO admission, receipt); the
startup set is compiled explicitly by `Programs.compile_startup`. Every program compiles with the CC0 census
(`PROGRAM_CENSUS`: f32 reducers, no all-gather >= 4 MiB, donated state aliased) and the KV-cache buffers protected
from copies, unless `runtime.compile_census` is off (audit A7: the census used to run on no production program).

Inside shard_map the KV cache is handed to the model with the leading chip dim squeezed (`[B, W, D]`, `[B, S, D]`
per layer, DESIGN §2.4) and re-expanded afterwards (bitcasts, no copy). Weights go through `model.local_view`.

The decode loop runs on device: `lax.while_loop` over `step < n_steps and any(live)`; sampling, stop detection
(STOP_IDS -> reason 1; generated >= max_new or pos >= S_max -> reason 2; cancel -> reason 3, before the first step)
and the per-lane strict-thinking state are all on device. Only `DecodeOutput` (B x N_max tokens) leaves the device.

Speculative decoding (SPEC-DECODE §3, §5, §7; `cfg.spec.enabled`, a static switch): the weight argument is
`SpecWeights(target, draft)` and the state carries the draft context cache `dkv`; prefill / decode / score also run the
target taps and write the draft context of every row they put in the target KV (§2 "writers"); `spec_decode[b]` runs
`rounds_per_call` greedy rounds (draft -> verify on K+1 rows -> accept -> commit) in ONE lax.while_loop
(`_spec_decode_body`). With spec disabled none of this is traced: the programs are byte-identical to the pre-spec ones
(tests/spec/test_spec_hlo_identity.py).
"""
from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from ergo_tpu.config import CHIP, STOP_IDS
from ergo_tpu.runtime import sampler as smp
from ergo_tpu.runtime.state import (FINISH_CANCELLED, FINISH_LENGTH, FINISH_NONE, FINISH_STOP, DecodeInput,
                                    DecodeOutput, DecodeState, PrefillInput, PrefillOutput, SamplerConsts,
                                    ScoreOutput, SpecDecodeInput, SpecDecodeOutput)

FORWARD_FNS = ("embed_decode", "embed_prefill", "decoder_layers_prefill", "decoder_layers_decode", "final_logits",
               "gather_row")


def default_model():
    """The real model (group B): forward functions + weight specs/local_view."""
    from ergo_tpu.model import forward, weights
    ns = {n: getattr(forward, n) for n in FORWARD_FNS}
    return SimpleNamespace(weight_specs=weights.weight_specs, local_view=weights.local_view, **ns)


def default_kv():
    """The real KV cache module (group D): kv_specs, init_kv."""
    from ergo_tpu.cache import kv
    return kv


# CC0 census of every production program (compile._check_census): argument 1 = the donated DecodeState; "rounding"
# (audit 2026-12-03 #13, DR#10) = the program's pinned LOWERED reduce-precision count, resolved per program by
# Program.compile through rounding_spec (ROUNDING_PINS)
PROGRAM_CENSUS = {"reducer_f32": True, "donated_args": (1,), "rounding": "pinned"}
# the census checks `runtime.compile_census_skip` may switch off one by one (review-prod MED 1: a narrower hatch than
# compile_census=false, which drops all of them); maintainer-only, recorded in the receipt with the config
CENSUS_CHECKS = ("reducer_f32", "max_all_gather_bytes", "donated_args", "kv_copy", "collectives", "rounding")

# audit 2026-12-03 #13 (DR#10, PB compiler-xla-compile/007, numerics-parity/007): exact `stablehlo.reduce_precision`
# count of each production program's LOWERED text (before XLA optimization: fusion may duplicate them later), per
# layer kind: "base+<kind of layer 0>" = embedding + head + layer 0, then one increment per further layer by kind
# (programs.rounding_series / scripts/rounding_pins.py measure it at 1..4 layers). Key: (program kind, kernel
# signature, runtime.mxfp8_act, num_experts_per_tok): the MoE combine rounds each of the top-k expert outputs
# (moe.py `up(yn[:, j])` per slot), so a MoE layer has top-k more points (TINY k 4: 18, real k 8: 22). prefill /
# decode[b] / score[cp] share one row (b and cp do not change it; TINY row = gates.ROUNDING_POINTS); check_replicas
# (no cache write, no head) has its own. Measured 2026-12-03 on CPU: "hlo" (kernels xla, or Pallas interpret=True:
# they lower identically) on TINY (k 4) and SMALL / the real dims with XLA kernels (k 8); "pallas-tpu" (production
# kernels) on the real dims lowered for the TPU platform from the CPU host (scripts/rounding_pins.py --signature
# pallas-tpu; equal to the real-dim XLA rows: the rounding points sit outside the Mosaic kernels). "pallas-tpu" is
# RECORD-ONLY until a pod launch confirms it (ROUNDING_ASSERTED): the census logs observed vs pinned there and does
# not fail. A deliberate change of the model's rounding points updates this table in the same commit. Pins hold only
# on the real model code with the rounding knobs at production values (rounding_spec): another knob value, spec on or
# a stub model = recorded, not asserted.
_STEP_ROWS = {(True, 4): (7, 18, 16), (False, 4): (7, 16, 14), (True, 8): (7, 22, 20), (False, 8): (7, 20, 18)}
_CHECK_ROWS = {(True, 4): (5, 16, 15), (False, 4): (5, 14, 13), (True, 8): (5, 20, 19), (False, 8): (5, 18, 17)}
# runtime.mxfp8_fused_epilogue (default ON since 2026-12-03) is the 5th key field. Measured 2026-12-03 on CPU
# (scripts/rounding_pins.py, tests/runtime/test_rounding_census.py): with the fused epilogue in effect (Pallas MoE;
# its RNE is int ops in the kernel body, hidden by Mosaic on TPU) every MoE layer kind of every program kind has 2
# fewer lowered points with mxfp8_act (relu2 + qdq) and 1 fewer without (relu2), the base row unchanged; "hlo"
# (Pallas interpret) and "pallas-tpu" alike. The XLA MoE path does not fuse (key field False).
# runtime.mxfp8_input_kernel (track qdq-kernel) is the 6th key field = moe.input_kernel_on (flag AND mxfp8_act AND
# the Pallas MoE): the `up()` of the up-GEMM input qdq moves into the Pallas kernel (an exact bf16 -> f32 widening
# there): 1 fewer lowered point per MoE layer of every program kind, base row unchanged. Measured 2026-12-04 on CPU
# (scripts/rounding_pins.py --runtime '{"mxfp8_input_kernel": true}': "hlo" = TINY Pallas interpret, "pallas-tpu" =
# real dims lowered for TPU). Without mxfp8_act the kernel is never in effect (no qdq). DEFAULT ON since the
# 2026-12-04 glue-bundle GO (glue3np-20261204-015533): the production "pallas-tpu" key has field 6 True (decode /
# prefill / score 1235 -> 1172 lowered points at 64 layers, check_replicas 1060; re-measured at the new defaults with
# scripts/rounding_pins.py --signature pallas-tpu and hlo --kernels pallas: every row == pinned). Explicit false
# selects the field-6-False rows (the old path). The other three bundle flags move no point.
# runtime.rope_roll (default ON since the 2026-12-04 rope_roll-only GO rr1 + rr2) moves no point either (lane takes,
# rolls, the same muls / fsub / fadd, no dot / conv, no reduce-precision): no key field; the rows at the new defaults
# re-measured equal to the pins (tests/runtime/test_rounding_census.py; scripts/rounding_pins.py).
ROUNDING_PINS: dict[tuple, dict[str, int]] = {}
for (_act, _k), _r in _STEP_ROWS.items():
    for _sig in (("hlo", "pallas-tpu") if _k == 8 else ("hlo",)):       # pallas-tpu measured on the real dims only
        for _fused in (False, True):
            for _qk in ((False, True) if _act else (False,)):
                _d = ((2 if _act else 1) if _fused else 0) + (1 if _qk else 0)
                for _kind, _row in (("prefill", _r), ("decode", _r), ("score", _r),
                                    ("check_replicas", _CHECK_ROWS[(_act, _k)])):
                    ROUNDING_PINS[(_kind, _sig, _act, _k, _fused, _qk)] = dict(
                        zip(("base+dense/local", "moe/local", "moe/global-NoPE"), (_row[0], _row[1] - _d, _row[2] - _d)))
# "pallas-tpu" confirmed on the pod 2026-12-03 (kvt-20261203-202921 @ c99d1d9, fused epilogue ON: all 6 production programs
# lowered == pinned (decode/prefill 1235, score 1172), compiled_ok on 8/8 ranks) -> asserted (kv-take handover rule)
ROUNDING_ASSERTED = frozenset({"hlo", "pallas-tpu"})   # kernel signatures whose pins fail closed at compile time
ROUNDING_KINDS = ("prefill", "decode", "score", "check_replicas")
# production kernel set of the "pallas-tpu" signature (any other mix of Pallas kernels gets its own signature string)
_PALLAS_TPU_SET = ("attn_decode", "attn_prefill", "moe")


def rounding_signature(cfg) -> str:
    """"hlo" when every kernel lowers to plain HLO (xla, or Pallas with interpret=True); "pallas-tpu" for the
    production Pallas set (moe, attn_decode, attn_prefill; local decode attention XLA); "pallas-tpu[<set>]" else."""
    k = cfg.runtime.kernels
    if bool(getattr(k, "interpret", False)):
        return "hlo"
    pal = tuple(sorted(a for a in ("moe", "attn_decode", "attn_prefill", "attn_decode_local")
                       if str(getattr(k, a, "xla")) == "pallas"))
    if not pal:
        return "hlo"
    return "pallas-tpu" if pal == _PALLAS_TPU_SET else f"pallas-tpu[{','.join(pal)}]"


def rounding_key(cfg, kind: str | None, signature: str | None = None) -> tuple:
    """ROUNDING_PINS key: (program kind, kernel signature, mxfp8_act, num_experts_per_tok, fused epilogue in effect =
    runtime.mxfp8_fused_epilogue AND the Pallas MoE kernel: the XLA MoE path keeps the separate qdq, up-GEMM input qdq
    kernel in effect = runtime.mxfp8_input_kernel AND mxfp8_act AND the Pallas MoE, as moe.input_kernel_on)."""
    from ergo_tpu.model.moe import input_kernel_on                 # the one definition of "in effect"
    sig = rounding_signature(cfg) if signature is None else signature
    rt = cfg.runtime
    fused = bool(getattr(rt, "mxfp8_fused_epilogue", False)) and str(rt.kernels.moe) == "pallas"
    qk = input_kernel_on(cfg)
    return (kind, sig, bool(rt.mxfp8_act), int(cfg.model.num_experts_per_tok), fused, qk)


def _layer_kind(m, i: int) -> str:
    return f"{'moe' if m.is_moe(i) else 'dense'}/{'local' if m.is_local(i) else 'global-NoPE'}"


def rounding_off_knobs(cfg) -> list[str]:
    """Runtime knobs at a non-production value that move rounding points (measured on CPU: round_route_weights_bf16
    +1 per MoE layer; the embedding
    perturbation is a diagnostic; spec adds the tap / draft-context work). mxfp8_fused_epilogue and
    mxfp8_input_kernel are key fields (ROUNDING_PINS), not off knobs. mxfp8_impl, the MoE combine, chip_psum_impl,
    kv_take_fast, local_ring_k_lhs, sampler_one_sort, plan_slots_kernel, rope_roll and router_onehot do not change
    the count (tests/runtime/test_rounding_census.py); nor does moe_row_gather (pure copies; measured 2026-12-04 with
    scripts/rounding_pins.py --runtime-json, hlo TINY Pallas interpret and pallas-tpu real dims: every row == the pinned one)."""
    rt = cfg.runtime
    out = []
    if bool(getattr(rt, "round_route_weights_bf16", False)):
        out.append("round_route_weights_bf16")
    if getattr(rt, "embed_pert_seed", None) is not None:
        out.append("embed_pert_seed")
    if spec_on(cfg):
        out.append("spec")
    return out


def expected_rounding(cfg, kind: str, signature: str | None = None) -> int | None:
    """Pinned lowered reduce-precision count of program `kind` for cfg's layers (None: no pin for the key / a layer
    kind outside the table)."""
    sig = rounding_signature(cfg) if signature is None else signature
    tab = ROUNDING_PINS.get(rounding_key(cfg, kind, sig))
    if tab is None:
        return None
    kinds = [_layer_kind(cfg.model, i) for i in range(cfg.num_layers)]
    keys = ["base+" + kinds[0]] + kinds[1:]
    if any(k not in tab for k in keys):
        return None
    return int(sum(tab[k] for k in keys))


def rounding_spec(cfg, kind: str | None) -> dict:
    """census["rounding"] of one program: {"key", "expected" (int | None), "assert" (bool), "why"}. Asserted only for
    a real-model program kind with a pin under an asserted signature and the rounding knobs at production values;
    otherwise the lowered count is recorded (receipt) and a mismatch with a pin is logged, not fatal."""
    sig = rounding_signature(cfg)
    key = list(rounding_key(cfg, kind, sig))
    if kind is None:
        return {"key": key, "expected": None, "assert": False, "why": "not a pinned program (stub model / gate-only)"}
    off = rounding_off_knobs(cfg)
    exp = expected_rounding(cfg, kind, sig)
    if off:
        return {"key": key, "expected": None, "assert": False, "why": f"rounding knobs off production: {off}"}
    if exp is None:
        return {"key": key, "expected": None, "assert": False, "why": "no pin for this key / layer kinds"}
    if sig not in ROUNDING_ASSERTED:
        return {"key": key, "expected": exp, "assert": False, "why": f"{sig} pins not yet confirmed on the pod"}
    return {"key": key, "expected": exp, "assert": True, "why": "pinned"}


def program_census(base: dict, skip=()) -> tuple[dict, bool]:
    """-> (census dict for compile_program, protect the KV buffers?) with the checks named in `skip` switched off."""
    skip = tuple(str(x) for x in (skip or ()))
    bad = sorted(set(skip) - set(CENSUS_CHECKS))
    if bad:
        raise ValueError(f"runtime.compile_census_skip {bad} not in {CENSUS_CHECKS}")
    c = dict(base)
    if "reducer_f32" in skip:
        c["reducer_f32"] = False
    if "max_all_gather_bytes" in skip:
        c["max_all_gather_bytes"] = None
    if "donated_args" in skip:
        c.pop("donated_args", None)
    if "collectives" in skip:                         # the spec programs' §3 table (spec_census); spec off has none
        c.pop("collectives", None)
    if "rounding" in skip:                            # audit #13 pins (also recorded nowhere then)
        c.pop("rounding", None)
    return c, "kv_copy" not in skip


def spec_census(cfg, name: str, b: int) -> dict:
    """CC0 census of a spec-enabled program (SPEC-DECODE §3): at b = 1, PROGRAM_CENSUS + the exact collective counts
    of spec_collective_table (name "decode_spec" | "spec_round"), so a collective-count regression fails closed at
    compile time on the pod; b > 1 (no table yet) and spec off: PROGRAM_CENSUS unchanged."""
    c = dict(PROGRAM_CENSUS)
    if spec_on(cfg) and b == 1:
        c["collectives"] = dict(spec_collective_table(cfg)[name])
    return c


def _shard_shape(x) -> tuple[int, ...]:
    shape = tuple(int(d) for d in x.shape)
    sh = getattr(x, "sharding", None)
    if sh is not None and hasattr(sh, "shard_shape"):
        try:
            return tuple(int(d) for d in sh.shard_shape(shape))
        except Exception:  # pragma: no cover
            pass
    return shape


def kv_protected_buffers(state) -> list[tuple[str, tuple[int, ...]]]:
    """Per-device KV-cache buffer shapes ([1, B, W|S, D] as passed, [B, W|S, D] squeezed inside shard_map) that no
    `copy` / `transpose` may produce (DR#6: a cache copy does not fit). Small ones are ignored by the check."""
    import numpy as _np
    out = set()
    for x in jax.tree_util.tree_leaves((getattr(state, "kv", ()), getattr(state, "dkv", ()))):
        if getattr(x, "dtype", None) is None:
            continue
        s = _shard_shape(x)
        dt = {"bfloat16": "bf16", "float32": "f32", "float16": "f16"}.get(_np.dtype(x.dtype).name,
                                                                        _np.dtype(x.dtype).name)
        out.add((dt, s))
        if len(s) > 1 and s[0] == 1:
            out.add((dt, s[1:]))
    return sorted(out)


@dataclasses.dataclass
class Program:
    """A jitted program with lazy AOT compile + admission. Call as `prog(*args)` (consts are bound)."""
    name: str
    jitted: Callable[..., Any]
    consts: Any
    cfg: Any
    receipts: Any = None
    admit: bool = True
    compiled: Any = None
    census: Any = dataclasses.field(default_factory=lambda: dict(PROGRAM_CENSUS))
    rounding_kind: str | None = None      # ROUNDING_KINDS entry of a real-model production program (rounding_spec)

    def lower(self, *args):
        return self.jitted.lower(*args, self.consts)

    def compile(self, *args):
        if self.compiled is None:
            from ergo_tpu.runtime.compile import compile_program
            rt = getattr(self.cfg, "runtime", None)
            on = bool(getattr(rt, "compile_census", True))
            census, kv_on = program_census(self.census, getattr(rt, "compile_census_skip", ()))
            census = census if on else None
            if census is not None and census.get("rounding") == "pinned":
                census["rounding"] = rounding_spec(self.cfg, self.rounding_kind) if rt is not None else None
            protected = kv_protected_buffers(args[1]) if on and kv_on and len(args) > 1 else ()
            self.compiled = compile_program(self.name, self.jitted, *args, self.consts, cfg=self.cfg,
                                            receipts=self.receipts, admit_memory=self.admit, census=census,
                                            protected_buffers=protected)
        return self.compiled

    def __call__(self, *args):
        return self.compile(*args)(*args, self.consts)


class _LazyDict(dict):
    """dict of programs created on first access (any key accepted by `factory`)."""

    def __init__(self, factory: Callable[[int], Program], keys=()):
        super().__init__()
        self._factory = factory
        for k in keys:
            self[k] = factory(k)

    def __missing__(self, key):
        v = self._factory(key)
        self[key] = v
        return v


@dataclasses.dataclass
class Programs:
    init_state: Callable[..., Any]
    prefill: dict[int, Callable[..., Any]]     # by Cp (compiled lazily beyond the first)
    decode: dict[int, Callable[..., Any]]      # by bucket b
    score: dict[int, Callable[..., Any]]       # lazy
    check_replicas: Callable[..., Any] | None  # lazy
    mesh: Any = None
    cfg: Any = None
    state_specs: Any = None
    spec_decode: dict[int, Callable[..., Any]] | None = None   # by spec lane bucket b (spec.enabled only)
    # spec.k_by_ctx / k_by_lanes: {K: {b: spec_decode program at K}} for every served K other than the launch K
    # (spec.k, which is `spec_decode`); {} without a table (single K). With k_by_lanes only the served (K, b) pairs.
    spec_decode_k: dict[int, dict[int, Callable[..., Any]]] | None = None

    def spec_program(self, k: int | None, b: int):
        """spec_decode[b] at K = k (None or the launch K: `spec_decode[b]`; else a k_by_ctx program)."""
        if k is None or int(k) == int(self.cfg.spec.k):
            return self.spec_decode[int(b)]
        ks = self.spec_decode_k or {}
        if int(k) not in ks:
            raise ValueError(f"spec_decode at K={k}: not a served K {self.cfg.spec.served_ks()} (spec.k_by_ctx / "
                             "k_by_lanes)")
        return ks[int(k)][int(b)]

    def compiled_programs(self) -> dict[str, Any]:
        """{name: executable} of every program compiled so far (the resident set for the HBM SUM admission)."""
        out = {}
        progs = [*self.prefill.values(), *self.decode.values(), *self.score.values(), self.check_replicas,
                 *(self.spec_decode or {}).values(), *(p for d in (self.spec_decode_k or {}).values()
                                                       for p in d.values())]
        for p in progs:
            if isinstance(p, Program) and p.compiled is not None:
                out[p.name] = p.compiled
        return out

    def compile_startup(self, w, state) -> None:
        """AOT-compile the startup set: decode[b] for every bucket and prefill[prefill_chunks[0]]."""
        rt = self.cfg.runtime
        for b in rt.decode_lane_buckets:
            self.decode[b].compile(w, state, abstract_decode_input(self.cfg, self.mesh, b))
        cp = rt.prefill_chunks[0]
        self.prefill[cp].compile(w, state, abstract_prefill_input(self.cfg, self.mesh, cp))
        if spec_on(self.cfg) and self.spec_decode is not None:   # §7: spec_decode[b] at cfg.spec.k (DR#15)
            sp = self.cfg.spec
            pairs = set(sp.served_pairs())                       # k_by_lanes: only the reachable (K, b)
            for b in sp.lane_buckets:
                if (int(sp.k), int(b)) in pairs:
                    self.spec_decode[b].compile(w, state, abstract_spec_input(self.cfg, self.mesh, b))
            for k in sorted(self.spec_decode_k or {}):           # spec.k_by_ctx: every served K is a startup program
                for b in sp.lane_buckets:
                    if (int(k), int(b)) in pairs:
                        self.spec_decode_k[k][b].compile(w, state, abstract_spec_input(self.cfg, self.mesh, b))


# ---------------------------------------------------------------------------------------------- collective table
def spec_collective_table(cfg) -> dict[str, dict[str, int]]:
    """SPEC-DECODE §3 collective table (b = 1) of `cfg`: the single source for tests/spec
    (test_spec_program_collectives), the receipt and the compile-time census of spec_decode[1] / spec-enabled decode[1] (spec_census). Counts per
    program, from its structure (CHIP all-reduce / all-gather, group 32):
      decode_off  2 per decoder layer (attention C1 + FFN combine) + embed + health (+ 8 key-search psums and the
                  exact draw gather when the sampler's exact path exists, k < V/C) ; 1 candidate gather
      decode_spec decode_off + 1 all-gather (the draft-context fc gather)
      spec_round  greedy round: the verify (decode_off without the sampler's exact path: greedy reads target_dist
                  only) + 1 context gather + draft (1 embed psum + 2 per draft layer) + K Markov gathers.
    Real geometry (64 layers, 5 draft layers, K = 4): 138 / 2, 138 / 3, 141 / 6 (§3 quoted 149 / 7 for the greedy
    round: it kept the exact path in the verify; the greedy accept does not need it).
      spec_round with spec.sampling (S4, §6 block verification): + 1 [R, 2] psum (kept mass, owner P(d)) + the 8
                  exact-path key-search psums (when k < V/C) + 1 residual all_gather; the Markov draws reuse the K
                  gathers. Real geometry, K = 4: 150 / 7 [E]."""
    L = cfg.num_layers
    vc = cfg.model.vocab_size // cfg.chips
    exact = cfg.sample_candidates < vc
    base_ar = 2 * L + 2
    t = {"decode_off": {"all-reduce": base_ar + (8 if exact else 0), "all-gather": 1 + int(exact)}}
    if spec_on(cfg):
        ld, k = cfg.draft.num_hidden_layers, int(cfg.spec.k)
        t["decode_spec"] = {"all-reduce": t["decode_off"]["all-reduce"],
                            "all-gather": t["decode_off"]["all-gather"] + 1}
        t["spec_round"] = {"all-reduce": base_ar + 1 + 2 * ld, "all-gather": 1 + 1 + k}
        if getattr(cfg.spec, "sampling", False):
            t["spec_round"]["all-reduce"] += 1 + (8 if exact else 0)
            t["spec_round"]["all-gather"] += 1
        for name, counts in getattr(cfg.spec, "collective_table", ()) or ():   # S3: measured override (receipt)
            t[name] = dict(counts)
    return t


# ---------------------------------------------------------------------------------------------- specs / inputs
def spec_on(cfg) -> bool:
    """Static switch of every spec code path (SPEC-DECODE §7)."""
    sp = getattr(cfg, "spec", None)
    return bool(sp is not None and sp.enabled)


def state_specs(cfg, kvmod) -> DecodeState:
    r = P()
    extra = {}
    if spec_on(cfg):
        from ergo_tpu.cache.draft_kv import draft_kv_specs
        extra["dkv"] = draft_kv_specs(cfg)
    return DecodeState(kv=kvmod.kv_specs(cfg), pos=r, last_token=r, live=r, generated=r, max_new=r,
                       temperature=r, top_p=r, seed=r, thinking=r, think_len=r, **extra)


PREFILL_FIELDS = {"lane": np.int32, "start": np.int32, "n_valid": np.int32, "finalize": np.bool_,
                  "max_new": np.int32, "temperature": np.float32, "top_p": np.float32, "seed": np.uint32,
                  "thinking_open": np.bool_}


def _put_replicated(mesh, x: np.ndarray):
    x = np.asarray(x)
    sh = NamedSharding(mesh, P())
    return jax.make_array_from_callback(x.shape, sh, lambda idx: x[idx])


def make_prefill_input(mesh, *, cp: int, lane: int, tokens, start: int, n_valid: int, finalize: bool,
                       max_new: int, temperature: float, top_p: float, seed: int, thinking_open: bool,
                       targets=None) -> PrefillInput | tuple[PrefillInput, Any]:
    """Host values -> replicated device arrays (identical on every host: made from the command payload)."""
    toks = np.zeros((cp,), np.int32)
    t = np.asarray(tokens, np.int32)[:cp]
    toks[: t.shape[0]] = t
    vals = dict(lane=lane, start=start, n_valid=n_valid, finalize=finalize, max_new=max_new,
                temperature=temperature, top_p=top_p, seed=np.uint32(int(seed) & 0xFFFFFFFF),
                thinking_open=thinking_open)
    kw = {k: _put_replicated(mesh, np.asarray(vals[k], PREFILL_FIELDS[k])) for k in PREFILL_FIELDS}
    inp = PrefillInput(tokens=_put_replicated(mesh, toks), **kw)
    if targets is None:
        return inp
    tg = np.zeros((cp,), np.int32)
    tt = np.asarray(targets, np.int32)[:cp]
    tg[: tt.shape[0]] = tt
    return inp, _put_replicated(mesh, tg)


def check_kv_take_lanes(cfg, lanes) -> None:
    """kernels.kv_take_fast on and b == batch_lanes: decode[B] reads the ring in place through the inverse of `lanes`
    (_lanes_inv_kw), which is only defined for a permutation of 0..B-1 (the engine's live + free lanes are). A
    duplicate or out-of-range lane would leave inverse entries at 0 (scatter mode="drop") and silently mix rows, so
    refuse it host-side (fail closed). Flag off or b < B: no check (production behaviour unchanged)."""
    B = int(cfg.runtime.batch_lanes)
    if not bool(getattr(cfg.runtime.kernels, "kv_take_fast", False)):
        return
    ln = [int(x) for x in np.asarray(lanes).reshape(-1)]
    if len(ln) == B and sorted(ln) != list(range(B)):
        raise ValueError(f"kv_take_fast decode[{B}]: lanes {ln} are not a permutation of 0..{B - 1}")


def make_decode_input(mesh, cfg, *, lanes, n_steps: int, cancel=None) -> DecodeInput:
    B = cfg.runtime.batch_lanes
    check_kv_take_lanes(cfg, lanes)
    c = np.zeros((B,), np.bool_)
    if cancel is not None:
        c[np.asarray(list(cancel), np.int64)] = True
    return DecodeInput(n_steps=_put_replicated(mesh, np.asarray(n_steps, np.int32)),
                       cancel=_put_replicated(mesh, c),
                       lanes=_put_replicated(mesh, np.asarray(lanes, np.int32)))


def make_spec_decode_input(mesh, cfg, *, lanes, n_rounds: int, cancel=None) -> SpecDecodeInput:
    B = cfg.runtime.batch_lanes
    c = np.zeros((B,), np.bool_)
    if cancel is not None:
        c[np.asarray(list(cancel), np.int64)] = True
    return SpecDecodeInput(n_rounds=_put_replicated(mesh, np.asarray(n_rounds, np.int32)),
                           cancel=_put_replicated(mesh, c),
                           lanes=_put_replicated(mesh, np.asarray(lanes, np.int32)))


def _sds(mesh, shape, dtype):
    return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, P()))


def abstract_prefill_input(cfg, mesh, cp: int) -> PrefillInput:
    kw = {k: _sds(mesh, (), v) for k, v in PREFILL_FIELDS.items()}
    return PrefillInput(tokens=_sds(mesh, (cp,), np.int32), **kw)


def abstract_decode_input(cfg, mesh, b: int) -> DecodeInput:
    return DecodeInput(n_steps=_sds(mesh, (), np.int32), cancel=_sds(mesh, (cfg.runtime.batch_lanes,), np.bool_),
                       lanes=_sds(mesh, (b,), np.int32))


def abstract_spec_input(cfg, mesh, b: int) -> SpecDecodeInput:
    return SpecDecodeInput(n_rounds=_sds(mesh, (), np.int32),
                           cancel=_sds(mesh, (cfg.runtime.batch_lanes,), np.bool_), lanes=_sds(mesh, (b,), np.int32))


def startup_program_keys(cfg) -> list[list]:
    """[kind, arg] keys of the set `Programs.compile_startup` compiles: decode[b] per bucket, prefill[chunks[0]]."""
    rt = cfg.runtime
    return [["decode", int(b)] for b in rt.decode_lane_buckets] + [["prefill", int(rt.prefill_chunks[0])]]


def abstract_weights_state(cfg, mesh) -> tuple[Any, DecodeState]:
    """Abstract (weights, state) ShapeDtypeStructs of the real model with the production shardings (no device
    memory): what `load_weights` and `init_state` return, for compiling before / during the load (audit #8)."""
    from jax.sharding import PartitionSpec as _P
    from ergo_tpu.cache import kv as kvc
    from ergo_tpu.model.weights import weight_shapes, weight_specs

    def sds_tree(shapes, specs):
        sp = jax.tree_util.tree_leaves(specs, is_leaf=lambda x: isinstance(x, _P))
        sh, tdef = jax.tree_util.tree_flatten(shapes)
        return jax.tree_util.tree_unflatten(
            tdef, [jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=NamedSharding(mesh, p)) for s, p in zip(sh, sp)])
    w = sds_tree(weight_shapes(cfg), weight_specs(cfg))
    kv = sds_tree(kvc.kv_shapes(cfg), kvc.kv_specs(cfg))
    r = lambda dt: _sds(mesh, (cfg.runtime.batch_lanes,), dt)  # noqa: E731
    state = DecodeState(kv=kv, pos=r(np.int32), last_token=r(np.int32), live=r(np.bool_), generated=r(np.int32),
                        max_new=r(np.int32), temperature=r(np.float32), top_p=r(np.float32), seed=r(np.uint32),
                        thinking=r(np.bool_), think_len=r(np.int32))
    return w, state


def lowered_program_text(cfg, mesh, kind: str, arg: int | None = None, *, platforms=None) -> str:
    """LOWERED text of production program `kind` (ROUNDING_KINDS; arg = Cp for prefill / score, b for decode; default
    the first chunk / smallest bucket) from abstract weights and state (no device memory, spec off). `platforms`
    (e.g. ("tpu",), with the Mosaic registry patch kernels.mxfp4.kernel.tpu_v4_info active) lowers for another
    platform from this host (scripts/tpu/lower_real.py)."""
    if spec_on(cfg):
        raise ValueError("lowered_program_text: spec-off programs only")
    progs = build_programs(cfg, mesh, np.zeros(cfg.model.vocab_size, bool), admit=False)
    w, st = abstract_weights_state(cfg, mesh)
    rt = cfg.runtime
    if kind == "prefill":
        cp = int(arg or rt.prefill_chunks[0])
        p, args = progs.prefill[cp], (w, st, abstract_prefill_input(cfg, mesh, cp))
    elif kind == "decode":
        b = int(arg or min(rt.decode_lane_buckets))
        p, args = progs.decode[b], (w, st, abstract_decode_input(cfg, mesh, b))
    elif kind == "score":
        cp = int(arg or rt.prefill_chunks[0])
        p, args = progs.score[cp], (w, st, abstract_prefill_input(cfg, mesh, cp), _sds(mesh, (cp,), np.int32))
    elif kind == "check_replicas":
        p, args = progs.check_replicas, (w, st)
    else:
        raise ValueError(f"kind {kind!r} not in {ROUNDING_KINDS}")
    traced = p.jitted.trace(*args, p.consts)
    return (traced.lower(lowering_platforms=tuple(platforms)) if platforms else traced.lower()).as_text()


def rounding_series(cfg, mesh, kind: str, arg: int | None = None, *, n_max: int = 4, platforms=None,
                    signature: str | None = None) -> dict:
    """Lowered reduce-precision counts of program `kind` at 1..n_max layers -> per-layer-kind increments (the
    ROUNDING_PINS row of (kind, signature, mxfp8_act)), consistency across layers of one kind, and the pinned row."""
    counts = []
    for n in range(1, min(n_max, cfg.num_layers) + 1):
        c = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, num_layers_override=n))
        from ergo_tpu.runtime.hlo_checks import count_lowered_rounding
        counts.append(count_lowered_rounding(lowered_program_text(c, mesh, kind, arg, platforms=platforms)))
    kinds = [_layer_kind(cfg.model, i) for i in range(len(counts))]
    per_kind = {"base+" + kinds[0]: counts[0]}
    clash = []
    for i in range(1, len(counts)):
        d = counts[i] - counts[i - 1]
        if per_kind.setdefault(kinds[i], d) != d:
            clash.append(f"layer {i} ({kinds[i]}) adds {d}, an earlier layer of that kind {per_kind[kinds[i]]}")
    sig = signature or rounding_signature(cfg)
    key = rounding_key(cfg, kind, sig)
    pinned = ROUNDING_PINS.get(key)
    return {"key": list(key), "arg": arg, "lowered_counts": counts, "per_kind": per_kind, "pinned": pinned,
            "inconsistent": clash, "ok": None if pinned is None else (pinned == per_kind and not clash)}


def abstract_like(tree):
    """ShapeDtypeStruct tree (shape, dtype, sharding) of a tree of concrete arrays."""
    return jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), tree)


def abstract_mismatches(abstract, concrete, label: str, limit: int = 8) -> list[str]:
    """Where a concrete tree differs from the abstract one a program was compiled against (tree structure, shape,
    dtype, weak type, sharding). An AOT executable called with such an argument raises, so any entry here means the
    abstract compile cannot be used. [] = every leaf matches."""
    a_leaves, a_def = jax.tree_util.tree_flatten_with_path(abstract)
    c_leaves, c_def = jax.tree_util.tree_flatten_with_path(concrete)
    if a_def != c_def:
        return [f"{label}: tree structure differs ({a_def.num_leaves} abstract leaves, {c_def.num_leaves} concrete)"]
    out = []
    for (path, a), (_, c) in zip(a_leaves, c_leaves):
        where = f"{label}{jax.tree_util.keystr(path)}"
        if tuple(a.shape) != tuple(c.shape) or np.dtype(a.dtype) != np.dtype(c.dtype):
            out.append(f"{where}: {tuple(c.shape)} {np.dtype(c.dtype)} != abstract {tuple(a.shape)} "
                       f"{np.dtype(a.dtype)}")
        elif bool(getattr(a, "weak_type", False)) != bool(getattr(c, "weak_type", False)):
            out.append(f"{where}: weak_type differs")
        else:
            sa, sc = getattr(a, "sharding", None), getattr(c, "sharding", None)
            if sa is None or sc is None or not sa.is_equivalent_to(sc, len(a.shape)):
                out.append(f"{where}: sharding {sc} != abstract {sa}")
        if len(out) >= limit:
            break
    return out


def make_sampler_consts(cfg, mesh, special_mask: np.ndarray | None) -> SamplerConsts:
    """bool [V] (True = special, ctrl2 excluded by the producer) -> P(CHIP)-sharded consts."""
    V = cfg.model.vocab_size
    m = np.zeros((V,), np.bool_) if special_mask is None else np.asarray(special_mask, np.bool_)
    if m.shape != (V,):
        raise ValueError(f"special_mask shape {m.shape} != ({V},)")
    sh = NamedSharding(mesh, P(CHIP))
    return SamplerConsts(special_mask=jax.make_array_from_callback(m.shape, sh, lambda idx: m[idx]))


# ---------------------------------------------------------------------------------------------- helpers
def _squeeze(tree):
    return jax.tree_util.tree_map(lambda x: x[0], tree)


def _unsqueeze(tree):
    return jax.tree_util.tree_map(lambda x: x[None], tree)


def _is_stop(tok):
    s = jnp.zeros(tok.shape, jnp.bool_)
    for i in STOP_IDS:
        s = s | (tok == i)
    return s


def _bits_checksum(h) -> jax.Array:
    """Wrapping int32 sum of the f32 bit patterns."""
    return jnp.sum(lax.bitcast_convert_type(h.astype(jnp.float32), jnp.int32), dtype=jnp.int32)


def _values_ok(cfg, h, logits, live=None) -> jax.Array:
    """bool scalar (this chip): final hidden rows `h` [T, H] finite with |h| <= runtime.health_max_abs_hidden and the
    local logits [T, V/C] finite with |logit| <= runtime.health_max_abs_logit; rows with live=False are ignored.

    Audit 2026-12-03 #3 (PB serving-api-engine/015, DONT-REPEAT #16): replica agreement alone passes a NaN or a
    garbage value that every chip computes identically. Element-wise `|x| <= bound` (bound clamped to the f32 max) is
    False for NaN and +-inf, so this does not depend on how a max-reduction treats NaN; a few fused element-wise ops
    and one AND-reduction per tensor, no collective."""
    rt = cfg.runtime
    fmax = float(np.finfo(np.float32).max)
    bh = jnp.float32(min(float(getattr(rt, "health_max_abs_hidden", 1e6)), fmax))
    bl = jnp.float32(min(float(getattr(rt, "health_max_abs_logit", 1e6)), fmax))
    ah = jnp.abs(h.astype(jnp.float32)) <= bh
    al = jnp.abs(logits.astype(jnp.float32)) <= bl
    if live is not None:
        ah = ah | ~live[:, None]
        al = al | ~live[:, None]
    return jnp.all(ah) & jnp.all(al)


def _health(values: jax.Array, perturb_chip: int | None, ok: jax.Array | None = None) -> jax.Array:
    """One collective: pmax over CHIP of [v, -v]; healthy iff max == min element-wise on every chip (replica
    agreement) AND the chip-min of `ok` (the value check, `_values_ok`, appended to the same vector: no extra
    collective) is 1. Agreement alone is not health: the same NaN on all chips agrees (audit #3)."""
    v = values.astype(jnp.int32).reshape(-1)
    if ok is not None:
        v = jnp.concatenate([v, ok.astype(jnp.int32).reshape(1)])
    if perturb_chip is not None:   # test hook: corrupt one replica's checksum
        v = v + (smp.chip_index() == perturb_chip).astype(jnp.int32)
    n = v.shape[0]
    m = lax.pmax(jnp.concatenate([v, -v]), CHIP)
    agree = jnp.all(m[:n] == -m[n:])
    if ok is None:
        return agree
    return agree & (-m[2 * n - 1] == 1)        # min over chips of ok == 1


# ---------------------------------------------------------------------------------------------- bodies
def _split_w(cfg, w):
    """(target weights, draft weights | None): spec programs take SpecWeights(target, draft)."""
    if spec_on(cfg):
        return w.target, w.draft
    return w, None


def _draft_kw(cfg) -> dict:
    """Numerics mode + G-S0 variant of the production draft (spec/draft.py)."""
    from ergo_tpu.spec.draft import variant_of
    return {"mode": "bf16", "var": variant_of(cfg)}


def _prefill_layers(cfg, model, wl, dw, state, kv, h, inp):
    """decoder_layers_prefill; with spec, also the taps -> draft context of the chunk's valid rows (§2)."""
    if dw is None:
        kv, h = model.decoder_layers_prefill(cfg, wl, kv, h, inp.lane, inp.start, inp.n_valid)
        return kv, h, {}
    from ergo_tpu.spec.draft import context_update_prefill
    kv, h, aux = model.decoder_layers_prefill(cfg, wl, kv, h, inp.lane, inp.start, inp.n_valid,
                                              tap_layers=cfg.spec.target_layer_ids)
    dkv = context_update_prefill(cfg, dw, (wl.rope_cos, wl.rope_sin), state.dkv, aux, inp.lane, inp.start,
                                 inp.n_valid, **_draft_kw(cfg))
    return kv, h, {"dkv": dkv}


def _prefill_body(cfg, model, w, state: DecodeState, inp: PrefillInput, consts, *, perturb_chip=None):
    w, dw = _split_w(cfg, w)
    wl = model.local_view(w)
    kv = _squeeze(state.kv)
    h = model.embed_prefill(cfg, wl, inp.tokens)
    kv, h, extra = _prefill_layers(cfg, model, wl, dw, state, kv, h, inp)
    row = model.gather_row(cfg, h, inp.n_valid - 1)                          # [1, H] replicated
    logits = model.final_logits(cfg, wl, row)                                 # [1, V/C]
    lane_p = smp.LaneParams(temperature=inp.temperature[None], top_p=inp.top_p[None], seed=inp.seed[None],
                            thinking=inp.thinking_open[None], think_len=jnp.zeros((1,), jnp.int32))
    key_pos = (inp.start + inp.n_valid - 1)[None]
    tok = smp.sample(logits, consts, lane_p, key_pos, cfg=cfg)[0]
    pos_new = inp.start + inp.n_valid
    stop = _is_stop(tok)
    length = ~stop & ((inp.max_new <= 1) | (pos_new >= cfg.runtime.max_seq))
    finished = stop | length
    reason = jnp.where(stop, FINISH_STOP, jnp.where(length, FINISH_LENGTH, FINISH_NONE)).astype(jnp.int32)
    th, tl = smp.update_thinking(inp.thinking_open, jnp.int32(0), tok)
    f = inp.finalize
    lane = inp.lane

    def upd(arr, val):
        return arr.at[lane].set(jnp.where(f, jnp.asarray(val, arr.dtype), arr[lane]))

    new_state = DecodeState(
        kv=_unsqueeze(kv), pos=upd(state.pos, pos_new), last_token=upd(state.last_token, tok),
        live=upd(state.live, ~finished), generated=upd(state.generated, 1), max_new=upd(state.max_new, inp.max_new),
        temperature=upd(state.temperature, inp.temperature), top_p=upd(state.top_p, inp.top_p),
        seed=upd(state.seed, inp.seed), thinking=upd(state.thinking, th), think_len=upd(state.think_len, tl),
        **extra)
    health = _health(jnp.stack([tok, _bits_checksum(row)]), perturb_chip, _values_ok(cfg, row, logits))
    out = PrefillOutput(token=tok, finished=finished & f, finish_reason=jnp.where(f, reason, 0), health=health)
    return new_state, out


def _lanes_inv_kw(cfg, b: int, lanes, identity: bool = False) -> dict:
    """kernels.kv_take_fast (audit 2026-12-03 #7): {"lanes_inv": inverse of `lanes`} for a program whose b lanes are
    every lane (b == batch_lanes: the engine sends live + free lanes, all distinct, so a permutation; check_replicas:
    `identity`, lanes = arange(B)), else {} (the production model call). Loop-invariant: built once per call, outside
    the decode while_loop."""
    B = cfg.runtime.batch_lanes
    if not bool(getattr(cfg.runtime.kernels, "kv_take_fast", False)) or int(b) != B:
        return {}
    if identity:
        return {"lanes_inv": lanes}
    return {"lanes_inv": jnp.zeros((B,), jnp.int32).at[lanes].set(jnp.arange(B, dtype=jnp.int32), mode="drop")}


def _decode_body(cfg, model, b: int, w, state: DecodeState, inp: DecodeInput, consts, *, perturb_chip=None,
                 route_log: bool = False, probe_logits: bool = False, qdq_probe: dict | None = None):
    """`route_log` (static, GATE-ONLY: scripts/tpu/route_stats.py; False in every production program, whose HLO is
    then unchanged): also return the router top-K ids of every MoE layer at every step, int32 [N, L_moe, b, K]
    (forward.route_tap, the same math as moe.route; LOGICAL expert ids whatever runtime.expert_placement is).
    `probe_logits` (static, GATE-ONLY: the G-S5 law test, build_programs(probe_logits=True); False in every production
    program): also return the probe rows of the first TWO steps (GATES v2.10): {"vl": the raw logits each step sampled
    from, f32 [b, 2, V/C] local (P(None, None, CHIP): global [b, 2, V]), "ck": a wrapping int32 bit checksum of each of
    those local rows, [b, 2] local (P(None, CHIP): global [b, 2 C], chip-major)}, so the gate judges the sampled tokens
    against the law of the very program that drew them (y_1 and y_2 | y_1) and checks seed-independence on every seed
    without reading [V] per seed. No collective is added.
    `qdq_probe` (static, GATE-ONLY: scripts/tpu/mxfp8_probe.py; None in every production program): {"other": bool};
    also return the per-step per-MoE-layer row checksums and step-0 full arrays of runtime/mxfp8_probe.py (the MoE
    input qdq sides, C2 payload, outputs) as a third output. No collective is added."""
    rt = cfg.runtime
    B, N = rt.batch_lanes, rt.decode_steps_per_call
    w, dw = _split_w(cfg, w)
    if route_log and dw is not None:
        raise ValueError("route_log is not supported with spec decoding weights")
    if route_log and probe_logits:
        raise ValueError("route_log and probe_logits are exclusive")
    if qdq_probe is not None and (route_log or probe_logits or dw is not None):
        raise ValueError("qdq_probe is exclusive with route_log / probe_logits / spec decoding weights")
    moe_layers = [i for i in range(cfg.num_layers) if cfg.model.is_moe(i)] if route_log else []
    wl = model.local_view(w)
    lanes = inp.lanes
    cancel_now = inp.cancel & state.live
    live_B = state.live & ~inp.cancel
    fin_B = cancel_now
    reason_B = jnp.where(cancel_now, FINISH_CANCELLED, FINISH_NONE).astype(jnp.int32)

    g = lambda a: jnp.take(a, lanes, axis=0)  # noqa: E731
    max_new, temp, top_p, seed = g(state.max_new), g(state.temperature), g(state.top_p), g(state.seed)
    carry0 = dict(step=jnp.int32(0), kv=_squeeze(state.kv), tok=g(state.last_token), pos=g(state.pos),
                  live=g(live_B), gen=g(state.generated), thinking=g(state.thinking), tl=g(state.think_len),
                  out=jnp.full((b, N), -1, jnp.int32), counts=jnp.zeros((b,), jnp.int32),
                  fin=jnp.zeros((b,), jnp.bool_), reason=jnp.zeros((b,), jnp.int32), chk=jnp.int32(0),
                  ok=jnp.bool_(True))
    if dw is not None:
        carry0["dkv"] = state.dkv
    if route_log:
        carry0["ridx"] = jnp.zeros((N, len(moe_layers), b, cfg.model.num_experts_per_tok), jnp.int32)
    if probe_logits:
        carry0["probe"] = _probe_init(cfg, b)
    if qdq_probe is not None:
        from ergo_tpu.runtime import mxfp8_probe as qp
        q_other, q_layers = bool(qdq_probe.get("other", True)), qp.moe_layers(cfg)
        carry0["qprobe"] = qp.init(cfg, b, q_other)
    n_steps = jnp.minimum(inp.n_steps, N)
    lkw = _lanes_inv_kw(cfg, b, lanes)

    def cond(c):
        return (c["step"] < n_steps) & jnp.any(c["live"])

    def body(c):
        live = c["live"]
        h = model.embed_decode(cfg, wl, c["tok"])
        extra = {}
        if route_log:
            rtaps: dict = {}
            kv, h = model.decoder_layers_decode(cfg, wl, c["kv"], h, lanes, c["pos"], live, route_taps=rtaps, **lkw)
            ri = jnp.stack([rtaps[i]["idx"].astype(jnp.int32) for i in moe_layers])         # [L_moe, b, K]
            extra["ridx"] = lax.dynamic_update_slice_in_dim(c["ridx"], ri[None], c["step"], axis=0)
        elif qdq_probe is not None:
            qt: dict = {"other": q_other}
            kv, h = model.decoder_layers_decode(cfg, wl, c["kv"], h, lanes, c["pos"], live, qdq_taps=qt, **lkw)
            extra["qprobe"] = qp.put(c["qprobe"], c["step"], qt, q_layers, b)
        elif dw is None:
            kv, h = model.decoder_layers_decode(cfg, wl, c["kv"], h, lanes, c["pos"], live, **lkw)
        else:      # §2: the step's row also writes its draft context at (lane, pos)
            from ergo_tpu.spec.draft import context_update_decode
            kv, h, aux = model.decoder_layers_decode(cfg, wl, c["kv"], h, lanes, c["pos"], live,
                                                     tap_layers=cfg.spec.target_layer_ids, **lkw)
            extra["dkv"] = context_update_decode(cfg, dw, (wl.rope_cos, wl.rope_sin), c["dkv"], aux, lanes,
                                                 c["pos"], live, **_draft_kw(cfg))
        logits = model.final_logits(cfg, wl, h)
        if probe_logits:
            extra["probe"] = _probe_put(c["probe"], c["step"], logits[:, None, :])
        lane_p = smp.LaneParams(temperature=temp, top_p=top_p, seed=seed, thinking=c["thinking"],
                                think_len=c["tl"])
        new = smp.sample(logits, consts, lane_p, c["pos"], cfg=cfg)
        out = lax.dynamic_update_slice_in_dim(c["out"], jnp.where(live, new, -1)[:, None], c["step"], axis=1)
        pos = c["pos"] + live.astype(jnp.int32)
        gen = c["gen"] + live.astype(jnp.int32)
        th, tl = smp.update_thinking(c["thinking"], c["tl"], new)
        stop = live & _is_stop(new)
        length = live & ~stop & ((gen >= max_new) | (pos >= rt.max_seq))
        chk = c["chk"] + _bits_checksum(jnp.where(live[:, None], h, 0.0))
        ok = c["ok"] & _values_ok(cfg, h, logits, live)
        return dict(step=c["step"] + 1, kv=kv, tok=jnp.where(live, new, c["tok"]), pos=pos, live=live & ~(stop | length),
                    gen=gen, thinking=jnp.where(live, th, c["thinking"]), tl=jnp.where(live, tl, c["tl"]), out=out,
                    counts=c["counts"] + live.astype(jnp.int32), fin=c["fin"] | stop | length,
                    reason=jnp.where(stop, FINISH_STOP, jnp.where(length, FINISH_LENGTH, c["reason"])), chk=chk,
                    ok=ok, **extra)

    c = lax.while_loop(cond, body, carry0)
    s = lambda a, v: a.at[lanes].set(v)  # noqa: E731
    new_state = DecodeState(
        kv=_unsqueeze(c["kv"]), pos=s(state.pos, c["pos"]), last_token=s(state.last_token, c["tok"]),
        live=s(live_B, c["live"]), generated=s(state.generated, c["gen"]), max_new=state.max_new,
        temperature=state.temperature, top_p=state.top_p, seed=state.seed,
        thinking=s(state.thinking, c["thinking"]), think_len=s(state.think_len, c["tl"]),
        **({"dkv": c["dkv"]} if dw is not None else {}))
    tokens_B = jnp.full((B, N), -1, jnp.int32).at[lanes].set(c["out"])
    counts_B = jnp.zeros((B,), jnp.int32).at[lanes].set(c["counts"])
    fin_lanes = c["fin"] | jnp.take(fin_B, lanes)
    reason_lanes = jnp.where(c["fin"], c["reason"], jnp.take(reason_B, lanes))
    fin_B = fin_B.at[lanes].set(fin_lanes)
    reason_B = reason_B.at[lanes].set(reason_lanes)
    health = _health(jnp.concatenate([c["out"].reshape(-1), c["chk"][None], c["step"][None]]), perturb_chip,
                     c["ok"])
    out = DecodeOutput(tokens=tokens_B, counts=counts_B, finished=fin_B, finish_reason=reason_B, health=health)
    if route_log:
        return new_state, out, c["ridx"]
    if probe_logits:
        return new_state, out, c["probe"]
    if qdq_probe is not None:
        return new_state, out, c["qprobe"]
    return new_state, out


def _probe_init(cfg, b: int) -> dict:
    """The G-S5 probe carry (GATE-ONLY): two logit rows per lane + their per-chip bit checksums."""
    return {"vl": jnp.zeros((b, 2, cfg.model.vocab_size // cfg.chips), jnp.float32),
            "ck": jnp.zeros((b, 2), jnp.int32)}


def _probe_put(pr: dict, slot, rows) -> dict:
    """pr with rows [b, n, V/C] written at slots slot, slot+1, .. (slots >= 2 dropped): slot = the decode step (one
    row) or 0 for the first spec round (verify rows 0 and 1; 2 = nothing written)."""
    rows = rows.astype(jnp.float32)[:, :2, :]
    ck = jnp.sum(lax.bitcast_convert_type(rows, jnp.int32), axis=-1, dtype=jnp.int32)       # [b, n]
    j = jnp.arange(2, dtype=jnp.int32)
    out = dict(pr)
    for r in range(rows.shape[1]):
        hit = j == slot + r
        out["vl"] = jnp.where(hit[None, :, None], rows[:, r:r + 1, :], out["vl"])
        out["ck"] = jnp.where(hit[None, :], ck[:, r:r + 1], out["ck"])
    return out


def _verify_row_temp(temp: jax.Array, R: int) -> jax.Array:
    """Per verify row temperature [b*R] of a sampling spec round: every row of a lane verifies at the lane's own
    temperature (the target law of block verification). A module function so the e2e test can swap in the
    "every sampling lane verifies at T 1" wiring mutant (tests/spec/test_spec_sampling.py)."""
    return jnp.repeat(temp, R).astype(jnp.float32)


def _spec_decode_body(cfg, model, b: int, w, state: DecodeState, inp: SpecDecodeInput, *rest, draft_hook=None,
                      perturb_chip=None, probe_logits: bool = False, probe_resample: bool = False,
                      probe_rounds: int = 0):
    """`spec_decode[b]` (SPEC-DECODE §3): up to `n_rounds` greedy rounds over b lanes in ONE lax.while_loop.

    Round: A draft (spec/draft.draft_round on the draft context < pos: K drafts); B verify = the ordinary decode layer
    path on R = K+1 rows per lane (row r: input x_r, position pos+r, lane repeated; rows past S_max neither write nor
    count), with the target taps; C accept (spec/verify.greedy_accept on the target_dist argmax of every row, the
    per-row strict-thinking masks of §6); D commit: emitted e_1..e_n (n = tau+1, cut at STOP / max_new / S_max as the
    ordinary decode), pos += n, gen += n, thinking scanned over the emitted tokens, the draft context of every valid
    row written at pos_old + r (rows past the accepted ones sit at positions >= pos' and are never read: §5).
    KV: no rollback; the target local ring needs `runtime.local_ring_slack >= K` (cache/kv.py; validate()).

    `rest` = (consts,) or, with a test-only static `draft_hook(drafts, lanes, tok, pos, arg) -> drafts`, (arg, consts).

    `spec.sampling` (S4, static): lanes with temperature > 0 draw their drafts by Gumbel-max from the Markov law Q
    (spec/markov.markov_sample) and accept by block verification (spec/verify.block_verify) on the verify rows' own
    target law (temperature, top_p, per-row strict-thinking masks: the target_dist of sample()); greedy lanes keep
    the greedy chain and accept. Keys spec_keys(seed, gen at round start, purpose). Output `residual_fallback` [B]:
    rounds whose correction came from P_{tau+1} because rho_tau = 0 (§6; expected 0). A draft hook replaces the
    drafts of every lane: with sampling lanes the drafts no longer follow Q (tests use the hook on greedy lanes only).

    `probe_logits` (static, GATE-ONLY: the G-S5 law test, build_programs(probe_logits=True); False in every
    production program, whose HLO is then unchanged): also return the probe rows of verify rows 0 and 1 of the FIRST
    round (the rows whose target laws the round's first emitted token and, when tau >= 1, its second follow; GATES
    v2.10): {"vl" f32 [b, 2, V] (P(None, None, CHIP)), "ck" [b, 2 C] (P(None, CHIP)), "drafts" int32 [b, K] (the
    first round's drafts, replicated)} and, with `spec.sampling`, the draft law of d_1 (the residual test of GATES
    v2.10 (h)): "qz" f32 [b, V] (P(None, CHIP); Q_1 = softmax(qz), the local z = draft logits / T of the first Markov
    step) and "qck" [b, C] (its per-chip bit checksum). No collective is added.
    `probe_resample` (static, GATE-ONLY, needs probe_logits): the G-S5 device power control's mutant, block_verify
    with resample=True (the correction drawn from P_{tau+1} instead of the residual: the textbook lossy verifier).

    `probe_rounds` P (static, GATE-ONLY: variant_parity spec mode, build_programs(probe_rounds=P); 0 in every
    production program, whose HLO is then unchanged): also return, for the first P rounds of the call, the raw verify
    logits of EVERY row 0..K, f32 [P, b, R, V/C] local (P(None, None, None, CHIP): [P, b, R, V]), the drafts int32
    [P, b, K] and the accepted count tau int32 [P, b] (-1: round not run / lane not live).

    Output order: (new_state, out[, probe dict if probe_logits][, pvl, pdr, ptau if probe_rounds]); with every probe
    off the return is (new_state, out) and the program is the production one.
    """
    from ergo_tpu.spec import verify as SV
    from ergo_tpu.spec.draft import context_update_decode, draft_round
    if draft_hook is None:
        (consts,) = rest
        hook_arg = None
    else:
        hook_arg, consts = rest
    rt, sp = cfg.runtime, cfg.spec
    K = int(sp.k)
    R = K + 1
    sampling = bool(getattr(sp, "sampling", False))
    B, S = rt.batch_lanes, rt.max_seq
    n_out = int(sp.rounds_per_call) * R
    w, dw = _split_w(cfg, w)
    wl = model.local_view(w)
    rope = (wl.rope_cos, wl.rope_sin)
    dkw = _draft_kw(cfg)
    taps = cfg.spec.target_layer_ids
    lanes = inp.lanes
    cancel_now = inp.cancel & state.live
    live_B = state.live & ~inp.cancel
    fin_B = cancel_now
    reason_B = jnp.where(cancel_now, FINISH_CANCELLED, FINISH_NONE).astype(jnp.int32)

    g = lambda a: jnp.take(a, lanes, axis=0)  # noqa: E731
    max_new, temp, top_p, seed = g(state.max_new), g(state.temperature), g(state.top_p), g(state.seed)
    carry0 = dict(rnd=jnp.int32(0), kv=_squeeze(state.kv), dkv=state.dkv, tok=g(state.last_token), pos=g(state.pos),
                  live=g(live_B), gen=g(state.generated), thinking=g(state.thinking), tl=g(state.think_len),
                  out=jnp.full((b, n_out), -1, jnp.int32), counts=jnp.zeros((b,), jnp.int32),
                  fin=jnp.zeros((b,), jnp.bool_), reason=jnp.zeros((b,), jnp.int32),
                  stats=jnp.zeros((b, R), jnp.int32), chk=jnp.int32(0))
    if sampling:
        carry0["fb"] = jnp.zeros((b,), jnp.int32)
    if probe_resample and not probe_logits:
        raise ValueError("probe_resample is a gate-only probe mutant: it needs probe_logits")
    if probe_logits:
        carry0["probe"] = dict(_probe_init(cfg, b), drafts=jnp.zeros((b, K), jnp.int32))
        if sampling:
            carry0["probe"].update(qz=jnp.zeros((b, cfg.model.vocab_size // cfg.chips), jnp.float32),
                                   qck=jnp.zeros((b, 1), jnp.int32))
    PR = int(probe_rounds)
    if PR:
        carry0["pvl"] = jnp.zeros((PR, b, R, cfg.model.vocab_size // cfg.chips), jnp.float32)
        carry0["pdr"] = jnp.zeros((PR, b, K), jnp.int32)
        carry0["ptau"] = jnp.full((PR, b), -1, jnp.int32)
    n_rounds = jnp.minimum(inp.n_rounds, int(sp.rounds_per_call))
    lanes_rows = jnp.repeat(lanes, R)                                          # lane-major rows [b*R]
    row_ids = jnp.arange(b, dtype=jnp.int32)

    def cond(c):
        return (c["rnd"] < n_rounds) & jnp.any(c["live"])

    def body(c):
        live, tok, pos, gen = c["live"], c["tok"], c["pos"], c["gen"]
        # A draft: K drafts from the draft context (keys < pos) + the query block
        if sampling:
            dr = draft_round(cfg, dw, wl.embed, wl.lm_head, rope, c["dkv"], lanes, tok, pos, K, **dkw, temp=temp,
                             keys=SV.spec_keys(seed, gen, SV.DRAFT, K))
        else:
            dr = draft_round(cfg, dw, wl.embed, wl.lm_head, rope, c["dkv"], lanes, tok, pos, K, **dkw)
        drafts = dr["drafts"]
        if draft_hook is not None:
            drafts = draft_hook(drafts, lanes, tok, pos, hook_arg)
        drafts = drafts.astype(jnp.int32)
        # B verify: R rows per lane through the ordinary decode layer path
        rpos, rvalid = SV.row_positions(pos, live, K, S)                       # [b, R]
        x = jnp.concatenate([tok[:, None], drafts], axis=1)                    # [b, R]
        pos_rows, valid_rows = rpos.reshape(-1), rvalid.reshape(-1)
        h = model.embed_decode(cfg, wl, x.reshape(-1))
        kv, h, aux = model.decoder_layers_decode(cfg, wl, c["kv"], h, lanes_rows, pos_rows, valid_rows,
                                                 tap_layers=taps)
        logits = model.final_logits(cfg, wl, h)                                # [b*R, V/C]
        th_r, tl_r = SV.row_thinking(c["thinking"], c["tl"], drafts)           # [b, R]
        row_temp = _verify_row_temp(temp, R) if sampling else jnp.zeros((b * R,), jnp.float32)
        lane_p = smp.LaneParams(temperature=row_temp, top_p=jnp.repeat(top_p, R),
                                seed=jnp.repeat(seed, R), thinking=th_r.reshape(-1), think_len=tl_r.reshape(-1))
        td = smp.target_dist(logits, consts, lane_p, cfg=cfg)
        target = td.greedy.reshape(b, R)
        # C accept (greedy)
        tau = SV.greedy_accept(drafts, target, rvalid)
        e = SV.emitted(drafts, target, tau)
        extra = {}
        if probe_logits:
            first = c["rnd"] == 0
            pr = _probe_put({k_: c["probe"][k_] for k_ in ("vl", "ck")}, jnp.where(first, 0, 2),
                            logits.reshape(b, R, -1)[:, :2, :])
            extra["probe"] = dict(pr, drafts=jnp.where(first, drafts, c["probe"]["drafts"]))
            if sampling:      # Q_1's local z (temperature-scaled draft logits of d_1) + its per-chip checksum
                qz1 = dr["qz"][:, 0, :].astype(jnp.float32)
                qck = jnp.sum(lax.bitcast_convert_type(qz1, jnp.int32), axis=-1, dtype=jnp.int32)[:, None]
                extra["probe"].update(qz=jnp.where(first, qz1, c["probe"]["qz"]),
                                      qck=jnp.where(first, qck, c["probe"]["qck"]))
        if PR:
            on = c["rnd"] < PR
            ri = jnp.minimum(c["rnd"], PR - 1)
            extra["pvl"] = c["pvl"].at[ri].set(jnp.where(on, logits.reshape(b, R, -1).astype(jnp.float32),
                                                         c["pvl"][ri]))
            extra["pdr"] = c["pdr"].at[ri].set(jnp.where(on, drafts, c["pdr"][ri]))
        if sampling:          # C accept (sampling lanes): block verification on the rows' own target law (§6)
            bv = SV.block_verify(cfg, td, lane_p, drafts, {k_: dr[k_] for k_ in ("qz", "qlse", "logq")}, rvalid,
                                 SV.spec_keys(seed, gen, SV.UNIFORM, R), SV.spec_keys(seed, gen, SV.RESIDUAL, R),
                                 SV.spec_keys(seed, gen, SV.PDRAW, R),
                                 **({"resample": True} if probe_resample else {}))   # gate-only mutant (G-S5 (g))
            samp = temp > 0
            tau = jnp.where(samp, bv["tau"], tau)
            e = jnp.where(samp[:, None], SV.sampled_emitted(drafts, bv["tau"], bv["c"]), e)
            extra["fb"] = c["fb"] + (live & samp & bv["fallback"]).astype(jnp.int32)
        n = jnp.where(live, tau + 1, 0).astype(jnp.int32)
        if PR:
            extra["ptau"] = c["ptau"].at[ri].set(jnp.where(on, jnp.where(live, tau, -1).astype(jnp.int32),
                                                           c["ptau"][ri]))
        n_f, stop, length = SV.commit_cut(e, n, gen, pos, max_new, S)
        # D commit
        j = jnp.arange(R, dtype=jnp.int32)[None, :]
        col = jnp.where(j < n_f[:, None], c["counts"][:, None] + j, n_out)    # n_out = out of range -> dropped
        out = c["out"].at[jnp.broadcast_to(row_ids[:, None], (b, R)), col].set(e, mode="drop")
        last = jnp.take_along_axis(e, jnp.maximum(n_f - 1, 0)[:, None], axis=1)[:, 0]
        th, tl = SV.scan_thinking(c["thinking"], c["tl"], e, n_f)
        stats = c["stats"].at[row_ids, tau].add(live.astype(jnp.int32))
        dkv = context_update_decode(cfg, dw, rope, c["dkv"], aux, lanes_rows, pos_rows, valid_rows, **dkw)
        chk = c["chk"] + _bits_checksum(jnp.where(valid_rows[:, None], h, 0.0))
        return dict(rnd=c["rnd"] + 1, kv=kv, dkv=dkv, tok=jnp.where(live, last, tok), pos=pos + n_f,
                    live=live & ~(stop | length), gen=gen + n_f, thinking=jnp.where(live, th, c["thinking"]),
                    tl=jnp.where(live, tl, c["tl"]), out=out, counts=c["counts"] + n_f, fin=c["fin"] | stop | length,
                    reason=jnp.where(stop, FINISH_STOP, jnp.where(length, FINISH_LENGTH, c["reason"])),
                    stats=stats, chk=chk, **extra)

    c = lax.while_loop(cond, body, carry0)
    s = lambda a, v: a.at[lanes].set(v)  # noqa: E731
    new_state = DecodeState(
        kv=_unsqueeze(c["kv"]), pos=s(state.pos, c["pos"]), last_token=s(state.last_token, c["tok"]),
        live=s(live_B, c["live"]), generated=s(state.generated, c["gen"]), max_new=state.max_new,
        temperature=state.temperature, top_p=state.top_p, seed=state.seed,
        thinking=s(state.thinking, c["thinking"]), think_len=s(state.think_len, c["tl"]), dkv=c["dkv"])
    tokens_B = jnp.full((B, n_out), -1, jnp.int32).at[lanes].set(c["out"])
    counts_B = jnp.zeros((B,), jnp.int32).at[lanes].set(c["counts"])
    stats_B = jnp.zeros((B, R), jnp.int32).at[lanes].set(c["stats"])
    fin_lanes = c["fin"] | jnp.take(fin_B, lanes)
    reason_lanes = jnp.where(c["fin"], c["reason"], jnp.take(reason_B, lanes))
    fin_B = fin_B.at[lanes].set(fin_lanes)
    reason_B = reason_B.at[lanes].set(reason_lanes)
    health = _health(jnp.concatenate([c["out"].reshape(-1), c["stats"].reshape(-1), c["chk"][None], c["rnd"][None]]),
                     perturb_chip)
    fb_B = jnp.zeros((B,), jnp.int32).at[lanes].set(c["fb"]) if sampling else None
    out = SpecDecodeOutput(tokens=tokens_B, counts=counts_B, finished=fin_B, finish_reason=reason_B, health=health,
                           spec_stats=stats_B, rounds=c["rnd"], residual_fallback=fb_B)
    probes = ((c["probe"],) if probe_logits else ()) + ((c["pvl"], c["pdr"], c["ptau"]) if PR else ())
    if probes:
        return (new_state, out, *probes)
    return new_state, out


def _score_body(cfg, model, w, state: DecodeState, inp: PrefillInput, targets, consts):
    w, dw = _split_w(cfg, w)
    wl = model.local_view(w)
    kv = _squeeze(state.kv)
    h = model.embed_prefill(cfg, wl, inp.tokens)
    kv, h, extra = _prefill_layers(cfg, model, wl, dw, state, kv, h, inp)
    hf = lax.all_gather(h, CHIP, axis=0, tiled=True)                         # [Cp, H]
    logits = model.final_logits(cfg, wl, hf).astype(jnp.float32)              # [Cp, V/C]
    vc = logits.shape[-1]
    off = smp.chip_index().astype(jnp.int32) * vc
    lse_loc = jax.nn.logsumexp(logits, axis=-1)
    mx = jnp.max(logits, axis=-1)
    am = jnp.argmax(logits, axis=-1).astype(jnp.int32) + off
    gath = lax.all_gather(jnp.stack([lse_loc, mx, am.astype(jnp.float32)], -1), CHIP, axis=0)   # [C, Cp, 3]
    lse = jax.nn.logsumexp(gath[..., 0], axis=0)
    best = jnp.argmax(gath[..., 1], axis=0)                                   # first max -> lowest id
    amax = jnp.take_along_axis(gath[..., 2], best[None], axis=0)[0].astype(jnp.int32)
    amax_v = jnp.take_along_axis(gath[..., 1], best[None], axis=0)[0]
    loc = targets - off
    own = (loc >= 0) & (loc < vc)
    tl = jnp.where(own, jnp.take_along_axis(logits, jnp.clip(loc, 0, vc - 1)[:, None], axis=-1)[:, 0], 0.0)
    tlog = lax.psum(tl, CHIP)
    new_state = dataclasses.replace(state, kv=_unsqueeze(kv), **extra)
    return new_state, ScoreOutput(target_logprob=tlog - lse, argmax=amax, argmax_logprob=amax_v - lse)


def _check_replicas_body(cfg, model, w, state: DecodeState):
    w, _ = _split_w(cfg, w)
    wl = model.local_view(w)
    B = cfg.runtime.batch_lanes
    lanes = jnp.arange(B, dtype=jnp.int32)
    h = model.embed_decode(cfg, wl, state.last_token)
    # compute mask all True (routing / MoE / attention run for every lane, so a diverged router shows in the
    # checksum: audit B4, live=False had no owned routes) and no cache write (static write=False: no scatter, so no
    # copy of the donated cache); the state is donated and returned unchanged: without donation the decode KV update
    # materialised a full copy of the cache (temp 4.4 GB/chip, admission refused on the real model, L3 #2)
    _, h = model.decoder_layers_decode(cfg, wl, _squeeze(state.kv), h, lanes, state.pos,
                                       jnp.ones_like(state.live), write=False, **_lanes_inv_kw(cfg, B, lanes, True))
    chk = lax.bitcast_convert_type(_bits_checksum(h), jnp.uint32)
    return state, lax.all_gather(chk, CHIP, axis=0)                           # uint32 [C], replicated


# ---------------------------------------------------------------------------------------------- build
def build_programs(cfg, mesh, consts, *, model=None, kv=None, receipts=None, admit: bool = True,
                   perturb_chip: int | None = None, spec_draft_hook=None, probe_logits: bool = False,
                   probe_resample: bool = False, probe_rounds: int = 0) -> Programs:
    """`consts`: SamplerConsts (device, P(CHIP)) or a numpy bool [V] special mask (sharded here).
    `model` / `kv`: injectable namespaces (defaults: groups B / D); tests pass a stub with the same signatures.
    `perturb_chip`: test hook, corrupts one replica's health vector.
    `spec_draft_hook` (TEST ONLY, G-S1 drafts random / oracle / always-wrong): static
    `fn(drafts, lanes, tok, pos, arg) -> drafts`; spec_decode programs then take one more replicated argument
    `arg` after the input: `prog(w, state, inp, arg)`.
    `probe_logits` (GATE-ONLY, the G-S5 law test; never serves): decode[b] and spec_decode[b] return a third output,
    the probe dict (GATES v2.10): "vl" the raw logits of their first two steps / the first round's verify rows 0 and
    1, f32 [b, 2, V] sharded P(None, None, CHIP), "ck" per-chip int32 bit checksums of those rows [b, 2 C], and
    (spec) "drafts" [b, K] of the first round (host copy: `read_gathered`); no collective is added (the outputs stay
    vocab-sharded); with `spec.sampling` the spec probe also returns "qz" [b, V] / "qck" [b, C] (Q_1, the draft law
    of d_1: the residual test). `probe_resample` (GATE-ONLY, needs probe_logits; the G-S5 device power control):
    spec_decode's block verification draws the correction from P_{tau+1} (resample-on-reject mutant).
    `probe_rounds` P > 0 (GATE-ONLY, variant_parity spec mode; never serves): spec_decode[b] also returns the verify
    logits of rows 0..K of its first P rounds (f32 [P, b, K+1, V], P(None, None, None, CHIP)), their drafts [P, b, K]
    and tau [P, b] (replicated); decode[b] is unchanged. Both probes may be set: spec_decode then returns
    (state, out, probe dict, pvl, pdr, ptau) (probe_logits' output first)."""
    if probe_resample and not probe_logits:
        raise ValueError("probe_resample is a gate-only probe mutant: it needs probe_logits")
    real_model = model is None
    model = model or default_model()
    kvmod = kv or default_kv()

    def rk(kind: str) -> str | None:          # audit #13: the rounding pins describe the real model's programs only
        return kind if real_model else None

    if not isinstance(consts, SamplerConsts):
        consts = make_sampler_consts(cfg, mesh, consts)
    w_specs = model.weight_specs(cfg)
    if spec_on(cfg):
        from ergo_tpu.model.draft_weights import SpecWeights, draft_weight_specs
        w_specs = SpecWeights(target=w_specs, draft=draft_weight_specs(cfg))
    s_specs = state_specs(cfg, kvmod)
    c_specs = SamplerConsts(special_mask=P(CHIP))
    pin = PrefillInput(**{f.name: P() for f in dataclasses.fields(PrefillInput)})
    din = DecodeInput(n_steps=P(), cancel=P(), lanes=P())
    rep = P()

    def smap(body, in_specs, out_specs):
        return jax.shard_map(body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)

    def mk_prefill(cp: int) -> Program:
        out_specs = (s_specs, PrefillOutput(token=rep, finished=rep, finish_reason=rep, health=rep))
        body = functools.partial(_prefill_body, cfg, model, perturb_chip=perturb_chip)
        fn = jax.jit(smap(body, (w_specs, s_specs, pin, c_specs), out_specs), donate_argnums=(1,))
        return Program(f"prefill_{cp}", fn, consts, cfg, receipts, admit, rounding_kind=rk("prefill"))

    probe = ({"vl": P(None, None, CHIP), "ck": P(None, CHIP)},) if probe_logits else ()
    sprobe_d = {"vl": P(None, None, CHIP), "ck": P(None, CHIP), "drafts": P()}
    if spec_on(cfg) and getattr(cfg.spec, "sampling", False):
        sprobe_d.update(qz=P(None, CHIP), qck=P(None, CHIP))
    sprobe = (sprobe_d,) if probe_logits else ()
    pkw = {"probe_logits": True} if probe_logits else {}
    spkw = dict(pkw, probe_resample=True) if probe_resample else pkw
    psuf = ("_probe_resample" if probe_resample else "_probe") if probe_logits else ""

    def mk_decode(b: int) -> Program:
        out_specs = (s_specs, DecodeOutput(tokens=rep, counts=rep, finished=rep, finish_reason=rep, health=rep),
                     *probe)
        body = functools.partial(_decode_body, cfg, model, b, perturb_chip=perturb_chip, **pkw)
        fn = jax.jit(smap(body, (w_specs, s_specs, din, c_specs), out_specs), donate_argnums=(1,))
        return Program(f"decode_b{b}{psuf}", fn, consts, cfg, receipts, admit,
                       census=spec_census(cfg, "decode_spec", b), rounding_kind=rk("decode"))

    def mk_score(cp: int) -> Program:
        out_specs = (s_specs, ScoreOutput(target_logprob=rep, argmax=rep, argmax_logprob=rep))
        body = functools.partial(_score_body, cfg, model)
        fn = jax.jit(smap(body, (w_specs, s_specs, pin, rep, c_specs), out_specs), donate_argnums=(1,))
        return Program(f"score_{cp}", fn, consts, cfg, receipts, admit, rounding_kind=rk("score"))

    if int(probe_rounds) < 0:
        raise ValueError(f"probe_rounds must be >= 0, got {probe_rounds}")
    rprobe = (P(None, None, None, CHIP), rep, rep) if int(probe_rounds) else ()
    rkw = {"probe_rounds": int(probe_rounds)} if int(probe_rounds) else {}
    rsuf = f"_pr{int(probe_rounds)}" if int(probe_rounds) else ""

    def mk_spec_decode(b: int, cfg=cfg) -> Program:
        """spec_decode[b] at cfg.spec.k (a k_by_ctx program passes cfg with spec.k = its K; the launch K uses the
        build cfg itself, so an empty table leaves the single-K program unchanged)."""
        if not spec_on(cfg):
            raise ValueError("spec_decode needs cfg.spec.enabled")
        K = int(cfg.spec.k)
        samp = bool(getattr(cfg.spec, "sampling", False))
        out_specs = (s_specs, SpecDecodeOutput(tokens=rep, counts=rep, finished=rep, finish_reason=rep, health=rep,
                                               spec_stats=rep, rounds=rep, residual_fallback=rep if samp else None),
                     *sprobe, *rprobe)
        sin = SpecDecodeInput(n_rounds=P(), cancel=P(), lanes=P())
        body = functools.partial(_spec_decode_body, cfg, model, b, perturb_chip=perturb_chip,
                                 draft_hook=spec_draft_hook, **spkw, **rkw)
        ins = (w_specs, s_specs, sin, c_specs) if spec_draft_hook is None else (w_specs, s_specs, sin, rep, c_specs)
        fn = jax.jit(smap(body, ins, out_specs), donate_argnums=(1,))
        return Program(f"spec_decode_b{b}_k{K}{psuf}{rsuf}", fn, consts, cfg, receipts, admit,
                       census=spec_census(cfg, "spec_round", b))

    def _check(w, state, consts_):
        return _check_replicas_body(cfg, model, w, state)

    check_fn = jax.jit(smap(_check, (w_specs, s_specs, c_specs), (s_specs, rep)), donate_argnums=(1,))
    check = Program("check_replicas", check_fn, consts, cfg, receipts, admit, rounding_kind=rk("check_replicas"))

    kv_init = kvmod.init_kv
    B = cfg.runtime.batch_lanes
    state_sh = jax.tree_util.tree_map(lambda s: NamedSharding(mesh, s), s_specs, is_leaf=lambda x: isinstance(x, P))

    # ONE jit for the whole fresh state, built here (L5: building `jax.jit`s inside init_state retraced and
    # re-dispatched a backend compile on every reset: a live-compile alarm, fatal in serve mode after READY). The
    # KV module's own jit is traced inside it once.
    @functools.partial(jax.jit, out_shardings=state_sh)
    def _fresh_state() -> DecodeState:
        z = lambda dt: jnp.zeros((B,), dt)  # noqa: E731
        extra = {}
        if spec_on(cfg):
            from ergo_tpu.cache.draft_kv import init_draft_kv
            extra["dkv"] = init_draft_kv(cfg, mesh)
        return DecodeState(kv=kv_init(cfg, mesh), pos=z(jnp.int32), last_token=z(jnp.int32), live=z(jnp.bool_),
                           generated=z(jnp.int32), max_new=z(jnp.int32), temperature=z(jnp.float32),
                           top_p=z(jnp.float32), seed=z(jnp.uint32), thinking=z(jnp.bool_), think_len=z(jnp.int32),
                           **extra)

    def init_state() -> DecodeState:
        return _fresh_state()

    rt = cfg.runtime
    spec_k = None
    if spec_on(cfg):
        spec_k = {}
        pairs = set(cfg.spec.served_pairs())
        for k in cfg.spec.served_ks():
            if k != int(cfg.spec.k):
                cfg_k = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, k=int(k)))
                spec_k[k] = _LazyDict(functools.partial(mk_spec_decode, cfg=cfg_k),
                                      [b for b in cfg.spec.lane_buckets if (int(k), int(b)) in pairs])
    return Programs(init_state=init_state, prefill=_LazyDict(mk_prefill, rt.prefill_chunks),
                    decode=_LazyDict(mk_decode, rt.decode_lane_buckets), score=_LazyDict(mk_score),
                    check_replicas=check, mesh=mesh, cfg=cfg, state_specs=s_specs,
                    spec_decode=_LazyDict(mk_spec_decode, cfg.spec.lane_buckets) if spec_on(cfg) else None,
                    spec_decode_k=spec_k)


def read_replicated(x) -> np.ndarray:
    """Host copy of a replicated program output (rank 0 reads one addressable shard; DESIGN §6.5)."""
    return np.asarray(x.addressable_shards[0].data)


_GATHER: dict = {}


def read_gathered(x) -> np.ndarray:
    """Host copy of a SHARDED global array (the probe logits, P(None, CHIP)): directly when this process addresses
    every shard (CPU, one host), else through one jitted reshard to replicated (a collective: every rank calls it).
    Gate-only (G-S5); no production path reads a sharded output."""
    if getattr(x, "is_fully_addressable", True):
        return np.asarray(x)
    key = (x.sharding.mesh, tuple(x.shape), str(x.dtype))
    fn = _GATHER.get(key)
    if fn is None:
        fn = _GATHER[key] = jax.jit(lambda a: a, out_shardings=NamedSharding(x.sharding.mesh, P()))
    return read_replicated(fn(x))
