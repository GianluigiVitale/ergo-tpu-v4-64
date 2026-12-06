"""Decode state and program I/O dataclasses (group F, DESIGN §6.1). Every leaf except kv / dkv is replicated P()."""
from __future__ import annotations

import dataclasses

import jax

from ergo_tpu.cache.draft_kv import DraftKV
from ergo_tpu.cache.kv import KVCache

Array = jax.Array

FINISH_NONE, FINISH_STOP, FINISH_LENGTH, FINISH_CANCELLED = 0, 1, 2, 3


@dataclasses.dataclass(frozen=True)
class SamplerConsts:
    special_mask: Array   # bool [V] P(CHIP) -> local [V/C]; spm CONTROL+UNKNOWN except ctrl2


@dataclasses.dataclass(frozen=True)
class DecodeState:        # lane space B
    kv: KVCache
    pos: Array            # int32 [B] position of last_token (next KV write)
    last_token: Array     # int32 [B]
    live: Array           # bool [B]
    generated: Array      # int32 [B]
    max_new: Array        # int32 [B]
    temperature: Array    # f32 [B] 0 => greedy
    top_p: Array          # f32 [B]
    seed: Array           # uint32 [B]
    thinking: Array       # bool [B]
    think_len: Array      # int32 [B]
    dkv: DraftKV | tuple = ()   # SPEC-DECODE §7: draft context cache (cache/draft_kv.py), P(CHIP); () = spec off
    #                             (no leaves: spec-off programs are unchanged, tests/spec/test_spec_hlo_identity.py)


@dataclasses.dataclass(frozen=True)
class PrefillInput:
    lane: Array; tokens: Array; start: Array; n_valid: Array; finalize: Array
    max_new: Array; temperature: Array; top_p: Array; seed: Array
    thinking_open: Array  # set by the engine: prompt_ids[-1] == ctrl1


@dataclasses.dataclass(frozen=True)
class PrefillOutput:
    token: Array; finished: Array; finish_reason: Array; health: Array


@dataclasses.dataclass(frozen=True)
class DecodeInput:
    n_steps: Array        # int32 []
    cancel: Array         # bool [B]
    lanes: Array          # int32 [b] distinct state-lane ids (a spec verify repeats one lane over R rows at
    #                       distinct positions: the contract there is distinct (lane, position) pairs, §3)


@dataclasses.dataclass(frozen=True)
class DecodeOutput:
    tokens: Array         # int32 [B, N_max] (-1 = none)
    counts: Array         # int32 [B]
    finished: Array       # bool [B]
    finish_reason: Array  # int32 [B]
    health: Array         # bool []


@dataclasses.dataclass(frozen=True)
class SpecDecodeInput:    # SPEC-DECODE §3 / §7: {"op": "spec_decode", "b", "n_rounds", "lanes", "cancel"}
    n_rounds: Array       # int32 [] (<= spec.rounds_per_call)
    cancel: Array         # bool [B]
    lanes: Array          # int32 [b] distinct state-lane ids (each verify repeats its lane over K+1 rows)


@dataclasses.dataclass(frozen=True)
class SpecDecodeOutput:
    tokens: Array         # int32 [B, rounds_per_call * (K+1)] (-1 = none)
    counts: Array         # int32 [B]
    finished: Array       # bool [B]
    finish_reason: Array  # int32 [B]
    health: Array         # bool []
    spec_stats: Array     # int32 [B, K+1]: histogram of tau (accepted drafts per round) over the rounds the lane ran
    rounds: Array         # int32 [] rounds run in this call
    residual_fallback: Array | None = None   # int32 [B] (spec.sampling only, S4): rounds drawn from P (rho_tau = 0)


@dataclasses.dataclass(frozen=True)
class ScoreOutput:
    target_logprob: Array; argmax: Array; argmax_logprob: Array


for _cls in (SamplerConsts, DecodeState, PrefillInput, PrefillOutput, DecodeInput, DecodeOutput, SpecDecodeInput,
             SpecDecodeOutput, ScoreOutput):
    jax.tree_util.register_dataclass(_cls, data_fields=[f.name for f in dataclasses.fields(_cls)], meta_fields=[])
