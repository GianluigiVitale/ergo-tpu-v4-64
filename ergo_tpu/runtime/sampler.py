"""Distributed sampler inside shard_map (group F, DESIGN §6.3): strict-thinking mask, greedy via (max, id) all_gather,
top-p over C*k candidates (k = cfg.sample_candidates), Gumbel-max with fold_in(PRNGKey(seed), pos).

All functions run inside `jax.shard_map` over the CHIP axes with vocab-sharded logits: chip c holds global vocab ids
`[c*V/C, (c+1)*V/C)` (c = e*MF + f, the flat CHIP index). Fast path, one collective per call: an `all_gather` over CHIP
of the packed per-chip candidates `[values(k) | ids(k) | local logsumexp]` (ids carried as exact f32 integers,
V <= 2^24). Every chip then computes the same token from identical inputs.

Exactness of the top-p nucleus (review fix): the C*k candidates are the union of per-chip top-k lists, NOT the global
top C*k. They contain every token whose value is > M = max over chips of that chip's k-th value, so the nucleus
computed from the candidates is exact iff its cutoff value v_c > M. Ids are frequency-ordered (BPE), so chip 0 can
easily hold more than k tokens of the nucleus. When a sampling row has v_c <= M (truncation possible), every chip
takes the exact path (`lax.cond` on a predicate computed from the gathered, identical data): the nucleus threshold is
found over the FULL vocab by a 16-ary search on the order-preserving uint32 key of z (8 rounds, one psum of [T, 15]
masses each), then Gumbel-max over every kept id of the local slice + one all_gather of (score, id). Cost of the exact
path: 8 small all-reduces + 1 all-gather over CHIP (estimate ~0.5 ms per step at ~54 us per all-32 collective,
untested on TPU); the fast path is unchanged. Tokens tied exactly at the cutoff value are all kept by the exact path.

Strict thinking (vLLM PR #71117 behaviour, re-implemented): while a lane is inside reasoning (`thinking`), every
special id (SentencePiece CONTROL + UNKNOWN pieces except ctrl2, `SamplerConsts.special_mask`) is masked to -inf;
ctrl2 (closing the reasoning) is additionally masked while `think_len == 0` (it may not be the first reasoning
token). Sampling ctrl2 closes the reasoning.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from jax import lax

from ergo_tpu.config import CHIP, CTRL

Array = jax.Array
NEG_INF = float("-inf")


@dataclasses.dataclass(frozen=True)
class LaneParams:
    """Per-row sampling parameters (row = decode slot or the prefill's last token), all [T]."""
    temperature: Array    # f32, 0 => greedy
    top_p: Array          # f32
    seed: Array           # uint32
    thinking: Array       # bool
    think_len: Array      # int32, tokens since <ctrl1>


jax.tree_util.register_dataclass(LaneParams, data_fields=[f.name for f in dataclasses.fields(LaneParams)],
                                 meta_fields=[])


def chip_index() -> Array:
    """Flat CHIP index c = e*MF + f of this shard (inside shard_map)."""
    return lax.axis_index(CHIP)


def thinking_mask(special_local: Array, thinking: Array, think_len: Array, vocab_offset) -> Array:
    """bool [T, V/C]: True where the id must be masked for that row."""
    vc = special_local.shape[-1]
    gid = vocab_offset + jnp.arange(vc, dtype=jnp.int32)
    is_ctrl2 = gid == CTRL["ctrl2"]
    first = (think_len == 0)[:, None]
    banned = special_local[None, :] | (is_ctrl2[None, :] & first)
    return thinking[:, None] & banned


def _candidates(logits_local: Array, special_local: Array, lane: LaneParams, k: int):
    """-> (vals f32 [T, C*k] chip-major, ids int32 [T, C*k], lse f32 [T], kth_max f32 [T], z f32 [T, V/C] local).

    vals / ids / lse / kth_max are identical on every chip. kth_max = max over chips of the chip's k-th candidate
    value (-inf when k covers the whole slice: nothing truncated); every token with z > kth_max is a candidate."""
    t_rows, vc = logits_local.shape
    k = min(k, vc)
    c = chip_index()
    off = (c * vc).astype(jnp.int32)
    x = jnp.where(thinking_mask(special_local, lane.thinking, lane.think_len, off), NEG_INF,
                  logits_local.astype(jnp.float32))
    greedy = lane.temperature <= 0
    t = jnp.where(greedy, jnp.float32(1.0), lane.temperature.astype(jnp.float32))
    z = x / t[:, None]
    vals, idx = lax.top_k(z, k)                               # ties -> lower index first
    lse = jax.nn.logsumexp(z, axis=-1)
    ids = (idx.astype(jnp.int32) + off).astype(jnp.float32)   # exact: V <= 2^24
    payload = jnp.concatenate([vals, ids, lse[:, None]], axis=-1)          # [T, 2k+1]
    g = lax.all_gather(payload, CHIP, axis=0, tiled=False)                  # [C, T, 2k+1]
    nc = g.shape[0]
    vals_all = jnp.transpose(g[:, :, :k], (1, 0, 2)).reshape(t_rows, nc * k)
    ids_all = jnp.transpose(g[:, :, k:2 * k], (1, 0, 2)).reshape(t_rows, nc * k).astype(jnp.int32)
    lse_all = jax.nn.logsumexp(g[:, :, 2 * k], axis=0)                     # [T] exact global logsumexp
    if k < vc:
        kth_max = jnp.max(g[:, :, k - 1], axis=0)
    else:
        kth_max = jnp.full((t_rows,), NEG_INF, jnp.float32)
    return vals_all, ids_all, lse_all, kth_max, z


def _sortable_key(z: Array) -> Array:
    """f32 -> uint32, order-preserving (larger float -> larger key; -0.0 < +0.0)."""
    b = lax.bitcast_convert_type(z, jnp.uint32)
    return jnp.where((b >> 31) == 1, ~b, b | jnp.uint32(0x80000000))


def nucleus_key_threshold(z: Array, lse: Array, top_p: Array) -> Array:
    """Exact top-p cutoff over the FULL vocab (inside shard_map; 8 psums over CHIP of [T, 15] f32).

    Returns s uint32 [T] (identical on every chip): token kept iff _sortable_key(z) >= s, i.e. s is the smallest key
    with mass(tokens whose key > s) < top_p (the reference rule "keep while the mass before the token < top_p").
    top_p >= 1 keeps every finite id (s = 0; vLLM: top_p 1.0 = no filtering); the search is skipped (no collective)
    when every row has top_p >= 1."""
    t_rows = z.shape[0]
    return lax.cond(jnp.all(top_p >= 1.0), lambda: jnp.zeros((t_rows,), jnp.uint32),
                    lambda: jnp.where(top_p >= 1.0, jnp.uint32(0), _key_search(z, lse, top_p)))


def _key_search(z: Array, lse: Array, top_p: Array) -> Array:
    t_rows = z.shape[0]
    key = _sortable_key(z)
    p = jnp.exp(z - lse[:, None])                                            # 0 for masked (-inf) ids
    j = jnp.arange(1, 16, dtype=jnp.uint32)
    lo = jnp.zeros((t_rows,), jnp.uint32)
    for shift in range(28, -1, -4):                                          # s in [lo, lo + 16 * 2^shift - 1]
        t = lo[:, None] + (j << jnp.uint32(shift))[None, :] - jnp.uint32(1)  # [T, 15], no wrap (j >= 1)
        mass = jnp.sum(jnp.where(key[:, :, None] > t[:, None, :], p[:, :, None], 0.0), axis=1)
        mass = lax.psum(mass, CHIP)
        n_false = jnp.sum(mass >= top_p[:, None], axis=-1).astype(jnp.uint32)   # P(t) false for the first n
        lo = lo + (n_false << jnp.uint32(shift))
    return lo


def _sample_exact(z: Array, lse: Array, lane: LaneParams, key_pos: Array) -> Array:
    """Exact nucleus sampling over the full vocab: threshold search + local Gumbel-max + all_gather(score, id)."""
    t_rows, vc = z.shape
    c = chip_index()
    off = (c * vc).astype(jnp.int32)
    s = nucleus_key_threshold(z, lse, lane.top_p.astype(jnp.float32))
    keep = (_sortable_key(z) >= s[:, None]) & jnp.isfinite(z)
    keys = _row_keys(lane.seed, key_pos)
    gum = jax.vmap(lambda kk: jax.random.gumbel(jax.random.fold_in(kk, c), (vc,), jnp.float32))(keys)
    score = jnp.where(keep, (z - lse[:, None]) + gum, NEG_INF)
    li = jnp.argmax(score, axis=-1)
    best = jnp.take_along_axis(score, li[:, None], axis=-1)[:, 0]
    gid = (li.astype(jnp.int32) + off).astype(jnp.float32)
    g = lax.all_gather(jnp.stack([best, gid], axis=-1), CHIP, axis=0, tiled=False)   # [C, T, 2]
    ci = jnp.argmax(g[:, :, 0], axis=0)                                              # first max: lowest chip
    return jnp.take_along_axis(g[:, :, 1], ci[None, :], axis=0)[0].astype(jnp.int32)


def _row_keys(seed: Array, key_pos: Array):
    return jax.vmap(lambda s, p: jax.random.fold_in(jax.random.PRNGKey(s), p))(
        seed.astype(jnp.uint32), key_pos.astype(jnp.int32))


def candidate_distribution(logits_local, consts_local, lane: LaneParams, *, cfg):
    """Debug/test view of the sampling distribution: (sorted ids int32 [T, n], probs f32 [T, n], keep bool [T, n])."""
    vals, ids, lse, _, _ = _candidates(logits_local, consts_local.special_mask, lane, cfg.sample_candidates)
    svals, sids = _sorted_candidates(vals, ids, cfg)
    logp = svals - lse[:, None]
    p = jnp.exp(logp)
    cum = jnp.cumsum(p, axis=-1)
    keep = ((cum - p) < lane.top_p[:, None]) & jnp.isfinite(logp)
    keep = keep.at[:, 0].set(True)
    return sids, p, keep, logp


def candidates_exact(logits_local, consts_local, lane: LaneParams, *, cfg):
    """Debug/test: bool [T], True where the candidate nucleus is provably the global one (sample() takes the fast
    path for that row); False -> sample() uses the exact full-vocab path."""
    vals, ids, lse, kth_max, _ = _candidates(logits_local, consts_local.special_mask, lane, cfg.sample_candidates)
    svals = _sorted_candidates(vals, ids, cfg)[0] if _one_sort(cfg) else None
    return ~_needs_exact(vals, lse, kth_max, lane, svals=svals)


def exact_nucleus_mask(logits_local, consts_local, lane: LaneParams, *, cfg):
    """Debug/test: bool [T, V/C] (vocab-sharded), the exact full-vocab nucleus the exact path samples from."""
    _, _, lse, _, z = _candidates(logits_local, consts_local.special_mask, lane, cfg.sample_candidates)
    s = nucleus_key_threshold(z, lse, lane.top_p.astype(jnp.float32))
    return (_sortable_key(z) >= s[:, None]) & jnp.isfinite(z)


def _one_sort(cfg) -> bool:
    return bool(getattr(getattr(cfg, "runtime", None), "sampler_one_sort", False))   # stub cfgs: off


def _sorted_candidates(vals, ids, cfg):
    """-> (svals f32, sids int32) [T, C*k]: the candidates by value, descending, stable (equal values keep their
    chip-major order, -0.0 == +0.0: the lax.sort float comparator). runtime.sampler_one_sort: ONE multi-operand stable
    sort carries vals and ids with the key (same key -vals, same comparator, same stability as jnp.argsort -> the
    identical permutation, svals / sids bitwise; default ON since the glue-bundle GO); off (the pre-GO production
    HLO): argsort + two take_along_axis gathers."""
    if _one_sort(cfg):
        _, svals, sids = lax.sort((-vals, vals, ids), dimension=vals.ndim - 1, is_stable=True, num_keys=1)
        return svals, sids
    order = jnp.argsort(-vals, axis=-1, stable=True)
    svals = jnp.take_along_axis(vals, order, axis=-1)
    sids = jnp.take_along_axis(ids, order, axis=-1)
    return svals, sids


def _needs_exact(vals, lse, kth_max, lane: LaneParams, svals=None) -> Array:
    """bool [T]: sampling row whose candidate nucleus cutoff v_c is <= kth_max (a nucleus token may be missing).
    svals: the candidates already sorted (`_sorted_candidates` of vals; runtime.sampler_one_sort reuses target_dist's
    instead of re-sorting); None -> argsort + gather here (the flag-off, pre-GO production HLO)."""
    if svals is None:
        order = jnp.argsort(-vals, axis=-1, stable=True)
        svals = jnp.take_along_axis(vals, order, axis=-1)
    logp = svals - lse[:, None]
    p = jnp.exp(logp)
    cum = jnp.cumsum(p, axis=-1)
    keep = ((cum - p) < lane.top_p[:, None]) & jnp.isfinite(logp)
    keep = keep.at[:, 0].set(True)
    v_c = jnp.min(jnp.where(keep, svals, jnp.inf), axis=-1)
    return (lane.temperature > 0) & jnp.isfinite(kth_max) & (v_c <= kth_max)


@dataclasses.dataclass(frozen=True)
class TargetDist:
    """The target distribution of T rows as `sample()` sees it (SPEC-DECODE §6: ONE definition, read by the spec
    verify; `sample()` draws from it). Replicated unless marked local.
    z        f32 [T, V/C] local: strict-thinking-masked logits / T (T = 1 for greedy rows)
    lse      f32 [T]      global logsumexp of z
    vals/ids f32/int32 [T, C*k] the gathered candidates, chip-major (a superset of the fast-path nucleus)
    kth_max  f32 [T]      max over chips of the k-th candidate value (exact-path predicate, `_needs_exact`)
    greedy   int32 [T]    masked argmax over the full vocab, ties -> lowest id (== sample() at temperature 0)
    sids/logp/keep [T, C*k] candidates sorted by value (stable), their log-probabilities and the fast-path keep rule
             (sorted-prefix `cum - p < top_p`, first kept); svals [T, C*k] their z values (the spec accept, S4, derives
             each chip's local keep from the last kept (svals, sids) pair: an op target_dist already computes)."""
    z: Array
    lse: Array
    vals: Array
    ids: Array
    kth_max: Array
    greedy: Array
    sids: Array
    logp: Array
    keep: Array
    svals: Array


jax.tree_util.register_dataclass(TargetDist, data_fields=[f.name for f in dataclasses.fields(TargetDist)],
                                 meta_fields=[])


def target_dist(logits_local, consts_local, lane: LaneParams, *, cfg) -> TargetDist:
    """logits_local f32 [T, V/C] -> TargetDist (one CHIP all_gather: the candidate payload). The exact-path nucleus
    (`nucleus_key_threshold`, rows with `_needs_exact`) is not computed here: sample() runs it under its lax.cond; the
    stochastic spec accept (S4, spec/verify.block_verify) runs the same search under its own cond and adds the
    [R, 2] psum of §6."""
    vals, ids, lse, kth_max, z = _candidates(logits_local, consts_local.special_mask, lane, cfg.sample_candidates)
    g_idx = jnp.argmax(vals, axis=-1)                                       # first max: chip-major => lowest id
    greedy_tok = jnp.take_along_axis(ids, g_idx[:, None], axis=-1)[:, 0]

    svals, sids = _sorted_candidates(vals, ids, cfg)
    logp = svals - lse[:, None]
    p = jnp.exp(logp)
    cum = jnp.cumsum(p, axis=-1)
    keep = ((cum - p) < lane.top_p[:, None]) & jnp.isfinite(logp)
    keep = keep.at[:, 0].set(True)
    return TargetDist(z=z, lse=lse, vals=vals, ids=ids, kth_max=kth_max, greedy=greedy_tok, sids=sids, logp=logp,
                      keep=keep, svals=svals)


def sample(logits_local, consts_local, lane, key_pos, *, cfg):
    """logits_local f32 [T, V/C] -> token ids int32 [T] (identical on every chip).

    Greedy rows (temperature == 0): argmax over the full vocab, ties -> lowest id. Sampling rows: top-p nucleus over
    the full vocab, Gumbel-max with key = fold_in(PRNGKey(seed), key_pos): from the C*k gathered candidates when they
    provably contain the whole nucleus (fast path), else the exact path (module docstring). The distribution is
    `target_dist` (same ops in the same order as before the split: the production HLO is unchanged).
    """
    td = target_dist(logits_local, consts_local, lane, cfg=cfg)
    vals, lse, kth_max, z = td.vals, td.lse, td.kth_max, td.z
    sids, logp, keep = td.sids, td.logp, td.keep
    keys = _row_keys(lane.seed, key_pos)
    n = sids.shape[-1]
    gumbel = jax.vmap(lambda kk: jax.random.gumbel(kk, (n,), jnp.float32))(keys)
    score = jnp.where(keep, logp + gumbel, NEG_INF)
    choice = jnp.argmax(score, axis=-1)
    samp_tok = jnp.take_along_axis(sids, choice[:, None], axis=-1)[:, 0]
    if cfg.sample_candidates < z.shape[-1]:          # static: k < V/C, a chip's top-k may truncate the nucleus
        need = _needs_exact(vals, lse, kth_max, lane, svals=td.svals if _one_sort(cfg) else None)
        exact_tok = lax.cond(jnp.any(need), lambda: _sample_exact(z, lse, lane, key_pos), lambda: samp_tok)
        samp_tok = jnp.where(need, exact_tok, samp_tok)
    return jnp.where(lane.temperature <= 0, td.greedy, samp_tok).astype(jnp.int32)


def update_thinking(thinking, think_len, token):
    """ctrl2 closes thinking; think_len += 1 while thinking."""
    new_len = think_len + thinking.astype(think_len.dtype)
    return thinking & (token != CTRL["ctrl2"]), new_len
