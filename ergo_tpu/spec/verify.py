"""Spec round accept + commit on device: greedy (SPEC-DECODE §3 C/D, §6 "Greedy") and S4 sampling (block verification,
end of file); == spec/verify_ref.py.

Index convention (§3, the single definition): anchor `tok` at `pos`; drafts d_1..d_K at pos+1..pos+K; verify row r
(r = 0..K) has input x_0 = tok, x_r = d_r at position pos+r and its logits define P_{r+1} (the token at pos+r+1).
Row r is VALID iff the lane is live and pos+r < S_max (rows past K_eff = min(K, S_max-pos-1) never enter the accept).
Greedy: target t_r = masked argmax of row r (runtime/sampler.target_dist, the same masks and tie rule as sample()),
tau = leading count of d_i == t_{i-1} over i = 1..K with row i valid (so tau <= K_eff), emitted e_1..e_{tau+1} =
d_1..d_tau, c = t_tau. The cut (`commit_cut`) applies the ordinary decode's stop rules token by token: the first
STOP id ends the lane with reason 1 (it wins over reason 2 on the same token), else the first token reaching
gen >= max_new or pos >= S_max ends it with reason 2 (programs._decode_body l.282-288 semantics).

All functions take per-lane arrays [b, ...] and are shape-static (K static).

S4 (sampling lanes, `spec.sampling`): block verification (Sun et al. 2024, Algorithm 2; SPEC-DECODE §6), equal to
spec/verify_ref.block_round_ref: `block_verify` (inside shard_map) reads the SAME law sample() draws from
(runtime/sampler.target_dist + the exact-path key search under a lax.cond, `target_keep`), one CHIP psum of [R, 2]
(kept mass, owner P(d)) and one CHIP all_gather of [R, 5] (local residual mass, residual Gumbel-max winner, P
Gumbel-max winner for the rho = 0 fallback). Randomness: `spec_keys` (§6): u_i replicated, every per-vocab-slice draw
folded with the chip index (`gumbel_local`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ergo_tpu.config import CHIP, STOP_IDS
from ergo_tpu.runtime import sampler as smp
from ergo_tpu.runtime.sampler import update_thinking

FINISH_NONE, FINISH_STOP, FINISH_LENGTH = 0, 1, 2


def _is_stop(tok):
    s = jnp.zeros(tok.shape, jnp.bool_)
    for i in STOP_IDS:
        s = s | (tok == i)
    return s


def row_positions(pos, live, k: int, max_seq: int):
    """-> (positions int32 [b, K+1] = pos + r, valid bool [b, K+1] = live & pos + r < S_max)."""
    r = jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    p = jnp.asarray(pos, jnp.int32)[:, None] + r
    return p, jnp.asarray(live, bool)[:, None] & (p < max_seq)


def row_thinking(thinking, think_len, drafts):
    """Per-row strict-thinking state (§6): row 0 = the lane state (it already includes tok), row r = update_thinking
    applied in order over d_1..d_r. -> (thinking bool [b, K+1], think_len int32 [b, K+1])."""
    th, tl = jnp.asarray(thinking, bool), jnp.asarray(think_len, jnp.int32)
    ths, tls = [th], [tl]
    for j in range(drafts.shape[1]):
        th, tl = update_thinking(th, tl, drafts[:, j])
        ths.append(th)
        tls.append(tl)
    return jnp.stack(ths, axis=1), jnp.stack(tls, axis=1)


def greedy_accept(drafts, target, valid):
    """drafts int32 [b, K]; target int32 [b, K+1] (masked argmax of each verify row); valid bool [b, K+1] ->
    tau int32 [b]: leading count of d_i == t_{i-1} over i = 1..K with row i valid (tau <= K_eff)."""
    k = drafts.shape[1]
    ok = (drafts == target[:, :k]) & valid[:, 1:]
    return jnp.sum(jnp.cumprod(ok.astype(jnp.int32), axis=1), axis=1).astype(jnp.int32)


def emitted(drafts, target, tau):
    """-> int32 [b, K+1]: e_{j+1} at column j = d_{j+1} for j < tau, c = t_tau at column tau (columns > tau: c, never
    read: the caller cuts at n <= tau + 1)."""
    k = drafts.shape[1]
    c = jnp.take_along_axis(target, tau[:, None], axis=1)                  # [b, 1]
    j = jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    d = jnp.concatenate([drafts, jnp.zeros_like(drafts[:, :1])], axis=1)
    return jnp.where(j < tau[:, None], d, c).astype(jnp.int32)


def commit_cut(e, n, gen, pos, max_new, max_seq: int):
    """e int32 [b, K+1] emitted tokens, n int32 [b] = tau + 1 (0 for a dead lane); gen / pos / max_new [b] at round
    start -> (n_final int32 [b], stop bool [b], length bool [b]). Token j (0-based) is emitted at gen + j + 1 and puts
    the lane at pos + j + 1."""
    j = jnp.arange(e.shape[1], dtype=jnp.int32)[None, :]
    inside = j < n[:, None]
    stop_j = inside & _is_stop(e)
    len_j = inside & ~stop_j & (((gen[:, None] + j + 1) >= max_new[:, None]) | ((pos[:, None] + j + 1) >= max_seq))
    end_j = stop_j | len_j
    any_end = jnp.any(end_j, axis=1)
    first = jnp.argmax(end_j, axis=1).astype(jnp.int32)
    n_final = jnp.where(any_end, first + 1, n).astype(jnp.int32)
    stop = any_end & jnp.take_along_axis(stop_j, first[:, None], axis=1)[:, 0]
    length = any_end & ~stop
    return n_final, stop, length


def scan_thinking(thinking, think_len, e, n_final):
    """update_thinking over the emitted tokens e[:, :n_final] (ordinary decode applies it once per emitted token)."""
    th, tl = jnp.asarray(thinking, bool), jnp.asarray(think_len, jnp.int32)
    for j in range(e.shape[1]):
        nth, ntl = update_thinking(th, tl, e[:, j])
        use = j < n_final
        th, tl = jnp.where(use, nth, th), jnp.where(use, ntl, tl)
    return th, tl


# ------------------------------------------------------------------------------------------------ S4: sampling
TAG_SPEC = 1 << 30                       # config.SPEC_TAG_LIMIT: validate() keeps max_seq (and so gen) below it
DRAFT, UNIFORM, RESIDUAL, PDRAW = 0, 1, 2, 3     # key purposes (§6 "Randomness")
F32 = jnp.float32
NEG_INF = float("-inf")


def spec_keys(seed, gen0, purpose: int, n: int):
    """§6: PRNG keys [b, n, 2] = fold_in(fold_in(PRNGKey(seed), TAG_SPEC + gen0), purpose * 64 + r), r = 0..n-1.
    gen0 = the lane's generated count at round start (strictly increasing over the lane's rounds, < 2^30), so spec
    keys never meet the ordinary sampler's fold_in(PRNGKey(seed), pos) (pos < max_seq < 2^30)."""
    rows = jnp.arange(n, dtype=jnp.int32) + jnp.int32(purpose * 64)

    def one(s, g):
        base = jax.random.fold_in(jax.random.PRNGKey(s), jnp.int32(TAG_SPEC) + g)
        return jax.vmap(lambda r: jax.random.fold_in(base, r))(rows)

    return jax.vmap(one)(jnp.asarray(seed).astype(jnp.uint32), jnp.asarray(gen0).astype(jnp.int32))


def gumbel_local(keys, n: int, *, chip_fold: bool = True):
    """Gumbel noise [..., n] of this chip's vocab slice, key fold_in(key, chip index) (inside shard_map). `chip_fold`
    False is the G-S4(d) must-FAIL mutant only (every chip draws the same noise)."""
    c = smp.chip_index()
    flat = keys.reshape((-1, keys.shape[-1]))
    fold = (lambda k: jax.random.fold_in(k, c)) if chip_fold else (lambda k: k)
    g = jax.vmap(lambda k: jax.random.gumbel(fold(k), (n,), F32))(flat)
    return g.reshape(keys.shape[:-1] + (n,))


def uniforms(keys):
    """Replicated U[0, 1) per key [..., 2] -> [...] (no chip fold: every chip draws the same u)."""
    flat = keys.reshape((-1, keys.shape[-1]))
    return jax.vmap(lambda k: jax.random.uniform(k, (), F32))(flat).reshape(keys.shape[:-1])


def _gids(vc: int):
    return (smp.chip_index() * vc).astype(jnp.int32) + jnp.arange(vc, dtype=jnp.int32)


def target_keep(cfg, td, lane):
    """The kept set of the law `sample()` draws from, on this chip's vocab slice: -> (keep bool [T, V/C], need bool
    [T]). Fast path: the sorted-prefix rule of `target_dist` through its last kept candidate (v_c, id_c): x kept iff
    z_x > v_c or (z_x == v_c and id_x <= id_c) (on the fast path every token with z >= v_c is a candidate, so this is
    exact). Rows that sample() sends to the exact path (`need`, the `_needs_exact` predicate on the same values): the
    full-vocab nucleus key threshold (8 psums under a lax.cond, as sample(); ties at the cutoff kept). Static as
    sample(): no exact path when the candidates cover the whole slice."""
    T, vc = td.z.shape
    gid = _gids(vc)
    last = jnp.maximum(jnp.sum(td.keep.astype(jnp.int32), axis=-1) - 1, 0)[:, None]
    v_c = jnp.take_along_axis(td.svals, last, axis=-1)                         # [T, 1]
    id_c = jnp.take_along_axis(td.sids, last, axis=-1)
    fin = jnp.isfinite(td.z)
    keep = fin & ((td.z > v_c) | ((td.z == v_c) & (gid[None, :] <= id_c)))
    if cfg.sample_candidates < vc:
        need = (lane.temperature > 0) & jnp.isfinite(td.kth_max) & (v_c[:, 0] <= td.kth_max)
        s = lax.cond(jnp.any(need),
                     lambda: smp.nucleus_key_threshold(td.z, td.lse, lane.top_p.astype(F32)),
                     lambda: jnp.zeros((T,), jnp.uint32))
        keep = jnp.where(need[:, None], (smp._sortable_key(td.z) >= s[:, None]) & fin, keep)
    else:
        need = jnp.zeros((T,), jnp.bool_)
    return keep, need


def _shift(a, n: int):
    return jnp.concatenate([a[:, n:], jnp.repeat(a[:, -1:], n, axis=1)], axis=1)


def block_verify(cfg, td, lane, drafts, q, valid, keys_u, keys_res, keys_p, *, q_shift: int = 0,
                 chip_fold: bool = True, resample: bool = False):
    """Block verification of b lanes (inside shard_map; SPEC-DECODE §6), == verify_ref.block_round_ref.

    td / lane: target_dist + LaneParams of the b*R verify rows (lane-major; row r defines P_{r+1}); drafts int32
    [b, K]; q: the Markov chain's {"qz": f32 [b, K, V/C] local z = logits / T, "qlse": [b, K] global logsumexp of z,
    "logq": [b, K] log Q_i(d_i)}; valid bool [b, R] (row r valid iff live and pos + r < S_max; keff = the last valid
    row); keys [b, R, 2] (u: replicated uniforms; res / p: chip-folded Gumbel). `q_shift` (Q_{i+1} read for d_i) and
    `chip_fold=False` are the G-S4 must-FAIL mutants only; `resample=True` (the G-S5 must-FAIL "resample on reject"
    mutant: the correction is drawn from P_tau instead of the residual, a classic lossy verifier) likewise.
    -> dict tau int32 [b] (0 for a dead lane), c int32 [b] (correction / bonus token), fallback bool [b] (rho_tau = 0:
    drawn from P_{tau+1}; `spec_residual_fallback`), h / pi / rho f32 [b, R], need bool [b, R], u f32 [b, R], keff,
    and this chip's slices w_local (residual weights) / p_local (P) [b, R, V/C] (tests; no extra op)."""
    b, K = drafts.shape
    R = K + 1
    T, vc = td.z.shape
    gid = _gids(vc)
    keep, need = target_keep(cfg, td, lane)
    p = jnp.where(keep, jnp.exp(td.z - td.lse[:, None]), 0.0)                  # [T, V/C], unnormalized
    dt = jnp.concatenate([drafts.astype(jnp.int32), jnp.full((b, 1), -1, jnp.int32)], axis=1).reshape(-1)
    own = jnp.sum(jnp.where(gid[None, :] == dt[:, None], p, 0.0), axis=-1)       # row r: owner part of P(d_{r+1})
    tot = lax.psum(jnp.stack([jnp.sum(p, axis=-1), own], axis=-1), CHIP)         # [T, 2]: the §6 [R, 2] psum
    mass = tot[:, 0]
    P = (p / mass[:, None]).reshape(b, R, vc)
    pd = (tot[:, 1] / mass).reshape(b, R)[:, :K]                                 # P_i(d_i), i = 1..K
    valid = jnp.asarray(valid, bool)
    keff = jnp.sum(valid.astype(jnp.int32), axis=1) - 1                          # -1: dead lane
    i = jnp.arange(R, dtype=jnp.int32)[None, :]
    inb, last = i < keff[:, None], i == keff[:, None]
    logq, qz, qlse = q["logq"], q["qz"], q["qlse"]
    if q_shift:
        logq, qz, qlse = _shift(logq, q_shift), _shift(qz, q_shift), _shift(qlse, q_shift)
    step = jnp.where(valid[:, 1:], jnp.log(pd) - logq, 0.0)                     # log P_i(d_i) - log Q_i(d_i)
    lps = [jnp.zeros((b,), F32)]
    for k in range(K):
        lps.append(jnp.minimum(lps[-1] + step[:, k], 0.0))
    pi = jnp.exp(jnp.stack(lps, axis=1))                                         # [b, R], pi_0 = 1
    Qn = jnp.exp(qz - qlse[..., None])                                           # Q_{i+1}, i = 0..K-1 (local)
    Qn = jnp.concatenate([Qn, jnp.zeros((b, 1, vc), F32)], axis=1)               # [b, R, V/C]
    w = jnp.where(inb[..., None], jnp.maximum(pi[..., None] * P - Qn, 0.0),
                  jnp.where(last[..., None], P, 0.0))                            # residual weights (unnormalized)
    rho_l = jnp.sum(w, axis=-1)
    s_res = jnp.where(w > 0, jnp.log(jnp.where(w > 0, w, 1.0)) + gumbel_local(keys_res, vc, chip_fold=chip_fold),
                      NEG_INF)
    s_p = jnp.where(P > 0, jnp.log(jnp.where(P > 0, P, 1.0)) + gumbel_local(keys_p, vc, chip_fold=chip_fold),
                    NEG_INF)
    li_r, li_p = jnp.argmax(s_res, axis=-1), jnp.argmax(s_p, axis=-1)            # first max (local)
    take = lambda a, li: jnp.take_along_axis(a, li[..., None], axis=-1)[..., 0]  # noqa: E731
    pay = jnp.stack([rho_l, take(s_res, li_r), gid[li_r].astype(F32), take(s_p, li_p), gid[li_p].astype(F32)],
                    axis=-1)                                                     # [b, R, 5]
    g = lax.all_gather(pay, CHIP, axis=0, tiled=False)                           # [C, b, R, 5], chip order
    rho = jnp.sum(g[..., 0], axis=0)                                             # identical on every chip

    def pick(col):                                                               # first max = lowest chip = low id
        win = jnp.argmax(g[..., col], axis=0)
        return jnp.take_along_axis(g[..., col + 1], win[None], axis=0)[0].astype(jnp.int32)

    c_res, c_p = pick(1), pick(3)
    den = rho + 1.0 - pi
    h = jnp.where(den <= 0.0, 1.0, rho / jnp.where(den <= 0.0, 1.0, den))
    h = jnp.where(pi <= 0.0, 0.0, h)
    h = jnp.where(inb, h, jnp.where(last, pi, 0.0))
    u = uniforms(keys_u)
    acc = ((u < h) & (i <= keff[:, None])) | (i == 0)                            # strict: u may be exactly 0
    tau = jnp.max(jnp.where(acc, i, 0), axis=1).astype(jnp.int32)
    at = lambda a: jnp.take_along_axis(a, tau[:, None], axis=1)[:, 0]          # noqa: E731
    fallback = ~(at(rho) > 0.0) & (keff >= 0)
    c = (at(c_p) if resample else jnp.where(fallback, at(c_p), at(c_res))).astype(jnp.int32)
    return {"tau": tau, "c": c, "fallback": fallback, "h": h, "pi": pi, "rho": rho, "need": need.reshape(b, R),
            "u": u, "keff": keff, "w_local": w, "p_local": P}


def sampled_emitted(drafts, tau, c):
    """-> int32 [b, K+1]: d_1..d_tau, then c at column tau (columns > tau: c, never read)."""
    k = drafts.shape[1]
    j = jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    d = jnp.concatenate([drafts, jnp.zeros_like(drafts[:, :1])], axis=1)
    return jnp.where(j < tau[:, None], d, c[:, None]).astype(jnp.int32)


__all__ = ["FINISH_NONE", "FINISH_STOP", "FINISH_LENGTH", "row_positions", "row_thinking", "greedy_accept", "emitted",
           "commit_cut", "scan_thinking", "TAG_SPEC", "DRAFT", "UNIFORM", "RESIDUAL", "PDRAW", "spec_keys",
           "gumbel_local", "uniforms", "target_keep", "block_verify", "sampled_emitted"]
