"""Plain-Python reference of one greedy spec round's accept + commit (SPEC-DECODE §3 C/D, §6 "Greedy"), written
token by token from the ordinary decode rules, independent of spec/verify.py (which must equal it). The S4 sampling
part (block verification, the sampler's target law, the exact law of a round) is at the end of the file.

The round is the ordinary decode replayed: at step j (j = 0, 1, ...) the lane sits at position pos + j with input
x_j (x_0 = tok, x_j = d_j) and the target emits t_j (the masked argmax of verify row j). The step happens only while
the lane is live and pos + j < S_max (row j valid). The emitted token t_j is kept; the round continues to step j+1
only if j < K and d_{j+1} == t_j (the next input is the draft the target agrees with). After each emitted token the
stop rules of programs._decode_body apply: STOP id -> reason 1; else gen >= max_new or pos >= S_max -> reason 2.
"""
from __future__ import annotations

import numpy as np

from ergo_tpu.config import CTRL, STOP_IDS


def greedy_round_ref(tok, drafts, target, pos, gen, max_new, max_seq, live=True):
    """drafts: K ints; target: K+1 ints (t_r of verify row r; only rows with pos + r < max_seq are read).
    -> dict(tau, emitted list, pos, gen, tok, finished, reason)."""
    k = len(drafts)
    out: list[int] = []
    tau = 0
    reason = 0
    if not live:
        return dict(tau=0, emitted=[], pos=pos, gen=gen, tok=tok, finished=False, reason=0)
    j = 0
    while True:
        assert pos + j < max_seq, "row past S_max reached"
        t = int(target[j])
        out.append(t)
        p_new, g_new = pos + j + 1, gen + j + 1
        if t in STOP_IDS:
            reason = 1
            break
        if g_new >= max_new or p_new >= max_seq:
            reason = 2
            break
        if j < k and int(drafts[j]) == t:
            tau += 1
            j += 1
            continue
        break
    n = len(out)
    return dict(tau=tau, emitted=out, pos=pos + n, gen=gen + n, tok=out[-1], finished=reason != 0, reason=reason)


def greedy_tau_ref(drafts, target, pos, max_seq):
    """tau before any cut: leading count of d_i == t_{i-1} with row i inside S_max."""
    tau = 0
    for i in range(1, len(drafts) + 1):
        if pos + i >= max_seq or int(drafts[i - 1]) != int(target[i - 1]):
            break
        tau += 1
    return tau


def strict_thinking_argmax(row, thinking: bool, think_len: int, special_ids) -> int:
    """Masked greedy target of one row (vLLM strict thinking, reference/naive.strict_thinking_mask): while thinking,
    special ids are -inf, and ctrl2 too while the block is empty (think_len == 0); first max = lowest id."""
    x = np.array(row, np.float64)
    if thinking:
        x[list(special_ids)] = -np.inf
        if think_len == 0:
            x[CTRL["ctrl2"]] = -np.inf
    return int(np.argmax(x))


def greedy_round_thinking_ref(tok, drafts, logits, pos, gen, max_new, max_seq, thinking, think_len, special_ids,
                              live=True):
    """greedy_round_ref with strict thinking (§6), replayed token by token as the ordinary decode: verify row j's
    target is the masked argmax of logits[j] under the lane state AFTER every token emitted before it (row 0: the
    lane state, which already includes tok); after each emitted token t: think_len += thinking, thinking &= t != ctrl2
    (sampler.update_thinking). -> greedy_round_ref's dict + thinking, think_len (the state after the round)."""
    k = len(drafts)
    th, tl = bool(thinking), int(think_len)
    if not live:
        return dict(tau=0, emitted=[], pos=pos, gen=gen, tok=tok, finished=False, reason=0, thinking=th,
                    think_len=tl)
    out: list[int] = []
    tau, reason, j = 0, 0, 0
    while True:
        assert pos + j < max_seq, "row past S_max reached"
        t = strict_thinking_argmax(logits[j], th, tl, special_ids)
        out.append(t)
        tl += int(th)
        th = th and t != CTRL["ctrl2"]
        if t in STOP_IDS:
            reason = 1
            break
        if gen + j + 1 >= max_new or pos + j + 1 >= max_seq:
            reason = 2
            break
        if j < k and int(drafts[j]) == t:
            tau += 1
            j += 1
            continue
        break
    n = len(out)
    return dict(tau=tau, emitted=out, pos=pos + n, gen=gen + n, tok=out[-1], finished=reason != 0, reason=reason,
                thinking=th, think_len=tl)


# ------------------------------------------------------------------------------------------------ S4: sampling
# Block verification (Sun et al. 2024, "Block Verification Accelerates Speculative Decoding", Algorithm 2; SPEC-DECODE
# §6), written loop by loop from the paper in float64, independent of spec/verify.py (which must equal it).
# Index convention (§3): P[r] = the target law of verify row r (r = 0..K: the token at pos + r + 1); Q[k] = the draft
# law of Markov step k (k = 0..K-1) that d_{k+1} was drawn from. So draft d_i is judged by P[i-1](d_i) / Q[i-1](d_i)
# and the residual of block length i is max(pi_i P[i] - Q[i], 0) (i < keff); keff = the last valid row (K_eff).


def target_law_ref(logits, temperature: float, top_p: float, thinking: bool, think_len: int, special, *,
                   chips: int = 1, k: int | None = None) -> np.ndarray:
    """The sampler's law of one row (runtime/sampler.sample, written from its contract): strict-thinking masks, z =
    x / T; greedy (T <= 0): one-hot at the masked argmax (lowest id). Fast path: the global sort by (-z, id), keep
    the prefix while (mass before the token) < top_p (first always kept). The fast path is used unless the C*k
    per-chip candidates may miss a nucleus token (cutoff value <= max over chips of the chip's k-th value): then the
    exact rule keeps every finite token whose strictly-larger mass is < top_p (ties at the cutoff all kept).
    -> float64 [V] probabilities (0 outside the kept set)."""
    x = np.asarray(logits, np.float64).copy()
    V = x.shape[0]
    sp = np.zeros(V, bool) if special is None else np.asarray(special, bool).copy()
    if thinking:
        x[sp] = -np.inf
        if think_len == 0 and CTRL["ctrl2"] < V:
            x[CTRL["ctrl2"]] = -np.inf
    if temperature <= 0:
        out = np.zeros(V)
        out[int(np.argmax(x))] = 1.0
        return out
    z = x / float(temperature)
    m = np.max(z)
    p = np.exp(z - m)
    p /= p.sum()
    order = sorted(range(V), key=lambda i: (-z[i], i))
    cum, keep_fast = 0.0, np.zeros(V, bool)
    for j, i in enumerate(order):
        if not np.isfinite(z[i]):
            break
        if j == 0 or cum < top_p:
            keep_fast[i] = True
        cum += p[i]
    vc = V // chips
    kk = vc if k is None else min(int(k), vc)
    need = False
    if kk < vc:
        kth = max(np.sort(z[c * vc:(c + 1) * vc])[::-1][kk - 1] for c in range(chips))
        cut = min(z[i] for i in range(V) if keep_fast[i])
        need = bool(np.isfinite(kth) and cut <= kth)
    if need:
        keep = np.array([np.isfinite(z[i]) and p[z > z[i]].sum() < top_p for i in range(V)])
    else:
        keep = keep_fast
    q = np.where(keep, p, 0.0)
    return q / q.sum()


def softmax_ref(logits, temperature: float = 1.0) -> np.ndarray:
    """The draft law Q (temperature only, full vocab; spec/markov.py: Gumbel-max on logits / T). T <= 0 -> 1."""
    z = np.asarray(logits, np.float64) / (float(temperature) if temperature > 0 else 1.0)
    e = np.exp(z - np.max(z))
    return e / e.sum()


def block_weights_ref(P, Q, drafts, keff: int) -> dict:
    """P float [K+1, V], Q float [K, V], drafts [K], keff in [0, K] -> pi [K+1], rho [K+1], h [K+1], res [K+1, V]
    (unnormalized residual weights of each block length; row keff = P[keff] (the bonus law), rows > keff zero).
    p_i = min(p_{i-1} P_i(d_i) / Q_i(d_i), 1); h_i = rho_i / (rho_i + 1 - p_i) (1 if the denominator <= 0; 0 if
    p_i = 0) for i < keff; h_keff = p_keff."""
    P, Q = np.asarray(P, np.float64), np.asarray(Q, np.float64)
    K = Q.shape[0]
    V = P.shape[1]
    pi, rho, h = np.zeros(K + 1), np.zeros(K + 1), np.zeros(K + 1)
    res = np.zeros((K + 1, V))
    pi[0] = 1.0
    for i in range(1, keff + 1):
        d = int(drafts[i - 1])
        pi[i] = min(pi[i - 1] * P[i - 1, d] / Q[i - 1, d], 1.0) if Q[i - 1, d] > 0 else 0.0
    for i in range(keff + 1):
        if i == keff:
            res[i] = P[i]
            rho[i] = 1.0
            h[i] = pi[i]
            continue
        res[i] = np.maximum(pi[i] * P[i] - Q[i], 0.0)
        rho[i] = res[i].sum()
        den = rho[i] + 1.0 - pi[i]
        h[i] = 0.0 if pi[i] == 0.0 else (1.0 if den <= 0.0 else rho[i] / den)
    return {"pi": pi, "rho": rho, "h": h, "res": res}


def block_round_ref(P, Q, drafts, keff: int, u, res_noise, p_noise=None) -> dict:
    """One block-verification round with given randomness: u [K+1] uniforms (u_0 unused), res_noise [K+1, V] Gumbel
    noise of the residual draw of each block length, p_noise [K+1, V] of the fallback draw from P (rho = 0).
    tau = the largest i <= keff with u_i < h_i (h_0 = 1 -> tau >= 0); the correction = argmax_x log res_tau(x) +
    noise (first max = lowest id). -> tau, c, emitted (d_1..d_tau, c), fallback, and the weights."""
    w = block_weights_ref(P, Q, drafts, keff)
    tau = 0
    for i in range(1, keff + 1):
        if float(u[i]) < w["h"][i]:
            tau = i
    r = w["res"][tau]
    fallback = not r.sum() > 0.0
    if fallback:
        r = np.asarray(P, np.float64)[tau]
        noise = res_noise if p_noise is None else p_noise
    else:
        noise = res_noise
    with np.errstate(divide="ignore"):
        score = np.where(r > 0, np.log(r) + np.asarray(noise, np.float64)[tau], -np.inf)
    c = int(np.argmax(score))
    return {"tau": tau, "c": c, "emitted": [int(d) for d in drafts[:tau]] + [c], "fallback": fallback, **w}


def block_law(drafts_all, q_prob, h, res) -> dict:
    """Exact law of one round's emitted block, u integrated: drafts_all [N, K] (every draft sequence), q_prob [N]
    (its draft probability), h [N, K+1], res [N, K+1, V] (residual weights; normalized here). P(tau = t | d) =
    h_t prod_{j > t} (1 - h_j) (h_0 = 1). -> {emitted tuple: probability}."""
    law: dict = {}
    h = np.asarray(h, np.float64)
    res = np.asarray(res, np.float64)
    for n in range(len(drafts_all)):
        if q_prob[n] == 0.0:
            continue
        d = [int(x) for x in drafts_all[n]]
        hh = h[n].copy()
        hh[0] = 1.0
        for t in range(hh.shape[0]):
            pt = hh[t] * np.prod(1.0 - hh[t + 1:])
            if pt == 0.0:
                continue
            r = res[n, t]
            tot = r.sum()
            if not tot > 0:
                continue
            for c in np.nonzero(r)[0]:
                key = tuple(d[:t]) + (int(c),)
                law[key] = law.get(key, 0.0) + float(q_prob[n]) * pt * float(r[c] / tot)
    return law


def stream_prefix_error(law: dict, target_next, V: int, max_len: int) -> tuple[float, int]:
    """Losslessness of one round (SPEC-DECODE §8 G-S4 b): for every prefix y of length M = 1..max_len, the stream
    law (this round's block, then the target chain for the tokens after the block, the induction step of later
    rounds) == the target chain law prod_j target_next(y_<j)[y_j]. target_next(tuple) -> [V] law of the next token.
    -> (max abs error, number of prefixes compared)."""
    import itertools
    worst, n = 0.0, 0
    cache: dict = {}

    def nxt(pre):
        if pre not in cache:
            cache[pre] = np.asarray(target_next(pre), np.float64)
        return cache[pre]

    for M in range(1, max_len + 1):
        for y in itertools.product(range(V), repeat=M):
            tgt = 1.0
            for j in range(M):
                tgt *= nxt(tuple(y[:j]))[y[j]]
                if tgt == 0.0:
                    break
            got = 0.0
            for blk, pr in law.items():
                m = len(blk)
                if m >= M:
                    if blk[:M] == y:
                        got += pr
                elif blk == y[:m]:
                    rest = pr
                    for j in range(m, M):
                        rest *= nxt(tuple(y[:j]))[y[j]]
                        if rest == 0.0:
                            break
                    got += rest
            worst = max(worst, abs(got - tgt))
            n += 1
    return worst, n


__all__ = ["greedy_round_ref", "greedy_tau_ref", "strict_thinking_argmax", "greedy_round_thinking_ref",
           "target_law_ref", "softmax_ref", "block_weights_ref", "block_round_ref", "block_law",
           "stream_prefix_error"]
