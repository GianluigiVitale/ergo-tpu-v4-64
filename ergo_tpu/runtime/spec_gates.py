"""Spec-decode TPU gates of stage S3 (SPEC-DECODE §8 / §9 S3; criteria and bars: docs/GATES.md v2.2 §9).

  G-S0 wiring   (scripts/tpu/spec_wiring.py, spec_wiring_variants.py): acceptance per draft position from the
                spec_stats tau histogram of the production spec_decode[1] (startup variant) and of the §8 variants
                compiled lazily in gate mode; the §3 collective census of the compiled spec_decode[1] / decode[1]; a
                one-block dump (target taps -> draft context -> draft block, ONE gate-only program) for the off-pod
                fp32 reference scripts/spec_wiring_ref.py.
  G-S1 / G-S3   (scripts/tpu/spec_greedy.py): every spec token judged teacher-forced on the SAME prefix by the
                production score program (prefill path) and by a one-row decode-step replay (decode path); at anchors
                the verify-shaped (K+1)-row forward vs the one-row steps on identical state.

Gate-only programs (`build_replay`, `wiring_dump`) are compiled in gate mode through runtime.compile (HBM admission,
receipt). An AdmissionError of a gate-only program is RECORDED (that part INVALID), never raised: a raise would stop
the whole ladder (DONT-REPEAT #40). Every rank runs the same control flow (decisions read replicated outputs only);
rank 0 writes files.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ergo_tpu.runtime import gates as G

# ------------------------------------------------------------------------------------------------ pure judges
AGREE, NEAR_TIE, FRAGILE, BAD = 0, 1, 2, 3
CLASS_NAMES = ("agree", "near_tie", "fragile", "bad")


def binom_quantile(n: int, p: float, conf: float) -> int:
    """Smallest k with P(Binomial(n, p) <= k) >= conf (log-space; n up to millions)."""
    n = int(n)
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    lp, lq, ln1 = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    cdf = 0.0
    for k in range(n + 1):
        cdf += math.exp(ln1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq)
        if cdf >= conf:
            return k
    return n


def thinking_states(gen, thinking_open: bool) -> tuple[np.ndarray, np.ndarray]:
    """Strict-thinking state BEFORE each generated token (as sampler.update_thinking / spec_harness._masked_gaps):
    -> (thinking bool [m], think_len int32 [m])."""
    from ergo_tpu.config import CTRL
    th, tl = bool(thinking_open), 0
    o_th, o_tl = [], []
    for tok in gen:
        o_th.append(th)
        o_tl.append(tl)
        tl += int(th)
        th = th and int(tok) != CTRL["ctrl2"]
    return np.asarray(o_th, bool), np.asarray(o_tl, np.int32)


def banned(tokens, th, tl, special: np.ndarray) -> np.ndarray:
    """Tokens the strict-thinking masks forbid in that state (sampler.thinking_mask): special ids while thinking,
    ctrl2 as the first thinking token."""
    from ergo_tpu.config import CTRL
    t = np.asarray(tokens, np.int64)
    sp = np.asarray(special, bool)
    ok_idx = (t >= 0) & (t < sp.shape[0])
    is_sp = np.where(ok_idx, sp[np.clip(t, 0, sp.shape[0] - 1)], True)
    return np.asarray(th, bool) & (is_sp | ((t == CTRL["ctrl2"]) & (np.asarray(tl) == 0)))


def gap_of(tokens, argmax, argmax_lp, target_lp) -> np.ndarray:
    """max logprob - logprob(token): exactly 0 when the token IS the argmax; inf when its logprob is -inf/nan."""
    t, am = np.asarray(tokens, np.int64), np.asarray(argmax, np.int64)
    g = np.asarray(argmax_lp, np.float64) - np.asarray(target_lp, np.float64)
    g = np.where(np.isfinite(g), np.maximum(g, 0.0), np.inf)
    return np.where(t == am, 0.0, g)


def classify(gap, ban, vals: dict) -> np.ndarray:
    """GATES v2.2 §9 G-S1 classes of the combined gap (min over the two ordinary paths)."""
    g = np.asarray(gap, np.float64)
    tie, bad = float(vals["spec_near_tie"]), float(vals["spec_s1_bad_gap"])
    c = np.where(g <= 0.0, AGREE, np.where(g < tie, NEAR_TIE, np.where(g < bad, FRAGILE, BAD)))
    return np.where(np.asarray(ban, bool), BAD, c).astype(np.int64)


def s1_verdict(classes: list[np.ndarray], vals: dict) -> dict:
    """Per prompt (agree + near tie) / n >= spec_s1_top1; pooled #BAD <= q_conf Binomial(#fragile + #BAD, rate)."""
    top1 = float(vals["spec_s1_top1"])
    per = []
    tot = np.zeros(4, np.int64)
    for c in classes:
        cnt = np.bincount(np.asarray(c, np.int64), minlength=4)[:4]
        tot += cnt
        n = int(cnt.sum())
        share = (int(cnt[AGREE]) + int(cnt[NEAR_TIE])) / n if n else 0.0
        per.append({"n": n, **{CLASS_NAMES[i]: int(cnt[i]) for i in range(4)}, "share": round(share, 5),
                    "ok": n > 0 and share >= top1})
    n_off = int(tot[FRAGILE] + tot[BAD])
    allowed = binom_quantile(n_off, float(vals["spec_s1_bad_rate"]), float(vals["spec_s1_bad_conf"]))
    ok = bool(per) and all(p["ok"] for p in per) and int(tot[BAD]) <= allowed
    return {"ok": ok, "per_prompt": per, "pooled": {CLASS_NAMES[i]: int(tot[i]) for i in range(4)},
            "n_off_argmax": n_off, "bad_allowed": allowed, "bars": {k: vals[k] for k in (
                "spec_near_tie", "spec_s1_top1", "spec_s1_bad_gap", "spec_s1_bad_rate", "spec_s1_bad_conf")}}


def s3_pairs(rows: dict, steps: dict, vals: dict, *, shift: int = 0) -> dict:
    """Per row: d = |lp_rows - lp_step| at the same target, argmax agree (or a top-2 margin < near tie). `shift` = 1
    pairs row r with step r+1 (the must-FAIL control)."""
    R = len(rows["target_lp"])
    idx = np.arange(R - shift)
    a = {k: np.asarray(v)[idx] for k, v in rows.items()}
    b = {k: np.asarray(v)[idx + shift] for k, v in steps.items()}
    la, lb = np.asarray(a["target_lp"], np.float64), np.asarray(b["target_lp"], np.float64)
    both_inf = ~np.isfinite(la) & ~np.isfinite(lb)
    d = np.where(both_inf, 0.0, np.abs(la - lb))
    d = np.where(np.isfinite(d), d, np.inf)
    tie = float(vals["spec_near_tie"])
    ma = np.asarray(a["argmax_lp"], np.float64) - np.asarray(a["second_lp"], np.float64)
    mb = np.asarray(b["argmax_lp"], np.float64) - np.asarray(b["second_lp"], np.float64)
    agree = (np.asarray(a["argmax"]) == np.asarray(b["argmax"])) | (np.minimum(ma, mb) < tie)
    return {"d": d, "agree": agree}


def s3_verdict(d: np.ndarray, agree: np.ndarray, vals: dict) -> dict:
    d = np.asarray(d, np.float64)
    n = int(d.size)
    if n == 0:
        return {"ok": False, "n_rows": 0}
    p90 = float(np.quantile(d, 0.9)) if np.isfinite(d).all() else float("inf")
    share = float(np.mean(agree))
    ok = p90 <= float(vals["spec_s3_p90"]) and share >= float(vals["spec_s3_top1"])
    return {"ok": bool(ok), "n_rows": n, "p90": p90, "max": float(np.max(d)), "top1_share": round(share, 5),
            "bars": {"spec_s3_p90": vals["spec_s3_p90"], "spec_s3_top1": vals["spec_s3_top1"]}}


def acceptance(hist) -> dict:
    """tau histogram [K+1] -> mean accepted drafts / round, L = mean + 1, P(tau >= k) for k = 1..K."""
    h = np.asarray(hist, np.int64)
    rounds = int(h.sum())
    K = h.shape[0] - 1
    if rounds == 0:
        return {"rounds": 0, "mean_accepted": 0.0, "L": 1.0, "by_position": [0.0] * K, "hist": h.tolist()}
    mean = float((np.arange(K + 1) * h).sum() / rounds)
    pos = [float(h[k:].sum() / rounds) for k in range(1, K + 1)]
    return {"rounds": rounds, "mean_accepted": round(mean, 4), "L": round(mean + 1.0, 4),
            "by_position": [round(x, 4) for x in pos], "hist": h.tolist()}


def shifted_draft_hist(tokens, K: int) -> np.ndarray:
    """Host replay (G-S0 must-FAIL control): rounds over the emitted sequence with drafts = the true continuation
    shifted by one (d_k = S[j+k+1] proposed for S[j+k]); tau = leading matches -> histogram [K+1]."""
    S = [int(t) for t in tokens]
    h = np.zeros(K + 1, np.int64)
    j = 0
    while j + 1 < len(S):
        tau = 0
        while tau < K and j + 2 + tau < len(S) and S[j + 2 + tau] == S[j + 1 + tau]:
            tau += 1
        h[tau] += 1
        j += tau + 1
    return h


# ------------------------------------------------------------------------------------------------ helpers
def _vals(ctx) -> tuple[dict, list]:
    return G.contract_values(ctx)


def run_dir(ctx: dict) -> Path:
    spec = G.gate_spec(ctx)
    if spec.get("dump_dir"):
        return Path(spec["dump_dir"])
    from ergo_tpu.runtime.worker import run_paths
    return Path(run_paths(ctx["run"])["run_dir"])


def _rank0(ctx) -> bool:
    return int(ctx.get("rank", 0) or 0) == 0


def _consts(ctx):
    progs = ctx["programs"]
    b = min(ctx["cfg"].runtime.decode_lane_buckets)
    return progs.decode[b].consts, bool(getattr(progs.decode[b], "admit", True))


def _put(mesh, x, dt):
    from ergo_tpu.runtime import programs as pg
    return pg._put_replicated(mesh, np.asarray(x, dt))


def _admission_error(e: Exception) -> bool:
    from ergo_tpu.runtime.compile import AdmissionError
    return isinstance(e, AdmissionError) or "RESOURCE_EXHAUSTED" in repr(e)


def spec_prompts(ctx: dict, key: str = "spec_prompts") -> list[list[int]]:
    spec = G.gate_spec(ctx)
    ps = spec.get(key)
    if not ps:
        raise ValueError(f"gate.{key} is empty: build it with scripts/make_gate_prompts.py --spec-prompts 21")
    return [[int(t) for t in p] for p in ps]


def spec_generate(ctx: dict, prompt: list[int], n_new: int, prog=None, cfg=None) -> dict:
    """Greedy spec generation on lane 0 through the PRODUCTION prefill chunks and spec_decode[1] (or the variant
    program `prog` built from `cfg`). -> tokens, tau histogram, health, calls."""
    from ergo_tpu.runtime import programs as pg
    ex, mesh = ctx["executor"], ctx["mesh"]
    cfg = cfg or ctx["cfg"]
    rt = cfg.runtime
    prog = prog if prog is not None else ctx["programs"].spec_decode[1]
    G._reset(ex)
    max_new = int(min(n_new, rt.max_seq - len(prompt)))
    out = G._prefill(ctx, prompt, 0, max_new)
    toks = [int(pg.read_replicated(out.token))]
    fin = bool(pg.read_replicated(out.finished))
    health = [bool(pg.read_replicated(out.health))]
    K = int(cfg.spec.k)
    hist = np.zeros(K + 1, np.int64)
    calls, t0 = 0, time.perf_counter()
    max_calls = max_new + 2
    while not fin and calls < max_calls:
        inp = pg.make_spec_decode_input(mesh, cfg, lanes=[0], n_rounds=int(cfg.spec.rounds_per_call))
        ex.state, o = prog(ex.weights, ex.state, inp)
        c = int(pg.read_replicated(o.counts)[0])
        row = pg.read_replicated(o.tokens)[0]
        toks += [int(t) for t in row[:c]]
        hist += pg.read_replicated(o.spec_stats)[0].astype(np.int64)
        health.append(bool(pg.read_replicated(o.health)))
        fin = bool(pg.read_replicated(o.finished)[0])
        calls += 1
    return {"tokens": toks, "hist": hist, "health": all(health), "calls": calls, "finished": fin,
            "seconds": round(time.perf_counter() - t0, 3)}


def spec_generate_lanes(ctx: dict, prompts: list[list[int]], n_new: int, b: int) -> list[dict]:
    """G-S1 multi-lane (track multilane-spec): greedy spec generation of up to b prompts AT ONCE, prompt j on lane j,
    through the production prefill chunks and spec_decode[b] at the engine's per-call K (spec.k_call(b, largest live
    context at dispatch): k_by_ctx capped by k_by_lanes); lanes finished inside a call stay dead rows until every lane
    finished. -> one spec_generate-shaped dict per prompt (tau histogram padded to max served K + 1) + "k_calls"."""
    from ergo_tpu.runtime import programs as pg
    ex, mesh, cfg = ctx["executor"], ctx["mesh"], ctx["cfg"]
    rt, sp = cfg.runtime, cfg.spec
    if not 1 <= len(prompts) <= b or b not in tuple(sp.lane_buckets):
        raise ValueError(f"spec_generate_lanes: {len(prompts)} prompts for bucket b={b} (spec.lane_buckets "
                         f"{tuple(sp.lane_buckets)})")
    G._reset(ex)
    kmax = max(sp.served_ks())
    lanes = list(range(b))
    res, fin, n = [], [], []
    for j, p in enumerate(prompts):
        out = G._prefill(ctx, p, j, int(min(n_new, rt.max_seq - len(p))))
        res.append({"tokens": [int(pg.read_replicated(out.token))], "hist": np.zeros(kmax + 1, np.int64),
                    "health": bool(pg.read_replicated(out.health)), "calls": 0, "finished": False, "seconds": 0.0})
        fin.append(bool(pg.read_replicated(out.finished)))
        n.append(len(p))
    k_calls: dict[int, int] = {}
    calls, t0 = 0, time.perf_counter()
    max_calls = n_new + 2
    while not all(fin) and calls < max_calls:
        K = sp.k_call(b, max(n[j] + len(res[j]["tokens"]) for j in range(len(prompts)) if not fin[j]))
        k_calls[K] = k_calls.get(K, 0) + 1
        inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=int(sp.rounds_per_call))
        ex.state, o = ctx["programs"].spec_program(K, b)(ex.weights, ex.state, inp)
        counts, rows = pg.read_replicated(o.counts), pg.read_replicated(o.tokens)
        stats, fins = pg.read_replicated(o.spec_stats), pg.read_replicated(o.finished)
        hl = bool(pg.read_replicated(o.health))
        for j in range(len(prompts)):
            res[j]["health"] &= hl
            if fin[j]:
                continue
            c = int(counts[j])
            res[j]["tokens"] += [int(t) for t in rows[j][:c]]
            res[j]["hist"][: K + 1] += stats[j].astype(np.int64)
            res[j]["calls"] += 1
            fin[j] = bool(fins[j])
        calls += 1
    dt = round(time.perf_counter() - t0, 3)
    for j, r in enumerate(res):
        r.update(finished=fin[j], seconds=dt, k_calls=dict(k_calls))
    return res


def score_rows(ctx: dict, ids: list[int], targets: list[int]) -> dict:
    """Production score program over `ids` (fresh state, lane 0, engine chunks) with explicit per-row targets
    (len(ids)): target logprob, argmax, argmax logprob per row (prefill path, no strict-thinking mask)."""
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    ex, rt = ctx["executor"], ctx["cfg"].runtime
    G._reset(ex)
    tl, am, al = [], [], []
    start = 0
    chunks = plan_prompt_chunks(len(ids), rt)
    for k, (cp, nv) in enumerate(chunks):
        inp = dict(G._base_input(0, 1, False), tokens=ids[start:start + nv], start=start, n_valid=nv,
                   finalize=k == len(chunks) - 1)
        out = ex.run({"op": "score", "cp": cp, "input": inp, "targets": list(targets[start:start + nv])})
        tl.append(pg.read_replicated(out.target_logprob)[:nv])
        am.append(pg.read_replicated(out.argmax)[:nv])
        al.append(pg.read_replicated(out.argmax_logprob)[:nv])
        start += nv
    return {"target_lp": np.concatenate(tl).astype(np.float64), "argmax": np.concatenate(am).astype(np.int64),
            "argmax_lp": np.concatenate(al).astype(np.float64)}


# ------------------------------------------------------------------------------------------------ replay programs
def _row_stats(cfg, logits, special_local, thinking, think_len, targets, alt):
    """logits f32 [T, V/C] local -> masked (strict-thinking) stats, replicated: target / alt logprob, argmax (lowest
    id on ties), argmax logprob, second-best logprob."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from ergo_tpu.config import CHIP
    from ergo_tpu.runtime import sampler as smp
    vc = logits.shape[-1]
    off = smp.chip_index().astype(jnp.int32) * vc
    mask = smp.thinking_mask(special_local, thinking, think_len, off)
    z = jnp.where(mask, -jnp.inf, logits.astype(jnp.float32))
    lse_loc = jax.nn.logsumexp(z, axis=-1)
    i1 = jnp.argmax(z, axis=-1)
    m1 = jnp.max(z, axis=-1)
    z2 = jnp.where(jnp.arange(vc)[None, :] == i1[:, None], -jnp.inf, z)
    m2 = jnp.max(z2, axis=-1)
    gath = lax.all_gather(jnp.stack([lse_loc, m1, (i1.astype(jnp.int32) + off).astype(jnp.float32), m2], -1),
                          CHIP, axis=0)                                                       # [C, T, 4]
    lse = jax.nn.logsumexp(gath[..., 0], axis=0)
    best = jnp.argmax(gath[..., 1], axis=0)                                                   # first max: lowest id
    pick = lambda j: jnp.take_along_axis(gath[..., j], best[None], axis=0)[0]  # noqa: E731
    amax, m1g, m2b = pick(2).astype(jnp.int32), pick(1), pick(3)
    others = jnp.where(jnp.arange(gath.shape[0])[:, None] == best[None, :], -jnp.inf, gath[..., 1])
    second = jnp.maximum(m2b, jnp.max(others, axis=0))

    def lp_of(t):
        loc = t - off
        own = (loc >= 0) & (loc < vc)
        v = jnp.where(own, jnp.take_along_axis(z, jnp.clip(loc, 0, vc - 1)[:, None], axis=-1)[:, 0], 0.0)
        v = jnp.where(own & jnp.isneginf(v), -1e30, v)          # masked: a finite huge negative (psum of -inf)
        return lax.psum(v, CHIP) - lse
    return {"target_lp": lp_of(targets), "alt_lp": lp_of(alt), "argmax": amax, "argmax_lp": m1g - lse,
            "second_lp": second - lse}


def build_replay(ctx: dict) -> SimpleNamespace:
    """Gate-only teacher-forced replay programs on the engine state (lane, positions given):
      rows(w, state, ids[R], pos0, lane, targets[R], alt[R], thinking[R], think_len[R])  the verify-shaped forward:
          R = K+1 rows of ONE lane at pos0..pos0+R-1 through decoder_layers_decode (taps + draft-context write, as
          spec_decode's verify), KV written at those positions;
      steps(w, state, ids[R], pos0, lane, n_valid, targets, alt, thinking, think_len)  n_valid <= R sequential
          one-row decode steps (decode[1]'s layer path, taps + context write), KV written.
    Both return (state, stats of _row_stats). Programs are `programs.Program`s (lazy AOT compile + admission)."""
    import functools
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.config import CHIP
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.state import SamplerConsts
    cfg, mesh = ctx["cfg"], ctx["mesh"]
    if not pg.spec_on(cfg):
        raise ValueError("spec replay needs cfg.spec.enabled")
    model, kvmod = pg.default_model(), pg.default_kv()
    consts, admit = _consts(ctx)
    from ergo_tpu.model.draft_weights import SpecWeights, draft_weight_specs
    w_specs = SpecWeights(target=model.weight_specs(cfg), draft=draft_weight_specs(cfg))
    s_specs = pg.state_specs(cfg, kvmod)
    c_specs = SamplerConsts(special_mask=P(CHIP))
    R = int(cfg.spec.k) + 1
    taps = tuple(cfg.spec.target_layer_ids)

    def layer(wl, dw, kv, dkv, ids, lanes, pos, valid):
        from ergo_tpu.spec.draft import context_update_decode
        h = model.embed_decode(cfg, wl, ids)
        kv, h, aux = model.decoder_layers_decode(cfg, wl, kv, h, lanes, pos, valid, tap_layers=taps)
        dkv = context_update_decode(cfg, dw, (wl.rope_cos, wl.rope_sin), dkv, aux, lanes, pos, valid,
                                    **pg._draft_kw(cfg))
        return kv, dkv, model.final_logits(cfg, wl, h).astype(jnp.float32)

    def rows_body(w, st, ids, pos0, lane, tg, alt, th, tl, consts_):
        wt, dw = pg._split_w(cfg, w)
        wl = model.local_view(wt)
        lanes = jnp.full((R,), lane, jnp.int32)
        pos = pos0 + jnp.arange(R, dtype=jnp.int32)
        kv, dkv, logits = layer(wl, dw, pg._squeeze(st.kv), st.dkv, ids, lanes, pos, jnp.ones((R,), jnp.bool_))
        s = _row_stats(cfg, logits, consts_.special_mask, th, tl, tg, alt)
        return dataclasses.replace(st, kv=pg._unsqueeze(kv), dkv=dkv), s

    def steps_body(w, st, ids, pos0, lane, n_valid, tg, alt, th, tl, consts_):
        wt, dw = pg._split_w(cfg, w)
        wl = model.local_view(wt)

        def one(carry, r):
            kv, dkv = carry
            sl = lambda a: lax.dynamic_slice_in_dim(a, r, 1)  # noqa: E731
            kv, dkv, logits = layer(wl, dw, kv, dkv, sl(ids), lane[None], (pos0 + r)[None], (r < n_valid)[None])
            s = _row_stats(cfg, logits, consts_.special_mask, sl(th), sl(tl), sl(tg), sl(alt))
            return (kv, dkv), {k: v[0] for k, v in s.items()}
        (kv, dkv), ss = lax.scan(one, (pg._squeeze(st.kv), st.dkv), jnp.arange(R, dtype=jnp.int32))
        return dataclasses.replace(st, kv=pg._unsqueeze(kv), dkv=dkv), ss

    def mk(name, body, n_in):
        fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(w_specs, s_specs) + (P(),) * n_in + (c_specs,),
                                   out_specs=(s_specs, P()), check_vma=False), donate_argnums=(1,))
        return pg.Program(name, fn, consts, cfg, ctx.get("receipt"), admit)
    return SimpleNamespace(R=R, rows=mk(f"gate_spec_replay_rows_r{R}", rows_body, 7),
                           steps=mk(f"gate_spec_replay_steps_r{R}", steps_body, 8))


def _stats_np(s) -> dict:
    from ergo_tpu.runtime import programs as pg
    out = {k: pg.read_replicated(v) for k, v in s.items()}
    for k in ("target_lp", "alt_lp", "argmax_lp", "second_lp"):
        v = out[k].astype(np.float64)
        out[k] = np.where(v < -1e29, -np.inf, v)
    out["argmax"] = out["argmax"].astype(np.int64)
    return out


def replay_sequence(ctx: dict, rp: SimpleNamespace, prompt: list[int], S: list[int], anchors) -> dict:
    """Teacher-forced decode-path replay of the generated tokens S after `prompt` (fresh state, lane 0): the
    production prefill of the prompt, then one-row steps over S[0..m-2] predicting S[1..m-1]; at each anchor j (a
    call boundary) first the R-row verify-shaped forward predicting S[j..j+R-1] on the same state.
    -> {"prefill_token", "steps": per-row stats [m] (row j predicts S[j]; row 0 = NaN, the prefill's), "rows": {j:
    stats [R]}, "anchors"}."""
    from ergo_tpu.config import CTRL
    from ergo_tpu.runtime import programs as pg
    ex, mesh, cfg = ctx["executor"], ctx["mesh"], ctx["cfg"]
    n, m, R = len(prompt), len(S), rp.R
    th, tl = thinking_states(S, prompt[-1] == CTRL["ctrl1"])
    S_ext = list(S) + [0] * (R + 2)
    G._reset(ex)
    out = G._prefill(ctx, prompt, 0, max(1, int(min(m, cfg.runtime.max_seq - n))))
    tok0 = int(pg.read_replicated(out.token))
    keys = ("target_lp", "alt_lp", "argmax", "argmax_lp", "second_lp")
    steps = {k: np.full(m, np.nan) for k in keys}
    steps["argmax"] = np.full(m, -1, np.int64)
    rows: dict[int, dict] = {}
    anc = sorted({int(a) for a in anchors})
    th_x = np.concatenate([th, np.zeros(R + 2, bool)])
    tl_x = np.concatenate([tl, np.zeros(R + 2, np.int32)])

    def inputs(j, nv):
        ids = np.array([S_ext[j - 1 + r] if r < nv else 0 for r in range(R)], np.int32)
        tg = np.array([S_ext[j + r] if r < nv else 0 for r in range(R)], np.int32)
        alt = np.array([S_ext[j + r + 1] if (r < nv and j + r + 1 < m) else 0 for r in range(R)], np.int32)
        return ids, tg, alt, th_x[j:j + R].copy(), tl_x[j:j + R].copy()
    j = 1
    while j <= m - 1:
        if j in anc:
            ids, tg, alt, t_h, t_l = inputs(j, R)
            ex.state, s = rp.rows(ex.weights, ex.state, _put(mesh, ids, np.int32), _put(mesh, n + j - 1, np.int32),
                                  _put(mesh, 0, np.int32), _put(mesh, tg, np.int32), _put(mesh, alt, np.int32),
                                  _put(mesh, t_h, bool), _put(mesh, t_l, np.int32))
            rows[j] = _stats_np(s)
        nxt = min([a for a in anc if a > j] + [m])
        nv = int(min(R, nxt - j))
        ids, tg, alt, t_h, t_l = inputs(j, nv)
        ex.state, s = rp.steps(ex.weights, ex.state, _put(mesh, ids, np.int32), _put(mesh, n + j - 1, np.int32),
                               _put(mesh, 0, np.int32), _put(mesh, nv, np.int32), _put(mesh, tg, np.int32),
                               _put(mesh, alt, np.int32), _put(mesh, t_h, bool), _put(mesh, t_l, np.int32))
        st = _stats_np(s)
        for k in keys:
            steps[k][j:j + nv] = st[k][:nv]
        j += nv
    return {"prefill_token": tok0, "steps": steps, "rows": rows, "anchors": anc, "thinking": (th, tl)}


def default_anchors(m: int, R: int, every: int, count: int, extra=()) -> list[int]:
    """Anchor j (the row predicting S[j]) at 1 + every*a, a < count, plus `extra`; kept when S[j..j+R-1] exist."""
    cand = [1 + every * a for a in range(int(count))] + [int(x) for x in extra or ()]
    return sorted({j for j in cand if 1 <= j and j + R - 1 <= m - 1})


# ------------------------------------------------------------------------------------------------ G-S1 / G-S3
def judge_prompt(ctx: dict, rp, prompt: list[int], S: list[int], *, gs3_every: int, gs3_count: int,
                 gs3_extra=()) -> dict:
    """All device passes of one prompt + the per-token classes (G-S1) and the anchor rows (G-S3)."""
    from ergo_tpu.config import CTRL
    vals, _ = _vals(ctx)
    special = np.asarray(ctx["mask"], bool)
    n, m = len(prompt), len(S)
    ids = list(prompt) + list(S)
    sc = score_rows(ctx, ids, ids[1:] + [0])
    sc_ctrl = score_rows(ctx, ids, ids[2:] + [0, 0])
    rows_p = slice(n - 1, n - 1 + m)
    gap_p = gap_of(S, sc["argmax"][rows_p], sc["argmax_lp"][rows_p], sc["target_lp"][rows_p])
    anchors = default_anchors(m, rp.R, gs3_every, gs3_count, gs3_extra)
    rep = replay_sequence(ctx, rp, prompt, S, anchors)
    st = rep["steps"]
    gap_d = gap_of(S, st["argmax"], st["argmax_lp"], st["target_lp"])
    gap_d[0] = 0.0 if rep["prefill_token"] == S[0] else np.inf
    th, tl = rep["thinking"]
    ban = banned(S, th, tl, special)
    gap = np.minimum(gap_p, gap_d)
    cls = classify(gap, ban, vals)
    # must-FAIL control: successor tokens c_j = S[j+1] on row j (j < m-1), the same two paths
    mc = m - 1
    C = np.asarray(S[1:], np.int64)
    gp_c = gap_of(C, sc_ctrl["argmax"][n - 1:n - 1 + mc], sc_ctrl["argmax_lp"][n - 1:n - 1 + mc],
                  sc_ctrl["target_lp"][n - 1:n - 1 + mc])
    gd_c = gap_of(C, st["argmax"][:mc], st["argmax_lp"][:mc], st["alt_lp"][:mc])
    if mc > 0:
        gd_c[0] = 0.0 if rep["prefill_token"] == C[0] else np.inf
    cls_c = classify(np.minimum(gp_c, gd_c), banned(C, th[:mc], tl[:mc], special), vals)
    # G-S3 pairs: verify rows vs the steps of the same rows; reference: prefill path vs steps on the same rows
    s3 = {"d": [], "agree": [], "d_ctrl": [], "agree_ctrl": [], "d_ref": [], "by_r": []}
    for j, rs in rep["rows"].items():
        R = rp.R
        stp = {k: np.asarray(st[k][j:j + R]) for k in ("target_lp", "argmax", "argmax_lp", "second_lp")}
        rw = {k: np.asarray(rs[k]) for k in ("target_lp", "argmax", "argmax_lp", "second_lp")}
        pr = s3_pairs(rw, stp, vals)
        pc = s3_pairs(rw, stp, vals, shift=1)
        s3["d"] += pr["d"].tolist()
        s3["agree"] += pr["agree"].tolist()
        s3["d_ctrl"] += pc["d"].tolist()
        s3["agree_ctrl"] += pc["agree"].tolist()
        s3["by_r"].append(pr["d"].tolist())
        lp_pre = sc["target_lp"][n - 1 + j:n - 1 + j + R]
        s3["d_ref"] += np.abs(lp_pre - stp["target_lp"]).tolist()
    return {"classes": cls, "classes_ctrl": cls_c, "gap_p": gap_p, "gap_d": gap_d, "banned": ban,
            "prefill_token_equal": rep["prefill_token"] == S[0], "anchors": rep["anchors"], "s3": s3,
            "thinking_open": prompt[-1] == CTRL["ctrl1"]}


def _token_table(j: dict, S: list[int], limit: int = 64) -> list[dict]:
    idx = np.flatnonzero(j["classes"] >= FRAGILE)[:limit]
    return [{"j": int(i), "tok": int(S[i]), "gap_prefill": float(j["gap_p"][i]), "gap_decode": float(j["gap_d"][i]),
             "class": CLASS_NAMES[int(j["classes"][i])], "banned": bool(j["banned"][i])} for i in idx]


def spec_greedy(ctx: dict) -> dict:
    """G-S1 (TPU) + G-S3 (GATES v2.2 §9). Gate keys: spec_prompts (required), n_new (512), gs3_every (64),
    gs3_count (8), gs3_anchors ({prompt index: [j, ...]} extra anchors, e.g. the first BAD token), free_running
    (true: the ordinary decode[1] free-running from the prompt, first divergence report-only), max_prompts,
    gs1_lanes (1; track multilane-spec: b > 1 generates the prompts b at a time in spec_decode[b] at the engine's
    capped K, spec_generate_lanes; every stream judged per prompt by the same re-prefill judge, same bars)."""
    cfg = ctx["cfg"]
    spec = G.gate_spec(ctx)
    vals, overridden = _vals(ctx)
    prompts = spec_prompts(ctx)[: int(spec.get("max_prompts", 10 ** 6))]
    n_new = int(spec.get("n_new", 512))
    every, count = int(spec.get("gs3_every", 64)), int(spec.get("gs3_count", 8))
    extra = {int(k): v for k, v in (spec.get("gs3_anchors") or {}).items()}
    lanes_b = int(spec.get("gs1_lanes", 1))
    if lanes_b > 1 and lanes_b not in tuple(cfg.spec.lane_buckets):
        raise ValueError(f"spec_greedy gs1_lanes {lanes_b} not in spec.lane_buckets {tuple(cfg.spec.lane_buckets)}")
    res: dict[str, Any] = {"n_new": n_new, "k": int(cfg.spec.k), "prompt_lens": [len(p) for p in prompts],
                           "bars_overridden": overridden, "invalid_reasons": []}
    if lanes_b > 1:
        res["spec_lanes"] = lanes_b
        res["k_calls"] = {}
    try:
        rp = build_replay(ctx)
        t0 = time.perf_counter()
        # compile both replay programs up front (a failed admission is recorded, not raised: DONT-REPEAT #40)
        from ergo_tpu.runtime import programs as pg
        ex, mesh = ctx["executor"], ctx["mesh"]
        z = lambda dt, n=rp.R: pg._sds(mesh, (n,), dt)  # noqa: E731
        sc = lambda dt: pg._sds(mesh, (), dt)  # noqa: E731
        rp.rows.compile(ex.weights, ex.state, z(np.int32), sc(np.int32), sc(np.int32), z(np.int32), z(np.int32),
                        z(np.bool_), z(np.int32))
        rp.steps.compile(ex.weights, ex.state, z(np.int32), sc(np.int32), sc(np.int32), sc(np.int32), z(np.int32),
                         z(np.int32), z(np.bool_), z(np.int32))
        res["replay_compile_s"] = round(time.perf_counter() - t0, 2)
    except Exception as e:  # noqa: BLE001
        if not _admission_error(e):
            raise
        res.update(ok=None, n_compared=0, n_expected=None, control={"ok": None},
                   invalid_reasons=[f"replay program admission failed: {e!r}"[:800]])
        return G.finish(ctx, "spec_greedy", res)
    health, cls_all, cls_ctrl_all, per = [], [], [], []
    s3 = {"d": [], "agree": [], "d_ctrl": [], "agree_ctrl": [], "d_ref": [], "by_r": []}
    n_cmp = n_exp = s3_exp = 0
    hist = np.zeros(int(cfg.spec.k) + 1 if lanes_b == 1 else max(cfg.spec.served_ks()) + 1, np.int64)
    detail = {}
    gens: dict[int, dict] = {}
    for i, p in enumerate(prompts):
        if lanes_b > 1:
            if i not in gens:
                grp = list(range(i, min(i + lanes_b, len(prompts))))
                out = spec_generate_lanes(ctx, [prompts[g] for g in grp], n_new, lanes_b)
                gens.update(zip(grp, out))
                for k_, c_ in out[0]["k_calls"].items():
                    res["k_calls"][str(k_)] = res["k_calls"].get(str(k_), 0) + c_
            gen = gens.pop(i)
        else:
            gen = spec_generate(ctx, p, n_new)
        S = gen["tokens"]
        health.append(gen["health"])
        hist += gen["hist"]
        j = judge_prompt(ctx, rp, p, S, gs3_every=every, gs3_count=count, gs3_extra=extra.get(i, ()))
        exp = G.expected_tokens(p, S, n_new, cfg.runtime.max_seq)
        n_exp += exp
        n_cmp += int(len(j["classes"])) if len(S) == exp else 0
        s3_exp += rp.R * len(default_anchors(len(S), rp.R, every, count, extra.get(i, ())))
        cls_all.append(j["classes"])
        cls_ctrl_all.append(j["classes_ctrl"])
        for k in s3:
            s3[k] += j["s3"][k]
        entry = {"prompt": i, "len": len(p), "n_gen": len(S), "expected": exp, "spec_calls": gen["calls"],
                 "spec_seconds": gen["seconds"], "acceptance": acceptance(gen["hist"]),
                 "prefill_token_equal": bool(j["prefill_token_equal"]), "anchors": j["anchors"],
                 "off_argmax": _token_table(j, S)}
        if not j["prefill_token_equal"]:
            res["invalid_reasons"].append(f"prompt {i}: replay prefill token != spec token 0 (non-deterministic "
                                          "prefill)")
        if spec.get("free_running", True):
            o, h = G.greedy_lanes(ctx, [p], n_new, min(cfg.runtime.decode_lane_buckets))
            health.extend(h)
            O = o[0]
            div = next((t for t in range(min(len(O), len(S))) if O[t] != S[t]), None)
            entry["free_running"] = {"identical": O == S, "first_divergence": div,
                                     "class_at_divergence": None if div is None else
                                     CLASS_NAMES[int(j["classes"][div])],
                                     "gap_at_divergence": None if div is None else
                                     float(min(j["gap_p"][div], j["gap_d"][div]))}
        per.append(entry)
        detail[f"p{i}"] = np.stack([np.asarray(S, np.float64), j["gap_p"], j["gap_d"],
                                    j["classes"].astype(np.float64)])
        from ergo_tpu.runtime import observe
        observe.log("spec_greedy_prompt", prompt=i, len=len(p), n_gen=len(S),
                    classes=np.bincount(j["classes"], minlength=4).tolist(), L=entry["acceptance"]["L"])
    s1 = s1_verdict(cls_all, vals)
    s1c = s1_verdict(cls_ctrl_all, vals)
    s3v = s3_verdict(np.asarray(s3["d"]), np.asarray(s3["agree"], bool), vals)
    s3c = s3_verdict(np.asarray(s3["d_ctrl"]), np.asarray(s3["agree_ctrl"], bool), vals)
    d_ref = np.asarray(s3["d_ref"], np.float64)
    by_r = np.asarray(s3["by_r"], np.float64) if s3["by_r"] else np.zeros((0, 0))
    s3v.update(n_rows_expected=s3_exp, d_ref_p90=float(np.quantile(d_ref, 0.9)) if d_ref.size else None,
               p90_by_row=[float(x) for x in np.quantile(by_r, 0.9, axis=0)] if by_r.size else [])
    if s3v["n_rows"] != s3_exp or s3_exp == 0:
        res["invalid_reasons"].append(f"G-S3 rows {s3v['n_rows']} != expected {s3_exp}")
    res.update(gs1=s1, gs3=s3v, health=all(health), acceptance=acceptance(hist), per_prompt=per,
               n_compared=n_cmp, n_expected=n_exp,
               control={"ok": bool(s1c["ok"] or s3c["ok"]), "gs1": {k: s1c[k] for k in ("ok", "pooled")},
                        "gs3": {k: s3c.get(k) for k in ("ok", "p90", "top1_share")}},
               ok=bool(s1["ok"] and s3v["ok"] and all(health)))
    G.gate_progress(ctx, "spec_greedy", gs1_pooled=s1["pooled"], gs3_p90=s3v.get("p90"), health=res["health"],
                    acceptance=res["acceptance"])
    if _rank0(ctx):
        try:
            d = run_dir(ctx)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "spec_greedy_tokens.npz", **detail)
            res["detail_file"] = str(d / "spec_greedy_tokens.npz")
        except OSError as e:
            res["detail_write_error"] = repr(e)
    return G.finish(ctx, "spec_greedy", res)


# ------------------------------------------------------------------------------------------------ G-S0
VARIANTS = (
    {"name": "causal_bf16_block", "block_causal": True, "embed_cast": "bf16", "query_rows": "block"},
    {"name": "causal_f32_block", "block_causal": True, "embed_cast": "f32", "query_rows": "block"},
    {"name": "bidir_bf16_block", "block_causal": False, "embed_cast": "bf16", "query_rows": "block"},
    {"name": "bidir_bf16_k", "block_causal": False, "embed_cast": "bf16", "query_rows": "k"},
)


def _variant_of(cfg) -> dict:
    sp = cfg.spec
    return {"block_causal": bool(sp.block_causal), "embed_cast": sp.embed_cast, "query_rows": sp.query_rows}


def variant_cfg(cfg, v: dict):
    return dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, block_causal=bool(v["block_causal"]),
                                                             embed_cast=v["embed_cast"], query_rows=v["query_rows"]))


def census_check(ctx: dict) -> dict:
    """§3 collective table vs the COMPILED spec_decode[1] and decode[1] (the startup executables), whether or not
    the compile-time census ran (`compile_census_skip: ["collectives"]` keeps a mismatch from killing the launch;
    this check then fails the gate instead). `suggested_collective_table` = the observed counts by kind, ready for
    --spec-json '{"collective_table": ...}' after the SPEC-DECODE §3 table is updated."""
    from collections import Counter
    from ergo_tpu.runtime import hlo_checks
    from ergo_tpu.runtime import programs as pg
    cfg, progs = ctx["cfg"], ctx["programs"]
    table = pg.spec_collective_table(cfg)
    out: dict[str, Any] = {"table": {k: table.get(k) for k in ("spec_round", "decode_spec")},
                           "override": cfg.spec.to_json().get("collective_table") or None, "programs": {}}
    sugg = {}
    ok = True
    for name, prog in (("spec_round", (progs.spec_decode or {}).get(1)), ("decode_spec", progs.decode.get(1))):
        if prog is None or getattr(prog, "compiled", None) is None:
            out["programs"][name] = {"ok": None, "error": "not compiled"}
            ok = False
            continue
        summary = hlo_checks.collective_summary(prog.compiled.as_text() or "")
        seen = hlo_checks.summarize(summary)
        by_kind = dict(Counter(s["kind"] for s in summary))
        sugg[name] = by_kind
        try:
            hlo_checks.check_collectives(summary, table[name])
            out["programs"][name] = {"ok": True, "observed": seen}
        except hlo_checks.HloAdmissionError as e:
            out["programs"][name] = {"ok": False, "observed": seen, "error": str(e)[:500]}
            ok = False
    out["ok"] = ok
    out["suggested_collective_table"] = sugg
    return out


def _wiring_prompts(ctx: dict) -> list[list[int]]:
    spec = G.gate_spec(ctx)
    ps = spec_prompts(ctx)
    k = int(spec.get("wiring_prompts", 8))
    if len(ps) <= k:
        return ps
    idx = sorted({int(round(x)) for x in np.linspace(0, len(ps) - 1, k)})
    return [ps[i] for i in idx]


def spec_wiring(ctx: dict, *, phase: str = "startup", name: str = "spec_wiring") -> dict:
    """G-S0 (GATES v2.2 §9). phase "startup": the startup spec_decode[1] only (no compile) + the §3 census;
    phase "variants": every VARIANTS entry (the startup one reuses its program, the others compile lazily; a failed
    admission is recorded) + the one-block dump for scripts/spec_wiring_ref.py. Gate keys: spec_prompts,
    wiring_prompts (8), wiring_n_new (256), variants (names), dump (phase variants: true), census (true)."""
    from ergo_tpu.runtime import observe
    from ergo_tpu.runtime import programs as pg
    cfg = ctx["cfg"]
    spec = G.gate_spec(ctx)
    vals, overridden = _vals(ctx)
    prompts = _wiring_prompts(ctx)
    n_new = int(spec.get("wiring_n_new", 256))
    K = int(cfg.spec.k)
    res: dict[str, Any] = {"phase": phase, "k": K, "prompt_lens": [len(p) for p in prompts], "n_new": n_new,
                           "bars_overridden": overridden, "invalid_reasons": [], "variants": {}}
    start_v = _variant_of(cfg)
    if phase == "startup":
        todo = [dict(start_v, name="startup")]
    else:
        want = spec.get("variants")
        todo = [v for v in VARIANTS if want is None or v["name"] in want]
    health, n_cmp, n_exp = [], 0, 0
    ctrl_hist = np.zeros(K + 1, np.int64)
    first_tokens = None
    consts, admit = _consts(ctx)
    for v in todo:
        is_start = all(v[k] == start_v[k] for k in ("block_causal", "embed_cast", "query_rows"))
        entry: dict[str, Any] = {k: v[k] for k in ("block_causal", "embed_cast", "query_rows")}
        entry["startup_program"] = is_start
        prog, cfg_v = None, cfg
        if is_start:
            prog = ctx["programs"].spec_decode[1]
        else:
            cfg_v = variant_cfg(cfg, v)
            try:
                t0 = time.perf_counter()
                prog = pg.build_programs(cfg_v, ctx["mesh"], consts, receipts=ctx.get("receipt"),
                                         admit=admit).spec_decode[1]
                prog.compile(ctx["executor"].weights, ctx["executor"].state, pg.abstract_spec_input(cfg_v,
                                                                                                    ctx["mesh"], 1))
                entry["compile_s"] = round(time.perf_counter() - t0, 2)
            except Exception as e:  # noqa: BLE001
                if not _admission_error(e):
                    raise
                entry["error"] = f"admission: {e!r}"[:600]
                res["variants"][v["name"]] = entry
                observe.log("spec_wiring_variant", variant=v["name"], error=entry["error"], alarm=True)
                continue
        hist = np.zeros(K + 1, np.int64)
        toks_v = []
        for p in prompts:
            g = spec_generate(ctx, p, n_new, prog=prog, cfg=cfg_v)
            hist += g["hist"]
            health.append(g["health"])
            toks_v.append(g["tokens"])
            n_exp += G.expected_tokens(p, g["tokens"], n_new, cfg.runtime.max_seq)
            n_cmp += len(g["tokens"])
        entry["acceptance"] = acceptance(hist)
        entry["per_prompt_L"] = None
        res["variants"][v["name"]] = entry
        if first_tokens is None:
            first_tokens = toks_v
            for t in toks_v:
                ctrl_hist += shifted_draft_hist(t, K)
        observe.log("spec_wiring_variant", variant=v["name"], **{k: entry["acceptance"][k] for k in (
            "mean_accepted", "L", "by_position")})
        if not is_start:
            prog.compiled = None              # free the executable before the next variant
    means = {k: e["acceptance"]["mean_accepted"] for k, e in res["variants"].items() if "acceptance" in e}
    best = max(means.values()) if means else 0.0
    res["best_variant"] = max(means, key=means.get) if means else None
    res["best_mean_accepted"] = best
    res["wiring_wrong"] = best < float(vals["spec_s0_floor"])
    ok = bool(means) and best >= float(vals["spec_s0_accept"]) and all(health)
    if spec.get("census", True) and phase == "startup":
        res["census"] = census_check(ctx)
        ok = ok and bool(res["census"]["ok"])
    if phase != "startup" and spec.get("dump", True):
        try:
            res["dump"] = wiring_dump(ctx, prompts)
        except Exception as e:  # noqa: BLE001
            if not _admission_error(e):
                raise
            res["dump"] = {"error": f"admission: {e!r}"[:600]}
    ctl = acceptance(ctrl_hist)
    res["control"] = {"ok": ctl["mean_accepted"] >= float(vals["spec_s0_accept"]), "shifted_drafts": ctl}
    res.update(health=all(health), ok=ok, n_compared=n_cmp, n_expected=n_exp,
               bars={k: vals[k] for k in ("spec_s0_accept", "spec_s0_floor", "spec_s0_hidden_rel")})
    G.gate_progress(ctx, name, means=means, best=best, census_ok=(res.get("census") or {}).get("ok"))
    return G.finish(ctx, name, res)


# ------------------------------------------------------------------------------------------------ one-block dump
DUMP_NAME = "spec_wiring_dump.npz"


def wiring_dump(ctx: dict, prompts: list[list[int]], *, top: int = 32) -> dict:
    """ONE gate-only program on a fresh chunk-sized target KV: prefill of a prompt (<= the largest prefill chunk)
    through layer max(taps) with the spec taps -> the production draft-context path (context_update_prefill) ->
    the production draft block + greedy Markov chain at the anchor (the prefill's next token, position n). Outputs
    (replicated): the taps [n, n_taps*H], draft hidden [n_q, H], base logits U [n_q, V], drafts [K]. A second tiny
    program gathers the target embedding rows (anchor, mask) and lm_head rows of the top-`top` ids of every U row +
    the drafts. Written (rank 0) to <run_dir>/spec_wiring_dump.npz for scripts/spec_wiring_ref.py."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.model.embed_head import embed_rows
    from ergo_tpu.model.layers import all_gather_chip, psum_chip
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.compile import compile_program
    from ergo_tpu.spec.draft import context_update_prefill, draft_round, variant_of
    cfg, mesh, ex = ctx["cfg"], ctx["mesh"], ctx["executor"]
    model, kvmod = pg.default_model(), pg.default_kv()
    cmax = max(cfg.runtime.prefill_chunks)
    spec = G.gate_spec(ctx)
    cand = [p for p in prompts if len(p) <= cmax]
    if not cand:
        raise ValueError(f"no wiring prompt fits one prefill chunk ({cmax})")
    p = cand[min(int(spec.get("dump_prompt", 0)), len(cand) - 1)]
    n = len(p)
    cp = next(c for c in sorted(cfg.runtime.prefill_chunks) if c >= n)
    taps = tuple(cfg.spec.target_layer_ids)
    K = int(cfg.spec.k)
    var = variant_of(cfg)
    n_run = max(taps) + 1
    cfg_run = G._with_layers(cfg, n_run)
    cfg_kv = dataclasses.replace(cfg_run, runtime=dataclasses.replace(cfg_run.runtime, max_seq=cp))
    # anchor = the production prefill's next token on the real engine state
    from ergo_tpu.runtime import programs as _pg
    G._reset(ex)
    anchor = int(_pg.read_replicated(G._prefill(ctx, p, 0, 1).token))
    G._reset(ex)
    from ergo_tpu.model.draft_weights import SpecWeights, draft_weight_specs
    w_specs = SpecWeights(target=model.weight_specs(cfg), draft=draft_weight_specs(cfg))
    s_specs = pg.state_specs(cfg_kv, kvmod)
    small = dataclasses.replace(ex.state, kv=kvmod.init_kv(cfg_kv, mesh))

    def body(w, st, toks, n_valid, anc):
        wt, dw = pg._split_w(cfg, w)
        wl = model.local_view(wt)
        rope = (wl.rope_cos, wl.rope_sin)
        h = model.embed_prefill(cfg, wl, toks)
        _, _, aux = model.decoder_layers_prefill(cfg_run, wl, pg._squeeze(st.kv), h, jnp.int32(0), jnp.int32(0),
                                                 n_valid, tap_layers=taps)
        dkv = context_update_prefill(cfg, dw, rope, st.dkv, aux, jnp.int32(0), jnp.int32(0), n_valid,
                                     **pg._draft_kw(cfg))
        out = draft_round(cfg, dw, wl.embed, wl.lm_head, rope, dkv, jnp.zeros((1,), jnp.int32), anc[None],
                          n_valid[None], K, mode="bf16", var=var)
        return {"taps": all_gather_chip(aux, axis=0), "hidden": out["hidden"][0],
                "U": all_gather_chip(out["U"][0], axis=1), "drafts": out["drafts"][0].astype(jnp.int32)}

    fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(w_specs, s_specs, P(), P(), P()), out_specs=P(),
                               check_vma=False))
    toks = np.zeros((cp,), np.int32)
    toks[:n] = p
    args = (ex.weights, small, _put(mesh, toks, np.int32), _put(mesh, n, np.int32), _put(mesh, anchor, np.int32))
    t0 = time.perf_counter()
    comp = compile_program(f"gate_spec_wiring_probe_{cp}_l{n_run}", fn, *args, cfg=cfg, receipts=ctx.get("receipt"),
                           lint_dots=False, admit_memory=_consts(ctx)[1], scan_compile_log=False)
    o = comp(*args)
    del small
    rd = {k: pg.read_replicated(v) for k, v in o.items()}
    U = rd["U"].astype(np.float32)
    drafts = rd["drafts"].astype(np.int64)
    sel = sorted(set(np.argsort(-U, axis=1)[:, :top].reshape(-1).tolist()) | set(drafts.tolist()))

    def rows_body(w, ids):
        wt, _ = pg._split_w(cfg, w)
        wl = model.local_view(wt)
        return (psum_chip(embed_rows(cfg, wl.embed, ids[:2]), cfg),
                psum_chip(embed_rows(cfg, wl.lm_head, ids[2:]), cfg))
    ids = np.asarray([anchor, int(cfg.draft.mask_token_id)] + sel, np.int32)
    fn2 = jax.jit(jax.shard_map(rows_body, mesh=mesh, in_specs=(w_specs, P()), out_specs=P(), check_vma=False))
    args2 = (ex.weights, _put(mesh, ids, np.int32))
    e2, lm = compile_program(f"gate_spec_wiring_rows_{len(ids)}", fn2, *args2, cfg=cfg, receipts=ctx.get("receipt"),
                             lint_dots=False, admit_memory=False, scan_compile_log=False)(*args2)
    info = {"prompt_len": n, "anchor": anchor, "cp": cp, "layers_run": n_run, "taps": list(taps), "k": K,
            "variant": _variant_of(cfg), "n_query": int(rd["hidden"].shape[0]), "n_sel": len(sel),
            "probe_s": round(time.perf_counter() - t0, 2),
            "hidden_finite": bool(np.isfinite(rd["hidden"]).all()), "drafts": drafts.tolist()}
    if _rank0(ctx):
        d = run_dir(ctx)
        d.mkdir(parents=True, exist_ok=True)
        path = d / DUMP_NAME
        np.savez_compressed(
            path, taps=rd["taps"][:n].astype(np.float32), positions=np.arange(n, dtype=np.int64),
            prompt=np.asarray(p, np.int64), anchor=np.int64(anchor), pos=np.int64(n), k=np.int64(K),
            block_causal=np.bool_(cfg.spec.block_causal), embed_cast=np.str_(cfg.spec.embed_cast),
            n_query=np.int64(rd["hidden"].shape[0]), hidden=rd["hidden"].astype(np.float32), U=U, drafts=drafts,
            sel_ids=np.asarray(sel, np.int64), lm_rows=pg.read_replicated(lm).astype(np.float32),
            embed_rows=pg.read_replicated(e2).astype(np.float32), mask_token_id=np.int64(cfg.draft.mask_token_id),
            meta=np.str_(json.dumps(info)))
        info["file"] = str(path)
    G._reset(ex)
    return info


__all__ = ["binom_quantile", "thinking_states", "banned", "gap_of", "classify", "s1_verdict", "s3_pairs",
           "s3_verdict", "acceptance", "shifted_draft_hist", "spec_generate", "score_rows", "build_replay",
           "replay_sequence", "default_anchors", "judge_prompt", "spec_greedy", "VARIANTS", "variant_cfg",
           "census_check", "spec_wiring", "wiring_dump", "DUMP_NAME"]
