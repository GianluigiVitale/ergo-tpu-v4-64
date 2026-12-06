"""Harness of the spec-round tests (SPEC-DECODE §8 G-S1 CPU, tests/spec/test_spec_greedy.py, test_spec_engine.py):
a well-conditioned TINY target ("stable" profile, 4 layers: dense local, MoE local x2, MoE global; window 16) + the
TINY DSpark draft, spec enabled with K = 4 and the local ring slack 8 (W_ring 24), programs on 32 fake CPU devices.

Drivers run whole requests through the PROGRAMS (prefill chunks, then decode[b] or spec_decode[b] calls until the
lane finishes) and return the generated tokens + finish reason, so spec and non-spec runs compare token by token.
The test-only draft hook (`programs.build_programs(spec_draft_hook=...)`) replaces the drafts by a table lookup:
mode 0 = the real TINY draft; mode 1 = table[lane, pos + 1 + i] (oracle / always-wrong / random tables).
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import plan_prompt_chunks

K = 4
SLACK = 8
KERNELS = {"moe": "xla", "attn_decode": "xla", "attn_prefill": "xla"}
TABLE_PAD = 16


def target_dict():
    from tests.model.helpers import tiny_dict
    return tiny_dict(4)


def make_cfg(*, spec_enabled=True, slack=SLACK, spec_extra=None, **runtime):
    """Spec config (or the same TINY geometry with spec off) on the (8, 4) mesh."""
    from tests.spec.conftest import spec_config
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    kern = dict(TINY_RUNTIME["kernels"])
    kern.update(KERNELS)
    if spec_enabled:
        cfg = spec_config(target=target_dict(), spec={"k": K, **(spec_extra or {})}, kernels=kern, local_ring_slack=slack,
                          **runtime)
    else:
        rt = dict(TINY_RUNTIME)
        rt.update(runtime)
        rt["kernels"] = kern
        rt["local_ring_slack"] = slack
        cfg = Config.load(target_dict(), **rt)
    cfg.validate(device_count=32)
    return cfg


def unvalidated(cfg, **runtime):
    """cfg with runtime fields replaced WITHOUT validate() (mutants: slack 0 under spec)."""
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, **runtime))


@lru_cache(maxsize=None)
def target_state(tmpdir: str):
    from ergo_tpu.reference.naive import load_state
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    make_checkpoint(tmpdir, target_dict(), seed=0, profile="stable")
    return load_state(tmpdir)[1]


def special_mask(cfg):
    from ergo_tpu.reference.naive import default_special_ids
    m = np.zeros(cfg.model.vocab_size, bool)
    m[list(default_special_ids(cfg.model.vocab_size))] = True
    return m


def weights(cfg, mesh, state, draft_state=None):
    from tests.model.helpers import build_weights
    tw = build_weights(cfg, mesh, state)
    if not pg.spec_on(cfg):
        return tw
    from ergo_tpu.loader.draft import draft_from_state_dict
    from ergo_tpu.model.draft_weights import SpecWeights
    return SpecWeights(target=tw, draft=draft_from_state_dict(cfg, mesh, draft_state))


def table_hook(drafts, lanes, tok, pos, arg):
    """Test draft hook: arg = (mode int32 [], table int32 [B, S_max + TABLE_PAD])."""
    mode, table = arg
    k = drafts.shape[1]
    idx = jnp.clip(pos[:, None] + 1 + jnp.arange(k, dtype=jnp.int32)[None, :], 0, table.shape[1] - 1)
    t = table[lanes[:, None], idx]
    return jnp.where(mode == 0, drafts, t)


def hook_arg(cfg, mesh, mode: int, table=None):
    B, S = cfg.runtime.batch_lanes, cfg.runtime.max_seq
    t = np.zeros((B, S + TABLE_PAD), np.int32) if table is None else np.asarray(table, np.int32)
    assert t.shape == (B, S + TABLE_PAD)
    return (pg._put_replicated(mesh, np.asarray(mode, np.int32)), pg._put_replicated(mesh, t))


def oracle_table(cfg, lane_seqs: dict[int, list[int]], *, shift: int = 0, rand_seed: int | None = None):
    """table[lane, p] = token at position p of the lane's full sequence (prompt + generated) (+shift mod V);
    rand_seed: uniform random ids instead."""
    B, S, V = cfg.runtime.batch_lanes, cfg.runtime.max_seq, cfg.model.vocab_size
    if rand_seed is not None:
        return np.random.default_rng(rand_seed).integers(0, V, (B, S + TABLE_PAD)).astype(np.int32)
    t = np.zeros((B, S + TABLE_PAD), np.int32)
    for lane, seq in lane_seqs.items():
        seq = np.asarray(seq, np.int64)
        t[lane, : len(seq)] = (seq + shift) % V
        t[lane, len(seq):] = (7 + shift) % V
    return t


# ------------------------------------------------------------------------------------------------ drivers
@dataclasses.dataclass
class Result:
    tokens: list[int]
    reason: int
    calls: int = 0
    stats: np.ndarray | None = None


def prefill(progs, cfg, mesh, w, st, ids, lane, *, max_new, thinking_open=False, temperature=0.0, top_p=1.0, seed=0):
    start = 0
    chunks = plan_prompt_chunks(len(ids), cfg.runtime)
    out = None
    for i, (cp, nv) in enumerate(chunks):
        inp = pg.make_prefill_input(mesh, cp=cp, lane=lane, tokens=ids[start:start + nv], start=start, n_valid=nv,
                                    finalize=i == len(chunks) - 1, max_new=max_new, temperature=temperature,
                                    top_p=top_p, seed=seed, thinking_open=thinking_open)
        st, out = progs.prefill[cp](w, st, inp)
        start += nv
    return st, int(pg.read_replicated(out.token)), bool(pg.read_replicated(out.finished)), \
        int(pg.read_replicated(out.finish_reason))


def _bucket_lanes(lane, B, b):
    return [lane] + [i for i in range(B) if i != lane][: b - 1]


def run_request(progs, cfg, mesh, w, ids, *, max_new, spec: bool, arg=None, lane=0, b=1, state=None,
                thinking_open=False, max_calls=200):
    """One request on `lane` (the other lanes idle): prefill + decode[b] (spec False) or spec_decode[b] calls."""
    st = state if state is not None else progs.init_state()
    st, tok, fin, reason = prefill(progs, cfg, mesh, w, st, ids, lane, max_new=max_new, thinking_open=thinking_open)
    toks = [tok]
    calls = 0
    stats = np.zeros((K + 1,), np.int64)
    while not fin:
        lanes = _bucket_lanes(lane, cfg.runtime.batch_lanes, b)
        if spec:
            inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=cfg.spec.rounds_per_call)
            args = (w, st, inp) if arg is None else (w, st, inp, arg)
            st, o = progs.spec_decode[b](*args)
            stats += pg.read_replicated(o.spec_stats)[lane]
        else:
            inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=cfg.runtime.decode_steps_per_call)
            st, o = progs.decode[b](w, st, inp)
        assert bool(pg.read_replicated(o.health))
        c = int(pg.read_replicated(o.counts)[lane])
        row = pg.read_replicated(o.tokens)[lane]
        assert (row[:c] >= 0).all() and (row[c:] == -1).all()
        toks += [int(t) for t in row[:c]]
        fin = bool(pg.read_replicated(o.finished)[lane])
        reason = int(pg.read_replicated(o.finish_reason)[lane])
        calls += 1
        assert calls < max_calls
    return Result(toks, reason, calls, stats), st


def run_multi(progs, cfg, mesh, w, reqs, *, spec: bool, arg=None, b=4, max_calls=200):
    """Several requests live at once: reqs = [(lane, ids, max_new)], each prefilled on its lane, then decode[b] or
    spec_decode[b] calls over ONE lane bucket (the req lanes first, padded with idle lanes) until every lane finished
    (finished lanes stay in the bucket as dead rows). -> {lane: Result}."""
    st = progs.init_state()
    res, fin = {}, {}
    for lane, ids, max_new in reqs:
        st, tok, f, reason = prefill(progs, cfg, mesh, w, st, ids, lane, max_new=max_new)
        res[lane], fin[lane] = Result([tok], reason), f
    req_lanes = [lane for lane, _, _ in reqs]
    lanes = (req_lanes + [i for i in range(cfg.runtime.batch_lanes) if i not in req_lanes])[:b]
    assert len(lanes) == b and set(req_lanes) <= set(lanes)
    calls = 0
    while not all(fin.values()):
        if spec:
            inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=cfg.spec.rounds_per_call)
            st, o = progs.spec_decode[b](*((w, st, inp) if arg is None else (w, st, inp, arg)))
        else:
            inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=cfg.runtime.decode_steps_per_call)
            st, o = progs.decode[b](w, st, inp)
        assert bool(pg.read_replicated(o.health))
        counts, rows = pg.read_replicated(o.counts), pg.read_replicated(o.tokens)
        fins, reasons = pg.read_replicated(o.finished), pg.read_replicated(o.finish_reason)
        if spec:
            stats = pg.read_replicated(o.spec_stats)
        for lane in req_lanes:
            c = int(counts[lane])
            if fin[lane]:
                assert c == 0, (lane, c)                      # a finished lane emits nothing
                continue
            assert (rows[lane][:c] >= 0).all() and (rows[lane][c:] == -1).all()
            res[lane].tokens += [int(t) for t in rows[lane][:c]]
            if spec:
                res[lane].stats = stats[lane] + (0 if res[lane].stats is None else res[lane].stats)
            fin[lane] = bool(fins[lane])
            res[lane].reason = int(reasons[lane])
            res[lane].calls += 1
        calls += 1
        assert calls < max_calls
    return res


def prompt(n, off=20, step=7, V=512):
    return [int((off + step * i) % (V - 40) + 20) for i in range(n)]


__all__ = ["K", "SLACK", "make_cfg", "unvalidated", "target_state", "special_mask", "weights", "table_hook",
           "hook_arg", "oracle_table", "Result", "prefill", "run_request", "run_multi", "prompt", "check_greedy",
           "scores", "decode_scores", "TIE"]


@lru_cache(maxsize=None)
def draft_state(tmpdir: str, seed: int = 2024):
    from ergo_tpu.reference.naive import read_safetensors
    from ergo_tpu.synthetic.make_ckpt import draft_config_dict, make_draft_checkpoint
    make_draft_checkpoint(tmpdir, draft_config_dict(target_dict()), seed)
    from pathlib import Path
    return read_safetensors(Path(tmpdir) / "model.safetensors")



def full_logits_prog(cfg, mesh, cp=128):
    """Teacher-forced full-vocab logits f32 [Cp, V] of one chunk at start 0 (fresh cache), the target model only."""
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.cache import kv as kvc
    from ergo_tpu.config import CHIP
    from ergo_tpu.model import forward as fwd
    from ergo_tpu.model.weights import weight_specs

    def body(w, kv, ids, n_valid):
        h = fwd.embed_prefill(cfg, w, ids)
        kv, h = fwd.decoder_layers_prefill(cfg, w, kv, h, jnp.int32(0), jnp.int32(0), n_valid)
        hf = jax.lax.all_gather(h, CHIP, axis=0, tiled=True)
        lg = fwd.final_logits(cfg, w, hf)
        return jax.lax.all_gather(lg, CHIP, axis=1, tiled=True)
    ks = kvc.kv_specs(cfg)
    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(weight_specs(cfg), ks, P(), P()), out_specs=P(),
                                 check_vma=False))


def teacher_margins(cfg, mesh, tw, seq, cp=128):
    """Per position i < len(seq): top-1 minus top-2 logit (nats) of the teacher-forced next-token logits."""
    from ergo_tpu.cache import kv as kvc
    n = len(seq)
    ids = np.zeros((cp,), np.int32)
    ids[:n] = seq
    lg = np.asarray(full_logits_prog(cfg, mesh, cp)(tw, kvc.init_kv(cfg, mesh), jnp.asarray(ids),
                                                    jnp.int32(n)))[:n]
    top2 = np.sort(lg, axis=-1)[:, -2:]
    return lg.argmax(-1), top2[:, 1] - top2[:, 0]


TIE = 0.05      # near tie (nats), as test_tiny_e2e: decode vs teacher-forced accumulation order (DR#14)


def _masked_gaps(lg, seq, n_prompt, special, thinking_open):
    """lg f64 [n_gen, V]: row k = next-token logits at position n_prompt - 1 + k. Strict-thinking masks replayed
    token by token -> (gap = max masked logit - logit of the token (inf if masked), margin = top-1 minus top-2)."""
    from ergo_tpu.config import CTRL
    th, tl = bool(thinking_open), 0
    gaps, margins = [], []
    for k, i in enumerate(range(n_prompt - 1, len(seq) - 1)):
        x = np.array(lg[k], np.float64)
        if th:
            x[special] = -np.inf
            if tl == 0:
                x[CTRL["ctrl2"]] = -np.inf
        tok = int(seq[i + 1])
        top2 = np.sort(x)[-2:]
        gaps.append(float(top2[1] - x[tok]))
        margins.append(float(top2[1] - top2[0]))
        tl += int(th)
        th = th and tok != CTRL["ctrl2"]
    return np.asarray(gaps), np.asarray(margins)


def scores(cfg, mesh, tw, special, seq, n_prompt, *, thinking_open=False, cp=128):
    """Teacher-forced (PREFILL path, one chunk) check of every generated token of `seq` (prompt + generated) under the
    strict-thinking masks: -> (gap [n_gen], margin [n_gen]) as _masked_gaps."""
    from ergo_tpu.cache import kv as kvc
    n_in = min(len(seq), cp)
    ids = np.zeros((cp,), np.int32)
    ids[:n_in] = seq[:n_in]
    lg = np.asarray(full_logits_prog(cfg, mesh, cp)(tw, kvc.init_kv(cfg, mesh), jnp.asarray(ids), jnp.int32(n_in)),
                    np.float64)
    return _masked_gaps(lg[n_prompt - 1:len(seq) - 1], seq, n_prompt, special, thinking_open)


_REPLAY: dict = {}


def _replay_progs(cfg, mesh, b):
    """(prefill chunk -> full logits of every row, one teacher-forced decode step of b rows -> full logits): the
    ordinary production layer functions (decoder_layers_prefill / decoder_layers_decode), target model only."""
    key = (id(cfg), id(mesh), b)
    if key in _REPLAY:
        return _REPLAY[key]
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.cache import kv as kvc
    from ergo_tpu.config import CHIP
    from ergo_tpu.model import forward as fwd
    from ergo_tpu.model.weights import weight_specs

    def pre(w, kv, ids, start, n_valid):
        h = fwd.embed_prefill(cfg, w, ids)
        kv, h = fwd.decoder_layers_prefill(cfg, w, kv, h, jnp.int32(0), start, n_valid)
        hf = jax.lax.all_gather(h, CHIP, axis=0, tiled=True)
        return kv, jax.lax.all_gather(fwd.final_logits(cfg, w, hf), CHIP, axis=1, tiled=True)

    def step(w, kv, ids, lanes, pos, live):
        h = fwd.embed_decode(cfg, w, ids)
        kv, h = fwd.decoder_layers_decode(cfg, w, kv, h, lanes, pos, live)
        return kv, jax.lax.all_gather(fwd.final_logits(cfg, w, h), CHIP, axis=1, tiled=True)
    ks = kvc.kv_specs(cfg)
    sm = lambda f, n: jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(weight_specs(cfg), ks) + (P(),) * n,  # noqa: E731
                                            out_specs=(ks, P()), check_vma=False))
    _REPLAY[key] = (sm(pre, 3), sm(step, 4))
    return _REPLAY[key]


def decode_scores(cfg, mesh, tw, special, seq, n_prompt, *, thinking_open=False, b=1):
    """Teacher-forced DECODE-path replay of `seq`: the prompt through the production prefill chunks (plan_chunks), then
    one decode[b]-shaped step per generated token (row 0 live, the other b-1 rows dead), as the ordinary decode
    computes it -> (gap, margin) as scores(). The second opinion of check_greedy's BAD criterion (S2 review: prefill-
    and decode-path logits differ by > TIE at some positions, so a prefill-path BAD alone can be scorer numerics)."""
    from ergo_tpu.cache import kv as kvc
    pre, step = _replay_progs(cfg, mesh, b)
    kv = kvc.init_kv(cfg, mesh)
    start, last = 0, None
    for cp, nv in plan_prompt_chunks(n_prompt, cfg.runtime):
        ids = np.zeros((cp,), np.int32)
        ids[:nv] = seq[start:start + nv]
        kv, lg = pre(tw, kv, jnp.asarray(ids), jnp.int32(start), jnp.int32(nv))
        last = np.asarray(lg)[nv - 1]
        start += nv
    rows = [last]
    lanes = jnp.arange(b, dtype=jnp.int32)
    live = jnp.asarray(np.arange(b) == 0)
    for p in range(n_prompt, len(seq) - 1):
        ids = np.zeros((b,), np.int32)
        ids[0] = seq[p]
        pos = np.zeros((b,), np.int32)
        pos[0] = p
        kv, lg = step(tw, kv, jnp.asarray(ids), lanes, jnp.asarray(pos), live)
        rows.append(np.asarray(lg)[0])
    return _masked_gaps(np.asarray(rows, np.float64), seq, n_prompt, special, thinking_open)


TIE = 0.05      # near tie (nats), as test_tiny_e2e: decode vs teacher-forced accumulation order (DR#14)


def check_greedy(cfg, mesh, tw, special, ids, ref: Result, got: Result, *, thinking_open=False, label="", b=1):
    """G-S1 CPU criterion (fail closed): `got` == `ref` token for token; a first divergence is allowed only at a
    teacher-forced near tie (top-2 margin < TIE on the common prefix), and EVERY token of `got` must be the
    teacher-forced (masked) argmax within TIE (BAD = 0). A token is BAD when it is more than TIE below the argmax
    under the prefill-path scorer AND under the decode-path replay (decode_scores, b rows): a token the ordinary
    decode itself emits is not BAD. -> {"n": tokens scored, "identical": bool, "div": index, "excused": tokens
    flagged by the prefill path only}."""
    n = min(len(ref.tokens), len(got.tokens))
    div = next((i for i in range(n) if ref.tokens[i] != got.tokens[i]), None)
    _, m_ref = scores(cfg, mesh, tw, special, ids + ref.tokens, len(ids), thinking_open=thinking_open)
    if div is None:
        assert len(ref.tokens) == len(got.tokens), f"{label}: lengths {len(ref.tokens)} vs {len(got.tokens)} "                                                    f"with equal prefix (finish logic)"
        assert ref.reason == got.reason, f"{label}: finish reason {got.reason} != {ref.reason}"
    else:
        assert m_ref[div] < TIE, f"{label}: first divergence at {div} with margin {m_ref[div]:.4f} >= {TIE}"
    gaps, _ = scores(cfg, mesh, tw, special, ids + got.tokens, len(ids), thinking_open=thinking_open)
    assert len(gaps) == len(got.tokens) and len(gaps) > 0
    bad = np.flatnonzero(gaps > TIE)
    n_flag = bad.size
    if bad.size:
        gd, _ = decode_scores(cfg, mesh, tw, special, ids + got.tokens, len(ids), thinking_open=thinking_open, b=b)
        bad = bad[gd[bad] > TIE]
    assert bad.size == 0, f"{label}: BAD tokens at {bad.tolist()[:8]} (gaps {gaps[bad][:4]})"
    return {"n": len(gaps), "identical": div is None, "div": div, "excused": int(n_flag)}
