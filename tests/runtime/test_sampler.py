"""Distributed sampler (DESIGN §6.3) on 32 fake CPU devices, vocab-sharded logits."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP, CTRL
from ergo_tpu.runtime import sampler as smp
from ergo_tpu.runtime.programs import make_sampler_consts
from ergo_tpu.runtime.state import SamplerConsts
from tests.runtime.conftest import fake_mesh, tiny_cfg

V = 512


def _lane(T, temperature=0.0, top_p=1.0, seed=0, thinking=False, think_len=0):
    f = lambda v, dt: jnp.broadcast_to(jnp.asarray(v, dt), (T,))  # noqa: E731
    return smp.LaneParams(temperature=f(temperature, jnp.float32), top_p=f(top_p, jnp.float32),
                          seed=f(seed, jnp.uint32), thinking=f(thinking, jnp.bool_), think_len=f(think_len, jnp.int32))


@functools.lru_cache(maxsize=None)
def _setup(cands=64):
    cfg = tiny_cfg(sample_candidates_per_chip=cands)
    return cfg, fake_mesh(cfg)


def run(fn_name, logits, lane, key_pos=None, special=None, cands=64):
    cfg, mesh = _setup(cands)
    consts = make_sampler_consts(cfg, mesh, special)
    T = logits.shape[0]
    key_pos = jnp.zeros((T,), jnp.int32) if key_pos is None else jnp.asarray(key_pos, jnp.int32)
    lp_spec = smp.LaneParams(*(P(),) * 5)
    if fn_name == "sample":
        body = lambda lg, c, lp, kp: smp.sample(lg, c, lp, kp, cfg=cfg)  # noqa: E731
        out_specs = P()
    elif fn_name == "exact_flag":
        body = lambda lg, c, lp, kp: smp.candidates_exact(lg, c, lp, cfg=cfg)  # noqa: E731
        out_specs = P()
    elif fn_name == "nucleus":
        body = lambda lg, c, lp, kp: smp.exact_nucleus_mask(lg, c, lp, cfg=cfg)  # noqa: E731
        out_specs = P(None, CHIP)
    else:
        body = lambda lg, c, lp, kp: smp.candidate_distribution(lg, c, lp, cfg=cfg)  # noqa: E731
        out_specs = (P(), P(), P(), P())
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P(None, CHIP), SamplerConsts(P(CHIP)), lp_spec, P()),
                              out_specs=out_specs, check_vma=False))
    return jax.tree_util.tree_map(np.asarray, f(jnp.asarray(logits, jnp.float32), consts, lane, key_pos))


def test_greedy_is_full_vocab_argmax_with_lowest_id_ties():
    rng = np.random.default_rng(0)
    lg = rng.standard_normal((6, V)).astype(np.float32)
    lg[1, [37, 300]] = 50.0          # tie across chips -> 37
    lg[2, [100, 101]] = 50.0         # tie on one chip -> 100
    lg[3, :] = 0.0                   # all equal -> 0
    tok = run("sample", lg, _lane(6))
    assert tok.tolist() == [int(np.argmax(r)) for r in lg]
    assert tok[1] == 37 and tok[2] == 100 and tok[3] == 0


def test_strict_thinking_masks():
    special = np.zeros(V, bool)
    special[[1, 2, 3, 7, 8, 10, 11, 248]] = True      # spm CONTROL/UNKNOWN, ctrl2 (9) excluded by the producer
    lg = np.zeros((4, V), np.float32)
    lg[:, 248] = 30.0                                  # special: wins unless masked
    lg[:, CTRL["ctrl2"]] = 20.0                        # ctrl2: second
    lg[:, 77] = 10.0
    lane = smp.LaneParams(temperature=jnp.zeros(4), top_p=jnp.ones(4), seed=jnp.zeros(4, jnp.uint32),
                          thinking=jnp.array([False, True, True, True]),
                          think_len=jnp.array([0, 0, 1, 5], jnp.int32))
    tok = run("sample", lg, lane, special=special)
    assert tok.tolist() == [248, 77, 9, 9]
    # sampling rows obey the same mask
    lane_s = dataclass_replace(lane, temperature=jnp.ones(4))
    toks = run("sample", lg, lane_s, special=special)
    assert toks[1] not in (248, 9) and toks[2] != 248 and toks[3] != 248


def dataclass_replace(x, **kw):
    import dataclasses
    return dataclasses.replace(x, **kw)


def test_update_thinking():
    th, tl = smp.update_thinking(jnp.array([True, True, False]), jnp.array([0, 3, 0]), jnp.array([9, 5, 9]))
    assert th.tolist() == [False, True, False] and tl.tolist() == [1, 4, 0]


def _np_top_p(logits, temp, top_p):
    z = logits.astype(np.float64) / temp
    p = np.exp(z - z.max())
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    keep = (cum - p[order]) < top_p
    keep[0] = True
    return order[keep], p[order][keep]


@pytest.mark.parametrize("cands,top_p", [(64, 0.9), (64, 0.5), (2, 0.8)])
def test_top_p_candidates_match_full_vocab_reference(cands, top_p):
    rng = np.random.default_rng(1)
    lg = (rng.standard_normal((3, V)) * 0.5).astype(np.float32)
    if cands == 2:                     # candidates must hold the mass: concentrate it on few ids
        lg[:, [5, 40, 222, 400]] += np.array([9.0, 8.5, 8.0, 7.5], np.float32)
    ids, p, keep, _ = run("dist", lg, _lane(3, temperature=0.7, top_p=top_p), cands=cands)
    for r in range(3):
        ref_ids, ref_p = _np_top_p(lg[r], 0.7, top_p)
        got = ids[r][keep[r]]
        assert got.tolist() == ref_ids.tolist()
        np.testing.assert_allclose(p[r][keep[r]], ref_p, rtol=1e-4, atol=1e-6)


def test_temperature_sampling_histogram():
    T = 4000
    lg = np.full((T, V), -20.0, np.float32)
    support = [3 + 16 * 0, 50, 200, 333, 511]
    base = np.array([2.0, 1.5, 1.0, 0.5, 0.0], np.float32)
    lg[:, support] = base
    lane = smp.LaneParams(temperature=jnp.full((T,), 0.8), top_p=jnp.ones(T), seed=jnp.arange(T, dtype=jnp.uint32),
                          thinking=jnp.zeros(T, bool), think_len=jnp.zeros(T, jnp.int32))
    tok = run("sample", lg, lane, key_pos=np.full(T, 7))
    p = np.exp(base / 0.8)
    p /= p.sum()
    counts = np.array([(tok == s).sum() for s in support])
    assert counts.sum() >= T - 5                       # (the -20 tail holds ~1e-8 of the mass)
    chi2 = float((((counts - T * p) ** 2) / (T * p)).sum())
    assert chi2 < 20.5, (counts, T * p)                # df=4, p ~ 4e-4
    # determinism: same (seed, pos) -> same token, different pos -> different stream
    tok2 = run("sample", lg, lane, key_pos=np.full(T, 7))
    tok3 = run("sample", lg, lane, key_pos=np.full(T, 8))
    assert (tok == tok2).all() and (tok != tok3).any()


def test_nucleus_with_more_than_k_ids_on_one_chip_is_sampled_exactly():
    """Review fix: chip 0 (ids 0..15 at V=512 / 32 chips) holds 8 equally likely ids, k = 2 per chip. The per-chip
    top-k union keeps only 2 of them; the sampler must detect the truncation and sample all 8 (top_p 0.99, T 1.0)."""
    T = 1600
    hot = list(range(3, 11))
    lg = np.zeros((T, V), np.float32)
    lg[:, hot] = 12.0
    lane = smp.LaneParams(temperature=jnp.ones(T), top_p=jnp.full((T,), 0.99), seed=jnp.arange(T, dtype=jnp.uint32),
                          thinking=jnp.zeros(T, bool), think_len=jnp.zeros(T, jnp.int32))
    flag = run("exact_flag", lg[:4], dataclass_replace(lane, **{f: getattr(lane, f)[:4] for f in
                                                                 ("temperature", "top_p", "seed", "thinking",
                                                                  "think_len")}), cands=2)
    assert not flag.any()                              # candidates provably incomplete -> exact path
    tok = run("sample", lg, lane, key_pos=np.full(T, 3), cands=2)
    counts = np.array([(tok == i).sum() for i in hot])
    assert counts.sum() == T, np.unique(tok)          # nothing outside the nucleus
    exp = T / len(hot)
    chi2 = float((((counts - exp) ** 2) / exp).sum())
    assert (counts > 0).all() and chi2 < 24.3, counts  # df=7, p ~ 1e-3
    # the same rows with k = 64 (whole 16-id slice per chip) take the fast path and agree in distribution
    assert run("exact_flag", lg[:4], dataclass_replace(lane, temperature=jnp.ones(4), top_p=jnp.full((4,), 0.99),
                                                       seed=jnp.arange(4, dtype=jnp.uint32),
                                                       thinking=jnp.zeros(4, bool),
                                                       think_len=jnp.zeros(4, jnp.int32))).all()


@pytest.mark.parametrize("top_p", [0.3, 0.9, 0.99, 1.0])
def test_exact_nucleus_matches_full_vocab_reference(top_p):
    rng = np.random.default_rng(7)
    lg = (rng.standard_normal((3, V)) * 2.0).astype(np.float32)
    lg[1, :16] += 6.0                                  # one chip holds most of the mass
    keep = run("nucleus", lg, _lane(3, temperature=0.7, top_p=top_p), cands=2)
    for r in range(3):
        ref_ids, _ = _np_top_p(lg[r], 0.7, top_p)
        got = np.flatnonzero(keep[r])
        if top_p >= 1.0:                               # top_p 1.0 = no filtering (vLLM), every finite id
            assert got.tolist() == list(range(V))
        else:
            assert sorted(got.tolist()) == sorted(ref_ids.tolist())


def test_sampler_collectives_fast_and_exact_path():
    """Fast path: one all_gather over CHIP; exact path (inside the cond): 8 threshold psums + 1 all_gather."""
    from ergo_tpu.runtime import hlo_checks as hc
    for cands, expected in ((64, {("all-gather", 32): 1}), (2, {("all-gather", 32): 2, ("all-reduce", 32): 8})):
        cfg, mesh = _setup(cands)
        consts = make_sampler_consts(cfg, mesh, None)
        lp_spec = smp.LaneParams(*(P(),) * 5)
        f = jax.jit(jax.shard_map(lambda lg, c, lp, kp: smp.sample(lg, c, lp, kp, cfg=cfg), mesh=mesh,
                                  in_specs=(P(None, CHIP), SamplerConsts(P(CHIP)), lp_spec, P()), out_specs=P(),
                                  check_vma=False))
        text = f.lower(jnp.zeros((2, V), jnp.float32), consts, _lane(2, temperature=1.0, top_p=0.9),
                       jnp.zeros((2,), jnp.int32)).compile().as_text()
        hc.check_collectives(hc.collective_summary(text), expected)
