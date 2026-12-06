"""Track sampler-slots lever 5: runtime.sampler_one_sort (ONE multi-operand stable lax.sort instead of argsort + two
take_along_axis gathers; the exact-path predicate reuses target_dist's svals). Contract: BITWISE equal to the flag-off
path everywhere the sorted candidates are read.

- op level: the permutation (order), svals and sids equal jnp.argsort + gather on ties, -0.0 / +0.0, -inf masks,
  all--inf rows, [T, 2048] (C*k at the real dims) and tiny widths;
- sharded sampler (32 fake chips): every TargetDist field, sample(), candidates_exact(), candidate_distribution()
  bitwise, with the exact path reachable (k < V/C) and not (k == V/C);
- programs (TINY, slow): prefill + decode b1 / b5 / b16 with sampling lanes (temperature, top_p, seeds mixed with
  greedy lanes), and spec_decode with spec.sampling (block verify reads target_dist): outputs + state bitwise;
  check_replicas lowers to the same text (no sampler in it);
- must-FAIL mutants: a one-sort keyed on +vals, or one fed the candidates in a different (reversed) order, gives
  other bits (ties: the stable order is part of the contract).
"""
from __future__ import annotations

import dataclasses
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime import sampler as smp
from ergo_tpu.runtime.programs import make_sampler_consts
from ergo_tpu.runtime.state import SamplerConsts
from tests.runtime.conftest import fake_mesh, tiny_cfg

V = 512


def _bits(x):
    a = np.asarray(x)
    return np.ascontiguousarray(a).reshape(-1).view(np.uint8) if a.dtype != np.bool_ else a


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(_bits(a), _bits(b))


def _flag(on):
    return types.SimpleNamespace(runtime=types.SimpleNamespace(sampler_one_sort=on))


# ------------------------------------------------------------------------------------------------ op level
def _hard_vals(rng, T, n):
    """Candidate rows with heavy ties, signed zeros, -inf masks and one all--inf row."""
    pool = np.array([0.0, -0.0, 1.5, -1.5, 2.0, -np.inf, 3.25, -7.0], np.float32)
    v = rng.choice(pool, size=(T, n)).astype(np.float32)
    v[0] = rng.standard_normal(n).astype(np.float32)          # distinct values
    v[1] = -np.inf                                             # all masked
    v[2] = np.where(rng.random(n) < 0.5, np.float32(-0.0), np.float32(0.0))   # only signed zeros
    v[3, : n // 2] = np.round(rng.standard_normal(n // 2), 1)  # mixed ties
    return v


def _ids(rng, T, n):
    return np.stack([rng.permutation(n).astype(np.int32) * 3 + 1 for _ in range(T)])


def _argsort_ref(vals, ids):
    order = jnp.argsort(-vals, axis=-1, stable=True)
    return order, jnp.take_along_axis(vals, order, axis=-1), jnp.take_along_axis(ids, order, axis=-1)


@pytest.mark.parametrize("T,n", [(8, 2048), (16, 128), (5, 7), (4, 1)])
def test_one_sort_identical_permutation_and_payload(T, n):
    rng = np.random.default_rng(T * 1000 + n)
    vals, ids = jnp.asarray(_hard_vals(rng, max(T, 4), n)[:T]), jnp.asarray(_ids(rng, T, n))
    order, sv_ref, si_ref = jax.jit(_argsort_ref)(vals, ids)
    # the permutation itself: carry an iota through the same one-sort
    iota = lax.broadcasted_iota(order.dtype, vals.shape, 1)
    _, sv1, si1, order1 = jax.jit(lambda v, i, o: lax.sort((-v, v, i, o), dimension=1, is_stable=True, num_keys=1))(
        vals, ids, iota)
    assert _eq(order1, order)
    sv, si = jax.jit(lambda v, i: smp._sorted_candidates(v, i, _flag(True)))(vals, ids)
    sv0, si0 = jax.jit(lambda v, i: smp._sorted_candidates(v, i, _flag(False)))(vals, ids)
    for a, b in ((sv, sv_ref), (si, si_ref), (sv0, sv_ref), (si0, si_ref), (sv1, sv_ref), (si1, si_ref)):
        assert _eq(a, b)


def test_mutant_unkeyed_or_ascending_sort_is_caught():
    rng = np.random.default_rng(7)
    vals, ids = jnp.asarray(_hard_vals(rng, 8, 64)), jnp.asarray(_ids(rng, 8, 64))
    _, sv_ref, si_ref = _argsort_ref(vals, ids)
    _, asc_v, asc_i = lax.sort((vals, vals, ids), dimension=1, is_stable=True, num_keys=1)       # wrong key sign
    assert not (_eq(asc_v, sv_ref) and _eq(asc_i, si_ref))
    _, rv, ri = lax.sort((-vals[:, ::-1], vals[:, ::-1], ids[:, ::-1]), dimension=1, is_stable=True, num_keys=1)
    assert not _eq(ri, si_ref) and not _eq(rv, sv_ref)      # tie order reversed: ids AND signed zeros differ


# ------------------------------------------------------------------------------------------------ sharded sampler
def _run(fn, logits, lane, on, cands, key_pos=None, special=None):
    cfg = tiny_cfg(sample_candidates_per_chip=cands, sampler_one_sort=on)
    mesh = fake_mesh(cfg)
    consts = make_sampler_consts(cfg, mesh, special)
    T = logits.shape[0]
    kp = jnp.arange(T, dtype=jnp.int32) * 3 if key_pos is None else jnp.asarray(key_pos, jnp.int32)
    lp_spec = smp.LaneParams(*(P(),) * 5)
    bodies = {
        "sample": (lambda lg, c, lp, k: smp.sample(lg, c, lp, k, cfg=cfg), P()),
        "exact_flag": (lambda lg, c, lp, k: smp.candidates_exact(lg, c, lp, cfg=cfg), P()),
        "dist": (lambda lg, c, lp, k: smp.candidate_distribution(lg, c, lp, cfg=cfg), (P(),) * 4),
        "target": (lambda lg, c, lp, k: dataclasses.replace(smp.target_dist(lg, c, lp, cfg=cfg), z=None),
                   smp.TargetDist(*(P(),) * 10)),
    }
    body, out_specs = bodies[fn]
    if fn == "target":
        out_specs = dataclasses.replace(out_specs, z=None)
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P(None, CHIP), SamplerConsts(P(CHIP)), lp_spec, P()),
                              out_specs=out_specs, check_vma=False))
    return jax.tree_util.tree_map(np.asarray, f(jnp.asarray(logits, jnp.float32), consts, lane, kp))


def _lanes(T, rng):
    temp = np.where(np.arange(T) % 4 == 0, 0.0, rng.choice([0.6, 1.0, 1.7], T)).astype(np.float32)
    top_p = rng.choice([1.0, 0.95, 0.6, 0.2], T).astype(np.float32)
    return smp.LaneParams(temperature=jnp.asarray(temp), top_p=jnp.asarray(top_p),
                          seed=jnp.asarray(rng.integers(0, 2**31, T), jnp.uint32),
                          thinking=jnp.asarray(np.arange(T) % 3 == 1),
                          think_len=jnp.asarray(np.arange(T) % 2, jnp.int32))


def _logits(rng, T):
    lg = rng.standard_normal((T, V)).astype(np.float32) * 2
    lg[1] = np.round(lg[1])                       # many exact ties across chips
    lg[2, :] = 0.0
    lg[2, ::5] = -0.0                             # signed-zero ties
    lg[3, 100:] = -np.inf                         # masked tail
    lg[4, : V // 2] = 8.0                         # wide flat nucleus (exact path when k < V/C)
    return lg


@pytest.mark.parametrize("cands", [4, 64])
def test_sharded_sampler_bitwise(cands):
    rng = np.random.default_rng(cands)
    T = 12
    lg, lane = _logits(rng, T), _lanes(T, rng)
    special = np.zeros((V,), np.bool_)
    special[[3, 77, 300]] = True
    for fn in ("target", "sample", "exact_flag", "dist"):
        a = _run(fn, lg, lane, False, cands, special=special)
        b = _run(fn, lg, lane, True, cands, special=special)
        la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
        assert len(la) == len(lb) and all(_eq(x, y) for x, y in zip(la, lb)), fn
    if cands == 4:      # the exact path is reached by some row (else the reuse of svals is untested)
        assert not _run("exact_flag", lg, lane, True, cands, special=special).all()


def test_flag_off_lowers_the_argsort_gather_path():
    cfg_off = tiny_cfg(sample_candidates_per_chip=4, sampler_one_sort=False)     # explicit: default ON since the GO
    cfg_on = tiny_cfg(sample_candidates_per_chip=4, sampler_one_sort=True)
    T = 4
    lane = _lanes(T, np.random.default_rng(0))
    txt = {}
    for name, cfg in (("off", cfg_off), ("on", cfg_on)):
        mesh = fake_mesh(cfg)
        consts = make_sampler_consts(cfg, mesh, None)
        f = jax.jit(jax.shard_map(lambda lg, c, lp, k: smp.sample(lg, c, lp, k, cfg=cfg), mesh=mesh,
                                  in_specs=(P(None, CHIP), SamplerConsts(P(CHIP)), smp.LaneParams(*(P(),) * 5), P()),
                                  out_specs=P(), check_vma=False))
        txt[name] = f.lower(jnp.zeros((T, V), jnp.float32), consts, lane, jnp.zeros((T,), jnp.int32)).as_text()
    # off: argsort (2-operand sort) + gathers; on: one 3-operand sort, no gather of the sorted candidates
    assert txt["off"].count("stablehlo.sort") >= 1 and "stablehlo.gather" in txt["off"]
    assert txt["on"].count("stablehlo.sort") == 1
    assert txt["on"].count("stablehlo.gather") < txt["off"].count("stablehlo.gather")


# ------------------------------------------------------------------------------------------------ programs
def _on(cfg, on=True):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, sampler_one_sort=on))


def _clone(tree):
    return jax.tree.map(lambda a: jax.device_put(np.asarray(a), a.sharding), tree)


def _same(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(_eq(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


SAMPLING = [(0.0, 1.0), (0.8, 0.9), (1.3, 1.0), (0.7, 0.3)]     # (temperature, top_p) by lane % 4


def _prefill_all(H, progs, cfg, mesh, w):
    st = progs.init_state()
    toks = []
    for lane in range(cfg.runtime.batch_lanes):
        t, p = SAMPLING[lane % 4]
        ids = H.prompt(14 + 2 * lane, off=20 + lane, step=(lane % 5) + 3)
        st, tok, fin, _ = H.prefill(progs, cfg, mesh, w, st, ids, lane, max_new=100, temperature=t, top_p=p,
                                    seed=1000 + lane, thinking_open=lane % 3 == 2)
        toks.append((tok, fin))
    return st, toks


def _decode(progs, cfg, mesh, w, st0, b, lanes, spec, calls=2):
    st = _clone(st0)
    outs = []
    for _ in range(calls):
        if spec:
            inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=cfg.spec.rounds_per_call)
            st, o = progs.spec_decode[b](w, st, inp)
        else:
            inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=cfg.runtime.decode_steps_per_call)
            st, o = progs.decode[b](w, st, inp)
        outs.append(jax.tree.map(np.asarray, o))
    return outs, jax.tree.map(np.asarray, st)


@pytest.mark.slow
@pytest.mark.parametrize("flag", ["sampler_one_sort", "plan_slots_kernel"])
@pytest.mark.parametrize("spec", [False, True])
def test_programs_bitwise_prefill_decode_spec(tmp_path_factory, spec, flag):
    """Both levers of the track (sampler_one_sort; plan_slots_kernel, which runs in every decode MoE layer) at the
    program level: prefill, decode b1 / b5 / b16 (or spec_decode with spec.sampling), check_replicas: bitwise."""
    from tests.model.helpers import make_mesh
    from tests.spec import spec_harness as H
    buckets = (1, 5, 16)
    cfg = H.make_cfg(spec_enabled=spec, spec_extra={"sampling": True} if spec else None, batch_lanes=16,
                     decode_lane_buckets=buckets, sample_candidates_per_chip=4)
    on_ = lambda c, on: dataclasses.replace(c, runtime=dataclasses.replace(c.runtime, **{flag: bool(on)}))  # noqa
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("os_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("os_d"))) if spec else None
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = {on: pg.build_programs(on_(cfg, on), mesh, special, admit=False) for on in (False, True)}
    pre = {on: _prefill_all(H, progs[on], on_(cfg, on), mesh, w) for on in (False, True)}
    assert pre[False][1] == pre[True][1]
    assert _same(jax.tree.map(np.asarray, pre[False][0]), jax.tree.map(np.asarray, pre[True][0]))
    perm = [int(x) for x in np.random.default_rng(5).permutation(16)]
    for b, lanes in {1: [6], 5: perm[:5], 16: perm}.items():
        r = {on: _decode(progs[on], on_(cfg, on), mesh, w, pre[False][0], b, lanes, spec) for on in (False, True)}
        assert all(bool(o.health) for o in r[False][0])
        assert sum(int(o.counts.sum()) for o in r[False][0]) >= b * 4, b
        assert _same(r[False], r[True]), f"{'spec_decode' if spec else 'decode'}[{b}]: {flag} changed bits"
    if not spec:
        cr = {on: jax.tree.map(np.asarray, progs[on].check_replicas(w, _clone(pre[False][0]))) for on in (False, True)}
        assert _same(cr[False], cr[True]), f"check_replicas: {flag} changed bits"
        if flag == "sampler_one_sort":    # score[32] / check_replicas read no sorted candidates: identical text
            from tests.spec.hlo_golden import extra_hlo
            assert extra_hlo(on_(cfg, False), mesh) == extra_hlo(on_(cfg, True), mesh)
