"""SPEC-DECODE §8 G-S4 (docs/GATES.md v2.3 §9): block verification exactness on CPU (S4).

(a) JAX `spec/verify.block_verify` (on the sampler's own target_dist, 32 fake devices, V 512, fast + exact nucleus
    paths, strict-thinking masks, K_eff < K, a dead lane) == float64 NumPy `spec/verify_ref.block_round_ref` on the same
    uniforms and Gumbel noise; mutant Q shifted by one step must FAIL.
(b) analytic (u and the residual draw integrated): V=5 K=3 (K_eff 3, 1) and V=12 K=2 (ctrl2 reachable): the stream law
    of every prefix up to K_eff+1 tokens == the target chain law (top_p + masks), max abs err <= 1e-6; Q-shift FAILS.
(d) 32 fake devices: Markov draft draws (spec/markov.markov_sample) vs Q and residual draws vs the residual law,
    chi^2 goodness of fit p > 1e-3 over 4000 draws; mutant no chip fold FAILS.
(c) TINY e2e (programs): tests/spec/test_spec_sampling.py.
"""
from __future__ import annotations

import functools
import itertools
import zlib
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP, CTRL, EXPERT, FEATURE
from ergo_tpu.runtime import sampler as smp
from ergo_tpu.runtime.spec_gates_s5 import chi2_gof, chi2_sf
from ergo_tpu.runtime.state import SamplerConsts
from ergo_tpu.spec import verify as SV
from ergo_tpu.spec import verify_ref as VR

P_BAR = 1e-3
LAW_ERR = 1e-6
OUT_KEYS = ("tau", "c", "fallback", "h", "pi", "rho", "need", "u", "keff")


def _mesh(me, mf):
    return Mesh(np.array(jax.devices()[: me * mf]).reshape(me, mf), (EXPERT, FEATURE))


@functools.lru_cache(maxsize=None)
def _bv_prog(me: int, mf: int, k_cand: int, q_shift: int = 0, chip_fold: bool = True):
    """jit(shard_map): (logits [T, V] P(None, CHIP), special [V] P(CHIP), lane params [T], drafts [b, K], qz [b, K, V]
    P(.., CHIP), qlse, logq [b, K], valid [b, R], keys u/res/p [b, R, 2]) -> block_verify outputs (w / P global)."""
    mesh = _mesh(me, mf)
    ns = SimpleNamespace(sample_candidates=k_cand)

    def body(lg, sp, temp, top_p, seed, th, tl, drafts, qz, qlse, logq, valid, ku, kr, kp):
        lane = smp.LaneParams(temperature=temp, top_p=top_p, seed=seed, thinking=th, think_len=tl)
        td = smp.target_dist(lg, SamplerConsts(special_mask=sp), lane, cfg=ns)
        out = SV.block_verify(ns, td, lane, drafts, {"qz": qz, "qlse": qlse, "logq": logq}, valid, ku, kr, kp,
                              q_shift=q_shift, chip_fold=chip_fold)
        return {k: out[k] for k in OUT_KEYS + ("w_local", "p_local")}

    rep = P()
    ins = (P(None, CHIP), P(CHIP), rep, rep, rep, rep, rep, rep, P(None, None, CHIP), rep, rep, rep, rep, rep, rep)
    outs = {k: rep for k in OUT_KEYS}
    outs.update(w_local=P(None, None, CHIP), p_local=P(None, None, CHIP))
    return mesh, jax.jit(jax.shard_map(body, mesh=mesh, in_specs=ins, out_specs=outs, check_vma=False))


def _keys(seeds, gen, R):
    s, g = jnp.asarray(seeds, jnp.uint32), jnp.asarray(gen, jnp.int32)
    return tuple(np.asarray(SV.spec_keys(s, g, p, R)) for p in (SV.UNIFORM, SV.RESIDUAL, SV.PDRAW))


def _noise(keys, C, vc):
    """Global Gumbel noise [b, R, V] = the chips' folded draws in chip order (as gumbel_local)."""
    f = jax.jit(jax.vmap(lambda k: jnp.concatenate([jax.random.gumbel(jax.random.fold_in(k, c), (vc,), jnp.float32)
                                                    for c in range(C)])))
    flat = keys.reshape(-1, keys.shape[-1])
    return np.asarray(f(flat)).reshape(keys.shape[:-1] + (C * vc,))


def _row_states(th0, tl0, drafts):
    """Per-row strict-thinking state (sampler.update_thinking over d_1..d_r), host side: [b, R] each."""
    b, K = drafts.shape
    th, tl = np.zeros((b, K + 1), bool), np.zeros((b, K + 1), np.int32)
    for i in range(b):
        t, n = bool(th0[i]), int(tl0[i])
        for r in range(K + 1):
            th[i, r], tl[i, r] = t, n
            if r < K:
                n += int(t)
                t = t and int(drafts[i, r]) != CTRL["ctrl2"]
    return th, tl


def _run(prog, mesh, logits, special, temp, top_p, seeds, th0, tl0, drafts, qz, valid, gen=None):
    b, K = drafts.shape
    R = K + 1
    th, tl = _row_states(th0, tl0, drafts)
    rep = lambda a: np.repeat(np.asarray(a), R)  # noqa: E731
    z = np.asarray(qz, np.float64)
    qlse = np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1)) + z.max(-1)
    logq = np.take_along_axis(z, drafts[..., None].astype(np.int64), -1)[..., 0] - qlse
    ku, kr, kp = _keys(seeds, np.zeros(b, np.int32) if gen is None else gen, R)
    args = (np.asarray(logits, np.float32), np.asarray(special, bool), rep(temp).astype(np.float32),
            rep(top_p).astype(np.float32), rep(seeds).astype(np.uint32), th.reshape(-1), tl.reshape(-1),
            np.asarray(drafts, np.int32), z.astype(np.float32), qlse.astype(np.float32), logq.astype(np.float32),
            np.asarray(valid, bool), ku, kr, kp)
    out = jax.tree_util.tree_map(np.asarray, prog(*args))
    return out, dict(th=th, tl=tl, ku=ku, kr=kr, kp=kp)


# ------------------------------------------------------------------------------------------------ (a)
def _case_a(seed=0, b=48, K=4, me=8, mf=4, k_cand=4):
    rng = np.random.default_rng(seed)
    C = me * mf
    V = 16 * C
    R = K + 1
    special = np.zeros(V, bool)
    special[[0, 2, 3, 7, 8, 10, 11, 248]] = True
    temp = rng.choice([0.7, 1.0, 1.3], b)
    top_p = rng.choice([0.5, 0.9, 0.99, 1.0], b)
    th0 = rng.random(b) < 0.5
    tl0 = rng.integers(0, 2, b)
    base = rng.normal(0, 2.0, (b, R, V))
    base[: b // 3, :, : V // 4] += 3.0            # peaked rows: the nucleus fits the candidates (fast path)
    logits = base.reshape(b * R, V)
    close = rng.random(b) < 0.5                    # Q close to P (long accepted blocks) or unrelated
    qlog = np.where(close[:, None, None], base[:, :K] + rng.normal(0, 0.3, (b, K, V)), rng.normal(0, 2.0, (b, K, V)))
    qz = qlog / temp[:, None, None]
    drafts = np.zeros((b, K), np.int64)
    for i in range(b):
        for k in range(K):
            q = VR.softmax_ref(qz[i, k])
            drafts[i, k] = rng.choice(V, p=q)
    drafts[1, 0] = CTRL["ctrl2"]                   # ctrl2 among the drafts (closes thinking for later rows)
    th0[1], tl0[1] = True, 1
    valid = np.ones((b, R), bool)
    valid[2, 3:] = False                           # K_eff 2
    valid[3, 1:] = False                           # K_eff 0 (S_max - 1): the bonus row only
    valid[4, :] = False                            # dead lane
    seeds = rng.integers(0, 2 ** 31, b)
    return dict(V=V, C=C, K=K, special=special, temp=temp, top_p=top_p, th0=th0, tl0=tl0, logits=logits, qz=qz,
                drafts=drafts, valid=valid, seeds=seeds, k_cand=k_cand, me=me, mf=mf)


def _compare_a(cs, out, aux):
    """-> (n_mismatch, n_excused, n_lanes compared, details)."""
    V, C, K = cs["V"], cs["C"], cs["K"]
    R = K + 1
    b = cs["drafts"].shape[0]
    u = np.asarray(SV.uniforms(jnp.asarray(aux["ku"])))
    assert np.array_equal(u, out["u"])                       # replicated u == the host draw of the same key
    nr, npd = _noise(aux["kr"], C, V // C), _noise(aux["kp"], C, V // C)
    bad, excused, n, det = 0, 0, 0, []
    for i in range(b):
        keff = int(cs["valid"][i].sum()) - 1
        assert int(out["keff"][i]) == keff
        if keff < 0:
            assert int(out["tau"][i]) == 0 and not bool(out["fallback"][i])
            continue
        Pm = np.stack([VR.target_law_ref(cs["logits"][i * R + r], cs["temp"][i], cs["top_p"][i], aux["th"][i, r],
                                         aux["tl"][i, r], cs["special"], chips=C, k=cs["k_cand"])
                       for r in range(R)])
        Qm = np.stack([VR.softmax_ref(cs["qz"][i, k]) for k in range(K)])
        ref = VR.block_round_ref(Pm, Qm, cs["drafts"][i], keff, u[i], nr[i], npd[i])
        n += 1
        if np.any(np.abs(u[i, 1:keff + 1] - ref["h"][1:keff + 1]) < 1e-4):
            excused += 1
            continue
        h_ok = np.allclose(out["h"][i, : keff + 1], ref["h"][: keff + 1], atol=2e-5)
        same = h_ok and int(out["tau"][i]) == ref["tau"] and int(out["c"][i]) == ref["c"] and \
            bool(out["fallback"][i]) == ref["fallback"]
        if not same:
            bad += 1
            det.append((i, keff, out["tau"][i], ref["tau"], out["c"][i], ref["c"], out["h"][i].round(4).tolist(),
                        ref["h"].round(4).tolist()))
    return bad, excused, n, det


def test_block_verify_jax_equals_numpy_ref():
    cs = _case_a()
    mesh, prog = _bv_prog(cs["me"], cs["mf"], cs["k_cand"])
    out, aux = _run(prog, mesh, cs["logits"], cs["special"], cs["temp"], cs["top_p"], cs["seeds"], cs["th0"],
                    cs["tl0"], cs["drafts"], cs["qz"], cs["valid"])
    bad, excused, n, det = _compare_a(cs, out, aux)
    assert n == cs["drafts"].shape[0] - 1 and bad == 0 and excused <= 2, (bad, excused, det[:3])
    # coverage: both nucleus paths, every tau value, accepted blocks and the bonus
    assert out["need"].any() and (~out["need"][out["keff"] >= 0]).any()
    taus = out["tau"][out["keff"] >= 0]
    assert {0, 1, cs["K"]} <= set(taus.tolist()), np.bincount(taus)
    # the per-chip P equals the NumPy law of every valid row (its support and values)
    th, tl = aux["th"], aux["tl"]
    for i in (0, 1, 2, 5):
        for r in range(int(cs["valid"][i].sum())):
            ref = VR.target_law_ref(cs["logits"][i * (cs["K"] + 1) + r], cs["temp"][i], cs["top_p"][i], th[i, r],
                                    tl[i, r], cs["special"], chips=cs["C"], k=cs["k_cand"])
            np.testing.assert_allclose(out["p_local"][i, r], ref, atol=2e-6)


def test_block_verify_q_shift_mutant_fails():
    cs = _case_a()
    mesh, prog = _bv_prog(cs["me"], cs["mf"], cs["k_cand"], q_shift=1)
    out, aux = _run(prog, mesh, cs["logits"], cs["special"], cs["temp"], cs["top_p"], cs["seeds"], cs["th0"],
                    cs["tl0"], cs["drafts"], cs["qz"], cs["valid"])
    bad, _, _, _ = _compare_a(cs, out, aux)
    assert bad >= 5, bad


def test_target_keep_need_equals_sampler_predicate():
    """block_verify's exact-path predicate == sampler._needs_exact on the same rows (one definition, two writings)."""
    cs = _case_a(seed=3)
    mesh = _mesh(8, 4)
    ns = SimpleNamespace(sample_candidates=cs["k_cand"])
    R = cs["K"] + 1

    def body(lg, sp, temp, top_p, th, tl):
        lane = smp.LaneParams(temperature=temp, top_p=top_p, seed=jnp.zeros_like(tl).astype(jnp.uint32), thinking=th,
                              think_len=tl)
        td = smp.target_dist(lg, SamplerConsts(special_mask=sp), lane, cfg=ns)
        return SV.target_keep(ns, td, lane)[1], smp._needs_exact(td.vals, td.lse, td.kth_max, lane)

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P(None, CHIP), P(CHIP), P(), P(), P(), P()),
                              out_specs=(P(), P()), check_vma=False))
    T = cs["logits"].shape[0]
    a, b = f(cs["logits"].astype(np.float32), cs["special"], np.repeat(cs["temp"], R).astype(np.float32),
             np.repeat(cs["top_p"], R).astype(np.float32), np.zeros(T, bool), np.zeros(T, np.int32))
    assert np.array_equal(np.asarray(a), np.asarray(b)) and np.asarray(a).any()


# ------------------------------------------------------------------------------------------------ (b)
def _ctx_logits(prefix, salt, V, scale=1.5):
    """Deterministic logits of a context (a function of the prefix: the target / draft models of the analytic test)."""
    r = np.random.default_rng(zlib.crc32(f"{salt}:{V}:{[int(t) for t in prefix]}".encode()))
    return r.normal(0, scale, V)


def _analytic(V, K, keff, *, special_ids, T, top_p, k_cand, q_shift=0):
    """-> (max abs error of the stream law vs the target chain over every prefix of 1..keff+1 tokens, n prefixes,
    the same error of the NumPy ref weights)."""
    special = np.zeros(V, bool)
    special[list(special_ids)] = True
    th0, tl0 = True, 0

    def think(prefix):
        th, tl = th0, tl0
        for t in prefix:
            tl += int(th)
            th = th and int(t) != CTRL["ctrl2"]
        return th, tl

    def target_next(prefix):
        th, tl = think(prefix)
        return VR.target_law_ref(_ctx_logits(prefix, "t", V), T, top_p, th, tl, special, chips=1, k=k_cand)

    D = np.array(list(itertools.product(range(V), repeat=K)), np.int64)
    b, R = D.shape[0], K + 1
    logits = np.stack([_ctx_logits(d[:r], "t", V) for d in D for r in range(R)])
    qz = np.stack([[_ctx_logits(d[:k], "q", V) / T for k in range(K)] for d in D])
    valid = np.zeros((b, R), bool)
    valid[:, : keff + 1] = True
    mesh, prog = _bv_prog(1, 1, k_cand, q_shift=q_shift)
    out, _ = _run(prog, mesh, logits, special, np.full(b, T), np.full(b, top_p), np.arange(b), np.full(b, th0),
                  np.full(b, tl0), D, qz, valid)
    Q = np.stack([[VR.softmax_ref(qz[n, k]) for k in range(K)] for n in range(b)])
    q_prob = np.array([np.prod([Q[n, k, D[n, k]] for k in range(keff)]) for n in range(b)]) / V ** (K - keff)
    law = VR.block_law(D, q_prob, out["h"].astype(np.float64), out["w_local"].astype(np.float64))
    err, n = VR.stream_prefix_error(law, target_next, V, keff + 1)
    # the float64 NumPy ref on the same inputs (its own P), as a check of the integration itself
    H, W = [], []
    for n_ in range(b):
        Pm = np.stack([target_next(tuple(D[n_, :r])) for r in range(R)])
        w = VR.block_weights_ref(Pm, Q[n_], D[n_], keff)
        H.append(w["h"])
        W.append(w["res"])
    err_ref, _ = VR.stream_prefix_error(VR.block_law(D, q_prob, H, W), target_next, V, keff + 1)
    return err, n, err_ref, out


@pytest.mark.parametrize("keff", [3, 1])
def test_analytic_law_v5_k3(keff):
    err, n, err_ref, out = _analytic(5, 3, keff, special_ids=(3,), T=0.9, top_p=0.8, k_cand=2)
    assert n == sum(5 ** m for m in range(1, keff + 2))
    assert err_ref <= 1e-12, err_ref
    assert err <= LAW_ERR, err
    assert out["need"].any() and (~out["need"]).any()       # exact and fast nucleus paths both used


def test_analytic_law_v12_ctrl2():
    err, n, err_ref, out = _analytic(12, 2, 2, special_ids=(3, 7), T=1.0, top_p=0.9, k_cand=3)
    assert n == 12 + 144 + 1728
    assert err_ref <= 1e-12 and err <= LAW_ERR, (err, err_ref)


def test_analytic_law_q_shift_mutant_fails():
    err, _, _, _ = _analytic(5, 3, 3, special_ids=(3,), T=0.9, top_p=0.8, k_cand=2, q_shift=1)
    assert err > 1e-3, err


# ------------------------------------------------------------------------------------------------ (d)
N_DRAWS = 4000


@functools.lru_cache(maxsize=None)
def _markov_prog(chip_fold: bool, k: int = 2):
    from ergo_tpu.model.draft_weights import DraftWeights
    from ergo_tpu.spec.markov import markov_sample
    mesh = _mesh(8, 4)
    ns = SimpleNamespace(mf=4, model=SimpleNamespace(vocab_size=512))

    def body(U, w1, w2, temp, keys):
        dw = DraftWeights(fc=w1, hidden_norm=w1, layers=(), norm=w1, markov_w1=w1, markov_w2=w2)
        e0 = jnp.zeros((U.shape[0], w1.shape[1]), jnp.float32)
        out = markov_sample(ns, dw, U, e0, k, temp, keys, mode="f32", chip_fold=chip_fold)
        return out["drafts"], out["logq"]

    return mesh, jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P(None, None, CHIP), P(CHIP), P(CHIP), P(), P()),
                                       out_specs=(P(), P()), check_vma=False))


def _periodic_logits(rng, V=512, C=32):
    """Every chip's slice holds the same values: with no chip fold every chip draws the same noise, so the winner is
    always on chip 0 (the mutant's signature); with the fold the law is the softmax over all V ids."""
    base = rng.normal(0, 1.0, V // C)
    return np.tile(base, C)


def _markov_draws(chip_fold: bool):
    rng = np.random.default_rng(11)
    V, k, r = 512, 2, 8
    U = np.stack([_periodic_logits(rng), rng.normal(0, 1.0, V)])           # step 0 periodic, step 1 generic
    T = 0.8
    mesh, prog = _markov_prog(chip_fold, k)
    seeds = np.arange(N_DRAWS, dtype=np.uint32)
    keys = np.asarray(SV.spec_keys(jnp.asarray(seeds), jnp.zeros(N_DRAWS, jnp.int32), SV.DRAFT, k))
    d, logq = prog(np.broadcast_to(U, (N_DRAWS, k, V)).astype(np.float32), np.zeros((V, r), np.float32),
                   np.zeros((V, r), np.float32), np.full(N_DRAWS, T, np.float32), keys)
    return np.asarray(d), np.asarray(logq), [VR.softmax_ref(U[s], T) for s in range(k)]


def test_markov_draws_follow_q():
    d, logq, Q = _markov_draws(True)
    for s in range(2):
        g = chi2_gof(d[:, s], Q[s])
        assert g["p"] > P_BAR, (s, g)
        np.testing.assert_allclose(logq[:, s], np.log(Q[s][d[:, s]]), atol=2e-5)
    assert len(set(d[:, 0] // 16)) > 16                    # draws spread over the chips


def test_markov_no_chip_fold_mutant_fails():
    d, _, Q = _markov_draws(False)
    assert chi2_gof(d[:, 0], Q[0])["p"] < P_BAR


def _residual_draws(chip_fold: bool):
    """K = 1, d_1 banned by the thinking mask (P(d_1) = 0 -> pi_1 = 0 -> tau = 0): the correction is a draw from the
    residual max(P_1 - Q_1, 0) / rho_0. P_1 periodic across chips (mutant signature), Q_1 generic."""
    rng = np.random.default_rng(5)
    V, C, K = 512, 32, 1
    R = K + 1
    special = np.zeros(V, bool)
    special[3] = True
    lp = _periodic_logits(rng) * 2.0
    logits = np.tile(np.stack([lp, rng.normal(0, 1, V)]), (N_DRAWS, 1))   # rows (P_1, P_2) per lane
    qz = np.broadcast_to(rng.normal(0, 1.0, V), (N_DRAWS, K, V))
    drafts = np.full((N_DRAWS, K), 3, np.int64)
    mesh, prog = _bv_prog(8, 4, 16, chip_fold=chip_fold)
    out, aux = _run(prog, mesh, logits, special, np.ones(N_DRAWS), np.ones(N_DRAWS), np.arange(N_DRAWS),
                    np.ones(N_DRAWS, bool), np.ones(N_DRAWS, np.int32), drafts, qz, np.ones((N_DRAWS, R), bool))
    Pm = VR.target_law_ref(lp, 1.0, 1.0, True, 1, special)
    res = np.maximum(Pm - VR.softmax_ref(qz[0, 0]), 0.0)
    return out, res / res.sum()


def test_residual_draws_follow_residual_law():
    out, law = _residual_draws(True)
    assert (out["tau"] == 0).all() and not out["fallback"].any()
    g = chi2_gof(out["c"], law)
    assert g["p"] > P_BAR, g


def test_residual_no_chip_fold_mutant_fails():
    out, law = _residual_draws(False)
    assert chi2_gof(out["c"], law)["p"] < P_BAR


# ------------------------------------------------------------------------------------------------ helpers
def test_chi2_sf_matches_scipy():
    st = pytest.importorskip("scipy.stats")
    for df in (1, 2, 5, 20, 21, 100):
        for x in (0.01, 0.5, 3.0, 10.0, 25.0, 60.0, 150.0):
            assert chi2_sf(x, df) == pytest.approx(float(st.chi2.sf(x, df)), rel=1e-9, abs=1e-14), (x, df)


def test_spec_keys_distinct_and_tagged():
    k = np.asarray(SV.spec_keys(jnp.asarray([7, 7], jnp.uint32), jnp.asarray([0, 1], jnp.int32), SV.UNIFORM, 5))
    flat = {tuple(x) for x in k.reshape(-1, 2).tolist()}
    assert len(flat) == 10                                   # per lane-gen and row
    other = np.asarray(SV.spec_keys(jnp.asarray([7], jnp.uint32), jnp.asarray([0], jnp.int32), SV.RESIDUAL, 5))
    assert not ({tuple(x) for x in other.reshape(-1, 2).tolist()} & flat)
    # never the ordinary sampler's fold_in(PRNGKey(seed), pos) for pos < 2^30
    base = np.asarray(jax.random.fold_in(jax.random.PRNGKey(7), 2 ** 30))
    assert not np.array_equal(base, np.asarray(jax.random.fold_in(jax.random.PRNGKey(7), 0)))
