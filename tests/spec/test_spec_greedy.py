"""SPEC-DECODE §8 G-S1 (CPU TINY) and §5: the greedy spec round on device == non-spec greedy.

Setup (tests/spec/spec_harness.py): TINY target (4 layers, local window 16, global layer 3, "stable" ckpt), TINY
DSpark draft, K = 4, target local ring slack 8 (W_ring 24), S_max 128, 32 fake CPU devices. Every request runs
through the real programs: prefill chunks, then spec_decode[1] calls (8 rounds each) vs decode[1] calls.

Criterion (check_greedy, fail closed): spec tokens == non-spec greedy tokens; a first divergence is excused only at a
teacher-forced near tie (top-2 margin < 0.05 nat on the common prefix: R-row vs 1-row numerics, DR#14), and every
spec token is scored teacher-forced (BAD = a token more than 0.05 nat below the masked argmax under the prefill-path
scorer AND the decode-path replay: must be 0). Asserted: all 4 modes of every case token-identical, 1,020 tokens
scored (N_GEN); the multi-lane case (spec_decode[4] vs decode[4]) per lane.

Cases: drafts real TINY draft / oracle (tau = K) / always-wrong / random; ctx > W_ring (wrap); stop inside a block;
max_new mid-block; S_max edge (K_eff < K); strict thinking with ctrl2 among the drafts; lane reuse.
Mutants that must FAIL: no window gather with slack 0 (the spec writes overwrite live window slots, DR#27); tau off by
one. Also: test_ring_slack_bitwise_no_change_nonspec (slack 8 vs 0, spec off: KV of every layer and tokens bitwise),
the accept/commit unit (spec/verify.py == spec/verify_ref.py), the §3 collective table, the reduce-precision census.
"""
from __future__ import annotations

import dataclasses
from collections import Counter

import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.config import CTRL
from ergo_tpu.runtime import programs as pg
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

K = H.K
# (name, prompt length, offset, max_new): ctx > W_ring for all; "stop" ends on a STOP id inside a round, "edge" runs
# to S_max (K_eff < K in the last rounds), "midblock" ends on max_new inside a round
CASES = {"wrap": (30, 20, 64), "stop": (12, 20, 128), "edge": (41, 20, 128), "midblock": (20, 101, 23)}
MODES = ("real", "oracle", "wrong", "random")
# generated tokens per case (the non-spec reference; every mode must score exactly this many): 255 x 4 modes = 1020
N_GEN = {"wrap": 64, "stop": 80, "edge": 88, "midblock": 23}
assert sum(N_GEN.values()) * len(MODES) == 1020


def _ids(n, off):
    return H.prompt(n, off=off, step=(off % 11) + 3)


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    cfg = H.make_cfg()
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("spec_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("spec_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, spec_draft_hook=H.table_hook, admit=False)
    return dict(cfg=cfg, mesh=mesh, w=w, st=st, ds=ds, special=special, progs=progs, refs={})


def _ref(S, name, ids, max_new, *, lane=0, thinking_open=False):
    key = (name, lane, thinking_open)
    if key not in S["refs"]:
        S["refs"][key] = H.run_request(S["progs"], S["cfg"], S["mesh"], S["w"], ids, max_new=max_new, spec=False,
                                       lane=lane, thinking_open=thinking_open)[0]
    return S["refs"][key]


def _arg(S, mode, lane, seq, seed=0):
    cfg, mesh = S["cfg"], S["mesh"]
    if mode == "real":
        return H.hook_arg(cfg, mesh, 0)
    if mode == "oracle":
        return H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {lane: seq}))
    if mode == "wrong":
        return H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {lane: seq}, shift=1))
    return H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {}, rand_seed=seed))


def _spec(S, ids, max_new, mode, ref, *, progs=None, cfg=None, lane=0, thinking_open=False, state=None, seed=0):
    cfg = cfg or S["cfg"]
    progs = progs or S["progs"]
    arg = _arg(S, mode, lane, ids + ref.tokens, seed)
    return H.run_request(progs, cfg, S["mesh"], S["w"], ids, max_new=max_new, spec=True, arg=arg, lane=lane,
                         thinking_open=thinking_open, state=state)


def _check(S, ids, ref, got, **kw):
    return H.check_greedy(S["cfg"], S["mesh"], S["w"].target, S["special"], ids, ref, got, **kw)


# ------------------------------------------------------------------------------------------------ G-S1 cases
@pytest.mark.parametrize("case", sorted(CASES))
def test_spec_greedy_equals_nonspec(S, case):
    n, off, max_new = CASES[case]
    ids = _ids(n, off)
    ref = _ref(S, case, ids, max_new)
    # the case geometry is what it claims (fail closed: a changed ckpt must not silently weaken the gate)
    if case == "stop":
        assert ref.reason == 1 and ref.tokens[-1] in (1, 248)
    if case == "edge":
        assert ref.reason == 2 and n + len(ref.tokens) == S["cfg"].runtime.max_seq + 1
    if case == "midblock":
        assert ref.reason == 2 and len(ref.tokens) == max_new and (max_new - 1) % (K + 1) != 0
    assert n + len(ref.tokens) > 24 + 16                  # past W_ring + window: the ring wrapped
    res = {}
    for mode in MODES:
        got, _ = _spec(S, ids, max_new, mode, ref)
        res[mode] = _check(S, ids, ref, got, label=f"{case}/{mode}")
        res[mode]["stats"] = got.stats
    # oracle drafts are all accepted while the run is identical: tau = K in every full round
    if res["oracle"]["identical"]:
        st = res["oracle"]["stats"]
        assert st[K] >= st.sum() - 1, st                     # the last round may be cut (stop / max_new / S_max)
    for mode in ("wrong",):                                    # always-wrong: tau = 0 every round
        assert res[mode]["stats"][0] == res[mode]["stats"].sum()
    # every mode token-identical (S2 review: ">= 3 of 4" let one broken mode per case pass) and the scored count fixed
    assert all(r["identical"] for r in res.values()), {m: (r["identical"], r["div"]) for m, r in res.items()}
    assert len(ref.tokens) == N_GEN[case] and all(r["n"] == N_GEN[case] for r in res.values())


def test_stop_and_midblock_cut_inside_a_round(S):
    """The oracle run of "stop" ends on a STOP id that is not the last token of its round, and "midblock" ends on
    max_new inside a round: the cut code path really ran (rounds emit K+1 tokens under oracle drafts)."""
    for case in ("stop", "midblock"):
        n, off, max_new = CASES[case]
        ids = _ids(n, off)
        ref = _ref(S, case, ids, max_new)
        got, _ = _spec(S, ids, max_new, "oracle", ref)
        assert got.tokens == ref.tokens and got.reason == ref.reason
        n_dec = len(got.tokens) - 1                          # tokens of the spec calls (the first is the prefill's)
        assert n_dec % (K + 1) != 0, (case, n_dec)


def _think_weights(S):
    """The TINY target steered onto the §6 masks: hidden dim 7 gets +40 in every embedding row and the LM head reads
    dim 7 only for ctrl3 (a special id: masked while thinking) at 8.0 and ctrl2 at 4.8. Strict thinking from a ctrl1
    prompt then gives: token 0 ordinary (block empty: ctrl2 and ctrl3 masked), token 1 = ctrl2 (allowed once
    think_len > 0; closes thinking), then ctrl3 (unmasked once thinking is closed). So the target's choice at every
    row depends on the thinking state the ACCEPTED drafts put that row in."""
    if "think_w" not in S:
        st = dict(S["st"])
        E = np.array(st["tok_embeddings.weight"], copy=True)
        O = np.array(st["output.weight"], copy=True)
        E[:, 7] += 40.0
        O[:, 7] = 0.0
        O[CTRL["ctrl3"], 7] = 8.0
        O[CTRL["ctrl2"], 7] = 4.8
        st["tok_embeddings.weight"], st["output.weight"] = E, O
        S["think_w"] = H.weights(S["cfg"], S["mesh"], st, S["ds"])
    return S["think_w"]


def _think_case(S, progs, w, ref=None):
    """-> (ids, ref, {mode: check result}) for oracle / ctrl2-salted random / real drafts on the steered target."""
    cfg, mesh = S["cfg"], S["mesh"]
    ids = _ids(20, 20) + [CTRL["ctrl1"]]
    if ref is None:
        ref, _ = H.run_request(S["progs"], cfg, mesh, w, ids, max_new=40, spec=False, thinking_open=True)
    tab = H.oracle_table(cfg, {}, rand_seed=11)
    tab[:, ::3] = CTRL["ctrl2"]
    tab[:, 1::7] = CTRL["ctrl3"]
    args = {"oracle": H.hook_arg(cfg, mesh, 1, H.oracle_table(cfg, {0: ids + ref.tokens})),
            "salted": H.hook_arg(cfg, mesh, 1, tab), "real": H.hook_arg(cfg, mesh, 0)}
    out = {}
    for mode, arg in args.items():
        got, _ = H.run_request(progs, cfg, mesh, w, ids, max_new=40, spec=True, arg=arg, thinking_open=True)
        out[mode] = H.check_greedy(cfg, mesh, w.target, S["special"], ids, ref, got, thinking_open=True,
                                   label=f"think/{mode}")
        out[mode]["stats"] = got.stats
    return ids, ref, out


def test_thinking_ctrl2_among_drafts(S):
    """Strict thinking (§6 per-row masks) on a target steered so the masks decide every token (_think_weights):
    an accepted ctrl2 draft must unmask ctrl3 for the NEXT verify row, and the committed state must carry the closed
    block into the next round. All three draft modes token-identical. Must-FAIL mutants (in-test, programs rebuilt):
    M3 row_thinking ignores the drafts; M4 scan_thinking never updates the lane state."""
    from ergo_tpu.spec import verify as SV
    w = _think_weights(S)
    ids, ref, out = _think_case(S, S["progs"], w)
    c2, c3 = CTRL["ctrl2"], CTRL["ctrl3"]
    assert ref.tokens[0] not in (c2, c3) and ref.tokens[1] == c2 and set(ref.tokens[2:]) == {c3}, ref.tokens[:6]
    assert ref.reason == 2 and len(ref.tokens) == 40
    assert all(r["identical"] for r in out.values()), {m: r["div"] for m, r in out.items()}
    st = out["oracle"]["stats"]
    assert st[K] >= st.sum() - 1, st                         # ctrl2 then ctrl3 drafts accepted in the same round
    for name, mut in (("M3", lambda th, tl, d: tuple(jnp.repeat(jnp.asarray(x)[:, None], d.shape[1] + 1, 1)
                                                      for x in (jnp.asarray(th, bool), jnp.asarray(tl, jnp.int32)))),
                      ("M4", None)):
        mp = pytest.MonkeyPatch()
        if name == "M3":
            mp.setattr(SV, "row_thinking", mut)
        else:
            mp.setattr(SV, "scan_thinking", lambda th, tl, e, n_f: (jnp.asarray(th, bool), jnp.asarray(tl, jnp.int32)))
        try:
            progs_m = pg.build_programs(S["cfg"], S["mesh"], S["special"], spec_draft_hook=H.table_hook, admit=False)
            with pytest.raises(AssertionError, match="BAD tokens|first divergence|finish"):
                _think_case(S, progs_m, w, ref)
        finally:
            mp.undo()


def test_lane_reuse(S):
    """Request A then B on lane 2 without a reset (stale target ring / global / draft rows of A beyond B's
    positions): B == fresh non-spec B."""
    a_ids, b_ids = _ids(41, 20), _ids(12, 20)
    ref_a = _ref(S, "edge", a_ids, 128)
    ref_b = _ref(S, "stop", b_ids, 128)
    _, st = _spec(S, a_ids, 128, "real", ref_a, lane=2)
    got_b, _ = _spec(S, b_ids, 128, "oracle", ref_b, lane=2, state=st)
    r = _check(S, b_ids, ref_b, got_b, label="reuse")
    assert r["identical"]


def test_spec_multilane_equals_decode4(S):
    """spec_decode[4] with 4 live lanes at different positions and finish states == decode[4] per lane (lane-major
    [b*(K+1)] verify rows, per-lane accept / commit_cut / finish): lane 0 "stop" prompt with oracle drafts (stops
    inside a round while the others continue), lane 1 "edge" prompt with a partial table (~30% wrong; runs to S_max),
    lane 2 "wrap" (max_new 96) with always-wrong drafts (tau = 0), lane 3 "midblock" with random drafts; then all lanes with the
    real TINY draft."""
    cfg, mesh = S["cfg"], S["mesh"]
    names = ("stop", "edge", "wrap", "midblock")
    reqs = [(lane, _ids(CASES[c][0], CASES[c][1]), 96 if c == "wrap" else CASES[c][2]) for lane, c in enumerate(names)]
    ref = H.run_multi(S["progs"], cfg, mesh, S["w"], reqs, spec=False, b=4)
    assert ref[0].reason == 1 and ref[1].reason == 2 and len(reqs[1][1]) + len(ref[1].tokens) == cfg.runtime.max_seq + 1
    assert len(ref[0].tokens) < min(len(ref[i].tokens) for i in (1, 2))      # lane 0 finishes while others run
    seqs = {lane: ids + ref[lane].tokens for lane, ids, _ in reqs}
    tab = H.oracle_table(cfg, seqs)
    rng = np.random.default_rng(7)
    part = rng.random(tab.shape[1]) < 0.3
    tab[1, part] = (tab[1, part] + 1) % cfg.model.vocab_size
    tab[2] = H.oracle_table(cfg, seqs, shift=1)[2]
    tab[3] = H.oracle_table(cfg, {}, rand_seed=3)[3]
    n_tok, n_ident = 0, 0
    for mode, arg in (("table", H.hook_arg(cfg, mesh, 1, tab)), ("real", H.hook_arg(cfg, mesh, 0))):
        got = H.run_multi(S["progs"], cfg, mesh, S["w"], reqs, spec=True, arg=arg, b=4)
        for lane, ids, _ in reqs:
            r = H.check_greedy(cfg, mesh, S["w"].target, S["special"], ids, ref[lane], got[lane], b=4,
                               label=f"multi/{mode}/lane{lane}")
            n_tok += r["n"]
            n_ident += r["identical"]
        if mode == "table":
            st = {lane: got[lane].stats for lane in range(4)}
            assert st[2][0] == st[2].sum()                                       # always-wrong: tau = 0
            assert 0 < st[1][0] < st[1].sum()                                    # partial: mixed tau
            if got[0].tokens == ref[0].tokens:
                assert st[0][K] >= st[0].sum() - 1, st[0]                        # oracle: tau = K but the cut round
    assert n_tok == 2 * sum(len(ref[lane].tokens) for lane in range(4)) == 574
    assert n_ident == 8, n_ident                    # measured 8/8 identical; a near-tie excuse must be recorded here


def test_scorer_decode_replay_is_the_decode_path(S):
    """check_greedy's second opinion (decode_scores) replays the ORDINARY decode: on a decode[1] run every token is its
    exact argmax (gap 0.0, all 88 rows), and a token replaced by a far-off one is BAD under both scorers (the
    criterion still fails closed)."""
    cfg, mesh, tw = S["cfg"], S["mesh"], S["w"].target
    n, off, max_new = CASES["edge"]
    ids = _ids(n, off)
    ref = _ref(S, "edge", ids, max_new)
    gd, _ = H.decode_scores(cfg, mesh, tw, S["special"], ids + ref.tokens, len(ids))
    assert len(gd) == len(ref.tokens) == 88 and float(gd.max()) == 0.0
    j = 40
    gp, _ = H.scores(cfg, mesh, tw, S["special"], ids + ref.tokens, len(ids))
    from ergo_tpu.cache import kv as kvc
    seq = np.pad(np.asarray(ids + ref.tokens[:j], np.int32), (0, 128 - n - j))
    lg = np.asarray(H.full_logits_prog(cfg, mesh)(tw, kvc.init_kv(cfg, mesh), jnp.asarray(seq), jnp.int32(n + j)))
    worst = int(np.argmin(lg[n + j - 1]))
    bad = H.Result(ref.tokens[:j] + [worst] + ref.tokens[j + 1:], ref.reason)
    with pytest.raises(AssertionError, match=rf"BAD tokens at \[{j}[],]"):        # the swap (and its fallout)
        H.check_greedy(cfg, mesh, tw, S["special"], ids, bad, bad, label="corrupt")
    assert float(gp.max()) <= H.TIE


# ------------------------------------------------------------------------------------------------ mutants
def test_mutant_no_window_gather_slack0_fails(S):
    """DR#27 mutant: the same spec program on a ring of exactly `window` slots (slack 0: direct read, no gather);
    verify rows overwrite window slots the earlier rows still read -> the G-S1 check must FAIL."""
    cfg_m = H.unvalidated(S["cfg"], local_ring_slack=0)
    progs_m = pg.build_programs(cfg_m, S["mesh"], S["special"], spec_draft_hook=H.table_hook, admit=False)
    n, off, max_new = CASES["wrap"]
    ids = _ids(n, off)
    ref = _ref(S, "wrap", ids, max_new)
    got, _ = _spec(S, ids, max_new, "oracle", ref, progs=progs_m, cfg=cfg_m)
    with pytest.raises(AssertionError, match="BAD tokens|first divergence"):
        _check(S, ids, ref, got, label="mutant-slack0")


def test_mutant_tau_off_by_one_fails(S, monkeypatch):
    from ergo_tpu.spec import verify as SV
    orig = SV.greedy_accept

    def plus_one(drafts, target, valid):
        k_eff = jnp.sum(valid, axis=1).astype(jnp.int32) - 1
        return jnp.minimum(orig(drafts, target, valid) + 1, jnp.maximum(k_eff, 0))

    monkeypatch.setattr(SV, "greedy_accept", plus_one)
    progs_m = pg.build_programs(S["cfg"], S["mesh"], S["special"], spec_draft_hook=H.table_hook, admit=False)
    n, off, max_new = CASES["wrap"]
    ids = _ids(n, off)
    ref = _ref(S, "wrap", ids, max_new)
    got, _ = _spec(S, ids, max_new, "wrong", ref, progs=progs_m)
    with pytest.raises(AssertionError, match="BAD tokens|first divergence"):
        _check(S, ids, ref, got, label="mutant-tau+1")


# ------------------------------------------------------------------------------------------------ §5 ring slack
def _kv_np(state):
    return {f: [np.asarray(x) for x in getattr(state.kv, f)] for f in ("local_k", "local_v", "global_k", "global_v")}


def test_ring_slack_bitwise_no_change_nonspec(S):
    """Spec off, slack 8 (W_ring 24, window gather) vs slack 0 (the pre-spec program): after a 2-chunk prefill
    (ctx 70 > W_ring: wrapped) and 2 decode calls, every layer's global cache and the window slots of every local
    ring are bitwise equal (so every layer's hidden state was), and the tokens are equal. Mutant: reading all W_ring
    slots in ring order (the §5 fallback layout) changes the bits."""
    mesh = S["mesh"]
    ids = _ids(70, 20)
    lane = 1
    out = {}
    for slack in (0, 8):
        cfg = H.make_cfg(spec_enabled=False, slack=slack)
        progs = pg.build_programs(cfg, mesh, S["special"], admit=False)
        tw = S["w"].target
        st = progs.init_state()
        st, tok, fin, _ = H.prefill(progs, cfg, mesh, tw, st, ids, lane, max_new=64)
        assert not fin
        after_prefill = _kv_np(st)
        toks = [tok]
        for _ in range(2):
            inp = pg.make_decode_input(mesh, cfg, lanes=[lane, 0, 2, 3], n_steps=8)
            st, o = progs.decode[4](tw, st, inp)
            toks += [int(t) for t in pg.read_replicated(o.tokens)[lane][: int(pg.read_replicated(o.counts)[lane])]]
        out[slack] = (after_prefill, _kv_np(st), toks, int(pg.read_replicated(st.pos)[lane]))
    p_end = out[0][3]
    assert out[0][2] == out[8][2] and out[0][3] == out[8][3] and len(out[0][2]) == 17
    win = 16
    n_cmp = 0
    for stage, p in ((0, len(ids)), (1, p_end)):
        a, b = out[0][stage], out[8][stage]
        for f in ("global_k", "global_v"):
            for x, y in zip(a[f], b[f]):
                assert np.array_equal(x.view(np.uint16), y.view(np.uint16)), (stage, f)
                n_cmp += x.size
        pos = np.arange(p - win, p)
        for f in ("local_k", "local_v"):
            for x, y in zip(a[f], b[f]):
                assert x.shape[2] == win and y.shape[2] == win + 8
                xa, yb = x[:, lane][:, pos % win], y[:, lane][:, pos % (win + 8)]
                assert np.array_equal(xa.view(np.uint16), yb.view(np.uint16)), (stage, f)
                n_cmp += xa.size
    assert n_cmp > 0


def test_ring_slack_mutant_full_ring_read_changes_bits(S, monkeypatch):
    """Mutant of the bitwise gate: attend over all W_ring slots (ring order) instead of the window gather."""
    from ergo_tpu.kernels.attention import xla as X

    def full_ring(q, k_ring, v_ring, lanes, pos, *, window, scale):
        W = k_ring.shape[1]
        k = jnp.take(k_ring, lanes, axis=0, mode="clip")
        v = jnp.take(v_ring, lanes, axis=0, mode="clip")
        p = pos.astype(jnp.int32)[:, None]
        s_idx = jnp.arange(W, dtype=jnp.int32)[None, :]
        k_pos = p - jnp.mod(p - s_idx, W)
        d = p - k_pos
        vis = (k_pos >= 0) & (d >= 0) & (d <= window - 1)
        return X._attend(q[:, None], k, v, vis[:, None, :], scale)[:, 0]

    monkeypatch.setattr(X, "decode_local_xla", full_ring)
    mesh = S["mesh"]
    ids = _ids(70, 20)
    outs = []
    for slack in (0, 8):
        cfg = H.make_cfg(spec_enabled=False, slack=slack)
        progs = pg.build_programs(cfg, mesh, S["special"], admit=False)
        tw = S["w"].target
        st = progs.init_state()
        st, _, _, _ = H.prefill(progs, cfg, mesh, tw, st, ids, 1, max_new=64)
        inp = pg.make_decode_input(mesh, cfg, lanes=[1, 0, 2, 3], n_steps=8)
        st, _ = progs.decode[4](tw, st, inp)
        outs.append(_kv_np(st))
    differs = any(not np.array_equal(x.view(np.uint16), y.view(np.uint16))
                  for f in ("global_k", "global_v") for x, y in zip(outs[0][f], outs[1][f]))
    assert differs, "the bitwise gate cannot see a slot-order change"


# ------------------------------------------------------------------------------------------------ accept unit
def test_verify_matches_reference():
    """spec/verify.py (JAX) == spec/verify_ref.py on 4000 random rounds (ties, STOP ids, max_new / S_max cuts,
    dead lanes); mutant: tau + 1 disagrees."""
    from ergo_tpu.spec import verify as SV
    from ergo_tpu.spec.verify_ref import greedy_round_ref, greedy_tau_ref
    rng = np.random.default_rng(0)
    n, k, S_max = 4000, K, 128
    V = 6
    drafts = rng.integers(0, V, (n, k))
    target = rng.integers(0, V, (n, k + 1))
    agree = rng.random((n, k)) < 0.7
    target[:, :k] = np.where(agree, drafts, target[:, :k])
    target[rng.random((n, k + 1)) < 0.05] = 1                     # STOP ids
    pos = rng.integers(100, S_max, n)
    gen = rng.integers(1, 30, n)
    max_new = gen + rng.integers(1, 8, n)
    live = rng.random(n) < 0.95
    tok = rng.integers(0, V, n)
    j = lambda a: jnp.asarray(a, jnp.int32)  # noqa: E731
    rp, valid = SV.row_positions(j(pos), jnp.asarray(live), k, S_max)
    tau = np.asarray(SV.greedy_accept(j(drafts), j(target), valid))
    e = SV.emitted(j(drafts), j(target), jnp.asarray(tau))
    nn = jnp.where(jnp.asarray(live), jnp.asarray(tau) + 1, 0)
    n_f, stop, length = (np.asarray(x) for x in SV.commit_cut(e, nn, j(gen), j(pos), j(max_new), S_max))
    e = np.asarray(e)
    n_cmp = 0
    for i in range(n):
        r = greedy_round_ref(int(tok[i]), drafts[i], target[i], int(pos[i]), int(gen[i]), int(max_new[i]), S_max,
                             bool(live[i]))
        assert e[i, : n_f[i]].tolist() == r["emitted"], i
        assert bool(stop[i] | length[i]) == r["finished"] and (r["reason"] != 1 or stop[i]) and \
            (r["reason"] != 2 or length[i]), i
        if live[i]:
            assert tau[i] == greedy_tau_ref(drafts[i], target[i], int(pos[i]), S_max), i
            n_cmp += 1
    assert n_cmp > 3500
    # mutant: off by one must disagree somewhere
    mut = np.minimum(tau + 1, k)
    ref_t = np.array([greedy_tau_ref(drafts[i], target[i], int(pos[i]), S_max) for i in range(n)])
    assert (mut[live] != ref_t[live]).any()


def _thinking_pipeline(SV, th0, tl0, drafts, logits, pos, gen, max_new, live, S_max, special):
    """spec/verify.py's thinking path as the spec round runs it: row_thinking -> per-row masked argmax -> accept ->
    emitted -> commit_cut -> scan_thinking. -> (emitted [n, K+1], n_final, th, tl) numpy."""
    from ergo_tpu.spec.verify_ref import strict_thinking_argmax
    j = lambda a: jnp.asarray(a, jnp.int32)  # noqa: E731
    th_r, tl_r = (np.asarray(x) for x in SV.row_thinking(jnp.asarray(th0), j(tl0), j(drafts)))
    n, R = logits.shape[:2]
    target = np.array([[strict_thinking_argmax(logits[i, r], bool(th_r[i, r]), int(tl_r[i, r]), special)
                        for r in range(R)] for i in range(n)])
    _, valid = SV.row_positions(j(pos), jnp.asarray(live), R - 1, S_max)
    tau = SV.greedy_accept(j(drafts), j(target), valid)
    e = SV.emitted(j(drafts), j(target), tau)
    nn = jnp.where(jnp.asarray(live), tau + 1, 0)
    n_f, _, _ = SV.commit_cut(e, nn, j(gen), j(pos), j(max_new), S_max)
    th, tl = SV.scan_thinking(jnp.asarray(th0), j(tl0), e, n_f)
    return np.asarray(e), np.asarray(n_f), np.asarray(th), np.asarray(tl)


def test_verify_thinking_matches_reference():
    """§6 per-row strict-thinking masks: spec/verify.py (row_thinking + scan_thinking around the accept) ==
    verify_ref.greedy_round_thinking_ref (token-by-token ordinary-decode replay) on 3000 random rounds whose drafts
    agree ~75% with the replayed target and are salted with ctrl2 / special ids (logits boosted on them).
    Must-FAIL mutants: M3 row_thinking ignores the drafts (every row = the lane state); M4 scan_thinking never
    updates the lane state."""
    from ergo_tpu.reference.naive import default_special_ids
    from ergo_tpu.spec import verify as SV
    from ergo_tpu.spec.verify_ref import greedy_round_thinking_ref, strict_thinking_argmax
    rng = np.random.default_rng(1)
    n, k, S_max, V = 3000, K, 128, 12
    special = list(default_special_ids(V))
    c2 = CTRL["ctrl2"]
    logits = rng.normal(size=(n, k + 1, V))
    logits[:, :, special] += 1.5
    logits[:, :, c2] += 2.0
    th0 = rng.random(n) < 0.8
    tl0 = np.where(rng.random(n) < 0.5, 0, rng.integers(1, 5, n))
    pos = rng.integers(90, S_max, n)
    gen = rng.integers(1, 30, n)
    max_new = gen + rng.integers(1, 8, n)
    live = rng.random(n) < 0.95
    tok = rng.integers(0, V, n)
    drafts = np.zeros((n, k), np.int64)
    for i in range(n):                         # drafts follow the replayed (correctly masked) target ~75% of the time
        th, tl = bool(th0[i]), int(tl0[i])
        for r in range(k):
            t = strict_thinking_argmax(logits[i, r], th, tl, special)
            d = t if rng.random() < 0.75 else (c2 if rng.random() < 0.4 else int(rng.integers(0, V)))
            drafts[i, r] = d
            tl += int(th)
            th = th and d != c2
    refs = [greedy_round_thinking_ref(int(tok[i]), drafts[i], logits[i], int(pos[i]), int(gen[i]), int(max_new[i]),
                                      S_max, bool(th0[i]), int(tl0[i]), special, bool(live[i])) for i in range(n)]

    def mismatches(sv):
        e, n_f, th, tl = _thinking_pipeline(sv, th0, tl0, drafts, logits, pos, gen, max_new, live, S_max, special)
        bad = 0
        for i, r in enumerate(refs):
            if e[i, : n_f[i]].tolist() != r["emitted"] or bool(th[i]) != r["thinking"] or int(tl[i]) != r["think_len"]:
                bad += 1
        return bad
    assert mismatches(SV) == 0
    # the rounds really exercise the masks: accepted ctrl2 drafts that close thinking inside a round
    n_c2_acc = sum(1 for i, r in enumerate(refs) if c2 in r["emitted"][:-1] and th0[i])
    assert n_c2_acc > 100, n_c2_acc

    class M3:
        def __getattr__(self, a):
            return getattr(SV, a)

        @staticmethod
        def row_thinking(thinking, think_len, drafts):
            th, tl = jnp.asarray(thinking, bool), jnp.asarray(think_len, jnp.int32)
            R = drafts.shape[1] + 1
            return jnp.repeat(th[:, None], R, 1), jnp.repeat(tl[:, None], R, 1)

    class M4:
        def __getattr__(self, a):
            return getattr(SV, a)

        @staticmethod
        def scan_thinking(thinking, think_len, e, n_final):
            return jnp.asarray(thinking, bool), jnp.asarray(think_len, jnp.int32)
    assert mismatches(M3()) > 100
    assert mismatches(M4()) > 100


# ------------------------------------------------------------------------------------------------ §3 table
def test_spec_program_collectives(S, repo_root):
    """Compiled spec_decode[1] / decode[1] collective counts == programs.spec_collective_table (the §3 table at the
    TINY geometry); the table at the real geometry reproduces §3's measured decode row (138 / 2). Reduce-precision
    census (DR#10): spec_decode == spec-enabled decode + the draft round (the verify keeps every target rounding)."""
    from ergo_tpu.runtime import hlo_checks as hc
    from ergo_tpu.runtime.gates import abstract_program_args
    cfg, mesh, progs = S["cfg"], S["mesh"], S["progs"]
    w, st = S["w"], progs.init_state()
    progs_nohook = pg.build_programs(cfg, mesh, S["special"], admit=False)
    lowered = {
        "decode_spec": progs_nohook.decode[1].jitted.lower(w, st, pg.abstract_decode_input(cfg, mesh, 1),
                                                           progs_nohook.decode[1].consts),
        "spec_round": progs_nohook.spec_decode[1].jitted.lower(w, st, pg.abstract_spec_input(cfg, mesh, 1),
                                                               progs_nohook.spec_decode[1].consts),
    }
    cfg0 = H.make_cfg(spec_enabled=False, slack=0)
    p0 = pg.build_programs(cfg0, mesh, S["special"], admit=False)
    w0, st0, _ = abstract_program_args(cfg0, mesh, 32)
    lowered["decode_off"] = p0.decode[1].lower(w0, st0, pg.abstract_decode_input(cfg0, mesh, 1))
    texts = {n: low.compile().as_text() for n, low in lowered.items()}
    table = pg.spec_collective_table(cfg)
    for name, txt in texts.items():
        summ = hc.collective_summary(txt)
        got = Counter(x["kind"] for x in summ)
        assert dict(got) == table[name], (name, dict(got), table[name])
        assert all(x["group_size"] in (None, 32) for x in summ), name
        hc.check_reducer_dtypes([x for x in summ if x["kind"] == "all-reduce"])
    # the table is also the compile-time census of the b = 1 spec programs (fail closed on the pod); b > 1: none
    assert progs_nohook.spec_decode[1].census["collectives"] == table["spec_round"]
    assert progs_nohook.decode[1].census["collectives"] == table["decode_spec"]
    assert "collectives" not in progs_nohook.decode[4].census and "collectives" not in p0.decode[1].census
    assert "collectives" not in pg.program_census(progs_nohook.spec_decode[1].census, ("collectives",))[0]
    sp1 = progs_nohook.spec_decode[1]
    sp1.compile(w, st, pg.abstract_spec_input(cfg, mesh, 1))                 # Program.compile runs the census: passes
    bad = dict(table["spec_round"], **{"all-reduce": table["spec_round"]["all-reduce"] + 1})
    mut = dataclasses.replace(sp1, compiled=None, census=dict(sp1.census, collectives=bad))
    with pytest.raises(Exception, match="all-reduce"):                      # must-FAIL: a count off by one
        mut.compile(w, st, pg.abstract_spec_input(cfg, mesh, 1))
    # the real geometry: decode row as measured on TPU (R1 L3 HLO: 138 / 2); greedy round = 141 / 6 at K = 4 is the
    # FORMULA at the real config [E] (only the TINY programs are compiled here [M]; S3 measures it on the pod)
    from ergo_tpu.config import Config
    from tests.spec.test_spec_config import FIX, real_hf
    real = Config.load(real_hf(repo_root), spec={"enabled": True}, draft_hf_config=FIX / "config.json",
                       local_ring_slack=128)
    t = pg.spec_collective_table(real)
    assert t["decode_off"] == {"all-reduce": 138, "all-gather": 2}
    assert t["decode_spec"] == {"all-reduce": 138, "all-gather": 3}
    assert t["spec_round"] == {"all-reduce": 141, "all-gather": 6}
    # reduce-precision census
    from tests.spec import draft_harness as Hn
    from ergo_tpu.spec.draft import variant_of
    from ergo_tpu.cache import draft_kv as dkvm
    import jax
    sds = jax.ShapeDtypeStruct
    tw = w.target
    lowered["round"] = Hn.round_prog(cfg, mesh, "bf16", variant_of(cfg), K).lower(
        w.draft, tw.embed, tw.lm_head, tw.rope_cos, tw.rope_sin, dkvm.draft_kv_shapes(cfg),
        sds((1,), np.int32), sds((1,), np.int32), sds((1,), np.int32))
    # counted on the UNOPTIMIZED HLO (as traced): the compiled count depends on XLA's CSE / fusion
    rp = {n: hc.count_ops(low.as_text(dialect="hlo"), ("reduce-precision",))["reduce-precision"]
          for n, low in lowered.items()}
    assert rp["decode_off"] > 0
    assert rp["spec_round"] == rp["decode_spec"] + rp["round"], rp


def test_spec_off_config_has_no_spec_program(S):
    cfg0 = H.make_cfg(spec_enabled=False, slack=0)
    p0 = pg.build_programs(cfg0, S["mesh"], S["special"], admit=False)
    assert p0.spec_decode is None
    assert dataclasses.replace(cfg0.spec).enabled is False
