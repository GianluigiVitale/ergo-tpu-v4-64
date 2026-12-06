"""l5d diagnosis, hypothesis H1 (lane-reuse stale state): a request B admitted on a lane that an earlier, LONGER
request A used and finished must decode bitwise as B on a fresh lane: tokens AND the raw logits of every step.

Why (notes/serve-smoke-handover.md GO (d), run l5d-20261205-002301): every non-near-tie batched-vs-solo divergence of
the L5 smokes was a conc32 second-wave request (i22, i28, i29, i30), i.e. a request that reused a lane freed by a
first-wave request. A lane keeps everything its previous occupant left: K/V rows of the global layers beyond B's
length, the local ring slots B has not overwritten yet (B shorter than the window), draft-context rows (spec), and the
per-lane scalars (pos, last_token, generated, thinking, ...). Each case below runs A then B on lane k WITHOUT any reset
and compares against a counterfactual where lane k is fresh:
  * program level, plain decode (xla and pallas backends): b1 (the solo path) vs a fresh state, on the same lane and
    on another lane; b4 with two live neighbours, where the counterfactual is the identical history with lane k zeroed
    (every per-lane leaf, = what init_state holds) right before B's prefill, so the neighbours are bitwise the same;
    raw logits from the GATE-ONLY probe programs (build_programs(probe_logits=True)), one step per call.
  * program level, spec path (real TINY draft, K = 4, ring slack 8): spec_decode[1] and spec_decode[4], the
    verify logits of rows 0 / 1 of every round (one round per call), the drafts, spec_stats and tokens.
  * engine level (production programs, pipelined Engine, 6 requests on 4 lanes: the 5th and 6th reuse lanes freed
    by longer prompts, as conc32 on the 16-lane server; plain and spec 2-lane): tokens of every request and the
    written K/V rows of every lane bitwise vs the same run with each reused lane zeroed before its new prefill; spec
    also compares the spec_stats (accepted drafts) of every spec_decode call. Greedy spec output tokens equal the
    target argmax whatever the drafts are, so draft-side leaks are seen through spec_stats here and through the drafts
    themselves in the program-level spec cases.
Non-vacuous: every case asserts that, while B ran, lane k held A's rows beyond B's positions that differ from a fresh
lane. The count is differential (reused vs fresh run), so the padding rows of B's own last prefill chunk (positions
[nB, padded end), written identically in both runs) are not counted; only A's real leftovers are.
"""
from __future__ import annotations

import functools

import jax
import numpy as np
import pytest

from ergo_tpu.runtime import programs as pg

pytestmark = pytest.mark.slow

A_LEN, A_NEW = 100, 12        # A: 112 positions of the 128-token context; fills the 16-slot ring and global rows
# B: 5 (B's whole sequence stays inside the window: stale ring slots), 11, 40 (ONE padded chunk (64, 40) with TINY
# prefill_chunks (32, 64)), 70 (TWO chunks (64, 64) + (32, 6): multi-chunk prefill on a reused lane, the path of the
# ~1031-token production items i22 / i30)
B_CASES = (5, 11, 40, 70)
SPEC_B_CASES = (5, 40, 70)
B_NEW = 9


def _ids(n, off, step=7):
    return [(off + step * i) % 480 + 20 for i in range(n)]


A_IDS = _ids(A_LEN, 3, 11)


# ------------------------------------------------------------------------------------------------ helpers
@functools.lru_cache(maxsize=None)
def _zero_lane_fn(lane: int, shardings):
    def f(st):
        return jax.tree_util.tree_map(lambda x: x.at[:, lane].set(0) if x.ndim == 4 else x.at[lane].set(0), st)
    return jax.jit(f, out_shardings=shardings)


def fresh_lane(state, lane: int):
    """`state` with every per-lane leaf of `lane` (K/V [C, B, ., D], draft K/V, pos, last_token, live, ...) set to
    what a fresh init_state holds (zeros); the other lanes untouched (same arrays' values)."""
    sh = jax.tree_util.tree_map(lambda x: x.sharding, state)
    return _zero_lane_fn(int(lane), sh)(state)


def _np_tree(state):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), state)


def _lane_kv_rows(cfg, state, lane: int, upto: int) -> dict:
    """{leaf name: the rows of `lane` that hold positions [0, upto) and are still readable} as numpy: global layers
    rows [0, upto); local ring / draft ring slots of the last min(upto, W) positions (slot = p mod W)."""
    s = _np_tree(state)
    out = {}
    kv = s.kv
    for name in ("global_k", "global_v"):
        for i, x in enumerate(getattr(kv, name)):
            out[f"{name}{i}"] = x[:, lane, :upto]
    for name in ("local_k", "local_v"):
        for i, x in enumerate(getattr(kv, name)):
            W = x.shape[2]
            slots = [p % W for p in range(max(0, upto - W), upto)]
            out[f"{name}{i}"] = x[:, lane, slots]
    if s.dkv != ():
        for name in ("k", "v"):
            for i, x in enumerate(getattr(s.dkv, name)):
                Sd = x.shape[2]
                slots = [p % Sd for p in range(max(0, upto - Sd), upto)]
                out[f"dkv_{name}{i}"] = x[:, lane, slots]
    return out


def _stale_rows(state, ref, lane: int, b_end: int, a_end: int) -> int:
    """Global K values of `lane` at positions [b_end, a_end) that differ between `state` (B ran on the reused lane)
    and `ref` (B ran on a fresh lane): A's rows that B never overwrote. B's own prefill padding rows are written the
    same in both runs and do not count."""
    s, r = _np_tree(state), _np_tree(ref)
    return int(sum(np.count_nonzero(x[:, lane, b_end:a_end] != y[:, lane, b_end:a_end])
                   for x, y in zip(s.kv.global_k, r.kv.global_k)))


def _stale_ring_slots(state, ref, lane: int, b_end: int) -> int:
    """Local-ring K values of `lane` in slots >= b_end (only meaningful while b_end < W) that differ between the
    reused-lane and the fresh-lane run: A's slots that B's attention must mask."""
    s, r = _np_tree(state), _np_tree(ref)
    return int(sum(np.count_nonzero(x[:, lane, b_end:] != y[:, lane, b_end:])
                   for x, y in zip(s.kv.local_k, r.kv.local_k)))


def _check_chunks(S, nB):
    """The B case exercises what its comment says: nB = 70 is a multi-chunk prefill, nB <= 64 a single chunk."""
    from ergo_tpu.runtime.engine import plan_chunks
    ch = plan_chunks(nB, S["cfg"].runtime.prefill_chunks)
    assert (len(ch) >= 2) == (nB > max(S["cfg"].runtime.prefill_chunks)), (nB, ch)
    return ch


def _bits(a):
    a = np.ascontiguousarray(np.asarray(a, np.float32))
    return a.view(np.uint32)


def _assert_same(tag, got, ref):
    """Tokens equal and every logits row bitwise equal (f32 bit patterns, NaN-safe)."""
    assert got["tokens"] == ref["tokens"], (tag, got["tokens"], ref["tokens"])
    assert len(got["logits"]) == len(ref["logits"]) > 0, tag
    for j, (x, y) in enumerate(zip(got["logits"], ref["logits"])):
        bx, by = _bits(x), _bits(y)
        if not np.array_equal(bx, by):
            d = np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))
            raise AssertionError(f"{tag}: logits row {j} differ (max |d| {d.max()}, {int((bx != by).sum())} values)")
    for key in ("drafts", "stats"):
        if key in ref:
            assert len(got[key]) == len(ref[key]), (tag, key)
            for x, y in zip(got[key], ref[key]):
                assert np.array_equal(x, y), (tag, key, x, y)


# ------------------------------------------------------------------------------------------------ program drivers
def _prefill(S, st, ids, lane, max_new):
    from tests.spec.spec_harness import prefill
    return prefill(S["progs"], S["cfg"], S["mesh"], S["w"], st, ids, lane, max_new=max_new)


def _drive(S, st, lanes, track: dict, *, spec: bool, stop_when=None, max_calls=400):
    """One decode step (spec: one round) per call over the bucket `lanes` with the probe programs until every lane in
    `track` finished (or `stop_when(track)`). track = {lane: rec}; rec = {"tokens", "logits", "fin", ...}: appends the
    step's emitted tokens and the raw logits of the row(s) that produced them."""
    cfg, mesh, w, P = S["cfg"], S["mesh"], S["w"], S["progs"]
    b = len(lanes)
    for _ in range(max_calls):
        if all(r["fin"] for r in track.values()) or (stop_when is not None and stop_when(track)):
            return st
        if spec:
            inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=1)
            st, o, pr = P.spec_decode[b](w, st, inp)
        else:
            inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=1)
            st, o, pr = P.decode[b](w, st, inp)
        assert bool(pg.read_replicated(o.health))
        vl = pg.read_gathered(pr["vl"])                                       # [b, 2, V]
        counts, rows = pg.read_replicated(o.counts), pg.read_replicated(o.tokens)
        fins = pg.read_replicated(o.finished)
        if spec:
            drafts = np.asarray(pg.read_replicated(pr["drafts"]))
            stats = pg.read_replicated(o.spec_stats)
        for slot, lane in enumerate(lanes):
            r = track.get(lane)
            if r is None or r["fin"]:
                continue
            c = int(counts[lane])
            r["tokens"] += [int(t) for t in rows[lane][:c]]
            if c:
                r["logits"].append(np.array(vl[slot, : (2 if spec else 1)]))
                if spec:
                    r["drafts"].append(drafts[slot].copy())
                    r["stats"].append(np.array(stats[lane]))
            r["fin"] = bool(fins[lane])
    raise AssertionError("decode did not finish")


def _rec(first_tok, fin, spec):
    r = {"tokens": [first_tok], "logits": [], "fin": fin}
    if spec:
        r.update(drafts=[], stats=[])
    return r


def _solo(S, st, ids, lane, max_new, spec):
    st, tok, fin, _ = _prefill(S, st, ids, lane, max_new)
    r = {lane: _rec(tok, fin, spec)}
    lanes = [lane]
    st = _drive(S, st, lanes, r, spec=spec)
    return r[lane], st


def _case_b1(S, nB, spec, lane=1, other=3):
    """A then B on `lane` (bucket 1, the solo path; what every sequential baseline request does on lane 0 after a
    longer predecessor) vs B on a fresh state, on the same lane and on another lane."""
    chunks = _check_chunks(S, nB)
    b_ids = _ids(nB, 41, 5)
    st = S["progs"].init_state()
    ra, st = _solo(S, st, A_IDS, lane, A_NEW, spec)
    a_end = A_LEN + len(ra["tokens"]) - 1
    b_dirty, st_d = _solo(S, st, b_ids, lane, B_NEW, spec)
    b_end = nB + len(b_dirty["tokens"]) - 1
    b_fresh, st_f = _solo(S, S["progs"].init_state(), b_ids, lane, B_NEW, spec)
    stale = _stale_rows(st_d, st_f, lane, b_end, a_end)
    b_other, _ = _solo(S, S["progs"].init_state(), b_ids, other, B_NEW, spec)
    print(f"[b1 spec={spec}] A {A_LEN}+{len(ra['tokens'])} on lane {lane}; B {nB}+{len(b_dirty['tokens'])} "
          f"(chunks {chunks}): {b_dirty['tokens']}; A's leftover global K values (differential) {stale}")
    assert stale > 0                    # A's rows beyond B's last position were there while B decoded
    _assert_same(f"b1 spec={spec} nB={nB} reused vs fresh", b_dirty, b_fresh)
    assert len(b_dirty["tokens"]) >= 3, b_dirty["tokens"]
    _assert_same(f"b1 spec={spec} nB={nB} reused vs other lane", b_dirty, b_other)
    rows_d, rows_f = _lane_kv_rows(S["cfg"], st_d, lane, b_end), _lane_kv_rows(S["cfg"], st_f, lane, b_end)
    for k in rows_d:
        assert np.array_equal(rows_d[k], rows_f[k]), k


def _case_b4(S, nB, spec, lane=1):
    """Neighbours C (lane 0) and D (lane 2) live, A on `lane` finishes first, B is admitted on `lane` while C and D
    keep decoding (the conc32 second wave). Counterfactual: the same history with `lane` zeroed before B's prefill."""
    _check_chunks(S, nB)
    c_ids, d_ids, b_ids = _ids(23, 7, 3), _ids(37, 11, 9), _ids(nB, 41, 5)
    lanes = [0, 1, 2, 3]

    def run(zero: bool):
        st = S["progs"].init_state()
        track = {}
        for ln, ids, n in ((0, c_ids, 60), (lane, A_IDS, 4), (2, d_ids, 60)):
            st, tok, fin, _ = _prefill(S, st, ids, ln, n)
            track[ln] = _rec(tok, fin, spec)
        st = _drive(S, st, lanes, track, spec=spec, stop_when=lambda t: t[lane]["fin"])
        a = track.pop(lane)
        a_end = A_LEN + len(a["tokens"]) - 1
        if zero:
            st = fresh_lane(st, lane)
        live_at_admit = [ln for ln in (0, 2) if not track[ln]["fin"]]
        st, tok, fin, _ = _prefill(S, st, b_ids, lane, B_NEW)
        nbr_mark = {ln: len(track[ln]["tokens"]) for ln in track}
        track[lane] = _rec(tok, fin, spec)
        st = _drive(S, st, lanes, track, spec=spec, stop_when=lambda t: t[lane]["fin"])
        b_end = nB + len(track[lane]["tokens"]) - 1
        return track, (nbr_mark, live_at_admit), a_end, st, b_end

    dirty, mark_d, a_end, st_d, b_end = run(False)
    fresh, mark_f, a_end0, st_f, b_end0 = run(True)
    stale = _stale_rows(st_d, st_f, lane, b_end, a_end)
    print(f"[b4 spec={spec}] B {nB}+{len(dirty[lane]['tokens'])} on reused lane {lane}: {dirty[lane]['tokens']}; "
          f"neighbours live at B's admission {mark_d[1]}, their tokens so far {mark_d[0]}; "
          f"A's leftover global K values (differential) {stale}")
    assert stale > 0 and (a_end0, b_end0) == (a_end, b_end)
    assert mark_d == mark_f and mark_d[1] == [0, 2]      # B decodes next to two live neighbours
    assert len(dirty[lane]["tokens"]) >= 3, dirty[lane]["tokens"]
    for ln in (lane, 0, 2):
        _assert_same(f"b4 spec={spec} nB={nB} lane {ln}", dirty[ln], fresh[ln])
    rows_d, rows_f = _lane_kv_rows(S["cfg"], st_d, lane, b_end), _lane_kv_rows(S["cfg"], st_f, lane, b_end)
    for k in rows_d:
        assert np.array_equal(rows_d[k], rows_f[k]), k


# ------------------------------------------------------------------------------------------------ stacks
@functools.lru_cache(maxsize=None)
def _plain_ckpt(tmpdir: str):
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.spec.spec_harness import target_dict
    return make_checkpoint(tmpdir, target_dict(), seed=0, profile="stable")


def _plain_stack(tmpdir, backend, probe=True):
    from ergo_tpu.config import Config
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh
    from tests.spec.spec_harness import special_mask, target_dict
    ckpt = _plain_ckpt(tmpdir)
    cfg = Config.load(target_dict(), **dict(TINY_RUNTIME, kernels=kernels(backend)))   # spec off, slack 0 (prod)
    cfg.validate(device_count=32)
    mesh = fake_mesh(cfg)
    w = load_weights(cfg, mesh, LocalFileSource(ckpt))
    special = special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, probe_logits=probe)
    return dict(cfg=cfg, mesh=mesh, w=w, progs=progs, special=special)


def _spec_stack(tmp_path_factory, probe=True):
    from tests.model.helpers import make_mesh
    from tests.spec import spec_harness as H
    cfg = H.make_cfg(spec_extra={"lane_buckets": (1, 2), "max_lanes": 2})
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("lr_spec_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("lr_spec_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, probe_logits=probe)
    return dict(cfg=cfg, mesh=mesh, w=w, progs=progs, special=special)


@pytest.fixture(scope="module", params=["xla", "pallas"])
def plain(request, tmp_path_factory):
    return _plain_stack(str(tmp_path_factory.mktemp("lr_ckpt")), request.param)


@pytest.fixture(scope="module")
def spec(tmp_path_factory):
    return _spec_stack(tmp_path_factory)


# ------------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("nB", B_CASES)
def test_plain_b1_reused_lane_bitwise(plain, nB):
    _case_b1(plain, nB, spec=False)


@pytest.mark.parametrize("nB", B_CASES)
def test_plain_b4_reused_lane_bitwise(plain, nB):
    _case_b4(plain, nB, spec=False)


def test_plain_stale_ring_slots_present(plain):
    """Non-vacuity of the nB = 5 case for the LOCAL layers: B's whole sequence (5 + 9 = 14 positions) stays below the
    16-slot window, so ring slots 14 and 15 still hold A's K while B decodes (masked by position, never read)."""
    S = plain
    b_ids = _ids(5, 41, 5)
    st = S["progs"].init_state()
    _, st = _solo(S, st, A_IDS, 1, A_NEW, False)
    rb, st = _solo(S, st, b_ids, 1, B_NEW, False)
    _, st_f = _solo(S, S["progs"].init_state(), b_ids, 1, B_NEW, False)
    b_end = 5 + len(rb["tokens"]) - 1
    assert b_end < S["cfg"].model.local_attention_window
    assert _stale_ring_slots(st, st_f, 1, b_end) > 0


def test_mutant_unmasked_global_rows_fails(tmp_path_factory, monkeypatch):
    """Must-FAIL control: decode global attention that ignores the lane's length (reads every row of the lane, so
    A's stale rows) makes the reused-lane B differ from the fresh-lane B: the comparison above can see a leak."""
    import jax.numpy as jnp
    from ergo_tpu.kernels.attention import xla as X
    orig = X._decode_global_rows

    def leaky(q, kk, vv, lengths, *, scale):
        return orig(q, kk, vv, jnp.full_like(lengths, kk.shape[1]), scale=scale)

    monkeypatch.setattr(X, "_decode_global_rows", leaky)
    S = _plain_stack(str(tmp_path_factory.mktemp("lr_ckpt_mut")), "xla")
    with pytest.raises(AssertionError, match="reused vs fresh"):
        _case_b1(S, 11, spec=False)


@pytest.mark.parametrize("nB", SPEC_B_CASES)
def test_spec_b1_reused_lane_bitwise(spec, nB):
    _case_b1(spec, nB, spec=True)


@pytest.mark.parametrize("nB", SPEC_B_CASES)
def test_spec_b4_reused_lane_bitwise(spec, nB):
    _case_b4(spec, nB, spec=True)


# ------------------------------------------------------------------------------------------------ engine level
def _engine_run(S, reqs, zero_reused: bool, sequential: bool = False):
    """Production programs, pipelined Engine driven by step() on this thread (all requests queued before the first
    step: deterministic schedule). zero_reused: a lane that already served a request is zeroed (fresh_lane) right
    before the first prefill chunk of its next request is dispatched. sequential: each request is submitted only after
    the previous one finished (the solo baseline of serve_smoke: every request on lane 0). -> (tokens per request, admissions
    [(request index, lane)], executor state at the end, decode ops, spec_stats of every spec_decode call)."""
    from ergo_tpu.runtime.engine import Engine
    from ergo_tpu.runtime.engine_api import GenerationRequest
    eng = Engine(S["cfg"], S["progs"], S["w"], None, mesh=S["mesh"], pipelined=True)
    used, admits, ops, stats = set(), [], [], []
    run0 = eng.executor.run
    by_ids = {tuple(p): i for i, (p, _) in enumerate(reqs)}

    def spy(cmd):
        if cmd["op"] == "prefill" and int(cmd["input"]["start"]) == 0:
            lane = int(cmd["input"]["lane"])
            i = next(j for p, j in by_ids.items() if list(p[: len(cmd["input"]["tokens"])]) ==
                     list(cmd["input"]["tokens"]))
            admits.append((i, lane))
            if zero_reused and lane in used:
                eng.executor.state = fresh_lane(eng.executor.state, lane)
            used.add(lane)
        elif cmd["op"] != "prefill":
            ops.append((cmd["op"], cmd["b"], len(cmd["lanes"])))
        out = run0(cmd)
        if cmd["op"] == "spec_decode":
            stats.append(np.array(pg.read_replicated(out.spec_stats)))
        return out

    eng.executor.run = spy
    def pump(hs):
        for _ in range(2000):
            if all(h.done.is_set() for h in hs):
                break
            if not eng.step():
                eng._drain()
        assert all(h.done.is_set() for h in hs)

    def sub(i, p, n):
        return eng.submit(GenerationRequest(f"r{i}", tuple(p), n, temperature=0.0))

    if sequential:
        hs = []
        for i, (p, n) in enumerate(reqs):
            hs.append(sub(i, p, n))
            pump(hs)
    else:
        hs = [sub(i, p, n) for i, (p, n) in enumerate(reqs)]
        pump(hs)
    toks = []
    for h in hs:
        t = []
        while not h._q.empty():
            ev = h._q.get()
            assert ev.error is None, ev.error
            t += list(ev.token_ids)
        toks.append(t)
    return toks, admits, eng.executor.state, ops, stats


def _engine_case(S):
    # lanes 0..3 get r0..r3; r1 (100-token prompt, 3 new) frees lane 1 first, r3 (70 tokens, 6 new) next; r4 (11
    # tokens) and r5 (5 tokens) are queued and reuse those lanes while r0 and r2 keep decoding
    reqs = [(_ids(23, 7, 3), 40), (A_IDS, 3), (_ids(37, 11, 9), 40), (_ids(70, 5, 13), 6),
            (_ids(11, 41, 5), 12), (_ids(5, 17, 7), 12)]
    t_d, adm_d, st_d, ops_d, sp_d = _engine_run(S, reqs, zero_reused=False)
    t_f, adm_f, st_f, ops_f, sp_f = _engine_run(S, reqs, zero_reused=True)
    print(f"admissions (request, lane) {adm_d}; tokens {[len(t) for t in t_d]}; ops {sorted(set(ops_d))}")
    lane_of = dict(adm_d)
    for k, (i, lane) in enumerate(adm_d):
        if i in (4, 5):             # both queued requests reuse a lane whose previous occupant had a LONGER prompt
            prev = [j for j, ln in adm_d[:k] if ln == lane]
            assert prev and len(reqs[prev[-1]][0]) > len(reqs[i][0]), adm_d
    assert adm_d == adm_f and ops_d == ops_f
    assert t_d == t_f, (t_d, t_f)
    assert len(sp_d) == len(sp_f) and all(np.array_equal(x, y) for x, y in zip(sp_d, sp_f)), "spec_stats differ"
    pos = np.asarray(st_d.pos)
    for i, lane in adm_d:
        if i < 4 and lane in (lane_of[4], lane_of[5]):
            continue                                                    # rows overwritten by r4 / r5
        n = len(reqs[i][0]) + len(t_d[i]) - 1
        rd, rf = _lane_kv_rows(S["cfg"], st_d, lane, n), _lane_kv_rows(S["cfg"], st_f, lane, n)
        for k in rd:
            assert np.array_equal(rd[k], rf[k]), (i, lane, k)
    assert (pos == np.asarray(st_f.pos)).all()
    return ops_d, sp_d


@pytest.fixture(scope="module")
def plain_prod(tmp_path_factory):
    return _plain_stack(str(tmp_path_factory.mktemp("lr_ckpt_prod")), "xla", probe=False)


def test_engine_reused_lanes_bitwise_plain(plain_prod):
    ops, _ = _engine_case(plain_prod)
    assert any(b == 4 for _, b, _ in ops)


def test_engine_reused_lanes_bitwise_spec(tmp_path_factory):
    S = _spec_stack(tmp_path_factory, probe=False)
    ops, sp = _engine_case(S)
    assert any(op == "spec_decode" for op, _, _ in ops) and any(op == "decode" for op, _, _ in ops), ops
    # few spec calls here (spec only while <= 2 lanes are live): draft-side coverage is the sequential case below


def test_engine_sequential_solo_spec_reused_lane(tmp_path_factory):
    """The solo baseline path (serve_smoke solo: requests one after another, all on lane 0, spec b1 as in l5b): A
    (100 tokens) then B (5) then C (70, two prefill chunks) on lane 0 vs the same run with lane 0 zeroed before B and
    before C. Tokens, every spec_decode call's spec_stats (accepted drafts: a draft-side leak changes them even when
    the greedy tokens cannot change) and C's K/V rows are bitwise equal."""
    S = _spec_stack(tmp_path_factory, probe=False)
    reqs = [(A_IDS, A_NEW), (_ids(5, 17, 7), 16), (_ids(70, 5, 13), 10)]
    t_d, adm_d, st_d, ops_d, sp_d = _engine_run(S, reqs, zero_reused=False, sequential=True)
    t_f, adm_f, st_f, ops_f, sp_f = _engine_run(S, reqs, zero_reused=True, sequential=True)
    acc = [int((np.arange(x.shape[-1]) * x).sum()) for x in sp_d]
    print(f"admissions {adm_d}; tokens {t_d}; ops {sorted(set(ops_d))}; spec calls {len(sp_d)}, accepted {acc}")
    assert adm_d == adm_f == [(0, 0), (1, 0), (2, 0)], adm_d
    assert ops_d == ops_f
    assert t_d == t_f, (t_d, t_f)
    assert sum(1 for op, _, _ in ops_d if op == "spec_decode") >= 3 and sum(acc) > 0, (ops_d, acc)   # non-vacuous
    assert len(sp_d) == len(sp_f) and all(np.array_equal(x, y) for x, y in zip(sp_d, sp_f)), "spec_stats differ"
    n = len(reqs[2][0]) + len(t_d[2]) - 1
    rd, rf = _lane_kv_rows(S["cfg"], st_d, 0, n), _lane_kv_rows(S["cfg"], st_f, 0, n)
    for k in rd:
        assert np.array_equal(rd[k], rf[k]), k
