"""SPEC-DECODE §2 / §3 D at the PROGRAM level: the draft context cache written by the production programs (prefill
chunks, spec-enabled decode[1], spec_decode[1] commit) == the fp32 reference context of teacher-forced taps.

One request on lane 2 (fresh state): prompt in 2 prefill chunks, one decode[1] call (8 steps), then spec_decode[1]
calls under a partial-oracle draft table (about 40% of the table wrong: mixed tau, rejected verify rows written past
pos). Afterwards, for every committed position p < pos, every draft layer and every chip, the cache slot p mod S_d of
lane 2 is compared with draft_ref.context_from_taps on the taps of the whole committed sequence (one teacher-forced
prefill-path chunk with the spec taps), per region (prefill rows / decode rows / spec rows). Production writes bf16
from decode-path taps, so the bar is a relative tolerance; the other lanes stay zero.

Must-FAIL mutant (S2 review): every context write shifted one position (prefill `start + 1`, decode and spec
`pos + 1`), as on a scratch copy all 24 spec tests still passed: here EVERY region must fail.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.runtime import programs as pg
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H
from tests.spec.draft_harness import rel

LANE = 2
N_PROMPT = 45                 # chunks 32 + 13 (plan_chunks over (32, 64))
TOL = 3e-2                    # bf16 cache from decode-path taps vs f32 ref on prefill-path taps: measured <= 0.013


@pytest.fixture(scope="module")
def C(tmp_path_factory):
    from ergo_tpu.spec import draft_ref as R
    cfg = H.make_cfg()
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("ctx_t")))
    ddir = str(tmp_path_factory.mktemp("ctx_d"))
    ds = H.draft_state(ddir)
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    rcfg, p = R.load_draft(ddir)
    return dict(cfg=cfg, mesh=mesh, w=w, special=special, rcfg=rcfg, p=p)


def _run(C, progs):
    """prefill + 1 decode[1] call + 2 spec_decode[1] calls (4 rounds each) -> (state, sequence, region bounds)."""
    cfg, mesh, w = C["cfg"], C["mesh"], C["w"]
    ids = H.prompt(N_PROMPT, off=33, step=9)
    st = progs.init_state()
    st, tok, fin, _ = H.prefill(progs, cfg, mesh, w, st, ids, LANE, max_new=100)
    assert not fin
    toks = [tok]
    inp = pg.make_decode_input(mesh, cfg, lanes=[LANE], n_steps=8)
    st, o = progs.decode[1](w, st, inp)
    c = int(pg.read_replicated(o.counts)[LANE])
    assert c == 8
    toks += [int(t) for t in pg.read_replicated(o.tokens)[LANE][:c]]
    n_dec_end = N_PROMPT + 8
    # partial oracle: the table is the decode continuation of this lane with ~40% of the entries wrong
    ref, _ = H.run_request(progs, cfg, mesh, w, ids, max_new=100, spec=False, lane=0)
    tab = H.oracle_table(cfg, {LANE: ids + ref.tokens})
    rng = np.random.default_rng(5)
    wrong = rng.random(tab.shape[1]) < 0.4
    tab[LANE, wrong] = (tab[LANE, wrong] + 1) % cfg.model.vocab_size
    arg = H.hook_arg(cfg, mesh, 1, tab)
    taus = np.zeros((H.K + 1,), np.int64)
    for _ in range(2):
        inp = pg.make_spec_decode_input(mesh, cfg, lanes=[LANE], n_rounds=4)
        st, o = progs.spec_decode[1](w, st, inp, arg)
        c = int(pg.read_replicated(o.counts)[LANE])
        toks += [int(t) for t in pg.read_replicated(o.tokens)[LANE][:c]]
        taus += pg.read_replicated(o.spec_stats)[LANE]
    pos = int(pg.read_replicated(st.pos)[LANE])
    assert pos == N_PROMPT + len(toks) - 1                # the last emitted token is not run through the target yet
    assert taus[0] > 0 and taus[1:].sum() > 0, taus       # mixed acceptance: rejected rows were written past pos
    return st, ids + toks, (0, N_PROMPT, n_dec_end, pos)


def _ref_context(C, seq, n):
    """Teacher-forced taps of seq[:n] (one prefill-path chunk, spec taps) -> fp32 reference context K, V."""
    from ergo_tpu.cache import kv as kvc
    from ergo_tpu.config import CHIP
    from ergo_tpu.model import forward as fwd
    from ergo_tpu.model.weights import weight_specs
    from ergo_tpu.spec import draft_ref as R
    cfg, mesh = C["cfg"], C["mesh"]
    cp = 128

    def body(w, kv, ids, n_valid):
        h = fwd.embed_prefill(cfg, w, ids)
        _, _, aux = fwd.decoder_layers_prefill(cfg, w, kv, h, jnp.int32(0), jnp.int32(0), n_valid,
                                               tap_layers=cfg.spec.target_layer_ids)
        return jax.lax.all_gather(aux, CHIP, axis=0, tiled=True)
    prog = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(weight_specs(cfg), kvc.kv_specs(cfg), P(), P()),
                                 out_specs=P(), check_vma=False))
    ids = np.zeros((cp,), np.int32)
    ids[:n] = seq[:n]
    taps = np.asarray(prog(C["w"].target, kvc.init_kv(cfg, mesh), jnp.asarray(ids), jnp.int32(n)))[:n]
    return R.context_from_taps(C["p"], C["rcfg"], taps.astype(np.float32), np.arange(n))


def _region_errors(C, st, seq, bounds):
    """-> max rel error per region (prefill, decode, spec) over draft layers x chips x K/V; asserts other lanes 0."""
    cfg = C["cfg"]
    pos = bounds[-1]
    K, V = _ref_context(C, seq, pos)
    S_d = cfg.draft_cache_len
    assert pos <= S_d                                     # contiguous: no slot of the checked range was reused
    errs = [0.0, 0.0, 0.0]
    for i in range(C["rcfg"].num_hidden_layers):
        gk, gv = np.asarray(st.dkv.k[i]), np.asarray(st.dkv.v[i])
        for c in range(cfg.chips):
            kvh = cfg.draft_kv_head_of_chip(c)
            for r in range(3):
                a, b = bounds[r], bounds[r + 1]
                sl = np.arange(a, b) % S_d
                errs[r] = max(errs[r], rel(gk[c, LANE][sl], K[i, a:b, kvh]), rel(gv[c, LANE][sl], V[i, a:b, kvh]))
            others = [x for x in range(cfg.runtime.batch_lanes) if x != LANE]
            assert not np.any(gk[c, others]) and not np.any(gv[c, others])
    return errs


def test_program_draft_context_matches_reference(C):
    progs = pg.build_programs(C["cfg"], C["mesh"], C["special"], spec_draft_hook=H.table_hook, admit=False)
    st, seq, bounds = _run(C, progs)
    errs = _region_errors(C, st, seq, bounds)
    assert all(e <= TOL for e in errs), errs


def test_mutant_context_writes_shifted_fail(C, monkeypatch):
    from ergo_tpu.spec import draft as SD
    up_p, up_d = SD.context_update_prefill, SD.context_update_decode

    def pre_shift(cfg, dw, rope, dkv, taps, lane, start, n_valid, **kw):
        return up_p(cfg, dw, rope, dkv, taps, lane, start + 1, n_valid, **kw)

    def dec_shift(cfg, dw, rope, dkv, taps, lanes, positions, valid, **kw):
        return up_d(cfg, dw, rope, dkv, taps, lanes, jnp.asarray(positions) + 1, valid, **kw)

    monkeypatch.setattr(SD, "context_update_prefill", pre_shift)
    monkeypatch.setattr(SD, "context_update_decode", dec_shift)
    progs = pg.build_programs(C["cfg"], C["mesh"], C["special"], spec_draft_hook=H.table_hook, admit=False)
    st, seq, bounds = _run(C, progs)
    errs = _region_errors(C, st, seq, bounds)
    assert all(e > 10 * TOL for e in errs), errs          # every region fails (measured ~1.8-2.0)
