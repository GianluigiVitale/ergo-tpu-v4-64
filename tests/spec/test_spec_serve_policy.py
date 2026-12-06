"""Track serve-policy (1) with spec ON (TINY target + TINY draft, real spec programs on 32 fake CPU devices): the
queue-aware short calls (runtime.call_len_table n_rounds) and random per-call round counts give tokens bitwise
identical to the fixed spec.rounds_per_call calls, for greedy and sampled lanes (spec.sampling: S4 block
verification; the round keys fold the position), one lane and four lanes (spec lane bucket 4). The flight recorder
logs spec calls with K and n_rounds. That holds for one K and break_even=(); with k_by_ctx + break_even (the served
spec_kctx shape) the split guard keeps spec calls and back-off decode calls full length (last test)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ergo_tpu.runtime import observe
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    cfg = H.make_cfg(spec_extra={"sampling": True, "lane_buckets": (1, 4), "max_lanes": 4})
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("sp_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("sp_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    return dict(cfg=cfg, mesh=mesh, w=w, progs=progs)


class RandomRounds(Engine):
    def __init__(self, *a, split_seed=0, **kw):
        super().__init__(*a, **kw)
        self._rng = np.random.default_rng(split_seed)

    def _call_len(self, use_spec, n_live):
        full, _ = super()._call_len(use_spec, n_live)
        return int(self._rng.integers(1, full + 1)), "random"


def _ids(n, off):
    return H.prompt(n, off=off, step=(off % 11) + 3)


CASES = {
    "b1_greedy": [(_ids(23, 20), 60, 0.0, 1.0, None)],
    "b1_sampled": [(_ids(17, 31), 60, 0.9, 0.95, 4)],
    "b4_mixed": [(_ids(23, 20), 50, 0.0, 1.0, None), (_ids(30, 7), 44, 0.8, 0.9, 9),
                 (_ids(12, 13), 57, 1.0, 1.0, 2), (_ids(19, 40), 35, 0.0, 1.0, None)],
}


def _run(eng, reqs):
    hs = [eng.submit(GenerationRequest(f"r{i}", tuple(p), n, temperature=t, top_p=tp, seed=s))
          for i, (p, n, t, tp, s) in enumerate(reqs)]
    for _ in range(3000):
        if all(h.done.is_set() for h in hs):
            break
        if not eng.step():
            eng._drain()
    eng._drain()
    out = []
    for h in hs:
        toks, last = [], None
        while not h._q.empty():
            ev = h._q.get()
            toks.extend(ev.token_ids)
            last = ev
        assert last is not None and last.finished and last.error is None, last
        out.append((toks, last.finish_reason))
    return out


@pytest.mark.parametrize("case", sorted(CASES))
def test_spec_tokens_identical_across_round_splits(S, case):
    cfg, reqs = S["cfg"], CASES[case]

    def mk(cls=Engine, ecfg=None, **kw):
        return cls(ecfg or cfg, S["progs"], S["w"], None, mesh=S["mesh"], pipelined=True,
                   metrics=observe.Metrics(), **kw)
    ref_eng = mk()
    ref = _run(ref_eng, reqs)
    assert {op for op, _ in ref_eng.op_log} == {"spec_decode"}
    assert {n for _, n, _ in ref_eng.call_len_log} == {cfg.spec.rounds_per_call}
    assert max(len(t) for t, _ in ref) > 2 * cfg.spec.rounds_per_call and ref_eng.calls["spec_decode"] >= 2
    short_cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(
        cfg.runtime, call_len_table=(("queued", 1, 1), ("free_lane", 3, 2))))
    short_cfg.validate(device_count=32)
    short = mk(ecfg=short_cfg)
    got = _run(short, reqs)
    assert got == ref
    assert ("spec_decode", 2, "free_lane") in set(short.call_len_log)
    assert short.calls["spec_decode"] >= ref_eng.calls["spec_decode"]
    rnd = mk(RandomRounds, split_seed=3)
    assert _run(rnd, reqs) == ref
    assert len({n for _, n, _ in rnd.call_len_log}) > 1
    rec = list(rnd.flight)
    assert rec and all(r["op"] == "spec_decode" and r["k"] == cfg.spec.k and r["n_steps"] is None
                       and 0 <= r["rounds"] <= r["n_rounds"] <= cfg.spec.rounds_per_call for r in rec)


# ------------------------------------------------------------- review fix: K by context + auto-off (split guard)
KCTX_TABLE = ((50, 7), (64, 5), (88, 4), (128, 2))     # launch K = H.K = 4; a 41-token prompt crosses every edge
KCTX_BREAK_EVEN = ((128, 1.5),)                         # TINY acceptance is low: the auto-off fires (back-off)


@pytest.fixture(scope="module")
def SK(tmp_path_factory):
    """The served spec shape (configs/spec_kctx.json: several K by context + a break_even table) on TINY."""
    cfg = H.make_cfg(spec_extra={"sampling": True, "k_by_ctx": KCTX_TABLE, "break_even": KCTX_BREAK_EVEN})
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("spk_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("spk_d")))
    w = H.weights(cfg, mesh, st, ds)
    progs = pg.build_programs(cfg, mesh, H.special_mask(cfg), admit=False)
    return dict(cfg=cfg, mesh=mesh, w=w, progs=progs)


class RandomUnguarded(Engine):
    """Random lengths except where the split guard asks for the full call."""

    def __init__(self, *a, split_seed=0, **kw):
        super().__init__(*a, **kw)
        self._rng = np.random.default_rng(split_seed)

    def _call_len(self, use_spec, n_live):
        full, why = super()._call_len(use_spec, n_live)
        if why == "spec_guard":
            return full, why
        return int(self._rng.integers(1, full + 1)), "random"


KCTX_CASES = {"greedy": [(H.prompt(41, off=20, step=9), 80, 0.0, 1.0, None)],
              "sampled": [(H.prompt(41, off=20, step=9), 80, 0.9, 0.95, 4)]}


@pytest.mark.parametrize("case", sorted(KCTX_CASES))
def test_spec_k_by_ctx_and_auto_off_tokens_identical_across_splits(SK, case):
    """Review fix (serve-policy, finding 1): with k_by_ctx and break_even, K is picked once per call from the call's
    ctx bound (it includes the pending call's n_rounds x (K+1)) and the EMA / back-off acts per call, so short calls
    moved the K switch and the back-off span (sampled tokens diverged). The split guard keeps every spec call, and
    every decode call with a lane in back-off, at full length: tokens are bitwise equal again, and a plain decode
    call with no lane in back-off may still be short."""
    cfg, reqs = SK["cfg"], KCTX_CASES[case]

    def mk(cls=Engine, ecfg=None, **kw):
        return cls(ecfg or cfg, SK["progs"], SK["w"], None, mesh=SK["mesh"], pipelined=True,
                   metrics=observe.Metrics(), **kw)
    ref_eng = mk()
    ref = _run(ref_eng, reqs)
    assert len({k for _, k in ref_eng.spec_k_log}) > 1                  # the K switch is exercised
    assert "decode" in {op for op, _ in ref_eng.op_log}                 # the auto-off back-off is exercised
    short_cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime,
                                                                     call_len_table=(("free_lane", 4, 2),)))
    short_cfg.validate(device_count=32)
    short = mk(ecfg=short_cfg)
    assert _run(short, reqs) == ref
    assert list(short.spec_k_log) == list(ref_eng.spec_k_log)
    assert {(op, why) for op, _, why in short.call_len_log} == {("spec_decode", "spec_guard"),
                                                                ("decode", "spec_guard")}
    # no lane in back-off -> an ordinary decode call is still short; a spec call never is
    assert short._call_len(False, 1) == (4, "free_lane")
    assert short._call_len(True, 1) == (cfg.spec.rounds_per_call, "spec_guard")
    rnd = mk(RandomUnguarded, ecfg=short_cfg, split_seed=5)
    assert _run(rnd, reqs) == ref
