"""Incident chat-s-20261206: an idle engine must never fail closed on the dispatch watchdog.

_process_decode clears _busy_since and then (spec.sampling only) reads residual_fallback through _read, which re-arms
it; nothing clears it again, so an idle engine fails closed dispatch_deadline_s after the last spec call.
Real TINY programs, pipelined engine thread (as in serve), small deadline, idle > deadline after the request."""
from __future__ import annotations

import dataclasses
import time

import pytest

from ergo_tpu.runtime import observe
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

B = 4
DEADLINE = 3.0
IDLE = 7.0


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    cfg = H.make_cfg(spec_extra={"sampling": True, "lane_buckets": (1, B), "max_lanes": B}, batch_lanes=B,
                     decode_lane_buckets=(1, B), sample_candidates_per_chip=4)
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("wd_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("wd_d")))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = {True: pg.build_programs(cfg, mesh, special, admit=False)}
    cfg_g = dataclasses.replace(cfg, spec=dataclasses.replace(cfg.spec, sampling=False))
    progs[False] = pg.build_programs(cfg_g, mesh, special, admit=False)
    return dict(cfg={True: cfg, False: cfg_g}, mesh=mesh, w=w, progs=progs)


def _run(S, sampling, T, deadline):
    cfg, progs = S["cfg"][sampling], S["progs"][sampling]
    eng = Engine(cfg, progs, S["w"], None, mesh=S["mesh"], metrics=observe.Metrics(),
                 dispatch_deadline_s=deadline, peer_check_s=0.1).start()
    try:
        h = eng.submit(GenerationRequest("r", tuple(H.prompt(12, off=20)), 40, temperature=T, top_p=0.99, seed=7))
        t0 = time.monotonic()
        while not h.done.is_set() and time.monotonic() - t0 < 300:
            time.sleep(0.05)
        assert h.done.is_set(), "request did not finish"
        evs = list(h.events())
        fin = evs[-1].finish_reason
        if deadline is None:
            return fin, dict(eng.calls), None, None
        time.sleep(IDLE)                       # idle: nothing queued, nothing in flight
        return fin, dict(eng.calls), eng._busy_since is not None, eng._failed
    finally:
        eng.stop(shutdown_followers=False)


@pytest.mark.parametrize("sampling,T", [(True, 1.0), (True, 0.0), (False, 0.0), (False, 1.0)],
                         ids=["specsampling_T1", "specsampling_T0", "greedyspec_T0", "plaindecode_T1"])
def test_idle_engine_never_fires_the_dispatch_watchdog(S, sampling, T):
    _run(S, sampling, T, None)             # warm the jit caches (a live compile may exceed the small deadline)
    fin, calls, armed, failed = _run(S, sampling, T, DEADLINE)
    print(f"sampling={sampling} T={T}: finish={fin} calls={calls} busy_since_armed_while_idle={armed} failed={failed!r}")
    assert fin in ("stop", "length"), fin
    if (sampling, T) == (False, 1.0):
        assert calls.get("decode", 0) > 0 and calls.get("spec_decode", 0) == 0, calls
    else:
        assert calls.get("spec_decode", 0) > 0, calls
    assert failed is None, failed
    assert not armed
