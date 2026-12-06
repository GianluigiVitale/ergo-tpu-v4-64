"""Programs with the stub model (DESIGN §6.2): prefill, on-device decode loop, stop logic, buckets, health, score."""
from __future__ import annotations

import numpy as np
import pytest

from ergo_tpu.config import CTRL
from ergo_tpu.runtime import hlo_checks
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.state import FINISH_CANCELLED, FINISH_LENGTH, FINISH_NONE, FINISH_STOP
from tests.runtime import stub_model as stub
from tests.runtime.conftest import biased_stub, poisoned_stub

R = pg.read_replicated


def prompt(n, off=20):
    return [(off + 7 * i) % 500 + 12 for i in range(n)]


def do_prefill(progs, mesh, w, st, ids, lane, *, max_new=64, temperature=0.0, top_p=1.0, seed=0, chunks=(64,)):
    start = 0
    out = None
    thinking = ids[-1] == CTRL["ctrl1"]
    plan = []
    left = len(ids)
    for cp in chunks:
        nv = min(cp, left)
        plan.append((cp, nv))
        left -= nv
        if left <= 0:
            break
    assert left <= 0
    for k, (cp, nv) in enumerate(plan):
        inp = pg.make_prefill_input(mesh, cp=cp, lane=lane, tokens=ids[start:start + nv], start=start, n_valid=nv,
                                    finalize=k == len(plan) - 1, max_new=max_new, temperature=temperature,
                                    top_p=top_p, seed=seed, thinking_open=thinking)
        st, out = progs.prefill[cp](w, st, inp)
        start += nv
    return st, out


def do_decode(progs, mesh, cfg, w, st, lanes, n_steps=None, cancel=(), b=None):
    b = b or len(lanes)
    d = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=n_steps or cfg.runtime.decode_steps_per_call,
                             cancel=cancel)
    st, o = progs.decode[b](w, st, d)
    return st, {k: R(getattr(o, k)) for k in ("tokens", "counts", "finished", "finish_reason", "health")}


def ref_greedy(host, ids, n):
    toks = list(ids)
    for _ in range(n):
        toks.append(int(np.argmax(stub.np_logits(host, toks))))
    return toks[len(ids):]


def test_prefill_then_decode_matches_numpy_greedy(cfg, mesh, stub_weights, programs):
    w, host = stub_weights
    ids = prompt(40)
    st = programs.init_state()
    st, out = do_prefill(programs, mesh, w, st, ids, lane=2)
    assert bool(R(out.health)) and not bool(R(out.finished))
    first = int(R(out.token))
    st, o = do_decode(programs, mesh, cfg, w, st, [2, 0, 1, 3])
    N = cfg.runtime.decode_steps_per_call
    assert o["counts"].tolist() == [0, 0, N, 0] and bool(o["health"])
    assert [first] + o["tokens"][2].tolist() == ref_greedy(host, ids, N + 1)
    assert (o["tokens"][[0, 1, 3]] == -1).all()
    assert R(st.pos)[2] == 40 + N and R(st.generated)[2] == 1 + N and bool(R(st.live)[2])


def test_chunked_prefill_equals_single_chunk(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights
    ids = prompt(50, off=3)
    a = do_prefill(programs, mesh, w, programs.init_state(), ids, lane=1, chunks=(64,))[1]
    b = do_prefill(programs, mesh, w, programs.init_state(), ids, lane=1, chunks=(32, 32))[1]
    assert int(R(a.token)) == int(R(b.token))


def test_loop_equals_host_stepped_loop_and_partial_steps(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights
    ids = prompt(33, off=9)
    st = do_prefill(programs, mesh, w, programs.init_state(), ids, lane=0)[0]
    st, o = do_decode(programs, mesh, cfg, w, st, [0], n_steps=8)
    full = o["tokens"][0].tolist()
    st2 = do_prefill(programs, mesh, w, programs.init_state(), ids, lane=0)[0]
    stepped = []
    for _ in range(8):
        st2, o1 = do_decode(programs, mesh, cfg, w, st2, [0], n_steps=1)
        assert o1["counts"][0] == 1 and (o1["tokens"][0, 1:] == -1).all()
        stepped.append(int(o1["tokens"][0, 0]))
    assert stepped == full
    st3 = do_prefill(programs, mesh, w, programs.init_state(), ids, lane=0)[0]
    st3, o3 = do_decode(programs, mesh, cfg, w, st3, [0], n_steps=3)
    assert o3["counts"][0] == 3 and o3["tokens"][0, :3].tolist() == full[:3] and (o3["tokens"][0, 3:] == -1).all()


def test_bucket_b1_on_lane3_equals_b4_and_batched_equals_solo(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights
    prompts = {0: prompt(20, 1), 1: prompt(45, 2), 3: prompt(30, 5)}
    solo = {}
    for lane, ids in prompts.items():
        st = do_prefill(programs, mesh, w, programs.init_state(), ids, lane=lane)[0]
        st, o = do_decode(programs, mesh, cfg, w, st, [lane], b=1)
        solo[lane] = o["tokens"][lane].tolist()
    st = programs.init_state()
    for lane, ids in prompts.items():
        st = do_prefill(programs, mesh, w, st, ids, lane=lane)[0]
    st, o = do_decode(programs, mesh, cfg, w, st, [3, 0, 1, 2], b=4)
    for lane in prompts:
        assert o["tokens"][lane].tolist() == solo[lane], lane
    assert o["counts"][2] == 0


def test_stop_token_length_and_cancel(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights
    N = cfg.runtime.decode_steps_per_call
    # max_new: 1 prefill token + 2 decode tokens
    st = do_prefill(programs, mesh, w, programs.init_state(), prompt(10), lane=1, max_new=3)[0]
    st = do_prefill(programs, mesh, w, st, prompt(12, 4), lane=2)[0]
    st, o = do_decode(programs, mesh, cfg, w, st, [1, 2, 0, 3])
    assert o["counts"][1] == 2 and o["finished"][1] and o["finish_reason"][1] == FINISH_LENGTH
    assert o["counts"][2] == N and not o["finished"][2] and o["finish_reason"][2] == FINISH_NONE
    assert not bool(R(st.live)[1]) and bool(R(st.live)[2])
    # cancel lane 2 before the first step
    st, o = do_decode(programs, mesh, cfg, w, st, [2, 0, 1, 3], cancel=[2])
    assert o["counts"][2] == 0 and o["finished"][2] and o["finish_reason"][2] == FINISH_CANCELLED
    assert not R(st.live).any()
    # length at S_max: prompt S_max - 2 -> prefill token + 2 decode tokens (pos reaches S_max)
    S = cfg.runtime.max_seq
    st = do_prefill(programs, mesh, w, programs.init_state(), prompt(S - 2), lane=0, chunks=(64, 64))[0]
    st, o = do_decode(programs, mesh, cfg, w, st, [0], b=1)
    assert o["counts"][0] == 2 and o["finish_reason"][0] == FINISH_LENGTH and R(st.pos)[0] == S


def test_stop_ids_end_the_lane(cfg, mesh, stub_weights):
    w, _ = stub_weights
    for stop_id in (1, 248):
        progs = pg.build_programs(cfg, mesh, None, model=biased_stub({stop_id: 1e4}), kv=stub)
        st, out = do_prefill(progs, mesh, w, progs.init_state(), prompt(10), lane=3)
        assert int(R(out.token)) == stop_id and bool(R(out.finished)) and int(R(out.finish_reason)) == FINISH_STOP
        assert not bool(R(st.live)[3])
    # decode: normal prefill, then a stop id wins in the first decode step
    base = pg.build_programs(cfg, mesh, None, model=stub, kv=stub)
    biased = pg.build_programs(cfg, mesh, None, model=biased_stub({1: 1e4}), kv=stub)
    st = do_prefill(base, mesh, w, base.init_state(), prompt(10), lane=0)[0]
    st, o = do_decode(biased, mesh, cfg, w, st, [0], b=1)
    assert o["counts"][0] == 1 and o["tokens"][0, 0] == 1 and o["finish_reason"][0] == FINISH_STOP


def test_strict_thinking_through_programs(cfg, mesh, stub_weights):
    w, _ = stub_weights
    special = np.zeros(cfg.model.vocab_size, bool)
    special[[1, 2, 3, 7, 8, 10, 11, 248]] = True
    progs = pg.build_programs(cfg, mesh, special, model=biased_stub({248: 1e4, 9: 5e3}), kv=stub)
    ids = prompt(10) + [CTRL["ctrl1"]]
    st, out = do_prefill(progs, mesh, w, progs.init_state(), ids, lane=0)
    tok0 = int(R(out.token))
    assert tok0 not in (248, 9) and not special[tok0]         # thinking, think_len 0: special and ctrl2 masked
    assert bool(R(st.thinking)[0])
    st, o = do_decode(progs, mesh, cfg, w, st, [0], n_steps=2, b=1)
    assert o["tokens"][0, 0] == 9                              # ctrl2 allowed now, closes thinking
    assert o["tokens"][0, 1] == 248 and o["finish_reason"][0] == FINISH_STOP   # specials allowed after closing
    # prompt not ending in ctrl1: no thinking, special id 248 wins immediately
    st, out = do_prefill(progs, mesh, w, progs.init_state(), prompt(10), lane=0)
    assert int(R(out.token)) == 248 and not bool(R(st.thinking)[0])


def test_health_flag_detects_perturbed_replica(cfg, mesh, stub_weights):
    w, _ = stub_weights
    progs = pg.build_programs(cfg, mesh, None, model=stub, kv=stub, perturb_chip=5)
    st, out = do_prefill(progs, mesh, w, progs.init_state(), prompt(10), lane=0)
    assert not bool(R(out.health))
    st, o = do_decode(progs, mesh, cfg, w, st, [0], b=1, n_steps=1)
    assert not bool(o["health"])


# ---- value health (audit 2026-12-03 #3, PB serving-api-engine/015, DONT-REPEAT #16): garbage that is IDENTICAL on
# every chip agrees, so the agreement pmax alone passes it; the finite + magnitude check must fail it.

def _prefill_decode_health(cfg, mesh, w, model, lanes=(0,), b=1):
    progs = pg.build_programs(cfg, mesh, None, model=model, kv=stub)
    st, out = do_prefill(progs, mesh, w, progs.init_state(), prompt(10), lane=0)
    st, o = do_decode(progs, mesh, cfg, w, st, list(lanes), b=b, n_steps=3)
    return bool(R(out.health)), bool(o["health"])


@pytest.mark.parametrize("target,value", [("hidden", np.nan), ("hidden", np.inf), ("hidden", -np.inf),
                                          ("hidden", 1e7), ("logits", np.nan), ("logits", np.inf),
                                          ("logits", -1e7)])
def test_health_fails_on_same_garbage_on_all_chips(cfg, mesh, stub_weights, target, value):
    """Must FAIL: the same NaN / inf / huge-but-finite (> the 1e6 default bound) value on every chip."""
    w, _ = stub_weights
    assert _prefill_decode_health(cfg, mesh, w, poisoned_stub(value, target=target)) == (False, False)


def test_agreement_alone_passes_same_garbage(cfg, mesh, stub_weights, monkeypatch):
    """Control: with the value check stubbed out, the same NaN on all chips is green (the pre-#3 behaviour), so the
    failures above come from the value check, not from a replica disagreement."""
    import jax.numpy as jnp
    w, _ = stub_weights
    monkeypatch.setattr(pg, "_values_ok", lambda *a, **k: jnp.bool_(True))
    assert _prefill_decode_health(cfg, mesh, w, poisoned_stub(np.nan)) == (True, True)


def test_health_bound_from_config_and_dead_lanes_ignored(stub_weights, mesh):
    """The magnitude bound comes from runtime.health_max_abs_*; garbage in a non-live lane's row is ignored."""
    from tests.runtime.conftest import tiny_cfg
    w, _ = stub_weights
    for bad in ({"health_max_abs_hidden": 0.0}, {"health_max_abs_logit": -1.0}):
        with pytest.raises(ValueError):
            tiny_cfg(**bad).validate(device_count=32)
    big = tiny_cfg(health_max_abs_hidden=1e9, health_max_abs_logit=1e9)
    assert _prefill_decode_health(big, mesh, w, poisoned_stub(1e7)) == (True, True)
    small = tiny_cfg(health_max_abs_hidden=0.5)        # stub hidden = tanh(...): |h| < 1, typically > 0.5 somewhere
    assert _prefill_decode_health(small, mesh, w, stub)[1] is False
    base = tiny_cfg()
    # b=2 bucket, lane 1 never prefilled (not live): NaN only in its row -> healthy; in lane 0's row -> not
    assert _prefill_decode_health(base, mesh, w, poisoned_stub(np.nan, row=1), lanes=(0, 1), b=2)[1] is True
    assert _prefill_decode_health(base, mesh, w, poisoned_stub(np.nan, row=0), lanes=(0, 1), b=2)[1] is False


def test_score_and_check_replicas(cfg, mesh, stub_weights, programs):
    w, host = stub_weights
    ids = prompt(30, 11)
    targets = ids[1:] + [5]
    inp, tg = pg.make_prefill_input(mesh, cp=32, lane=0, tokens=ids, start=0, n_valid=len(ids), finalize=True,
                                    max_new=1, temperature=0.0, top_p=1.0, seed=0, thinking_open=False,
                                    targets=targets)
    st, so = programs.score[32](w, programs.init_state(), inp, tg)
    lp = R(so.target_logprob)
    am = R(so.argmax)
    for i in (0, 7, 29):
        ref = stub.np_logits(host, ids[: i + 1]).astype(np.float64)
        ref_lp = ref - (ref.max() + np.log(np.exp(ref - ref.max()).sum()))
        assert abs(lp[i] - ref_lp[targets[i]]) < 1e-3
        assert am[i] == int(np.argmax(ref))
    st, chk = programs.check_replicas(w, st)
    chk = np.asarray(chk)
    assert chk.shape == (cfg.chips,) and (chk == chk[0]).all()


def test_hlo_admission_on_compiled_decode(cfg, mesh, stub_weights, programs):
    w, _ = stub_weights
    st = programs.init_state()
    d = pg.make_decode_input(mesh, cfg, lanes=[0, 1, 2, 3], n_steps=1)
    lowered = programs.decode[4].lower(w, st, d)
    hlo_checks.check_dot_precision(lowered.as_text())
    text = lowered.compile().as_text()
    summ = hlo_checks.collective_summary(text)
    # stub decode: embed psum + health pmax (all-reduce over 32) + sampler all_gather (32)
    hlo_checks.check_collectives(summ, {("all-reduce", 32): 2, ("all-gather", 32): 1})
    with pytest.raises(hlo_checks.HloAdmissionError):
        hlo_checks.check_collectives(summ, {("all-reduce", 32): 1, ("all-gather", 32): 1})
    B, S, H = cfg.runtime.batch_lanes, cfg.runtime.max_seq, cfg.model.hidden_size
    hlo_checks.check_no_weight_copies(text, [("f32", (B, S, H))])     # cache buffer never copied
