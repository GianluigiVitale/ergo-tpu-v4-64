"""Track CP (prefill chunk buckets) on the REAL TINY model (well-conditioned "stable" target + TINY DSpark draft, 32
fake CPU devices). TINY analog of production: window W 64 and chunk sizes 32 < W < 96 (production 256 < 512 < 1024);
arms A (96,) = today's one bucket, B (96, 32), C (96, 32, 64), D (96, 32) with a split-favouring cost (tail splits
32 + 32). Prompt lengths cover a tail <= 32, 33..64, 65..96 and bulk + tail (> 96).
Production-ratio arms A8 (128,) / F8 (128, 32) / E8 (128, 32, 64) at max_seq 256 with the pm0 cost (per-row x 8) add
split tails AFTER a bulk chunk with the local / draft rings wrapped (F8 128+32+32 ~ [1024,256]'s 1024+256+256, E8
128+64+32 ~ [1024,256,512]'s 1024+512+256): prefill logits and spec target KV / draft context vs one bucket.

- prefill logits of every arm's chunk plan vs arm A within the chunked-prefill tolerance (tests/model/test_forward
  TOL; top-1 equal except at a near tie of the one-chunk teacher);
- engine greedy tokens of B / C / D == A up to a teacher-forced near tie (spec_harness.check_greedy, BAD = 0), the
  dispatched chunk sizes == the planner's;
- LC3 interleaved engine with mixed buckets (concurrent, pipelined) == solo up to a near tie;
- spec path: after a mixed-bucket prefill the DSpark draft context cache and the target KV == the one-bucket prefill
  (relative tolerance of test_spec_draft_context), and spec_decode greedy tokens pass check_greedy vs arm A.
"""
from __future__ import annotations

import jax
import numpy as np
import pytest

from ergo_tpu.runtime import observe
from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime.engine import Engine, plan_prompt_chunks
from ergo_tpu.runtime.engine_api import GenerationRequest
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

W = 64
ARMS = {"A": dict(prefill_chunks=(96,)), "B": dict(prefill_chunks=(96, 32)),
        "C": dict(prefill_chunks=(96, 32, 64)), "D": dict(prefill_chunks=(96, 32), prefill_chunk_cost_ms=(1.0, 1.0))}
LENS = (11, 30, 40, 60, 80, 100, 110)
N_NEW = 8
TOL = 0.3                     # tests/model/test_forward.py TOL[True] (MXFP8 on): median per-row max |dlogit|
CTX_TOL = 3e-2                # tests/spec/test_spec_draft_context.py TOL (bf16 caches)


def target_w64():
    return dict(H.target_dict(), local_attention_window=W)


def make_cfg(arm: str, *, spec: bool, **rt):
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    from tests.spec.conftest import spec_config
    kern = dict(TINY_RUNTIME["kernels"])
    kern.update(H.KERNELS)
    run = dict(ARMS[arm] if arm in ARMS else ARMS8[arm], **rt)
    if spec:
        cfg = spec_config(target=target_w64(), spec={"k": H.K}, kernels=kern, local_ring_slack=H.SLACK, **run)
    else:
        r = dict(TINY_RUNTIME)
        r.update(run)
        r["kernels"] = kern
        r["local_ring_slack"] = H.SLACK
        cfg = Config.load(target_w64(), **r)
    cfg.validate(device_count=32)
    return cfg


def ids_of(n):
    return H.prompt(n, off=17 + n % 13, step=(n % 7) + 3)


@pytest.fixture(scope="module")
def M(tmp_path_factory):
    st = H.target_state(str(tmp_path_factory.mktemp("cp_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("cp_d")))
    cfg = make_cfg("A", spec=False)
    mesh = make_mesh(cfg)
    w = H.weights(cfg, mesh, st)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)     # prefill[Cp] is built per size on first use
    scfg = make_cfg("A", spec=True)
    sw = H.weights(scfg, mesh, st, ds)
    sprogs = pg.build_programs(scfg, mesh, special, admit=False)
    return dict(cfg=cfg, mesh=mesh, w=w, special=special, progs=progs, scfg=scfg, sw=sw, sprogs=sprogs, ref={})


def test_arm_plans_cover_the_regimes():
    rt = {a: make_cfg(a, spec=False).runtime for a in ARMS}
    p = {a: {n: [c for c, _ in plan_prompt_chunks(n, rt[a])] for n in LENS} for a in ARMS}
    assert all(v == [96] for n, v in p["A"].items() if n <= 96) and p["A"][110] == [96, 96]
    assert p["B"][11] == p["B"][30] == [32] and p["B"][60] == [96] and p["B"][110] == [96, 32]
    assert p["C"][40] == p["C"][60] == [64] and p["C"][80] == [96] and p["C"][100] == [96, 32]
    assert p["D"][40] == p["D"][60] == [32, 32] and p["D"][80] == [96] and p["D"][110] == [96, 32]


def _prefill_logits(cfg, mesh, w, ids, plan_rt):
    """Model-level chunked prefill along the plan of runtime `plan_rt` -> logits f32 [n, V] (helpers.run_prefill per
    chunk; the model code does not read the bucket list, so one cfg serves every arm's plan)."""
    from ergo_tpu.cache import kv as kvc
    from tests.model.helpers import run_prefill
    kv, out, start = kvc.init_kv(cfg, mesh), [], 0
    for cp, nv in plan_prompt_chunks(len(ids), plan_rt):
        chunk = list(ids[start:start + nv]) + [0] * (cp - nv)
        kv, lg, _ = run_prefill(cfg, mesh, w, kv, chunk, start=start, n_valid=nv)
        out.append(lg[:nv])
        start += nv
    return np.concatenate(out, 0)


def test_prefill_logits_mixed_buckets_vs_one_bucket(M):
    mesh, w = M["mesh"], M["w"]
    for n in LENS:
        ids = ids_of(n)
        ref = _prefill_logits(M["cfg"], mesh, w, ids, M["cfg"].runtime)
        _, margin = H.teacher_margins(M["cfg"], mesh, w, ids)
        for arm in "BCD":
            got = _prefill_logits(M["cfg"], mesh, w, ids, make_cfg(arm, spec=False).runtime)
            d = np.abs(got - ref).max(-1)
            agree = (got.argmax(-1) == ref.argmax(-1)) | (margin < H.TIE)
            print(f"n {n} arm {arm}: per-row max |dlogit| median {np.median(d):.4f} max {d.max():.4f}, "
                  f"top-1 agree {agree.mean():.3f}")
            assert np.median(d) <= TOL and agree.all(), (n, arm)


def _engine(M, arm, *, spec=False, **rt):
    cfg = make_cfg(arm, spec=spec, **rt)
    progs, w = (M["sprogs"], M["sw"]) if spec else (M["progs"], M["w"])
    return Engine(cfg, progs, w, None, mesh=M["mesh"], pipelined=False, metrics=observe.Metrics())


def _spy_plans(eng):
    plans, cur = [], []
    run = eng.executor.run

    def f(cmd):
        if cmd["op"] == "prefill":
            cur.append(int(cmd["cp"]))
            if cmd["input"]["finalize"]:
                plans.append(list(cur))
                cur.clear()
        return run(cmd)
    eng.executor.run = f
    return plans


def _ref_tokens(M):
    if not M["ref"]:
        eng = _engine(M, "A")
        for n in LENS:
            r = eng.generate(ids_of(n), max_new_tokens=N_NEW, temperature=0.0)
            M["ref"][n] = H.Result(list(r.tokens), {"stop": 1, "length": 2}[r.finish_reason])
    return M["ref"]


@pytest.mark.parametrize("arm", ["B", "C", "D"])
def test_engine_tokens_mixed_buckets_vs_one_bucket(M, arm):
    ref = _ref_tokens(M)
    eng = _engine(M, arm)
    plans = _spy_plans(eng)
    for n in LENS:
        ids = ids_of(n)
        r = eng.generate(ids, max_new_tokens=N_NEW, temperature=0.0)
        got = H.Result(list(r.tokens), {"stop": 1, "length": 2}[r.finish_reason])
        res = H.check_greedy(M["cfg"], M["mesh"], M["w"], M["special"], ids, ref[n], got, label=f"{arm}/{n}")
        print(f"arm {arm} n {n}: {res}")
    assert plans == [[c for c, _ in plan_prompt_chunks(n, eng.cfg.runtime)] for n in LENS]
    assert eng.health()["ready"]


def test_interleaved_engine_mixed_buckets_equals_solo(M):
    """LC3 interleave (pipelined, budget 1) with arm D: 7 requests > 4 lanes, chunks of 32 and 96 interleaved with
    decode calls; each output == arm A's solo output up to a near tie (b 4 decode replay for BAD)."""
    ref = _ref_tokens(M)
    cfg = make_cfg("D", spec=False, prefill_interleave=True)
    eng = Engine(cfg, M["progs"], M["w"], None, mesh=M["mesh"], pipelined=True, metrics=observe.Metrics())
    hs = [eng.submit(GenerationRequest(f"i{n}", tuple(ids_of(n)), N_NEW, temperature=0.0)) for n in LENS]
    eng.start()
    try:
        outs = []
        for h in hs:
            evs = list(h.events())
            outs.append(H.Result([t for ev in evs for t in ev.token_ids], {"stop": 1, "length": 2}[evs[-1].finish_reason]))
    finally:
        eng.stop()
    assert any(dec for *_, dec in eng.prefill_log), list(eng.prefill_log)       # a chunk ran while a lane was live
    for n, got in zip(LENS, outs):
        H.check_greedy(M["cfg"], M["mesh"], M["w"], M["special"], ids_of(n), ref[n], got, label=f"lc3/{n}", b=4)


def _lane_arrays(st, lane, n):
    """Target KV (local rings whole; global caches positions < n: rows past n_valid of a padded chunk are written
    and differ by plan, harmless until overwritten) and the draft context cache of `lane`, f32 [C, S, D] each."""
    g = lambda xs: [np.asarray(jax.device_get(x), np.float32)[:, lane] for x in xs]     # noqa: E731
    kv = g(st.kv.local_k) + g(st.kv.local_v) + [a[:, :n] for a in g(st.kv.global_k) + g(st.kv.global_v)]
    return kv, g(list(st.dkv.k) + list(st.dkv.v))


@pytest.mark.parametrize("n", [40, 110])
def test_spec_prefill_draft_context_mixed_buckets(M, n):
    """DSpark draft-context prefill (inside prefill[Cp] with spec on): after arm D's plan (40: 32 + 32; 110: 96 + 32)
    the target KV and the draft context cache of the lane == arm A's one-bucket plan (relative tolerance), same next
    token / pos."""
    mesh, sw, sprogs = M["mesh"], M["sw"], M["sprogs"]
    ids = ids_of(n)
    out = {}
    for arm in ("A", "D"):
        cfg = make_cfg(arm, spec=True)
        st, tok, fin, _ = H.prefill(sprogs, cfg, mesh, sw, sprogs.init_state(), ids, 1, max_new=N_NEW)
        out[arm] = (tok, int(pg.read_replicated(st.pos)[1]), *_lane_arrays(st, 1, n))
    (ta, pa, kva, dka), (td, pd, kvd, dkd) = out["A"], out["D"]
    assert pa == pd and len(dka) > 0
    from tests.spec.draft_harness import rel
    kv_rel = max(rel(a, b) for a, b in zip(kvd, kva))
    dk_rel = max(rel(a, b) for a, b in zip(dkd, dka))
    print(f"n {n}: target KV rel {kv_rel:.4g}, draft ctx rel {dk_rel:.4g}, tokens {ta} {td}")
    assert kv_rel <= CTX_TOL and dk_rel <= CTX_TOL
    _, margin = H.teacher_margins(M["cfg"], mesh, M["w"], ids)
    assert ta == td or margin[n - 1] < H.TIE


@pytest.mark.parametrize("arm", ["B", "D"])
def test_spec_engine_mixed_buckets_vs_one_bucket(M, arm):
    """Spec engine (one greedy lane -> spec_decode[1]) with mixed buckets: tokens pass check_greedy vs arm A (non-spec
    one bucket), and the spec path really ran."""
    ref = _ref_tokens(M)
    eng = _engine(M, arm, spec=True)
    plans = _spy_plans(eng)
    for n in (11, 40, 110):
        ids = ids_of(n)
        r = eng.generate(ids, max_new_tokens=N_NEW, temperature=0.0)
        got = H.Result(list(r.tokens), {"stop": 1, "length": 2}[r.finish_reason])
        H.check_greedy(M["cfg"], M["mesh"], M["w"], M["special"], ids, ref[n], got, label=f"spec{arm}/{n}")
    assert plans == [[c for c, _ in plan_prompt_chunks(n, eng.cfg.runtime)] for n in (11, 40, 110)]
    assert eng.calls["spec_decode"] > 0


# ---------------------------------------------------------------------- split tails AFTER a bulk chunk (review CP #2)
# Production ratios / 8: bulk 128, small 32 / 64 (= 1024 / 256 / 512), the pm0 cost with ms_per_row x 8 so the tail
# decisions match production's; max_seq 256 so a split tail follows a full 128 chunk with the 72-slot local ring
# (W 64 + slack) and the draft ring already wrapped (arms B / D above split only at start 0).
COST8 = (79.12, 0.4598 * 8)
RT8 = dict(max_seq=256)
ARMS8 = {"A8": dict(prefill_chunks=(128,)), "F8": dict(prefill_chunks=(128, 32), prefill_chunk_cost_ms=COST8),
         "E8": dict(prefill_chunks=(128, 32, 64), prefill_chunk_cost_ms=COST8)}
LENS8 = (40, 80, 150, 170, 200, 240)


@pytest.fixture(scope="module")
def M8(tmp_path_factory):
    st = H.target_state(str(tmp_path_factory.mktemp("cp8_t")))
    ds = H.draft_state(str(tmp_path_factory.mktemp("cp8_d")))
    cfg = make_cfg("A8", spec=False, **RT8)
    mesh = make_mesh(cfg)
    w = H.weights(cfg, mesh, st)
    special = H.special_mask(cfg)
    scfg = make_cfg("A8", spec=True, **RT8)
    sw = H.weights(scfg, mesh, st, ds)
    sprogs = pg.build_programs(scfg, mesh, special, admit=False)
    return dict(cfg=cfg, mesh=mesh, w=w, sw=sw, sprogs=sprogs)


def _plan8(arm, n):
    return [c for c, _ in plan_prompt_chunks(n, make_cfg(arm, spec=False, **RT8).runtime)]


def test_split_after_bulk_plans():
    """The production-ratio arms reproduce production's tail regimes, incl. splits after a bulk chunk:
    F8 (= [1024,256]): 170 -> 128+32+32; E8 (= [1024,256,512]): 200 -> 128+64+32, 170 -> 128+64, 80 -> 64+32."""
    want = {"F8": {40: [32, 32], 80: [128], 150: [128, 32], 170: [128, 32, 32], 200: [128, 128], 240: [128, 128]},
            "E8": {40: [64], 80: [64, 32], 150: [128, 32], 170: [128, 64], 200: [128, 64, 32], 240: [128, 128]}}
    assert {a: {n: _plan8(a, n) for n in LENS8} for a in want} == want


def test_prefill_logits_split_after_bulk(M8):
    """Prefill logits along F8 / E8 plans (split tails after a bulk 128 chunk, rings wrapped) vs the one-bucket A8
    plan, within the chunked-prefill tolerance; top-1 equal except at a teacher near tie."""
    cfg, mesh, w = M8["cfg"], M8["mesh"], M8["w"]
    for n in LENS8:
        ids = ids_of(n)
        ref = _prefill_logits(cfg, mesh, w, ids, cfg.runtime)
        _, margin = H.teacher_margins(cfg, mesh, w, ids, cp=256)
        for arm in ("F8", "E8"):
            got = _prefill_logits(cfg, mesh, w, ids, make_cfg(arm, spec=False, **RT8).runtime)
            d = np.abs(got - ref).max(-1)
            agree = (got.argmax(-1) == ref.argmax(-1)) | (margin < H.TIE)
            print(f"n {n} arm {arm} plan {_plan8(arm, n)}: per-row max |dlogit| median {np.median(d):.4f} "
                  f"max {d.max():.4f}, top-1 agree {agree.mean():.3f}")
            assert np.median(d) <= TOL and agree.all(), (n, arm)


@pytest.mark.parametrize("n,arm", [(170, "F8"), (200, "E8"), (150, "F8"), (80, "E8")])
def test_spec_prefill_split_after_bulk_kv_and_draft_context(M8, n, arm):
    """Spec prefill (DSpark draft context inside prefill[Cp]) along a split-after-bulk plan: target KV and the draft
    context cache of the lane == the one-bucket A8 plan (relative tolerance), same pos and next token up to a tie."""
    mesh, sw, sprogs = M8["mesh"], M8["sw"], M8["sprogs"]
    ids = ids_of(n)
    out = {}
    for a in ("A8", arm):
        cfg = make_cfg(a, spec=True, **RT8)
        st, tok, fin, _ = H.prefill(sprogs, cfg, mesh, sw, sprogs.init_state(), ids, 1, max_new=N_NEW)
        out[a] = (tok, int(pg.read_replicated(st.pos)[1]), *_lane_arrays(st, 1, n))
    (ta, pa, kva, dka), (td, pd, kvd, dkd) = out["A8"], out[arm]
    from tests.spec.draft_harness import rel
    kv_rel = max(rel(a, b) for a, b in zip(kvd, kva))
    dk_rel = max(rel(a, b) for a, b in zip(dkd, dka))
    print(f"n {n} {arm} plan {_plan8(arm, n)}: target KV rel {kv_rel:.4g}, draft ctx rel {dk_rel:.4g}, tok {ta} {td}")
    assert pa == pd and len(dka) > 0 and kv_rel <= CTX_TOL and dk_rel <= CTX_TOL
    _, margin = H.teacher_margins(M8["cfg"], mesh, M8["w"], ids, cp=256)
    assert ta == td or margin[n - 1] < H.TIE
