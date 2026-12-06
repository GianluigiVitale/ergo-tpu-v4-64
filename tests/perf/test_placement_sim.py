"""Track expert-balance: scripts/perf/placement_sim.py (critical-path / C2 wait model under placements) and
scripts/perf/make_placement.py (route stats -> placement JSON), on synthetic routing with KNOWN structure.

- co-firing groups stored on ONE identity row (worst case) -> the annealed placement spreads them: b1 busiest drops
  towards 1, the predicted saving is positive, the decision writes a valid placement file;
- groups already spread by identity -> an adversarial placement (each group on one row) is predicted WORSE and the
  decision rejects it (must-FAIL control of the decision);
- the wait model reproduces the measured identity wait by construction (A4) and scales the per-layer mean to 63 layers;
- replication never makes the busiest row worse and never puts the replica on the primary row;
- exact decode steps (`step`) are grouped per step and the train/test split keeps steps whole.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ps():
    return _load("ergo_placement_sim", "scripts/perf/placement_sim.py")


@pytest.fixture(scope="module")
def mp():
    return _load("ergo_make_placement_t", "scripts/perf/make_placement.py")


E, K, R = 64, 8, 8


def grouped_routes(*, strided: bool, n_seq=16, n_tok=256, L=2, seed=0, with_step=False):
    """Each token routes to all K experts of one of E/K groups (popularity skewed). contiguous groups -> identity
    puts a whole group on one row; strided groups -> identity already spreads them."""
    rng = np.random.default_rng(seed)
    G = E // K
    groups = [np.arange(g, E, G) if strided else np.arange(g * K, (g + 1) * K) for g in range(G)]
    p = np.exp(rng.standard_normal(G))
    p /= p.sum()
    T = n_seq * n_tok
    idx = np.empty((L, T, K), np.int32)
    for li in range(L):
        g = rng.choice(G, T, p=p)
        idx[li] = np.stack([groups[x] for x in g])
    seq = np.repeat(np.arange(n_seq), n_tok)
    pos = np.tile(np.arange(n_tok), n_seq)
    d = {"idx": idx, "seq": seq, "pos": pos, "is_gen": np.ones(T, bool), "layers": np.arange(1, L + 1),
         "num_experts": E, "k": K, "expert_params": 2 * 8192 * 4096}
    if with_step:
        d["step"] = pos.copy()                     # all 16 sequences decode in lock-step: step = position
    return d, groups


def test_annealed_spreads_cofiring_groups_and_is_written(ps, mp, tmp_path):
    from ergo_tpu.placement import load_placement
    routes, _ = grouped_routes(strided=False)
    slots, ev = mp.build(routes, rows=R, opt_arms=("b1", "b16"), iters=1500, n_samples=800, seed=0)
    im = ev["imbalance"]
    assert im["identity"]["b1"]["busiest"] == pytest.approx(8.0)          # whole group on one row
    assert im["placement"]["b1"]["busiest"] <= 1.6
    ok, reasons = mp.decide(ev["wait_model"], min_saving_ms=0.3, gate_arm="b16")
    assert ok, reasons
    assert ev["wait_model"]["b1"]["rows"]["placement"]["saving_ms"] > 1.0
    from ergo_tpu.placement import write_placement
    out = tmp_path / "p.json"
    write_placement(out, slots, num_experts=E, experts_per_row=E // R, mesh=[R, 4], expected=ev["wait_model"])
    pl = load_placement(out)
    assert sorted(pl.slots) == [1, 2]
    for x, se in pl.slots.items():                                         # experts sorted inside each row
        rows = se.reshape(R, E // R)
        assert np.all(np.diff(rows, axis=1) > 0)


def test_adversarial_placement_is_rejected(ps, mp):
    routes, groups = grouped_routes(strided=True)
    adv = {}
    for layer in (1, 2):                                                   # each co-firing group on ONE row
        ro = np.empty(E, np.int64)
        for r, g in enumerate(groups):
            ro[g] = r
        adv[layer] = ro
    _, ev = mp.build(routes, rows=R, opt_arms=("b1", "b16"), n_samples=800, placement=adv)
    assert ev["imbalance"]["identity"]["b1"]["busiest"] == pytest.approx(1.0)
    ok, reasons = mp.decide(ev["wait_model"], min_saving_ms=0.3, gate_arm="b16")
    assert not ok and any("WORSE" in r for r in reasons), reasons
    # and the identity itself is not "better than identity": zero saving fails the min-saving bar
    _, ev0 = mp.build(routes, rows=R, opt_arms=("b1", "b16"), n_samples=800,
                      placement={1: np.arange(E) // (E // R), 2: np.arange(E) // (E // R)})
    ok0, reasons0 = mp.decide(ev0["wait_model"], min_saving_ms=0.3, gate_arm="b16")
    assert not ok0 and any("< 0.3" in r for r in reasons0)


def test_wait_model_calibration(ps):
    res = {"identity": {"b1": {"n": 10, "imb_per_layer": 1.5, "busiest": 2.5}},
           "x": {"b1": {"n": 10, "imb_per_layer": 1.0, "busiest": 2.0}}}
    wm = ps.wait_model(res, measured={"b1": 2.48}, n_moe=63)["b1"]
    assert wm["rows"]["identity"]["pred_wait_ms"] == pytest.approx(2.48, abs=1e-3)
    assert wm["rows"]["x"]["saving_ms"] == pytest.approx(2.48 / 3, abs=1e-3)
    assert wm["c_ms_per_expert"] == pytest.approx(2.48 / (1.5 * 63))
    assert 1.0 < wm["implied_us_per_Mw"] < 2.0                              # ~1.5 us/Mw at these numbers


def test_replication_helps_and_respects_rows(ps):
    routes = ps.synthetic_routes(sigma=1.5, layers=1, n_seq=8, n_tok=256, E=64, K=8, seed=3)
    mass = np.bincount(routes["idx"][0].ravel(), minlength=64).astype(float)
    ident = np.arange(64) // 8
    rep = ps.replica_rows(mass, ident, 8, 8)
    assert len(rep) == 8 and all(r != ident[e] for e, r in rep.items())
    res = ps.evaluate(routes, {"identity": None}, ["b1", "b16"], rows=8, n_samples=500, replicate=[4, 8])
    for a in ("b1", "b16"):
        b0 = res["identity"][a]["busiest"]
        assert res["identity+rep4"][a]["busiest"] <= b0 + 1e-9
        assert res["identity+rep8"][a]["busiest"] <= res["identity+rep4"][a]["busiest"] + 0.05


def test_exact_steps_and_whole_step_split(ps, mp):
    routes, _ = grouped_routes(strided=True, with_step=True)
    r = ps.mesh_sim().normalize_routes(routes)
    r["step"] = routes["step"]
    st = ps.step_samples(r)
    assert st.shape == (256, 16) and (st >= 0).all()
    tr = mp.train_mask(r)
    for s in np.unique(r["step"]):                                           # every step wholly train or test
        assert len(set(tr[r["step"] == s].tolist())) == 1
    res = ps.evaluate(r, {"identity": None}, ["dec"], rows=R, mask=~tr, n_samples=10 ** 6)
    assert res["identity"]["dec"]["n"] == int((~tr).sum() // 16)


def test_cli_synthetic_runs(ps, tmp_path):
    out = tmp_path / "syn.json"
    assert ps.main(["--synthetic", "--iters", "200", "--samples", "300", "--replicate", "0,8", "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["label"].startswith("[E] PRIOR") and d["wait_model"]["b1"]["rows"]["identity"]["pred_wait_ms"] == 2.48


# ------------------------------------------------------------------------------------------------ review 2026-12-03
def split_routes(*, h=8, n_seq=16, n_tok=256, L=2, seed=1):
    """seq < h: strided groups (identity already spreads them); seq >= h: contiguous groups (identity puts a whole
    group on ONE row). A score that leaks train tokens into the held-out evaluation cannot read busiest == 8."""
    tr, _ = grouped_routes(strided=True, n_seq=n_seq, n_tok=n_tok, L=L, seed=seed, with_step=True)
    te, _ = grouped_routes(strided=False, n_seq=n_seq, n_tok=n_tok, L=L, seed=seed + 1, with_step=True)
    held = tr["seq"] >= h
    d = dict(tr)
    d["idx"] = np.where(held[None, :, None], te["idx"], tr["idx"])
    d["step"] = tr["pos"] + np.where(held, 100000, 0)           # one decode group per prompt set (route_stats ids)
    d["heldout_from"] = h
    return d


def test_build_scores_only_held_out_prompts(ps, mp):
    """Finding: a mutant that scores on every token (mask=None in build) passed every test. The held-out half is
    built so identity's busiest row is EXACTLY 8 there and ~1-2 on the train half: any leak moves it."""
    routes = split_routes()
    ident = {1: np.arange(E) // (E // R), 2: np.arange(E) // (E // R)}
    _, ev = mp.build(routes, rows=R, opt_arms=("b1", "b16"), n_samples=800, placement=ident)
    assert ev["split"] == "prompts" and ev["train_seqs"] == list(range(8)) and ev["test_seqs"] == list(range(8, 16))
    n_test = int((np.asarray(routes["seq"]) >= 8).sum())
    assert ev["test_tokens"] == n_test
    for name in ("identity", "placement"):
        for a in ("b1", "b16", "dec"):
            assert ev["imbalance"][name][a]["pool_tokens"] == n_test
        assert ev["imbalance"][name]["b1"]["busiest"] == pytest.approx(8.0)
        assert ev["imbalance"][name]["dec"]["n"] == 256                      # the held-out group's 256 steps only
    # must-FAIL controls: the same evaluation on all tokens / on the train half reads a different busiest row
    full = ps.evaluate(routes, {"identity": None}, ["b1"], rows=R, mask=None, n_samples=800, seed=7)
    assert full["identity"]["b1"]["busiest"] < 7.0 and full["identity"]["b1"]["pool_tokens"] == len(routes["seq"])


def test_build_fails_closed_when_pool_is_not_held_out(ps, mp, monkeypatch):
    """The pool audit inside build(): an evaluate() that ignores the mask (the mutant) raises."""
    routes = split_routes()
    real = ps.evaluate

    def leaky(*a, **kw):
        kw["mask"] = None
        return real(*a, **kw)
    monkeypatch.setattr(ps, "evaluate", leaky)
    monkeypatch.setattr(mp, "placement_sim", lambda: ps)
    with pytest.raises(AssertionError, match="held-out set"):
        mp.build(routes, rows=R, opt_arms=("b1",), n_samples=200,
                 placement={1: np.arange(E) // 8, 2: np.arange(E) // 8})


def test_prompt_split_train_mask(mp):
    routes = split_routes()
    tr = mp.train_mask(routes)
    assert (tr == (np.asarray(routes["seq"]) < 8)).all()
    with pytest.raises(ValueError, match="mix train and held-out"):     # h inside a decode group
        mp.train_mask(routes, heldout_from=4)
    bad = dict(routes)
    bad["step"] = np.asarray(routes["pos"])                                # both prompt sets in the same steps
    with pytest.raises(ValueError, match="mix train and held-out"):
        mp.train_mask(bad)
    for h in (0, 16, 99):
        with pytest.raises(ValueError, match="empty"):
            mp.train_mask(routes, heldout_from=h)
    nostep = {k: v for k, v in routes.items() if k not in ("step", "heldout_from")}
    assert not (mp.train_mask(nostep) == (np.asarray(routes["seq"]) < 8)).all()     # default split unchanged


def test_prefill_chunk_check_rejects_concentrating_placement(ps, mp):
    """Finding: prefill cost (moe_prefill n_chunks = ceil(max_row_load / rc)) was not checked. Identity spreads every
    co-firing group over all rows (1 chunk per window-layer); a placement that stacks each group on one row raises
    the busiest row above rc = 2 x mean and must be rejected even if decode looked fine."""
    routes, groups = grouped_routes(strided=True, n_seq=4, n_tok=512, seed=2)
    r = ps.mesh_sim().normalize_routes(routes)
    adv = {}
    for layer in (1, 2):
        ro = np.empty(E, np.int64)
        for row, g in enumerate(groups):
            ro[g] = row
        adv[layer] = ro
    m = np.ones(len(r["seq"]), bool)
    pf = mp.prefill_chunks(r, {"identity": None, "placement": adv}, m, rows=R)
    assert pf["identity"]["cp"] == 512 and pf["identity"]["windows"] == 4
    assert pf["identity"]["chunks"] == 4 * 2                                   # one chunk per window x layer
    assert pf["placement"]["chunks"] > pf["identity"]["chunks"]
    good = {"b16": {"rows": {"identity": {"imb_per_layer": 2.0, "saving_ms": 0.0},
                             "placement": {"imb_per_layer": 1.0, "saving_ms": 1.0}}}}
    ok, _ = mp.decide(good, min_saving_ms=0.3, gate_arm="b16", prefill={"identity": pf["identity"],
                                                                          "placement": pf["identity"]})
    assert ok
    ok, reasons = mp.decide(good, min_saving_ms=0.3, gate_arm="b16", prefill=pf)
    assert not ok and any(x.startswith("prefill:") for x in reasons), reasons
