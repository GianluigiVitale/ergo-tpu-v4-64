"""PLAN PX2: scripts/perf/mesh_sim.py (pure numpy) - metric, sampling arms, uniform baseline vs the PLAN [E] numbers,
annealed balanced placement with the held-out check, perm.json semantics, CLI."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def ms():
    spec = importlib.util.spec_from_file_location("ergo_mesh_sim_t", ROOT / "scripts" / "perf" / "mesh_sim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ergo_mesh_sim_t"] = mod
    spec.loader.exec_module(mod)
    return mod


def _routes(ms, *, T=2048, E=256, K=8, L=2, n_seq=16, groups=None, seed=0):
    """Synthetic routing; `groups`: experts of a token come mostly from one block of 8 (co-occurrence structure),
    the block id scattered over the identity rows (so identity placement is bad and a permutation can fix it)."""
    rng = np.random.default_rng(seed)
    seq = np.repeat(np.arange(n_seq), T // n_seq)
    pos = np.tile(np.arange(T // n_seq), n_seq)
    idx = []
    for _ in range(L):
        if groups:
            scatter = rng.permutation(E)
            g = rng.integers(0, E // groups, T)
            members = scatter.reshape(E // groups, groups)[g]                 # [T, groups]
            lay = np.stack([rng.permutation(members[t])[:K] for t in range(T)])
        else:
            lay = np.argpartition(rng.random((T, E)), K, axis=1)[:, :K]
        idx.append(lay)
    return ms.normalize_routes(dict(idx=np.stack(idx), seq=seq, pos=pos, is_gen=pos >= (T // n_seq) // 2,
                                    num_experts=E))


def test_busiest_counts_distinct_experts_and_routes(ms):
    idx = np.array([[0, 1, 2, 5], [0, 1, 6, 7]])                         # 2 tokens, E=8, K=4
    one = ms.counts(idx, np.array([[0], [1]]), 8)
    pair = ms.counts(idx, np.array([[0, 1]]), 8)
    be, br = ms.busiest(one, ms.identity_rows(8, 2), 2)
    assert list(be) == [3, 2] and list(br) == [3, 2]
    be, br = ms.busiest(pair, ms.identity_rows(8, 2), 2)
    assert list(be) == [3] and list(br) == [5]                             # row 0 {0,1,2}: experts 0, 1 routed twice
    be1, _ = ms.busiest(pair, ms.identity_rows(8, 1), 1)
    assert list(be1) == [6]                                                # (1, F): distinct experts


def test_uniform_baseline_matches_the_plan_estimates(ms):
    r = _routes(ms, T=4096, L=1)
    res = ms.simulate(ms.uniform_routes(r, n_layers=2), ms.DEFAULT_MESHES, ["b1", "b16"], n_samples=3000)
    # notes/plan-track-perf.md [E] (4000 draws): (8,4) b1 2.55 b16 16.7; (4,8) b1 3.51 b16 29.5; (1,32) b1 8 b16 102
    assert res["8x4"]["b1"]["mean"] == pytest.approx(2.55, abs=0.08)
    assert res["8x4"]["b16"]["mean"] == pytest.approx(16.7, abs=0.4)
    assert res["4x8"]["b1"]["mean"] == pytest.approx(3.51, abs=0.08)
    assert res["4x8"]["b16"]["mean"] == pytest.approx(29.5, abs=0.5)
    assert res["1x32"]["b1"]["mean"] == 8 and res["1x32"]["b1"]["p95"] == 8
    assert res["1x32"]["b16"]["mean"] == pytest.approx(102, abs=1.5)
    assert res["8x4"]["b1"]["busiest_mw_mean"] == pytest.approx(res["8x4"]["b1"]["mean"] * 67.108864 / 4)


def test_sampling_arms(ms):
    rng = np.random.default_rng(0)
    seq = np.repeat(np.arange(4), 100)
    pos = np.tile(np.arange(100), 4)
    perm = rng.permutation(400)                                           # token order must not matter
    seq, pos = seq[perm], pos[perm]
    mask = np.ones(400, bool)
    s = ms.make_samples(seq, pos, mask, ("r", 5), 10_000, rng)
    assert s.shape == (4 * 96, 5)
    assert np.all(seq[s] == seq[s][:, :1]) and np.all(np.diff(pos[s], axis=1) == 1)
    s = ms.make_samples(seq, pos, mask, ("r", 8), 10_000, rng, block=64)
    assert np.all(pos[s][:, 0] // 64 == pos[s][:, -1] // 64) and len(s) == 4 * (57 + 29)
    s = ms.make_samples(seq, pos, mask, ("b", 16), 50, rng)               # only 4 sequences: b capped at 4
    assert s.shape == (50, 4) and all(len(set(seq[row])) == 4 for row in s)
    assert ms.make_samples(seq, pos, mask, ("b", 1), 10_000, rng).shape == (400, 1)
    half = ms.split_mask(seq, pos)
    s = ms.make_samples(seq, pos, half, ("r", 4), 10_000, rng, block=64)
    assert np.all(half[s])
    with pytest.raises(ValueError):
        ms.parse_arm("x3")


def test_anneal_finds_planted_placement_and_heldout_passes(ms):
    r = _routes(ms, T=4096, E=64, K=8, L=1, groups=8, seed=3)              # 8 blocks of 8 co-routed experts
    summ, perm = ms.run(r, meshes=[(8, 4)], arms=["b1", "r4"], opt_mesh=(8, 4), opt_arms=["b1", "r4"],
                        iters=4000, n_samples=1500)
    ps = summ["perm_search"]
    g = ps["test_gain_vs_identity"]["b1"]
    assert g["identity_test"] > 2.0 and g["perm_test"] <= 1.2, g          # optimum: 1 expert of each block per row
    assert ps["heldout_check"]["ok"] and summ["ok"] and perm["heldout_ok"]
    slots = perm["layers"]["0"]["slot_expert"]
    assert sorted(slots) == list(range(64)) and perm["experts_per_row"] == 8
    ro = ms.rows_from_slots(slots, 8)
    assert np.all(np.bincount(ro, minlength=8) == 8)
    assert ms.slots_from_rows(ms.identity_rows(64, 8), 8) == list(range(64))
    assert ms.slots_from_rows(ro, 8) == slots


def test_heldout_check_fails_beyond_tolerance(ms):
    tr = {"b1": {"mean": 2.0}, "r8": {"mean": 4.0}}
    assert ms.heldout_check(tr, {"b1": {"mean": 2.1}, "r8": {"mean": 4.3}}, ["b1", "r8"])["ok"]
    bad = ms.heldout_check(tr, {"b1": {"mean": 2.1}, "r8": {"mean": 4.5}}, ["b1", "r8"])
    assert not bad["ok"] and bad["arms"]["r8"]["ok"] is False
    assert not ms.heldout_check(tr, {"b1": {"n": 0}}, ["b1"])["ok"]       # missing arm: fail closed


def test_cli_writes_summary_and_perm(ms, tmp_path, capsys):
    r = _routes(ms, T=1024, E=64, K=4, L=2)
    np.savez_compressed(tmp_path / "router_idx.npz", idx=r["idx"].astype(np.int16), seq=r["seq"], pos=r["pos"],
                        is_gen=r["is_gen"], layers=np.array([1, 2]), num_experts=np.int32(64), k=np.int32(4),
                        expert_params=np.int64(1000))
    code = ms.main([str(tmp_path / "router_idx.npz"), "--iters", "100", "--samples", "300", "--arms", "b1,b16,r5"])
    out = capsys.readouterr().out
    assert "held-out" in out
    summ = json.loads((tmp_path / "mesh_sim.json").read_text())
    perm = json.loads((tmp_path / "perm.json").read_text())
    assert code == (0 if summ["ok"] else 1)
    assert set(summ["identity"]) == {"all", "gen"} and set(summ["identity"]["all"]) == {"8x4", "4x8", "1x32"}
    assert summ["identity"]["all"]["1x32"]["b1"]["mean"] == 4 and set(perm["layers"]) == {"1", "2"}
    assert summ["expert_params"] == 1000


def test_normalize_rejects_bad_input(ms):
    with pytest.raises(ValueError):
        ms.normalize_routes({"idx": np.zeros((2, 3))})
    with pytest.raises(ValueError):
        ms.normalize_routes({"idx": np.full((1, 3, 2), 9), "num_experts": 8})
