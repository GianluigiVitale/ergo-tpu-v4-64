"""Track hot-expert-rep: make_placement --replicas N / placement_sim replica policies (CPU, numpy).

- choose_replicas picks the hottest experts of the TRAIN tokens, one copy each on another row, hottest first.
- build() scores "placement_rep" on held-out tokens only; replicas lower the imbalance on lognormal routing.
- hbm_check: the real config's budget (26.56 GB/chip total + 4 GB headroom <= 33 GB usable [E]) admits rep8/rep16
  (+0.56 / +1.12 GB/chip) and rejects X = 5 slots per row on every layer; decide() rejects an over-budget file and
  replicas that are worse than the placement alone (must-FAIL).
- CLI writes a loadable v2 file whose replicas and HBM record match the run.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tests.perf.test_placement_sim import _load, split_routes, E, R


@pytest.fixture(scope="module")
def ps():
    return _load("ergo_placement_sim_rt", "scripts/perf/placement_sim.py")


@pytest.fixture(scope="module")
def mp():
    return _load("ergo_make_placement_rt", "scripts/perf/make_placement.py")


def _lognormal(ps, seed=3):
    r = ps.synthetic_routes(sigma=1.5, layers=2, n_seq=16, n_tok=256, E=E, K=8, seed=seed)
    r["step"] = np.asarray(r["pos"], np.int64) + np.where(np.asarray(r["seq"]) >= 8, 100000, 0)
    r["heldout_from"] = 8
    return r


def test_choose_replicas_train_hottest(ps, mp):
    routes = _lognormal(ps)
    train = mp.train_mask(routes)
    ident = {int(x): np.arange(E) // (E // R) for x in routes["layers"]}
    reps = mp.choose_replicas(routes, ident, train, rows=R, n=8)
    for li, x in enumerate(routes["layers"]):
        mass = np.bincount(np.asarray(routes["idx"][li])[train].ravel(), minlength=E)
        chosen = list(reps[int(x)])
        order = [int(e) for e in np.argsort(-mass, kind="stable")]
        assert len(chosen) == 8 and chosen[0] == order[0]                              # hottest first, by train mass
        assert [order.index(e) for e in chosen] == sorted(order.index(e) for e in chosen)
        assert max(order.index(e) for e in chosen) <= 12                                 # skips only cap-blocked ones
        for e, rr in reps[int(x)].items():
            assert len(rr) == 1 and rr[0] != ident[int(x)][e]
        assert np.bincount([rr[0] for rr in reps[int(x)].values()], minlength=R).max() == 1   # 8 copies, 1 per row
    assert mp.choose_replicas(routes, ident, train, rows=R, n=0) == {}


@pytest.mark.parametrize("policy", ["greedy", "parallel"])
def test_build_with_replicas_scores_held_out(ps, mp, policy):
    routes = _lognormal(ps)
    ident = {int(x): np.arange(E) // (E // R) for x in routes["layers"]}
    _, ev = mp.build(routes, rows=R, opt_arms=("b1", "b16"), n_samples=800, placement=ident, replicas=8,
                     replica_policy=policy)
    n_test = int((np.asarray(routes["seq"]) >= 8).sum())
    assert set(ev["imbalance"]) == {"identity", "placement", "placement_rep"}
    for a, r in ev["imbalance"]["placement_rep"].items():
        assert r["pool_tokens"] == n_test
    for a in ("b16", "dec"):
        assert ev["imbalance"]["placement_rep"][a]["imb_per_layer"] < ev["imbalance"]["placement"][a]["imb_per_layer"]
    assert ev["replica_policy"] == policy and all(len(v) == 8 for v in ev["replicas"].values())
    ok, reasons = mp.decide(ev["wait_model"], min_saving_ms=0.0, gate_arm="b16_dec", prefill=ev["prefill"])
    assert ok, reasons


def test_hbm_check_budget(mp):
    one = {x: {e: [(e // 32 + 1) % 8] for e in range(0, 256, 32)} for x in range(1, 64)}     # 1 copy per row
    two = {x: {e: [(e // 32 + 1) % 8] for e in range(0, 256, 16)} for x in range(1, 64)}     # 2 per row
    five = {x: {e: [(e // 32 + 1) % 8] for e in [*range(0, 256, 32), *range(1, 256, 32), *range(2, 256, 32),
                                                *range(3, 256, 32), *range(4, 256, 32)]} for x in range(1, 64)}
    h1, h2, h5 = (mp.hbm_check(r, rows=8) for r in (one, two, five))
    assert abs(h1["extra_bytes_per_chip"] / 1e9 - 0.56) < 0.01 and h1["ok"]
    assert abs(h2["extra_bytes_per_chip"] / 1e9 - 1.12) < 0.01 and h2["ok"]
    assert h1["slot_bytes"] * 63 * 32 == pytest.approx(17.97e9, rel=1e-3)        # == hbm_report routed_experts
    assert not h5["ok"] and "usable" in h5["reason"]
    wm = {"b16": {"rows": {"identity": {"imb_per_layer": 2.0, "saving_ms": 0.0},
                           "placement": {"imb_per_layer": 1.5, "saving_ms": 1.0},
                           "placement_rep": {"imb_per_layer": 1.0, "saving_ms": 2.0}}}}
    assert mp.decide(wm, min_saving_ms=0.3, gate_arm="b16", hbm=h1)[0]
    ok, reasons = mp.decide(wm, min_saving_ms=0.3, gate_arm="b16", hbm=h5)
    assert not ok and any(r.startswith("HBM") for r in reasons)
    worse = json.loads(json.dumps(wm))
    worse["b16"]["rows"]["placement_rep"]["imb_per_layer"] = 1.6                 # replicas lose to placement alone
    ok, reasons = mp.decide(worse, min_saving_ms=0.3, gate_arm="b16", hbm=h1)
    assert not ok and any("replicas WORSE" in r for r in reasons)
    low = json.loads(json.dumps(wm))
    low["b16"]["rows"]["placement_rep"]["saving_ms"] = 0.1                       # gate reads the replicated row
    assert not mp.decide(low, min_saving_ms=0.3, gate_arm="b16", hbm=h1)[0]


def test_cli_writes_v2(ps, mp, tmp_path, capsys):
    from ergo_tpu.placement import SCHEMA_V2, load_placement
    routes = split_routes()
    npz = tmp_path / "route_stats.npz"
    np.savez(npz, **{k: np.asarray(v) for k, v in routes.items()})
    out = tmp_path / "rep.json"
    rc = mp.main([str(npz), "--name", "t", "--out", str(out), "--iters", "300", "--samples", "400", "--replicas",
                  "8", "--force"])
    text = capsys.readouterr().out
    assert "hbm: replicas +" in text and "placement_rep" in text and "split: prompts" in text
    d = json.loads(out.read_text())
    assert d["schema"] == SCHEMA_V2 and d["replicas_n"] == 8 and d["hbm"]["ok"] and rc in (0, 1)
    pl = load_placement(out)
    assert pl.replicated_layers() == [1, 2] and all(pl.extra_slots(x) == 1 for x in (1, 2))
    assert [e for e, _ in pl.replicas[1]] == list(map(int, d["layers"]["1"]["replicas"]))     # priority order kept
    # the simulator re-reads the file's copies and policy
    got = ps.placement_replicas(out)
    assert got is not None and got[1] == "parallel" and set(got[0]) == {1, 2}
