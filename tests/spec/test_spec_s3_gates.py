"""Stage S3 gates on CPU (TINY target + TINY DSpark draft, K = 4, 32 fake devices): G-S1 / G-S3 (spec_greedy),
G-S0 (spec_wiring startup + variants, census, one-block dump) and the off-pod reference scripts/spec_wiring_ref.py,
run exactly as the worker runs them (ctx with the Executor). CPU numbers are not TPU evidence: these prove the gates
run, seal fail-closed, pass on the faithful engine and FAIL on mutants (tau + 1; a census table off by one; the
reference on rotated taps)."""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from ergo_tpu.runtime import programs as pg
from ergo_tpu.runtime import spec_gates as SG
from tests.model.helpers import make_mesh
from tests.spec import spec_harness as H

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = [H.prompt(20, off=3, step=5), H.prompt(33, off=12, step=7), H.prompt(41, off=29, step=4)]


def _gate(name):
    from ergo_tpu.runtime.worker import load_gate
    return load_gate(name)


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    from ergo_tpu.runtime.engine import Executor
    cfg = H.make_cfg()
    mesh = make_mesh(cfg)
    st = H.target_state(str(tmp_path_factory.mktemp("s3_t")))
    dd = tmp_path_factory.mktemp("s3_d")
    ds = H.draft_state(str(dd))
    w = H.weights(cfg, mesh, st, ds)
    special = H.special_mask(cfg)
    progs = pg.build_programs(cfg, mesh, special, admit=False)
    ex = Executor(cfg, mesh, progs, w)
    progs.compile_startup(w, ex.state)               # as the worker before READY (decode[b], prefill, spec_decode[1])
    run_dir = tmp_path_factory.mktemp("s3_run")
    gate = {"spec_prompts": PROMPTS, "n_new": 40, "gs3_every": 9, "gs3_count": 3, "wiring_prompts": 2,
            "wiring_n_new": 24, "dump_dir": str(run_dir)}
    ctx = dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
               run={"run_id": "t", "gate": gate, "spec": {"enabled": True}}, receipt=None, mask=special,
               channel=None)
    return dict(ctx=ctx, cfg=cfg, mesh=mesh, special=special, draft_dir=dd, run_dir=run_dir, w=w)


def _with_gate(ctx, **kw):
    return dict(ctx, run=dict(ctx["run"], gate=dict(ctx["run"]["gate"], **kw)))


# ------------------------------------------------------------------------------------------------ pure judges
def test_binom_quantile_and_classes():
    assert SG.binom_quantile(0, 0.01, 0.99) == 0
    assert SG.binom_quantile(100, 0.01, 0.99) == 4                   # P(X<=3)=0.982, P(X<=4)=0.997
    assert SG.binom_quantile(10_752, 0.01, 0.99) == 132
    vals = {"spec_near_tie": 0.1, "spec_s1_bad_gap": 3.8}
    c = SG.classify([0.0, 0.05, 0.5, 3.8, 0.0], [False, False, False, False, True], vals)
    assert c.tolist() == [SG.AGREE, SG.NEAR_TIE, SG.FRAGILE, SG.BAD, SG.BAD]
    assert SG.gap_of([5, 6], [5, 7], [-0.1, -0.2], [-9.0, -np.inf]).tolist() == [0.0, np.inf]


def test_s1_verdict_share_and_binomial_bad_count():
    vals = {"spec_s1_top1": 0.83, "spec_s1_bad_rate": 0.01, "spec_s1_bad_conf": 0.99, "spec_near_tie": 0.1,
            "spec_s1_bad_gap": 3.8}
    one_bad = np.array([0] * 90 + [1] * 5 + [2] * 4 + [3] * 1)       # 5 off-argmax, 1 BAD
    v = SG.s1_verdict([one_bad, np.array([0] * 95 + [2] * 5)], vals)
    assert v["ok"] and v["n_off_argmax"] == 10 and v["bad_allowed"] == 1 and v["pooled"]["bad"] == 1
    assert not SG.s1_verdict([one_bad, one_bad], vals)["ok"]          # 2 BAD of 10 off-argmax > 1 allowed
    low = np.array([0] * 80 + [2] * 20)
    assert not SG.s1_verdict([one_bad, low], vals)["ok"]              # share 0.80 < 0.83 on one prompt
    assert not SG.s1_verdict([], vals)["ok"]


def test_s3_pairs_verdict_and_shift_control():
    vals = {"spec_near_tie": 0.1, "spec_s3_p90": 1.51, "spec_s3_top1": 0.83}
    lp = np.log(np.linspace(0.2, 0.9, 8))
    rows = {"target_lp": lp, "argmax": np.arange(8), "argmax_lp": lp, "second_lp": lp - 2}
    steps = {"target_lp": lp + 0.01, "argmax": np.arange(8), "argmax_lp": lp + 0.01, "second_lp": lp - 2}
    p = SG.s3_pairs(rows, steps, vals)
    assert SG.s3_verdict(p["d"], p["agree"], vals)["ok"]
    c = SG.s3_pairs(rows, steps, vals, shift=1)
    assert not SG.s3_verdict(c["d"], c["agree"], vals)["ok"]           # argmax ids never agree off by one


def test_acceptance_and_shifted_control():
    a = SG.acceptance([2, 1, 0, 0, 7])
    assert a["rounds"] == 10 and a["mean_accepted"] == pytest.approx((1 + 28) / 10)
    assert a["by_position"] == [0.8, 0.7, 0.7, 0.7]
    h = SG.shifted_draft_hist(list(range(50)), 4)
    assert h[0] == h.sum() and SG.acceptance(h)["mean_accepted"] == 0.0
    assert SG.shifted_draft_hist([7] * 20, 4)[4] > 0                  # a constant run is accepted (documented)


def test_thinking_states_and_banned():
    from ergo_tpu.config import CTRL
    th, tl = SG.thinking_states([10, CTRL["ctrl2"], 11], True)
    assert th.tolist() == [True, True, False] and tl.tolist() == [0, 1, 2]
    sp = np.zeros(512, bool)
    sp[3] = True
    b = SG.banned([CTRL["ctrl2"], 3, 3], [True, True, False], [0, 1, 1], sp)
    assert b.tolist() == [True, True, False]


# ------------------------------------------------------------------------------------------------ G-S1 / G-S3
def test_spec_greedy_gate_passes_and_seals(S):
    r = _gate("spec_greedy").run_gate(S["ctx"])
    assert r["status"] == "PASS", (r.get("invalid_reasons"), r.get("gs1"), r.get("gs3"))
    assert r["n_compared"] == r["n_expected"] == sum(e["expected"] for e in r["per_prompt"]) > 0
    assert r["gs1"]["pooled"]["bad"] == 0 and r["control"]["ok"] is False
    assert r["control"]["gs1"]["ok"] is False and r["control"]["gs3"]["ok"] is False
    assert [e["n_gen"] for e in r["per_prompt"]] == [40, 40, 40]
    assert r["gs3"]["n_rows"] == r["gs3"]["n_rows_expected"] == 3 * 3 * (H.K + 1)
    assert r["gs3"]["p90"] < 0.05                                     # CPU: verify rows ~ steps
    assert all(e["prefill_token_equal"] for e in r["per_prompt"])
    fr = [e["free_running"] for e in r["per_prompt"]]
    assert all(f["identical"] or f["class_at_divergence"] in ("agree", "near_tie") for f in fr), fr
    z = np.load(r["detail_file"])
    assert z["p0"].shape == (4, r["per_prompt"][0]["n_gen"])


def test_spec_greedy_gate_fails_tau_plus_one_mutant(S, monkeypatch):
    """Program mutant (tau + 1: one rejected draft emitted per partial round) on a spec program rebuilt with it:
    the same judge must FAIL (BAD tokens / share)."""
    from ergo_tpu.runtime.engine import Executor
    from ergo_tpu.spec import verify as SV
    orig = SV.greedy_accept

    def plus_one(drafts, target, valid):
        k_eff = jnp.sum(valid, axis=1).astype(jnp.int32) - 1
        return jnp.minimum(orig(drafts, target, valid) + 1, jnp.maximum(k_eff, 0))
    monkeypatch.setattr(SV, "greedy_accept", plus_one)
    progs = pg.build_programs(S["cfg"], S["mesh"], S["special"], admit=False)
    ctx = dict(S["ctx"], programs=progs, executor=Executor(S["cfg"], S["mesh"], progs, S["w"]))
    r = _gate("spec_greedy").run_gate(_with_gate(ctx, free_running=False, dump_dir=None))
    assert r["status"] == "FAIL", (r["status"], r.get("invalid_reasons"), r.get("gs1", {}).get("pooled"))
    assert r["gs1"]["ok"] is False


def test_startup_programs_cover_the_gate_set(S):
    cfg = S["cfg"]
    keys = _gate("spec_greedy").startup_programs(cfg, S["ctx"]["run"]["gate"])
    assert ["spec_decode", 1] in keys and ["decode", 1] in keys
    assert {k[0] for k in keys} == {"decode", "prefill", "score", "spec_decode"}
    keys_w = _gate("spec_wiring").startup_programs(cfg, S["ctx"]["run"]["gate"])
    assert ["spec_decode", 1] in keys_w


# ------------------------------------------------------------------------------------------------ G-S0
def test_spec_wiring_startup_measures_acceptance_and_census(S):
    r = _gate("spec_wiring").run_gate(S["ctx"])
    acc = r["variants"]["startup"]["acceptance"]
    assert acc["rounds"] > 0 and len(acc["by_position"]) == H.K
    assert r["census"]["ok"] is True, r["census"]
    assert set(r["census"]["suggested_collective_table"]) == {"spec_round", "decode_spec"}
    assert r["n_compared"] == r["n_expected"] > 0
    assert r["control"]["ok"] is False                                # shifted drafts never reach 2.0
    # the TINY random draft is far below the 2.0 bar: an honest FAIL (wiring_wrong flags < 0.5)
    assert r["status"] == ("PASS" if r["best_mean_accepted"] >= 2.0 else "FAIL")


def test_census_check_fails_on_a_wrong_table_and_override_round_trips(S):
    from ergo_tpu.config import SpecConfig
    cfg = S["cfg"]
    table = pg.spec_collective_table(cfg)
    bad = {"spec_round": dict(table["spec_round"], **{"all-reduce": table["spec_round"]["all-reduce"] + 1})}
    sp = SpecConfig.from_json(dict(cfg.spec.to_json(), collective_table=bad))
    assert SpecConfig.from_json(sp.to_json()) == sp
    cfg_b = dataclasses.replace(cfg, spec=sp)
    assert pg.spec_collective_table(cfg_b)["spec_round"]["all-reduce"] == table["spec_round"]["all-reduce"] + 1
    r = SG.census_check(dict(S["ctx"], cfg=cfg_b))
    assert r["ok"] is False and r["programs"]["spec_round"]["ok"] is False and r["programs"]["decode_spec"]["ok"]
    with pytest.raises(ValueError):
        SpecConfig.from_json({"collective_table": {"verify": {"all-reduce": 1}}})
    # the compile-time census (no hatch) fails closed AND leaves the observed counts in the receipt
    from ergo_tpu.runtime.compile import AdmissionError

    class Rec:
        def __init__(self):
            self.programs = {}

        def add_program(self, name, info):
            self.programs[name] = info

        def write(self):
            return None
    rec = Rec()
    prog = pg.build_programs(cfg_b, S["mesh"], S["special"], admit=False, receipts=rec).spec_decode[1]
    ex = S["ctx"]["executor"]
    with pytest.raises(AdmissionError, match="all-reduce"):
        prog.compile(ex.weights, ex.state, pg.abstract_spec_input(cfg_b, S["mesh"], 1))
    info = rec.programs[prog.name]
    assert "census_failed" in info and info["collectives"]["all-reduce/32"]["count"] == \
        table["spec_round"]["all-reduce"]


def test_spec_wiring_variants_and_off_pod_reference(S):
    """Variants compile lazily (one admission-free CPU compile each), the dump lands in the run dir and the fp32
    reference on it PASSES with the TINY draft (bf16 production vs fp32 ref), while its rotated-taps control FAILS."""
    ctx = _with_gate(S["ctx"], variants=["causal_bf16_block", "bidir_bf16_k"])
    r = _gate("spec_wiring_variants").run_gate(ctx)
    assert set(r["variants"]) == {"causal_bf16_block", "bidir_bf16_k"}
    assert r["variants"]["causal_bf16_block"]["startup_program"] is True
    assert "compile_s" in r["variants"]["bidir_bf16_k"]
    assert r["dump"]["hidden_finite"] and Path(r["dump"]["file"]).is_file()
    out = S["run_dir"] / "ref.json"
    cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "spec_wiring_ref.py"), "--run", str(S["run_dir"]),
                         "--draft-dir", str(S["draft_dir"]), "--out", str(out)], cwd=ROOT, capture_output=True,
                        text=True, timeout=600)
    res = json.loads(out.read_text(encoding="utf-8"))
    assert cp.returncode == 0 and res["status"] == "PASS", (cp.stdout[-2000:], cp.stderr[-2000:])
    assert res["hidden_rel_err"] < 2e-2 and res["control"]["ok"] is False
    assert res["n_compared"] == res["n_expected"] == r["dump"]["n_query"]


# ------------------------------------------------------------------------------------------------ S3 ladder
def test_s3_ladder_config_preflight_and_startup_set(S):
    """configs/ladder_spec_s3.json composes with gate:ladder + --spec-json: check_spec, every step's preflight (spec
    must be on), the admission-prone step last, 21 prompts incl. lengths crossing 512 / 1024."""
    lad = _gate("ladder")
    spec = json.loads((ROOT / "configs" / "ladder_spec_s3.json").read_text(encoding="utf-8"))
    steps, req = lad.check_spec(spec)
    assert steps[-1] == "spec_wiring_variants" and not req
    lens = [len(p) for p in spec["spec_prompts"]]
    assert len(lens) == 21 and 600 in lens and 1100 in lens and lens == spec["_lengths"]["spec_prompts"]
    lad.preflight({"run_id": "x", "gate": spec, "spec": {"enabled": True, "k": 7}})
    with pytest.raises(ValueError, match="spec"):
        lad.preflight({"run_id": "x", "gate": spec})
    keys = lad.startup_programs(S["cfg"], spec)
    assert ["spec_decode", 1] in keys and ["decode", 1] in keys and any(k[0] == "score" for k in keys)


def test_s3_ladder_runs_all_steps_on_cpu(S, tmp_path):
    """One ladder = G-S0 startup + G-S1/G-S3 + G-S0 variants, results written per step; the TINY random draft makes
    the G-S0 steps an honest FAIL (acceptance << 2.0), G-S1/G-S3 PASS."""
    lad = _gate("ladder")
    g = dict(S["ctx"]["run"]["gate"], steps=["spec_wiring", "spec_greedy", "spec_wiring_variants"], dump_dir=None,
             variants=["causal_bf16_block"], free_running=False)
    ctx = dict(S["ctx"], run=dict(S["ctx"]["run"], gate=g, paths={"run_dir": str(tmp_path)}))
    from ergo_tpu.runtime.worker import compile_programs     # the worker's startup compile of the ladder's set
    ex = ctx["executor"]
    compile_programs(ctx["programs"], ex.weights, ex.state, lad.startup_programs(S["cfg"], g), S["cfg"], S["mesh"])
    r = lad.run_gate(ctx)
    st = {e["step"]: e["status"] for e in r["steps"]}
    why = {n: json.loads((tmp_path / f"gate-{n}.rank0.json").read_text(encoding="utf-8")).get("invalid_reasons")
           for n in st}
    assert st["spec_greedy"] == "PASS", (st, why)
    for name in ("spec_wiring", "spec_wiring_variants"):
        assert st[name] == "FAIL"
        res = json.loads((tmp_path / f"gate-{name}.rank0.json").read_text(encoding="utf-8"))
        assert res["wiring_wrong"] is True and res["control"]["ok"] is False
    assert (tmp_path / "spec_wiring_dump.npz").is_file() and (tmp_path / "spec_greedy_tokens.npz").is_file()
    assert r["status"] == "FAIL" and r["live_compiles_in_gating_steps"] == []


# ------------------------------------------------------------------------------------------------ k-row cache writes
def _cache_write_mod():
    import importlib.util
    s = importlib.util.spec_from_file_location("_gcw", ROOT / "scripts" / "tpu" / "gate_cache_write.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_gate_cache_write_rows_per_lane_and_mutant(monkeypatch):
    """DR#13: the spec verify writes K+1 rows per lane per step (a new write pattern); the gate replays it against a
    NumPy model bit-exactly. Mutant: the last row of every lane block is dropped -> bad rows."""
    m = _cache_write_mod()
    res = m.run(cpu_smoke=True, steps=16, rows_per_lane=5)
    assert res["pass"] and res["rows_per_lane"] == 5 and res["chips_checked"] == 32, res
    from ergo_tpu.cache import kv as K
    orig = K.ring_write_decode

    def drop_last(ring, new, lanes, pos, mask):
        keep = (jnp.arange(mask.shape[0]) % 5) != 4
        return orig(ring, new, lanes, pos, mask & keep)
    monkeypatch.setattr(K, "ring_write_decode", drop_last)
    bad = m.run(cpu_smoke=True, steps=16, rows_per_lane=5)
    assert not bad["pass"] and bad["bad_ring_rows"] > 0, bad
