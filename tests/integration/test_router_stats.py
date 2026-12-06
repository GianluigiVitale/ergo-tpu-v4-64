"""PLAN PX2: gate:router_stats end to end on the TINY stack (CPU, (8,4) mesh, 32 fake devices) and its pure parts.

The taps program's top-K ids must equal gates.prefill_taps(router=True) (the B2 route_taps path, itself checked against
the oracle in test_gates / test_route_taps) on the same teacher-forced ids, the greedy continuation must come from the
production programs, and the npz must be readable by scripts/perf/mesh_sim.py. CPU numbers are not TPU evidence."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G
from tests.integration.test_gates import stack  # noqa: F401  (module-scoped TINY stack fixture)


def _mod():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("router_stats")


def test_router_stats_is_a_loadable_gate():
    mod = _mod()
    assert mod.NEEDS_WEIGHTS is True and callable(mod.run_gate) and callable(mod.startup_programs)


def test_router_plan_cuts_prompts_to_one_chunk():
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    cfg = Config.load(dict(TINY), **TINY_RUNTIME)
    mod = _mod()
    p = mod.router_plan(cfg, {"router_n_new": 10}, [list(range(100)), list(range(5))])
    assert p["cp"] == 64 and p["max_prompt"] == 54 and [len(x) for x in p["prompts"]] == [54, 5]
    assert mod.router_plan(cfg, {})["n_new"] == 16                   # min(256, cp // 4)
    with pytest.raises(ValueError):
        mod.router_plan(cfg, {"router_cp": 48})                      # not a prefill chunk
    with pytest.raises(ValueError):
        mod.router_plan(cfg, {"router_n_new": 64})
    keys = mod.startup_programs(cfg, {"router_n_new": 10})
    assert ["decode", 4] in keys and ["prefill", 32] in keys and ["prefill", 64] in keys
    assert mod.startup_programs(cfg, {"router_n_new": 0}) == []
    assert mod.bucket_for(3, (1, 4)) == 4 and mod.bucket_for(1, (1, 4)) == 1


def test_pack_routes_layout():
    mod = _mod()
    rng = np.random.default_rng(0)
    per_seq = [{1: (rng.integers(0, 32, (n, 4)), rng.random(n)), 2: (rng.integers(0, 32, (n, 4)), rng.random(n))}
               for n in (5, 7)]
    a = mod.pack_routes(per_seq, [3, 4], layers=[1, 2], num_experts=32, k=4, expert_params=10, cp=64, n_new=3)
    assert a["idx"].shape == (2, 12, 4) and a["idx"].dtype == np.int16 and a["margin"].shape == (2, 12)
    assert list(a["seq"]) == [0] * 5 + [1] * 7 and list(a["pos"][:5]) == list(range(5))
    assert int(a["is_gen"].sum()) == 2 + 3
    np.testing.assert_array_equal(a["idx"][1, 5:], per_seq[1][2][0])
    with pytest.raises(ValueError):
        mod.pack_routes([{1: (np.full((2, 4), 40), np.zeros(2))}], [1], layers=[1], num_experts=32, k=4,
                        expert_params=1, cp=64, n_new=1)


@pytest.mark.slow
def test_router_stats_gate_tiny(stack, tmp_path, capsys):  # noqa: F811
    ctx0, _ = stack
    cfg = ctx0["cfg"]
    lens = [20, 40, 70, 30, 45]                         # 5 prompts > 4 lanes: two greedy groups (buckets 4 and 1)
    prompts = [G.default_prompt(cfg.model.vocab_size, n, 500 + i) for i, n in enumerate(lens)]
    gate = {"router_prompts": prompts, "router_n_new": 12}
    run = dict(ctx0["run"], run_id="px2-tiny", gate=gate, paths={"run_dir": str(tmp_path / "run")})
    ctx = dict(ctx0, run=run)
    r = _mod().run_gate(ctx)
    assert r["status"] == "PASS" and r["ok"] is True, (r.get("invalid_reasons"), r.get("fail_reasons"))
    assert r["kind"] == "measurement" and r["health"]
    cut = [min(n, 64 - 12) for n in lens]
    assert [s["prompt_len"] for s in r["sequences"]] == cut
    assert all(1 <= s["gen_len"] <= 12 for s in r["sequences"])
    assert r["n_compared"] == r["n_expected"] == sum(s["prompt_len"] + s["gen_len"] for s in r["sequences"])
    npz = tmp_path / "run" / "router_idx.npz"
    with np.load(npz) as z:
        a = {k: z[k] for k in z.files}
    moe = [i for i in range(cfg.num_layers) if cfg.model.is_moe(i)]
    assert a["idx"].shape == (len(moe), r["n_compared"], cfg.model.num_experts_per_tok)
    assert list(a["layers"]) == moe and int(a["num_experts"]) == cfg.model.num_experts
    assert int(a["is_gen"].sum()) == sum(s["gen_len"] for s in r["sequences"])
    assert (tmp_path / "run" / "router_summary.json").is_file() and r["summary"]["quick_sim_identity"]["8x4"]
    # the taps program == the B2 prefill_taps route_taps on the same teacher-forced ids (sequence 2: cut prompt + gen)
    seq_ids = 2
    sel = a["seq"] == seq_ids
    n = int(sel.sum())
    gen_mask = a["is_gen"][sel]
    # rebuild the teacher-forced ids: prompt cut + greedy continuation (re-run greedy for this one prompt, b=1)
    toks, _ = G.greedy_lanes(ctx, [prompts[seq_ids][:cut[seq_ids]]], 12, 1)
    ids = list(prompts[seq_ids][:cut[seq_ids]]) + toks[0][:12]
    assert len(ids) == n and int(gen_mask.sum()) == len(toks[0][:12])
    G._reset(ctx["executor"])
    _, ext = G.prefill_taps(cfg, ctx["mesh"], ctx["weights"], ctx["executor"].state, ids, router=True,
                            with_extras=True)
    for li, layer in enumerate(moe):
        ref = ext["router"][layer]
        got = np.sort(a["idx"][li][sel], -1)
        want = np.sort(ref["idx"], -1)
        mism = np.any(got != want, -1)
        assert not np.any(mism & (ref["margin"] >= 1e-3)), (layer, np.flatnonzero(mism))
    # CLI summary + the simulator read the file
    mod = _mod()
    capsys.readouterr()
    assert mod.main(["--summarize", str(npz), "--no-sim"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["shape_idx"][1] == r["n_compared"]
    ms = mod.mesh_sim()
    summ, perm = ms.run(ms.load_routes(npz), iters=50, n_samples=200)
    assert set(summ["identity"]["all"]) == {"8x4", "4x8", "1x32"} and "gen" in summ["identity"]
    assert len(perm["layers"]) == len(moe)


def test_router_prompt_source_preflight_and_buckets():
    """review H3: never silently random; prefill_prompts (prompts v2, BUNDLE-1) is a real source; preflight fails
    before the weight load; the decode buckets of every greedy group are in the startup set (review L5)."""
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.runtime.worker import GateUnavailable, gate_preflight
    mod = _mod()
    assert mod.prompt_source({"router_prompts": [[1]], "bench_prompts": [[2]]}) == "router_prompts"
    assert mod.prompt_source({"prefill_prompts": [[3]]}) == "prefill_prompts"
    assert mod.prompt_source({"router_random_prompts": True}) == "random"
    with pytest.raises(ValueError, match="no prompts"):
        mod.prompt_source({})
    run = {"runtime": dict(TINY_RUNTIME), "gate": {"router_n_new": 10, "prefill_prompts": [[5] * 30]}}
    gate_preflight(mod, run)
    for bad in ({"router_n_new": 10}, {"router_cp": 48, "bench_prompts": [[1]]},
                {"bench_prompts": [[1]], "router_out": "/tmp/x"}):
        with pytest.raises(GateUnavailable):
            gate_preflight(mod, dict(run, gate=bad))
    assert mod.group_buckets(5, (1, 4)) == [1, 4] and mod.group_buckets(16, (1, 16)) == [16]
    cfg = Config.load(dict(TINY), **TINY_RUNTIME)
    keys = mod.startup_programs(cfg, {"router_n_new": 10, "router_prompts": [[1] * 20] * 5})
    assert ["decode", 1] in keys and ["decode", 4] in keys
