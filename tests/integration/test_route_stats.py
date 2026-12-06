"""Track expert-balance: gate:route_stats end to end on the TINY stack (CPU, (8,4) mesh, 32 fake devices).

- The route-logged decode program records, per live (step, lane), the router top-K ids of every MoE layer; they must
  agree with an independent teacher-forced replay of the same tokens (gates.route_taps_call, the router_stats path)
  on >= 90 % of token-layers (decode and prefill numerics differ only at rounding level; near ties may flip).
  Must-FAIL mutant: the same comparison with the recorded tokens shifted by one position collapses.
- Co-scheduled steps hold <= b tokens; n_compared == the decode counts; health true.
- The production decode programs are unchanged (route_log is static False there; HLO golden in tests/spec).
- The npz feeds scripts/perf/placement_sim.py (exact decode steps arm) and make_placement.py.
CPU numbers are not TPU evidence."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ergo_tpu.runtime import gates as G
from tests.integration.test_gates import stack  # noqa: F401  (module-scoped TINY stack fixture)


def _mod():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("route_stats")


def _psim():
    return _mod().placement_sim()


def test_route_stats_is_a_loadable_gate_and_plans():
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    mod = _mod()
    assert mod.NEEDS_WEIGHTS is True and callable(mod.run_gate) and callable(mod.startup_programs)
    cfg = Config.load(dict(TINY), **TINY_RUNTIME)
    p = mod.route_plan(cfg, {"route_n_new": 10}, [list(range(200)), list(range(5))])
    assert p["b"] == 4 and p["max_prompt"] == 118 and [len(x) for x in p["prompts"]] == [118, 5]
    with pytest.raises(ValueError):
        mod.route_plan(cfg, {"route_b": 3})
    with pytest.raises(ValueError):
        mod.prompt_source({})
    keys = mod.startup_programs(cfg, {"route_prompts": [list(range(40)), list(range(70))], "route_n_new": 10})
    assert ["prefill", 64] in keys and all(k[0] == "prefill" for k in keys)


def _grams(prompts, n=32):
    return {tuple(p[i:i + n]) for p in prompts for i in range(len(p) - n + 1)}


def _sha(prompts):
    import hashlib
    return hashlib.sha256(json.dumps([list(map(int, p)) for p in prompts]).encode()).hexdigest()


def test_ladder_config_is_valid(repo_root):
    """A = configs/ladder_route_stats.json, B = configs/ladder_placement_b.json (review 2026-12-03 findings 1, 4).
    - prompt-disjoint test set: route_prompts[:16] = BUNDLE-1 bench prompts (TRAIN), [16:] = held-out prompts from a
      different corpus (no shared 32-token window; control: BUNDLE-1 parity prompts DO share windows with the bench
      prompts, so the check can fail); make_placement scores only seq >= route_heldout_from;
    - like-for-like A/B: decode_bench is the FIRST step of both ladders (fresh process), same arms, same held-out
      prompts; B's route_stats runs on the held-out prompts; parity steps after decode_bench, route_stats last."""
    from ergo_tpu.runtime.worker import load_gate
    ladder = load_gate("ladder")
    spec = json.loads((repo_root / "configs" / "ladder_route_stats.json").read_text(encoding="utf-8"))
    steps, req = ladder.check_spec(spec)
    assert steps == ["decode_bench", "route_stats"] and req == {}      # admission-risky live compile LAST (DR#40)
    assert len(spec["route_prompts"]) == 32 and spec["route_b"] == 16 and spec["route_heldout_from"] == 16
    train, held = spec["route_prompts"][:16], spec["route_prompts"][16:]
    assert _sha(train) == spec["_bench_prompts_sha256"] and _sha(held) == spec["_heldout_prompts_sha256"]
    b1 = json.loads((repo_root / "configs" / "ladder_b1.json").read_text(encoding="utf-8"))
    assert train == b1["step_overrides"]["decode_bench"]["bench_prompts"]
    assert [len(p) for p in held] == spec["_heldout_lengths"] and len({tuple(p) for p in held}) == 16
    assert not _grams(train) & _grams(held)                            # no shared body text
    assert _grams(train) & _grams(b1["decode_prompts"] + b1["prefill_prompts"])     # control: same corpus overlaps
    assert spec["step_overrides"]["decode_bench"]["bench_prompts"] == held
    assert spec["route_prefill_reps"] >= 1
    ladder.preflight({"gate": spec, "runtime": {}})
    b = json.loads((repo_root / "configs" / "ladder_placement_b.json").read_text(encoding="utf-8"))
    steps, req = ladder.check_spec(b)
    assert steps == ["decode_bench", "prefill_parity", "decode_parity", "route_stats"] and req == {}
    assert b["route_prompts"] == held and "route_heldout_from" not in b
    assert b["route_prefill_reps"] == spec["route_prefill_reps"]
    assert b["step_overrides"]["decode_bench"] == spec["step_overrides"]["decode_bench"]    # same A/B bench arm
    for k in ("prefill_prompts", "decode_prompts", "layer_prompts", "n_new", "oracle", "oracle_cache",
              "pert_prompts", "determinism"):
        assert b[k] == b1[k], k                                         # parity spec = BUNDLE-1
    ladder.preflight({"gate": b, "runtime": {}})
    mod = _mod()
    for bad in ({"route_heldout_from": 8}, {"route_heldout_from": 32}, {"route_prefill_reps": -1}):
        with pytest.raises(ValueError):
            mod.preflight({"gate": dict(spec, **bad), "runtime": {}})


# exact operator commands: every launch of these ladders must carry the kv_copy census skip (decode_b16 is rejected
# by it while KV1 is open, notes/r1-tpu-results.md) and a placement launch must use the B ladder (DR#22 re-gate)
_LADDERS = ("ladder_route_stats.json", "ladder_placement_b.json")


def command_problems(text: str) -> list[str]:
    """Operator `launch --mode gate:ladder` commands of the expert-balance ladders that would fail or skip the
    re-gate. Backslash continuations are joined; a command ends at a backtick or end of line."""
    import re
    flat = re.sub(r"\\[ \t]*\n[ \t]*", " ", text)
    out = []
    for m in re.finditer(r"launch --mode gate:ladder[^`\n]*", flat):
        cmd = m.group(0)
        if not any(x in cmd for x in _LADDERS):
            continue
        if not re.search(r"compile_census_skip[^\]]*kv_copy", cmd.replace('\\"', '"')):
            out.append(f"no kv_copy census skip: {cmd[:120]}")
        if "expert_placement" in cmd and "ladder_placement_b.json" not in cmd:
            out.append(f"placement launch without the B ladder (L3/L4 re-gate): {cmd[:120]}")
    return out


def test_operator_commands_are_consistent(repo_root):
    files = ["scripts/perf/make_placement.py", "scripts/tpu/route_stats.py"]   # (the handover notes are unpublished)
    problems = []
    for rel in files:
        problems += [f"{rel}: {x}" for x in command_problems((repo_root / rel).read_text(encoding="utf-8"))]
    a = json.loads((repo_root / "configs" / "ladder_route_stats.json").read_text(encoding="utf-8"))["_note"]
    b = json.loads((repo_root / "configs" / "ladder_placement_b.json").read_text(encoding="utf-8"))["_note"]
    assert "kv_copy" in a and "kv_copy" in b and "expert_placement" in b
    assert "NOT the B arm" in a and '"expert_placement"' not in a
    assert not problems, problems
    # must-FAIL controls: the pre-review commands (review 2026-12-03 finding 3) are flagged
    old = [
        "bash scripts/ergo.sh launch --mode gate:ladder --verify standard --gate-json @configs/ladder_route_stats.json "
        "--run-id rs-<utc>",
        "  bash scripts/ergo.sh launch --mode gate:ladder --verify standard "
        "--gate-json @configs/ladder_route_stats.json "
        "\\\n       --runtime-json '{\"expert_placement\":\"configs/placement/rs1.json\"}' --run-id rsB-<utc>",
    ]
    assert len(command_problems(old[0])) == 1
    assert len(command_problems(old[1])) == 2


@pytest.mark.slow
def test_route_stats_gate_tiny(stack, tmp_path):  # noqa: F811
    ctx0, _ = stack
    cfg = ctx0["cfg"]
    lens = [20, 40, 30, 45, 25]                      # 5 prompts > 4 lanes: two groups at bucket 4
    prompts = [G.default_prompt(cfg.model.vocab_size, n, 900 + i) for i, n in enumerate(lens)]
    n_new = 12
    run = dict(ctx0["run"], run_id="rs-tiny", gate={"route_prompts": prompts, "route_n_new": n_new,
                                                    "route_heldout_from": 4, "route_prefill_reps": 2},
               paths={"run_dir": str(tmp_path / "run")})
    ctx = dict(ctx0, run=run)
    r = _mod().run_gate(ctx)
    assert r["status"] == "PASS" and r["ok"] is True, (r.get("invalid_reasons"), r.get("fail_reasons"))
    assert r["kind"] == "measurement" and r["health"] and r["n_compared"] == r["n_expected"] > 0
    with np.load(tmp_path / "run" / "route_stats.npz") as z:
        a = {k: z[k] for k in z.files}
    moe = [i for i in range(cfg.num_layers) if cfg.model.is_moe(i)]
    K = cfg.model.num_experts_per_tok
    assert a["idx"].shape == (len(moe), r["n_compared"], K)
    _, per_step = np.unique(a["step"], return_counts=True)
    assert per_step.max() <= 4 and len(per_step) >= n_new - 1
    summ = json.loads((tmp_path / "run" / "route_stats.json").read_text(encoding="utf-8"))
    assert len(summ["expert_counts"]) == len(moe) and summ["exact_steps"]["identity"]["dec"]["n"] == len(per_step)
    # held-out marker (whole decode group 2 = prompt 4) and the prefill leg of the held-out prompts only
    assert int(a["heldout_from"]) == 4 and summ["heldout_from"] == 4 == r["heldout_from"]
    pf = summ["prefill"]
    assert pf["prompts"] == 1 and pf["reps"] == 2 and pf["prompt_lens"] == [lens[4]] and pf["first_prompt"] == 4
    assert pf["total_ms"] > 0 and len(pf["rep_totals_ms"]) == 2 and pf["spread_ms"] >= 0
    mp = _mod()._load("ergo_make_placement_rs", "scripts/perf/make_placement.py")
    routes0 = _psim().load(tmp_path / "run" / "route_stats.npz")
    assert routes0["heldout_from"] == 4
    assert (mp.train_mask(routes0) == (routes0["seq"] < 4)).all()

    # independent check: teacher-forced replay of each lane's tokens (prompt + generated) through the taps program
    seqs = {}
    for t in range(a["idx"].shape[1]):
        seqs.setdefault(int(a["seq"][t]), []).append(t)
    agree, total, shifted = 0, 0, 0
    cp = max(cfg.runtime.prefill_chunks)
    for s, rows in seqs.items():
        p = prompts[s]
        # fed tokens at decode = last prompt token's successor chain: rebuild with a greedy rerun (production programs)
        toks, _ = G.greedy_lanes(ctx, [p], n_new, 1)
        full = list(p) + toks[0][:len(rows)]
        taps = G.route_taps_call(ctx, full[:cp], cp)
        for j, t in enumerate(rows):
            q = int(a["pos"][t])
            assert q == len(p) + j
            for li, layer in enumerate(moe):
                rec = set(a["idx"][li, t].tolist())
                agree += rec == set(taps[layer][0][q].tolist())
                shifted += rec == set(taps[layer][0][q - 1].tolist())
                total += 1
    G._reset(ctx["executor"])
    print(f"\nroute_stats vs teacher-forced taps: {agree}/{total} token-layers equal; shifted mutant {shifted}/{total}")
    assert agree >= 0.9 * total
    assert shifted <= 0.5 * total, "must-FAIL control (off-by-one alignment) was not detected"

    # the npz feeds the simulator (exact decode steps arm)
    ps = _psim()
    routes = ps.load(tmp_path / "run" / "route_stats.npz")
    res = ps.evaluate(routes, {"identity": None}, ["dec", "b1"], rows=cfg.me, n_samples=10 ** 6)
    assert res["identity"]["dec"]["n"] == len(per_step) and res["identity"]["b1"]["busiest"] >= 1.0


def test_prefill_summary_and_placement_vs_identity():
    mod = _mod()
    ms = np.array([[10.0, 20.0], [11.0, 22.0], [9.0, 19.0]])
    pf = mod.prefill_summary(ms, [500, 600])
    assert pf["rep_totals_ms"] == [30.0, 33.0, 28.0] and pf["total_ms"] == 30.0 and pf["spread_ms"] == 5.0
    assert pf["per_prompt_median_ms"] == [10.0, 20.0]
    # summarize scores identity and the loaded placement on the SAME routing (GO leg, review finding 5)
    rng = np.random.default_rng(0)
    E, K, T = 64, 4, 64
    idx = np.stack([np.stack([rng.choice(8, K, replace=False) for _ in range(T)])])     # experts 0..7 = row 0
    arrays = {"idx": idx.astype(np.int16), "layers": np.array([1]), "seq": np.arange(T) % 4,
              "pos": np.arange(T) // 4, "is_gen": np.ones(T, bool), "step": np.arange(T) // 4,
              "num_experts": np.int32(E), "k": np.int32(K), "expert_params": np.int64(1), "b": np.int32(4)}
    spread = {1: np.arange(E) % 8}                                         # experts 0..7 on 8 different rows
    s = mod.summarize(arrays, rows=8, placement_rows=spread)
    pvi = s["placement_vs_identity"]["dec"]
    assert pvi["identity_busiest"] > 4.0 and pvi["placement_busiest"] < pvi["identity_busiest"] and pvi["delta"] < 0
    assert "placement_vs_identity" not in mod.summarize(arrays, rows=8)
    # track hot-expert-rep: a v2 placement is scored WITH its copies (the engine's copy choice), so B's GO leg
    # `placement_vs_identity.dec.delta` measures what the loaded engine does
    ident = {1: np.arange(E) // 8}
    reps = ({1: {e: [e] for e in range(1, 8)}}, "greedy")                 # expert e (row 0) copied to row e
    base = mod.summarize(arrays, rows=8, placement_rows=ident)["placement_vs_identity"]["dec"]
    rep = mod.summarize(arrays, rows=8, placement_rows=ident, placement_replicas=reps)["placement_vs_identity"]["dec"]
    assert base["delta"] == 0.0 and rep["delta"] < -2.0 and rep["placement_busiest"] <= 2.0
