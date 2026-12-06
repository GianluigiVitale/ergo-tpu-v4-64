"""Audit 2026-12-03 #1: serving decode buckets (1,5,8,16) as the `serve-buckets` runtime preset.

Bucket selection for 1..16 live lanes (choose_bucket + Engine.step's lane list and per-bucket accounting), the preset
(merge, refused in gate modes = kept out of the correctness startup set, DR#6), the real config with the preset
(validate, HBM, no new MXFP4 tiles), configs/ladder_buckets.json validated like `ergo launch` does (ladder.check_spec
+ every step's preflight + startup set), and the bucket_parity gate logic with fakes (fast). The TINY end-to-end run
of bucket_parity is in tests/integration/test_gates.py (slow)."""
from __future__ import annotations

import json
import threading
import types
from pathlib import Path

import pytest

from ergo_tpu.config import PRESET_MODES, RUNTIME_PRESETS, Config, RuntimeConfig, apply_runtime_preset
from ergo_tpu.runtime import gates as G
from ergo_tpu.runtime.engine import Engine, choose_bucket

ROOT = Path(__file__).resolve().parents[2]
SERVE = (1, 5, 8, 16)


def _expected(n: int, buckets) -> int:
    return min(b for b in buckets if b >= n)


# ------------------------------------------------------------------------------------------------ bucket selection
@pytest.mark.parametrize("n", range(1, 17))
def test_choose_bucket_smallest_at_or_above_live_lanes(n):
    b = choose_bucket(SERVE, n)
    assert b == _expected(n, SERVE) and b >= n
    assert b == (1 if n == 1 else 5 if n <= 5 else 8 if n <= 8 else 16)
    assert choose_bucket((1, 16), n) == (1 if n == 1 else 16)          # production default unchanged
    assert choose_bucket((16, 8, 1, 5), n) == b                           # order of the tuple does not matter


def test_choose_bucket_rejects_zero_and_overflow():
    with pytest.raises(ValueError):
        choose_bucket(SERVE, 0)
    with pytest.raises(ValueError):
        choose_bucket(SERVE, 17)


class _H:
    def __init__(self):
        self.cancelled = threading.Event()


def _engine(buckets=SERVE):
    rt = RuntimeConfig(decode_lane_buckets=buckets)
    cfg = types.SimpleNamespace(runtime=rt, model=types.SimpleNamespace(vocab_size=64))
    eng = Engine(cfg, None, None, None, executor=object(), pipelined=True)
    sent = []
    eng._admit = lambda: False
    eng._dispatch = lambda cmd: sent.append(cmd) or object()
    return eng, sent


@pytest.mark.parametrize("n", range(1, 17))
@pytest.mark.parametrize("layout", ["front", "spread"])
def test_engine_step_dispatches_the_smallest_bucket(n, layout):
    """Engine.step with n live lanes (packed at the front, or spread over the 16 lanes) dispatches decode[b] with b =
    the smallest bucket >= n: the live lanes first, then b - n distinct dead lanes; DR#23 accounting per bucket."""
    eng, sent = _engine()
    live = list(range(n)) if layout == "front" else sorted({(i * 16) // n for i in range(n)})
    assert len(live) == n
    for i in live:
        eng.lanes[i] = _H()
    assert eng.step() is True
    cmd = sent[-1]
    b = _expected(n, SERVE)
    assert cmd["op"] == "decode" and cmd["b"] == b and len(cmd["lanes"]) == b
    assert cmd["lanes"][:n] == live and len(set(cmd["lanes"])) == b
    assert all(eng.lanes[i] is None for i in cmd["lanes"][n:])            # padding = dead lanes only
    hb = eng.health()["decode_buckets"]
    assert hb == {str(b): {"calls": 1, "live_lanes": n, "padded_lanes": b - n}}
    eng._pending = None                                                   # nothing to process (fake output)


def test_engine_step_default_buckets_pad_to_16():
    eng, sent = _engine((1, 16))
    for i in range(3):
        eng.lanes[i] = _H()
    eng.step()
    assert sent[-1]["b"] == 16 and eng.health()["decode_buckets"]["16"]["padded_lanes"] == 13
    eng._pending = None


# ------------------------------------------------------------------------------------------------ preset
def test_preset_merge_and_modes():
    assert RUNTIME_PRESETS["serve-buckets"]["decode_lane_buckets"] == SERVE
    assert RuntimeConfig().decode_lane_buckets == (1, 16)                 # production default unchanged
    out = apply_runtime_preset({"mesh_shape": [8, 4]}, "serve-buckets", "serve")
    assert out == {"mesh_shape": [8, 4], "decode_lane_buckets": [1, 5, 8, 16]}
    assert apply_runtime_preset(out, "serve-buckets", "bench") == out     # idempotent (worker re-applies)
    assert apply_runtime_preset({"a": 1}, None, "gate:ladder") == {"a": 1}
    for mode in ("gate:ladder", "gate:decode_parity", "gate:decode_bench"):
        assert mode not in PRESET_MODES["serve-buckets"]
        with pytest.raises(ValueError, match="DR#6"):
            apply_runtime_preset({}, "serve-buckets", mode)
    with pytest.raises(ValueError, match="contradicts"):
        apply_runtime_preset({"decode_lane_buckets": [1, 16]}, "serve-buckets", "serve")
    with pytest.raises(ValueError, match="unknown runtime preset"):
        apply_runtime_preset({}, "nope", "serve")


def test_cli_launch_preset_flag():
    from ergo_tpu import cli
    a = cli.build_parser().parse_args(["launch", "--preset", "serve-buckets", "--mesh", "8x4", "--dry-run"])
    assert a.mode == "serve" and cli._preset_runtime(a) == {"mesh_shape": [8, 4], "decode_lane_buckets": [1, 5, 8, 16],
                                                         "expert_placement": cli.PRODUCTION_PLACEMENT}
    a = cli.build_parser().parse_args(["launch", "--preset", "serve-buckets", "--mode", "gate:ladder"])
    with pytest.raises(SystemExit, match="DR#6"):
        cli._preset_runtime(a)
    a = cli.build_parser().parse_args(["launch", "--mode", "gate:ladder"])
    assert cli._preset_runtime(a) == {"expert_placement": cli.PRODUCTION_PLACEMENT}   # no preset: only the rs1 default
    a = cli.build_parser().parse_args(["serve", "--run", "x.json", "--preset", "serve-buckets"])
    assert a.preset == "serve-buckets"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["launch", "--preset", "bogus"])


def test_worker_resolves_and_rechecks_the_preset():
    from ergo_tpu.runtime import worker
    run = {"run_id": "x", "runtime": {"mesh_shape": [8, 4]}}
    assert worker.resolve_preset(run, None, "gate:ladder") is run
    r = worker.resolve_preset(run, "serve-buckets", "serve")
    assert r["runtime"]["decode_lane_buckets"] == [1, 5, 8, 16] and r["runtime_preset"] == "serve-buckets"
    assert worker.runtime_config(r).decode_lane_buckets == SERVE
    # a run.json launched with --preset (mode serve) started as a gate (worker --mode gate:...) is refused
    with pytest.raises(ValueError, match="DR#6"):
        worker.resolve_preset(r, None, "gate:ladder")
    with pytest.raises(ValueError, match="!="):
        worker.resolve_preset(dict(r, runtime_preset="other"), "serve-buckets", "serve")


def test_real_config_with_preset_validates_and_needs_no_new_tiles(repo_root):
    hf = repo_root / "fixtures" / "tokenizer" / "config.json"
    if not hf.is_file():
        pytest.skip("fixtures/tokenizer/config.json (gitignored) not present")
    from ergo_tpu.kernels.mxfp4.configs import missing_tiles, required_tile_keys
    base = Config.load(hf)
    cfg = Config.load(hf, **apply_runtime_preset({}, "serve-buckets", "serve"))
    cfg.validate(device_count=32)
    assert cfg.runtime.decode_lane_buckets == SERVE
    assert cfg.hbm_report() == base.hbm_report()           # static per-chip budget unchanged (programs: startup SUM)
    # decode m = round_up(b, 8): b5 / b8 -> m=8, the b1 shape: no new MXFP4 tile, no new L1 gate
    assert required_tile_keys(cfg) == required_tile_keys(base) and missing_tiles(cfg) == missing_tiles(base)


# ------------------------------------------------------------------------------------------------ ladder_buckets.json
def _ladder():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("ladder")


def test_ladder_buckets_spec_validates_like_the_cli(repo_root):
    lad = _ladder()
    g = json.loads((ROOT / "configs" / "ladder_buckets.json").read_text(encoding="utf-8"))
    steps, req = lad.check_spec(g)                      # what `ergo launch --mode gate:ladder --gate-json` runs
    assert steps == ["decode_bench", "bucket_parity"] and req == {}
    db = lad.step_spec(g, "decode_bench")
    assert db["b_list"] == [1, 5, 8, 16] and db["R"] == [] and db["variants"] == [{}, {}]
    bp = lad.step_spec(g, "bucket_parity")
    assert G.bucket_lane_checks(bp, (1, 16)) == [(5, 2), (5, 5), (8, 6), (8, 8)]
    assert len(bp["decode_prompts"]) == 8 and bp["n_new"] == 64
    run = {"run_id": "x", "gate": g}                    # default runtime: (1, 16), no preset (gate mode)
    lad.preflight(run)                                  # every step's own preflight (before the weight load)
    hf = repo_root / "fixtures" / "tokenizer" / "config.json"
    if not hf.is_file():
        pytest.skip("fixtures/tokenizer/config.json (gitignored) not present")
    cfg = Config.load(hf)
    keys = lad.startup_programs(cfg, g)
    dec = sorted(k[1] for k in keys if k[0] == "decode")
    # both steps gate (no requires): decode 1/5/8/16 AOT before READY and inside the HBM SUM = the serve preset set
    assert dec == [1, 5, 8, 16] and ["prefill", 1024] in keys and ["score", 1024] in keys
    assert all(k[0] in ("decode", "prefill", "score") for k in keys)


def test_ladder_buckets_keeps_the_perf_bundle_prompts():
    g = json.loads((ROOT / "configs" / "ladder_buckets.json").read_text(encoding="utf-8"))
    p = json.loads((ROOT / "configs" / "ladder_perf.json").read_text(encoding="utf-8"))
    for k in ("decode_prompts", "prefill_prompts", "_sha", "_sha_all", "n_new", "oracle"):
        assert g[k] == p[k], k
    assert g["step_overrides"]["decode_bench"]["bench_prompts"] == p["step_overrides"]["decode_bench"]["bench_prompts"]


def test_bucket_parity_preflight_rejects_bad_specs():
    from ergo_tpu.runtime.worker import load_gate
    mod = load_gate("bucket_parity")
    mod.preflight({"run_id": "x", "gate": {"buckets": [5, 8]}})
    for bad in ({"buckets": [32]}, {"lane_checks": [[5, 6]]}, {"lane_checks": [[5, 2], [5, 2]]}, {"n_new": 1}):
        with pytest.raises(ValueError):
            mod.preflight({"run_id": "x", "gate": bad})


def test_bucket_lane_checks_edges():
    assert G.bucket_lane_checks({}, (1, 16)) == [(5, 2), (5, 5), (8, 6), (8, 8)]
    assert G.bucket_lane_checks({}, SERVE) == [(5, 2), (5, 5), (8, 6), (8, 8)]
    assert G.bucket_lane_checks({"buckets": [8]}, (1, 16)) == [(8, 2), (8, 8)]
    assert G.bucket_lane_checks({"buckets": [2, 4]}, (1, 4)) == [(2, 2), (4, 3), (4, 4)]
    assert G.bucket_lane_checks({"lane_checks": [[4, 1]]}, (1, 4)) == [(4, 1)]


# ------------------------------------------------------------------------------------------------ bucket_parity (fakes)
def _fake_ctx(monkeypatch, *, flip=None, gap=0.05, ctl_gap=3.0):
    """greedy_lanes: token stream = f(prompt); `flip` = (bucket, lane, position) where the batched run differs.
    run_score: logprob gap `gap` at a batched divergence, `ctl_gap` between solo tokens 0 and 1 (control)."""
    calls = []

    def toks(p):
        return [(sum(p) + 3 * j) % 50 + 10 for j in range(6)]

    def greedy(ctx, prompts, n_new, b):
        calls.append(("greedy", b, len(prompts)))
        out = [toks(p) for p in prompts]
        if flip and flip[0] == b and flip[1] < len(out):
            out[flip[1]] = list(out[flip[1]])
            out[flip[1]][flip[2]] += 1
        return out, [True]

    def score(ctx, ids):
        calls.append(("score", len(ids)))
        p_len = len(ids) - 1
        g = None
        for p in prompts_:
            if list(ids[: len(p)]) == list(p):
                g = toks(p)
                break
        j = len(ids) - len(p) - 1
        ref = g[j] if j < len(g) else None
        last = ids[-1]
        if j == 0 and last == g[1] and g[1] != g[0]:
            return {"target_logprob": [-0.1 - ctl_gap] * p_len}          # control: shifted token
        return {"target_logprob": [-0.1 if last == ref else -0.1 - gap] * p_len}

    prompts_ = [[1, 2, 3, 4], [5, 6, 7, 8, 9], [2, 2, 2, 2, 2, 2]]
    monkeypatch.setattr(G, "greedy_lanes", greedy)
    monkeypatch.setattr(G, "run_score", score)
    cfg = types.SimpleNamespace(runtime=RuntimeConfig(decode_lane_buckets=(1, 4), batch_lanes=4, max_seq=64))
    # these fakes exercise the v1 first-divergence rule (GATES v2.3 keys nulled: a TINY-only override); the v2.3
    # re-prefill judge has its own fakes in tests/runtime/test_reprefill_judge.py
    gate = {"decode_prompts": prompts_, "n_new": 6, "buckets": [2, 4], "allow_bar_override": "TINY",
            "bars_override": {"reprefill_top1": None}}
    ctx = dict(cfg=cfg, rank=0, num_processes=1, channel=None, run={"run_id": "t", "gate": gate})
    return ctx, calls


def test_bucket_parity_passes_and_counts(monkeypatch):
    ctx, calls = _fake_ctx(monkeypatch)
    r = G.bucket_parity(ctx)
    assert r["status"] == "PASS", r["invalid_reasons"]
    assert [(c["bucket"], c["live_lanes"]) for c in r["checks"]] == [(2, 2), (4, 3), (4, 4)]
    assert r["n_compared"] == r["n_expected"] == 9 and r["control"]["ok"] is False
    assert ("greedy", 1, 1) in calls and ("greedy", 2, 2) in calls and ("greedy", 4, 3) in calls
    assert r["contract_sha"]


def test_bucket_parity_excuses_near_tie_and_fails_real_divergence(monkeypatch):
    ctx, _ = _fake_ctx(monkeypatch, flip=(4, 2, 3), gap=0.01)
    r = G.bucket_parity(ctx)
    assert r["status"] == "PASS" and r["checks"][1]["lanes"][2]["gap"] == pytest.approx(0.01)
    ctx, _ = _fake_ctx(monkeypatch, flip=(4, 2, 3), gap=2.0)
    r = G.bucket_parity(ctx)
    assert r["status"] == "FAIL" and r["checks"][1]["ok"] is False and r["checks"][1]["lanes"][2]["first_diff"] == 3


def test_bucket_parity_invalid_when_control_cannot_discriminate(monkeypatch):
    ctx, _ = _fake_ctx(monkeypatch, ctl_gap=0.0)
    r = G.bucket_parity(ctx)
    assert r["status"] == "INVALID" and any("control" in x for x in r["invalid_reasons"])
