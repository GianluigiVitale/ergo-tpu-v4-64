"""PLAN PX3: mesh (4,8) readiness on CPU; (1,32) only behind kernels.allow_untested_tiles.

- the real model geometry (ModelConfig defaults = Ergo) validates at (4,8) with production tiles (up N 512, down K 512)
  and its HBM report fits; at (1,32) (K/chip = I/32 = 128 < 512: the v4 small-tile Pallas bug, PB
  kernels-pallas-mosaic/004) it is refused unless allow_untested_tiles is set.
- tiny end-to-end parity at (4,8): TINY widened to H = I = 1024 (TINY's I_f = 512/8 = 64 breaks I_f % 128 at MF=8);
  teacher-forced prefill chain vs A's oracle, decode vs re-prefill, and (4,8) vs (8,4) logits.
- `load_check.py --plan-only --mesh 4x8` prints bytes/host (and refuses 1x32 without --allow-untested-tiles).
The loader plan itself at (4,8) is checked bit-exact by tests/loader/test_plan.py (every block of 8 host plans).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from ergo_tpu.cache import kv as kvc
from ergo_tpu.config import Config, KernelConfig, ModelConfig, RuntimeConfig
from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
from tests.model.helpers import build_weights, make_mesh, prefill_chunks, run_decode, run_prefill, tiny_config

REPO = Path(__file__).resolve().parents[2]
TINY48 = dict(TINY, hidden_size=1024, moe_intermediate_size=1024, intermediate_size=1024, num_hidden_layers=4)


# --------------------------------------------------------------------------------------------- config (real geometry)
def _real(mesh, **kern) -> Config:
    return Config(ModelConfig(), RuntimeConfig(mesh_shape=mesh, kernels=KernelConfig(**kern)))


def test_real_model_4x8_validates_and_fits_hbm():
    cfg = _real((4, 8))
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        cfg.validate(device_count=32)
    assert (cfg.me, cfg.mf, cfg.experts_per_row, cfg.inter_per_chip) == (4, 8, 64, 512)
    assert cfg.tk_up == 1024 and cfg.tk_down == 512 and cfg.runtime.kernels.moe_tn == 512   # production tiles
    rep, rep84 = cfg.hbm_report(), _real((8, 4)).hbm_report()
    assert rep["total"] + cfg.runtime.hbm_headroom_bytes <= cfg.runtime.hbm_usable_bytes
    assert rep["routed_experts"] == rep84["routed_experts"] and rep["total"] == rep84["total"]   # same bytes/chip
    print(f"\n(4,8) HBM/chip: total {rep['total'] / 1e9:.2f} GB, headroom {rep['headroom'] / 1e9:.2f} GB [E]")


def test_real_model_1x32_only_with_untested_tiles():
    with pytest.raises(ValueError, match="allow_untested_tiles"):
        _real((1, 32)).validate(device_count=32)
    with pytest.raises(ValueError, match="moe_tn"):             # the flag alone is not enough: N tile 512 > I_f 128
        _real((1, 32), allow_untested_tiles=True).validate(device_count=32)
    cfg = _real((1, 32), allow_untested_tiles=True, moe_tn=128)
    cfg.validate(device_count=32)
    assert cfg.tk_down == 128 and cfg.inter_per_chip == 128


def test_default_mesh_is_still_8x4():
    assert RuntimeConfig().mesh_shape == (8, 4) and TINY_RUNTIME["mesh_shape"] == (8, 4)


# --------------------------------------------------------------------------------------------- tiny e2e at (4,8)
@pytest.fixture(scope="module")
def tiny48(tmp_path_factory):
    from ergo_tpu.reference.naive import load_state
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    d = tmp_path_factory.mktemp("tiny48")
    make_checkpoint(d, TINY48, 4848)
    cfgd, state = load_state(d)
    return d, cfgd, state


def test_tiny48_validates_at_both_meshes(tiny48):
    _, cfgd, _ = tiny48
    for ms in ((4, 8), (8, 4)):
        cfg = tiny_config(cfgd, ms)
        assert cfg.inter_per_chip == 1024 // ms[1]


def test_prefill_4x8_vs_oracle_teacher_forced(tiny48):
    pytest.importorskip("ergo_tpu.reference.naive")
    from tests.model.test_forward import _chain_check
    _, cfgd, state = tiny48
    cfg = tiny_config(cfgd, (4, 8))
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    ids = list(np.random.default_rng(0).integers(12, cfgd["vocab_size"], 64))
    _, logits, hs = run_prefill(cfg, mesh, w, kvc.init_kv(cfg, mesh), ids, taps=True)
    print("\nTINY48 4 layers, mesh (4,8)")
    _chain_check(cfg, cfgd, state, ids, hs, logits, p90=2 ** -5, max_bad_frac=0.1, bad_thr=2 ** -4)


def test_prefill_4x8_vs_8x4(tiny48):
    """Same prompt on both meshes, every layer tapped. The meshes sum in different orders, so they may differ, but the
    FIRST difference must be rounding-level (a layout / sharding bug is O(1) at the first layer it touches); after
    that the synthetic model amplifies it through attention and bf16 / route roundings (seen: layer 1 row 13 rel 4e-5
    -> logits ~0.03; (8,4) vs (32,1) shows the same pattern from row 16)."""
    _, cfgd, state = tiny48
    ids = list(np.random.default_rng(7).integers(12, cfgd["vocab_size"], 32))
    taps, logits = [], []
    for ms in ((8, 4), (4, 8)):
        cfg = tiny_config(cfgd, ms, mxfp8_act=False)
        mesh = make_mesh(cfg)
        _, lg, hs = run_prefill(cfg, mesh, build_weights(cfg, mesh, state), kvc.init_kv(cfg, mesh), ids, taps=True)
        taps.append([np.asarray(h) for h in hs])
        logits.append(lg)
    for i, (a, b) in enumerate(zip(*taps)):
        rel = np.abs(a - b).max(-1) / np.abs(a).max(-1)
        print(f"layer {i}: rows differing {int((rel > 0).sum())}, max rel {rel.max():.2e}")
        if rel.max() > 0:
            assert rel.max() <= 1e-3, (i, float(rel.max()))          # first divergence = rounding level
            break
    d = np.abs(logits[0] - logits[1]).max(-1)
    print("mesh (8,4) vs (4,8): per-row max |dlogit|", np.round(d, 4))
    assert np.median(d) <= 0.05 and np.mean(d > 0.15) <= 0.1


def test_decode_4x8_matches_reprefill(tiny48):
    _, cfgd, state = tiny48
    cfg = tiny_config(cfgd, (4, 8), mxfp8_act=False)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    prompts = [list(np.random.default_rng(s).integers(12, 512, n)) for s, n in ((1, 20), (2, 37), (3, 9), (4, 50))]
    kv = kvc.init_kv(cfg, mesh)
    for lane, p in enumerate(prompts):
        kv, _ = prefill_chunks(cfg, mesh, w, kv, p, 32, lane=lane)
    nxt = [int(p[-1]) % 500 + 12 for p in prompts]
    _, lg, _ = run_decode(cfg, mesh, w, kv, nxt, [0, 1, 2, 3], [len(p) for p in prompts], [True] * 4)
    ds = []
    for lane, p in enumerate(prompts):
        _, full = prefill_chunks(cfg, mesh, w, kvc.init_kv(cfg, mesh), p + [nxt[lane]], 64)
        ds.append(np.abs(lg[lane] - full[-1]).max())
    print("mesh (4,8): decode vs re-prefill max |dlogit| per lane", np.round(ds, 4))
    assert max(ds) <= 0.15 and np.median(ds) <= 0.075


# --------------------------------------------------------------------------------------------- load_check --plan-only
def _load_check():
    spec = importlib.util.spec_from_file_location("ergo_load_check_px3", REPO / "scripts" / "tpu" / "load_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_rt_json() -> str:
    rt = {k: v for k, v in TINY_RUNTIME.items() if k != "mesh_shape"}
    return json.dumps(rt)


def test_load_check_plan_only_4x8_prints_bytes_per_host(tiny48, tmp_path, capsys):
    d, _, _ = tiny48
    lc = _load_check()
    rows = {}
    for m in ("4x8", "8x4"):
        out = tmp_path / m
        rc = lc.main(["--plan-only", "--mesh", m, "--source", f"local:{d}", "--runtime-json", _tiny_rt_json(),
                      "--out", str(out)])
        assert rc == 0
        rows[m] = json.loads((out / "load_plan.json").read_text(encoding="utf-8"))
    txt = capsys.readouterr().out
    assert "bytes/host max" in txt and "mesh (4, 8)" in txt
    r48 = rows["4x8"]
    assert r48["mesh"] == [4, 8] and len(r48["bytes_per_host"]) == 8 and len(r48["hosts"]) == 8
    assert r48["bytes_per_host_max"] == max(r48["bytes_per_host"]) > 0
    assert r48["tiles"]["tk_down"] == 128 and r48["hbm_total_bytes"] > 0
    # every host of either mesh reads at least its useful bytes; (4,8) splits an expert row over 2 hosts
    for r in rows.values():
        assert all(h["read_bytes"] >= h["useful_bytes"] * 0.99 for h in r["hosts"])
    print({m: [round(b / 1e6, 2) for b in r["bytes_per_host"]] for m, r in rows.items()})


def test_load_check_plan_only_refuses_1x32_without_flag(tmp_path, capsys):
    """The real geometry at 1x32 stops before any header read unless --allow-untested-tiles (DP5)."""
    m = dataclasses.asdict(ModelConfig())
    m.pop("quant_method")
    m["quantization_config"] = {"quant_method": "mxfp4"}
    (tmp_path / "config.json").write_text(json.dumps(m), encoding="utf-8")
    lc = _load_check()
    rc = lc.main(["--plan-only", "--mesh", "1x32", "--source", f"local:{tmp_path}"])
    assert rc == 2
    assert "--allow-untested-tiles" in capsys.readouterr().out
    args = lc.main.__globals__["argparse"].Namespace(runtime_json='{"kernels": {"moe_tn": 128}}',
                                                    allow_untested_tiles=True)
    over = lc.runtime_overrides(args)
    assert over == {"kernels": {"moe_tn": 128, "allow_untested_tiles": True}}
    cfg = Config.load(m, mesh_shape=(1, 32), **over)
    cfg.validate()                                       # the flagged command passes validation (then reads headers)
