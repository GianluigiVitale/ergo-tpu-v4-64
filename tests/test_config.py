"""Day-0 checks of the shared config (DESIGN §2.1, §3.1, §3.4)."""
from __future__ import annotations

import pytest

from ergo_tpu.config import Config, RuntimeConfig
from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME


def test_real_config_validates_and_matches_hbm_table(repo_root):
    cfg = Config.load(repo_root / "fixtures" / "tokenizer" / "config.json")
    cfg.validate(device_count=32)
    r = cfg.hbm_report()
    assert abs(r["weights_total"] / 1e9 - 20.55) < 0.01
    assert abs(r["routed_experts"] / 1e9 - 17.97) < 0.01
    assert abs(r["expert_norms"] / 1e9 - 0.528) < 0.001
    assert abs(r["kv_global"] / 1e9 - 4.295) < 0.001
    assert abs(r["total"] / 1e9 - 26.56) < 0.01
    assert cfg.tk_down == 1024 and cfg.inter_per_chip == 1024
    assert cfg.route_chunk(1024) == 2048
    assert cfg.sample_candidates == 64


@pytest.mark.parametrize("mesh", [(8, 4), (32, 1)])
def test_tiny_config_validates(mesh):
    cfg = Config.load(TINY, **dict(TINY_RUNTIME, mesh_shape=mesh))
    cfg.validate(device_count=32)
    assert cfg.sample_candidates == 16
    assert cfg.tk_down == (128 if mesh == (8, 4) else 512)


def test_rejects_bad_configs(repo_root):
    hf = repo_root / "fixtures" / "tokenizer" / "config.json"
    with pytest.raises(ValueError):
        Config.load(hf, batch_lanes=32, max_seq=32768, decode_lane_buckets=(1, 32)).validate()   # over HBM
    with pytest.raises(ValueError):
        Config.load(hf, decode_lane_buckets=(1, 8)).validate()                                   # max != B
    with pytest.raises(ValueError):
        Config.load(hf, prefill_chunks=(1000,)).validate()                                       # Cp % C


def test_runtime_json_round_trip():
    rt = Config.load(TINY, **TINY_RUNTIME).runtime
    assert RuntimeConfig.from_json(rt.to_json()) == rt
