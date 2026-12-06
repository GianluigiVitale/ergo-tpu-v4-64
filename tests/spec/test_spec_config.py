"""SPEC-DECODE §7 SpecConfig / DraftModelConfig, §1 HBM lines (`test_hbm_report_with_draft`), fail-closed validate()
with one must-FAIL mutant per precondition of Config._spec_errors (MUTANTS; V % C is implied by "draft vocab ==
target vocab", the target's own V % C check covers it)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from ergo_tpu.config import Config, DraftModelConfig, SpecConfig
from tests.spec.conftest import spec_config

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dspark"


def real_hf(repo_root):
    p = repo_root / "fixtures" / "tokenizer" / "config.json"
    if not p.is_file():
        pytest.skip("fixtures/tokenizer/config.json (gitignored real Ergo config) not present")
    return p


def test_spec_defaults_are_the_design():
    s = SpecConfig()
    assert (s.enabled, s.k, s.block_size, s.target_layer_ids, s.mask_token_id, s.block_causal, s.embed_cast,
            s.lane_buckets, s.max_lanes, s.rounds_per_call, s.backoff_calls, s.markov_mode, s.sampling) == (
        False, 4, 8, (1, 16, 31, 46, 61), 4, True, "bf16", (1,), 1, 8, 8, "exact", False)
    assert SpecConfig.from_json(s.to_json()) == s
    with pytest.raises(ValueError, match="unknown spec keys"):
        SpecConfig.from_json({"enable": True})                      # typo must not silently mean "off"


def test_real_draft_config_parses_to_the_defaults():
    real = json.loads((FIX / "config.json").read_text(encoding="utf-8"))
    d = DraftModelConfig.from_hf(real)
    assert d == DraftModelConfig()
    assert all(d.layer_causal(i) for i in range(5)) and d.layer_window(0) == 32768      # vLLM: causal, SWA 32768
    for mut in ({"hidden_act": "gelu"}, {"attention_bias": True}, {"draft_vocab_size": 32000},
                {"architectures": ["DFlashDraftModel"]}, {"logit_scale": 2.0},
                {"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"}}):
        with pytest.raises(ValueError, match="unsupported draft config"):
            DraftModelConfig.from_hf(dict(real, **mut))
    assert DraftModelConfig.from_hf(dict(real, is_causal=False)).layer_causal(0) is False


def test_spec_off_changes_nothing(repo_root):
    hf = real_hf(repo_root)
    base = Config.load(hf)
    off = Config.load(hf, spec={"enabled": False, "k": 7}, draft_hf_config=FIX / "config.json")
    off.validate(device_count=32)
    rb, ro = base.hbm_report(), off.hbm_report()
    assert rb == ro and rb["draft_weights"] == rb["draft_kv"] == rb["kv_local_slack"] == 0
    assert abs(rb["total"] / 1e9 - 26.56) < 0.01                  # DESIGN §3.4, unchanged while slack = 0


def test_hbm_report_with_draft(repo_root):
    """§1: default (B=16, S=32768) 26.56 -> 28.17 GB, headroom 4.83; draft KV 1.342, weights ~0.218, slack 0.050;
    (B=8, S=65536) ring 32768+128 -> 0.674 GB; (B=1, S=524288) 0.084 GB; (B=16, S=49152) refused (~2.7 GB)."""
    hf, dr = real_hf(repo_root), FIX / "config.json"
    cfg = Config.load(hf, spec={"enabled": True}, draft_hf_config=dr, local_ring_slack=128)
    cfg.validate(device_count=32)
    r = cfg.hbm_report()
    assert abs(r["total"] / 1e9 - 28.17) < 0.01 and abs(r["headroom"] / 1e9 - 4.83) < 0.01
    assert r["draft_kv"] == 5 * 16 * 32768 * 128 * 2 * 2 and abs(r["draft_kv"] / 1e9 - 1.342) < 0.001
    assert r["kv_local_slack"] == 48 * 16 * 128 * 128 * 2 * 2 and abs(r["kv_local_slack"] / 1e9 - 0.050) < 0.001
    # [E] 218.3 MB/chip (§1 quotes 218.6 [E]; the §1 rows sum to 21.0 + 5 x 37.7 + 8.4 + 0.2 = 218.3)
    assert r["draft_weights"] == 218_302_976
    assert r["total"] - Config.load(hf).hbm_report()["total"] == r["draft_kv"] + r["draft_weights"] + r["kv_local_slack"]
    for (b, s, bk), want_kv, ok in (((8, 65536, (1, 8)), 0.674, True), ((1, 524288, (1,)), 0.084, True),
                                    ((16, 49152, (1, 16)), 1.347, False)):
        c = Config.load(hf, spec={"enabled": True}, draft_hf_config=dr, local_ring_slack=128, batch_lanes=b,
                        max_seq=s, decode_lane_buckets=bk)
        rr = c.hbm_report()
        assert abs(rr["draft_kv"] / 1e9 - want_kv) < 0.001, (b, s, rr["draft_kv"])
        assert c.draft_cache_len == (32768 if s <= 32768 else 32768 + 128)
        if ok:
            c.validate(device_count=32)
        else:
            assert abs(rr["headroom"] / 1e9 - 2.67) < 0.01
            with pytest.raises(ValueError, match="HBM budget"):
                c.validate(device_count=32)
            dataclasses.replace(c, spec=SpecConfig()).validate(device_count=32)      # spec off: same preset fits


def test_tiny_spec_config_validates():
    for mesh in ((8, 4), (32, 1)):
        cfg = spec_config(mesh)
        cfg.validate(device_count=32)
        assert cfg.draft_q_per_chip == 2
        assert [cfg.draft_kv_head_of_chip(c) for c in range(32)] == [c // 4 for c in range(32)]


MUTANTS = [
    ("no draft", lambda c: dataclasses.replace(c, draft=None), "without a draft"),
    ("k > slack", lambda c: dataclasses.replace(c, runtime=dataclasses.replace(c.runtime, local_ring_slack=3)),
     "local_ring_slack 3 < k 4"),
    ("k = 8", lambda c: dataclasses.replace(c, spec=dataclasses.replace(c.spec, k=8)), "k <= 7"),
    ("k = 0", lambda c: dataclasses.replace(c, spec=dataclasses.replace(c.spec, k=0)), "k <= 7"),
    ("taps differ", lambda c: dataclasses.replace(c, spec=dataclasses.replace(c.spec, target_layer_ids=(1, 2, 3, 4, 6))),
     "target_layer_ids"),
    ("tap beyond loaded layers", lambda c: dataclasses.replace(c, runtime=dataclasses.replace(
        c.runtime, num_layers_override=4)), "outside the loaded layers"),
    ("hidden differs", lambda c: dataclasses.replace(c, draft=dataclasses.replace(c.draft, hidden_size=1024)),
     "hidden_size"),
    ("head_dim differs", lambda c: dataclasses.replace(c, draft=dataclasses.replace(c.draft, head_dim=64)),
     "RoPE table reuse"),
    ("mask id differs", lambda c: dataclasses.replace(c, spec=dataclasses.replace(c.spec, mask_token_id=5)),
     "mask_token_id"),
    ("embed_cast typo", lambda c: dataclasses.replace(c, spec=dataclasses.replace(c.spec, embed_cast="fp32")),
     "embed_cast"),
    ("draft heads not divisible", lambda c: dataclasses.replace(c, draft=dataclasses.replace(
        c.draft, num_attention_heads=48)), "draft Hq % C"),
    ("lanes > buckets", lambda c: dataclasses.replace(c, spec=dataclasses.replace(c.spec, max_lanes=2)),
     "max_lanes"),
    ("S_max >= 2^30", lambda c: dataclasses.replace(c, runtime=dataclasses.replace(c.runtime, max_seq=1 << 30)),
     "2\\^30"),
    ("negative slack", lambda c: dataclasses.replace(c, spec=SpecConfig(), runtime=dataclasses.replace(
        c.runtime, local_ring_slack=-1)), "local_ring_slack >= 0"),
    # S2 review: every remaining precondition of Config._spec_errors gets its mutant
    ("tap = last loaded layer + 1", lambda c: dataclasses.replace(c, runtime=dataclasses.replace(
        c.runtime, num_layers_override=5)), "outside the loaded layers"),             # TINY taps (1..5)
    ("block_size differs", lambda c: _sp(c, block_size=7), "block_size 7 != draft"),
    ("draft vocab differs", lambda c: _dr(c, vocab_size=131072), "draft vocab_size"),
    ("num_target_layers differs", lambda c: _dr(c, num_target_layers=63), "num_target_layers"),
    ("draft kv heads not dividing", lambda c: _dr(c, num_key_value_heads=3), r"draft \(Hq/Hkv\) % G"),
    ("draft intermediate not divisible", lambda c: _dr(c, intermediate_size=12289), "draft H % C and I % C"),
    ("draft ring slack < k", lambda c: _sp(c, draft_ring_slack=3), "draft_ring_slack < k"),
    ("query_rows typo", lambda c: _sp(c, query_rows="all"), "query_rows"),
    ("markov_mode typo", lambda c: _sp(c, markov_mode="full"), "markov_mode"),
    ("sampling with the candidates chain", lambda c: _sp(c, sampling=True, markov_mode="candidates"),
     "sampling needs markov_mode"),
    ("lane_buckets > batch_lanes", lambda c: _sp(c, lane_buckets=(1, 1024)), "lane_buckets"),
    ("lane_buckets not increasing", lambda c: _sp(c, lane_buckets=(2, 1), max_lanes=1), "lane_buckets"),
    ("rounds_per_call 0", lambda c: _sp(c, rounds_per_call=0), "rounds_per_call >= 1"),
    ("backoff_calls < 0", lambda c: _sp(c, backoff_calls=-1), "backoff_calls >= 0"),
    ("break_even not increasing", lambda c: _sp(c, break_even=((4096, 1.0), (1024, 1.0))), "break_even"),
    ("break_even negative L", lambda c: _sp(c, break_even=((4096, -1.0),)), "break_even"),
    ("ema_alpha 0", lambda c: _sp(c, ema_alpha=0.0), "ema_alpha"),
    ("ema_alpha > 1", lambda c: _sp(c, ema_alpha=1.5), "ema_alpha"),
]


def _sp(c, **kw):
    return dataclasses.replace(c, spec=dataclasses.replace(c.spec, **kw))


def _dr(c, **kw):
    return dataclasses.replace(c, draft=dataclasses.replace(c.draft, **kw))


def test_tap_on_the_last_loaded_layer_is_valid():
    """§2 tap = output of layer id: the TINY taps (1..5) need layers 0..5 loaded (6) and accept exactly that (the
    pre-fix 'entering id' rule needed only 0..4); the real ids (.., 61) likewise need 62 of the 64 layers."""
    good = spec_config()
    assert good.spec.target_layer_ids[-1] == 5
    dataclasses.replace(good, runtime=dataclasses.replace(good.runtime, num_layers_override=6)).validate(
        device_count=32)


@pytest.mark.parametrize("name,mutate,msg", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_spec_validate_mutants_fail(name, mutate, msg):
    good = spec_config()
    good.validate(device_count=32)
    with pytest.raises(ValueError, match=msg):
        mutate(good).validate(device_count=32)
