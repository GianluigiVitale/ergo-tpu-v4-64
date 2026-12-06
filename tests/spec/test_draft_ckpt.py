"""SPEC-DECODE §9 S2: `make_draft_checkpoint` writes the TINY draft with the REAL Ergo-dspark layout: names, dtypes,
sorted contiguous offsets of one `model.safetensors`, the real config.json keys, SHA256SUMS. The real header and config
(tests/fixtures/dspark, revision dd6ea892) are reproduced exactly for the real geometry."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

from ergo_tpu.config import DraftModelConfig
from ergo_tpu.loader.layout import draft_expected_tensors
from ergo_tpu.synthetic.configs import TINY
from ergo_tpu.synthetic.make_ckpt import (DSPARK_CONFIG, draft_config_dict, draft_tensor_specs, header_from_specs,
                                          make_draft_checkpoint)
from tests.spec.conftest import spec_config

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "dspark"


def read_header(path: Path) -> tuple[dict, int]:
    raw = path.read_bytes()[: 8 + 100_000]
    (n,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8:8 + n]), 8 + n


@pytest.fixture(scope="module")
def cd():
    spec = importlib.util.spec_from_file_location("ergo_check_draft2", ROOT / "scripts" / "check_draft_ckpt.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ergo_check_draft2"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_fixtures_are_the_real_release():
    sums = dict(reversed(line.split()) for line in (FIX / "SHA256SUMS").read_text().splitlines())
    assert hashlib.sha256((FIX / "config.json").read_bytes()).hexdigest() == sums["config.json"]
    assert sums["model.safetensors"] == "810d1b73e35a941ed39f85b8531ece1ba4e3dc279b6c1328a52e760e87efae84"
    assert json.loads((FIX / "config.json").read_text()) == DSPARK_CONFIG


def test_real_geometry_reproduces_the_real_header(cd):
    real, base = read_header(FIX / "model.safetensors.header")
    assert base == 8 + 6664
    assert header_from_specs(draft_tensor_specs(DSPARK_CONFIG)) == real          # names, dtypes, shapes, offsets
    rep = cd.check_header(real, base, file_size=6_476_228_114)
    assert rep["ok"], rep["problems"]


def test_layout_names_agree_with_the_writer():
    """Two independent spellings of the tensor table (loader.layout vs synthetic.make_ckpt) agree, real and TINY."""
    real_cfg = spec_config(target=dict(TINY, hidden_size=8192, head_dim=128, vocab_size=262144,
                                       num_hidden_layers=64), draft=DSPARK_CONFIG)
    got = draft_expected_tensors(real_cfg)
    assert got == {k: (dt, tuple(s)) for k, (dt, s) in draft_tensor_specs(DSPARK_CONFIG).items()}
    tcfg = spec_config()
    assert draft_expected_tensors(tcfg) == draft_tensor_specs(draft_config_dict(dict(TINY)))


def test_tiny_draft_has_the_real_layout(tiny_draft, cd):
    d, dcfg, state = tiny_draft
    assert sorted(p.name for p in d.iterdir()) == ["SHA256SUMS", "config.json", "model.safetensors"]
    real, _ = read_header(FIX / "model.safetensors.header")
    hdr, base = read_header(d / "model.safetensors")
    assert set(hdr) == set(real)                                               # the 62 real names + metadata
    assert hdr == header_from_specs(draft_tensor_specs(dcfg))                  # sorted, contiguous, all BF16
    assert {v["dtype"] for k, v in hdr.items() if k != "__metadata__"} == {"BF16"}
    assert all(len(hdr[k]["shape"]) == len(real[k]["shape"]) for k in real if k != "__metadata__")
    cfg_json = json.loads((d / "config.json").read_text())
    assert set(cfg_json) == set(DSPARK_CONFIG) and set(cfg_json["dflash_config"]) == set(DSPARK_CONFIG["dflash_config"])
    dm = DraftModelConfig.from_hf(cfg_json)
    assert (dm.hidden_size, dm.head_dim, dm.vocab_size, dm.num_hidden_layers, dm.target_layer_ids) == (
        512, 32, 512, 5, (1, 2, 3, 4, 5))
    sums = dict(reversed(line.split()) for line in (d / "SHA256SUMS").read_text().splitlines())
    for f in ("model.safetensors", "config.json"):
        assert hashlib.sha256((d / f).read_bytes()).hexdigest() == sums[f]
    n = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items() if k != "__metadata__")
    params = n // 2
    rep = cd.check_source(str(d), expect={"tensors": 62, "params": params, "file_bytes": base + n})
    assert rep["ok"], rep["problems"]
    bad = cd.check_source(str(d))                                              # mutant: the real expectations
    assert not bad["ok"] and any("params" in p for p in bad["problems"])


def test_draft_checkpoint_is_deterministic(tmp_path):
    dcfg = draft_config_dict(dict(TINY), num_hidden_layers=2)
    a = make_draft_checkpoint(tmp_path / "a", dcfg, 5)
    b = make_draft_checkpoint(tmp_path / "b", dcfg, 5)
    c = make_draft_checkpoint(tmp_path / "c", dcfg, 6)
    for f in ("model.safetensors", "config.json", "SHA256SUMS"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    assert (a / "model.safetensors").read_bytes() != (c / "model.safetensors").read_bytes()
    assert b"\r\n" not in (a / "config.json").read_bytes()                     # same bytes on every OS
