"""GATES v2.3 §7 (audit #12): the held-out decode set and its sign-off ladder (configs/ladder_heldout_v23.json).

Held out = no text of it was in any prompt a calibration or debugging run read (B6a/B6b, W4, pert1, diag1, bkt, the
spec / perf sets): disjoint corpora and no shared 24-token window with any v2 prompt; same decode geometry (window
coverage); deterministic; validated like `ergo launch --mode gate:ladder` does."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from ergo_tpu.config import Config, CTRL
from ergo_tpu.runtime import gates as G

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "ladder_heldout_v23.json"
LONG = [480, 600, 1000, 1030, 1250, 2100]


def _mgp():
    spec = importlib.util.spec_from_file_location("make_gate_prompts", ROOT / "scripts" / "make_gate_prompts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def lad():
    return json.loads(CFG.read_text(encoding="utf-8"))


def _tok_dir():
    d = ROOT / "fixtures" / "tokenizer"
    if not (d / "tokenizer.json").is_file():
        pytest.skip("fixtures/tokenizer (gitignored) not present")
    return d


def test_heldout_ladder_shape_and_geometry(lad):
    m = _mgp()
    assert lad["steps"] == ["decode_parity", "bucket_parity"] and lad["requires"] == {}
    assert lad["oracle"] == "defer" and lad["n_new"] == 64
    assert lad["oracle_cache"].startswith("gs://YOUR_BUCKET/")
    dp = lad["decode_prompts"]
    assert [len(p) for p in dp] == lad["_lengths"]["decode_prompts"] and [len(p) for p in dp][1:7] == LONG
    assert dp[0][-1] == CTRL["ctrl1"] and all(p[-1] != CTRL["ctrl1"] for p in dp[1:])
    assert lad["_sha"]["decode_prompts"] == hashlib.sha256(json.dumps(dp).encode()).hexdigest() == lad["_sha_all"]
    assert all(v is not None for v in m.coverage([len(p) for p in dp], 64).values())
    assert set(lad["_source_sha"]) == set(m.HELDOUT_CORPUS)


def test_heldout_text_is_disjoint_from_every_v2_prompt(lad):
    m = _mgp()
    v2_paras, _ = m.corpus_paragraphs(files=m.CORPUS)
    ho_paras, _ = m.corpus_paragraphs(files=m.HELDOUT_CORPUS)
    assert not set(v2_paras) & set(ho_paras)
    assert not set(m.CORPUS) & set(m.HELDOUT_CORPUS) and not set(m.QUESTIONS) & set(m.HELDOUT_QUESTIONS)
    assert m.HELDOUT_SHORT not in (m.SHORT, m.CODE) and m.HELDOUT_SYSTEM != m.SYSTEM_LONG
    seen = set()
    for name in ("ladder_b1.json", "ladder_buckets.json", "ladder_spec_s3.json", "ladder_perf.json"):
        g = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))
        sets = [g.get(k) or [] for k in ("prefill_prompts", "decode_prompts", "layer_prompts", "spec_prompts")]
        sets += [s.get("bench_prompts") or [] for s in (g.get("step_overrides") or {}).values()]
        for p in (p for s in sets for p in s):
            seen |= {tuple(p[i:i + 24]) for i in range(len(p) - 23)}
    assert seen
    for p in lad["decode_prompts"]:
        shared = [i for i in range(len(p) - 23) if tuple(p[i:i + 24]) in seen]
        assert not shared, (len(p), shared[:3])


def test_heldout_build_is_deterministic_and_matches_the_committed_file(lad):
    m = _mgp()
    _, shas = m.corpus_paragraphs(files=m.HELDOUT_CORPUS)
    if shas != lad["_source_sha"]:
        pytest.skip("held-out corpus edited since the set was frozen: the committed file is the authority")
    out = m.heldout_ladder(m.build_heldout(_tok_dir(), LONG))
    assert out == lad


def test_heldout_ladder_validates_like_the_cli(lad, tmp_path):
    from ergo_tpu.runtime.worker import load_gate
    L = load_gate("ladder")
    steps, req = L.check_spec(lad)
    assert steps == ["decode_parity", "bucket_parity"] and req == {}
    bp = L.step_spec(lad, "bucket_parity")
    assert G.bucket_lane_checks(bp, (1, 16)) == [(5, 2), (5, 5), (8, 6), (8, 8)]
    assert L.step_spec(lad, "decode_parity")["decode_prompts"] == lad["decode_prompts"]
    L.preflight({"run_id": "x", "gate": lad})
    hf = _tok_dir() / "config.json"
    if not hf.is_file():
        pytest.skip("fixtures/tokenizer/config.json not present")
    keys = L.startup_programs(Config.load(hf), lad)
    assert sorted(k[1] for k in keys if k[0] == "decode") == [1, 5, 8, 16]
    assert ["prefill", 1024] in keys and ["score", 1024] in keys


def test_cli_writes_the_heldout_ladder(tmp_path):
    m = _mgp()
    out = tmp_path / "h.json"
    assert m.main(["--tokenizer", str(_tok_dir()), "--out", str(tmp_path / "g.json"), "--long-lengths",
                   ",".join(map(str, LONG)), "--heldout-ladder-out", str(out)]) == 0
    h = json.loads(out.read_text(encoding="utf-8"))
    assert h["steps"] == ["decode_parity", "bucket_parity"] and len(h["decode_prompts"]) == 8
    with pytest.raises(SystemExit):
        m.main(["--tokenizer", str(_tok_dir()), "--out", str(tmp_path / "g.json"), "--heldout-ladder-out", str(out)])
