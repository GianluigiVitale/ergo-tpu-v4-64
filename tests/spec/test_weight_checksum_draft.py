"""serve-checksum covers the draft: with spec on, the worker checks SpecWeights(target, draft); every draft leaf has a
per-chip entry in the golden, the draft pin is part of the key, and one corrupted draft shard refuses."""
from __future__ import annotations

import json

import pytest

from ergo_tpu.loader import draft as LD
from ergo_tpu.loader import load as L
from ergo_tpu.loader import weight_checksum as WC
from ergo_tpu.loader.source import LocalFileSource
from ergo_tpu.model.draft_weights import SpecWeights
from ergo_tpu.synthetic.configs import TINY
from tests.loader.conftest import make_mesh
from tests.loader.test_weight_checksum import flip_bit, replace_leaf
from tests.spec.conftest import spec_config


@pytest.fixture(scope="module")
def spec_loaded(tiny_draft, tmp_path_factory):
    from tests.loader.ckpt import write_checkpoint
    d, _, _ = tiny_draft
    ck, _ = write_checkpoint(tmp_path_factory.mktemp("wc_target"), dict(TINY), seed=77)
    cfg = spec_config((8, 4))
    mesh = make_mesh((8, 4))
    src = LocalFileSource(ck)
    w = L.load_weights(cfg, mesh, src, threads=16)
    dw = LD.load_draft_weights(cfg, mesh, LocalFileSource(d))
    return cfg, mesh, src, SpecWeights(target=w, draft=dw)


def test_draft_leaves_in_golden_and_corruption_refuses(spec_loaded, tmp_path):
    cfg, mesh, src, sw = spec_loaded
    pin = {"revision": LD.DRAFT_REVISION, "sha256": "tiny"}
    rep = WC.check_weights(sw, cfg, mesh, src, rank=0, mode="write", golden_dir=tmp_path, draft=pin)
    g = json.loads((tmp_path / f"{rep['key_sha']}.rank0.json").read_text(encoding="utf-8"))
    draft_names = sorted(n for n in g["sums"] if n.startswith(".draft"))
    assert draft_names and all(len(g["sums"][n]) == 32 for n in draft_names)
    assert any(n.startswith(".target") for n in g["sums"]) and g["key"]["draft"] == pin
    assert WC.check_weights(sw, cfg, mesh, src, rank=0, mode="auto", golden_dir=tmp_path, draft=pin)["status"] \
        == "match"
    # a different draft pin is a different golden (no false compare against the old draft)
    other = WC.check_weights(sw, cfg, mesh, src, rank=0, mode="auto", golden_dir=tmp_path,
                             draft=dict(pin, sha256="other"))
    assert other["status"] == "no_golden" and other["key_sha"] != rep["key_sha"]
    big = max(draft_names, key=lambda n: len(n))
    for name in (draft_names[0], big):
        bad = replace_leaf(sw, name, flip_bit, "3,1")
        with pytest.raises(WC.WeightChecksumError, match="differ from the golden"):
            WC.check_weights(bad, cfg, mesh, src, rank=0, mode="auto", golden_dir=tmp_path, draft=pin)
