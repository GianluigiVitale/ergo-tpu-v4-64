"""Fixtures of the spec tests (SPEC-DECODE §9 S2): TINY target + TINY DSpark draft with the real tensor layout."""
from __future__ import annotations

import pytest

from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME

DRAFT_SEED = 2024


def spec_config(mesh_shape=(8, 4), *, target=None, draft=None, spec=None, **runtime):
    """Config of the TINY target (8 layers) + a TINY draft, spec enabled with K=4 and ring slack 8 by default."""
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.make_ckpt import draft_config_dict
    target = dict(target or TINY)
    rt = dict(TINY_RUNTIME)
    rt["kernels"] = dict(TINY_RUNTIME["kernels"])
    rt["mesh_shape"] = tuple(mesh_shape)
    rt.setdefault("local_ring_slack", 8)
    rt.update(runtime)
    sp = {"enabled": True, "k": 4, "target_layer_ids": None}
    sp.update(spec or {})
    dcfg = draft if draft is not None else draft_config_dict(target)
    if sp["target_layer_ids"] is None:
        sp["target_layer_ids"] = tuple(dcfg["dflash_config"]["target_layer_ids"])
    return Config.load(target, spec=sp, draft_hf_config=dcfg, **rt)


@pytest.fixture(scope="session")
def tiny_draft(tmp_path_factory):
    """(dir, draft config dict, {name: np array}) of the TINY draft written by make_draft_checkpoint."""
    from ergo_tpu.reference.naive import read_safetensors
    from ergo_tpu.synthetic.make_ckpt import draft_config_dict, make_draft_checkpoint
    d = tmp_path_factory.mktemp("tiny_draft")
    dcfg = draft_config_dict(dict(TINY))
    make_draft_checkpoint(d, dcfg, DRAFT_SEED)
    return d, dcfg, read_safetensors(d / "model.safetensors")
