"""Fixtures for group B tests: TINY checkpoints written by A's synthetic generator (real names/dtypes/MXFP4 packing),
read back with A's reference loader."""
from __future__ import annotations

import pytest

from tests.model.helpers import tiny_dict


def _ckpt(tmp_path_factory, layers: int, seed: int):
    from ergo_tpu.reference.naive import load_state
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    d = tmp_path_factory.mktemp(f"tiny{layers}")
    make_checkpoint(d, tiny_dict(layers), seed)
    return load_state(d)


@pytest.fixture(scope="session")
def tiny4(tmp_path_factory):
    """(hf cfg dict, state): 4 layers = dense local, MoE local x2, MoE global."""
    return _ckpt(tmp_path_factory, 4, 1234)


@pytest.fixture(scope="session")
def tiny8(tmp_path_factory):
    """(hf cfg dict, state): the full TINY (8 layers, globals 3 and 7)."""
    return _ckpt(tmp_path_factory, 8, 4321)
