"""Group A oracle fixtures: one TINY checkpoint per session and a fixed prompt."""
from __future__ import annotations

import numpy as np
import pytest

from ergo_tpu.synthetic.configs import TINY
from ergo_tpu.synthetic.make_ckpt import make_checkpoint


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_ref")
    make_checkpoint(d, TINY, seed=0)
    return d


@pytest.fixture(scope="session")
def tiny_state(tiny_dir):
    from ergo_tpu.reference.naive import load_state
    return load_state(tiny_dir)


@pytest.fixture(scope="session")
def prompt():
    # 24 tokens > local window 16: exercises the window mask
    return [int(x) for x in np.random.default_rng(0).integers(12, 512, 24)]
