"""B's weight_specs / weight_shapes must agree with E's placement table (loader/layout.py). B owns, E keeps green."""
from __future__ import annotations

import jax
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import Config, ModelConfig, RuntimeConfig
from ergo_tpu.kernels.mxfp4.format import container_shapes
from ergo_tpu.model.weights import weight_shapes, weight_specs
from tests.model.helpers import tiny_config, tiny_dict

layout = pytest.importorskip("ergo_tpu.loader.layout")


def _get(tree, path: str):
    for part in path.split("."):
        tree = tree[int(part)] if part.isdigit() else getattr(tree, part)
    return tree


def _norm(spec: P) -> tuple:
    """PartitionSpec entries without trailing Nones."""
    t = tuple(spec)
    while t and t[-1] is None:
        t = t[:-1]
    return t


def _configs():
    yield tiny_config(tiny_dict(8), (8, 4))
    yield tiny_config(tiny_dict(8), (32, 1))
    yield Config(ModelConfig(), RuntimeConfig(mesh_shape=(8, 4), num_layers_override=5))
    yield Config(ModelConfig(), RuntimeConfig(mesh_shape=(4, 8), num_layers_override=5,
                                              shared_expert_layout="out_in"))


@pytest.mark.parametrize("cfg", list(_configs()), ids=lambda c: f"{c.model.hidden_size}-{c.runtime.mesh_shape}")
def test_layout_agrees_with_weight_specs(cfg):
    try:
        lay = layout.build_layout(cfg)
    except NotImplementedError:
        pytest.skip("E layout not implemented yet")
    sh, sp = weight_shapes(cfg), weight_specs(cfg)
    covered = set()
    for leaf in lay.leaves:
        if leaf.placement == "expert":                  # raw u8 -> PackedMxfp4 on device (repack_device)
            parts = leaf.target.split(".")
            which = parts[-2]                           # up | down
            packed = _get(sh, ".".join(parts[:-1]))
            pspec = _get(sp, ".".join(parts[:-1]))
            E, N, Kb = leaf.global_shape
            K = Kb * 2 if leaf.target.endswith("raw_weight") else Kb * 32
            dshape, sshape = container_shapes(E, K, N, packed.tk)
            assert packed.data.shape == dshape and packed.scale.shape == sshape, leaf.target
            assert (packed.k, packed.n) == (K, N)
            # same mesh axes on E / N / K as the raw u8 block
            ax_e, ax_n, ax_k = leaf.spec
            assert pspec.data == P(ax_e, ax_k, ax_n) and _norm(pspec.scale) == _norm(P(ax_e, ax_k, None, ax_n)), \
                (leaf.target, which, leaf.spec, pspec.data)
            covered.add(".".join(parts[:-1]) + ".data")
            covered.add(".".join(parts[:-1]) + ".scale")
            continue
        s, p = _get(sh, leaf.target), _get(sp, leaf.target)
        assert tuple(s.shape) == tuple(leaf.global_shape), leaf.target
        assert np.dtype(s.dtype) == np.dtype(leaf.dtype), (leaf.target, s.dtype, leaf.dtype)
        assert _norm(p) == _norm(P(*leaf.spec)), (leaf.target, p, leaf.spec)
        covered.add(leaf.target)
    # every B leaf is produced by E
    paths = []
    for path, _ in jax.tree_util.tree_flatten_with_path(sh)[0]:
        name = ".".join(str(getattr(k, "name", getattr(k, "idx", k))) for k in path)
        paths.append(name)
    missing = [n for n in paths if n not in covered]
    assert not missing, missing[:10]
