"""ErgoWeights specs / shapes / local_view (DESIGN §2.3, §3.4)."""
from __future__ import annotations

import jax
import numpy as np
from jax.sharding import PartitionSpec as P

from ergo_tpu.config import CHIP, EXPERT, FEATURE, Config, ModelConfig, RuntimeConfig
from ergo_tpu.kernels.mxfp4.format import PackedMxfp4
from ergo_tpu.model.weights import DenseFFN, MoEWeights, local_view, weight_shapes, weight_specs
from tests.model.helpers import host_weights, tiny_config, tiny_dict

_is_spec = lambda x: isinstance(x, P)   # noqa: E731


def _real(mesh=(8, 4)) -> Config:
    return Config(ModelConfig(), RuntimeConfig(mesh_shape=mesh))


def test_real_shapes_and_specs():
    cfg = _real()
    sh, sp = weight_shapes(cfg), weight_specs(cfg)
    assert len(sh.layers) == 64
    assert isinstance(sh.layers[0].ffn, DenseFFN) and isinstance(sh.layers[1].ffn, MoEWeights)
    l1 = sh.layers[1]
    assert l1.attn.wqkv.shape == (32, 2 * 128 + 2 * 128, 8192) and l1.attn.wo.shape == (32, 8192, 256)
    up, down = l1.ffn.up, l1.ffn.down
    assert isinstance(up, PackedMxfp4) and (up.k, up.n, up.tk) == (8192, 4096, 1024)
    assert up.data.shape == (256, 1024, 4096) and up.scale.shape == (256, 8, 8, 4096)
    assert down.data.shape == (256, 512, 8192) and down.scale.shape == (256, 4, 8, 8192)
    assert (down.k, down.n, down.tk) == (4096, 8192, 1024)
    assert sp.layers[1].ffn.up.data == P(EXPERT, None, FEATURE)
    assert sp.layers[1].ffn.down.data == P(EXPERT, FEATURE, None)
    assert sp.layers[1].ffn.down.scale == P(EXPERT, FEATURE, None, None)
    assert sp.layers[1].ffn.expert_norm == P() and sp.rope_cos == P()
    assert sp.embed == P(CHIP) and sh.embed.dtype == np.float32 and sh.lm_head.dtype == jax.numpy.bfloat16
    # same tree structure (incl. the static PackedMxfp4 fields)
    assert jax.tree_util.tree_structure(sh) == jax.tree_util.tree_structure(sp, is_leaf=_is_spec)


def test_bytes_per_chip_match_hbm_report():
    """Per-chip bytes of every weight leaf (global bytes / its shard count) == Config.hbm_report weights."""
    for mesh in ((8, 4), (32, 1), (4, 8)):
        cfg = _real(mesh)
        sh, sp = weight_shapes(cfg), weight_specs(cfg)
        sizes = {EXPERT: cfg.me, FEATURE: cfg.mf}
        total = 0
        for s, p in zip(jax.tree_util.tree_leaves(sh), jax.tree_util.tree_leaves(sp, is_leaf=_is_spec)):
            n = 1
            for ax in p:
                for a in (ax if isinstance(ax, tuple) else (ax,)):
                    n *= sizes.get(a, 1)
            total += int(np.prod(s.shape)) * s.dtype.itemsize // n
        rep = cfg.hbm_report()
        assert total == rep["weights_total"] + rep["rope_table"], (mesh, total, rep["weights_total"])


def test_tiny_tree_matches_specs_and_local_view(tiny4):
    cfgd, state = tiny4
    cfg = tiny_config(cfgd)
    hw = host_weights(cfg, state)
    sh = weight_shapes(cfg)
    assert jax.tree_util.tree_structure(hw) == jax.tree_util.tree_structure(sh)
    for a, s in zip(jax.tree_util.tree_leaves(hw), jax.tree_util.tree_leaves(sh)):
        assert tuple(a.shape) == tuple(s.shape) and np.dtype(a.dtype) == np.dtype(s.dtype)
    # local_view squeezes exactly the P(CHIP) leaves and is idempotent
    fake = jax.tree_util.tree_map(lambda s, p: np.zeros((1,) + tuple(s.shape[1:]), s.dtype)
                                  if p == P(CHIP) else np.zeros(s.shape, s.dtype), sh,
                                  weight_specs(cfg), is_leaf=lambda x: isinstance(x, jax.ShapeDtypeStruct))
    lv = local_view(fake)
    assert lv.embed.ndim == 2 and lv.layers[0].attn.wqkv.ndim == 2 and lv.layers[1].ffn.shared_up.ndim == 2
    assert lv.layers[1].ffn.up.data.ndim == 3 and lv.layers[1].ffn.expert_norm.ndim == 2
    lv2 = local_view(lv)
    assert all(a.shape == b.shape for a, b in zip(jax.tree_util.tree_leaves(lv), jax.tree_util.tree_leaves(lv2)))
    assert local_view(lv.layers[1]).ffn.shared_down.ndim == 2


def test_tiny_dict_layer_kinds():
    cfg = tiny_config(tiny_dict(8))
    m = cfg.model
    assert [m.is_local(i) for i in range(8)] == [True, True, True, False, True, True, True, False]
    assert [m.is_moe(i) for i in range(8)] == [False] + [True] * 7
