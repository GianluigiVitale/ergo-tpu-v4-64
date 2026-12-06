"""PLAN B2 / PX2 / S0: the optional `route_taps` of model/forward.py.

- Production programs never pass it: their StableHLO is identical to the programs built from the committed (HEAD)
  forward.py and to an explicit `route_taps=None` call (DR#7: a diagnostic hook must not change the executable).
- With a dict passed, the residual is bit-identical to the untapped program and every MoE layer reports its top-K
  expert ids + the sel[K-1] - sel[K] margin (agreement with the oracle's ids: tests/integration/test_gates.py).
"""
from __future__ import annotations

import subprocess
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.cache import kv as kvc
from ergo_tpu.model import forward as fwd
from ergo_tpu.model.layers import all_gather_chip
from tests.model.helpers import _wspec, build_weights, make_mesh, tiny_config

ROOT = Path(__file__).resolve().parents[2]


def _prog(cfg, mesh, mode: str):
    """mode: "omitted" (no kwarg), "none" (route_taps=None), "tapped" (route_taps={})."""
    def body(w, kv, ids, n_valid):
        h = fwd.embed_prefill(cfg, w, ids)
        kw = {} if mode == "omitted" else {"route_taps": None if mode == "none" else {}}
        rt = kw.get("route_taps")
        kv, h = fwd.decoder_layers_prefill(cfg, w, kv, h, jnp.int32(0), jnp.int32(0), n_valid, **kw)
        return kv, all_gather_chip(h, axis=0), (rt if rt is not None else {})

    kspec = kvc.kv_specs(cfg)
    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(_wspec(cfg), kspec, P(), P()),
                                 out_specs=(kspec, P(), P()), check_vma=False))


@pytest.fixture(scope="module")
def setup(tiny4):
    cfg_d, state = tiny4
    cfg = tiny_config(cfg_d)
    mesh = make_mesh(cfg)
    w = build_weights(cfg, mesh, state)
    return cfg, mesh, w


def _abstract(cfg, mesh, cp):
    from ergo_tpu.runtime.gates import abstract_program_args
    return abstract_program_args(cfg, mesh, cp)


def test_route_taps_none_and_omitted_lower_identically(setup):
    cfg, mesh, _ = setup
    cp = cfg.runtime.prefill_chunks[0]
    w, st, _inp = _abstract(cfg, mesh, cp)
    args = (w, st.kv, jax.ShapeDtypeStruct((cp,), np.int32), jax.ShapeDtypeStruct((), np.int32))
    a = _prog(cfg, mesh, "omitted").lower(*args).as_text()
    b = _prog(cfg, mesh, "none").lower(*args).as_text()
    c = _prog(cfg, mesh, "tapped").lower(*args).as_text()
    assert a == b
    assert c != a          # the tapped program is a different executable (diagnostic only)


def _head_forward_module():
    """forward.py as committed at HEAD (read-only `git show`), as a module object; None if git is unavailable."""
    try:
        src = subprocess.run(["git", "show", "HEAD:ergo_tpu/model/forward.py"], cwd=ROOT, capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if src.returncode != 0:
        return None
    mod = types.ModuleType("ergo_tpu.model._forward_head")
    exec(compile(src.stdout, "forward_head.py", "exec"), mod.__dict__)  # noqa: S102  (our own committed file)
    return mod


def test_production_programs_hlo_identical_to_head_forward(setup):
    """The production prefill / decode / score programs lower to the same StableHLO with this forward.py as with
    the committed one (route_taps is static None there)."""
    from ergo_tpu.model import weights
    from ergo_tpu.runtime import programs as pg
    head = _head_forward_module()
    if head is None:
        pytest.skip("git show HEAD:ergo_tpu/model/forward.py unavailable")
    cfg, mesh, _ = setup
    mask = np.zeros(cfg.model.vocab_size, bool)
    ns = types.SimpleNamespace(weight_specs=weights.weight_specs, local_view=weights.local_view,
                               **{n: getattr(head, n) for n in pg.FORWARD_FNS})
    new = pg.build_programs(cfg, mesh, mask, admit=False)
    old = pg.build_programs(cfg, mesh, mask, model=ns, admit=False)
    cp = cfg.runtime.prefill_chunks[0]
    w, st, inp = _abstract(cfg, mesh, cp)
    b = cfg.runtime.decode_lane_buckets[0]
    tg = pg._sds(mesh, (cp,), np.int32)
    pairs = {
        "prefill": (new.prefill[cp].lower(w, st, inp), old.prefill[cp].lower(w, st, inp)),
        "decode": (new.decode[b].lower(w, st, pg.abstract_decode_input(cfg, mesh, b)),
                   old.decode[b].lower(w, st, pg.abstract_decode_input(cfg, mesh, b))),
        "score": (new.score[cp].lower(w, st, inp, tg), old.score[cp].lower(w, st, inp, tg)),
    }
    for name, (x, y) in pairs.items():
        assert x.as_text() == y.as_text(), f"{name}: production HLO changed by forward.py"


def test_tapped_residual_bit_identical_and_router_taps_sane(setup):
    cfg, mesh, w = setup
    cp = cfg.runtime.prefill_chunks[0]
    n = min(cp, 24)
    rng = np.random.default_rng(0)
    ids = np.zeros((cp,), np.int32)
    ids[:n] = rng.integers(20, cfg.model.vocab_size, n)
    kv0 = kvc.init_kv(cfg, mesh)
    _, h0, _ = _prog(cfg, mesh, "omitted")(w, kv0, jnp.asarray(ids), jnp.int32(n))
    kv1 = kvc.init_kv(cfg, mesh)
    _, h1, rt = _prog(cfg, mesh, "tapped")(w, kv1, jnp.asarray(ids), jnp.int32(n))
    h0, h1 = np.asarray(h0), np.asarray(h1)
    assert np.array_equal(h0.view(np.uint32), h1.view(np.uint32))      # taps never change the values (DR#7)
    moe = [i for i in range(cfg.num_layers) if cfg.model.is_moe(i)]
    assert sorted(int(i) for i in rt) == moe
    K, E = cfg.model.num_experts_per_tok, cfg.model.num_experts
    for i in moe:
        idx, margin = np.asarray(rt[i]["idx"]), np.asarray(rt[i]["margin"])
        assert idx.shape == (cp, K) and margin.shape == (cp,)
        assert idx.min() >= 0 and idx.max() < E
        assert all(len(set(r)) == K for r in idx[:n].tolist())
        assert (margin[:n] >= 0).all() and np.isfinite(margin[:n]).all()


def test_route_tap_matches_moe_route():
    """route_tap's ids equal moe.route's (same selection math, ties -> lower index), incl. an exact tie."""
    from ergo_tpu.model import moe
    from tests.model.helpers import tiny_dict
    cfg = tiny_config(tiny_dict(4))
    H, E = cfg.model.hidden_size, cfg.model.num_experts
    rng = np.random.default_rng(1)
    xf = jnp.asarray(rng.standard_normal((16, H)), jnp.bfloat16)
    gk = jnp.asarray(rng.standard_normal((H, E)) * 0.05, jnp.bfloat16)
    gk = gk.at[:, 1].set(gk[:, 0])                     # experts 0 and 1 tie exactly
    bias = jnp.zeros((E,), jnp.float32)
    mw = types.SimpleNamespace(gate_kernel=gk, router_bias=bias)
    t = fwd.route_tap(cfg, mw, xf)
    idx, _ = moe.route(cfg, gk, bias, xf)
    assert np.array_equal(np.asarray(t["idx"]), np.asarray(idx))
    assert (np.asarray(t["margin"]) >= 0).all()
