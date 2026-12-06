"""Track glue2 at the program level: runtime.rope_roll and runtime.router_onehot (each alone and both) flag ON vs OFF
BITWISE on the TINY and SMALL synthetic targets ("stable" checkpoints, 4 layers: dense local, MoE local x2, MoE
global): prefill of 16 lanes (temperatures / top_p mixed), decode b1 / b5 / b16 (permuted lanes) or spec_decode b1 / b5
/ b16 with spec.sampling (the draft rope is neox in production: unchanged), score[32] and check_replicas. Op-level
coverage: tests/model/test_rope_roll.py, tests/model/test_router_onehot.py.
"""
from __future__ import annotations

import dataclasses

import jax
import numpy as np
import pytest

from ergo_tpu.runtime import programs as pg

FLAGS = {"rope_roll": {"rope_roll": True}, "router_onehot": {"router_onehot": True},
         "both": {"rope_roll": True, "router_onehot": True}}


def _target(model: str) -> dict:
    from ergo_tpu.synthetic.configs import SMALL
    from tests.model.helpers import tiny_dict
    return tiny_dict(4) if model == "tiny" else dict(SMALL, num_hidden_layers=4)


def _cfg(model: str, spec: bool):
    from ergo_tpu.config import Config
    from ergo_tpu.synthetic.configs import TINY_RUNTIME
    from tests.spec import spec_harness as H
    from tests.spec.conftest import spec_config
    rt = dict(batch_lanes=16, decode_lane_buckets=(1, 5, 16), sample_candidates_per_chip=4)
    kern = dict(TINY_RUNTIME["kernels"])
    kern.update(H.KERNELS)
    if spec:
        cfg = spec_config(target=_target(model), spec={"k": H.K, "sampling": True}, kernels=kern,
                          local_ring_slack=H.SLACK, **rt)
    else:
        base = dict(TINY_RUNTIME)
        base.update(rt)
        base["kernels"] = kern
        base["local_ring_slack"] = H.SLACK
        cfg = Config.load(_target(model), **base)
    cfg.validate(device_count=32)
    return cfg


def _with(cfg, flags: dict, on: bool):
    return dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, **{k: bool(on and v)
                                                                              for k, v in flags.items()}))


def _bits_eq(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or a.dtype.name == "bfloat16":
        return np.array_equal(a.view(f"u{a.dtype.itemsize}"), b.view(f"u{b.dtype.itemsize}"))
    return np.array_equal(a, b)


def _same(a, b) -> bool:
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(_bits_eq(x, y) for x, y in zip(la, lb))


def _clone(tree):
    return jax.tree.map(lambda a: jax.device_put(np.asarray(a), a.sharding), tree)


SAMPLING = [(0.0, 1.0), (0.8, 0.9), (1.3, 1.0), (0.7, 0.3)]


def _prefill_all(H, progs, cfg, mesh, w):
    st = progs.init_state()
    toks = []
    for lane in range(cfg.runtime.batch_lanes):
        t, p = SAMPLING[lane % 4]
        ids = H.prompt(14 + 2 * lane, off=20 + lane, step=(lane % 5) + 3)
        st, tok, fin, _ = H.prefill(progs, cfg, mesh, w, st, ids, lane, max_new=100, temperature=t, top_p=p,
                                    seed=1000 + lane, thinking_open=lane % 3 == 2)
        toks.append((tok, fin))
    return st, toks


def _decode(progs, cfg, mesh, w, st0, b, lanes, spec, calls=2):
    st = _clone(st0)
    outs = []
    for _ in range(calls):
        if spec:
            inp = pg.make_spec_decode_input(mesh, cfg, lanes=lanes, n_rounds=cfg.spec.rounds_per_call)
            st, o = progs.spec_decode[b](w, st, inp)
        else:
            inp = pg.make_decode_input(mesh, cfg, lanes=lanes, n_steps=cfg.runtime.decode_steps_per_call)
            st, o = progs.decode[b](w, st, inp)
        outs.append(jax.tree.map(np.asarray, o))
    return outs, jax.tree.map(np.asarray, st)


def _score(progs, mesh, w, st0):
    ids = [int(x) for x in np.random.default_rng(9).integers(3, 500, 30)]
    inp, tg = pg.make_prefill_input(mesh, cp=32, lane=3, tokens=ids, start=0, n_valid=len(ids), finalize=True,
                                    max_new=1, temperature=0.0, top_p=1.0, seed=0, thinking_open=False,
                                    targets=ids[1:] + [5])
    st, so = progs.score[32](w, _clone(st0), inp, tg)
    return jax.tree.map(np.asarray, so), jax.tree.map(np.asarray, st)


@pytest.fixture(scope="module")
def states(tmp_path_factory):
    from ergo_tpu.reference.naive import load_state, read_safetensors
    from ergo_tpu.synthetic.make_ckpt import draft_config_dict, make_checkpoint, make_draft_checkpoint
    out = {}

    def get(model: str):
        if model not in out:
            td = tmp_path_factory.mktemp(f"g2_{model}_t")
            make_checkpoint(str(td), _target(model), seed=0, profile="stable")
            dd = tmp_path_factory.mktemp(f"g2_{model}_d")
            make_draft_checkpoint(dd, draft_config_dict(_target(model)), 2024)
            out[model] = (load_state(str(td))[1], read_safetensors(dd / "model.safetensors"))
        return out[model]
    return get


@pytest.mark.slow
@pytest.mark.parametrize("flag", list(FLAGS))
@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("model", ["tiny", "small"])
def test_programs_bitwise_flag_on_vs_off(states, model, spec, flag):
    from tests.model.helpers import make_mesh
    from tests.spec import spec_harness as H
    cfg = _cfg(model, spec)
    flags = FLAGS[flag]
    mesh = make_mesh(cfg)
    tstate, dstate = states(model)
    w = H.weights(cfg, mesh, tstate, dstate if spec else None)
    special = H.special_mask(cfg)
    progs = {on: pg.build_programs(_with(cfg, flags, on), mesh, special, admit=False) for on in (False, True)}
    pre = {on: _prefill_all(H, progs[on], _with(cfg, flags, on), mesh, w) for on in (False, True)}
    assert pre[False][1] == pre[True][1]
    assert _same(jax.tree.map(np.asarray, pre[False][0]), jax.tree.map(np.asarray, pre[True][0])), "prefill"
    perm = [int(x) for x in np.random.default_rng(5).permutation(16)]
    for b, lanes in {1: [6], 5: perm[:5], 16: perm}.items():
        r = {on: _decode(progs[on], _with(cfg, flags, on), mesh, w, pre[False][0], b, lanes, spec)
             for on in (False, True)}
        assert all(bool(o.health) for o in r[False][0])
        assert sum(int(o.counts.sum()) for o in r[False][0]) >= b * 4, b
        assert _same(r[False], r[True]), f"{'spec_decode' if spec else 'decode'}[{b}]: {flags} changed bits"
    sc = {on: _score(progs[on], mesh, w, pre[False][0]) for on in (False, True)}
    assert np.isfinite(sc[False][0].target_logprob).all()
    assert _same(sc[False], sc[True]), f"score[32]: {flags} changed bits"
    if not spec:
        cr = {on: jax.tree.map(np.asarray, progs[on].check_replicas(w, _clone(pre[False][0]))) for on in (False, True)}
        assert _same(cr[False], cr[True]), f"check_replicas: {flags} changed bits"
