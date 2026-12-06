"""Track mxfp8-rs1: gate:mxfp8_probe end to end on the TINY stack (CPU, Pallas MoE in interpret mode, (8, 4) mesh).

- Sound probe on CPU: every arm (production = bundle on, input kernel off, row gather off) decodes the same tokens
  (plain and probe programs), every captured kernel qdq (xk) and XLA qdq (xx) equals the exact numpy MXFP8 qdq of the
  captured xf, the per-layer checksums agree across arms, the host checksums of the captured arrays equal the device
  ones, the host comparator's self-test flags a 1-ulp flip; npz + optimized-HLO dumps written; diagnosis
  "no_divergence".
- Must-FAIL: a 1-ulp error injected into ONE element of the Pallas qdq output (resp. the XLA qdq) is flagged
  (kernel_inexact / xla_qdq_inexact with the first mismatch at the injected element), and the cross-arm divergence
  starts at the qdq the production program used ("xq") with xf equal before it.
- Production programs unchanged by the probe plumbing: covered by tests/spec/test_spec_hlo_identity.py (goldens).
CPU numbers are not TPU evidence."""
from __future__ import annotations

import gzip
import json

import jax.numpy as jnp
import numpy as np
import pytest

PROMPTS = [[5, 17, 99, 3, 250, 41, 7, 8, 120, 33, 64], [9, 1, 77, 300, 12, 6, 6, 41]]


def _mod():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("mxfp8_probe")


@pytest.fixture(scope="module")
def pstack(tmp_path_factory):
    from ergo_tpu.config import Config
    from ergo_tpu.loader.load import load_weights
    from ergo_tpu.loader.source import LocalFileSource
    from ergo_tpu.reference.naive import default_special_ids
    from ergo_tpu.runtime.engine import Executor
    from ergo_tpu.runtime.programs import build_programs
    from ergo_tpu.synthetic.configs import TINY, TINY_RUNTIME
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    from tests.integration.e2e_parity import kernels
    from tests.runtime.conftest import fake_mesh
    cfg_d = dict(TINY, num_hidden_layers=3, shared_intermediate_size=TINY["hidden_size"])
    ckpt = make_checkpoint(tmp_path_factory.mktemp("probe_ckpt"), cfg_d, seed=0, profile="stable")
    cfg = Config.load(cfg_d, **dict(TINY_RUNTIME, kernels=kernels("pallas")))
    assert cfg.runtime.mxfp8_input_kernel and cfg.runtime.moe_row_gather and cfg.runtime.mxfp8_act
    mesh = fake_mesh(cfg)
    src = LocalFileSource(ckpt)
    w = load_weights(cfg, mesh, src)
    special = np.zeros(cfg.model.vocab_size, bool)
    special[list(default_special_ids(cfg.model.vocab_size))] = True
    progs = build_programs(cfg, mesh, special)
    ex = Executor(cfg, mesh, progs, w)
    return dict(cfg=cfg, mesh=mesh, weights=w, programs=progs, executor=ex, rank=0, num_processes=1,
                receipt=None, source=src, tokenizer=None, mask=special, channel=None, cfg_d=cfg_d)


def _ctx(st, tmp_path, gate):
    run = {"run_id": "t", "model": {"config": st["cfg_d"], "verify": "standard"}, "gate": gate,
           "paths": {"root": str(tmp_path), "run_dir": str(tmp_path / "run")}}
    return dict({k: v for k, v in st.items() if k != "cfg_d"}, run=run)


GATE = {"prompts": PROMPTS, "n_prompts": 2, "n_new": 4, "b": 4}


def test_spec_resolution_and_static_checks(pstack):
    mod = _mod()
    rt = pstack["cfg"].runtime
    sp = mod.check_static(rt, dict(GATE))
    assert sp["variants"] == [{"mxfp8_input_kernel": False}, {"moe_row_gather": False}]
    assert sp["steps_per_call"] == 1 and sp["prefill"] == "production" and sp["dump_hlo"] == "plain"
    for bad in ({"b": 3}, {"variants": [{}]}, {"variants": [{"batch_lanes": 8}]}, {"steps_per_call": 99},
                {"prefill": "x"}, {"n_new": 1}, {"variants": [{"no_such_flag": 1}]}):
        with pytest.raises(ValueError):
            mod.check_static(rt, dict(GATE, **bad))
    keys = mod.startup_programs(pstack["cfg"], dict(GATE))
    assert ["decode", 4] in keys and ["prefill", 32] in keys
    with pytest.raises(ValueError):
        mod.preflight({"gate": dict(GATE), "spec": {"enabled": True}, "runtime": {}})


def test_host_helpers():
    import ml_dtypes

    from ergo_tpu.runtime import mxfp8_probe as qp
    mod = _mod()
    rng = np.random.default_rng(0)
    xf = (rng.standard_normal((2, 3, 64)) * 3).astype(ml_dtypes.bfloat16)
    ref = mod.ref_qdq_bf16(xf)
    assert mod.qdq_check(xf, ref, [0, 1, 2], step=0, layers=[1, 2])["n"] == 0
    st = mod.self_test(xf, ref, [1, 2])
    assert st == {"base": 0, "flipped": 1, "ok": True}
    bad = np.array(ref, copy=True)
    bad.view(np.uint16)[1, 2, 5] ^= np.uint16(1)
    q = mod.qdq_check(xf, bad, [0, 1, 2], step=3, layers=[1, 2])
    assert q["n"] == 1 and q["first"]["layer"] == 2 and q["first"]["row"] == 2 and q["first"]["col"] == 5
    assert mod.qdq_check(xf, bad, [0, 1], step=3, layers=[1, 2])["n"] == 0       # dead row ignored
    # device row checksum == host reference; one-element change moves it
    import jax
    x = jnp.asarray(xf[0])
    dev = np.asarray(jax.jit(qp.row_checksum)(x))
    assert np.array_equal(dev, qp.row_checksum_np(xf[0]))
    assert not np.array_equal(qp.row_checksum_np(bad[1]), qp.row_checksum_np(ref[1]))
    assert mod.tokens_diff([[1, 2, 3], [4, 5]], [[1, 9, 3], [4, 5]]) == {"equal": False, "rows_first_diff": {0: 1}}


def test_collect_names_the_probe_files():
    from ergo_tpu.launcher.collect import probe_files
    res = {"hlo": {"plain.prod": {"path": "/r/run/mxfp8_probe_hlo/decode_b16.prod.hlo.txt.gz"},
                   "plain.v1": {"error": "as_text: x"}, "bad": {"path": "/r/x/../evil name"}}}
    assert probe_files(res) == ["mxfp8_probe.npz", "mxfp8_probe_hlo/decode_b16.prod.hlo.txt.gz"]
    assert probe_files(None) == ["mxfp8_probe.npz"]


def _run(st, tmp_path, gate):
    from ergo_tpu.runtime import gates as G
    r = _mod().run_gate(_ctx(st, tmp_path, gate))
    G._reset(st["executor"])
    return r


@pytest.mark.slow
def test_probe_gate_tiny_sound(pstack, tmp_path):
    r = _run(pstack, tmp_path, dict(GATE))
    assert r["status"] == "PASS" and r["ok"] is True, (r.get("fail_reasons"), r.get("invalid_reasons"))
    assert r["health"] and r["n_compared"] == r["n_expected"] > 0
    assert set(r["arms"]) == {"prod", "v1", "v2"} and r["flags"]["v1"]["mxfp8_input_kernel"] is False
    assert all(d["equal"] for d in r["plain_repro"].values())
    assert all(d["equal"] for d in r["transparency"].values())
    assert all(d["equal"] for d in r["probe_repro"].values())
    for arm, sides in r["qdq_exact"].items():
        assert set(sides) == {"xk", "xx"}, arm                                  # probe_other: both sides everywhere
        assert all(s["n"] == 0 and s["steps"] == 3 for s in sides.values()), (arm, sides)
    assert all(d["equal"] and d["steps"] == 3 for d in r["divergence"].values())
    assert all(d["equal"] for d in r["divergence_between_variants"].values())
    assert r["self_test"]["ok"] and r["diagnosis"] == "no_divergence"
    with np.load(r["npz"]) as z:
        assert z["prod.ck"].shape == (3, r["moe_layers"], 11, 4) and z["prod.ckc"].shape[-1] == 4 * r["chips"]
        assert np.array_equal(z["prod.ck"], z["v1.ck"]) and np.array_equal(z["prod.ckc"], z["v2.ckc"])
        for n in ("prod", "v1", "v2"):          # every tensor captured (route_psum combine) in every layer and step
            assert (z[f"{n}.ck"] != 0).any(axis=-1).all() and (z[f"{n}.ckc"] != 0).any(axis=-1).all(), n
        assert "prod.full.s0.xk" in z.files
    for k in ("plain.prod", "plain.v1", "plain.v2"):
        h = r["hlo"][k]
        assert h["bytes"] > 0 and "HloModule" in gzip.decompress(open(h["path"], "rb").read()).decode()[:200]
    assert r["hlo"]["plain.prod"]["sha256"] != r["hlo"]["plain.v1"]["sha256"]
    json.dumps(r)


def _flip_one(x):
    """+1 ulp (bit 0) of element [0, 0]."""
    from jax import lax
    assert x.dtype == jnp.bfloat16
    b = lax.bitcast_convert_type(x, jnp.uint16)
    return lax.bitcast_convert_type(b.at[0, 0].set(b[0, 0] ^ jnp.uint16(1)), jnp.bfloat16)


@pytest.mark.slow
@pytest.mark.parametrize("side", ["kernel", "xla"])
def test_probe_flags_one_ulp_qdq_error(pstack, tmp_path, monkeypatch, side):
    from ergo_tpu.kernels.mxfp4 import qdq as mx_qdq
    from ergo_tpu.model import moe as M
    if side == "kernel":
        orig = mx_qdq.mxfp8_qdq_rows
        monkeypatch.setattr(mx_qdq, "mxfp8_qdq_rows", lambda x, **kw: _flip_one(orig(x, **kw)))
    else:
        orig = M.mxfp8_qdq
        monkeypatch.setattr(M, "mxfp8_qdq", lambda x, impl="int": _flip_one(orig(x, impl)) if x.ndim == 2
                            else orig(x, impl))
    r = _run(pstack, tmp_path, dict(GATE, plain=False, variants=[{"mxfp8_input_kernel": False}]))
    assert r["ok"] is True, r.get("fail_reasons")
    want, clean = ("xk", "xx") if side == "kernel" else ("xx", "xk")
    for arm in ("prod", "v1"):
        q = r["qdq_exact"][arm]
        assert q[clean]["n"] == 0
        assert q[want]["n"] == q[want]["steps"] * r["moe_layers"], q[want]      # one element per layer per step
        assert q[want]["first"]["row"] == 0 and q[want]["first"]["col"] == 0 and q[want]["first"]["step"] == 0
    assert r["diagnosis"] == ("kernel_inexact" if side == "kernel" else "xla_qdq_inexact")
    f = r["divergence"]["v1"]["first"]
    assert f["step"] == 0 and f["tensor"] == "xq" and f["rows"] == [0], f
    assert {"xf", "idx", "wt"} <= set(f["equal_before_in_layer"])
