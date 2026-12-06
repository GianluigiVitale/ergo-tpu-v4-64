"""SPEC-DECODE §2: target hidden-state taps of model/forward.py (`tap_layers`).

- Spec off: tap_layers=() is the production default, and the golden-hash gate in test_spec_hlo_identity.py pins the
  production programs' text; here only "tapped != untapped" (the lowering can tell the programs apart).
- With taps, kv and h are bitwise those of the untapped program; tap id L == the vLLM aux state of DSpark id L, built
  from vLLM's own rule (eagle3_utils.get_eagle3_aux_layers_from_config: A = L + 1 for dflash_config.target_layer_ids;
  Ergo model l.155-159: aux of layer A = residual ENTERING layer A) == bf16 of the debug hook's output of layer
  A - 1 = L (decode: replicated rows; prefill: token-sharded rows). Must-FAIL mutant: the pre-fix offset (residual
  entering layer L = output of L-1) must differ.
- Wiring: the token-sharded prefill taps feed spec/draft.py's prefill context path inside the same program and
  give the fp32 reference's context K/V (draft_ref.context_from_taps on the gathered taps), every chip block.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu.cache import draft_kv as dkvm
from ergo_tpu.cache import kv as kvc
from ergo_tpu.config import CHIP
from ergo_tpu.model import forward as fwd
from ergo_tpu.spec import draft as SD
from ergo_tpu.spec import draft_ref as R
from ergo_tpu.synthetic.configs import TINY_RUNTIME
from tests.model.conftest import _ckpt
from tests.model.helpers import _wspec, build_weights, make_mesh, tiny_config
from tests.spec.draft_harness import rel

TAPS = (1, 3)
BF = R.BF16


@pytest.fixture(scope="module")
def tiny4_setup(tmp_path_factory):
    cfg_d, state = _ckpt(tmp_path_factory, 4, 1234)
    cfg = tiny_config(cfg_d)
    mesh = make_mesh(cfg)
    return cfg, mesh, build_weights(cfg, mesh, state)


def _decode_prog(cfg, mesh, mode):
    """mode: "omitted" (no tap_layers: production) | "tapped" (TAPS, + the debug `taps=` hook)."""
    def body(w, kv, ids, lanes, pos, live):
        h = fwd.embed_decode(cfg, w, ids)
        if mode == "omitted":
            kv, h = fwd.decoder_layers_decode(cfg, w, kv, h, lanes, pos, live)
            return kv, h, h[:, :0], []
        hook = []
        kv, h, aux = fwd.decoder_layers_decode(cfg, w, kv, h, lanes, pos, live, taps=hook, tap_layers=TAPS)
        return kv, h, aux, hook
    ks = kvc.kv_specs(cfg)
    n = cfg.num_layers if mode == "tapped" else 0
    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(_wspec(cfg), ks, P(), P(), P(), P()),
                                 out_specs=(ks, P(), P(), [P()] * n), check_vma=False))


def _prefill_prog(cfg, mesh, mode):
    def body(w, kv, ids, n_valid):
        h = fwd.embed_prefill(cfg, w, ids)
        z = jnp.int32(0)
        if mode == "omitted":
            kv, h = fwd.decoder_layers_prefill(cfg, w, kv, h, z, z, n_valid)
            return kv, h, h[:, :0], []
        hook = []
        kv, h, aux = fwd.decoder_layers_prefill(cfg, w, kv, h, z, z, n_valid, taps=hook, tap_layers=TAPS)
        return kv, h, aux, hook
    ks = kvc.kv_specs(cfg)
    n = cfg.num_layers if mode == "tapped" else 0
    return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(_wspec(cfg), ks, P(), P()),
                                 out_specs=(ks, P(CHIP), P(CHIP), [P(CHIP)] * n), check_vma=False))


def _bytes(x):
    return np.ascontiguousarray(np.asarray(x)).view(np.uint8).tobytes()


def test_tapped_program_lowers_differently(tiny4_setup):
    cfg, mesh, _ = tiny4_setup
    from ergo_tpu.runtime.gates import abstract_program_args
    cp = cfg.runtime.prefill_chunks[0]
    w, st, _ = abstract_program_args(cfg, mesh, cp)
    sds = jax.ShapeDtypeStruct
    dargs = (w, st.kv, sds((2,), np.int32), sds((2,), np.int32), sds((2,), np.int32), sds((2,), np.bool_))
    pargs = (w, st.kv, sds((cp,), np.int32), sds((), np.int32))
    for prog, args in ((_decode_prog, dargs), (_prefill_prog, pargs)):
        a = prog(cfg, mesh, "omitted").lower(*args).as_text()
        assert prog(cfg, mesh, "tapped").lower(*args).as_text() != a          # the gate can tell programs apart


def test_tap_layers_validation(tiny4_setup):
    cfg = tiny4_setup[0]
    assert fwd.check_tap_layers(cfg, ()) == () and fwd.check_tap_layers(cfg, [1, 3]) == (1, 3)
    assert fwd.check_tap_layers(cfg, (0, 3)) == (0, 3)               # output of layer 0 .. of the last layer
    for bad in ((3, 1), (-1, 2), (1, 4), (2, 2)):
        with pytest.raises(ValueError, match="tap_layers"):
            fwd.check_tap_layers(cfg, bad)


def vllm_aux_layers(draft_hf: dict) -> tuple[int, ...]:
    """vLLM's aux layer ids of a DSpark/DFlash draft config (eagle3_utils.get_eagle3_aux_layers_from_config, main,
    fetched 2026-12-03): explicit `eagle_aux_hidden_state_layer_ids` as is, else dflash_config.target_layer_ids + 1
    ("Add 1 to convert DFlash's aux layer id semantics"), else dspark_target_layer_ids + 1 (deepseek_v41 exempt),
    else top-level target_layer_ids + 1."""
    ids = draft_hf.get("eagle_aux_hidden_state_layer_ids")
    if ids:
        return tuple(ids)
    dfc = draft_hf.get("dflash_config") or {}
    if dfc.get("target_layer_ids"):
        return tuple(i + 1 for i in dfc["target_layer_ids"])
    if draft_hf.get("dspark_target_layer_ids"):
        off = 0 if draft_hf.get("model_type") == "deepseek_v41" else 1
        return tuple(i + off for i in draft_hf["dspark_target_layer_ids"])
    return tuple(i + 1 for i in draft_hf.get("target_layer_ids") or ())


def vllm_aux_state(hook, A):
    """Ergo vLLM model l.155-159: the aux state of layer A is the residual ENTERING layer A = output of layer A - 1."""
    return np.asarray(hook[A - 1])


def test_vllm_aux_rule_on_the_real_draft_config():
    """The staged Ergo-dspark config: vLLM captures the residual entering layers 2/17/32/47/62 (= outputs of the
    DSpark ids 1/16/31/46/61); our tap ids are the DSpark ids (output of layer id)."""
    import json
    from tests.spec.test_spec_config import FIX
    hf = json.loads((FIX / "config.json").read_text())
    assert "eagle_aux_hidden_state_layer_ids" not in hf
    assert hf["dflash_config"]["target_layer_ids"] == [1, 16, 31, 46, 61]
    assert vllm_aux_layers(hf) == (2, 17, 32, 47, 62)
    assert vllm_aux_layers({"dflash_config": {"target_layer_ids": TAPS}}) == tuple(L + 1 for L in TAPS)


def _check_taps(aux, hook, H):
    n = 0
    for j, A in enumerate(vllm_aux_layers({"dflash_config": {"target_layer_ids": TAPS}})):
        L = TAPS[j]
        got = aux[:, j * H:(j + 1) * H]
        assert got.dtype == jnp.bfloat16
        want = vllm_aux_state(hook, A).astype(BF)                    # vLLM: residual entering layer L + 1
        assert _bytes(got) == _bytes(want), L
        old = np.asarray(hook[L - 1]).astype(BF)                      # must-FAIL mutant: the pre-fix offset
        assert _bytes(got) != _bytes(old), L
        n += got.size
    return n


def test_decode_taps_are_the_vllm_aux_states(tiny4_setup):
    cfg, mesh, w = tiny4_setup
    H = cfg.model.hidden_size
    a = lambda x, dt: jnp.asarray(np.asarray(x, dt))                  # noqa: E731
    args = (a([5, 77], np.int32), a([1, 3], np.int32), a([0, 9], np.int32), a([True, True], bool))
    kv0, h0, _, _ = _decode_prog(cfg, mesh, "omitted")(w, kvc.init_kv(cfg, mesh), *args)
    kv1, h1, aux, hook = _decode_prog(cfg, mesh, "tapped")(w, kvc.init_kv(cfg, mesh), *args)
    assert _bytes(h0) == _bytes(h1)
    assert all(_bytes(x) == _bytes(y) for x, y in zip(jax.tree_util.tree_leaves(kv0), jax.tree_util.tree_leaves(kv1)))
    aux = np.asarray(aux)
    assert aux.shape == (2, len(TAPS) * H)
    assert _check_taps(aux, hook, H) == 2 * len(TAPS) * H


def test_prefill_taps_are_token_sharded_residuals(tiny4_setup):
    cfg, mesh, w = tiny4_setup
    H, cp = cfg.model.hidden_size, cfg.runtime.prefill_chunks[0]
    ids = jnp.asarray(np.random.default_rng(3).integers(0, cfg.model.vocab_size, cp), jnp.int32)
    kv0, h0, _, _ = _prefill_prog(cfg, mesh, "omitted")(w, kvc.init_kv(cfg, mesh), ids, jnp.int32(cp - 5))
    kv1, h1, aux, hook = _prefill_prog(cfg, mesh, "tapped")(w, kvc.init_kv(cfg, mesh), ids, jnp.int32(cp - 5))
    assert _bytes(h0) == _bytes(h1)
    assert all(_bytes(x) == _bytes(y) for x, y in zip(jax.tree_util.tree_leaves(kv0), jax.tree_util.tree_leaves(kv1)))
    aux = np.asarray(aux)                                             # out P(CHIP) on rows: global token order
    assert aux.shape == (cp, len(TAPS) * H)
    assert _check_taps(aux, hook, H) == cp * len(TAPS) * H


# ------------------------------------------------------------------------------------------------ taps -> draft context
@pytest.fixture(scope="module")
def tiny8_spec(tmp_path_factory, tiny_draft):
    from ergo_tpu.loader import draft as LD
    from tests.spec.conftest import spec_config
    d, _, dstate = tiny_draft
    cfg_d, state = _ckpt(tmp_path_factory, 8, 4321)
    kern = dict(TINY_RUNTIME["kernels"], moe="xla", attn_decode="xla", attn_prefill="xla")
    cfg = spec_config((8, 4), target=cfg_d, kernels=kern)
    cfg.validate(device_count=32)
    mesh = make_mesh(cfg)
    rcfg, p = R.load_draft(d)
    return cfg, mesh, build_weights(cfg, mesh, state), LD.draft_from_state_dict(cfg, mesh, dstate), rcfg, p


def test_prefill_taps_feed_the_draft_context(tiny8_spec):
    """Target prefill (2 chunks, last one partial) with the spec taps -> spec/draft.py prefill context in the same
    program; every chip's cache block == the fp32 reference on the gathered taps (f32 mode, <= 1e-5 rel)."""
    from ergo_tpu.model.draft_weights import draft_weight_specs
    cfg, mesh, w, dw, rcfg, p = tiny8_spec
    ids_tap = cfg.spec.target_layer_ids
    cp = cfg.runtime.prefill_chunks[0]

    def body(w, dw, kv, dkv, ids, start, n_valid):
        h = fwd.embed_prefill(cfg, w, ids)
        kv, h, aux = fwd.decoder_layers_prefill(cfg, w, kv, h, jnp.int32(0), start, n_valid, tap_layers=ids_tap)
        dkv = SD.context_update_prefill(cfg, dw, (w.rope_cos, w.rope_sin), dkv, aux, jnp.int32(0), start, n_valid,
                                        mode="f32")
        return kv, dkv, aux
    ks, dks = kvc.kv_specs(cfg), dkvm.draft_kv_specs(cfg)
    prog = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(_wspec(cfg), draft_weight_specs(cfg), ks, dks, P(), P(),
                                                            P()),
                                 out_specs=(ks, dks, P(CHIP)), check_vma=False))
    n_tok = cp + 9
    toks = np.random.default_rng(8).integers(0, cfg.model.vocab_size, 2 * cp)
    kv, dkv = kvc.init_kv(cfg, mesh), dkvm.init_draft_kv(cfg, mesh, jnp.float32)
    taps = []
    for c0 in (0, cp):
        nv = min(cp, n_tok - c0)
        kv, dkv, aux = prog(w, dw, kv, dkv, jnp.asarray(toks[c0:c0 + cp], jnp.int32), jnp.int32(c0), jnp.int32(nv))
        taps.append(np.asarray(aux)[:nv])
    taps = np.concatenate(taps).astype(np.float32)
    K, V = R.context_from_taps(p, rcfg, taps, np.arange(n_tok))
    n = 0
    for i in range(rcfg.num_hidden_layers):
        gk, gv = np.asarray(dkv.k[i]), np.asarray(dkv.v[i])
        for c in range(cfg.chips):
            kvh = cfg.draft_kv_head_of_chip(c)
            assert rel(gk[c, 0, :n_tok], K[i, :, kvh]) <= 1e-5 and rel(gv[c, 0, :n_tok], V[i, :, kvh]) <= 1e-5
            assert not np.any(gk[c, 0, n_tok:]) and not np.any(gk[c, 1:])        # pad rows / other lanes untouched
            n += 1
    assert n == rcfg.num_hidden_layers * cfg.chips
