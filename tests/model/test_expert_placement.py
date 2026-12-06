"""Track expert-balance: RuntimeConfig.expert_placement (ergo_tpu/placement.py) is math-preserving on CPU.

- The router, route weights and expert output norm stay logical; the loader stores expert slot_expert[s] at slot s and
  moe._ownership maps router ids to slots. So every route runs the same kernel on the same bytes.
- Decode, route_psum combine (production): BITWISE equal to the identity layout for any permutation, at b = 1/5/8/16,
  Pallas interpret and XLA backends, meshes (8,4) and (4,8); whole-model decode logits bitwise over 3 steps.
- Prefill (and decode "scatter"): bitwise for permutations INSIDE each expert row; across rows the per-chip route sum
  before the cross-chip psum is re-associated (f32, <= K terms), so only rounding-level differences are allowed
  (L3/L4 re-gate on TPU, DR#22). Routing (top-K ids) stays bitwise.
- Must-FAIL mutants: a wrong remap (slot_expert used where its inverse is needed) and the remap without the loader
  permutation both change the decode output.
- Config validation fails closed (not a permutation, wrong E_loc for the mesh, a dense layer).
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from ergo_tpu import placement as xplace
from ergo_tpu.cache import kv as kvc
from ergo_tpu.config import CHIP
from ergo_tpu.model import moe as M
from ergo_tpu.model.weights import local_view, weight_specs
from ergo_tpu.synthetic.configs import TINY
from tests.model.helpers import build_weights, make_mesh, prefill_chunks, run_decode, run_prefill, tiny_config

T = 32
BS = (1, 5, 8, 16)
TINY48 = dict(TINY, hidden_size=1024, moe_intermediate_size=1024, intermediate_size=1024, num_hidden_layers=4)


def _moe_layers(cfgd):
    return [i for i in range(cfgd["num_hidden_layers"]) if i >= cfgd.get("num_dense_blocks", 1)]


def perm_slots(E: int, rows: int, layers, *, seed: int, within_row: bool = False) -> dict:
    """{layer: slot_expert}: a random permutation per layer; within_row keeps every expert on its identity row.
    Cross-row perms are rejected until they are not involutions and move experts between rows (mutant power)."""
    rng = np.random.default_rng(seed)
    epr = E // rows
    out = {}
    for x in layers:
        while True:
            if within_row:
                se = np.concatenate([r * epr + rng.permutation(epr) for r in range(rows)])
            else:
                se = rng.permutation(E)
            inv = np.argsort(se)
            moved_rows = np.any(se // epr != np.arange(E) // epr)
            if not np.array_equal(se, inv) and (within_row or moved_rows):
                break
        out[x] = se
    return out


def write(tmp_path, name, slots, E, epr, mesh):
    p = tmp_path / f"{name}.json"
    xplace.write_placement(p, slots, num_experts=E, experts_per_row=epr, mesh=mesh)
    return str(p)


def _bits(x):
    return np.asarray(jnp.asarray(x).astype(jnp.float32)).view(np.uint32)


# --------------------------------------------------------------------------------------------- pure / config
def test_parse_validates_and_inverts(tmp_path):
    se = np.random.default_rng(0).permutation(32)
    pl = xplace.parse_placement({"num_experts": 32, "experts_per_row": 4,
                                 "layers": {"1": {"slot_expert": se.tolist()},
                                            "2": {"slot_expert": list(range(32))}}})
    assert sorted(pl.slots) == [1]                       # identity layers are dropped (production path)
    np.testing.assert_array_equal(pl.phys_of(1)[pl.slot_expert(1)], np.arange(32))
    assert pl.phys_of(2) is None and pl.slot_expert(3) is None
    for bad in ({"num_experts": 32, "experts_per_row": 4, "layers": {"1": {"slot_expert": [0] * 32}}},
                {"num_experts": 32, "experts_per_row": 4, "layers": {"1": {"slot_expert": list(range(31))}}},
                {"num_experts": 32, "experts_per_row": 5, "layers": {}},
                {"num_experts": 32, "experts_per_row": 4, "layers": {"x": {"slot_expert": list(range(32))}}},
                {"schema": "other", "num_experts": 32, "experts_per_row": 4, "layers": {}}):
        with pytest.raises(xplace.PlacementError):
            xplace.parse_placement(bad)


def test_config_validation_fails_closed(tmp_path, tiny4):
    cfgd, _ = tiny4
    good = write(tmp_path, "good", perm_slots(32, 8, [1, 2], seed=1), 32, 4, (8, 4))
    cfg = tiny_config(cfgd, expert_placement=good)
    assert cfg.runtime.expert_placement == good
    for name, slots, epr in (("dense", {0: np.random.default_rng(2).permutation(32)}, 4),
                             ("rows48", perm_slots(32, 4, [1], seed=3), 8)):   # made for 4 rows, mesh has 8
        p = write(tmp_path, name, slots, 32, epr, None)
        with pytest.raises(ValueError, match="expert_placement"):
            tiny_config(cfgd, expert_placement=p)
    with pytest.raises(ValueError, match="expert_placement"):
        tiny_config(cfgd, expert_placement=str(tmp_path / "missing.json"))


def test_layout_selects_slot_experts(tmp_path, tiny4):
    from ergo_tpu.loader.layout import build_layout
    cfgd, _ = tiny4
    slots = perm_slots(32, 8, [1, 2, 3], seed=4)
    cfg0 = tiny_config(cfgd)
    cfgp = tiny_config(cfgd, expert_placement=write(tmp_path, "lay", slots, 32, 4, (8, 4)))
    l0, lp = build_layout(cfg0), build_layout(cfgp)
    I, H = cfg0.model.moe_intermediate_size, cfg0.model.hidden_size
    for e in range(8):
        sel = lp.select(lp.by_target["layers.1.ffn.down.raw_weight"], (e, 2))
        assert [r0 // H for r0, _ in sel.rows] == [int(x) for x in slots[1][e * 4:(e + 1) * 4]]
        sel = lp.select(lp.by_target["layers.2.ffn.up.raw_weight"], (e, 1))
        assert [r0 // I for r0, _ in sel.rows] == [int(x) for x in slots[2][e * 4:(e + 1) * 4]]
    # non-expert leaves and identity layouts are untouched (same plan bytes -> same shm cache key)
    for lf in l0.leaves:
        if lf.placement != "expert" and lf.source:
            assert l0.select(lf, (3, 1)) == lp.select(lp.by_target[lf.target], (3, 1))
    cfgi = tiny_config(cfgd, expert_placement=write(tmp_path, "ident", {1: np.arange(32)}, 32, 4, (8, 4)))
    li = build_layout(cfgi)
    for lf in l0.leaves:
        if lf.source:
            assert l0.select(lf, (5, 3)) == li.select(li.by_target[lf.target], (5, 3))


# --------------------------------------------------------------------------------------------- MoE sublayer
def _moe_out(cfg, mesh, w, layer, xf, *, prefill=True):
    fw = w.layers[layer].ffn
    spec = weight_specs(cfg).layers[layer].ffn
    n_live = 20

    def body(fw, xf):
        fw = local_view(fw)
        out = [M.moe_prefill(cfg, fw, xf, jnp.arange(T) < n_live, layer=layer)] if prefill else []
        for b in BS:
            out.append(M.moe_decode(cfg, fw, xf[:b], jnp.ones((b,), bool), "route_psum", layer=layer))
        out.append(M.moe_decode(cfg, fw, xf[:8], jnp.arange(8) < 5, "route_psum", layer=layer))
        out.append(M.moe_decode(cfg, fw, xf[:8], jnp.arange(8) < 5, "scatter", layer=layer))
        return out

    n = len(BS) + 2 + int(prefill)
    specs = ([P(CHIP)] if prefill else []) + [P()] * (n - int(prefill))
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(spec, P()), out_specs=specs, check_vma=False))
    return [np.asarray(o.astype(jnp.float32)) for o in f(fw, xf)]


def _xf(cfg, seed):
    x = np.random.default_rng(seed).standard_normal((T, cfg.model.hidden_size)).astype(np.float32)
    return jnp.asarray(x, jnp.bfloat16)


CASES = [((8, 4), "xla", "tiny4"), ((8, 4), "pallas", "tiny4"), ((4, 8), "xla", "tiny48")]


@pytest.fixture(scope="module")
def tiny48(tmp_path_factory):
    from ergo_tpu.reference.naive import load_state
    from ergo_tpu.synthetic.make_ckpt import make_checkpoint
    d = tmp_path_factory.mktemp("tiny48_place")
    make_checkpoint(d, TINY48, 4848)
    return load_state(d)


@pytest.mark.parametrize("mesh_shape,backend,ck", CASES)
def test_moe_sublayer_placement(mesh_shape, backend, ck, request, tmp_path):
    cfgd, state = request.getfixturevalue(ck)
    E, rows = cfgd["num_experts"], mesh_shape[0]
    epr = E // rows
    kern = {"moe": backend}
    cfg0 = tiny_config(cfgd, mesh_shape, kernels=kern)
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    layers = _moe_layers(cfgd)
    cross = write(tmp_path, "cross", perm_slots(E, rows, layers, seed=11), E, epr, mesh_shape)
    within = write(tmp_path, "within", perm_slots(E, rows, layers, seed=12, within_row=True), E, epr, mesh_shape)
    cfgc = tiny_config(cfgd, mesh_shape, kernels=kern, expert_placement=cross)
    cfgw = tiny_config(cfgd, mesh_shape, kernels=kern, expert_placement=within)
    wc, ww = build_weights(cfgc, mesh, state), build_weights(cfgw, mesh, state)
    for layer in layers[:2]:
        xf = _xf(cfg0, 100 + layer)
        ref = _moe_out(cfg0, mesh, w0, layer, xf)
        got_c = _moe_out(cfgc, mesh, wc, layer, xf)
        got_w = _moe_out(cfgw, mesh, ww, layer, xf)
        # decode route_psum (production combine): bitwise for ANY placement
        for k in range(1, len(BS) + 2):
            np.testing.assert_array_equal(_bits(got_c[k]), _bits(ref[k]), err_msg=f"route_psum cross {layer} {k}")
            np.testing.assert_array_equal(_bits(got_w[k]), _bits(ref[k]), err_msg=f"route_psum within {layer} {k}")
        # prefill + scatter: bitwise inside rows; across rows rounding-level only (re-associated route sum)
        for k in (0, len(BS) + 2):
            np.testing.assert_array_equal(_bits(got_w[k]), _bits(ref[k]), err_msg=f"within-row {layer} {k}")
            d = np.abs(got_c[k] - ref[k]).max() / max(np.abs(ref[k]).max(), 1e-30)
            assert d <= 2 ** -7, (layer, k, d)           # <= 1 bf16 ulp of the row max


def test_moe_mutants_fail(tmp_path, tiny4, monkeypatch):
    """(a) remap uses slot_expert instead of its inverse; (b) remap without the loader permutation -> both differ."""
    cfgd, state = tiny4
    layers = _moe_layers(cfgd)
    slots = perm_slots(32, 8, layers, seed=21)
    cfg0 = tiny_config(cfgd)
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    cfgp = tiny_config(cfgd, expert_placement=write(tmp_path, "mut", slots, 32, 4, (8, 4)))
    wp = build_weights(cfgp, mesh, state)
    layer = layers[0]
    xf = _xf(cfg0, 7)
    ref = _moe_out(cfg0, mesh, w0, layer, xf, prefill=False)
    np.testing.assert_array_equal(_bits(_moe_out(cfgp, mesh, wp, layer, xf, prefill=False)[3]), _bits(ref[3]))
    # (b) placement remap on identity weights
    bad_b = _moe_out(cfgp, mesh, w0, layer, xf, prefill=False)
    assert not np.array_equal(_bits(bad_b[3]), _bits(ref[3])), "mutant (no loader permutation) not detected"
    # (a) wrong remap direction (new cfg object -> fresh trace)
    cfga = tiny_config(cfgd, expert_placement=write(tmp_path, "mut_a", slots, 32, 4, (8, 4)))
    monkeypatch.setattr(xplace, "phys_of_expert",
                        lambda cfg, layer: (None if cfg.runtime.expert_placement is None
                                            else xplace.load_placement(cfg.runtime.expert_placement).slot_expert(layer)))
    bad_a = _moe_out(cfga, mesh, wp, layer, xf, prefill=False)
    assert not np.array_equal(_bits(bad_a[3]), _bits(ref[3])), "mutant (wrong remap) not detected"


# --------------------------------------------------------------------------------------------- whole model
@pytest.mark.parametrize("mesh_shape,ck", [((8, 4), "tiny4"), ((4, 8), "tiny48")])
def test_whole_model_decode_bitwise_and_prefill(mesh_shape, ck, request, tmp_path):
    cfgd, state = request.getfixturevalue(ck)
    E, rows = cfgd["num_experts"], mesh_shape[0]
    layers = _moe_layers(cfgd)
    cfg0 = tiny_config(cfgd, mesh_shape)
    mesh = make_mesh(cfg0)
    w0 = build_weights(cfg0, mesh, state)
    cfgp = tiny_config(cfgd, mesh_shape,
                       expert_placement=write(tmp_path, "wm", perm_slots(E, rows, layers, seed=31), E, E // rows,
                                              mesh_shape))
    wp = build_weights(cfgp, mesh, state)
    cfgw = tiny_config(cfgd, mesh_shape,
                       expert_placement=write(tmp_path, "wmw", perm_slots(E, rows, layers, seed=32, within_row=True),
                                              E, E // rows, mesh_shape))
    ww = build_weights(cfgw, mesh, state)
    rng = np.random.default_rng(5)
    prompts = [list(rng.integers(12, cfgd["vocab_size"], n)) for n in (20, 37, 9, 30)]
    kv = kvc.init_kv(cfg0, mesh)
    for lane, p in enumerate(prompts):
        kv, _ = prefill_chunks(cfg0, mesh, w0, kv, p, 32, lane=lane)
    # decode from the SAME cache: 3 steps, logits + residual bitwise (cross-row placement)
    toks = [int(p[-1]) % 500 + 12 for p in prompts]
    pos = [len(p) for p in prompts]
    kv0, kvp = kv, jax.tree_util.tree_map(lambda a: a.copy(), kv)
    for step in range(3):
        kv0, lg0, h0 = run_decode(cfg0, mesh, w0, kv0, toks, [0, 1, 2, 3], pos, [True] * 4)
        kvp, lgp, hp = run_decode(cfgp, mesh, wp, kvp, toks, [0, 1, 2, 3], pos, [True] * 4)
        np.testing.assert_array_equal(_bits(lgp), _bits(lg0), err_msg=f"decode logits step {step}")
        np.testing.assert_array_equal(_bits(hp), _bits(h0), err_msg=f"decode h step {step}")
        toks = [int(t) for t in np.argmax(lg0, -1)]
        pos = [q + 1 for q in pos]
    # prefill: within-row bitwise; cross-row rounding-level (first diverging layer tap <= 1e-3 rel)
    ids = list(rng.integers(12, cfgd["vocab_size"], 32))         # one chunk (Cp % chips)
    _, l0, t0 = run_prefill(cfg0, mesh, w0, kvc.init_kv(cfg0, mesh), ids, taps=True)
    _, lw_, _ = run_prefill(cfgw, mesh, ww, kvc.init_kv(cfg0, mesh), ids, taps=True)
    np.testing.assert_array_equal(_bits(lw_), _bits(l0))
    _, lp_, tp = run_prefill(cfgp, mesh, wp, kvc.init_kv(cfg0, mesh), ids, taps=True)
    for i, (a, b) in enumerate(zip(t0, tp)):
        rel = np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(a)).max()
        if rel > 0:
            assert rel <= 1e-3, (i, rel)
            break
    print(f"\nmesh {mesh_shape}: cross-row prefill max |dlogit| {np.abs(lp_ - l0).max():.3g}")


def test_real_model_plan_with_placement(repo_root, tmp_path, capsys):
    """Real 8-host plan with a random cross-row placement on all 63 MoE layers (experts sorted inside each row, as
    make_placement / mesh_sim write it): the same expert bytes per host, more (smaller) reads, read amplification up
    by < 6 % (gap merging of the small scale tensors); plan sha differs (new shm cache key), an all-identity placement
    keeps the production plan sha."""
    import dataclasses as dc

    from ergo_tpu.loader.layout import build_layout
    from ergo_tpu.loader.plan import plan_host, plan_sha, plan_summary
    from tests.loader.test_plan import host_chip_ids, synthetic_real_infos
    cfg, infos = synthetic_real_infos(repo_root)
    E, rows = cfg.model.num_experts, cfg.me
    epr = E // rows
    moe = [x for x in range(cfg.num_layers) if cfg.model.is_moe(x)]
    srt = {x: np.concatenate([np.sort(se[r * epr:(r + 1) * epr]) for r in range(rows)])
           for x, se in perm_slots(E, rows, moe, seed=41).items()}
    pth = write(tmp_path, "real", srt, E, epr, (rows, cfg.mf))
    idp = write(tmp_path, "real_id", {x: np.arange(E) for x in moe}, E, epr, (rows, cfg.mf))
    cfgp = dc.replace(cfg, runtime=dc.replace(cfg.runtime, expert_placement=pth))
    cfgi = dc.replace(cfg, runtime=dc.replace(cfg.runtime, expert_placement=idp))
    for rank in (0, 5):
        chips = host_chip_ids((8, 4), rank)
        p0 = plan_host(cfg, infos, build_layout(cfg), chips, rank=rank)
        pp = plan_host(cfgp, infos, build_layout(cfgp), chips, rank=rank)
        pi = plan_host(cfgi, infos, build_layout(cfgi), chips, rank=rank)
        s0, sp = plan_summary(p0), plan_summary(pp)
        assert sp["expert_bytes"] == s0["expert_bytes"] and sp["amplification"] < s0["amplification"] * 1.06
        assert plan_sha(pi) == plan_sha(p0) and plan_sha(pp) != plan_sha(p0)
        with capsys.disabled():
            print(f"\n[E] rank {rank}: reads identity {s0['reads']} -> placement {sp['reads']}, read GB "
                  f"{s0['read_bytes'] / 1e9:.2f} -> {sp['read_bytes'] / 1e9:.2f}, "
                  f"max read {s0['max_read'] / 1e6:.1f} -> {sp['max_read'] / 1e6:.1f} MB")
