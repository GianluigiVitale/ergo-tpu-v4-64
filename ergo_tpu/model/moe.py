"""Router and MoE sublayers (group B, DESIGN §2.5): decode (slots, K-split down, C2 route_psum or scatter) and
prefill (owned-route chunk loop, FEATURE reduce-scatter, CHIP psum_scatter). Calls C's routed_projection.

Layout R-K: chip (e, f) owns experts [e*E_loc, (e+1)*E_loc) and the slice [f*I_f, (f+1)*I_f) of their intermediate
dim for both GEMMs (up N-split, down K-split), so the expert chain up -> relu^2 -> MXFP8 -> down is chip-local and
produces an f32 K-partial over the full H.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax

from ergo_tpu import placement as xplace
from ergo_tpu.config import FEATURE
from ergo_tpu.kernels.mxfp4 import api as mx_api
from ergo_tpu.kernels.mxfp4 import panels as mx_panels
from ergo_tpu.kernels.mxfp4 import qdq as mx_qdq
from ergo_tpu.kernels.mxfp4.slots_pallas import plan_slots_pallas
from ergo_tpu.model.layers import (BF16, F32, dot_f32, expert_index, feature_index, mxfp8_qdq, psum_chip,
                                   psum_scatter_chip, psum_scatter_tagged, psum_tagged, relu2_bf16, rmsnorm, rnd, up)


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


# ---------------------------------------------------------------------------------------------------------------------
# router

def route(cfg, gate_kernel, router_bias, xf):
    """-> (idx int32 [T, K_top], wt f32 [T, K_top]); sigmoid scores, bias for selection only, w/sum*scaling."""
    m = cfg.model
    logits = dot_f32(xf, gate_kernel)                               # f32 [T, E]
    s = _sigmoid(logits)
    _, idx = lax.top_k(s + router_bias.astype(F32), m.num_experts_per_tok)   # ties -> lower index
    idx = idx.astype(jnp.int32)
    if bool(getattr(cfg.runtime, "router_onehot", False)):
        w0 = onehot_select(s, idx)                                  # runtime.router_onehot: bitwise, no gather
    else:
        w0 = jnp.take_along_axis(s, idx, axis=-1)
    den = _seq_sum([w0[:, j] for j in range(w0.shape[-1])])
    wt = w0 / (den[:, None] + jnp.float32(1e-20)) * jnp.float32(m.moe_routed_scaling_factor)
    if cfg.runtime.round_route_weights_bf16:
        wt = rnd(wt)
    return idx, wt


def onehot_select(s, idx):
    """take_along_axis(s, idx, -1) for s f32 [T, E], idx int [T, K] in [0, E), as a gather-free one-hot select-reduce
    on the BITS: w0[t, j] = OR_e where(idx[t, j] == e, bits(s[t, e]), 0). Exactly one term is selected and every other
    term is 0, so the integer OR returns the selected bit pattern for every value (+-0, denormals, inf, any NaN
    payload, signaling too). A float add-reduce is not exact here: XLA:CPU / TPU flush a denormal sum to 0 (measured
    on CPU), and a +0.0 fill turns a selected -0.0 into +0.0. (An out-of-range idx gives +0.0, not a clipped read:
    lax.top_k indices are always in range.)"""
    e = s.shape[-1]
    hit = idx[..., None] == lax.broadcasted_iota(idx.dtype, (1, 1, e), 2)          # [T, K, E]
    u = lax.bitcast_convert_type(s, jnp.uint32)[:, None, :]
    sel = jnp.where(hit, u, jnp.uint32(0))
    return lax.bitcast_convert_type(lax.reduce(sel, jnp.uint32(0), lax.bitwise_or, (2,)), s.dtype)


def _sigmoid(x):
    """f32 sigmoid, 1 / (1 + exp(-x)) (torch.sigmoid form)."""
    return 1.0 / (1.0 + jnp.exp(-x))


def _seq_sum(terms):
    """f32 sum in the given (reference) order: ((t0 + t1) + t2) + ..."""
    acc = terms[0]
    for t in terms[1:]:
        acc = acc + t
    return acc


def _slots(cfg, idx, layer):
    """Router ids (logical experts) -> physical expert slots of `layer` (runtime.expert_placement). Identity / no
    placement: `idx` itself, nothing traced (production HLO unchanged). The router, the route weights and the expert
    output norm stay logical; only ownership and the local weight slot use the physical id."""
    phys = None if layer is None else xplace.phys_of_expert(cfg, layer)
    if phys is None:
        return idx
    return jnp.take(jnp.asarray(phys, jnp.int32), idx, axis=0)


def _spr(cfg, layer):
    """Physical expert slots per row of `layer`: E_loc, + X replica slots (ergo_tpu/placement.py)."""
    return cfg.experts_per_row if layer is None else xplace.slots_per_row(cfg, layer)


def decode_slots(cfg, idx, live, layer):
    """Decode (route_psum combine) physical slot of every route, hot-expert replicas included (placement.py):
    per step all routes of a replicated expert go to ONE copy, the one whose row has the fewest distinct active
    experts (ties -> primary, then file order); "greedy" counts each choice before the next replicated expert,
    "parallel" chooses all from the non-replicated counts. Inputs are replicated (router output, live mask), so every
    chip computes the same choice. No replicas: `_slots` (no placement: `idx` itself, production HLO unchanged)."""
    pidx = _slots(cfg, idx, layer)
    cps = () if layer is None else xplace.copies(cfg, layer)
    if not cps:
        return pidx
    E, me, spr = cfg.model.num_experts, cfg.me, _spr(cfg, layer)
    phys = np.asarray(xplace.phys_of_expert(cfg, layer))
    rep = np.zeros(E, bool)
    rep[[c[0] for c in cps]] = True
    onehot = np.zeros((E, me), np.int32)
    onehot[np.arange(E), phys // spr] = 1
    onehot[rep] = 0                                                       # replicated experts are counted on choice
    active = jnp.any((idx[..., None] == jnp.arange(E, dtype=jnp.int32)) & live[:, None, None], axis=(0, 1))  # [E]
    cnt = jnp.sum(jnp.where(active[:, None], jnp.asarray(onehot), 0), axis=0)                          # [ME]
    rep_ids = np.array([c[0] for c in cps], np.int32)
    if xplace.replica_policy(cfg) == "parallel":
        # vectorized: a fixed handful of ops per layer whatever the number of replicated experts (TPU small-op tax)
        n = max(len(c[1]) for c in cps)
        oh = np.zeros((len(cps), n, me), np.int32)                        # copy rows, one-hot (padding: no row)
        slots_c = np.zeros((len(cps), n), np.int32)
        pad = np.ones((len(cps), n), bool)
        for h, (_, s_e, r_e) in enumerate(cps):
            oh[h, np.arange(len(r_e)), list(r_e)] = 1
            slots_c[h, :len(s_e)] = s_e
            pad[h, :len(s_e)] = False
        load = jnp.where(jnp.asarray(pad), jnp.int32(np.iinfo(np.int32).max),
                         jnp.sum(jnp.asarray(oh) * cnt[None, None, :], axis=-1))                     # [Hr, n]
        j = jnp.argmin(load, axis=1)                                                                  # first min
        chosen = jnp.sum(jnp.where(jnp.arange(n)[None, :] == j[:, None], jnp.asarray(slots_c), 0), axis=1)
    else:
        # greedy (= the design estimate): sequential over the replicated experts, as static slices / compares /
        # selects (no per-expert argmin, gather or scatter), each choice counted before the next one
        ids, picks = jnp.arange(me, dtype=jnp.int32), []
        for e, slots_e, rows_e in cps:                                    # file order (hottest first)
            best_c, best_s, best_r = cnt[rows_e[0]], jnp.int32(slots_e[0]), jnp.int32(rows_e[0])
            for s, r in zip(slots_e[1:], rows_e[1:]):
                take = cnt[r] < best_c                                    # strict: ties keep the primary / earlier
                best_c = jnp.where(take, cnt[r], best_c)
                best_s = jnp.where(take, jnp.int32(s), best_s)
                best_r = jnp.where(take, jnp.int32(r), best_r)
            picks.append(best_s)
            cnt = cnt + ((ids == best_r) & active[e]).astype(jnp.int32)
        chosen = jnp.stack(picks)
    slot_of = jnp.asarray(phys, jnp.int32).at[rep_ids].set(chosen.astype(jnp.int32))
    return jnp.take(slot_of, idx, axis=0)


def _ownership(cfg, idx, live_rows, layer=None, pidx=None):
    """owned [T, K] (this chip's expert row owns the route and the row is live) and the local expert id.
    `idx` are router (logical) ids; with an expert placement they are mapped to physical slots first (`pidx`: the
    slots already chosen, decode_slots)."""
    e_loc = _spr(cfg, layer)
    e = expert_index()
    pidx = _slots(cfg, idx, layer) if pidx is None else pidx
    owned = ((pidx // e_loc) == e) & live_rows[:, None]
    local = jnp.clip(pidx - e * e_loc, 0, e_loc - 1).astype(jnp.int32)
    return owned, local


def _proj(lhs, w, meta, **kw):
    """C's routed_projection without the aliased zero buffer: inactive groups are undefined in the Pallas backend and
    every use below selects by ownership (`where(owned)` after the slot gather, unpack_rows' where(owned))."""
    return mx_api.routed_projection(lhs, w, meta, zero_inactive=False, **kw)


def input_kernel_on(cfg) -> bool:
    """runtime.mxfp8_input_kernel in effect: the up-GEMM input qdq runs as the Pallas kernel (kernels/mxfp4/qdq.py).
    Needs mxfp8_act and the Pallas MoE backend (the XLA MoE path keeps the XLA qdq)."""
    rt = cfg.runtime
    return bool(getattr(rt, "mxfp8_input_kernel", False)) and bool(rt.mxfp8_act) and str(rt.kernels.moe) == "pallas"


def _xq(cfg, xf):
    rt = cfg.runtime
    if input_kernel_on(cfg):
        return mx_qdq.mxfp8_qdq_rows(xf, interpret=bool(rt.kernels.interpret))
    return mxfp8_qdq(xf, rt.mxfp8_impl) if rt.mxfp8_act else xf


def _act(cfg, u):
    a = relu2_bf16(u)
    rt = cfg.runtime
    return mxfp8_qdq(a, rt.mxfp8_impl) if rt.mxfp8_act else a


def _up_act(cfg, lhs, w_up, meta, **kw):
    """Routed up GEMM -> relu^2 -> MXFP8 qdq = the down-GEMM input, bf16 [G, m, I_f]. runtime.mxfp8_fused_epilogue:
    the activation chain runs in the up-kernel epilogue (bitwise the same values; audit 2026-12-03 #5)."""
    rt, kc = cfg.runtime, cfg.runtime.kernels
    if rt.mxfp8_fused_epilogue:
        return _proj(lhs, w_up, meta, cfg=kc, epilogue="relu2_mxfp8" if rt.mxfp8_act else "relu2", **kw)
    return _act(cfg, _proj(lhs, w_up, meta, cfg=kc, **kw))


def _shared_partial(moe_w, xf):
    """f32 [T, H] partial of the shared expert over this chip's S_sh/C slice."""
    u = dot_f32(xf, moe_w.shared_up).astype(BF16)                   # [T, S_sh/C]
    return dot_f32(relu2_bf16(u), moe_w.shared_down)                 # [T, H]


def _shared_and_combine(cfg, routed_bf16, shared_raw_f32, moe_w):
    eps = cfg.model.rms_norm_eps
    shared_n = rmsnorm(rnd(shared_raw_f32), moe_w.shared_norm, eps).astype(BF16)
    return (up(routed_bf16) + up(shared_n)).astype(BF16)


def _weighted_sum(wt, yn):
    """sum_j wt[:, j] * f32 yn[:, j] in reference order j = 0..K-1 -> f32 [T, N]."""
    return _seq_sum([wt[:, j, None] * up(yn[:, j]) for j in range(yn.shape[1])])


def _scatter_route_part(cfg, yp_rows, eid, moe_w):
    """SCATTER_COMBINE route part (DESIGN §2.5 P4/P5): yp_rows f32 [R, H] K-partials (0 for routes not owned by this
    chip's expert row), eid [R] global expert of each row -> yn bf16 [R, H/MF] (columns of this feature index)."""
    m = cfg.model
    H, mf = m.hidden_size, cfg.mf
    hf = H // mf
    ys = psum_scatter_tagged(yp_rows, FEATURE, 1, tag="P4")                          # P4 f32 [R, H/MF]
    yf = rnd(ys)                                                                     # bf16 rounding (u3 §5.4)
    ss = psum_tagged(jnp.sum(yf * yf, axis=-1), FEATURE, tag="P5")                   # P5 f32 [R]
    en_cols = lax.dynamic_slice_in_dim(moe_w.expert_norm, feature_index() * hf, hf, axis=1)   # [E, H/MF]
    en = jnp.take(en_cols, eid, axis=0, mode="clip")
    inv = lax.rsqrt(ss / jnp.float32(H) + jnp.float32(m.rms_norm_eps))
    return (yf * inv[:, None] * en).astype(BF16)


def _place_cols(cfg, rp):
    """[T, H/MF] -> f32 [T, H] with rp at columns [f*H/MF, (f+1)*H/MF), zeros elsewhere."""
    T, hf = rp.shape
    buf = jnp.zeros((T, cfg.model.hidden_size), F32)
    return lax.dynamic_update_slice_in_dim(buf, rp.astype(F32), feature_index() * hf, axis=1)


# ---------------------------------------------------------------------------------------------------------------------
# decode

def _row_gather_on(cfg) -> bool:
    """runtime.moe_row_gather with the Pallas MoE kernel (the XLA MoE path keeps the XLA gathers)."""
    return bool(getattr(cfg.runtime, "moe_row_gather", False)) and str(cfg.runtime.kernels.moe) == "pallas"


def _rg(cfg, tables, idx, mask=None, src=None):
    from ergo_tpu.kernels.gather import row_gather
    kc = cfg.runtime.kernels
    return row_gather(tables, idx, mask, src, dma=str(getattr(kc, "row_gather_dma", "row")),
                      interpret=bool(kc.interpret))


def _route_payload_rg(cfg, yp, route_slot, rows, owned, sp):
    """runtime.moe_row_gather: the C2 payload concat([where(owned, yp[route_slot, rows] (mode clip), 0), sp]) as ONE
    row gather over (yp viewed [S*Tp, H], sp) -> f32 [b, K+1, H], bitwise the XLA expression (indices clipped per
    dim exactly like `.get(mode="clip")`)."""
    S, tp, H = yp.shape
    b, K = route_slot.shape
    flat = jnp.clip(route_slot, 0, S - 1) * tp + jnp.clip(rows, 0, tp - 1)              # [b, K] rows of yp_flat
    lane = jnp.arange(b, dtype=jnp.int32)[:, None]
    idx = jnp.concatenate([flat.astype(jnp.int32), lane], axis=1).reshape(b * (K + 1))
    src = jnp.concatenate([jnp.zeros((b, K), jnp.int32), jnp.ones((b, 1), jnp.int32)], axis=1).reshape(-1)
    mask = jnp.concatenate([owned, jnp.ones((b, 1), bool)], axis=1).reshape(-1)
    out = _rg(cfg, (yp.reshape(S * tp, H), sp.astype(yp.dtype)), idx, mask, src)
    return out.reshape(b, K + 1, H)


def use_slots_kernel(cfg, n_routes: int) -> bool:
    """runtime.plan_slots_kernel, only up to runtime.plan_slots_kernel_max_routes (static) routes: the scalar kernel's
    serial loops are O(n), so spec_decode verify (b*(K+1) rows) keeps the XLA plan_slots. Same bits either way."""
    rt = cfg.runtime
    cap = int(getattr(rt, "plan_slots_kernel_max_routes", 128))
    return bool(getattr(rt, "plan_slots_kernel", False)) and n_routes <= cap


def probe_qdq_sides(cfg, other: bool) -> tuple[bool, bool]:
    """(kernel qdq captured, XLA qdq captured) by a `moe_decode(probe=...)` layer: the side the program uses always
    (when mxfp8_act), the other side only with `other` (computed from the SAME xf inside the same program)."""
    if not cfg.runtime.mxfp8_act:
        return False, False
    kon = input_kernel_on(cfg)
    return kon or bool(other), (not kon) or bool(other)


def _probe_qdq(cfg, probe: dict, xf, xq_b) -> None:
    """GATE-ONLY (scripts/tpu/mxfp8_probe.py): record the up-GEMM input qdq the program used (`xq`) and, per
    probe_qdq_sides, the Pallas kernel qdq (`xk`) and the XLA qdq (`xx`) of the same xf [b, H]."""
    rt = cfg.runtime
    probe["xq"] = xq_b
    has_k, has_x = probe_qdq_sides(cfg, probe.get("_other", True))
    kon = input_kernel_on(cfg)
    b = xf.shape[0]
    if has_k:
        if kon:
            probe["xk"] = xq_b
        else:
            tp = _round_up(b, 8)
            xp = jnp.pad(xf, ((0, tp - b), (0, 0))) if tp != b else xf
            probe["xk"] = mx_qdq.mxfp8_qdq_rows(xp, interpret=bool(rt.kernels.interpret))[:b]
    if has_x:
        probe["xx"] = xq_b if not kon else mxfp8_qdq(xf, rt.mxfp8_impl)


def moe_decode(cfg, moe_w, xf, live, combine: str, layer: int | None = None, probe: dict | None = None):
    """xf bf16 [b, H] replicated -> f bf16 [b, H]. `layer`: global layer index (expert placement lookup).
    `probe` (static None in every production program; GATE-ONLY dict, scripts/tpu/mxfp8_probe.py): filled with the
    layer's intermediate values (xf, router idx / wt, the qdq sides of _probe_qdq, chip-local yp / payload / shared
    partial, the C2 psum result, the expert_norm rows, yn); the traced ops of the layer are the same as without it."""
    m, kc = cfg.model, cfg.runtime.kernels
    b = xf.shape[0]
    K, eps, e_loc = m.num_experts_per_tok, m.rms_norm_eps, _spr(cfg, layer)
    idx, wt = route(cfg, moe_w.gate_kernel, moe_w.router_bias, xf)
    if probe is not None:
        probe.update(xf=xf, idx=idx, wt=wt)
    # replicas only under route_psum (bitwise for any owner row); scatter re-associates per-chip sums -> primary only
    pidx = decode_slots(cfg, idx, live, layer) if combine == "route_psum" else None
    owned, local = _ownership(cfg, idx, live, layer, pidx)

    tp = _round_up(b, 8)
    if input_kernel_on(cfg):                     # pad first: the kernel runs on [Tp, H] (8-row sublane-aligned tile)
        xq = _xq(cfg, jnp.pad(xf, ((0, tp - b), (0, 0))) if tp != b else xf)
    else:
        xq = _xq(cfg, xf)
        if tp != b:
            xq = jnp.pad(xq, ((0, tp - b), (0, 0)))
    if probe is not None:
        _probe_qdq(cfg, probe, xf, xq[:b] if tp != b else xq)
    if use_slots_kernel(cfg, b * K):                                     # one SMEM Pallas kernel, same bits
        sl = plan_slots_pallas(local, owned, num_local_experts=e_loc, interpret=bool(cfg.runtime.kernels.interpret))
    else:
        sl = mx_panels.plan_slots(local, owned, num_local_experts=e_loc)
    act = _up_act(cfg, xq, moe_w.up, sl.meta, shared_lhs=True)           # bf16 [S, Tp, I_f]
    yp = _proj(act, moe_w.down, sl.meta, cfg=kc, out_dtype=F32)          # f32 [S, Tp, H]
    if probe is not None:
        probe["yp"] = jnp.swapaxes(yp, 0, 1)[:b]                         # chip-local f32 [b, S, H] (token rows)
    rows = jnp.broadcast_to(jnp.arange(b, dtype=jnp.int32)[:, None], (b, K))
    if combine == "route_psum" and _row_gather_on(cfg):
        sp = _shared_partial(moe_w, xf)                                                      # f32 [b, H]
        pay = _route_payload_rg(cfg, yp, sl.route_slot, rows, owned, sp)
        comb = psum_chip(pay, cfg)                                                           # C2 f32 [b, K+1, H]
        yf = rnd(comb[:, :K])
        en = _rg(cfg, moe_w.expert_norm, idx.reshape(b * K)).reshape(b, K, -1)             # f32 [b, K, H]
        yn = (yf * lax.rsqrt(jnp.mean(yf * yf, axis=-1, keepdims=True) + jnp.float32(eps)) * en).astype(BF16)
        if probe is not None:
            probe.update(pay=pay, sp=sp, comb=comb, en=en, yn=yn)
        return _shared_and_combine(cfg, _weighted_sum(wt, yn).astype(BF16), comb[:, K], moe_w)
    ypr = yp.at[sl.route_slot, rows].get(mode="clip")                                       # [b, K, H]
    ypr = jnp.where(owned[..., None], ypr, 0.0)
    sp = _shared_partial(moe_w, xf)                                                          # f32 [b, H]

    if combine == "route_psum":
        pay = jnp.concatenate([ypr, sp[:, None, :]], axis=1)
        comb = psum_chip(pay, cfg)                                                           # C2 f32 [b, K+1, H]
        yf = rnd(comb[:, :K])                                                                 # bf16 rounding (u3 §5.4)
        en = jnp.take(moe_w.expert_norm, idx, axis=0, mode="clip")                           # f32 [b, K, H]
        yn = (yf * lax.rsqrt(jnp.mean(yf * yf, axis=-1, keepdims=True) + jnp.float32(eps)) * en).astype(BF16)
        if probe is not None:
            probe.update(pay=pay, sp=sp, comb=comb, en=en, yn=yn)
        routed = _weighted_sum(wt, yn).astype(BF16)
        shared_raw = comb[:, K]
    elif combine == "scatter":
        yn = _scatter_route_part(cfg, ypr.reshape(b * K, -1), idx.reshape(b * K), moe_w)   # [b*K, H/MF]
        rp = _weighted_sum(wt, yn.reshape(b, K, -1))                                         # f32 [b, H/MF]
        comb = psum_chip(jnp.stack([_place_cols(cfg, rp), sp], axis=1), cfg)                 # f32 [b, 2, H]
        routed = comb[:, 0].astype(BF16)
        shared_raw = comb[:, 1]
    else:
        raise ValueError(f"moe decode combine {combine!r}")
    return _shared_and_combine(cfg, routed, shared_raw, moe_w)


# ---------------------------------------------------------------------------------------------------------------------
# prefill

def moe_prefill(cfg, moe_w, xf, row_live, layer: int | None = None):
    """xf bf16 [Cp, H] (all-gathered) -> f bf16 [Tc, H] (token-sharded). `layer`: as moe_decode."""
    m, kc = cfg.model, cfg.runtime.kernels
    cp, H = xf.shape
    K, e_loc, me, mf = m.num_experts_per_tok, _spr(cfg, layer), cfg.me, cfg.mf     # e_loc: slots per row
    hf = H // mf
    pm = kc.moe_prefill_pm
    R = cp * K
    rc = cfg.route_chunk(cp)

    idx, wt = route(cfg, moe_w.gate_kernel, moe_w.router_bias, xf)
    owned, local = _ownership(cfg, idx, row_live, layer)
    pidx = _slots(cfg, idx, layer)                                        # physical slots (== idx without placement)
    xq = _xq(cfg, xf)

    owned_f = owned.reshape(R)
    local_f = local.reshape(R)
    idx_f = idx.reshape(R)
    rank = (jnp.cumsum(owned_f.astype(jnp.int32)) - 1).astype(jnp.int32)       # rank among this row's owned routes
    rows_live = row_live[:, None] & jnp.ones((1, K), bool)
    n_own = jnp.sum(((pidx[None] // e_loc) == jnp.arange(me, dtype=jnp.int32)[:, None, None]) & rows_live[None],
                    axis=(1, 2))                                                  # [ME], identical on every chip
    n_chunks = (jnp.max(n_own) + rc - 1) // rc
    route_ids = jnp.arange(R, dtype=jnp.int32)

    def body(ci, yroute):
        sel = owned_f & ((rank // rc) == ci)
        dst = jnp.where(sel, rank % rc, rc)
        chunk_route = jnp.zeros((rc,), jnp.int32).at[dst].set(route_ids, mode="drop")
        chunk_valid = jnp.zeros((rc,), bool).at[dst].set(True, mode="drop")
        pan = mx_panels.plan_panels(jnp.take(local_f, chunk_route), chunk_valid, pm=pm, num_local_experts=e_loc)
        lhs = mx_panels.pack_rows(xq, chunk_route // K, pan, pm=pm)                         # [P, pm, H]
        act = _up_act(cfg, lhs, moe_w.up, pan.meta)                       # bf16 [P, pm, I_f]
        yo = _proj(act, moe_w.down, pan.meta, cfg=kc, out_dtype=F32)     # f32 [P, pm, H]
        yp = mx_panels.unpack_rows(yo, pan)                                                  # f32 [Rc, H]
        yp = jnp.where(chunk_valid[:, None], yp, 0.0)
        yn = _scatter_route_part(cfg, yp, jnp.take(idx_f, chunk_route), moe_w)              # bf16 [Rc, H/MF]
        return yroute.at[jnp.where(chunk_valid, chunk_route, R)].set(yn, mode="drop")

    yroute = lax.fori_loop(0, n_chunks, body, jnp.zeros((R, hf), BF16))
    rp = _weighted_sum(wt, yroute.reshape(cp, K, hf))                                        # f32 [Cp, H/MF]
    sp = _shared_partial(moe_w, xf)                                                          # f32 [Cp, H]
    comb = psum_scatter_chip(jnp.stack([_place_cols(cfg, rp), sp], axis=1), axis=0, tag="P6")  # P6 f32 [Tc, 2, H]
    return _shared_and_combine(cfg, comb[:, 0].astype(BF16), comb[:, 1], moe_w)


__all__ = ["route", "moe_decode", "moe_prefill", "probe_qdq_sides"]
