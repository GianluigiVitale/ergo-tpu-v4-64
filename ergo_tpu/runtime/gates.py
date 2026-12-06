"""TPU numerical-faithfulness gates (group F, DESIGN §9.2): the bodies behind `scripts/tpu/<gate>.py`.

Each gate is `fn(ctx) -> dict` with `ok` (bool). `ctx` is the worker's gate context (`ergo launch --mode gate:<name>`):
cfg, mesh, weights, programs, executor, rank, num_processes, run, receipt, source (ByteSource of the checkpoint),
tokenizer (rank 0), mask (sampler special-id mask, numpy bool [V]), channel (ControlChannel or None). Gates with
`NEEDS_WEIGHTS = False` in their script get weights/programs/executor = None (the worker skips the load).

SPMD rule: every rank runs the SAME device programs in the same order (fixed control flow, never dependent on values
read on one host only). Only rank 0 runs the host-side oracle (A's layer-streamed `StreamOracle`, fp32 on dequantized
MXFP4, mode "engine"), after all device work; followers then wait for rank 0's verdict through the KV store, so no
process exits while another still needs the coordination service.

Gates (bars from DESIGN §9.2; everything labelled [M] when it ran on TPU):
  rounding_gate   L1  bf16 rounding points survive XLA:TPU: numeric probes vs numpy + reduce-precision count in the
                      compiled HLO (probe fns and, with ctx, the compiled prefill program).
  replica_gate    L0b psum / all_gather / psum_scatter+all_gather results bitwise identical on all participants, per
                      mesh axis and payload size.
  owner_row_psum  hot-expert replicas: the C2 route_psum combine gives the same bits whichever expert row owns a
                      route (batch invariance with replicas under chip_psum_impl "flat"); weight-free.
  layer_parity    L2  B's residual taps (layers 0, 1, 3 by default) vs the stream oracle (PLAN B2): gated on the
                      error each layer ADDS (GATES v2 / audit A6: `own_rel_err`, the oracle layer run on the ENGINE's
                      input tap, <= dense / MoE bar of docs/GATES.md); v1 added_rel_err, residual / branch rel err,
                      growth, layer kind and router top-8 + margin (route_taps) reported only. Shared-expert
                      orientation (u6 B3): the oracle ALWAYS reads [in, out] (`ORACLE_SHARED_LAYOUT`); discriminated =
                      the runtime layout passes AND every other loaded layout is >= orientation_ratio x worse. The RMS
                      vote is kept as `shared_orientation_vote`, never a fail reason (it voted wrong on TPU, R1 L2).
  prefill_parity  L3  `score` program vs oracle prefill rows (docs/GATES.md L3): p90 |dlogprob(target)| < BAR,
                      top-1 agree-or-near-tie >= 0.95, position-bucket rule, determinism; check_replicas; health.
  prefill_parity_a    cp2: the same L3 with gate.prefill_chunks_arm (the A arm's chunk set, a runtime subset), filed
                      under its own name; complete_deferred then seals `prefill_pair` (prefill_pair_verdict: B =
                      prefill_parity vs A on the same oracle rows, notes/cp256-handover.md PRE-REGISTERED cp2;
                      rule (5) paired_rows_check: shared-chunk rows bitwise, differing rows judged alone).
  decode_parity   L4  on-device greedy == oracle teacher-forced argmax under the same strict-thinking mask (near ties
                      excused); decode == re-prefill (score argmax); batched (b = max bucket) == solo (b = min bucket), near-tie flips excused.
  divergence_judge    L5 GO (d): every serve_smoke concurrent-vs-sequential divergence starts at a near tie under the
                      GATES v2.3 judge (both tokens agree / near tie at the row, got continuations pass the re-prefill
                      judge, shifted control must FAIL); items from scripts/tpu/l5_divergences.py prepare.

Parity contract (PLAN B1, docs/GATES.md, fail closed): `finish()` seals every result with `contract_sha` (git blob sha
of docs/GATES.md), `n_compared` / `n_expected` and `status` PASS | FAIL | INVALID. INVALID (ok = None): ok was null, a
count is short or missing, the must-FAIL control did not fail (or is missing), an oracle-cache miss, invalid taps, a
contract bar overridden outside a TINY test, or the contract file is missing. INVALID never counts as a pass.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

NEAR_TIE = 0.1            # nats (DESIGN §9.2 near-tie excuse; contract value `near_tie`)
P90_BAR = 0.1             # p90 |dlogprob| (L3) floor of BAR = max(p90_min_bar, bar_factor_F * F)
TOP1_BAR = 0.95
RESIDUAL_BAR = 1e-3       # L2 residual rel err (report-only since B2)
BRANCH_BAR = 1e-2         # L2 branch rel err (report-only since B2)
PASS, FAIL, INVALID, SKIPPED = "PASS", "FAIL", "INVALID", "SKIPPED"
CONTRACT_PATH = Path(__file__).resolve().parents[2] / "docs" / "GATES.md"
# docs/GATES.md is the authority; these are only the fallback when its machine-readable block lacks a key (the result
# then records `contract_values_missing`, which makes it INVALID)
CONTRACT_DEFAULTS = {
    "near_tie": 0.1, "p90_min_bar": 0.1, "bar_factor_F": 1.5, "F": None, "top1": 0.95,
    "decode_top1": None, "decode_max_gap": None,
    "bucket_edges": [0, 512, 1024, 2048], "bucket_ratio": 2.0, "bucket_floor": 0.01,
    "hard_flip_localize_frac": 0.05, "hard_flip_localize_nat": 1.0,
    "added_bar_dense": 5e-3, "added_bar_moe": 2e-2, "orientation_ratio": 10.0, "router_margin_excuse": 1e-3,
    "tap_validity_tol": 1e-2, "decode_reprefill_gap": 0.1, "batched_solo_gap": 0.1, "oracle_topk": 20,
    # GATES v2.3 (audit #12): L4 BAD count rule (None -> v2.1 max-over-n) and the re-prefill judge of decode vs
    # re-prefill / batched vs solo (reprefill_top1 None -> v1 max-gap / first-divergence rules)
    "decode_bad_rate": None, "decode_bad_conf": None,
    "reprefill_near_tie": None, "reprefill_top1": None, "reprefill_bad_gap": None, "reprefill_bad_rate": None,
    "reprefill_bad_conf": None,
    # GATES v2.4: per-sequence off-argmax count against Binomial(n, off_rate) at family-wise conf over the sequences of
    # one verdict (None -> the per-sequence share rule decode_top1 / reprefill_top1)
    "decode_off_rate": None, "decode_seq_conf": None, "reprefill_off_rate": None, "reprefill_seq_conf": None,
    # spec-decode G-S0 / G-S1 / G-S3 (GATES v2.2 §9; consumed by ergo_tpu/runtime/spec_gates.py)
    "spec_near_tie": 0.1, "spec_s1_top1": 0.83, "spec_s1_bad_gap": 3.8, "spec_s1_bad_rate": 0.01,
    "spec_s1_bad_conf": 0.99, "spec_s3_p90": 1.51, "spec_s3_top1": 0.83, "spec_s0_accept": 2.0, "spec_s0_floor": 0.5,
    "spec_s0_hidden_rel": 0.02, "spec_s5_chi2_p": 0.001, "spec_s5_se": 2.0,
}
# Contract keys added after v2.2, with the version that added them. A contract file whose `version` is older than a
# key's version may lack it: the key is then None (the rule of that older version, see CONTRACT_DEFAULTS) and NOT
# counted as missing, so an older GATES.md replays under this code (gate.contract_path) with its own rules.
CONTRACT_KEY_SINCE = {
    **{k: 2.3 for k in ("decode_bad_rate", "decode_bad_conf", "reprefill_near_tie", "reprefill_top1",
                        "reprefill_bad_gap", "reprefill_bad_rate", "reprefill_bad_conf")},
    **{k: 2.4 for k in ("decode_off_rate", "decode_seq_conf", "reprefill_off_rate", "reprefill_seq_conf")},
}
# gates whose result must carry a must-FAIL control (`res["control"]["ok"] is False`); kind="meas" gates are exempt
CONTROL_GATES = ("rounding_gate", "replica_gate", "layer_parity", "prefill_parity", "decode_parity", "bucket_oracle",
                 "l5_oracle", "prefill_parity_a", "prefill_pair")
PAIR_ARM_KEY = "prefill_chunks_arm"
PREFILL_GATES = ("prefill_parity", "prefill_parity_a")      # cp2: L3 on the runtime plan + the paired A arm
# cp2 paired L3 rule (notes/cp256-handover.md "PRE-REGISTERED cp2", fixed before any cp2 data): on a prompt where the
# A arm fails, the B arm may be worse by at most the largest per-prompt change the engine's OWN +-1 bf16 ulp input
# perturbation caused on the v2 L3 prompts (W4 l3b1-20261203-064233 vs pert1-20261203-102155, same commit):
# |d p90| 0.194 / 0.074 / 0.015 / 0.032 / 0.356 (65 / 987 / 1030 / 2100 / 70) -> 0.36;
# |d top1_agree_or_near_tie| 0.047 / 0.008 / 0.017 / 0.002 / 0.058 -> 0.06 (both rounded up to 2 decimals).
PAIR_P90_MARGIN = 0.36
PAIR_TOP1_MARGIN = 0.06
# cp2 rule (5), dated amendment 2026-12-05 (review finding 1, before any cp2 data): where the two plans share leading
# chunks, those rows are the same program on the same input (must be bitwise equal, else INVALID) and only the rows
# after the first differing chunk ("D") can differ, so (5) judges D alone (whole-prompt p90 / top-1 dilute a tail of a
# few rows, e.g. 5 of 1029 on prompt 1030). Count rule: #rows of D with |d| > PAIR_BIG_NAT in B <= the same count in A
# + max(PAIR_BIG_MIN_ALLOW, ceil(PAIR_BIG_FRAC * |D|)); p90 rule only when |D| >= PAIR_P90_MIN_ROWS: B p90 on D <= A p90
# on D + PAIR_P90_MARGIN. Sources (already seen, disclosed): pert1 / W4 rows above 3 nat are < 16 of 1029 / 2099 rows
# on 1030 / 2100 and 2-3 of 64 / 69 on 65 / 70 (<= 4.3 %); the 5-row tail bucket of 1030 swung 6.167 (W4) vs 1.491
# (pert1) under +-1 ulp, i.e. 1-2 of its 5 rows can exceed 3 nat by noise alone (-> allowance >= 2, and no p90 judgement
# on fewer than 64 rows, the smallest row count the 0.36 margin was measured on).
PAIR_BIG_NAT = 3.0
PAIR_BIG_FRAC = 0.05
PAIR_BIG_MIN_ALLOW = 2
PAIR_P90_MIN_ROWS = 64
PAIR_ROW_KEYS = ("target_logprob", "argmax", "argmax_logprob")
# u6 B3: the reference orientation of shared_{up,down}_proj, from the cited sources (vLLM `_transpose_in_out`, HF
# conversion comment, SGLang naive `x @ up`). Every oracle uses it, independent of runtime.shared_expert_layout, so a
# wrong runtime orientation fails L2/L3/L4 (review fix: the oracle used to follow the runtime layout and agreed with
# either). `gate.oracle_shared_layout` overrides it explicitly (recorded in every result).
ORACLE_SHARED_LAYOUT = "in_out"


# ------------------------------------------------------------------------------------------------ common helpers
def gate_spec(ctx: dict | None) -> dict:
    return dict(((ctx or {}).get("run") or {}).get("gate") or {})


def hf_config(ctx: dict) -> dict:
    """The HF config dict of the checkpoint (run.model.config dict / path, else <source>/config.json)."""
    m = (ctx.get("run") or {}).get("model") or {}
    c = m.get("config")
    if isinstance(c, dict):
        return dict(c)
    if isinstance(c, str) and c:
        return json.loads(Path(c).read_text(encoding="utf-8"))
    src = ctx["source"]
    return json.loads(src.read("config.json", 0, src.size("config.json")).decode("utf-8"))


def special_ids(ctx: dict, vocab: int) -> tuple[int, ...]:
    mask = ctx.get("mask")
    if mask is not None:
        return tuple(int(i) for i in np.flatnonzero(np.asarray(mask)))
    from ergo_tpu.reference.naive import default_special_ids
    return default_special_ids(vocab)


def default_prompt(vocab: int, n: int, seed: int) -> list[int]:
    """Deterministic token ids (identical on every rank), avoiding the control ids."""
    from ergo_tpu.config import CTRL
    lo = 300 if vocab > 1000 else 20
    bad = set(CTRL.values())
    rng = np.random.default_rng(seed)
    out: list[int] = []
    while len(out) < n:
        t = int(rng.integers(lo, vocab))
        if t not in bad:
            out.append(t)
    return out


# ------------------------------------------------------------------------------------------------ route taps (MEAS)
_ROUTE_TAPS: dict = {}


def route_taps_program(ctx: dict, cp: int):
    """THE gate-only route-taps program (PX2 router_stats and S0 spec_verify_cost share it: one compile per (cfg, mesh,
    cp), review M5/M2): jit(shard_map) (weights, state, toks int32 [cp], n_valid int32 []) -> (state, {moe layer:
    (idx int32 [cp, K], margin f32 [cp])}); prefill of lane 0 from position 0 with forward.route_taps (route_taps is
    static None in every production program). State donated and returned (lane 0's KV holds these rows afterwards).
    Compiled through compile.compile_program: per-program memory admission + receipt entry `route_taps_<cp>`."""
    import dataclasses

    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime.compile import compile_program
    cfg, mesh = ctx["cfg"], ctx["mesh"]
    cp = int(cp)
    if cp not in cfg.runtime.prefill_chunks:
        raise ValueError(f"route taps cp {cp} is not a prefill chunk {tuple(cfg.runtime.prefill_chunks)}")
    hit = _ROUTE_TAPS.get(cp)
    if hit is not None and hit[0] is cfg and hit[1] is mesh:
        return hit[2]
    model, kvmod = pg.default_model(), pg.default_kv()

    def body(w, st, toks, n_valid):
        wl = model.local_view(w)
        h = model.embed_prefill(cfg, wl, toks)
        rt: dict = {}
        kv, _ = model.decoder_layers_prefill(cfg, wl, pg._squeeze(st.kv), h, jnp.int32(0), jnp.int32(0), n_valid,
                                             route_taps=rt)
        return dataclasses.replace(st, kv=pg._unsqueeze(kv)), {i: (v["idx"], v["margin"]) for i, v in rt.items()}

    s_specs = pg.state_specs(cfg, kvmod)
    fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(model.weight_specs(cfg), s_specs, P(), P()),
                               out_specs=(s_specs, P()), check_vma=False), donate_argnums=(1,))
    ex = ctx["executor"]
    args = (ex.weights, ex.state, pg._sds(mesh, (cp,), np.int32), pg._sds(mesh, (), np.int32))
    compiled = compile_program(f"route_taps_{cp}", fn, *args, cfg=cfg, receipts=ctx.get("receipt"))
    _ROUTE_TAPS.clear()                       # one resident taps executable at a time
    _ROUTE_TAPS[cp] = (cfg, mesh, compiled)
    return compiled


def route_taps_call(ctx: dict, ids: list[int], cp: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """One teacher-forced chunk (len(ids) <= cp) through route_taps_program -> {moe layer: (idx int32 [n, K],
    margin f32 [n])}. Overwrites lane 0's KV rows (call _reset before production use of the state)."""
    from ergo_tpu.runtime import programs as pg
    n = len(ids)
    if not 0 < n <= int(cp):
        raise ValueError(f"route taps: {n} tokens for a chunk of {cp}")
    fn = route_taps_program(ctx, cp)
    toks = np.zeros((int(cp),), np.int32)
    toks[:n] = ids
    ex, mesh = ctx["executor"], ctx["mesh"]
    ex.state, taps = fn(ex.weights, ex.state, pg._put_replicated(mesh, toks),
                        pg._put_replicated(mesh, np.asarray(n, np.int32)))
    return {int(i): (pg.read_replicated(a)[:n].astype(np.int32), pg.read_replicated(m)[:n].astype(np.float32))
            for i, (a, m) in taps.items()}


# ------------------------------------------------------------------------------------------------ prompts
def prompts_from_spec(ctx: dict, key: str, lengths, *, seed0: int = 0) -> list[list[int]]:
    spec = gate_spec(ctx).get(key)
    if spec:
        return [[int(t) for t in p] for p in spec]
    V = ctx["cfg"].model.vocab_size
    S = ctx["cfg"].runtime.max_seq
    return [default_prompt(V, min(int(n), S - 2), seed0 + i) for i, n in enumerate(lengths)]


def tensor_source(ctx: dict):
    """The checkpoint as a TensorSource (index read once, cached in ctx)."""
    if ctx.get("tensor_source") is None:
        from ergo_tpu.loader.source import IndexedTensorSource
        ctx["tensor_source"] = IndexedTensorSource(ctx["source"])
    return ctx["tensor_source"]


def oracle_shared_layout(ctx: dict | None) -> str:
    """The oracle's shared-expert orientation: ORACLE_SHARED_LAYOUT unless gate.oracle_shared_layout says otherwise.
    Never the runtime layout (that is what the gates check)."""
    lay = str(gate_spec(ctx).get("oracle_shared_layout", ORACLE_SHARED_LAYOUT))
    if lay not in ("in_out", "out_in"):
        raise ValueError(f"gate.oracle_shared_layout {lay!r} not in ('in_out', 'out_in')")
    return lay


def make_oracle(ctx: dict):
    from ergo_tpu.reference.stream import StreamOracle
    rt = ctx["cfg"].runtime
    src = tensor_source(ctx)
    return StreamOracle(src, hf_config(ctx), mode="engine", mxfp8_act=rt.mxfp8_act,
                        shared_expert_layout=oracle_shared_layout(ctx),
                        round_route_weights_bf16=rt.round_route_weights_bf16)


def log_softmax(x) -> np.ndarray:
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def rel_err(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _np(t) -> np.ndarray:
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


# ------------------------------------------------------------------------------------------------ parity contract (B1)
def git_blob_sha(data: bytes) -> str:
    """`git hash-object` of `data` (sha1 of "blob <len>\\0" + data); CRLF normalized to LF first, as git's
    text=auto/eol=lf clean filter does, so a Windows checkout hashes like the pod's."""
    import hashlib
    data = data.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _contract_block(text: str) -> dict | None:
    """The ```json contract-values ... ``` block of docs/GATES.md (the machine-readable bars)."""
    import re
    m = re.search(r"```json contract-values\s*\n(.*?)\n```", text, re.S)
    return json.loads(m.group(1)) if m else None


def contract_info(ctx: dict | None = None, path: str | Path | None = None) -> dict:
    """{"sha", "path", "values", "error"}: the contract the gates run under. Path: `gate.contract_path` (tests) or
    docs/GATES.md of the shipped tree. run.json `contract_sha` (launcher, optional) must equal the file's sha."""
    p = Path(path or gate_spec(ctx).get("contract_path") or CONTRACT_PATH)
    out: dict[str, Any] = {"path": str(p), "sha": None, "values": dict(CONTRACT_DEFAULTS), "error": None,
                           "values_missing": []}
    try:
        raw = p.read_bytes()
    except OSError as e:
        out["error"] = f"contract file unreadable: {e!r}"
        return out
    out["sha"] = git_blob_sha(raw)
    try:
        block = _contract_block(raw.decode("utf-8"))
    except ValueError as e:
        block, out["error"] = None, f"contract-values block is not JSON: {e!r}"
    if block is None:
        out["error"] = out["error"] or "no ```json contract-values``` block in the contract"
    else:
        try:
            ver = float(block.get("version"))
        except (TypeError, ValueError):
            ver = None
        later = {k for k, since in CONTRACT_KEY_SINCE.items() if ver is not None and ver < since and k not in block}
        out["values_missing"] = sorted(k for k in CONTRACT_DEFAULTS if k not in block and k not in later)
        out["values"].update({k: None for k in later})
        out["values"].update(block)
    want = ((ctx or {}).get("run") or {}).get("contract_sha")
    if want and want != out["sha"]:
        out["error"] = f"run.json contract_sha {want} != {p.name} sha {out['sha']}"
    return out


def contract_values(ctx: dict | None) -> tuple[dict, list[str]]:
    """(bars, overridden keys): the contract values, with `gate.bars_override` applied. Overrides are recorded and
    make the result INVALID unless `gate.allow_bar_override == "TINY"` (CPU tests on the TINY model only)."""
    vals = dict(contract_info(ctx)["values"])
    ov = dict(gate_spec(ctx).get("bars_override") or {})
    unknown = sorted(set(ov) - set(CONTRACT_DEFAULTS))
    if unknown:
        raise ValueError(f"gate.bars_override has unknown keys {unknown}")
    vals.update(ov)
    return vals, sorted(ov)


def l4_greedy_ok(vals: dict, n: int, agree: int, excused: int, bad: list) -> bool:
    """L4 verdict of one prompt (GATES §6). Contract v2.1: with `decode_top1` set, (agree + near-tie) / n >= decode_top1
    and no mismatch gap >= decode_max_gap (calibrated from the oracle's own +-1-ulp self-agreement, B6a); with
    `decode_top1` None (v1/v2) every token must agree or be a near tie. A gap that is only a lower bound counts as
    >= decode_max_gap (fail closed). v2.3 (`decode_bad_rate` set): the per-prompt part is the share rule only; the
    gaps >= decode_max_gap are COUNTED over all prompts against a binomial bound (l4_pooled_bad, audit #12). v2.4
    (`decode_off_rate` set): decode_oracle_verdict replaces this per-prompt share by l4_per_prompt_v24."""
    if n <= 0:
        return False
    t = vals.get("decode_top1")
    if t is None:
        return not bad
    if (agree + excused) / n < float(t):
        return False
    mg = vals.get("decode_max_gap")
    if mg is None or vals.get("decode_bad_rate") is not None:
        return True
    return n_over_max_gap(bad, vals) == 0


def n_over_max_gap(bad: list, vals: dict) -> int:
    """Non-near-tie mismatches whose oracle gap is >= decode_max_gap, or unknown (a top-k lower bound: fail closed)."""
    mg = vals.get("decode_max_gap")
    if mg is None:
        return 0
    return sum(1 for b in bad if b.get("gap") is None or float(b["gap"]) >= float(mg))


def off_rows(bad: list, vals: dict) -> dict:
    """The row index k of EVERY non-near-tie mismatch (`off_k`, len = n_bad) and of the BAD ones (`bad_k`, the rows
    n_over_max_gap counts): bucket_oracle pools #fragile / #BAD over DISTINCT oracle rows (`mismatches` keeps 8)."""
    mg = vals.get("decode_max_gap")
    return {"off_k": [int(b["k"]) for b in bad],
            "bad_k": [] if mg is None else
            [int(b["k"]) for b in bad if b.get("gap") is None or float(b["gap"]) >= float(mg)]}


def binom_quantile(n: int, p: float, conf: float) -> int:
    """Smallest k with P(Binomial(n, p) <= k) >= conf (the GATES v2.2 G-S1 rule; one implementation)."""
    from ergo_tpu.runtime.spec_gates import binom_quantile as bq
    return bq(n, p, conf)


def seq_off_allowed(n: int, m: int, rate: float, conf: float) -> int:
    """GATES v2.4 per-sequence bar: the most off-argmax rows (fragile + BAD) a correct sequence of n judged tokens may
    have, = the (1 - (1 - conf) / m) quantile of Binomial(n, rate) (Bonferroni over the m sequences of one verdict, so
    a correct engine whose rows are off with probability <= rate fails ANY of the m sequences with probability <=
    1 - conf under row independence). rate = 1 - the B6a / B6b agree-or-near-tie (0.12)."""
    return binom_quantile(int(n), float(rate), 1.0 - (1.0 - float(conf)) / max(1, int(m)))


def l4_per_prompt_v24(oracle: list, vals: dict) -> list | None:
    """GATES v2.4 L4 oracle part, per prompt (`decode_off_rate` set; None -> the v2.1 share rule of l4_greedy_ok):
    ok iff n > 0 and n_bad (non-near-tie mismatches) <= seq_off_allowed(n, m) over the m compared prompts. Returns
    copies of the oracle entries (the provider's share verdict kept as `ok_share_v21`); counts missing -> not ok.
    Only replaces the v2.1 share rule: with `decode_top1` None (v1 / v2: every token agrees) it is off too."""
    rate = vals.get("decode_off_rate")
    if rate is None or vals.get("decode_top1") is None:
        return None
    m = sum(1 for o in oracle if o.get("ok") is not None)
    out = []
    for o in oracle:
        o = dict(o)
        if o.get("ok") is not None:
            n = int(o.get("n", 0))
            allowed = seq_off_allowed(n, m, rate, vals["decode_seq_conf"])
            o["ok_share_v21"], o["off_allowed"] = o["ok"], allowed
            o["ok"] = bool(n > 0 and "n_bad" in o and int(o["n_bad"]) <= allowed)
        out.append(o)
    return out


def l4_pooled_bad(oracle: list, vals: dict) -> dict | None:
    """GATES v2.3 §6 L4 BAD count (audit #12): over every compared prompt, #BAD (gap >= decode_max_gap or unknown)
    <= the decode_bad_conf quantile of Binomial(#fragile + #BAD, decode_bad_rate) (fragile = non-near-tie mismatch
    below decode_max_gap). None when the rule is off (decode_bad_rate None: v2.1 max-over-n per prompt)."""
    if vals.get("decode_bad_rate") is None or vals.get("decode_top1") is None:
        return None
    comp = [o for o in oracle if o.get("ok") is not None]
    unknown = [i for i, o in enumerate(comp) if "n_over_max_gap" not in o or "n_bad" not in o]
    n_off = sum(int(o.get("n_bad", 0)) for o in comp)
    n_bad = sum(int(o.get("n_over_max_gap", 0)) for o in comp)
    allowed = binom_quantile(n_off, float(vals["decode_bad_rate"]), float(vals["decode_bad_conf"]))
    return {"n_off_argmax": n_off, "n_bad": n_bad, "bad_allowed": allowed, "counts_unknown": len(unknown),
            "ok": bool(not unknown and n_bad <= allowed),
            "bars": {k: vals.get(k) for k in ("decode_max_gap", "decode_bad_rate", "decode_bad_conf")}}


def l3_bar(vals: dict) -> float:
    """BAR = max(p90_min_bar, bar_factor_F * F) (rule fixed before F is known; F = None -> p90_min_bar)."""
    f = vals.get("F")
    lo = float(vals["p90_min_bar"])
    return lo if f is None else max(lo, float(vals["bar_factor_F"]) * float(f))


def seal(ctx: dict | None, name: str, res: dict, *, kind: str = "parity") -> dict:
    """Fail-closed verdict of one gate result (rank 0 / single process): adds contract_sha, n_compared / n_expected
    (as given by the gate), `invalid_reasons` and `status`; ok = True (PASS) | False (FAIL) | None (INVALID).
    kind "parity": n_compared + must-FAIL control mandatory; "meas": counts checked only when given; "bundle":
    counts mandatory, no control (ladder summary)."""
    res = dict(res)
    ci = contract_info(ctx)
    run_id = ((ctx or {}).get("run") or {}).get("run_id")
    if run_id is not None:
        res.setdefault("run_id", run_id)       # the deferred checker matches it against oracle_todo.json
    res["contract_sha"] = ci["sha"]
    res["contract_path"] = ci["path"]
    reasons = list(res.get("invalid_reasons") or [])
    _cfg = (ctx or {}).get("cfg")
    if _cfg is not None and getattr(getattr(_cfg, "runtime", None), "embed_pert_seed", None) is not None:
        reasons.append(f"diagnostic run: runtime.embed_pert_seed={_cfg.runtime.embed_pert_seed} (never evidence)")
    if ci["error"]:
        reasons.append(ci["error"])
    if ci["values_missing"]:
        reasons.append(f"contract values missing: {ci['values_missing']}")
    if res.get("bars_overridden") and gate_spec(ctx).get("allow_bar_override") != "TINY":
        reasons.append(f"contract bars overridden: {res['bars_overridden']}")
    ok = res.get("ok")
    if ok is None:
        reasons.append("ok is null")
    has_counts = "n_compared" in res and "n_expected" in res
    if kind in ("parity", "bundle") and not has_counts:
        reasons.append("n_compared / n_expected missing")
    if has_counts and (res["n_compared"] is None or res["n_expected"] is None
                       or int(res["n_compared"]) != int(res["n_expected"]) or int(res["n_expected"]) <= 0):
        reasons.append(f"n_compared {res['n_compared']} != n_expected {res['n_expected']}")
    if kind == "parity":
        ctl = res.get("control")
        if not isinstance(ctl, dict):
            reasons.append("must-FAIL control missing")
        elif ctl.get("ok") is not False:
            reasons.append(f"must-FAIL control did not fail (control ok={ctl.get('ok')!r}): the gate cannot "
                           "discriminate")
    res["invalid_reasons"] = reasons
    res["status"] = INVALID if reasons else (PASS if ok else FAIL)
    res["ok"] = {PASS: True, FAIL: False, INVALID: None}[res["status"]]
    res["gate"] = name
    return res


def status_of(res: Any) -> str:
    """PASS | FAIL | INVALID of a (sealed) gate result; anything without a status is INVALID."""
    if not isinstance(res, dict):
        return INVALID
    st = res.get("status")
    return st if st in (PASS, FAIL, INVALID, SKIPPED) else INVALID


def publish_verdict(ctx: dict | None, name: str, res: dict) -> None:
    """Rank 0: store the verdict of gate `name` for the followers (no-op single-process)."""
    ch = (ctx or {}).get("channel")
    if ch is None or int((ctx or {}).get("num_processes") or 1) <= 1 or (ctx or {}).get("rank", 0) != 0:
        return
    keep = ("ok", "status", "n_compared", "n_expected", "contract_sha", "invalid_reasons")
    ch.store.set(ch._k("gate", name), json.dumps({k: res.get(k) for k in keep}, default=str).encode())


def finish(ctx: dict | None, name: str, res: dict, *, kind: str = "parity") -> dict:
    """Rank 0 seals and publishes its verdict; followers block for it (abort-aware) so they never exit while rank 0
    still runs the oracle, and adopt rank 0's status. Single-process runs return the sealed result."""
    ch = (ctx or {}).get("channel")
    multi = ch is not None and int((ctx or {}).get("num_processes") or 1) > 1
    if not multi or (ctx or {}).get("rank", 0) == 0:
        res = seal(ctx, name, res, kind=kind)
        if multi:
            publish_verdict(ctx, name, res)
        return res
    key = ch._k("gate", name)
    wait_s = float(gate_spec(ctx).get("follower_wait_s", 4 * 3600))
    deadline = time.monotonic() + wait_s
    while True:
        try:
            raw = ch._probe(key)
        except Exception:      # noqa: BLE001  (unknown reading: poll again)
            raw = None
        if raw is not None:
            v = json.loads(raw)
            st = v.get("status") if v.get("status") in (PASS, FAIL, INVALID) else INVALID     # unsealed: fail closed
            return dict(res, **{k: v.get(k) for k in v if k not in ("ok", "status")}, status=st,
                        ok={PASS: True, FAIL: False, INVALID: None}[st], role="follower", gate=name)
        ab = ch.aborted()
        if ab is not None:
            return dict(res, ok=None, status=INVALID, role="follower", aborted=ab, gate=name)
        if time.monotonic() >= deadline:
            return dict(res, ok=None, status=INVALID, role="follower", gate=name,
                        error=f"no verdict from rank 0 after {wait_s:.0f} s")
        ch.heartbeat()
        time.sleep(2.0)


def gate_progress(ctx: dict | None, name: str, **fields) -> dict:
    """Audit B6: the device-side evidence of a gate (health, replicas_equal, determinism, absolute scores, ...) as a
    `gate_progress` event BEFORE any oracle call, so stopping a long oracle loses nothing measured on the pod; also
    written to <run_dir>/gate-<name>.progress.rank<r>.json when the run names its run_dir (run.paths.run_dir).
    Evidence only, never a verdict; best effort (an error is recorded in the event, never raised)."""
    rec = {"gate": name, "rank": int((ctx or {}).get("rank", 0) or 0), **fields}
    try:
        from ergo_tpu.runtime import observe
        observe.log("gate_progress", **rec)
    except Exception as e:  # noqa: BLE001
        rec["log_error"] = repr(e)
    run_dir = (((ctx or {}).get("run") or {}).get("paths") or {}).get("run_dir")
    if run_dir:
        try:
            d = Path(run_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"gate-{name}.progress.rank{rec['rank']}.json").write_text(
                json.dumps(rec, indent=1, default=str), encoding="utf-8")
        except OSError as e:
            rec["write_error"] = repr(e)
    return rec


# ------------------------------------------------------------------------------------------------ oracle providers
class OracleMiss(LookupError):
    """The configured oracle source has no entry for this request (INVALID; never an inline fallback)."""


class OracleDeferred(OracleMiss):
    """gate.oracle = "defer": the request was written to oracle_todo.json; the verdict comes later from
    `scripts/oracle_precompute.py --todo` on a CPU host (the gate result stays INVALID until then)."""


ORACLE_MODES = ("auto", "cache", "inline", "defer")
INLINE_FLAVORS = ("tiny", "small")        # synthetic models: the inline rank-0 oracle is allowed without a flag


def rows_from_logprobs(lsm: np.ndarray, ids: list[int], k: int = 20, *, keep_full: bool = True) -> dict:
    """Oracle rows predicting ids[1:] from log-softmax rows lsm [n >= len(ids)-1, V] (float64):
    target_logprob, argmax, max_logprob, topk_ids, topk_logprob [n, k] (+ the full rows when keep_full)."""
    n = len(ids) - 1
    lsm = np.asarray(lsm, np.float64)[:n]
    tgt = np.asarray(ids[1:], np.int64)
    k = min(int(k), lsm.shape[-1])
    part = np.argpartition(-lsm, k - 1, axis=-1)[:, :k] if k < lsm.shape[-1] else np.tile(np.arange(k), (n, 1))
    order = np.lexsort((part, -np.take_along_axis(lsm, part, -1)), axis=-1)   # by logprob desc, then id asc
    top = np.take_along_axis(part, order, -1)
    out = {"target_logprob": lsm[np.arange(n), tgt], "argmax": lsm.argmax(-1), "max_logprob": lsm.max(-1),
           "topk_ids": top, "topk_logprob": np.take_along_axis(lsm, top, -1)}
    if keep_full:
        out["lsm"] = lsm
    return out


def _shift_rows(rows: dict) -> dict:
    return {k: np.asarray(v)[1:] for k, v in rows.items()}


def oracle_mode(ctx: dict | None) -> str:
    """gate.oracle: auto (default: cache when gate.oracle_cache is set, else inline only on synthetic models),
    cache (cache only; a miss is INVALID), inline (explicit: rank-0 StreamOracle in-process), defer (B4)."""
    m = str(gate_spec(ctx).get("oracle", "auto"))
    if m not in ORACLE_MODES:
        raise ValueError(f"gate.oracle {m!r} not in {ORACLE_MODES}")
    return m


def synthetic_model(ctx: dict | None) -> bool:
    """True for the synthetic TINY / SMALL checkpoints (run.model.config `model_flavor`); anything unreadable is
    treated as the real model (fail closed)."""
    try:
        return str(hf_config(ctx or {}).get("model_flavor", "")) in INLINE_FLAVORS
    except Exception:  # noqa: BLE001  (no readable config -> not a synthetic model)
        return False


def partial_layer_run(ctx: dict | None) -> bool:
    """A reduced-layer bring-up run (runtime.num_layers_override < the checkpoint's num_hidden_layers)."""
    cfg = (ctx or {}).get("cfg")
    try:
        n = cfg.runtime.num_layers_override
        return n is not None and int(n) < int(cfg.model.num_hidden_layers)
    except Exception:  # noqa: BLE001  (no cfg -> not known to be partial)
        return False


def oracle_inline_allowed(ctx: dict) -> bool:
    """The rank-0 inline oracle runs only on a synthetic TINY / SMALL model, or when asked for explicitly
    (gate.oracle = "inline") on a PARTIAL-layer real run (docs/GATES.md §1; DR#4, DR#8: never inline on the full
    real model; review:0 #9: the explicit flag alone no longer allows it on the full-depth model)."""
    if synthetic_model(ctx):
        return True
    return oracle_mode(ctx) == "inline" and partial_layer_run(ctx)


def oracle_key_params(ctx: dict) -> dict:
    """B4 cache key parameters of the gate oracle (everything but the ids): checkpoint index sha, mode engine, the
    run's mxfp8_act / route-weight rounding, the oracle shared layout, the oracle code sha."""
    from ergo_tpu.reference import cache as C
    rt = ctx["cfg"].runtime
    return C.key_params(source=ctx["source"], mode="engine", mxfp8_act=bool(rt.mxfp8_act),
                        shared_layout=oracle_shared_layout(ctx),
                        round_route_bf16=bool(rt.round_route_weights_bf16))


class _FixedLogits:
    """`prefill_logits(ids)` over precomputed f32 logits (a cache entry's full rows, or the deferred checker's)."""

    def __init__(self, table: dict):
        self.table = table

    def prefill_logits(self, ids):
        lg = self.table.get(tuple(int(i) for i in ids))
        if lg is None:
            raise OracleMiss(f"no oracle logits for a {len(ids)}-token sequence")
        return np.asarray(lg, np.float32)


def rows_from_entry(entry, ids: list[int], k: int) -> dict:
    """Gate rows (as `rows_from_logprobs`) from a B4 cache entry: bitwise the inline rows when the entry holds the
    full f32 logits (TINY), else its top-k rows (k <= stored k)."""
    if "logits" in entry:
        return rows_from_logprobs(log_softmax(entry["logits"]), ids, k)
    n = len(ids) - 1
    kk = min(int(k), int(np.asarray(entry["topk_ids"]).shape[-1]))
    return {"target_logprob": np.asarray(entry["target_logprob"], np.float64)[:n],
            "argmax": np.asarray(entry["argmax"], np.int64)[:n],
            "max_logprob": np.asarray(entry["max_logprob"], np.float64)[:n],
            "topk_ids": np.asarray(entry["topk_ids"], np.int64)[:n, :kk],
            "topk_logprob": np.asarray(entry["topk_logprob"], np.float64)[:n, :kk]}


def greedy_check_from_topk(ctx: dict, entry, prompt: list[int], gen: list[int]) -> dict | None:
    """`oracle_greedy_check` from a top-k cache entry of prompt + gen[:-1] (no full rows). The strict-thinking mask
    is rebuilt from the entry's special-id logprobs (gaps are mask-invariant: the mask shifts a row by a constant).
    A token outside the top-k has logprob <= the k-th: decided when that bound already settles the verdict, else
    None (ambiguous -> a miss, never a guess)."""
    from ergo_tpu.config import CTRL
    near_tie = float(contract_values(ctx)[0]["near_tie"])
    sp = set(special_ids(ctx, ctx["cfg"].model.vocab_size))
    stored_sp = {int(i) for i in entry["special_ids"]}
    if not sp <= stored_sp:
        return None
    tk_i = np.asarray(entry["topk_ids"], np.int64)
    tk_l = np.asarray(entry["topk_logprob"], np.float64)
    spi = [int(i) for i in entry["special_ids"]]
    spl = np.asarray(entry["special_logprob"], np.float64)
    ctrl2 = CTRL["ctrl2"]
    thinking = prompt[-1] == CTRL["ctrl1"]
    think_len = 0

    def lp(r: int, tok: int, masked: set):
        """(logprob or upper bound, exact?) of tok in row r."""
        if tok in masked:
            return -math.inf, True
        hit = np.flatnonzero(tk_i[r] == tok)
        if hit.size:
            return float(tk_l[r, hit[0]]), True
        if tok in spi:
            return float(spl[r, spi.index(tok)]), True
        return float(tk_l[r, -1]), False

    agree, excused, bad, ctl_bad = 0, 0, [], 0
    for k, tok in enumerate(gen):
        r = len(prompt) - 1 + k
        masked = (sp - {ctrl2}) if thinking else set()
        if thinking and think_len == 0:
            masked = masked | {ctrl2}
        cand = [j for j in range(tk_i.shape[1]) if int(tk_i[r, j]) not in masked]
        if not cand or (cand[0] == tk_i.shape[1] - 1 and tk_l[r, cand[0]] <= tk_l[r, -1]):
            return None                              # the masked argmax may lie outside the stored top-k
        am, lam = int(tk_i[r, cand[0]]), float(tk_l[r, cand[0]])
        if am == tok:
            agree += 1
        else:
            lt, exact = lp(r, int(tok), masked)
            gap = lam - lt
            if exact and gap < near_tie:
                excused += 1
            elif gap >= near_tie:
                bad.append({"k": k, "engine": int(tok), "oracle": am, "gap": gap if exact else None,
                            "gap_lower_bound": None if exact else gap})
            else:
                return None
        if k + 1 < len(gen):
            nt = int(gen[k + 1])
            if am != nt:
                ln, exact = lp(r, nt, masked)
                if lam - ln >= near_tie:
                    ctl_bad += 1
                elif not exact:
                    return None
        if thinking:
            think_len += 1
            if tok == ctrl2:
                thinking = False
    n_ctl = len(gen) - 1
    vals = contract_values(ctx)[0]
    return {"n": len(gen), "agree": agree, "excused": excused, "mismatches": bad[:8], "n_bad": len(bad),
            "n_over_max_gap": n_over_max_gap(bad, vals), **off_rows(bad, vals),
            "ok": l4_greedy_ok(vals, len(gen), agree, excused, bad), "control": {"n": n_ctl, "bad": ctl_bad, "ok": (ctl_bad == 0) if n_ctl > 0 else None},
            "from": "topk"}


class InlineOracle:
    """Rank-0 StreamOracle computed in this process: only with gate.oracle = "inline" or on a synthetic model
    (`oracle_inline_allowed`); the real model reads the B4 cache (`gate.oracle_cache`, miss = INVALID)."""
    source = "inline"

    def __init__(self, ctx: dict, oracle=None):
        self.ctx = ctx
        self._o = oracle

    @property
    def oracle(self):
        if self._o is None:
            self._o = make_oracle(self.ctx)
        return self._o

    def prefill_rows(self, ids: list[int], engine: dict | None = None) -> dict:
        k = int(contract_values(self.ctx)[0].get("oracle_topk", 20))
        return rows_from_logprobs(log_softmax(_np(self.oracle.prefill_logits(ids))), ids, k)

    def residual_taps(self, ids: list[int], layers: list[int]) -> dict:
        taps = self.oracle.residual_taps(ids, layers)
        return {int(i): {k: _np(v) for k, v in t.items() if k in ("h_in", "h_out", "xf", "idx")}
                for i, t in taps.items()}

    def greedy_check(self, prompt: list[int], gen: list[int]) -> dict:
        return oracle_greedy_check(self.ctx, self.oracle, prompt, gen)

    def tensor_source(self):
        return tensor_source(self.ctx)


class CacheOracle:
    """Oracle results from the B4 cache (`ergo_tpu.reference.cache`): `gate.oracle_cache` = a local dir or a gs://
    prefix (entries copied by key to `gate.oracle_cache_local`, default /dev/shm/ergo/oracle-cache). A miss, an
    unreadable / mismatching entry or an unusable cache -> OracleMiss -> INVALID. `ctx["oracle_store"]` injects a
    store (tests): its `prefill_rows(ids)`, `residual_taps(ids, layers)`, `greedy_check(prompt, gen)` are used when
    present, else its `entry(ids)` / `taps(ids, layers)` (cache.GateStore)."""
    source = "cache"

    def __init__(self, ctx: dict, location: str | None):
        self.ctx = ctx
        self.location = location
        self.store = ctx.get("oracle_store")
        self.error = None
        if self.store is None:
            if not location:
                self.error = "gate.oracle = 'cache' needs gate.oracle_cache"
                return
            try:
                from ergo_tpu.reference import cache as C
                cache = C.open_cache(location, local_dir=gate_spec(ctx).get("oracle_cache_local"))
                self.store = C.GateStore(cache, oracle_key_params(ctx))
            except Exception as e:  # noqa: BLE001  (unusable cache: every lookup is a miss)
                self.error = f"oracle cache unavailable: {e!r}"

    def _miss(self, what: str) -> OracleMiss:
        errs = getattr(getattr(self.store, "cache", None), "errors", None) or []
        tail = f"; {errs[-1]}" if errs else ""
        return OracleMiss(self.error or f"oracle cache miss: {what} ({self.location}){tail}")

    def _call(self, method: str, *args):
        fn = getattr(self.store, method, None) if self.store is not None else None
        return fn(*args) if callable(fn) else None

    def _entry(self, ids):
        e = self._call("entry", list(ids))
        if e is None:
            raise self._miss(f"{len(ids)}-token entry")
        return e

    def prefill_rows(self, ids, engine: dict | None = None):
        if callable(getattr(self.store, "prefill_rows", None)):
            r = self._call("prefill_rows", list(ids))
            if r is None:
                raise self._miss("prefill_rows")
            return {k: np.asarray(v) for k, v in dict(r).items()}
        k = int(contract_values(self.ctx)[0].get("oracle_topk", 20))
        return rows_from_entry(self._entry(ids), list(ids), k)

    def residual_taps(self, ids, layers):
        name = "residual_taps" if callable(getattr(self.store, "residual_taps", None)) else "taps"
        r = self._call(name, list(ids), list(layers))
        if r is None:
            raise self._miss(f"taps of layers {list(layers)}")
        missing = [i for i in layers if int(i) not in {int(k) for k in r}]
        if missing:
            raise OracleMiss(f"oracle cache has no taps for layers {missing}")
        return {int(i): {k: np.asarray(v) for k, v in t.items()} for i, t in r.items()}

    def greedy_check(self, prompt, gen):
        if callable(getattr(self.store, "greedy_check", None)):
            r = self._call("greedy_check", list(prompt), list(gen))
            if r is None:
                raise self._miss("greedy_check")
            return r
        if not gen:
            return oracle_greedy_check(self.ctx, None, list(prompt), [])
        ids = list(prompt) + list(gen[:-1])
        e = self._entry(ids)
        if "logits" in e:
            return oracle_greedy_check(self.ctx, _FixedLogits({tuple(ids): e["logits"]}), list(prompt), list(gen))
        r = greedy_check_from_topk(self.ctx, e, list(prompt), list(gen))
        if r is None:
            raise OracleMiss("oracle cache top-k rows cannot decide this greedy check (ambiguous): defer it")
        return r

    def tensor_source(self):
        return tensor_source(self.ctx)


class DeniedOracle:
    """The real model without a configured oracle: every request is INVALID (no silent inline fallback)."""
    source = "none"

    def __init__(self, ctx: dict):
        self.ctx = ctx

    def _deny(self, *a, **k):
        raise OracleMiss("no oracle: set gate.oracle_cache (B4 cache) or gate.oracle = 'defer'; the inline rank-0 "
                         "oracle runs only on synthetic models or (gate.oracle = 'inline') a partial-layer run")

    prefill_rows = residual_taps = greedy_check = _deny


def oracle_todo_path(ctx: dict) -> Path:
    """gate.oracle_todo, else <run_dir>/oracle_todo.json (run.paths.run_dir or <root>/runs/<run_id>)."""
    spec = gate_spec(ctx)
    if spec.get("oracle_todo"):
        return Path(spec["oracle_todo"])
    run = ctx.get("run") or {}
    paths = dict(run.get("paths") or {})
    root = paths.get("root", "/dev/shm/ergo")
    return Path(paths.get("run_dir") or f"{root}/runs/{run.get('run_id', 'unknown')}") / "oracle_todo.json"


_TODO_SPEC_KEYS = ("bars_override", "allow_bar_override", "contract_path", "oracle_shared_layout",
                   "oracle_cache")
_GATE_OF = {"prefill_rows": "prefill_parity", "greedy_check": "decode_parity"}


class DeferOracle:
    """gate.oracle = "defer" (PLAN B4, DP9): every prefill_rows / greedy_check request is appended to
    oracle_todo.json (with the engine rows of the prefill prompt, so the checker recomputes the same verdict); a
    cache hit (gate.oracle_cache set) is answered at once, anything else raises OracleDeferred (INVALID until
    `scripts/oracle_precompute.py --todo` completes it). residual_taps are never deferred: cache or INVALID.
    `gate`: the gate the items belong to (default by kind: prefill_rows -> prefill_parity, greedy_check ->
    decode_parity); bucket_oracle passes its own name so its lane items never replace decode_parity's."""
    source = "defer"

    def __init__(self, ctx: dict, cache: "CacheOracle | None", gate: str | None = None):
        self.ctx = ctx
        self.cache = cache
        self.gate = gate
        self.path = oracle_todo_path(ctx)
        self._fresh = True          # first _add of this gate call drops the gate's items of an earlier call

    def _header(self) -> dict:
        ctx = self.ctx
        rt = ctx["cfg"].runtime
        try:
            kp = oracle_key_params(ctx)
        except Exception as e:  # noqa: BLE001
            kp = {"error": repr(e)}
        spec = gate_spec(ctx)
        return {"version": 1, "run_id": (ctx.get("run") or {}).get("run_id"),
                "contract_sha": contract_info(ctx)["sha"],
                "gate_spec": {k: spec[k] for k in _TODO_SPEC_KEYS if k in spec},
                "vocab_size": int(ctx["cfg"].model.vocab_size),
                "special_ids": [int(i) for i in special_ids(ctx, int(ctx["cfg"].model.vocab_size))],
                "mxfp8_act": bool(rt.mxfp8_act), "round_route_weights_bf16": bool(rt.round_route_weights_bf16),
                "shared_layout": oracle_shared_layout(ctx), "key_params": kp, "items": []}

    def _add(self, item: dict) -> None:
        """Review fix (review:0 #5): a todo written by another run_id or contract (stale / shared gate.oracle_todo)
        is replaced by a fresh header, never appended to; within the run, a new call of the same gate replaces that
        gate's earlier items, so the todo always describes the latest gate result."""
        if getattr(self, "_head", None) is None:
            self._head = self._header()
        head = json.loads(json.dumps(self._head))
        todo = None
        if self.path.exists():
            try:
                todo = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                todo = None
        if not isinstance(todo, dict) or any(todo.get(k) != head[k] for k in ("run_id", "contract_sha",
                                                                             "key_params")):
            todo = head
        if self._fresh:
            todo["items"] = [it for it in todo.get("items", []) if it.get("gate") != item["gate"]]
            self._fresh = False
        todo["items"].append(item)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(todo), encoding="utf-8")
        tmp.replace(self.path)

    def _try_cache(self, method: str, *args):
        if self.cache is None:
            return None
        try:
            return getattr(self.cache, method)(*args)
        except OracleMiss:
            return None

    def prefill_rows(self, ids, engine: dict | None = None):
        self._add({"gate": self.gate or _GATE_OF["prefill_rows"], "kind": "prefill_rows",
                   "ids": [int(i) for i in ids],
                   "engine": {k: np.asarray(v).tolist() for k, v in (engine or {}).items()}})
        r = self._try_cache("prefill_rows", ids)
        if r is None:
            raise OracleDeferred(f"oracle deferred: {len(ids)}-token prefill (see {self.path.name})")
        return r

    def greedy_check(self, prompt, gen):
        self._add({"gate": self.gate or _GATE_OF["greedy_check"], "kind": "greedy_check",
                   "prompt": [int(i) for i in prompt],
                   "gen": [int(i) for i in gen]})
        r = self._try_cache("greedy_check", prompt, gen)
        if r is None:
            raise OracleDeferred(f"oracle deferred: greedy check of a {len(prompt)}-token prompt "
                                 f"(see {self.path.name})")
        return r

    def residual_taps(self, ids, layers):
        if self.cache is None:
            raise OracleMiss("gate.oracle = 'defer' does not defer layer taps: set gate.oracle_cache (B4)")
        return self.cache.residual_taps(ids, layers)

    def tensor_source(self):
        return tensor_source(self.ctx)


def oracle_provider(ctx: dict, gate: str | None = None):
    """gate.oracle (`oracle_mode`): inline (explicit) -> InlineOracle; defer -> DeferOracle (+ cache when set);
    gate.oracle_cache / ctx["oracle_store"] / cache -> CacheOracle (miss = INVALID, no inline fallback); else
    InlineOracle on synthetic models only, DeniedOracle (every request INVALID) on the real model. `gate`: the name
    deferred items are filed under (DeferOracle; None = by request kind, as before)."""
    mode = oracle_mode(ctx)
    if mode == "inline":
        # review:0 #9: explicit inline only on synthetic models or a partial-layer real run; else every request is
        # INVALID (DeniedOracle), never a rank-0 oracle on the full real model
        return InlineOracle(ctx) if oracle_inline_allowed(ctx) else DeniedOracle(ctx)
    loc = gate_spec(ctx).get("oracle_cache")
    cache = CacheOracle(ctx, loc) if (loc or ctx.get("oracle_store") is not None or mode == "cache") else None
    if mode == "defer":
        return DeferOracle(ctx, cache, gate=gate)
    if cache is not None:
        return cache
    return InlineOracle(ctx) if oracle_inline_allowed(ctx) else DeniedOracle(ctx)


# ------------------------------------------------------------------------------------------------ oracle verdicts
def prefill_oracle_verdict(prompts: list[list[int]], ours: list[dict], rows_list: list, vals: dict, bar: float,
                           base_ok: bool) -> dict:
    """The oracle part of L3 (shared by prefill_parity and the deferred checker): per prompt l3_compare + the
    must-FAIL control (engine rows vs oracle rows shifted by one); rows_list[i] is the oracle rows or an OracleMiss."""
    out, invalid, ctl_each, n_cmp, ok = [], [], [], 0, bool(base_ok)
    for p, o, rows in zip(prompts, ours, rows_list):
        if isinstance(rows, Exception):
            invalid.append(f"prompt len {len(p)}: {rows}")
            out.append({"len": len(p), "ok": None,
                        "oracle": "deferred" if isinstance(rows, OracleDeferred) else "miss"})
            continue
        r = dict(l3_compare(o, rows, vals, bar), len=len(p))
        n_cmp += r["n"]
        ok &= r["ok"]
        c = l3_compare({k: np.asarray(v)[:-1] for k, v in o.items()}, _shift_rows(rows), vals, bar)
        ctl_each.append(bool(c["ok"]))
        r["control_p90"] = c["p90_abs_dlogprob"]
        r["control_ok"] = bool(c["ok"])
        out.append(r)
    # review:0 #3: the control must fail on EVERY compared prompt; one prompt whose shifted control passes shows the
    # gate cannot discriminate there (control ok=True -> INVALID). No compared prompt -> ok None (INVALID too).
    return {"prompts": out, "control": {"what": "engine rows vs oracle rows shifted by one (must fail on every prompt)",
                                        "per_prompt_ok": ctl_each,
                                        "ok": (any(ctl_each) if ctl_each else None)},
            "n_compared": n_cmp, "invalid_reasons": invalid, "ok": bool(ok)}


def reprefill_ok(res: dict) -> bool:
    """The decode vs re-prefill verdict of an L4 result: v2.3 the pooled re-prefill judge (`decode_vs_reprefill_ok`),
    v1 every non-thinking prompt's max gap < decode_reprefill_gap."""
    if "decode_vs_reprefill_ok" in res:
        return bool(res["decode_vs_reprefill_ok"])
    return all(r is None or r["ok"] for r in (res.get("decode_vs_reprefill") or []))


def decode_oracle_verdict(res: dict, prompts: list[list[int]], checks: list, exp: list[int], vals: dict, *,
                          device_ok: bool | None = None, pooled_fn=None) -> dict:
    """The oracle part of L4 (shared by decode_parity and the deferred checker): checks[i] = greedy_check result or
    an OracleMiss; the device-side parts (health, batched == solo, re-prefill) are read from `res`. `vals` = the
    contract values of the run (REQUIRED: a silent None would switch the v2.3 count rule off, gate-calib review #2).
    v2.3 (decode_bad_rate set): the BAD gaps are counted over all prompts (l4_pooled_bad); v2.4 (decode_off_rate
    set): the per-prompt part is the binomial off-argmax count (l4_per_prompt_v24); a re-prefill judge control
    (`res["reprefill_control"]`) that did not fail makes the result INVALID.
    device_ok: None (decode_parity) = health and batched == solo and re-prefill, read from `res`; bucket_oracle passes
    its own device part (health only: its lanes are judged by the oracle, not by the re-prefill judge).
    pooled_fn: None = l4_pooled_bad(oracle, vals) (decode_parity); bucket_oracle pools over distinct oracle rows."""
    if not isinstance(vals, dict):
        raise TypeError("decode_oracle_verdict needs the run's contract values (vals)")
    oracle, invalid = [], []
    for p, c in zip(prompts, checks):
        if isinstance(c, Exception):
            invalid.append(f"prompt len {len(p)}: {c}")
            oracle.append({"n": 0, "ok": None, "oracle": "deferred" if isinstance(c, OracleDeferred) else "miss"})
        else:
            oracle.append(c)
    oracle = l4_per_prompt_v24(oracle, vals) or oracle
    ctls = [o.get("control") or {} for o in oracle]
    any_ctl = [c for c in ctls if c.get("ok") is not None]
    compared = [o for o in oracle if o.get("ok") is not None]
    pooled = (pooled_fn or l4_pooled_bad)(oracle, vals)
    rctl = res.get("reprefill_control")
    if rctl is not None and rctl.get("ok") is not False:
        invalid.append(f"re-prefill judge must-FAIL control did not fail (ok={rctl.get('ok')!r})")
    if device_ok is None:
        device_ok = bool(res.get("health")) and bool(res.get("batched_eq_solo")) and reprefill_ok(res)
    ok = bool(device_ok) and all(o.get("ok") is not False for o in oracle) and (pooled is None or pooled["ok"])
    return {"oracle": oracle, "l4_pooled_bad": pooled,
            "n_compared": sum(min(int(o.get("n", 0)), e) for o, e in zip(oracle, exp)),   # capped per prompt
            "n_expected": sum(exp),
            # review:0 #3: the control must fail on EVERY compared prompt (a prompt with no control verdict, e.g. one
            # generated token, also leaves it undecided -> INVALID)
            "control": {"what": "generated tokens shifted by one vs the same oracle rows (must fail on every prompt)",
                        "bad": sum(int(c.get("bad", 0)) for c in any_ctl),
                        "per_prompt_ok": [c.get("ok") for c in ctls],
                        "ok": (None if not any_ctl or len(any_ctl) < len(compared)
                               else any(c["ok"] for c in any_ctl))},
            "invalid_reasons": invalid, "ok": bool(ok)}


def l4_pooled_bad_rows(oracle: list, prompts: list[list[int]], tokens: list[list[int]], vals: dict) -> dict | None:
    """The v2.3 pooled BAD count of l4_pooled_bad (same bars, same binomial rule) with the DISTINCT oracle row as the
    unit (GATES §6 bucket_oracle): a row is (prompt, gen[:k+1]) (its oracle context prompt + gen[:k] and the engine
    token gen[k]), so a row shared by several lanes (an identical sequence, or the common prefix of two lanes of one
    prompt before they diverge) counts once in #fragile + #BAD and once in #BAD. Needs every compared entry's full row
    lists (off_k / bad_k, consistent with n_bad / n_over_max_gap); otherwise counts_unknown (never ok)."""
    if vals.get("decode_bad_rate") is None or vals.get("decode_top1") is None:
        return None
    off, bad, unknown, n_off_seq, n_bad_seq = set(), set(), 0, 0, 0
    for o, p, g in zip(oracle, prompts, tokens):
        if o.get("ok") is None:
            continue
        ok_, bk = o.get("off_k"), o.get("bad_k")
        if ok_ is None or bk is None or len(ok_) != int(o.get("n_bad", -1)) or \
                len(bk) != int(o.get("n_over_max_gap", -1)) or not set(bk) <= set(ok_):
            unknown += 1
            continue
        pt, gt = tuple(int(x) for x in p), [int(x) for x in g]
        off |= {(pt, tuple(gt[:int(k) + 1])) for k in ok_}
        bad |= {(pt, tuple(gt[:int(k) + 1])) for k in bk}
        n_off_seq += len(ok_)
        n_bad_seq += len(bk)
    allowed = binom_quantile(len(off), float(vals["decode_bad_rate"]), float(vals["decode_bad_conf"]))
    return {"unit": "distinct oracle row (prompt, gen[:k+1])", "n_off_argmax": len(off), "n_bad": len(bad),
            "bad_allowed": allowed, "counts_unknown": unknown,
            "ok": bool(not unknown and len(bad) <= allowed),
            "per_sequence_sums": {"n_off_argmax": n_off_seq, "n_bad": n_bad_seq},       # report-only (multiplicity)
            "bars": {k: vals.get(k) for k in ("decode_max_gap", "decode_bad_rate", "decode_bad_conf")}}


def bucket_oracle_verdict(res: dict, prompts: list[list[int]], tokens: list[list[int]], checks: list, exp: list[int],
                          vals: dict) -> dict:
    """bucket_oracle's verdict (GATES §6 bucket_oracle; the gate and its deferred seal share it): lanes with the same
    prompt AND the same tokens are ONE sequence (judged once; a miss on any of its lanes counts); the L4 oracle part
    (decode_oracle_verdict, device part = health only) runs over the m DISTINCT sequences (v2.4 per-sequence bar with
    that m; control must fail on every distinct sequence), and the v2.3 pooled BAD count is over distinct oracle rows
    (l4_pooled_bad_rows). `lane_sequence[i]` = the distinct sequence of lane i (report: which lanes share it)."""
    counts = (len(prompts), len(tokens), len(checks), len(exp))
    n = min(counts)                      # unequal counts (a stale / partial todo): judged as far as they go, INVALID
    prompts, tokens, checks, exp = prompts[:n], tokens[:n], checks[:n], exp[:n]
    index: dict[tuple, int] = {}
    lane_seq, rep_lane = [], []
    for i, (p, g) in enumerate(zip(prompts, tokens)):
        key = (tuple(int(x) for x in p), tuple(int(x) for x in g))
        if key not in index:
            index[key] = len(rep_lane)
            rep_lane.append(i)
        lane_seq.append(index[key])
    seq_checks = []
    for j, i in enumerate(rep_lane):
        lanes_j = [x for x, s in enumerate(lane_seq) if s == j]
        miss = next((checks[x] for x in lanes_j if isinstance(checks[x], Exception)), None)
        seq_checks.append(miss if miss is not None else checks[i])
    sp, st = [prompts[i] for i in rep_lane], [tokens[i] for i in rep_lane]
    out = decode_oracle_verdict(res, sp, seq_checks, [int(exp[i]) for i in rep_lane], vals,
                                device_ok=bool(res.get("health")),
                                pooled_fn=lambda oracle, v: l4_pooled_bad_rows(oracle, sp, st, v))
    pooled = out["l4_pooled_bad"]
    if len(set(counts)) != 1:
        out["invalid_reasons"] = list(out["invalid_reasons"]) + [
            f"lane counts differ (prompts / tokens / checks / expected = {counts})"]
    if pooled is not None and pooled["counts_unknown"]:
        out["invalid_reasons"] = list(out["invalid_reasons"]) + [
            f"{pooled['counts_unknown']} oracle entries without consistent off_k / bad_k row lists"]
    out.update(lane_sequence=lane_seq, n_sequences=len(rep_lane), n_lanes=len(prompts),
               unit="distinct sequence (prompt, tokens); pooled rows: distinct (prompt, gen[:k+1])")
    return out


def deferred_summary(checks: list, compared: list, device_ok: bool) -> dict:
    """What a gate run under gate.oracle = "defer" left open: n deferred requests (OracleDeferred), n hard misses
    (other OracleMiss), and `provisional_ok` = some requests deferred, none missed, every device-side check ok and no
    compared unit failed. Only then may a ladder run a `requires` dependent PROVISIONALLY (gate.requires_deferred
    "provisional", ladder.py); the gate itself stays INVALID until `oracle_precompute.py --todo` seals it."""
    n_def = sum(1 for c in checks if isinstance(c, OracleDeferred))
    n_miss = sum(1 for c in checks if isinstance(c, OracleMiss) and not isinstance(c, OracleDeferred))
    return {"n_deferred": n_def, "n_missed": n_miss, "device_ok": bool(device_ok),
            "compared_ok": all(x is not False for x in compared),
            "provisional_ok": bool(n_def > 0 and n_miss == 0 and device_ok and all(x is not False for x in compared))}


def todo_ctx(todo: dict, **extra) -> dict:
    """A minimal gate ctx for the deferred checker: the run's contract sha + bar overrides, vocab, special ids."""
    from types import SimpleNamespace
    mask = np.zeros(int(todo["vocab_size"]), bool)
    mask[[int(i) for i in todo["special_ids"]]] = True
    rt = SimpleNamespace(mxfp8_act=bool(todo.get("mxfp8_act", True)),
                         round_route_weights_bf16=bool(todo.get("round_route_weights_bf16", False)))
    cfg = SimpleNamespace(model=SimpleNamespace(vocab_size=int(todo["vocab_size"])), runtime=rt)
    run = {"run_id": todo.get("run_id"), "gate": dict(todo.get("gate_spec") or {}),
           "contract_sha": todo.get("contract_sha")}
    return dict(dict(cfg=cfg, mask=mask, run=run, rank=0, num_processes=1, channel=None), **extra)


def complete_deferred(todo: dict, results: dict[str, dict], provider, ctx: dict | None = None) -> dict[str, dict]:
    """Re-seal deferred gate results (PLAN B4: defer + check == inline verdict). results: {gate: its rank-0 JSON};
    provider: any oracle (prefill_rows(ids) / greedy_check(prompt, gen)) on the checker host. Every recorded request
    of a gate is recomputed, so hits and deferred prompts are judged by the same oracle. -> {gate: sealed result}."""
    ctx = ctx or todo_ctx(todo)
    vals, _ = contract_values(ctx)
    out, pair_rows = {}, {}
    for gate in sorted({it["gate"] for it in todo.get("items", [])}):
        res = {k: v for k, v in dict(results[gate]).items()
               if k not in ("status", "ok", "invalid_reasons", "contract_sha", "contract_path", "deferred")}
        items = [it for it in todo["items"] if it["gate"] == gate]
        res["oracle_source"] = f"deferred:{getattr(provider, 'source', '?')}"
        mismatch = []      # review:0 #5: a stale / shared todo must never re-seal another attempt's result
        if todo.get("run_id") != res.get("run_id"):
            mismatch.append(f"oracle_todo run_id {todo.get('run_id')!r} != result run_id {res.get('run_id')!r}")
        if gate in PREFILL_GATES:
            prompts = [it["ids"] for it in items]
            ours = [{k: np.asarray(v) for k, v in it["engine"].items()} for it in items]
            rows = []
            for p in prompts:
                try:
                    rows.append(provider.prefill_rows(p))
                except OracleMiss as e:
                    rows.append(e)
            det = res.get("determinism")
            base = bool(res.get("health")) and bool(res.get("replicas_equal")) and \
                (det is None or bool(det.get("bitwise_equal")))
            if [len(p) for p in prompts] != list(res.get("prompt_lens") or []):
                mismatch.append(f"todo prompt lengths {[len(p) for p in prompts]} != result prompt_lens "
                                f"{res.get('prompt_lens')}")
            pair_rows[gate] = (ours, rows)
            res.update(prefill_oracle_verdict(prompts, ours, rows, vals, l3_bar(vals), base))
            absolute = dict(res.get("absolute") or {}, report_only=True)       # audit B1 (report-only)
            absolute.setdefault("engine", absolute_scores(prompts, ours))
            absolute["oracle"] = absolute_scores(prompts, rows)
            res["absolute"] = absolute
            res["n_expected"] = sum(int(n) - 1 for n in (res.get("prompt_lens") or []))     # from the RESULT
            res["invalid_reasons"] = res["invalid_reasons"] + _determinism_reasons(res)
        elif gate in ("decode_parity", "bucket_oracle", "l5_oracle"):
            # bucket_oracle: one item per batched lane (lane_prompt_lens / tokens in lane order), device part = health.
            # l5_oracle (L5 v2, scripts/tpu/l5_oracle.py): one item per judged serving request, built off the pod from
            # serve_smoke JSONs; the SAME verdict as bucket_oracle (bucket_oracle_verdict, GATES v2.12 §6), plus the
            # preparer's own reasons (`prep_invalid_reasons`: missing ids, ...) which make it INVALID. Its serving
            # defects (`serving_defects`) already set health false (FAIL); `l5_oracle.py verdict` reads them as FAIL
            # even when this seal is INVALID, and also requires text_check ok and the rule's arms.
            if gate == "l5_oracle":
                mismatch.extend(str(r) for r in (res.get("prep_invalid_reasons") or []))
            lens_key = "prompt_lens" if gate == "decode_parity" else "lane_prompt_lens"
            prompts = [it["prompt"] for it in items]
            if [len(p) for p in prompts] != list(res.get(lens_key) or []) or \
                    [[int(t) for t in it["gen"]] for it in items] != [[int(t) for t in g] for g in res.get("tokens") or []]:
                mismatch.append(f"todo prompts / generated tokens differ from the result's {lens_key} / tokens")
            checks = []
            for it in items:
                try:
                    checks.append(provider.greedy_check(it["prompt"], it["gen"]))
                except OracleMiss as e:
                    checks.append(e)
            if gate == "decode_parity":
                res.update(decode_oracle_verdict(res, prompts, checks, list(res["expected_tokens"]), vals))
            else:                                   # bucket_oracle, l5_oracle
                res.update(bucket_oracle_verdict(res, prompts, [it["gen"] for it in items], checks,
                                                 list(res["expected_tokens"]), vals))
        else:
            raise ValueError(f"cannot complete deferred gate {gate!r}")
        res["invalid_reasons"] = list(res.get("invalid_reasons") or []) + mismatch
        out[gate] = seal(ctx, gate, res)
    if all(g in out for g in PREFILL_GATES):         # cp2: both arms sealed by the same oracle rows -> paired rule
        ids = {g: [it["ids"] for it in todo["items"] if it["gate"] == g] for g in PREFILL_GATES}
        a, b = out["prefill_parity_a"], out["prefill_parity"]
        paired = None
        if ids["prefill_parity_a"] == ids["prefill_parity"]:
            paired = []                              # rule (5): both arms' engine rows vs the same oracle rows
            for i, (ea, eb, rw) in enumerate(zip(pair_rows["prefill_parity_a"][0], pair_rows["prefill_parity"][0],
                                                 pair_rows["prefill_parity"][1])):
                pa, pb = (list(r.get("chunk_plans") or []) for r in (a, b))
                if isinstance(rw, Exception) or i >= len(pa) or i >= len(pb):
                    paired.append(None)
                else:
                    paired.append(paired_rows_check(pa[i], pb[i], ea, eb, rw))
        out["prefill_pair"] = seal(ctx, "prefill_pair", prefill_pair_verdict(
            a, b, ids["prefill_parity_a"], ids["prefill_parity"], paired=paired))
    return out


def paired_rows_check(plan_a, plan_b, eng_a: dict, eng_b: dict, rows: dict, *, p90_margin: float = PAIR_P90_MARGIN,
                      big: float = PAIR_BIG_NAT) -> dict:
    """cp2 rule (5) on one prompt (dated amendment 2026-12-05, see PAIR_BIG_NAT). plan_*: the arms' [(Cp, n_valid)]
    chunk plans; eng_*: their score rows (PAIR_ROW_KEYS, n - 1 rows); rows: the oracle rows (same prompt). Rows before
    the first chunk where the plans differ (`n_shared`) must be bitwise equal in both arms (`shared_bitwise`; False ->
    the pair is INVALID: the comparison is not paired). D = the remaining `n_diff` rows; `applies` = n_shared > 0 and
    n_diff > 0 (with no shared row, rules (2)/(3) already judge exactly D). ok = not applies, or (count_ok and p90_ok
    is not False)."""
    pa, pb = [tuple(int(x) for x in c) for c in plan_a], [tuple(int(x) for x in c) for c in plan_b]
    s = 0
    for x, y in zip(pa, pb):
        if x != y:
            break
        s += x[1]
    ea = {k: np.asarray(v) for k, v in eng_a.items()}
    eb = {k: np.asarray(v) for k, v in eng_b.items()}
    n = min(len(ea["target_logprob"]), len(eb["target_logprob"]), len(rows["target_logprob"]))
    plan_error = None
    if sum(c[1] for c in pa) != sum(c[1] for c in pb) or len(ea["target_logprob"]) != len(eb["target_logprob"]) or             sum(c[1] for c in pa) - 1 != len(ea["target_logprob"]):
        plan_error = (f"chunk plans (A {sum(c[1] for c in pa)}, B {sum(c[1] for c in pb)} tokens) / engine rows "
                      f"(A {len(ea['target_logprob'])}, B {len(eb['target_logprob'])}) inconsistent")
    ns = min(s, n)
    keys = [k for k in PAIR_ROW_KEYS if k in ea and k in eb]
    shared = bool("target_logprob" in keys and all(np.array_equal(ea[k][:ns], eb[k][:ns]) for k in keys))
    nd = n - ns

    def d_of(e):
        d = np.abs(np.asarray(e["target_logprob"], np.float64)[ns:n] - np.asarray(rows["target_logprob"],
                                                                                  np.float64)[ns:n])
        return np.where(np.isfinite(d), d, 1e9)     # as l3_compare: NaN / inf is a failure
    da, db = d_of(ea), d_of(eb)
    applies = ns > 0 and nd > 0
    big_a, big_b = int((da > big).sum()), int((db > big).sum())
    allow = max(PAIR_BIG_MIN_ALLOW, int(math.ceil(PAIR_BIG_FRAC * nd)))
    p90_a = float(np.percentile(da, 90)) if nd else None
    p90_b = float(np.percentile(db, 90)) if nd else None
    count_ok = big_b <= big_a + allow
    p90_ok = (p90_b <= p90_a + p90_margin) if nd >= PAIR_P90_MIN_ROWS else None
    return {"n_rows": int(n), "n_shared": int(ns), "n_diff": int(nd), "shared_bitwise": shared,
            "plan_error": plan_error, "applies": bool(applies),
            "A_p90_diff": p90_a, "B_p90_diff": p90_b, "A_max_diff": float(da.max()) if nd else None,
            "B_max_diff": float(db.max()) if nd else None, "A_big": big_a, "B_big": big_b, "big_allow": allow,
            "big_nat": big, "count_ok": bool(count_ok), "p90_ok": p90_ok,
            "ok": bool((not applies) or (count_ok and p90_ok is not False))}


def prefill_pair_verdict(a: dict, b: dict, prompts_a: list | None = None, prompts_b: list | None = None, *,
                         paired: list | None = None, p90_margin: float = PAIR_P90_MARGIN,
                         top1_margin: float = PAIR_TOP1_MARGIN) -> dict:
    """cp2 paired L3 rule (notes/cp256-handover.md "PRE-REGISTERED cp2"): `a` = the sealed prefill_parity_a result
    (A arm, gate.prefill_chunks_arm, e.g. production [1024]), `b` = the sealed prefill_parity result (B arm = the run's
    runtime.prefill_chunks), both judged against the SAME oracle rows (same prompts). Unsealed -> seal(kind parity).
    ok iff both arms' device parts pass (health, replicas_equal, determinism bitwise) and on every prompt:
      (2) A passes -> B passes (its own L3 verdict: p90 < BAR, top-1-or-near-tie >= top1, bucket rule);
      (3) A fails -> B p90 <= A p90 + p90_margin, B top1_agree_or_near_tie >= A's - top1_margin, and B's bucket rule
          passes wherever A's does (a position-localized chunk-boundary error is never excused by A's p90);
      (5) (amendment 2026-12-05) `paired[i]` = paired_rows_check of prompt i (both arms' engine rows, complete_deferred):
          its rows on the chunks the plans share are bitwise equal (else INVALID), and on a prompt with shared AND
          differing rows the differing rows pass the count rule (and the p90 rule when >= PAIR_P90_MIN_ROWS of them).
    INVALID: either arm INVALID (its reasons are carried), bars overridden in either, prompt lists (ids or lengths)
    differ, the two arms ran the same chunk set, a prompt was not compared in both, or rule (5) was not evaluated
    (paired None / missing for a compared prompt) or found non-bitwise shared rows / inconsistent plans. Must-FAIL control: both arms'
    shifted controls must fail (control ok = False only then). n_compared = prompts judged pairwise."""
    reasons, ok = [], True
    for tag, r in (("A (prefill_parity_a)", a), ("B (prefill_parity)", b)):
        st = status_of(r)
        if st == INVALID:
            reasons.append(f"arm {tag} INVALID: {list(r.get('invalid_reasons') or [])}")
    if prompts_a is not None and prompts_b is not None and \
            [[int(x) for x in p] for p in prompts_a] != [[int(x) for x in p] for p in prompts_b]:
        reasons.append("the two arms' oracle_todo prompts differ (ids)")
    lens_a, lens_b = list(a.get("prompt_lens") or []), list(b.get("prompt_lens") or [])
    if lens_a != lens_b:
        reasons.append(f"prompt_lens differ: A {lens_a} vs B {lens_b}")
    ch_a, ch_b = a.get("prefill_chunks"), b.get("prefill_chunks")
    if ch_a is None or ch_b is None or sorted(ch_a) == sorted(ch_b):
        reasons.append(f"the arms must run different chunk sets (A {ch_a}, B {ch_b})")
    if not a.get("prefill_chunks_arm"):
        reasons.append("arm A did not run with gate.prefill_chunks_arm")
    if b.get("prefill_chunks_arm"):
        reasons.append("arm B must run the run's runtime.prefill_chunks (no gate.prefill_chunks_arm)")

    def base(r):
        det = r.get("determinism")
        return bool(r.get("health")) and bool(r.get("replicas_equal")) and (det is None or bool(det.get("bitwise_equal")))
    device = {"A": base(a), "B": base(b)}
    ok &= device["A"] and device["B"]
    per, n_cmp = [], 0
    pa_all, pb_all = list(a.get("prompts") or []), list(b.get("prompts") or [])
    if len(pa_all) != len(pb_all):
        reasons.append(f"per-prompt results differ in count: A {len(pa_all)} vs B {len(pb_all)}")
    for pa, pb in zip(pa_all, pb_all):
        e = {"len": pa.get("len"), "A_ok": pa.get("ok"), "B_ok": pb.get("ok"),
             "A_p90": pa.get("p90_abs_dlogprob"), "B_p90": pb.get("p90_abs_dlogprob"),
             "A_top1": pa.get("top1_agree_or_near_tie"), "B_top1": pb.get("top1_agree_or_near_tie"),
             "A_bucket_ok": pa.get("bucket_ok"), "B_bucket_ok": pb.get("bucket_ok")}
        if pa.get("ok") is None or pb.get("ok") is None or pa.get("len") != pb.get("len"):
            e.update(rule=None, ok=None)
            reasons.append(f"prompt len {pa.get('len')}: not compared in both arms")
        elif pa["ok"]:
            e.update(rule="(2) A passes -> B passes", ok=bool(pb["ok"]))
        else:
            p_ok = float(pb["p90_abs_dlogprob"]) <= float(pa["p90_abs_dlogprob"]) + p90_margin
            t_ok = float(pb["top1_agree_or_near_tie"]) >= float(pa["top1_agree_or_near_tie"]) - top1_margin
            k_ok = bool(pb.get("bucket_ok")) or not bool(pa.get("bucket_ok"))
            e.update(rule="(3) A fails -> B within margins of A", p90_ok=p_ok, top1_ok=t_ok, bucket_ok=k_ok,
                     ok=bool(p_ok and t_ok and k_ok))
        if e["ok"] is not None:                      # rule (5): the paired rows of this prompt
            i = len(per)
            pc = paired[i] if paired is not None and i < len(paired) else None
            e["paired"] = pc
            if pc is None:
                reasons.append(f"prompt len {pa.get('len')}: rule (5) paired rows not evaluated")
            else:
                if pc.get("plan_error"):
                    reasons.append(f"prompt len {pa.get('len')}: rule (5) {pc['plan_error']}")
                if not pc.get("shared_bitwise"):
                    reasons.append(f"prompt len {pa.get('len')}: rule (5) the {pc.get('n_shared')} rows on the chunks "
                                   f"both plans share are not bitwise equal (comparison not paired)")
                e["ok"] = bool(e["ok"] and pc.get("ok"))
        if e["ok"] is not None:
            n_cmp += 1
            ok &= e["ok"]
        per.append(e)
    ctl = [(r.get("control") or {}).get("ok") for r in (a, b)]
    control = {"what": "both arms' shifted-oracle controls (must fail on every prompt in each arm)",
               "A": ctl[0], "B": ctl[1],
               "ok": None if any(c is None for c in ctl) else bool(ctl[0] or ctl[1])}
    return {"prompts": per, "device_ok": device, "control": control, "n_compared": n_cmp,
            "n_expected": len(lens_b), "prompt_lens": lens_b,
            "prefill_chunks": {"A": ch_a, "B": ch_b},
            "bars_overridden": sorted(set(a.get("bars_overridden") or []) | set(b.get("bars_overridden") or [])),
            "pair_rule": {"p90_margin": p90_margin, "top1_margin": top1_margin, "big_nat": PAIR_BIG_NAT,
                          "big_frac": PAIR_BIG_FRAC, "big_min_allow": PAIR_BIG_MIN_ALLOW,
                          "p90_min_rows": PAIR_P90_MIN_ROWS,
                          "source": "notes/cp256-handover.md PRE-REGISTERED cp2 (+ amendment 2026-12-05, rule (5))"},
            "arm_status": {"A": status_of(a), "B": status_of(b)}, "run_id": b.get("run_id"),
            "invalid_reasons": reasons, "ok": bool(ok)}


# ------------------------------------------------------------------------------------------------ executor drivers
def _reset(ex) -> None:
    ex.run({"op": "reset"})


def _base_input(lane: int, max_new: int, thinking_open: bool) -> dict:
    return dict(lane=lane, max_new=max_new, temperature=0.0, top_p=1.0, seed=0, thinking_open=thinking_open)


def arm_prefill_chunks(spec: dict | None, rt) -> tuple[int, ...] | None:
    """cp2: `gate.prefill_chunks_arm` = the chunk set this gate's score / prefill calls plan with (None, the default:
    runtime.prefill_chunks, unchanged). Must be a non-empty subset of runtime.prefill_chunks without duplicates, so an
    arm runs only programs the run already compiles (e.g. the production [1024] arm inside a [1024, 256] run)."""
    arm = (spec or {}).get(PAIR_ARM_KEY)
    if arm is None:
        return None
    cs = tuple(int(c) for c in arm)
    have = {int(c) for c in rt.prefill_chunks}
    if not cs or len(set(cs)) != len(cs) or not set(cs) <= have:
        raise ValueError(f"gate.{PAIR_ARM_KEY} {list(arm)!r} must be a non-empty subset (no duplicates) of "
                         f"runtime.prefill_chunks {sorted(have)}")
    return cs


def gate_chunk_plan(rt, n: int, chunks=None) -> list[tuple[int, int]]:
    """The [(Cp, n_valid)] plan of an n-token prompt: runtime.prefill_chunks (chunks None: plan_prompt_chunks, as
    before) or the arm's chunk set under the same cost model."""
    from ergo_tpu.runtime.engine import plan_chunks, plan_prompt_chunks
    if chunks is None:
        return plan_prompt_chunks(int(n), rt)
    return plan_chunks(int(n), chunks, getattr(rt, "prefill_chunk_cost_ms", None))


def run_score(ctx: dict, ids: list[int], targets: list[int] | None = None, *, chunks=None) -> dict:
    """Teacher-forced score of `ids` (fresh state, lane 0, chunked like the engine): per position i the logprob of
    ids[i+1] (or of targets[i] when given: len(ids) explicit per-row targets, e.g. a shifted must-FAIL control), the
    argmax and its logprob. Arrays of length len(ids) - 1. `chunks`: the chunk set to plan with (gate_chunk_plan;
    None = runtime.prefill_chunks)."""
    from ergo_tpu.runtime import programs as pg
    ex, rt = ctx["executor"], ctx["cfg"].runtime
    _reset(ex)
    if targets is None:
        targets = list(ids[1:]) + [0]
    elif len(targets) != len(ids):
        raise ValueError(f"run_score: {len(targets)} targets for {len(ids)} ids")
    targets = [int(t) for t in targets]
    tl, am, al = [], [], []
    start = 0
    plan = gate_chunk_plan(rt, len(ids), chunks)
    for k, (cp, nv) in enumerate(plan):
        inp = dict(_base_input(0, 1, False), tokens=ids[start:start + nv], start=start, n_valid=nv,
                   finalize=k == len(plan) - 1)
        out = ex.run({"op": "score", "cp": cp, "input": inp, "targets": targets[start:start + nv]})
        tl.append(pg.read_replicated(out.target_logprob)[:nv])
        am.append(pg.read_replicated(out.argmax)[:nv])
        al.append(pg.read_replicated(out.argmax_logprob)[:nv])
        start += nv
    n = len(ids) - 1
    return {"target_logprob": np.concatenate(tl)[:n].astype(np.float64), "argmax": np.concatenate(am)[:n],
            "argmax_logprob": np.concatenate(al)[:n].astype(np.float64)}


def _prefill(ctx: dict, ids: list[int], lane: int, max_new: int, sampling: dict | None = None, *,
             thinking_open: bool | None = None, chunks=None):
    """Chunked prefill of `ids` into `lane`. `sampling` ({temperature, top_p, seed}; default greedy) sets the lane's
    sampling parameters (the decode reads them from the lane state). `thinking_open` (default: ids[-1] == ctrl1, the
    serving rule for a prompt) overrides the lane's strict-thinking state: a harness window cut from the middle of a
    generated reasoning block (spec_speed b > 1 continued windows) is still inside it. `chunks`: as run_score."""
    from ergo_tpu.config import CTRL
    ex, rt = ctx["executor"], ctx["cfg"].runtime
    start, out = 0, None
    plan = gate_chunk_plan(rt, len(ids), chunks)
    smp = {k: sampling[k] for k in ("temperature", "top_p", "seed")} if sampling else {}
    th = ids[-1] == CTRL["ctrl1"] if thinking_open is None else bool(thinking_open)
    for k, (cp, nv) in enumerate(plan):
        inp = dict(_base_input(lane, max_new, th), tokens=ids[start:start + nv], start=start,
                   n_valid=nv, finalize=k == len(plan) - 1)
        inp.update(smp)
        out = ex.run({"op": "prefill", "cp": cp, "input": inp})
        start += nv
    return out


def greedy_lanes(ctx: dict, prompts: list[list[int]], n_new: int, b: int, *,
                 lanes: list[int] | None = None,
                 sampling: list[dict] | None = None) -> tuple[list[list[int]], list[bool]]:
    """Greedy generation of every prompt in its own lane with decode bucket b, through the production prefill / decode
    programs. Fixed control flow on every rank. -> (tokens per prompt, health flags).
    `lanes` (default 0..b-1): the b distinct lanes (< batch_lanes) the decode command lists, in that row order;
    prompt i is prefilled into lanes[i] and its tokens are read at lanes[i] (outputs are lane-indexed). A non-identity
    order (e.g. variant_parity `permute_lanes`, kv_take_fast audit #7) exercises the decode's lane permutation.
    `sampling` (default: all greedy): per prompt {temperature, top_p, seed} (variant_parity `sample`: temperature > 0
    rows draw with the production sampler, deterministic per (seed, position))."""
    from ergo_tpu.runtime import programs as pg
    ex, rt = ctx["executor"], ctx["cfg"].runtime
    assert len(prompts) <= b <= rt.batch_lanes
    if sampling is not None and len(sampling) != len(prompts):
        raise ValueError(f"greedy_lanes: {len(sampling)} sampling rows for {len(prompts)} prompts")
    lanes = list(range(b)) if lanes is None else [int(x) for x in lanes]
    if len(lanes) != b or len(set(lanes)) != b or not all(0 <= x < rt.batch_lanes for x in lanes):
        raise ValueError(f"greedy_lanes: lanes {lanes} must be {b} distinct lanes in [0, {rt.batch_lanes})")
    _reset(ex)
    toks: list[list[int]] = []
    done: list[bool] = []
    health: list[bool] = []
    for i, p in enumerate(prompts):
        max_new = int(min(n_new, rt.max_seq - len(p)))
        out = _prefill(ctx, p, lanes[i], max_new, sampling[i] if sampling is not None else None)
        toks.append([int(pg.read_replicated(out.token))])
        done.append(bool(pg.read_replicated(out.finished)))
        health.append(bool(pg.read_replicated(out.health)))
    n_calls = math.ceil(max(0, n_new - 1) / rt.decode_steps_per_call) + 1
    for _ in range(n_calls):
        out = ex.run({"op": "decode", "b": b, "n_steps": int(rt.decode_steps_per_call), "lanes": lanes,
                      "cancel": []})
        tk = pg.read_replicated(out.tokens)
        cnt = pg.read_replicated(out.counts)
        fin = pg.read_replicated(out.finished)
        health.append(bool(pg.read_replicated(out.health)))
        for i in range(len(prompts)):
            lane = lanes[i]
            if not done[i]:
                toks[i].extend(int(t) for t in tk[lane, : int(cnt[lane])])
                done[i] = bool(fin[lane])
    return toks, health


# ------------------------------------------------------------------------------------------------ L1 rounding
# audit L13: exact `stablehlo.reduce_precision` counts of the LOWERED production prefill program (before XLA
# optimization; fusion may duplicate them in the compiled HLO, so the compiled count is only checked >= lowered), per
# layer kind: "base+<kind of layer 0>" = embedding + head + layer 0, then one increment per further layer by kind.
# Measured 2026-12-03 on CPU (TINY, 1..4 layers; kernels xla and pallas interpret=True lower identically). The global
# NoPE layer has 2 fewer (no RoPE rounding of q / k); MXFP8 adds 2 per MoE layer. A deliberate change of the model's
# rounding points must update this table in the same commit. Key: (runtime.mxfp8_act, kernel signature).
ROUNDING_POINTS: dict[tuple, dict[str, int]] = {
    (True, "hlo"): {"base+dense/local": 7, "moe/local": 18, "moe/global-NoPE": 16},
    (False, "hlo"): {"base+dense/local": 7, "moe/local": 16, "moe/global-NoPE": 14},
}


def kernel_signature(cfg) -> str:
    """"hlo" when the prefill kernels lower to plain HLO (xla, or Pallas with interpret=True); "pallas-tpu" when a
    Mosaic kernel hides its body (no pinned count yet: the gate is INVALID there until one is recorded)."""
    k = cfg.runtime.kernels
    pallas = any(str(getattr(k, a, "xla")) == "pallas" for a in ("moe", "attn_prefill"))
    return "pallas-tpu" if pallas and not bool(getattr(k, "interpret", False)) else "hlo"


def expected_rounding_points(cfg, n_layers: int) -> int | None:
    """Pinned lowered reduce-precision count of the prefill program with `n_layers` layers (None: not pinned).
    mxfp8_fused_epilogue with the Pallas MoE moves two rounding points per MoE call into the kernel: not pinned
    (mxfp8_input_kernel IN EFFECT, moe.input_kernel_on = flag AND mxfp8_act AND the Pallas MoE, likewise moves one:
    not pinned here; programs.ROUNDING_PINS has both). The flag alone (e.g. mxfp8_act off) changes nothing: pinned."""
    from ergo_tpu.model.moe import input_kernel_on
    if getattr(cfg.runtime, "mxfp8_fused_epilogue", False) and str(cfg.runtime.kernels.moe) == "pallas":
        return None
    if input_kernel_on(cfg):
        return None
    tab = ROUNDING_POINTS.get((bool(cfg.runtime.mxfp8_act), kernel_signature(cfg)))
    if tab is None:
        return None
    kinds = [layer_kind(cfg.model, i)["kind"] for i in range(n_layers)]
    keys = ["base+" + kinds[0]] + kinds[1:]
    if any(k not in tab for k in keys):
        return None
    return int(sum(tab[k] for k in keys))


def rounding_point_series(cfg, mesh, cp: int, n_max: int = 4) -> dict:
    """Lowered (pre-optimization) reduce-precision counts of the production prefill program at 1..n_max layers
    (abstract weights, no device memory) -> per-layer increments by kind vs ROUNDING_POINTS (exact)."""
    from ergo_tpu.runtime import programs as pg
    counts = []
    for n in range(1, min(n_max, cfg.num_layers) + 1):
        c = _with_layers(cfg, n)
        progs = pg.build_programs(c, mesh, np.zeros(c.model.vocab_size, bool), admit=False)
        low = progs.prefill[cp].jitted.lower(*abstract_program_args(c, mesh, cp), progs.prefill[cp].consts)
        counts.append(low.as_text().count("reduce_precision"))
    kinds = [layer_kind(cfg.model, i)["kind"] for i in range(len(counts))]
    measured = {"base+" + kinds[0]: counts[0]}
    clash = []
    for i in range(1, len(counts)):
        d = counts[i] - counts[i - 1]
        if measured.setdefault(kinds[i], d) != d:
            clash.append(f"layer {i} ({kinds[i]}) adds {d}, an earlier layer of that kind {measured[kinds[i]]}")
    key = (bool(cfg.runtime.mxfp8_act), kernel_signature(cfg))
    pinned = ROUNDING_POINTS.get(key)
    out = {"key": [key[0], key[1]], "lowered_counts": counts, "per_kind": measured, "pinned": pinned,
           "inconsistent": clash}
    if pinned is None:
        out["ok"] = None
        out["reason"] = f"no pinned rounding-point count for {key}: record per_kind into gates.ROUNDING_POINTS"
    else:
        diff = {k: (v, pinned.get(k)) for k, v in measured.items() if pinned.get(k) != v}
        out["mismatch"] = diff
        out["ok"] = not diff and not clash
    return out


def rounding_gate(ctx: dict | None = None) -> dict:
    """bf16 rounding points survive XLA on this backend: `up(bf16(x))` and `rnd(x)` equal numpy RNE on probe values
    (ties, near-ties, random normals), inside fused chains; the compiled HLO keeps reduce-precision ops. Also records
    whether a PLAIN f32->bf16->f32 convert pair is folded (the case `--xla_allow_excess_precision=false` addresses;
    the model never relies on plain pairs: review fix #1). With ctx: reduce-precision count in the compiled prefill
    program >= 4 per layer; audit L13: the lowered per-layer-kind counts equal the pinned ROUNDING_POINTS exactly,
    the lowered prefill program's count equals its pinned total and the compiled count is >= the lowered one (no
    rounding point optimized away; fusion may duplicate)."""
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from ergo_tpu.model.layers import BF16, F32, rnd, up

    eps = 2.0 ** -12
    probes = np.array([1 + eps, 1 + 2 ** -8, 1 + 3 * 2 ** -8, -(1 + 2 ** -8 + 2 ** -20), 3.0 + 2 ** -7,
                       1e-3 * (1 + 2 ** -9), 65504.0 + 17.0], np.float32)
    rng = np.random.default_rng(0)
    x = np.concatenate([probes, rng.standard_normal(4096 - probes.size).astype(np.float32) * 7]).astype(np.float32)
    y = rng.standard_normal(x.size).astype(np.float32)

    def bf(a):
        return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)

    cases = {
        "up_astype": (lambda a, b: up(a.astype(BF16)) * 3.0, lambda a, b: bf(a) * np.float32(3.0)),
        "rnd": (lambda a, b: rnd(a) * 3.0, lambda a, b: bf(a) * np.float32(3.0)),
        "fused_chain": (lambda a, b: up((a * b).astype(BF16)) + rnd(a + b) * 0.5,
                        lambda a, b: bf(a * b) + bf(a + b) * np.float32(0.5)),
        "plain_convert_pair": (lambda a, b: a.astype(BF16).astype(F32) * 3.0, lambda a, b: bf(a) * np.float32(3.0)),
    }
    res: dict[str, Any] = {"backend": jax.default_backend(), "devices": len(jax.devices()), "cases": {}}
    ok = True
    xa, ya = jnp.asarray(x), jnp.asarray(y)
    got_rnd = None
    for name, (fn, ref) in cases.items():
        f = jax.jit(fn)
        got = np.asarray(f(xa, ya))
        if name == "rnd":
            got_rnd = got
        want = ref(x, y)
        mism = int((got.view(np.uint32) != want.view(np.uint32)).sum())
        txt = f.lower(xa, ya).compile().as_text()
        rp = txt.count("reduce-precision")
        res["cases"][name] = {"mismatches": mism, "reduce_precision_ops": rp, "up_probe": float(got[0])}
        if name != "plain_convert_pair":
            ok &= mism == 0 and rp >= 1
    pair = res["cases"]["plain_convert_pair"]
    res["plain_pairs_folded"] = pair["mismatches"] > 0
    res["recommendation"] = ("plain convert pairs ARE folded on this backend: keep up()/rnd at every rounding point "
                             "(done), or set xla_flags=('--xla_allow_excess_precision=false',)"
                             if res["plain_pairs_folded"] else "plain convert pairs kept; up()/rnd kept")
    invalid: list[str] = []
    if ctx and ctx.get("cfg") is not None and ctx.get("mesh") is not None:
        from ergo_tpu.runtime import programs as pg
        cfg = ctx["cfg"]
        cp = cfg.runtime.prefill_chunks[0]
        series = rounding_point_series(cfg, ctx["mesh"], cp)
        res["rounding_points"] = series
        if series["ok"] is None:
            invalid.append(series["reason"])
        else:
            ok &= bool(series["ok"])
        if ctx.get("weights") is not None:
            prog = ctx["programs"].prefill[cp]
            args = (ctx["weights"], ctx["executor"].state, pg.abstract_prefill_input(cfg, ctx["mesh"], cp))
            lowered = prog.lower(*args).as_text().count("reduce_precision")
            comp = prog.compile(*args)
            n_layers, how = cfg.num_layers, "loaded weights"
        else:                 # weight-free: the production prefill program at <= 4 layers (every layer kind), abstract args
            cfg = _with_layers(cfg, min(4, cfg.num_layers))
            progs = pg.build_programs(cfg, ctx["mesh"], np.zeros(cfg.model.vocab_size, bool), admit=False)
            low = progs.prefill[cp].jitted.lower(*abstract_program_args(cfg, ctx["mesh"], cp),
                                                 progs.prefill[cp].consts)
            lowered = low.as_text().count("reduce_precision")
            comp = low.compile()
            n_layers, how = cfg.num_layers, "abstract weights"
        n = comp.as_text().count("reduce-precision")
        want = expected_rounding_points(cfg, n_layers)
        res["prefill_program"] = {"cp": cp, "layers": n_layers, "args": how, "reduce_precision_ops": n,
                                  "lowered_reduce_precision_ops": lowered, "pinned_lowered": want,
                                  "min_expected": 4 * n_layers}
        ok &= n >= 4 * n_layers and n >= lowered and (want is None or lowered == want)
    # must-FAIL control: the same bitwise comparison against the UNROUNDED f32 reference has to find mismatches
    unrounded = (x * np.float32(3.0)).astype(np.float32)
    cm = int((got_rnd.view(np.uint32) != unrounded.view(np.uint32)).sum())
    res["control"] = {"what": "rnd(x)*3 vs the unrounded f32 x*3 (must mismatch)", "mismatches": cm, "ok": cm == 0}
    res["n_compared"] = len(res["cases"]) + int("prefill_program" in res)
    res["n_expected"] = len(cases) + int(bool(ctx and ctx.get("cfg") is not None and ctx.get("mesh") is not None))
    res["invalid_reasons"] = invalid
    res["ok"] = bool(ok)
    return finish(ctx, "rounding_gate", res)


def _with_layers(cfg, n: int):
    import dataclasses as dc
    return dc.replace(cfg, runtime=dc.replace(cfg.runtime, num_layers_override=n))


def abstract_program_args(cfg, mesh, cp: int):
    """Abstract (weights, state, prefill input) ShapeDtypeStructs with the production shardings (no device memory)."""
    from ergo_tpu.runtime import programs as pg
    w, state = pg.abstract_weights_state(cfg, mesh)
    return w, state, pg.abstract_prefill_input(cfg, mesh, cp)


# ------------------------------------------------------------------------------------------------ L0b replicas
def replica_gate(ctx: dict | None = None, *, mesh=None, sizes=None) -> dict:
    """Every collective result is bitwise identical on all participants: for each mesh axis (and both axes) and
    payload size, psum / all_gather / psum_scatter+all_gather of per-device distinct f32 data; the copies are
    compared after an all_gather of the result bits (pure data movement) on every device. On the "chip" axis also
    op "hier" = layers.psum_chip(x, "hier") (FEATURE then EXPERT; PLAN PX1: "replica_gate PASS with the winner")."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from ergo_tpu.config import CHIP, EXPERT, FEATURE
    from ergo_tpu.model.layers import psum_chip

    mesh = mesh if mesh is not None else ctx["mesh"]
    spec = gate_spec(ctx)
    sizes = sizes or spec.get("replica_sizes") or [32, 4096, 1 << 20, 32 << 20]
    all_axes = {"expert": (EXPERT,), "feature": (FEATURE,), "chip": CHIP}
    n_dev = mesh.devices.size

    def body(x, *, axes, op):
        x = x[0]
        if op in ("psum", "control_corrupt"):
            y = lax.psum(x, axes)
        elif op == "hier":
            y = psum_chip(x, "hier")
        elif op == "all_gather":
            y = lax.all_gather(x, axes, axis=0, tiled=True)
        else:
            y = lax.all_gather(lax.psum_scatter(x, axes, scatter_dimension=0, tiled=True), axes, axis=0, tiled=True)
        bits = lax.bitcast_convert_type(y, jnp.int32)
        if op == "control_corrupt":     # must-FAIL control: chip 0 flips the low bit of its first element
            c0 = (lax.axis_index(EXPERT) == 0) & (lax.axis_index(FEATURE) == 0)
            bits = bits.at[0].set(bits[0] ^ c0.astype(jnp.int32))
        copies = lax.all_gather(bits, axes, axis=0)                     # [n_ax, ...]
        bad = jnp.sum((copies != copies[0:1]).astype(jnp.int32))
        return lax.psum(bad, CHIP)[None]

    res: dict[str, Any] = {"mesh": dict(mesh.shape), "cases": []}
    ok = True
    n_expected = 0
    for size in sizes:
        n = max(1, int(size) // 4)
        n = int(math.ceil(n / n_dev) * n_dev)
        sh = NamedSharding(mesh, P(CHIP))

        def mk(idx, n=n):
            c = idx[0].start or 0
            r = np.random.default_rng(1000 + c).standard_normal((1, n)).astype(np.float32)
            return r
        x = jax.make_array_from_callback((n_dev, n), sh, mk)
        for ax_name, axes in all_axes.items():
            ops = ("psum", "all_gather", "psum_scatter_all_gather") + (("hier",) if ax_name == "chip" else ())
            for op in ops:
                if op == "all_gather" and n * 4 * np.prod([mesh.shape[a] for a in axes]) > (256 << 20):
                    continue
                n_expected += 1
                f = jax.jit(jax.shard_map(lambda v, axes=axes, op=op: body(v, axes=axes, op=op), mesh=mesh,
                                          in_specs=P(CHIP), out_specs=P(CHIP), check_vma=False))
                bad = np.asarray(f(x).addressable_shards[0].data)[0]
                res["cases"].append({"bytes": n * 4, "axis": ax_name, "op": op, "mismatched_elements": int(bad)})
                ok &= int(bad) == 0
        if size == sizes[0]:            # must-FAIL control on the smallest payload, all chips
            f = jax.jit(jax.shard_map(lambda v: body(v, axes=CHIP, op="control_corrupt"), mesh=mesh,
                                      in_specs=P(CHIP), out_specs=P(CHIP), check_vma=False))
            bad = int(np.asarray(f(x).addressable_shards[0].data)[0])
            res["control"] = {"what": "psum over all chips with one flipped bit on chip 0 (must mismatch)",
                              "bytes": n * 4, "mismatched_elements": bad, "ok": bad == 0}
    res["n_compared"] = len(res["cases"])
    res["n_expected"] = n_expected
    res["ok"] = bool(ok)
    return finish(ctx, "replica_gate", res)


def owner_row_shapes(cfg) -> list[tuple[int, int, int]]:
    """C2 route_psum payloads [rows, K+1, H] of every decode program: rows = each decode bucket b and, with spec on,
    each verify block b*(spec.k+1) (moe.moe_decode concatenates K route partials + the shared partial); with
    spec.k_by_lanes also the verify block b*(K+1) of every served (K, b) (track multilane-spec)."""
    m, rt = cfg.model, cfg.runtime
    rows = set(int(b) for b in rt.decode_lane_buckets)
    sp = getattr(cfg, "spec", None)
    if sp is not None and sp.enabled:
        rows |= {int(b) * (int(sp.k) + 1) for b in rt.decode_lane_buckets}
        if getattr(sp, "k_by_lanes", ()):
            rows |= {int(b) * (int(k) + 1) for k, b in sp.served_pairs()}
    return [(r, int(m.num_experts_per_tok) + 1, int(m.hidden_size)) for r in sorted(rows)]


def owner_row_psum(ctx: dict | None = None, *, mesh=None, cfg=None, shapes=None, psum=None) -> dict:
    """Hot-expert replicas (placement v2, review of track hot-expert-rep): the decode route_psum combine must give the
    same bits whichever expert row owns a route. A replica moves a route to another row depending on the OTHER live
    lanes of the step, so batch invariance (b1 vs b16, spec verify rows vs plain decode, check_replicas vs decode)
    holds only if the C2 all-reduce sums one row's MF feature partials in the same association for every row. The
    structured impls (hier_ob / rd / hier_rd) guarantee it; "flat" (one XLA all-reduce over all chips, the fastest
    [M]) leaves the order to the implementation, so this checks it on the target, weight-free.

    Per payload [rows, K+1, H] (`owner_row_shapes`, the production shapes; `gate.owner_row_shapes` overrides): for
    each expert row r, the MF chips of row r hold partials p_0..p_{MF-1} (fixed data, magnitudes over 6 decades so any
    re-association shows in the low bits), every other chip exact zeros, and the shared column per-chip data, as in
    moe_decode; the reduction is layers.psum_chip(x, cfg) (cfg.runtime.chip_psum_impl). Route columns of every row r
    must be bitwise equal to row 0's, on every chip. One compile per shape; r is a runtime argument and the comparison
    runs on device (no big transfers). Must-FAIL control (smallest payload): row r holds the partials rotated by r
    (p_{(f+r) mod MF} on feature chip f), a re-association the comparison must see. MF == 1 has nothing to
    re-associate: the control cannot fail and the result is INVALID (vacuous on that mesh).
    `psum` (TEST ONLY): `fn(x) -> x` replacing the reduction inside shard_map (e.g. a ring emulation)."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.config import CHIP, EXPERT, FEATURE
    from ergo_tpu.model.layers import psum_chip

    cfg = cfg if cfg is not None else ctx["cfg"]
    mesh = mesh if mesh is not None else ctx["mesh"]
    spec = gate_spec(ctx)
    me, mf = int(mesh.shape[EXPERT]), int(mesh.shape[FEATURE])
    shapes = [tuple(int(v) for v in s) for s in (shapes or spec.get("owner_row_shapes") or owner_row_shapes(cfg))]
    red = psum if psum is not None else (lambda x: psum_chip(x, cfg))

    def data(r, shape, rotate):
        rows, k1, h = shape
        e, f = lax.axis_index(EXPERT), lax.axis_index(FEATURE)
        src = (f + r) % mf if rotate else f
        kf = jax.random.fold_in(jax.random.PRNGKey(17), src)
        val = jax.random.normal(kf, (rows, k1 - 1, h), jnp.float32)
        val = val * 10.0 ** jax.random.uniform(jax.random.fold_in(kf, 1), (rows, k1 - 1, h), jnp.float32, -3.0, 3.0)
        route = jnp.where(e == r, val, jnp.float32(0.0))
        shared = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(29), e * mf + f), (rows, 1, h), jnp.float32)
        y = red(jnp.concatenate([route, shared], axis=1))
        return lax.bitcast_convert_type(y[:, : k1 - 1], jnp.uint32)

    def prog(shape, rotate, cmp):
        if cmp:
            def body(r, ref):
                return jnp.sum((data(r, shape, rotate) != ref[0]).astype(jnp.int32))[None]
            ins = (P(), P(CHIP))
        else:
            def body(r):
                return data(r, shape, rotate)[None]
            ins = (P(),)
        return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=ins, out_specs=P(CHIP), check_vma=False))

    def local_bad(arr) -> int:              # every local chip's count (each chip holds a full copy of the sum)
        return int(sum(int(np.asarray(s.data).reshape(-1)[0]) for s in arr.addressable_shards))

    res: dict[str, Any] = {"mesh": dict(mesh.shape), "chip_psum_impl": cfg.runtime.chip_psum_impl,
                           "emulated_psum": psum is not None, "rows_compared": list(range(me)), "cases": []}
    ok = True
    for shape in shapes:
        ref = prog(shape, False, False)(np.int32(0))
        cmp = prog(shape, False, True)
        for r in range(1, me):
            bad = local_bad(cmp(np.int32(r), ref))
            res["cases"].append({"shape": list(shape), "row": r, "mismatched_elements": bad})
            ok &= bad == 0
        if shape == min(shapes):
            ctl = prog(shape, True, True)
            bad = sum(local_bad(ctl(np.int32(r), ref)) for r in range(1, me))
            res["control"] = {"what": "row r holds the feature partials rotated by r (a re-association; must "
                                      "mismatch)", "shape": list(shape), "mismatched_elements": bad, "ok": bad == 0}
    res["n_compared"] = len(res["cases"])
    res["n_expected"] = len(shapes) * (me - 1)
    res["ok"] = bool(ok)
    return finish(ctx, "owner_row_psum", res)


# ------------------------------------------------------------------------------------------------ L2 layers
def dump_tap_rows(ctx: dict, taps: list, extras: dict, ids: list[int], rows: list[int], layers: list[int], *,
                  preselected: bool = False) -> dict:
    """Diagnostic (gate.dump_rows): the engine residual after each tapped layer at `rows` (f32), the router top-8 +
    margin at those rows and the head logprobs, saved to <run_dir>/taps-dump.npz for an off-pod per-row comparison
    against oracle cache taps (localizes a persistent flip to a layer). Report-only: never part of a verdict."""
    rows = sorted({r for r in rows if 0 <= r < len(ids)})
    run_dir = (((ctx or {}).get("run") or {}).get("paths") or {}).get("run_dir") or "."
    out: dict[str, np.ndarray] = {"ids": np.asarray(ids, np.int64), "rows": np.asarray(rows, np.int64),
                                  "layers": np.asarray(layers, np.int64)}
    for i in layers:
        if i < len(taps) and taps[i] is not None:
            t = np.asarray(taps[i], np.float32)
            out[f"h_out_L{i}"] = t if preselected else t[rows]
    for i, r in (extras.get("router") or {}).items():
        out[f"idx_L{i}"] = np.asarray(r["idx"])[rows]
        out[f"margin_L{i}"] = np.asarray(r["margin"])[rows]
    if extras.get("head_target_logprob") is not None:
        out["head_target_logprob"] = np.asarray(extras["head_target_logprob"], np.float32)
    path = Path(run_dir) / "taps-dump.npz"
    np.savez(path, **out)
    return {"path": str(path), "rows": rows, "n_layers": sum(1 for k in out if k.startswith("h_out_L"))}


def prefill_taps(cfg, mesh, weights, state, ids: list[int], *, router: bool = False, head: bool = False,
                 with_extras: bool = False, layers=None, receipts=None, admit: bool = True, small_kv: bool = False,
                 rows=None):
    """B's sharded prefill of `ids` (one chunk, lane 0, padded to the first prefill chunk >= len): the residual
    after every layer, gathered -> list of f32 [len(ids), H].

    layers (audit L8): only these layers' residuals are gathered (the others are None in the list) and, unless
    head=True (tap validity needs the LAST layer), the program stops after max(layers): no 64-layer x [n, H] replicated
    output, no unneeded layers run. The program is compiled through runtime.compile.compile_program with the HBM
    admission (`admit`); the KV update is discarded (not an output), so XLA drops it instead of copying the cache.

    router=True: also {moe layer: {"idx" int32 [n, K], "margin" f32 [n]}} (forward.route_taps). head=True: also the
    head applied to the LAST tap (same math as the score program): f32 [n - 1] logprob of ids[1:] (tap validity,
    DR#7: taps are evidence only if this equals the production score program). Returns the list alone when both are
    False, else (taps, extras dict). Callers that unpack must pass `with_extras=True`, which always returns the
    tuple (review:0 #10: no MoE layer + tap_validity off used to return a bare list into a 2-name unpack).

    small_kv (diagnostic, gate.taps_small_kv): run on a fresh zero KV with max_seq = the chunk instead of the engine
    state, so the discarded cache update costs a chunk-sized temp, not a copy of the whole cache (a 64-layer tap run
    with the real state needs ~4.5 GB temp + 2.1 GB taps > the 29 GB budget [M psl2-20261203-121454]). Same math:
    prefill from position 0 reads only the chunk; tap validity (head vs score program) still checks it.
    rows (diagnostic): gather only these token rows of each tap (the taps are then [len(rows), H]; the head still uses
    the full last tap), so a 64-layer dump fits the activation reserve."""
    import dataclasses as dc
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from ergo_tpu.config import CHIP
    from ergo_tpu.model.layers import all_gather_chip
    from ergo_tpu.runtime import programs as pg
    from ergo_tpu.runtime import sampler as smp
    model, kvmod = pg.default_model(), pg.default_kv()
    n = len(ids)
    cp = next((c for c in sorted(cfg.runtime.prefill_chunks) if c >= n), None)
    if cp is None:
        raise ValueError(f"prompt of {n} tokens exceeds the largest prefill chunk {max(cfg.runtime.prefill_chunks)}")
    n_all = cfg.num_layers
    keep = set(range(n_all)) if layers is None else {int(i) for i in layers}
    if not keep or max(keep) >= n_all or min(keep) < 0:
        raise ValueError(f"prefill_taps layers {sorted(keep)} outside the {n_all} loaded layers")
    n_run = n_all if head else max(keep) + 1
    cfg_run = cfg if n_run == n_all else _with_layers(cfg, n_run)
    if small_kv:
        cfg_run = dc.replace(cfg_run, runtime=dc.replace(cfg_run.runtime, max_seq=cp))
        state = dc.replace(state, kv=kvmod.init_kv(cfg_run, mesh))

    def body(w, st, toks, tgts):
        wl = model.local_view(w)
        h = model.embed_prefill(cfg, wl, toks)
        taps: list = []
        rt: dict | None = {} if router else None
        kw = {"route_taps": rt} if router else {}
        model.decoder_layers_prefill(cfg_run, wl, pg._squeeze(st.kv), h, jnp.int32(0), jnp.int32(0), jnp.int32(n),
                                     taps=taps, **kw)
        outs = {i: (all_gather_chip(t, axis=0) if rows is None else all_gather_chip(t, axis=0)[rsel])
                for i, t in enumerate(taps) if i in keep}
        ext: dict = {}
        if router:
            ext["router"] = rt
        if head:
            logits = model.final_logits(cfg, wl, all_gather_chip(taps[-1], axis=0)).astype(jnp.float32)  # [Cp, V/C]
            vc = logits.shape[-1]
            off = smp.chip_index().astype(jnp.int32) * vc
            lse = jax.nn.logsumexp(lax.all_gather(jax.nn.logsumexp(logits, axis=-1), CHIP, axis=0), axis=0)
            loc = tgts - off
            own = (loc >= 0) & (loc < vc)
            tl = jnp.where(own, jnp.take_along_axis(logits, jnp.clip(loc, 0, vc - 1)[:, None], axis=-1)[:, 0], 0.0)
            ext["head_target_logprob"] = lax.psum(tl, CHIP) - lse
        return outs, ext

    s_specs = pg.state_specs(cfg_run if small_kv else cfg, kvmod)
    rsel = None if rows is None else jnp.asarray(np.asarray(rows, np.int32))
    fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(model.weight_specs(cfg), s_specs, P(), P()),
                               out_specs=P(), check_vma=False))
    toks = np.zeros((cp,), np.int32)
    toks[:n] = ids
    tg = np.zeros((cp,), np.int32)
    tg[: n - 1] = ids[1:]
    args = (weights, state, pg._put_replicated(mesh, toks), pg._put_replicated(mesh, tg))
    from ergo_tpu.runtime.compile import compile_program
    comp = compile_program(f"layer_taps_{cp}_l{n_run}" + ("_skv" if small_kv else ""), fn, *args, cfg=cfg, receipts=receipts, lint_dots=False,
                           admit_memory=admit, scan_compile_log=False)
    outs, ext = comp(*args)
    taps = [pg.read_replicated(outs[i])[: n if rows is None else len(rows)].astype(np.float32) if i in outs else None
            for i in range(n_run)]
    if not (router or head or with_extras):
        return taps
    extras: dict[str, Any] = {}
    if router:
        extras["router"] = {int(i): {"idx": pg.read_replicated(v["idx"])[:n],
                                     "margin": pg.read_replicated(v["margin"])[:n]}
                            for i, v in ext["router"].items()}
    if head:
        extras["head_target_logprob"] = pg.read_replicated(ext["head_target_logprob"])[: n - 1].astype(np.float64)
    return taps, extras


def _shared_square(ctx: dict, layer: int) -> bool:
    src = tensor_source(ctx)
    inf = src.info(f"layers.{layer}.feed_forward.shared_up_proj")
    shp = tuple(inf["shape"] if isinstance(inf, dict) else inf.shape)
    return len(shp) == 2 and shp[0] == shp[1]


def shared_orientation_stats(ctx: dict, taps: dict) -> dict:
    """u6 B3: with the oracle's FFN input `xf` of each MoE layer, the shared-expert output-norm INPUT
    relu2(x @ up) @ down for both orientations ([in,out] as stored vs transposed). Reported as evidence only (vote
    when one RMS is >= 4x the other; it voted WRONG on TPU, R1 L2, so it is never a fail reason)."""
    import ml_dtypes
    src = tensor_source(ctx)
    out = {}
    for layer, t in taps.items():
        if "xf" not in t:
            continue
        try:
            up = np.asarray(src.get(f"layers.{layer}.feed_forward.shared_up_proj"))
            dn = np.asarray(src.get(f"layers.{layer}.feed_forward.shared_down_proj"))
        except KeyError:
            continue
        if up.ndim != 2 or up.shape[0] != up.shape[1] or dn.shape[0] != dn.shape[1]:
            continue
        up = up.view(ml_dtypes.bfloat16).astype(np.float32) if up.dtype == np.uint16 else up.astype(np.float32)
        dn = dn.view(ml_dtypes.bfloat16).astype(np.float32) if dn.dtype == np.uint16 else dn.astype(np.float32)
        x = _np(t["xf"]).astype(np.float32)
        r = {}
        for name, (u, d) in {"in_out": (up, dn), "out_in": (up.T, dn.T)}.items():
            y = np.maximum(x @ u, 0.0) ** 2 @ d
            r[name] = {"rms": float(np.sqrt(np.mean(y.astype(np.float64) ** 2))),
                       "max_abs": float(np.abs(y).max())}
        ratio = r["out_in"]["rms"] / max(r["in_out"]["rms"], 1e-30)
        vote = "in_out" if ratio >= 4 else ("out_in" if ratio <= 0.25 else None)
        out[int(layer)] = dict(r, rms_ratio_out_in_over_in_out=ratio, vote=vote)
    return out


def layer_kind(model_cfg, i: int) -> dict:
    """{"ffn": dense|moe, "attn": local|global-NoPE, "kind": "<ffn>/<attn>"} of layer i (config-driven)."""
    ffn = "moe" if model_cfg.is_moe(i) else "dense"
    attn = "local" if model_cfg.is_local(i) else "global-NoPE"
    return {"ffn": ffn, "attn": attn, "kind": f"{ffn}/{attn}"}


L2_METRICS = ("own", "rc")         # gate.l2_metric (audit A6); "own" is the default
_L2_KEY = {"own": "own_rel_err", "rc": "added_rel_err_rc"}


def layer_errors(a_in, a_out, b_in, b_out, *, own_out=None, rc=None) -> dict:
    """Per-layer error metrics (rows = tokens).
    added_rel_err = ||(b_out - b_in) - (a_out - a_in)|| / ||a_out|| (legacy B2 metric, report-only since audit A6: the
      gated residual is out = rc_f*(rc_a*h + s_a*A) + s_f*F with rc < 1, so it keeps (rc-1)*dIn AND the branch's
      response to the propagated input error dIn = b_in - a_in);
    own_rel_err = ||b_out - O(b_in)|| / ||O(b_in)||, O = the engine-mode oracle layer run on the ENGINE's input tap
      (`own_out`): the error this layer adds, nothing propagated (gating, `gate.l2_metric` "own");
    added_rel_err_rc = ||(b_out - a_out) - rc*(b_in - a_in)|| / ||a_out||, rc = rc_attn*rc_ffn per channel (`rc`): the
      minimum correction (identity part removed exactly, branch response kept; gating with `gate.l2_metric` "rc")."""
    a_in, a_out, b_in, b_out = (np.asarray(t, np.float64) for t in (a_in, a_out, b_in, b_out))
    inp = rel_err(b_in, a_in)
    res = rel_err(b_out, a_out)
    out = {"residual_rel_err": res, "branch_rel_err": rel_err(b_out - b_in, a_out - a_in), "input_rel_err": inp,
           "max_abs_residual_diff": float(np.abs(b_out - a_out).max()),
           "added_rel_err": float(np.linalg.norm((b_out - b_in) - (a_out - a_in)) / max(np.linalg.norm(a_out), 1e-30)),
           "growth": (res / inp) if inp > 0 else None}
    if rc is not None:
        d = (b_out - a_out) - np.asarray(rc, np.float64) * (b_in - a_in)
        out["added_rel_err_rc"] = float(np.linalg.norm(d) / max(np.linalg.norm(a_out), 1e-30))
    if own_out is not None:
        out["own_rel_err"] = rel_err(b_out, np.asarray(own_out, np.float64))
    return out


def layer_identity_coef(ctx: dict, layer: int) -> np.ndarray:
    """rc_attn * rc_ffn (f64 [H]) of `layer`: the coefficient of h_in in h_out (numerics.residual_coefs of the two
    residual-gate scales, read from the checkpoint)."""
    from ergo_tpu import numerics
    src = tensor_source(ctx)
    rc = np.ones((), np.float64)
    for nm in ("post_attention_residual.scale", "post_ffn_residual.scale"):
        _, r = numerics.residual_coefs(np.asarray(src.get(f"layers.{layer}.{nm}"), np.float32))
        rc = rc * np.asarray(r, np.float64)
    return rc


def oracle_layer_fn(ctx: dict):
    """(layer, h_in [T, H]) -> h_out f64: the engine-mode oracle layer (GATES §1 oracle: MXFP8 as the runtime, shared
    expert [in, out], route rounding as the runtime) on an arbitrary input, positions 0..T-1 (audit A6). Host CPU,
    rank 0; ctx["layer_oracle"] injects one (tests)."""
    if callable(ctx.get("layer_oracle")):
        return ctx["layer_oracle"]
    from ergo_tpu.reference import naive
    o = make_oracle(ctx)

    def run(layer: int, h_in) -> np.ndarray:
        h_in = np.asarray(h_in, np.float32)
        h, _ = naive.layer_forward(o.cfg, o._access(), int(layer), h_in, np.arange(h_in.shape[0]), **o.kw)
        return _np(h).astype(np.float64)
    return run


def router_compare(eng: dict, oracle_idx, excuse: float) -> dict:
    """Engine top-K sets (route_taps) vs the oracle's idx, per row; a set mismatch is excused when the engine margin
    sel[K-1] - sel[K] < `excuse` (DR#9). Report-only."""
    ei = np.sort(np.asarray(eng["idx"]), -1)
    oi = np.sort(np.asarray(oracle_idx), -1)
    n = min(len(ei), len(oi))
    mism = np.any(ei[:n] != oi[:n], -1)
    m = np.asarray(eng["margin"], np.float64)[:n]
    return {"rows": int(n), "set_mismatches": int(mism.sum()), "unexcused": int((mism & (m >= excuse)).sum()),
            "min_margin": float(m.min()) if n else None, "margin_p10": float(np.percentile(m, 10)) if n else None}


def layer_verdict(per_layout: dict, own: str, kinds: dict, vals: dict, metric: str = "own_rel_err") -> dict:
    """Pure B2 verdict from per-layout per-layer metrics ({layout: {layer: {<metric>, ...}}}): a layer passes when its
    `metric` (own_rel_err by default since audit A6; added_rel_err_rc; the legacy added_rel_err only for replays)
    <= its kind's bar (dense / moe); the runtime layout must pass every layer; every OTHER layout must be >=
    orientation_ratio x worse (max metric) or the orientation is not discriminated. Used by the gate and by
    `scripts/tpu/layer_parity.py --replay` on saved results."""
    bars = {"dense": float(vals["added_bar_dense"]), "moe": float(vals["added_bar_moe"])}
    ratio_bar = float(vals["orientation_ratio"])
    layouts, passed, worst, legacy = {}, {}, {}, {}
    for lay, per in per_layout.items():
        out = {}
        for i, r in per.items():
            i = int(i)
            k = kinds[i]["ffn"]
            m = r.get(metric)
            out[i] = dict(r, bar=bars[k], ok=m is not None and bool(np.isfinite(m)) and m <= bars[k])
        layouts[lay] = out
        passed[lay] = bool(out) and all(x["ok"] for x in out.values())
        vs = [x.get(metric) for x in out.values()]
        worst[lay] = None if any(v is None for v in vs) else max(vs, default=None)
        lg = [x.get("added_rel_err") for x in out.values()]
        legacy[lay] = None if any(v is None for v in lg) else max(lg, default=None)
    reasons = []
    if own not in layouts:
        reasons.append(f"runtime layout {own!r} not compared")
    elif not passed[own]:
        bad = sorted(i for i, x in layouts[own].items() if not x["ok"])
        reasons.append(f"runtime layout {own!r} fails {metric} at layers {bad}")
    ratios = {}
    for lay in layouts:
        if lay == own or own not in layouts:
            continue
        if worst[lay] is None or worst[own] is None:
            ratios[lay] = None
            reasons.append(f"layout {lay!r}: {metric} missing, orientation not decided")
            continue
        ratios[lay] = worst[lay] / max(worst[own], 1e-30)
        if ratios[lay] < ratio_bar:
            tail = " (it passes instead)" if passed[lay] and not passed.get(own) else ""
            reasons.append(f"layout {lay!r} only {ratios[lay]:.3g}x worse than {own!r} (< {ratio_bar:g}x): orientation "
                           f"not discriminated{tail}")
    return {"layouts": layouts, "passing_layouts": sorted(k for k, v in passed.items() if v),
            "metric": metric, "max_gate_err": worst, "max_added_rel_err": legacy, "orientation_ratio": ratios,
            "fail_reasons": reasons, "ok": not reasons}


def layer_parity(ctx: dict) -> dict:
    """L2 (PLAN B2): B's per-layer residual (layers `gate.layers`, default [0, 1, 3]) vs the oracle on the same prompt,
    for the engine's shared_expert_layout values in `gate.layouts` (default both when <= 8 layers, else the runtime
    one only: no 2nd 94 GB load). Gated on `gate.l2_metric` (audit A6; default "own": the engine-mode oracle layer run
    on the ENGINE's input tap, ||b_out - O(b_in)|| / ||O(b_in)||; "rc": identity part rc*dIn subtracted) through
    layer_verdict; orientation discriminated by the orientation_ratio; legacy added_rel_err, residual / branch rel
    err, growth, kind, router top-8 + margins and the RMS vote reported. Only the needed layers are run / gathered
    (audit L8: up to max(layers), or all with tap validity; HBM admission).
    Must-FAIL control: the runtime taps shifted by one token row vs the oracle must fail a bar. Tap validity (DR#7):
    the head on the last tap must match the production score program (else INVALID); `gate.tap_validity: false`
    skips it (then recorded as unchecked). Oracle taps from `gate.oracle_cache` when set (miss = INVALID)."""
    import dataclasses as dc
    cfg, mesh = ctx["cfg"], ctx["mesh"]
    spec = gate_spec(ctx)
    vals, overridden = contract_values(ctx)
    layers = sorted({int(i) for i in spec.get("layers", [0, 1, 3])})
    metric = str(spec.get("l2_metric", "own"))
    if metric not in L2_METRICS:
        raise ValueError(f"gate.l2_metric {metric!r} not in {L2_METRICS}")
    if max(layers) >= cfg.num_layers:
        raise ValueError(f"layer_parity needs layers < {cfg.num_layers} loaded (run.model.layers >= {max(layers)+1})")
    ids = prompts_from_spec(ctx, "layer_prompts", [int(spec.get("layer_prompt_len", 32))])[0]
    own = cfg.runtime.shared_expert_layout
    layouts = list(spec.get("layouts") or ([own] if len(layers) > 8 else ["in_out", "out_in"]))
    if own not in layouts:
        layouts.insert(0, own)
    moe = [i for i in layers if cfg.model.is_moe(i)]
    square = bool(moe) and _shared_square(ctx, moe[0])
    check_taps = bool(spec.get("tap_validity", True))
    need = sorted(set(layers) | {i - 1 for i in layers if i > 0})       # layer i's input = layer i-1's output
    b_taps: dict[str, list[np.ndarray]] = {}
    extras: dict[str, Any] = {}
    dump_sel = (sorted({int(r) for r in spec.get("dump_rows") or [] if 0 <= int(r) < len(ids)})
                if spec.get("dump_only") else None)
    if dump_sel is not None:
        layouts = [own]
    skipped: dict[str, str] = {}
    state = ctx["executor"].state
    for lay in layouts:
        if lay == own:
            w = ctx["weights"]
        elif not square:
            skipped[lay] = "shared tensors not square: the other orientation cannot load"
            continue
        else:
            from ergo_tpu.loader.load import load_weights
            cfg2 = dc.replace(cfg, runtime=dc.replace(cfg.runtime, shared_expert_layout=lay))
            m = (ctx.get("run") or {}).get("model") or {}
            w = load_weights(cfg2, mesh, ctx["source"], verify=m.get("verify", "standard"), rank=ctx.get("rank"))
        if lay == own:
            b_taps[lay], extras = prefill_taps(cfg, mesh, w, state, ids, router=bool(moe), head=check_taps,
                                               with_extras=True, layers=need, receipts=ctx.get("receipt"),
                                               small_kv=bool(spec.get("taps_small_kv", False)),
                                               rows=dump_sel)
        else:
            b_taps[lay] = prefill_taps(cfg, mesh, w, state, ids, layers=need, receipts=ctx.get("receipt"))
        if w is not ctx["weights"]:
            del w
    score = run_score(ctx, ids) if check_taps else None       # production program, every rank (SPMD)
    kinds = {i: layer_kind(cfg.model, i) for i in layers}
    res: dict[str, Any] = {"layers": layers, "prompt_len": len(ids), "layouts_requested": layouts, "skipped": skipped,
                           "kinds": kinds, "bars_overridden": overridden, "gate_metric": _L2_KEY[metric],
                           "bars": {"added_dense": vals["added_bar_dense"], "added_moe": vals["added_bar_moe"],
                                    "orientation_ratio": vals["orientation_ratio"],
                                    "residual_report_only": RESIDUAL_BAR, "branch_report_only": BRANCH_BAR}}
    invalid: list[str] = []
    if check_taps:
        d = np.abs(extras["head_target_logprob"] - score["target_logprob"])
        tv = {"max_abs_dlogprob_vs_score": float(d.max()), "tol": float(vals["tap_validity_tol"])}
        tv["ok"] = tv["max_abs_dlogprob_vs_score"] <= tv["tol"]
        res["tap_validity"] = tv
        if not tv["ok"]:
            invalid.append(f"tap validity: head(last tap) differs from the score program by "
                           f"{tv['max_abs_dlogprob_vs_score']:.3g} > {tv['tol']:g} nat (taps program != production, DR#7)")
    else:
        res["tap_validity"] = {"ok": None, "checked": False}
        if not synthetic_model(ctx):     # review:0 #8 (DR#7): unvalidated taps are no evidence on the real model
            invalid.append("tap validity not checked (gate.tap_validity: false) on a non-synthetic model (DR#7)")
    if spec.get("dump_rows") and ctx.get("rank", 0) == 0:
        res["taps_dump"] = dump_tap_rows(ctx, b_taps[own], extras, ids, [int(r) for r in spec["dump_rows"]], layers,
                                          preselected=dump_sel is not None)
    if dump_sel is not None:
        res.update(invalid_reasons=invalid + ["diagnostic dump only (gate.dump_only): taps are row subsets, no L2 "
                                              "verdict"], ok=None, n_compared=0, n_expected=len(layers))
        return finish(ctx, "layer_parity", res)
    gate_progress(ctx, "layer_parity", prompt_len=len(ids), layers=layers, layouts=sorted(b_taps),
                  tap_validity=res["tap_validity"])
    if ctx.get("rank", 0) != 0:
        return finish(ctx, "layer_parity", dict(res, ok=True))
    orc = oracle_provider(ctx)
    res["oracle_source"] = orc.source
    res["oracle_shared_layout"] = oracle_shared_layout(ctx)
    try:
        otaps = orc.residual_taps(ids, layers)
    except OracleMiss as e:
        res.update(invalid_reasons=invalid + [str(e)], ok=None, n_compared=0,
                   n_expected=len(layers) * len(b_taps))
        return finish(ctx, "layer_parity", res)
    rcs = {i: layer_identity_coef(ctx, i) for i in layers}
    own_out: dict[tuple, np.ndarray] = {}
    if metric == "own":
        # audit A6: the oracle layer on the ENGINE's input (layer 0: the embedding, identical on both sides -> the
        # oracle tap itself). Host CPU on rank 0, one layer per (layout, layer).
        # review-fixes MED 3 (DR#4/DR#8, A1/B6): that inline layer oracle obeys the inline policy: synthetic model,
        # or a PARTIAL-layer real run; never |layouts| x |layers| naive MoE layers on the full-depth real model while
        # the pod is held (INVALID instead). Each layer's wall time is logged (oracle_layer_time).
        if not (callable(ctx.get("layer_oracle")) or oracle_inline_allowed(ctx) or partial_layer_run(ctx)):
            res.update(invalid_reasons=invalid + ["own metric needs an inline layer oracle: allowed only on a "
                                                  "synthetic or partial-layer run (DR#4, DR#8)"],
                       ok=None, n_compared=0, n_expected=len(layers) * len(b_taps))
            return finish(ctx, "layer_parity", res)
        from ergo_tpu.runtime import observe
        f = oracle_layer_fn(ctx)
        res["own_oracle_s"] = own_s = {}
        for lay, taps in b_taps.items():
            for i in layers:
                t0 = time.perf_counter()
                own_out[lay, i] = (np.asarray(otaps[i]["h_out"], np.float64) if i == 0
                                   else f(i, np.asarray(taps[i - 1], np.float32)))
                own_s[f"{lay}:{i}"] = dt = round(time.perf_counter() - t0, 3)
                observe.log("oracle_layer_time", gate="layer_parity", layout=lay, layer=int(i), s=dt)
    per_layout: dict[str, dict] = {}
    for lay, taps in b_taps.items():
        per = {}
        for i in layers:
            a_in, a_out = otaps[i]["h_in"], otaps[i]["h_out"]
            b_in = a_in if i == 0 else taps[i - 1]        # layer 0's input = the embedding (exact on both sides)
            per[i] = dict(layer_errors(a_in, a_out, b_in, taps[i], own_out=own_out.get((lay, i)), rc=rcs[i]),
                          **kinds[i])
        per_layout[lay] = per
    v = layer_verdict(per_layout, own, kinds, vals, metric=_L2_KEY[metric])
    res.update(layouts=v["layouts"], passing_layouts=v["passing_layouts"], max_gate_err=v["max_gate_err"],
               max_added_rel_err=v["max_added_rel_err"], orientation_ratio=v["orientation_ratio"],
               fail_reasons=v["fail_reasons"])
    if moe and extras.get("router"):
        exc = float(vals["router_margin_excuse"])
        res["router"] = {i: router_compare(extras["router"][i], otaps[i]["idx"], exc)
                         for i in moe if i in extras["router"] and "idx" in otaps[i]}
    # must-FAIL control: runtime taps shifted by one token row (b row t+1 vs oracle row t) must fail a layer bar
    taps = b_taps[own]
    ctl = {}
    for i in layers:
        a_in, a_out = otaps[i]["h_in"], otaps[i]["h_out"]
        b_in = a_in if i == 0 else taps[i - 1]
        oo = own_out.get((own, i))
        e = layer_errors(np.asarray(a_in)[:-1], np.asarray(a_out)[:-1], np.asarray(b_in)[1:], np.asarray(taps[i])[1:],
                         own_out=None if oo is None else oo[:-1], rc=rcs[i])
        ctl[i] = e[_L2_KEY[metric]]
    ctl_v = layer_verdict({own: {i: {_L2_KEY[metric]: ctl[i]} for i in layers}}, own, kinds, vals,
                          metric=_L2_KEY[metric])
    ctl_each = {i: bool(ctl_v["layouts"][own][i]["ok"]) for i in layers}
    # review:0 #3: the shifted control must fail on EVERY compared layer (one layer whose control passes -> the gate
    # cannot discriminate there -> control ok=True -> INVALID)
    res["control"] = {"what": "runtime taps shifted by one token row vs the oracle (must fail on every layer)",
                      "metric": _L2_KEY[metric], "err": ctl, "per_layer_ok": ctl_each,
                      "ok": any(ctl_each.values()) if ctl_each else None}
    try:
        res["shared_orientation"] = shared_orientation_stats(ctx, otaps)
    except Exception as e:  # noqa: BLE001  (evidence only)
        res["shared_orientation"] = {"error": repr(e)}
    votes = {x["vote"] for x in res["shared_orientation"].values() if isinstance(x, dict) and x.get("vote")}
    res["shared_orientation_vote"] = votes.pop() if len(votes) == 1 else None      # report-only (B2 item 4)
    others = [k for k in b_taps if k != own]
    res["orientation_check"] = ("layouts compared" if others else
                                ("shape (shared tensors not square)" if not square else "runtime layout only"))
    res["n_compared"] = sum(len(p) for p in per_layout.values())
    res["n_expected"] = len(layers) * len(b_taps)
    res["invalid_reasons"] = invalid
    res["ok"] = v["ok"]
    return finish(ctx, "layer_parity", res)


# ------------------------------------------------------------------------------------------------ L3 prefill
def _oracle_lp_of(rows: dict, tok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Oracle logprob of token tok[i] in row i: exact from the full rows when present, else from the top-k (found
    -> exact; not found -> upper bound topk_logprob[:, -1], flagged)."""
    tok = np.asarray(tok, np.int64)
    n = len(tok)
    if "lsm" in rows:
        return np.asarray(rows["lsm"])[np.arange(n), tok], np.ones(n, bool)
    ids, lp = np.asarray(rows["topk_ids"])[:n], np.asarray(rows["topk_logprob"], np.float64)[:n]
    hit = ids == tok[:, None]
    found = hit.any(-1)
    val = np.where(found, (lp * hit).sum(-1), lp[:, -1])
    return val, found


def l3_compare(eng: dict, rows: dict, vals: dict, bar: float) -> dict:
    """docs/GATES.md L3 on one prompt. eng: target_logprob / argmax / argmax_logprob [n] from the score program;
    rows: oracle rows predicting the same targets. -> metrics + ok (p90 < bar, top1-or-near-tie >= top1, bucket rule).
    max |dlogprob| and hard flips are reported, never gating."""
    near_tie = float(vals["near_tie"])
    n = min(len(eng["target_logprob"]), len(rows["target_logprob"]))
    d = np.abs(np.asarray(eng["target_logprob"], np.float64)[:n] - np.asarray(rows["target_logprob"], np.float64)[:n])
    d = np.where(np.isfinite(d), d, 1e9)            # NaN / inf in the engine output is a failure, not a skip
    am = np.asarray(eng["argmax"], np.int64)[:n]
    agree = am == np.asarray(rows["argmax"], np.int64)[:n]
    lp_am, exact = _oracle_lp_of({k: np.asarray(v)[:n] for k, v in rows.items()}, am)
    gap = np.asarray(rows["max_logprob"], np.float64)[:n] - lp_am       # oracle gap(top1, engine argmax) >= 0
    near = agree | ((gap < near_tie) & exact)
    hard = (~agree) & (gap >= near_tie)
    top1 = float(np.mean(near)) if n else 0.0
    edges = list(vals["bucket_edges"]) + [math.inf]
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = d[lo:min(hi, n)] if lo < n else d[:0]
        if sel.size:
            buckets.append({"lo": lo, "hi": None if hi == math.inf else hi, "n": int(sel.size),
                            "p90": float(np.percentile(sel, 90))})
    b0 = buckets[0]["p90"] if buckets else 0.0
    lim = float(vals["bucket_ratio"]) * max(b0, float(vals["bucket_floor"]))
    bucket_ok = all(b["p90"] <= lim for b in buckets[1:])
    p90 = float(np.percentile(d, 90)) if n else math.inf
    r = {"n": int(n), "p90_abs_dlogprob": p90, "max_abs_dlogprob": float(d.max()) if n else None,
         "mean_abs_dlogprob": float(d.mean()) if n else None, "top1_agree": float(agree.mean()) if n else 0.0,
         "top1_agree_or_near_tie": top1, "near_ties": int((near & ~agree).sum()), "hard_flips": int(hard.sum()),
         "hard_flip_max_gap": float(gap[hard].max()) if hard.any() else None,
         "buckets": buckets, "bucket_limit": lim, "bucket_ok": bool(bucket_ok), "bar": bar}
    r["localize_hard_flips"] = bool(hard.mean() > float(vals["hard_flip_localize_frac"]) if n else False) or bool(
        hard.any() and gap[hard].max() > float(vals["hard_flip_localize_nat"]))
    if "argmax_logprob" in eng:
        dam = np.abs(np.asarray(eng["argmax_logprob"], np.float64)[:n] - lp_am)
        r["p90_abs_dlogprob_argmax"] = float(np.percentile(dam[exact], 90)) if exact.any() else None
    # report-only localization (W4 follow-up): the worst rows by |dlogprob| and by hard-flip gap, with positions,
    # so clustering at window / chunk boundaries (bug) can be told from scattered chaos (router near-ties)
    def _row(i):
        out = {"row": int(i), "d": float(d[i]), "agree": bool(agree[i]), "gap": float(gap[i]),
               "gap_exact": bool(exact[i]), "oracle_target_lp": float(np.asarray(rows["target_logprob"])[i]),
               "oracle_max_lp": float(np.asarray(rows["max_logprob"])[i]), "engine_argmax": int(am[i]),
               "oracle_argmax": int(np.asarray(rows["argmax"])[i])}
        if "router_margin" in rows and np.asarray(rows["router_margin"]).ndim == 1:
            out["oracle_router_margin"] = float(np.asarray(rows["router_margin"])[i])
        return out
    if n:
        r["worst_d_rows"] = [_row(i) for i in np.argsort(-d)[:16]]
        hi = np.where(hard)[0]
        r["hard_flip_rows"] = [_row(i) for i in hi[np.argsort(-gap[hi])][:16]]
    r["ok"] = bool(p90 < bar and top1 >= float(vals["top1"]) and bucket_ok)
    return r


def absolute_scores(prompts: list[list[int]], scores: list) -> dict:
    """Audit B1 (report-only, docs/GATES.md §5): absolute quality of score rows on the (natural-text) prompts: mean
    NLL of ids[1:] in nats/token and top-1 accuracy (argmax == the next token), per prompt and pooled token-weighted
    over the prompts with finite rows. scores[i]: target_logprob / argmax arrays (engine score rows or oracle rows),
    or None / an exception (skipped)."""
    per, nll_sum, hit_sum, n_sum = [], 0.0, 0, 0
    for p, sc in zip(prompts, scores):
        if sc is None or isinstance(sc, Exception):
            per.append({"len": len(p), "n": 0, "nll": None, "top1_acc": None})
            continue
        n = min(len(p) - 1, len(sc["target_logprob"]))
        tl = np.asarray(sc["target_logprob"], np.float64)[:n]
        hit = int((np.asarray(sc["argmax"], np.int64)[:n] == np.asarray(p[1:n + 1], np.int64)).sum())
        finite = bool(np.isfinite(tl).all())
        per.append({"len": len(p), "n": int(n), "nll": float(-tl.mean()) if n and finite else None,
                    "top1_acc": hit / n if n else None, "finite": finite})
        if n and finite:
            nll_sum += float(-tl.sum())
            hit_sum += hit
            n_sum += n
    return {"per_prompt": per, "n": n_sum, "nll": nll_sum / n_sum if n_sum else None,
            "top1_acc": hit_sum / n_sum if n_sum else None}


def cache_noise_floor(ctx: dict, orc, prompts: list[list[int]]) -> dict | None:
    """Report-only (audit A3: L3 reads the B6a cache incl. engine-pert): F_cache = p90 |d target logprob (engine,
    engine-pert)| pooled over the prompts whose length is in `gate.pert_prompts` (default [65, 987]), from the B4
    cache entries of oracle_precompute (perturb seed `gate.pert_seed`, default 1234 = its PERT_SEED). Never a bar:
    F enters BAR only through GATES.md §8 (rule fixed before data). None when the oracle reads no cache store."""
    cache = orc if isinstance(orc, CacheOracle) else getattr(orc, "cache", None)
    store = getattr(cache, "store", None)
    if store is None or not hasattr(store, "cache") or not hasattr(store, "params"):
        return None
    spec = gate_spec(ctx)
    lens = [int(x) for x in spec.get("pert_prompts", [65, 987])]
    if not any(len(p) in lens for p in prompts):
        return None                      # no pert prompt in this gate (e.g. TINY): nothing to report
    seed = int(spec.get("pert_seed", 1234))
    pool, per, missing = [], [], []
    try:
        from ergo_tpu.reference.cache import OracleKey
        for p in prompts:
            if len(p) not in lens:
                continue
            base = store.entry(p)
            pe = store.cache.get(OracleKey.make(ids=list(p), **dict(store.params), perturb_seed=seed))
            if base is None or pe is None:
                missing.append({"len": len(p), "engine": base is not None, "engine_pert": pe is not None})
                continue
            d = np.abs(rows_from_entry(base, list(p), 1)["target_logprob"]
                       - rows_from_entry(pe, list(p), 1)["target_logprob"])
            pool.append(d)
            per.append({"len": len(p), "p90": float(np.percentile(d, 90))})
    except Exception as e:  # noqa: BLE001  (evidence only)
        return {"error": repr(e), "report_only": True}
    vals = contract_values(ctx)[0]
    f = float(np.percentile(np.concatenate(pool), 90)) if pool else None
    return {"F_cache": f, "per_prompt": per, "missing": missing, "pert_prompts": lens, "seed": seed,
            "contract_F": vals.get("F"), "report_only": True,
            "bar_if_F_cache": None if f is None else max(float(vals["p90_min_bar"]), float(vals["bar_factor_F"]) * f)}


def _determinism_prompt(spec: dict, prompts: list[list[int]]) -> int | None:
    det = spec.get("determinism")
    if not det:
        return None
    want = det.get("prompt")
    lens = [len(p) for p in prompts]
    if want is None:
        return 0
    if int(want) in lens:
        return lens.index(int(want))
    raise ValueError(f"gate.determinism.prompt {want} matches no prefill prompt length {lens}")


def _determinism_reasons(res: dict) -> list[str]:
    """review:0 #2 (PLAN L3, GATES §3): determinism is a pass criterion; on a non-synthetic model a result without
    it (gate.determinism unset) is INVALID, never PASS."""
    if res.get("determinism") is None and res.get("determinism_required", True):
        return ["determinism not run (set gate.determinism, e.g. {\"prompt\": 987, \"repeats\": 2})"]
    return []


def prefill_parity(ctx: dict, *, name: str = "prefill_parity") -> dict:
    """L3 (docs/GATES.md): the production `score` program vs the oracle rows on each prompt (default 64 and 1024
    tokens; spec `prefill_prompts`): p90 |dlogprob(target)| < BAR, top-1 agree-or-near-tie >= top1, bucket rule;
    determinism (`gate.determinism` {"prompt": <len>, "repeats": n}: score n times, bitwise equal); check_replicas
    identical; prefill health. Must-FAIL control: engine rows vs oracle rows shifted by one.
    cp2: `name` = the gate the result and its deferred oracle items are filed under ("prefill_parity_a" = the paired
    A arm, scripts/tpu/prefill_parity_a.py); `gate.prefill_chunks_arm` (arm_prefill_chunks) replaces the chunk set
    of every score / prefill call (default: runtime.prefill_chunks, unchanged). Result: `prefill_chunks` + per-prompt
    `chunk_plans` (what was run)."""
    from ergo_tpu.runtime import programs as pg
    spec = gate_spec(ctx)
    vals, overridden = contract_values(ctx)
    bar = l3_bar(vals)
    rt = ctx["cfg"].runtime
    arm = arm_prefill_chunks(spec, rt)
    prompts = prompts_from_spec(ctx, "prefill_prompts", spec.get("prefill_lengths", [64, 1024]))
    ours = [run_score(ctx, p, chunks=arm) for p in prompts]
    det_i = _determinism_prompt(spec, prompts)
    determinism = None
    if det_i is not None:
        reps = int(spec["determinism"].get("repeats", 2))
        again = [run_score(ctx, prompts[det_i], chunks=arm) for _ in range(max(1, reps - 1))]
        same = all(np.array_equal(a[k], ours[det_i][k]) for a in again for k in ours[det_i])
        determinism = {"prompt_len": len(prompts[det_i]), "repeats": reps, "bitwise_equal": bool(same)}
    # replica + health check on the production prefill (lane 0) of the first prompt
    _reset(ctx["executor"])
    out = _prefill(ctx, prompts[0], 0, 1, chunks=arm)
    health = bool(pg.read_replicated(out.health))
    chk = pg.read_replicated(ctx["executor"].run({"op": "check_replicas"}))
    replicas_equal = bool(np.all(chk == chk[0]))
    res: dict[str, Any] = {"prompt_lens": [len(p) for p in prompts], "health": health,
                           "replicas_equal": replicas_equal, "determinism": determinism,
                           "determinism_required": not synthetic_model(ctx),
                           "bars": {"p90": bar, "F": vals.get("F"), "top1": vals["top1"], "near_tie": vals["near_tie"],
                                    "bucket_ratio": vals["bucket_ratio"]}, "bars_overridden": overridden,
                           "prefill_chunks": [int(c) for c in (arm if arm is not None else rt.prefill_chunks)],
                           "prefill_chunks_arm": arm is not None,
                           "chunk_plans": [[list(c) for c in gate_chunk_plan(rt, len(p), arm)] for p in prompts]}
    n_expected = sum(len(p) - 1 for p in prompts)
    # audit B1: absolute quality on the natural prompts (report-only); audit B6: device evidence out before the oracle
    res["absolute"] = {"engine": absolute_scores(prompts, ours), "report_only": True}
    gate_progress(ctx, name, prompt_lens=res["prompt_lens"], health=health, replicas_equal=replicas_equal,
                  determinism=determinism, absolute_engine={k: res["absolute"]["engine"][k] for k in ("n", "nll",
                                                                                                    "top1_acc")})
    if ctx.get("rank", 0) != 0:
        return finish(ctx, name, dict(res, ok=True))
    orc = oracle_provider(ctx, gate=None if name == "prefill_parity" else name)
    res["oracle_source"] = orc.source
    res["oracle_shared_layout"] = oracle_shared_layout(ctx)
    ok = health and replicas_equal and (determinism is None or determinism["bitwise_equal"])
    rows_list = []
    for p, o in zip(prompts, ours):
        try:
            rows_list.append(orc.prefill_rows(p, engine=o))
        except OracleMiss as e:
            rows_list.append(e)
    res["absolute"]["oracle"] = absolute_scores(prompts, rows_list)
    res["noise_floor"] = cache_noise_floor(ctx, orc, prompts)
    res.update(prefill_oracle_verdict(prompts, ours, rows_list, vals, bar, ok), n_expected=n_expected)
    res["invalid_reasons"] = res["invalid_reasons"] + _determinism_reasons(res)
    res["deferred"] = deferred_summary(rows_list, [x.get("ok") for x in res["prompts"]],
                                       ok and not _determinism_reasons(res))
    return finish(ctx, name, res)


# ------------------------------------------------------------------------------------------------ L4 decode
def oracle_greedy_check(ctx: dict, oracle, prompt: list[int], gen: list[int]) -> dict:
    """Teacher-forced oracle argmax under the strict-thinking mask (same special ids as the sampler) vs `gen`.
    Also the must-FAIL control from the same rows: gen shifted by one (token k+1 judged against row k)."""
    import torch
    from ergo_tpu.config import CTRL
    from ergo_tpu.reference.naive import strict_thinking_mask
    near_tie = float(contract_values(ctx)[0]["near_tie"])
    V = ctx["cfg"].model.vocab_size
    sp = special_ids(ctx, V)
    if not gen:
        return {"n": 0, "agree": 0, "excused": 0, "mismatches": [], "n_bad": 0, "n_over_max_gap": 0, "off_k": [],
                "bad_k": [], "ok": False, "control": {"n": 0, "bad": 0, "ok": None}}
    lg = oracle.prefill_logits(list(prompt) + list(gen[:-1]))
    lg = lg if isinstance(lg, torch.Tensor) else torch.as_tensor(np.asarray(lg))
    thinking = prompt[-1] == CTRL["ctrl1"]
    think_len = 0
    agree, excused, bad = 0, 0, []
    ctl_bad = 0
    for k, tok in enumerate(gen):
        row = strict_thinking_mask(lg[len(prompt) - 1 + k].float(), thinking=thinking, think_len=think_len,
                                   special_ids=sp)
        lsm = torch.log_softmax(row.double(), -1)
        am = int(torch.argmax(row))
        if am == tok:
            agree += 1
        elif float(lsm[am] - lsm[tok]) < near_tie:
            excused += 1
        else:
            bad.append({"k": k, "engine": int(tok), "oracle": am, "gap": float(lsm[am] - lsm[tok])})
        if k + 1 < len(gen):           # control: the NEXT token judged against this row
            nt = int(gen[k + 1])
            if am != nt and float(lsm[am] - lsm[nt]) >= near_tie:
                ctl_bad += 1
        if thinking:
            think_len += 1
            if tok == CTRL["ctrl2"]:
                thinking = False
    n_ctl = len(gen) - 1
    vals = contract_values(ctx)[0]
    return {"n": len(gen), "agree": agree, "excused": excused, "mismatches": bad[:8], "n_bad": len(bad),
            "n_over_max_gap": n_over_max_gap(bad, vals), **off_rows(bad, vals),
            "ok": l4_greedy_ok(vals, len(gen), agree, excused, bad), "control": {"n": n_ctl, "bad": ctl_bad, "ok": (ctl_bad == 0) if n_ctl > 0 else None}}


def expected_tokens(prompt: list[int], gen: list[int], n_new: int, max_seq: int) -> int:
    """How many tokens L4 must compare for this prompt: n_new (capped by max_seq), fewer only when generation ended
    on a stop id (a valid finish); anything else short is a short count (INVALID)."""
    from ergo_tpu.config import STOP_IDS
    want = int(min(n_new, max_seq - len(prompt)))
    if gen and len(gen) < want and int(gen[-1]) in STOP_IDS:
        return len(gen)
    return want


def batched_vs_solo(ctx: dict, prompts: list[list[int]], solo: list[list[int]], batched: list[list[int]],
                    gap_bar: float) -> list[dict]:
    """Per lane i: batched[i] == solo[i] (both greedy from prompts[i]), except that a different lane bucket may
    legitimately flip a near tie (different MoE batch shapes / accumulation order): at the first divergence both
    tokens must be within `gap_bar` nats under the model's own teacher-forced logprobs (score program; the
    strict-thinking mask cancels in the difference). A length-only difference (one is a prefix) is not ok.
    Fixed control flow on every rank (reads only replicated tokens)."""
    out = []
    for i, (p, s_tok, b_tok) in enumerate(zip(prompts, solo, batched)):
        if b_tok == s_tok:
            out.append({"lane": i, "equal": True, "ok": True})
            continue
        j = next((j for j, (x, y) in enumerate(zip(s_tok, b_tok)) if x != y), min(len(s_tok), len(b_tok)))
        if j >= min(len(s_tok), len(b_tok)):
            out.append({"lane": i, "equal": False, "first_diff": j, "gap": None, "ok": False})
            continue
        la = run_score(ctx, list(p) + s_tok[: j + 1])["target_logprob"][-1]
        lb = run_score(ctx, list(p) + b_tok[: j + 1])["target_logprob"][-1]
        gap = float(abs(la - lb))
        out.append({"lane": i, "equal": False, "first_diff": j, "gap": gap, "ok": gap < gap_bar})
    return out


# ------------------------------------------------------------------------------------------------ re-prefill judge (v2.3)
# GATES v2.3 §6: decode vs re-prefill and batched vs solo are judged token by token, teacher-forced on each sequence's
# OWN prefix, by the production score program (the solo prefill path), with the classes and the count rule of G-S1
# (v2.2 §9, calibrated from B6a): long greedy equality is never the gate (DR#14, PB dead-ends/long-greedy-equality-as-gate).
J_AGREE, J_NEAR_TIE, J_FRAGILE, J_BAD = 0, 1, 2, 3
J_CLASS_NAMES = ("agree", "near_tie", "fragile", "bad")


def reprefill_rule_on(vals: dict) -> bool:
    """True under a v2.3 contract (`reprefill_top1` set); False -> the v1 max-gap / first-divergence rules."""
    return vals.get("reprefill_top1") is not None


def special_mask(ctx: dict) -> np.ndarray:
    """bool[V] of the strict-thinking special ids (ctx["mask"], else the default ids of the model's vocab)."""
    m = ctx.get("mask")
    if m is not None:
        return np.asarray(m, bool)
    v = int(ctx["cfg"].model.vocab_size)
    out = np.zeros(v, bool)
    out[list(special_ids(ctx, v))] = True
    return out


def judge_classes(tokens, argmax, argmax_lp, target_lp, thinking, think_len, special: np.ndarray,
                  vals: dict) -> np.ndarray:
    """Classes of judged tokens from unmasked score rows (pure). gap = max logprob - logprob(token) (0 when the token
    IS the argmax): agree / near tie (< reprefill_near_tie) / fragile (< reprefill_bad_gap) / BAD. Strict thinking:
    a token the masks ban in its state is BAD; a row whose (unmasked) argmax is banned has a masked gap <= the
    unmasked one, unknown from these rows -> at most fragile (never BAD on the score program's word alone)."""
    from ergo_tpu.runtime.spec_gates import banned, gap_of
    g = gap_of(tokens, argmax, argmax_lp, target_lp)
    tie, bad = float(vals["reprefill_near_tie"]), float(vals["reprefill_bad_gap"])
    c = np.where(g <= 0.0, J_AGREE, np.where(g < tie, J_NEAR_TIE, np.where(g < bad, J_FRAGILE, J_BAD)))
    ban_tok = banned(tokens, thinking, think_len, special)
    ban_am = banned(argmax, thinking, think_len, special)
    c = np.where(ban_am & ~ban_tok, np.minimum(c, J_FRAGILE), c)
    return np.where(ban_tok, J_BAD, c).astype(np.int64)


def reprefill_judge(ctx: dict, prompt: list[int], gen: list[int], vals: dict, *, shift: bool = False) -> np.ndarray:
    """Classes of the tokens `gen` greedy-generated from `prompt`, each judged on its own prefix by ONE score-program
    pass over prompt + gen. shift=True: the must-FAIL control, token j+1 judged at the row of token j (a SECOND
    score pass over the same ids with shifted explicit targets; equal rows as long as the score program is
    deterministic, which L3's determinism pair checks). Fixed control flow on every rank (reads replicated outputs)."""
    from ergo_tpu.config import CTRL
    from ergo_tpu.runtime.spec_gates import thinking_states
    gen = [int(t) for t in gen]
    m = len(gen) - (1 if shift else 0)
    if m <= 0:
        return np.zeros(0, np.int64)
    ids = [int(t) for t in prompt] + gen
    th, tl = thinking_states(gen, bool(prompt) and int(prompt[-1]) == CTRL["ctrl1"])
    r0 = len(prompt) - 1
    if shift:
        targets = list(ids[1:]) + [0]
        for j in range(m):
            targets[r0 + j] = gen[j + 1]
        sc = run_score(ctx, ids, targets)
        judged, th, tl = np.asarray(gen[1:], np.int64), th[:m], tl[:m]
    else:
        sc = run_score(ctx, ids)
        judged = np.asarray(gen, np.int64)
    rows = slice(r0, r0 + m)
    return judge_classes(judged, np.asarray(sc["argmax"])[rows], np.asarray(sc["argmax_logprob"])[rows],
                         np.asarray(sc["target_logprob"])[rows], th, tl, special_mask(ctx), vals)


def judge_verdict(classes: list, vals: dict) -> dict:
    """Per sequence: v2.4 (`reprefill_off_rate` set) n > 0 and #off-argmax (fragile + BAD) <= seq_off_allowed(n, m)
    over the m sequences of this verdict; v2.3 (rate None) (agree + near tie) / n >= reprefill_top1. Pooled over the
    sequences: #BAD <= the reprefill_bad_conf quantile of Binomial(#fragile + #BAD, reprefill_bad_rate) (the G-S1
    rule, GATES v2.2 §9). `can_fail` per sequence: whether ANY count of that n could fail its rule (the control needs
    it)."""
    top1, rate = float(vals["reprefill_top1"]), vals.get("reprefill_off_rate")
    m = len(classes)
    per, tot = [], np.zeros(4, np.int64)
    for c in classes:
        cnt = np.bincount(np.asarray(c, np.int64), minlength=4)[:4]
        tot += cnt
        n = int(cnt.sum())
        off = int(cnt[J_FRAGILE]) + int(cnt[J_BAD])
        share = (n - off) / n if n else 0.0
        rec = {"n": n, **{J_CLASS_NAMES[i]: int(cnt[i]) for i in range(4)}, "share": round(share, 5)}
        if rate is not None:
            allowed = seq_off_allowed(n, m, float(rate), float(vals["reprefill_seq_conf"]))
            rec.update(off_allowed=allowed, ok=bool(n > 0 and off <= allowed), can_fail=bool(allowed < n))
        else:
            rec.update(ok=bool(n > 0 and share >= top1), can_fail=bool(n > 0))
        per.append(rec)
    n_off = int(tot[J_FRAGILE] + tot[J_BAD])
    allowed = binom_quantile(n_off, float(vals["reprefill_bad_rate"]), float(vals["reprefill_bad_conf"]))
    ok = bool(per) and all(p["ok"] for p in per) and int(tot[J_BAD]) <= allowed
    return {"ok": ok, "per_sequence": per, "pooled": {J_CLASS_NAMES[i]: int(tot[i]) for i in range(4)},
            "n_off_argmax": n_off, "bad_allowed": allowed, "n_sequences": m,
            "bars": {k: vals.get(k) for k in ("reprefill_near_tie", "reprefill_top1", "reprefill_bad_gap",
                                              "reprefill_bad_rate", "reprefill_bad_conf", "reprefill_off_rate",
                                              "reprefill_seq_conf")}}


def judge_control(ctx: dict, prompts: list[list[int]], seqs: list[list[int]], vals: dict) -> dict:
    """Must-FAIL control of the re-prefill judge: EVERY solo sequence shifted by one (token j+1 judged at the row of
    token j) must fail the per-sequence rule ON ITS OWN (review:0 #3 precedent: the control must fail on every compared
    unit; a pooled-BAD failure or one failing sequence is not enough). `ok` = any shifted sequence passes (must be
    False); None when some sequence cannot fail (fewer than 2 tokens, or its allowance >= its n): undecided ->
    INVALID."""
    what = "solo tokens shifted by one, re-prefill judge (must FAIL on every sequence)"
    cls = [reprefill_judge(ctx, p, g, vals, shift=True) for p, g in zip(prompts, seqs)]
    if not cls:
        return {"what": what, "n": 0, "ok": None}
    v = judge_verdict(cls, vals)
    per = v["per_sequence"]
    undecided = [i for i, p in enumerate(per) if not p["can_fail"]]
    return {"what": what, "n": len(cls), "ok": None if undecided else any(p["ok"] for p in per),
            "per_sequence_ok": [p["ok"] for p in per], "undecided": undecided, "pooled": v["pooled"],
            "shares": [p["share"] for p in per]}


def decode_parity(ctx: dict) -> dict:
    """L4 (docs/GATES.md): greedy decode (prefill + on-device loop, solo in the smallest bucket) of each prompt
    (default: 64 random tokens, and the same + ctrl1 for strict thinking) for `gate.n_new` (64) tokens; checks
      oracle: every token == oracle teacher-forced argmax with the same strict-thinking mask (near ties excused);
      re-prefill: the score program's argmax over prompt + gen agrees (non-thinking prompts; near ties excused);
      batched: all prompts in lanes 0.. of the largest bucket == the solo runs (a divergence must start at a near
               tie, < near_tie nats under the score program).
    GATES v2.3 (`reprefill_top1` set): re-prefill and batched are the re-prefill judge (every solo sequence, thinking
    included, and every batched lane judged on its own prefix; judge_verdict) with its own must-FAIL control (solo
    shifted by one, `reprefill_control`); the oracle part counts BAD gaps over all prompts (l4_pooled_bad).
    GATES v2.4 (`reprefill_off_rate` / `decode_off_rate` set): the per-sequence / per-prompt bar is the binomial
    off-argmax count of seq_off_allowed (family-wise over the sequences of each verdict), and the control must
    fail on every shifted sequence.
    n_compared = oracle-checked tokens; n_expected = n_new per prompt unless it stopped on a stop id. Must-FAIL
    control: tokens shifted by one vs the same oracle rows."""
    from ergo_tpu.config import CTRL
    cfg = ctx["cfg"]
    spec = gate_spec(ctx)
    vals, overridden = contract_values(ctx)
    n_new = int(spec.get("n_new", 64))
    prompts = decode_prompt_set(ctx)
    buckets = sorted(cfg.runtime.decode_lane_buckets)
    b_solo, b_max = buckets[0], buckets[-1]
    solo, health = [], []
    for p in prompts:
        t, h = greedy_lanes(ctx, [p], n_new, b_solo)
        solo.append(t[0])
        health.extend(h)
    k = min(b_max, int(spec.get("batch_lanes", b_max)))
    batch_prompts = [prompts[i % len(prompts)] for i in range(k)]
    bt, h = greedy_lanes(ctx, batch_prompts, n_new, b_max)
    health.extend(h)
    bs_gap = float(vals["batched_solo_gap"])
    batched = batched_vs_solo(ctx, batch_prompts, [solo[i % len(prompts)] for i in range(k)], bt, bs_gap)
    judge = reprefill_rule_on(vals)
    extra: dict[str, Any] = {}
    if judge:       # v2.3: every lane / solo sequence judged on its own prefix; the first divergence is report-only
        bv = judge_verdict([reprefill_judge(ctx, p, g, vals) for p, g in zip(batch_prompts, bt)], vals)
        for x, s in zip(batched, bv["per_sequence"]):
            x["first_divergence_ok_v1"] = x["ok"]
            x["judge"], x["ok"] = s, s["ok"]
        # every one of the k batched lanes must be judged (fail closed on a short lane list; gate-calib review #3)
        bv["lanes_judged"] = len(bv["per_sequence"])
        batched_ok = bool(bv["ok"]) and len(bv["per_sequence"]) == len(batched) == len(bt) == k
        rv = judge_verdict([reprefill_judge(ctx, p, g, vals) for p, g in zip(prompts, solo)], vals)
        rep = list(rv["per_sequence"])
        extra = {"batched_vs_solo_verdict": {k_: v_ for k_, v_ in bv.items() if k_ != "per_sequence"},
                 "decode_vs_reprefill_verdict": {k_: v_ for k_, v_ in rv.items() if k_ != "per_sequence"},
                 "decode_vs_reprefill_ok": rv["ok"], "reprefill_control": judge_control(ctx, prompts, solo, vals),
                 "reprefill_rule": "v2.3 re-prefill judge"}
    else:
        batched_ok = all(x["ok"] for x in batched)
        rp_gap = float(vals["decode_reprefill_gap"])
        rep = []
        for p, g in zip(prompts, solo):
            if p[-1] == CTRL["ctrl1"] or len(g) < 2:
                rep.append(None)
                continue
            sc = run_score(ctx, list(p) + list(g))
            rows = range(len(p) - 1, len(p) - 1 + len(g))
            gaps = [0.0 if int(sc["argmax"][r]) == g[j] else float(sc["argmax_logprob"][r] - sc["target_logprob"][r])
                    for j, r in enumerate(rows)]
            rep.append({"max_gap": max(gaps), "ok": max(gaps) < rp_gap})
    exp = [expected_tokens(p, g, n_new, cfg.runtime.max_seq) for p, g in zip(prompts, solo)]
    res: dict[str, Any] = {"n_new": n_new, "prompt_lens": [len(p) for p in prompts], "tokens": solo,
                           "expected_tokens": exp,
                           "health": all(health), "batched_eq_solo": batched_ok, "batch_lanes": k, "batched_tokens": bt,
                           "batched_vs_solo": batched, "bars_overridden": overridden,
                           "buckets": [b_solo, b_max], "decode_vs_reprefill": rep, **extra}
    gate_progress(ctx, "decode_parity", prompt_lens=res["prompt_lens"], health=res["health"],
                  batched_eq_solo=batched_ok, decode_vs_reprefill_ok=[None if r is None else r["ok"] for r in rep],
                  tokens=solo, expected_tokens=exp)
    if ctx.get("rank", 0) != 0:
        return finish(ctx, "decode_parity", dict(res, ok=True))
    orc = oracle_provider(ctx)
    res["oracle_source"] = orc.source
    res["oracle_shared_layout"] = oracle_shared_layout(ctx)
    checks = []
    for p, g in zip(prompts, solo):
        try:
            checks.append(orc.greedy_check(p, g))
        except OracleMiss as e:
            checks.append(e)
    res.update(decode_oracle_verdict(res, prompts, checks, exp, vals))
    dev_ok = bool(res["health"]) and batched_ok and reprefill_ok(res)
    res["deferred"] = deferred_summary(checks, [o.get("ok") for o in res["oracle"]], dev_ok)
    return finish(ctx, "decode_parity", res)


def decode_prompt_set(ctx: dict) -> list[list[int]]:
    """L4 prompts: spec `decode_prompts`, else a random `decode_prompt_len` prompt + its ctrl1 (thinking) variant."""
    from ergo_tpu.config import CTRL
    spec = gate_spec(ctx)
    base = prompts_from_spec(ctx, "decode_prompts", [int(spec.get("decode_prompt_len", 64))])
    prompts = list(base)
    if not spec.get("decode_prompts"):
        prompts.append(base[0] + [CTRL["ctrl1"]])
    return prompts


# ------------------------------------------------------------------------------------------------ mid-bucket batched == solo
def bucket_lane_checks(spec: dict, runtime_buckets) -> list[tuple[int, int]]:
    """[(bucket b, live lanes k)] of gate bucket_parity (audit #1). `spec.lane_checks` [[b, k], ...] if given, else
    for each b in `spec.buckets` (default [5, 8]) the two edges a serving bucket b sees: the fewest live lanes that
    choose it (one more than the next smaller bucket of runtime buckets + spec buckets + {1}) and b (full)."""
    if spec.get("lane_checks"):
        out = [(int(b), int(k)) for b, k in spec["lane_checks"]]
    else:
        bks = [int(b) for b in spec.get("buckets", [5, 8])]
        allb = sorted(set(int(x) for x in runtime_buckets) | set(bks) | {1})
        out = []
        for b in bks:
            lo = max(x for x in allb if x < b) + 1 if b > 1 else 1
            out += [(b, k) for k in sorted({lo, b})]
    if not out:
        raise ValueError("bucket_parity: no lane checks")
    for b, k in out:
        if not 1 <= k <= b:
            raise ValueError(f"bucket_parity: live lanes {k} outside [1, bucket {b}]")
    if len(set(out)) != len(out):
        raise ValueError(f"bucket_parity: duplicate lane checks {out}")
    return out


def bucket_parity(ctx: dict) -> dict:
    """Audit #1 (serve-buckets preset (1,5,8,16)): greedy decode of k live lanes in decode bucket b == each prompt
    solo in the smallest runtime bucket, near-tie divergences excused (batched_vs_solo, contract batched_solo_gap),
    for every (b, k) of bucket_lane_checks (default (5,2) (5,5) (8,6) (8,8): dead padded lanes and full buckets).
    Device-only (no oracle): the CORRECTNESS of the tokens is L4's job; this gate only shows that the extra buckets
    give the solo tokens. n_compared = lanes compared, n_expected = sum of k. Must-FAIL control: per prompt, the
    gap between solo token 0 and solo token 1 at the same row (a shifted token) must reach the bar for at least one
    prompt (else the gap rule cannot discriminate and the gate is INVALID).
    GATES v2.3 (`reprefill_top1` set): every lane of every check is judged on its own prefix by the re-prefill judge,
    pooled over all checks (judge_verdict); the first divergence from solo is report-only; must-FAIL control = the
    solo sequences shifted by one under the same judge (judge_control).
    GATES v2.4 (`reprefill_off_rate` set): ONE judge verdict over every lane of every check (the per-sequence
    binomial bar is family-wise over all of them); a short lane list fails closed.
    run.json `gate`: decode_prompts (| decode_prompt_len), n_new (64), buckets ([5, 8]) | lane_checks [[b, k], ...]."""
    cfg = ctx["cfg"]
    rt = cfg.runtime
    spec = gate_spec(ctx)
    vals, overridden = contract_values(ctx)
    n_new = int(spec.get("n_new", 64))
    checks = bucket_lane_checks(spec, rt.decode_lane_buckets)
    prompts = decode_prompt_set(ctx)
    n_used = min(len(prompts), max(k for _, k in checks))
    b_solo = min(rt.decode_lane_buckets)
    solo, health = [], []
    for p in prompts[:n_used]:
        t, h = greedy_lanes(ctx, [p], n_new, b_solo)
        solo.append(t[0])
        health.extend(h)
    bs_gap = float(vals["batched_solo_gap"])
    judge = reprefill_rule_on(vals)
    results, all_cls = [], []
    for b, k in checks:
        lp = [prompts[i % n_used] for i in range(k)]
        bt, h = greedy_lanes(ctx, lp, n_new, b)
        health.extend(h)
        lanes = batched_vs_solo(ctx, lp, [solo[i % n_used] for i in range(k)], bt, bs_gap)
        if judge:   # v2.3: each lane judged on its own prefix (one verdict over all checks, below)
            all_cls += [reprefill_judge(ctx, p, g, vals) for p, g in zip(lp, bt)]
        results.append({"bucket": b, "live_lanes": k, "health": all(h), "ok": all(x["ok"] for x in lanes),
                        "n_equal": sum(1 for x in lanes if x["equal"]), "lanes": lanes, "tokens": bt})
    extra: dict[str, Any] = {}
    if judge:
        # ONE verdict over every lane of every check (its m = all lanes: the v2.4 per-sequence bar is family-wise over
        # them); the per-lane records go back to their checks; the first divergence is report-only
        v = judge_verdict(all_cls, vals)
        per = list(v["per_sequence"])
        for r in results:
            for x in r["lanes"]:
                s = per.pop(0) if per else {"ok": False, "missing": True}
                x["first_divergence_ok_v1"] = x["ok"]
                x["judge"], x["ok"] = s, s["ok"]
            r["ok"] = all(x["ok"] for x in r["lanes"])
        n_lanes = sum(len(r["lanes"]) for r in results)
        v["lanes_judged"] = len(all_cls)
        ok = all(health) and v["ok"] and len(all_cls) == n_lanes == sum(k for _, k in checks)
        control = judge_control(ctx, prompts[:n_used], solo, vals)
        extra = {"verdict": {k_: v_ for k_, v_ in v.items() if k_ != "per_sequence"},
                 "reprefill_rule": "v2.3 re-prefill judge"}
    else:
        # v1 must-FAIL control: a shifted token (solo token 1 in place of token 0) must be told apart by the gap rule
        ctl = []
        for p, g in zip(prompts[:n_used], solo):
            if len(g) < 2 or g[0] == g[1]:
                ctl.append({"gap": None, "flagged": False})
                continue
            la = run_score(ctx, list(p) + [g[0]])["target_logprob"][-1]
            lb = run_score(ctx, list(p) + [g[1]])["target_logprob"][-1]
            gap = float(abs(la - lb))
            ctl.append({"gap": gap, "flagged": gap >= bs_gap})
        n_flag = sum(1 for c in ctl if c["flagged"])
        ok = all(health) and all(r["ok"] for r in results)
        control = {"n": len(ctl), "flagged": n_flag, "rows": ctl, "ok": (n_flag == 0) if ctl else None}
    res: dict[str, Any] = {"n_new": n_new, "prompt_lens": [len(p) for p in prompts[:n_used]], "solo_bucket": b_solo,
                           "solo_tokens": solo, "checks": results, "health": all(health),
                           "batched_solo_gap": bs_gap, "bars_overridden": overridden, "ok": ok,
                           "n_compared": sum(len(r["lanes"]) for r in results),
                           "n_expected": sum(k for _, k in checks),
                           "control": control, **extra}
    gate_progress(ctx, "bucket_parity", health=res["health"],
                  checks=[{k: r[k] for k in ("bucket", "live_lanes", "ok", "n_equal")} for r in results])
    return finish(ctx, "bucket_parity", res)


def bucket_oracle(ctx: dict) -> dict:
    """CPU-oracle certification of the mid decode buckets (bko, notes/bucket-oracle-handover.md): the lane checks of
    bucket_parity (bucket_lane_checks; same prompts, same lane -> prompt map, same order, solo pass first), but EVERY
    batched lane's (prompt, generated tokens) goes to the oracle teacher-forced greedy check (orc.greedy_check, the
    deferred machinery of decode_parity under gate.oracle = "defer": one oracle_todo item per lane, filed under this
    gate; the merge recomputes the verdict in complete_deferred). Verdict = bucket_oracle_verdict (GATES §6
    bucket_oracle): the L4 oracle part of decode_oracle_verdict with the run's contract values over the DISTINCT
    sequences (lanes with the same prompt AND tokens are one sequence): near ties excused; v2.4 per-sequence
    off-argmax count with m = distinct compared sequences; v2.3 pooled BAD count over distinct oracle rows
    (l4_pooled_bad_rows: a row shared by lanes counts once); must-FAIL control = each sequence's tokens shifted by one
    vs the same oracle rows (must fail on every sequence); oracle miss / deferral -> INVALID (never PASS). Device part =
    health only: the re-prefill judge and batched == solo are NOT part of this verdict (they are bucket_parity's);
    `solo_equal` per lane is report-only. Lanes with the same prompt AND the same tokens share oracle rows (the
    checker dedupes identical sequences); any other lane is its own oracle sequence.
    A separate step: bucket_parity and every other gate are unchanged; no score programs (gate_programs).
    run.json `gate`: decode_prompts | decode_prompt_len, n_new (64), buckets | lane_checks [[b, k], ...], oracle."""
    cfg = ctx["cfg"]
    rt = cfg.runtime
    spec = gate_spec(ctx)
    vals, overridden = contract_values(ctx)
    n_new = int(spec.get("n_new", 64))
    checks = bucket_lane_checks(spec, rt.decode_lane_buckets)
    prompts = decode_prompt_set(ctx)
    n_used = min(len(prompts), max(k for _, k in checks))
    b_solo = min(rt.decode_lane_buckets)
    solo, health = [], []
    for p in prompts[:n_used]:                   # report-only reference (and the same call history as bucket_parity)
        t, h = greedy_lanes(ctx, [p], n_new, b_solo)
        solo.append(t[0])
        health.extend(h)
    results, lanes, lane_prompts, lane_tokens = [], [], [], []
    for b, k in checks:
        lp = [prompts[i % n_used] for i in range(k)]
        bt, h = greedy_lanes(ctx, lp, n_new, b)
        health.extend(h)
        n_eq = 0
        for i, p in enumerate(lp):          # a lane missing from the decode result is judged as empty (fails closed)
            g = [int(x) for x in bt[i]] if i < len(bt) else []
            eq = g == [int(x) for x in solo[i % n_used]]
            n_eq += int(eq)
            lanes.append({"bucket": b, "live_lanes": k, "lane": i, "prompt": i % n_used, "solo_equal": eq})
            lane_prompts.append(p)
            lane_tokens.append(g)
        results.append({"bucket": b, "live_lanes": k, "health": all(h), "n_lanes": len(bt), "n_solo_equal": n_eq})
    exp = [expected_tokens(p, g, n_new, rt.max_seq) for p, g in zip(lane_prompts, lane_tokens)]
    res: dict[str, Any] = {"n_new": n_new, "prompt_lens": [len(p) for p in prompts[:n_used]], "solo_bucket": b_solo,
                           "solo_tokens": solo, "checks": results, "lanes": lanes,
                           "lane_prompt_lens": [len(p) for p in lane_prompts], "tokens": lane_tokens,
                           "expected_tokens": exp, "health": all(health), "bars_overridden": overridden,
                           "oracle_rule": "L4 oracle part (decode_oracle_verdict) over every batched lane"}
    gate_progress(ctx, "bucket_oracle", health=res["health"], checks=results, tokens=lane_tokens,
                  expected_tokens=exp)
    if ctx.get("rank", 0) != 0:
        return finish(ctx, "bucket_oracle", dict(res, ok=True))
    orc = oracle_provider(ctx, gate="bucket_oracle")
    res["oracle_source"] = orc.source
    res["oracle_shared_layout"] = oracle_shared_layout(ctx)
    ochecks = []
    for p, g in zip(lane_prompts, lane_tokens):
        try:
            ochecks.append(orc.greedy_check(p, g))
        except OracleMiss as e:
            ochecks.append(e)
    res.update(bucket_oracle_verdict(res, lane_prompts, lane_tokens, ochecks, exp, vals))
    res["deferred"] = deferred_summary(ochecks, [o.get("ok") for o in res["oracle"]], bool(res["health"]))
    return finish(ctx, "bucket_oracle", res)


# ------------------------------------------------------------------------------------------------ L5 GO (d) divergences
# notes/serve-smoke-handover.md GO rule (d): every concurrent-vs-sequential divergence of the L5 smoke runs is verified
# post hoc as a near tie BY THE GATES v2.3 JUDGE (§6 batched vs solo): at the first differing row, BOTH tokens are
# agree / near tie (max logprob - logprob(token) < contract reprefill_near_tie, strict-thinking rules of
# judge_classes), and every concurrent (got) continuation passes the per-sequence re-prefill judge, with the v2.3
# must-FAIL control (the same sequences shifted by one must FAIL, each on its own; undecided -> INVALID). The v1
# first-divergence gap (batched_vs_solo, batched_solo_gap) is implied by two near-tie classes and is also required.
# Items come from scripts/tpu/l5_divergences.py prepare (host side, the served tokenizer).
DIV_STOP = -1                 # "a stop id": finish "stop" drops the id (eos | ctrl100) from the API text
DIV_CONTROL_CANDIDATES = 4    # report-only extra control: prompt tokens scored, the lowest-logprob one is reported
DIV_OK_CLASSES = (J_AGREE, J_NEAR_TIE)


def divergence_item_problems(it: Any, vocab: int | None = None) -> list[str]:
    """Why a prepared item cannot be judged ([] = judgeable). A `mismatch` item (the preparer could not rebuild the
    server's tokens: retokenized length != completion_tokens, prompt length != eq_prompt_tokens, ...) never is. The
    server evidence the item carries is re-checked here, independent of the preparer: len(prompt_ids) ==
    prompt_tokens_server, len(got_ids) / len(want_ids) == completion_tokens [got, want], finish in {stop, length}, and
    a stop marker present exactly when (and only at the end of a completion that) finished on "stop"."""
    if not isinstance(it, dict):
        return ["item is not an object"]
    if it.get("mismatch"):
        return [f"retokenization mismatch: {it['mismatch']}"]
    try:
        p = [int(t) for t in it["prompt_ids"]]
        pre = [int(t) for t in it["prefix_ids"]]
        w, g = int(it["want_tok"]), int(it["got_tok"])
        wi = [int(t) for t in it["want_ids"]]
        gi = [int(t) for t in it["got_ids"]]
        fin = list(it["finish"])
        ct = [None if c is None else int(c) for c in it["completion_tokens"]]
        pts = int(it["prompt_tokens_server"])
    except (KeyError, TypeError, ValueError) as e:
        return [f"malformed item: {e!r}"]
    out = []
    j = len(pre)
    if not p:
        out.append("empty prompt_ids")
    if pts != len(p):
        out.append(f"prompt: {len(p)} ids, server prompt_tokens {pts}")
    if w == g:
        out.append("want_tok == got_tok")
    if wi[:j] != pre or gi[:j] != pre or wi[j:j + 1] != [w] or gi[j:j + 1] != [g]:
        out.append("prefix_ids / want_ids / got_ids / want_tok / got_tok disagree")
    if DIV_STOP in wi[:-1] or DIV_STOP in gi[:-1] or DIV_STOP in pre:
        out.append("a stop marker before the end of a completion")
    if len(fin) != 2 or len(ct) != 2:
        out.append("finish / completion_tokens are not [got, want] pairs")
    else:
        for side, ids, f, c in (("got", gi, fin[0], ct[0]), ("want", wi, fin[1], ct[1])):
            if f not in ("stop", "length"):
                out.append(f"{side}: finish {f!r} (only stop / length are judgeable)")
            if c is None or c != len(ids):
                out.append(f"{side}: {len(ids)} ids (stop marker counted), server completion_tokens {c}")
            if (f == "stop") != (bool(ids) and ids[-1] == DIV_STOP):
                out.append(f"{side}: stop marker present != finish 'stop'")
    if vocab is not None:
        bad = [t for t in p if not 0 <= t < vocab] + [t for t in wi + gi if t != DIV_STOP and not 0 <= t < vocab]
        if bad:
            out.append(f"token ids outside the vocabulary [0, {vocab}): {bad[:4]}")
    return out


def divergence_lengths(it: dict) -> list[int]:
    """Sequence lengths the judge scores for one item: prompt + prefix + 1 (both divergent tokens, the stop-id
    candidates, the report-only control) and prompt + the got continuation without its stop marker (re-prefill judge
    and its shifted must-FAIL control: the same ids)."""
    p, pre = len(it["prompt_ids"]), len(it["prefix_ids"])
    return [p + pre + 1] + ([p + len(g)] if (g := divergence_got_gen(it)) else [])


def divergence_got_gen(it: dict) -> list[int]:
    """The concurrent run's generated tokens without the stop marker (the sequence the re-prefill judge scores)."""
    return [int(t) for t in it["got_ids"] if int(t) != DIV_STOP]


def divergence_tokenizer_check(ctx: dict, items: list) -> dict:
    """Rank 0, host only (no device work): the SERVED tokenizer (ctx tokenizer, run.model.tokenizer_dir) re-encodes
    every judgeable item's texts (encode(text), no special parsing, as /v1/completions) to exactly the preparer's ids
    (prompt; want / got completion without the stop marker). A preparer run with another tokenizer would judge other
    tokens: a difference, or no tokenizer on rank 0, makes the gate INVALID. Followers: not checked (rank 0 seals)."""
    if int(ctx.get("rank", 0) or 0) != 0:
        return {"role": "follower", "ok": None}
    tok = ctx.get("tokenizer")
    if tok is None:
        return {"ok": None, "error": "no served tokenizer on rank 0 (run.model.tokenizer_dir)"}
    bad, n = [], 0
    for it in items:
        if divergence_item_problems(it):
            continue
        n += 1
        for key, ids in (("prompt_text", it["prompt_ids"]), ("want_text", it["want_ids"]),
                         ("got_text", it["got_ids"])):
            text = it.get(key)
            ref = [int(t) for t in ids if int(t) != DIV_STOP]
            if not isinstance(text, str) or [int(t) for t in tok.encode(text)] != ref:
                bad.append({"source": it.get("source"), "field": key})
    return {"ok": not bad, "n_items": n, "n_bad": len(bad), "bad": bad[:16]}


def _div_score_last(ctx: dict, ids: list[int], tok: int) -> tuple[float, int, float]:
    """Score program over ids + [tok]: (logprob of tok at the last row, that row's argmax, argmax logprob)."""
    sc = run_score(ctx, list(ids) + [int(tok)])
    return (float(np.asarray(sc["target_logprob"])[-1]), int(np.asarray(sc["argmax"])[-1]),
            float(np.asarray(sc["argmax_logprob"])[-1]))


def judge_divergence(ctx: dict, it: dict, bar: float, vals: dict, special: np.ndarray) -> dict:
    """One divergence at row prompt + prefix (first differing token j): the v2.3 class (judge_classes: gap to the
    row's argmax vs reprefill_near_tie, strict-thinking state of the prefix) of want_tok (sequential baseline) AND of
    got_tok (concurrent run); near_tie iff both are agree / near tie AND the v1 batched_vs_solo gap < `bar` (implied;
    also required). A DIV_STOP side stands for the stop id the API did not name: under greedy decoding the emitted
    stop is the masked argmax, so it is resolved to the score program's likelier of STOP_IDS and THAT id must be agree
    / near tie (both candidates' logprobs and classes reported). Determinism: the want and got passes share the row,
    so its argmax and argmax logprob must match bitwise, and the batched_vs_solo gap must equal |lw - lg| bitwise.
    Report-only: the lowest-logprob of DIV_CONTROL_CANDIDATES ordinary prompt tokens at the row (its class and gap).
    The got continuation's re-prefill verdict and the gate's must-FAIL control are pooled over the distinct items in
    divergence_judge. Fixed control flow on every rank (decisions read replicated score outputs only)."""
    from ergo_tpu.config import CTRL, STOP_IDS
    from ergo_tpu.runtime.spec_gates import thinking_states
    p = [int(t) for t in it["prompt_ids"]]
    pre = [int(t) for t in it["prefix_ids"]]
    row = p + pre
    j = len(pre)
    th, tl = thinking_states(pre + [0], bool(p) and p[-1] == CTRL["ctrl1"])
    th, tl = th[j:j + 1], tl[j:j + 1]

    def cls_of(tok: int, lp: float, am: int, alp: float) -> int:
        return int(judge_classes(np.asarray([tok], np.int64), np.asarray([am], np.int64), np.asarray([alp]),
                                 np.asarray([lp]), th, tl, special, vals)[0])

    toks, stop_res = {}, {}
    for side in ("want", "got"):
        t = int(it[f"{side}_tok"])
        if t == DIV_STOP:
            sc = {int(s): _div_score_last(ctx, row, s) for s in STOP_IDS}
            t = max(sorted(sc), key=lambda s: sc[s][0])
            stop_res[side] = {"resolved": t, "logprob": {str(s): v[0] for s, v in sc.items()},
                              "class": {str(s): J_CLASS_NAMES[cls_of(s, *v)] for s, v in sc.items()}}
        toks[side] = t
    w, g = toks["want"], toks["got"]
    lw, am, alp = _div_score_last(ctx, row, w)
    lg, am_g, alp_g = _div_score_last(ctx, row, g)
    bv = batched_vs_solo(ctx, [p], [pre + [w]], [pre + [g]], bar)[0]
    gap = bv.get("gap")
    cw, cg = cls_of(w, lw, am, alp), cls_of(g, lg, am, alp)
    v1_ok = bool(bv["ok"]) and gap is not None
    rec: dict[str, Any] = {
        "first_diff_token": j, "prompt_len": len(p), "want_tok": w, "got_tok": g, "stop_resolution": stop_res,
        "logprob_want": lw, "logprob_got": lg, "argmax": am, "argmax_logprob": alp,
        "argmax_is": "want" if am == w else ("got" if am == g else "other"),
        "gap_want_to_argmax": alp - lw, "gap_got_to_argmax": alp - lg,
        "class_want": J_CLASS_NAMES[cw], "class_got": J_CLASS_NAMES[cg],
        "gap": gap, "first_divergence_ok_v1": v1_ok,
        "near_tie": cw in DIV_OK_CLASSES and cg in DIV_OK_CLASSES and v1_ok,
        "prefers": "want" if lw > lg else ("got" if lg > lw else "equal"),
        "determinism_ok": (gap is not None and float(abs(lw - lg)) == float(gap) and am == am_g
                           and float(alp) == float(alp_g))}
    excl = {w, g, am}
    mid = len(p) // 2
    order = [mid + (k + 1) // 2 * (1 if k % 2 else -1) for k in range(2 * len(p))]
    cands: list[int] = []
    for k in order:
        if 0 <= k < len(p):
            t = p[k]
            if t not in excl and t not in cands and 0 <= t < len(special) and not special[t]:
                cands.append(t)
                if len(cands) == DIV_CONTROL_CANDIDATES:
                    break
    if cands:
        clp = {t: _div_score_last(ctx, row, t)[0] for t in cands}
        c = min(sorted(clp), key=lambda t: clp[t])
        cc = cls_of(c, clp[c], am, alp)
        rec["control_low_token"] = {"report_only": True, "token": c, "candidates": {str(t): v for t, v in clp.items()},
                                    "gap_to_want": float(abs(lw - clp[c])), "class": J_CLASS_NAMES[cc],
                                    "flagged": cc not in DIV_OK_CLASSES}
    else:
        rec["control_low_token"] = {"report_only": True, "token": None, "flagged": None}
    return rec


def divergence_judge(ctx: dict) -> dict:
    """L5 GO rule (d) (notes/serve-smoke-handover.md): every divergence a serve_smoke `*_equality` check lists in
    `needs_near_tie_check` is verified post hoc as a near tie by the GATES v2.3 judge (§6 batched vs solo), contract
    values only:
      (i)  per item, at the first differing row (score program on prompt + common completion prefix): the want
           (sequential) AND got (concurrent) tokens are each agree / near tie (< reprefill_near_tie to the row's
           argmax; judge_classes strict-thinking rules); the v1 gap |lw - lg| < batched_solo_gap is also required;
      (ii) the per-sequence re-prefill judge (judge_verdict) passes on every distinct got continuation (the concurrent
           lane, stop marker excluded), m = those sequences.
    Must-FAIL control (GATES §2 bucket_parity v2.3 / v2.4): the same got sequences shifted by one must each FAIL the
    per-sequence rule on their own (judge_control); a sequence that cannot fail -> undecided -> INVALID.
    Identical (prompt, prefix, tokens) items are scored once; identical (prompt, got continuation) sequences once.
    PASS iff (i) holds for every item and (ii) holds; FAIL otherwise (= NO-GO); INVALID on any unjudgeable item
    (retokenization mismatch, malformed, server-evidence miss), a served-tokenizer disagreement, a control that did
    not fail or is undecided, a score-determinism miss, or a contract without the v2.3 judge.
    n_compared = items judged, n_expected = items. run.json `gate`: divergence_items (l5_divergences.py prepare)."""
    spec = gate_spec(ctx)
    vals, overridden = contract_values(ctx)
    bar = float(vals["batched_solo_gap"])
    V = int(ctx["cfg"].model.vocab_size)
    items = list(spec.get("divergence_items") or [])
    special = special_mask(ctx)
    reasons: list[str] = []
    rule_on = reprefill_rule_on(vals)
    if not rule_on:
        reasons.append("rule (d) needs the GATES v2.3 judge: the contract has reprefill_top1 null")
    if not items:
        reasons.append("gate.divergence_items is empty: nothing to judge")
    tok_check = divergence_tokenizer_check(ctx, items)
    if int(ctx.get("rank", 0) or 0) == 0 and tok_check.get("ok") is not True:
        reasons.append(f"served tokenizer check: {tok_check.get('error') or tok_check.get('bad')}")
    cache: dict[str, dict] = {}
    seqs: dict[str, int] = {}
    seq_prompts: list[list[int]] = []
    seq_gens: list[list[int]] = []
    rows = []
    for it in items:
        src = it.get("source") if isinstance(it, dict) else None
        rec: dict[str, Any] = {"source": src, "i": it.get("i") if isinstance(it, dict) else None}
        probs = divergence_item_problems(it, V) if rule_on else ["not judged: no v2.3 judge in the contract"]
        if probs:
            rec.update(judged=False, near_tie=None, problems=probs)
            if rule_on:
                reasons.append(f"{src}: {'; '.join(probs)}")
            rows.append(rec)
            continue
        key = json.dumps([it["prompt_ids"], it["prefix_ids"], it["want_tok"], it["got_tok"], it["got_ids"]])
        if key not in cache:
            cache[key] = dict(judge_divergence(ctx, it, bar, vals, special), unique=len(cache))
        gen = divergence_got_gen(it)
        skey = json.dumps([it["prompt_ids"], gen])
        if gen and skey not in seqs:
            seqs[skey] = len(seq_gens)
            seq_prompts.append([int(t) for t in it["prompt_ids"]])
            seq_gens.append(gen)
        rec.update(judged=True, **cache[key], seq=seqs.get(skey) if gen else None)
        rows.append(rec)
    uniq = list(cache.values())
    cls = [reprefill_judge(ctx, p, g, vals) for p, g in zip(seq_prompts, seq_gens)]
    verdict = judge_verdict(cls, vals) if cls else None
    control = judge_control(ctx, seq_prompts, seq_gens, vals) if rule_on else {"ok": None}
    low = [u["control_low_token"]["flagged"] for u in uniq]
    control["report_low_token"] = {"report_only": True, "n": len(uniq), "flagged": sum(1 for f in low if f is True),
                                   "what": f"got replaced by the lowest-logprob of {DIV_CONTROL_CANDIDATES} ordinary "
                                           "prompt tokens: class at the row not agree / near tie"}
    judged = [r for r in rows if r.get("judged")]
    for r in judged:
        if r["seq"] is not None:
            c = cls[r["seq"]]
            j = r["first_diff_token"]
            r["judge_got"] = {**verdict["per_sequence"][r["seq"]],
                              "class_at_divergence": J_CLASS_NAMES[int(c[j])] if j < len(c) else None}
        else:
            r["judge_got"] = None
    if judged and not cls:
        reasons.append("no got continuation to judge (every got side is a bare stop at token 0)")
    if any(not u["determinism_ok"] for u in uniq):
        reasons.append("score program not deterministic: the same row gave different argmax / gaps")
    not_tie = [r["source"] for r in judged if not r["near_tie"]]
    seq_ok = verdict is not None and bool(verdict["ok"])
    res: dict[str, Any] = {
        "rule": "GATES v2.3 judge (§6 batched vs solo): at the first divergence want and got each agree / near tie "
                "(< reprefill_near_tie to the score-program argmax) and |lw - lg| < batched_solo_gap; every got "
                "continuation passes the per-sequence re-prefill judge; control: those sequences shifted by one "
                "must each FAIL",
        "reprefill_near_tie": vals.get("reprefill_near_tie"), "batched_solo_gap": bar,
        "bars_overridden": overridden, "n_items": len(items), "n_unique": len(uniq), "n_sequences": len(cls),
        "items": rows, "items_not_near_tie": not_tie, "sequence_verdict": verdict,
        "unjudgeable": [r["source"] for r in rows if not r.get("judged")],
        "tokenizer_check": tok_check, "control": control, "invalid_reasons": reasons,
        "ok": bool(items) and rule_on and len(judged) == len(items) and not not_tie and seq_ok,
        "n_compared": len(judged), "n_expected": len(items)}
    gate_progress(ctx, "divergence_judge", n_items=len(items), n_unique=len(uniq), n_sequences=len(cls),
                  near_tie=[(r["source"], r.get("near_tie"), r.get("class_want"), r.get("class_got"), r.get("gap"))
                            for r in rows], sequences_ok=seq_ok)
    return finish(ctx, "divergence_judge", res)


# ------------------------------------------------------------------------------------------------ startup programs (B5)
def _lengths_from_spec(spec: dict, key: str, len_key: str, default: list[int], max_seq: int) -> list[int]:
    if spec.get(key):
        return [len(p) for p in spec[key]]
    v = spec.get(len_key, default)
    return [min(int(n), max_seq - 2) for n in (v if isinstance(v, (list, tuple)) else [v])]


def gate_programs(cfg, spec: dict, name: str) -> list[list]:
    """The device programs gate `name` runs with this spec, as [kind, arg] keys (kind: prefill | score | decode |
    check_replicas): the worker AOT-compiles them at startup so a gate never live-compiles (DR#6, DR#15).
    layer_parity's taps program is not a production program (live-compiled in gate mode)."""
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    rt = cfg.runtime
    keys: set[tuple] = set()

    def chunks(n):
        return {c for c, _ in plan_prompt_chunks(int(n), rt)}
    if name in PREFILL_GATES:             # cp2: prefill_parity_a plans with gate.prefill_chunks_arm (a runtime subset)
        arm = arm_prefill_chunks(spec, rt)
        lens = _lengths_from_spec(spec, "prefill_prompts", "prefill_lengths", [64, 1024], rt.max_seq)
        for n in lens:
            keys |= {("score", c) for c, _ in gate_chunk_plan(rt, n, arm)}
        keys |= {("prefill", c) for c, _ in gate_chunk_plan(rt, lens[0], arm)}
        keys.add(("check_replicas", None))
    elif name == "decode_parity":
        lens = _lengths_from_spec(spec, "decode_prompts", "decode_prompt_len", [64], rt.max_seq)
        if not spec.get("decode_prompts"):
            lens = lens[:1] + [lens[0] + 1]
        n_new = int(spec.get("n_new", 64))
        bks = sorted(rt.decode_lane_buckets)
        keys |= {("decode", bks[0]), ("decode", bks[-1])}
        for n in lens:
            keys |= {("prefill", c) for c in chunks(n)}
            for m in range(n + 1, min(n + n_new, rt.max_seq) + 1):       # re-prefill / batched-gap scores
                keys |= {("score", c) for c in chunks(m)}
    elif name == "bucket_parity":
        lens = _lengths_from_spec(spec, "decode_prompts", "decode_prompt_len", [64], rt.max_seq)
        if not spec.get("decode_prompts"):
            lens = lens[:1] + [lens[0] + 1]
        checks = bucket_lane_checks(spec, rt.decode_lane_buckets)
        lens = lens[: max(k for _, k in checks)]
        n_new = int(spec.get("n_new", 64))
        keys.add(("decode", min(rt.decode_lane_buckets)))
        keys |= {("decode", b) for b, _ in checks}
        for n in lens:
            keys |= {("prefill", c) for c in chunks(n)}
            for m in range(n + 1, min(n + n_new, rt.max_seq) + 1):       # batched-gap / control scores
                keys |= {("score", c) for c in chunks(m)}
    elif name == "bucket_oracle":         # no score programs: the lanes are judged by the CPU oracle
        lens = _lengths_from_spec(spec, "decode_prompts", "decode_prompt_len", [64], rt.max_seq)
        if not spec.get("decode_prompts"):
            lens = lens[:1] + [lens[0] + 1]
        checks = bucket_lane_checks(spec, rt.decode_lane_buckets)
        lens = lens[: max(k for _, k in checks)]
        keys.add(("decode", min(rt.decode_lane_buckets)))
        keys |= {("decode", b) for b, _ in checks}
        for n in lens:
            keys |= {("prefill", c) for c in chunks(n)}
    elif name == "divergence_judge":
        for it in spec.get("divergence_items") or []:
            if not divergence_item_problems(it):
                for n in divergence_lengths(it):
                    keys |= {("score", c) for c in chunks(n)}
    elif name == "layer_parity":
        if spec.get("tap_validity", True):
            lens = _lengths_from_spec(spec, "layer_prompts", "layer_prompt_len", [32], rt.max_seq)
            keys |= {("score", c) for c in chunks(lens[0])}
    else:
        return []
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], -1 if k[1] is None else k[1]))]


def standalone_mesh(shape: tuple[int, int] | None = None):
    """Mesh over this process's devices for gates run without the worker (one host / CPU)."""
    import jax
    from jax.sharding import Mesh
    from ergo_tpu.config import EXPERT, FEATURE
    devs = jax.devices()
    n = len(devs)
    if shape is None:
        mf = 4 if n % 4 == 0 else 1
        shape = (n // mf, mf)
    return Mesh(np.asarray(devs[: shape[0] * shape[1]]).reshape(shape), (EXPERT, FEATURE))


def write_result(path: str | None, res: dict) -> None:
    txt = json.dumps(res, indent=1, default=str)
    if path:
        Path(path).write_text(txt, encoding="utf-8")
    print(txt if len(txt) < 20000 else json.dumps({"ok": res.get("ok")}))


__all__ = ["rounding_gate", "replica_gate", "layer_parity", "prefill_parity", "decode_parity", "prefill_taps",
           "run_score", "greedy_lanes", "oracle_greedy_check", "finish", "seal", "status_of", "publish_verdict",
           "contract_info", "contract_values", "git_blob_sha", "l3_bar", "l3_compare", "layer_verdict",
           "gate_programs", "oracle_provider", "OracleMiss", "OracleDeferred", "CacheOracle", "DeferOracle",
           "InlineOracle", "complete_deferred", "prefill_oracle_verdict", "decode_oracle_verdict", "todo_ctx",
           "oracle_mode", "oracle_key_params", "rows_from_entry", "greedy_check_from_topk", "standalone_mesh",
           "write_result"]
