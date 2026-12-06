"""Variant == production BITWISE on the loaded weights (audit 2026-12-03 #5): a layout-neutral runtime variant that
must not change any value (first use: {"mxfp8_fused_epilogue": true}) is built in-process on the SAME weights
(decode_bench.variant_programs) and run against the production programs on the same inputs:
  score:  per prompt, the teacher-forced score program (prefill path, chunked like the engine): target logprob,
          argmax and argmax logprob at every position must be bitwise equal (f32 bits);
  decode: greedy decode of the prompts (lanes 0..k-1) in every decode bucket of `buckets` (b = 1: each prompt solo)
          must give the identical tokens, with health true on both sides.
Device-only (no oracle, no CPU admission); the variant programs compile live inside the step (their own Programs
object, as decode_bench variants). A-vs-A first: production score of prompt 0 run twice must be bitwise equal (else
INVALID: the program is not deterministic and a variant diff would mean nothing). Must-FAIL control: the score of
prompt 0 under `control_variant` (default {"mxfp8_act": false}, a known value change) must differ from production.
n_compared / n_expected = score prompts + decode lanes compared.
run.json `gate`: variant (required), control_variant, prompts | decode_prompts (first `n_prompts`, default 2),
n_new (32), buckets ([min, max] of runtime.decode_lane_buckets), permute_lanes (false; true: `parity_lanes`, the
decode commands use a non-identity lane order that is NOT its own inverse (rotation by one: lanes 1..b-1, 0; a
reversal would be an involution and could not tell a forward permutation from its inverse) and b = 1 runs in the
last lane, not lane 0; e.g. for kv_take_fast, audit #7). The lanes actually sent are recorded per bucket (`lanes`).
fill_lanes (false; true: at b > 1 the prompts are cycled over ALL b rows, row i decodes prompt i % n_prompts, so
every row of the bucket is live and compared: a row-index / bounds bug on rows >= n_prompts shows; review of track
bundle-cfg). sample ([]; e.g. [{"temperature": 0.7, "top_p": 0.9, "seed": 1}]): the decode comparison repeated with
SAMPLING rows (row i uses sample[i % len], seed + i) in every bucket: sampled tokens bitwise, production vs variant
(greedy decode cannot see a sampler-only change: sample() returns the argmax for temperature 0). A row with a high
temperature and top_p close to 1 takes the sampler's exact path (the candidates miss nucleus mass). Sampling A-vs-A:
production sampled at the last bucket twice must be equal, else INVALID.

SPEC MODE (`spec: true`, track spec-path-parity 2026-12-04; needs a spec launch, --spec-json): the score / plain
decode evidence above does not cover spec_decode (block verify at b*(K+1) rows, the draft model, the
plan_slots_kernel_max_routes cap, MXFP8 qdq tiles at T = round_up(K+1, 8)). With `spec` on, per served K (`spec_ks`,
default spec.all_ks() = spec.k and every K of spec.k_by_ctx) and spec lane bucket (`spec_buckets`, default
spec.lane_buckets; rows as the decode buckets: b = 1 each prompt solo, b > 1 bucket_rows / parity_lanes), the
production and the variant programs on the SAME weights each run three greedy spec passes of the same prompts:
  rounds: spec_decode with n_rounds = 1 per call until `spec_n_new` tokens (default n_new) -> tokens + tau per round;
  calls:  the same with spec.rounds_per_call rounds per call (the serving call shape) -> tokens + the per-call
          spec_stats histogram and emitted counts;
  probe:  the whole stream again with spec_decode built with programs.build_programs(probe_rounds=P)
          (`probe_rounds`, default 2; gate-only, never serves; the production body plus outputs), P rounds per call,
          so EVERY round of the stream is recorded (review 2026-12-04: one call saw only the first P rounds, and the
          realistic bundle faults showed only in the logits) -> `logits_rounds`: per round, the sha256 of each verify
          row's f32 logits (rows 0..K, bitwise), `logits`: the full f32 arrays of the first call (first-diff vocab id),
          the drafts and tau of every round, and its tokens.
Required bitwise production == variant: tokens, per-round tau, per-call histograms and counts, verify logits of every
row of every round, drafts, probe tau and tokens (`spec` rows of the result; `equal` per row and per field).
Sampled spec rows (the `sample` rows, mode "sample") run only when spec.sampling is on (else sampled lanes never take
spec_decode: recorded in `spec_sample_note`). Spec A-vs-A first: the first (K, bucket) case of each mode run twice on
production must be bitwise equal (tokens, tau, logits, drafts), else INVALID. Must-FAIL control (spec part): the probe
pass of the first case under `control_variant` must differ from production; control.ok is False only when BOTH the
score control and the spec control differ (spec_only: the spec control alone). `spec_only` (false) skips the score /
plain decode parts. Report only: `rounds_vs_calls_equal` (production tokens of the two call shapes),
`probe_tokens_equal` / `probe_tau_vs_rounds_equal` (the probe stream vs the production passes) and
`plan_slots_kernel` per case (verify routes b*(K+1)*top_k vs runtime.plan_slots_kernel_max_routes: which plan_slots
path the verify takes). n_expected adds one row per (mode, K, bucket, row).

Needs the model: a step of `ergo launch --mode gate:ladder --gate-json @configs/ladder_mxfp8_epi.json` (spec mode:
`--spec-json @configs/spec_kctx.json --gate-json @configs/ladder_spec_variant_parity.json`).
"""
from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NEEDS_WEIGHTS = True
SCORE_KEYS = ("target_logprob", "argmax", "argmax_logprob")


def _db():
    from ergo_tpu.runtime.worker import load_gate
    return load_gate("decode_bench")


def resolve(spec: dict, rt) -> dict:
    v = dict(spec.get("variant") or {})
    if "reverse_lanes" in spec:
        raise ValueError("variant_parity: `reverse_lanes` was replaced by `permute_lanes` (a reversal is its own "
                         "inverse: it cannot catch a forward-for-inverse permutation bug)")
    if not v:
        raise ValueError("variant_parity needs a non-empty `variant` (runtime overrides)")
    buckets = [int(b) for b in (spec.get("buckets") or [min(rt.decode_lane_buckets), max(rt.decode_lane_buckets)])]
    sample = spec.get("sample") or []
    if not isinstance(sample, list) or not all(isinstance(r, dict) for r in sample):
        raise ValueError(f"variant_parity `sample` must be a list of {{temperature, top_p, seed}} rows, got {sample!r}")
    rows = []
    for r in sample:
        unknown = sorted(set(r) - {"temperature", "top_p", "seed"})
        if unknown:
            raise ValueError(f"variant_parity `sample` row keys unknown: {unknown}")
        t, tp, sd = float(r.get("temperature", 0.0)), float(r.get("top_p", 1.0)), int(r.get("seed", 0))
        if not t > 0 or not 0 < tp <= 1 or sd < 0:
            raise ValueError(f"variant_parity `sample` row needs temperature > 0, 0 < top_p <= 1, seed >= 0: {r}")
        rows.append({"temperature": t, "top_p": tp, "seed": sd})
    n_new = int(spec.get("n_new", 32))
    return {"variant": v, "control_variant": dict(spec.get("control_variant") or {"mxfp8_act": False}),
            "n_prompts": int(spec.get("n_prompts", 2)), "n_new": n_new, "buckets": buckets,
            "permute_lanes": bool(spec.get("permute_lanes", False)), "fill_lanes": bool(spec.get("fill_lanes", False)),
            "sample": rows, "spec": bool(spec.get("spec", False)), "spec_only": bool(spec.get("spec_only", False)),
            "spec_ks": [int(k) for k in spec["spec_ks"]] if spec.get("spec_ks") else None,
            "spec_buckets": [int(b) for b in spec["spec_buckets"]] if spec.get("spec_buckets") else None,
            "spec_n_new": int(spec.get("spec_n_new", n_new)), "probe_rounds": int(spec.get("probe_rounds", 2))}


def resolve_spec_mode(sp: dict, rt, spec_cfg) -> None:
    """Spec mode defaults / checks (no devices): spec launch, served K, spec lane buckets, probe rounds, room."""
    if not sp["spec"]:
        if sp["spec_only"]:
            raise ValueError("variant_parity `spec_only` needs `spec: true`")
        return
    if spec_cfg is None or not getattr(spec_cfg, "enabled", False):
        raise ValueError("variant_parity `spec: true` needs a spec launch (--spec-json '{\"enabled\": true, ...}')")
    served = [int(k) for k in getattr(spec_cfg, "all_ks", lambda: (int(spec_cfg.k),))()]
    ks = sp["spec_ks"] or served
    bad = [k for k in ks if k not in served]
    if bad or len(set(ks)) != len(ks):
        raise ValueError(f"variant_parity spec_ks {ks}: every K must be a served K {served} (spec.k / spec.k_by_ctx), "
                         "distinct")
    sp["spec_ks"] = ks
    lb = [int(b) for b in spec_cfg.lane_buckets]
    bks = sp["spec_buckets"] or lb
    for b in bks:
        if b not in lb or b > rt.batch_lanes:
            raise ValueError(f"variant_parity spec bucket {b} not in spec.lane_buckets {lb}")
        if b != 1 and b < sp["n_prompts"] and not sp["fill_lanes"]:
            raise ValueError(f"spec bucket {b} < n_prompts {sp['n_prompts']} (b = 1 runs each prompt solo)")
    sp["spec_buckets"] = bks
    if not 1 <= sp["probe_rounds"] <= int(spec_cfg.rounds_per_call):
        raise ValueError(f"probe_rounds {sp['probe_rounds']} outside [1, spec.rounds_per_call "
                         f"{spec_cfg.rounds_per_call}]")
    if sp["spec_n_new"] < 2:
        raise ValueError("spec_n_new >= 2")
    sp["spec_rounds_per_call"] = int(spec_cfg.rounds_per_call)
    sp["spec_sampling"] = bool(getattr(spec_cfg, "sampling", False))


def check_static(rt, spec: dict, spec_cfg=None) -> dict:
    """Preflight (no devices): variant and control resolve and are layout-neutral and not no-ops, buckets compiled by
    the runtime and large enough for the prompts, prompts fit max_seq; spec mode: resolve_spec_mode."""
    sp = resolve(spec, rt)
    resolve_spec_mode(sp, rt, spec_cfg)
    db = _db()
    db.check_variants_static(rt, [sp["variant"], sp["control_variant"]], 1)
    for b in sp["buckets"]:
        if b not in rt.decode_lane_buckets:
            raise ValueError(f"bucket {b} not in runtime.decode_lane_buckets {rt.decode_lane_buckets}")
        if b != 1 and b < sp["n_prompts"]:
            raise ValueError(f"bucket {b} < n_prompts {sp['n_prompts']} (b = 1 runs each prompt solo)")
    prompts = spec.get("prompts") or spec.get("decode_prompts") or []
    if prompts and max(len(p) for p in prompts[: sp["n_prompts"]]) + sp["n_new"] >= rt.max_seq:
        raise ValueError(f"a prompt + n_new reaches max_seq {rt.max_seq}")
    if sp["spec"] and prompts:
        room = max(len(p) for p in prompts[: sp["n_prompts"]]) + sp["spec_n_new"] + max(sp["spec_ks"]) + 1
        if room >= rt.max_seq:
            raise ValueError(f"a prompt + spec_n_new + K + 1 reaches max_seq {rt.max_seq}")
    if sp["n_prompts"] < 1 or sp["n_new"] < 2:
        raise ValueError("n_prompts >= 1 and n_new >= 2")
    return sp


def _spec_cfg(run: dict):
    """SpecConfig of a run.json (None without a spec launch)."""
    import dataclasses

    from ergo_tpu.config import SpecConfig
    raw = (run or {}).get("spec") or {}
    if not raw.get("enabled"):
        return None
    return SpecConfig.from_json({k: v for k, v in raw.items() if k in {f.name for f in dataclasses.fields(SpecConfig)}})


def preflight(run: dict) -> None:
    """worker.gate_preflight / ladder.preflight: a bad spec stops the run BEFORE the weight load."""
    from ergo_tpu.runtime.worker import runtime_config
    check_static(runtime_config(run or {}), dict((run or {}).get("gate") or {}), _spec_cfg(run or {}))


def _prompts(ctx: dict, sp: dict) -> list[list[int]]:
    from ergo_tpu.runtime import gates
    spec = gates.gate_spec(ctx)
    if spec.get("prompts"):
        ps = [[int(t) for t in p] for p in spec["prompts"]]
    else:
        ps = gates.decode_prompt_set(ctx)
    return ps[: sp["n_prompts"]]


@contextlib.contextmanager
def _running(ctx: dict, cfg_v, progs_v):
    """The executor runs `progs_v` (same weights, same state layout) inside the block; production after it."""
    ex = ctx["executor"]
    old = (ex.cfg, ex.programs)
    ex.cfg, ex.programs = cfg_v, progs_v
    try:
        yield dict(ctx, cfg=cfg_v, programs=progs_v)
    finally:
        ex.cfg, ex.programs = old


def _bits(a) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(a))
    return a.view(np.uint64) if a.dtype == np.float64 else a


def score_diff(a: dict, b: dict) -> dict:
    """Bitwise comparison of two run_score results (float64 holding f32 values: f32 -> f64 is injective)."""
    out = {"equal": True}
    for k in SCORE_KEYS:
        x, y = _bits(a[k]), _bits(b[k])
        if x.shape != y.shape:
            out.update(equal=False, first_diff={"key": k, "pos": None, "shapes": [x.shape, y.shape]})
            return out
        bad = np.flatnonzero(x != y)
        if bad.size:
            p = int(bad[0])
            out.update(equal=False, first_diff={"key": k, "pos": p, "a": float(a[k][p]), "b": float(b[k][p])},
                       n_diff=int(bad.size))
            return out
    return out


def parity_lanes(b: int, batch_lanes: int, permute: bool) -> list[int]:
    """Decode lanes of bucket b. Identity 0..b-1 unless `permute`: b = 1 -> the last lane (a slice stuck on lane 0
    shows); b > 1 -> rotation by one (1, .., b-1, 0): for b > 2 not an involution, so a program that applies the
    forward permutation where it needs the inverse (kv_take_fast lanes_inv) reads the wrong rows and differs."""
    if not permute:
        return list(range(b))
    if b == 1:
        return [int(batch_lanes) - 1]
    return list(range(1, b)) + [0]


def bucket_rows(n_prompts: int, b: int, fill_lanes: bool) -> list[int]:
    """Prompt index of every decoded row of bucket b: b = 1 -> each prompt solo; b > 1 -> 0..n-1, or with
    `fill_lanes` all b rows (row i -> prompt i % n)."""
    if b == 1 or not fill_lanes:
        return list(range(n_prompts))
    return [i % n_prompts for i in range(b)]


def sample_rows(sample: list[dict], n_rows: int) -> list[dict] | None:
    """Sampling parameters of rows 0..n_rows-1 (row i: sample[i % len], seed + i); None = greedy."""
    if not sample:
        return None
    return [dict(sample[i % len(sample)], seed=int(sample[i % len(sample)]["seed"]) + i) for i in range(n_rows)]


def _greedy(ctx: dict, prompts: list[list[int]], n_new: int, b: int,
            permute_lanes: bool = False, fill_lanes: bool = False,
            sample: list[dict] | None = None) -> tuple[list[list[int]], bool]:
    """Tokens of every row of bucket_rows(...) (greedy, or sampled with `sample` rows) and the health."""
    from ergo_tpu.runtime import gates
    lanes = parity_lanes(b, ctx["cfg"].runtime.batch_lanes, permute_lanes)
    kw = {"lanes": lanes} if permute_lanes else {}
    rows = bucket_rows(len(prompts), b, fill_lanes)
    smp = sample_rows(sample or [], len(rows))
    if b == 1:
        toks, health = [], []
        for i, p in enumerate(prompts):
            t, h = gates.greedy_lanes(ctx, [p], n_new, 1, sampling=None if smp is None else [smp[i]], **kw)
            toks.append(t[0])
            health += h
        return toks, all(health)
    t, h = gates.greedy_lanes(ctx, [prompts[j] for j in rows], n_new, b, sampling=smp, **kw)
    return t, all(h)


def _first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# ------------------------------------------------------------------------------------------------ spec mode
def _spec_lanes_rows(n_prompts: int, b: int, sp: dict, batch_lanes: int) -> list[tuple[list[int], list[int]]]:
    """[(lanes, prompt index per row)] of one spec bucket: b = 1 -> one solo pass per prompt; b > 1 -> one pass of
    bucket_rows over parity_lanes (rows beyond the prompts are idle lanes when not fill_lanes)."""
    lanes = parity_lanes(b, batch_lanes, sp["permute_lanes"])
    if b == 1:
        return [(lanes, [i]) for i in range(n_prompts)]
    return [(lanes, bucket_rows(n_prompts, b, sp["fill_lanes"]))]


def _stats_tau(row) -> int:
    """tau of a one-round call from its spec_stats row (one-hot; -1: the lane ran no round)."""
    r = np.asarray(row, np.int64)
    if int(r.sum()) == 0:
        return -1
    if int(r.sum()) != 1:
        raise ValueError(f"one-round spec call with spec_stats {r.tolist()} (not one-hot)")
    return int(np.flatnonzero(r)[0])


def spec_pass(ctx: dict, prompts: list[list[int]], lanes: list[int], rows: list[int], K: int, n_new: int, *,
              n_rounds: int, sampling: list[dict] | None = None, probe=None) -> dict:
    """One spec pass on the executor's current programs: reset, prefill row i (prompt rows[i]) into lanes[i], then
    spec_decode[len(lanes)] at K with `n_rounds` rounds per call until every row finished (max_new = n_new) ->
    per row: tokens, tau per round (n_rounds 1), per-call spec_stats rows and counts; health of every call.
    `probe` (a spec_decode program built with probe_rounds = P, n_rounds = P): the WHOLE stream with it instead, P
    rounds per call, so every round of every call is recorded (review 2026-12-04: one call saw only the first P rounds
    of a 15-40 round stream) -> per row: tokens, the verify logits [P, R, V] (f32) of the FIRST call (first-diff
    diagnostics), `logits_rounds` = per round run, the sha256 (16 hex) of each verify row's f32 logits [R] (every
    round of the stream, bitwise), drafts [K] and tau per round run."""
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime import programs as pg
    ex, cfg = ctx["executor"], ctx["cfg"]
    b = len(lanes)
    gates._reset(ex)
    live = len(rows)
    toks, done, health = [], [], []
    for i in range(live):
        out = gates._prefill(ctx, prompts[rows[i]], lanes[i], n_new, None if sampling is None else sampling[i])
        toks.append([int(pg.read_replicated(out.token))])
        done.append(bool(pg.read_replicated(out.finished)))
        health.append(bool(pg.read_replicated(out.health)))
    res = {"tokens": toks, "tau": [[] for _ in range(live)], "hist": [[] for _ in range(live)],
           "counts": [[] for _ in range(live)]}
    if probe is not None:
        inp = pg.make_spec_decode_input(ctx["mesh"], cfg, lanes=lanes, n_rounds=int(n_rounds))
        res.update(logits=[None] * live, logits_rounds=[[] for _ in range(live)], drafts=[[] for _ in range(live)],
                   probe_tau=[[] for _ in range(live)])
        calls = 0
        while calls == 0 or not all(done):
            ex.state, out, pvl, pdr, ptau = probe(ex.weights, ex.state, inp)
            health.append(bool(pg.read_replicated(out.health)))
            lg = np.asarray(pg.read_gathered(pvl), np.float32)       # [P, b, R, V]
            dr, tt = pg.read_replicated(pdr), pg.read_replicated(ptau)
            tk, cnt = pg.read_replicated(out.tokens), pg.read_replicated(out.counts)
            fin = pg.read_replicated(out.finished)
            for i in range(live):
                if calls == 0:
                    res["logits"][i] = np.array(lg[:, i])
                if done[i]:
                    continue
                for j in range(tt.shape[0]):
                    if int(tt[j, i]) < 0:                             # round not run / lane not live
                        continue
                    res["probe_tau"][i].append(int(tt[j, i]))
                    res["drafts"][i].append([int(x) for x in dr[j, i]])
                    res["logits_rounds"][i].append([_logits_sha(lg[j, i, r]) for r in range(lg.shape[2])])
                ln = lanes[i]
                toks[i].extend(int(t) for t in tk[ln, : int(cnt[ln])])
                done[i] = bool(fin[ln])
            calls += 1
            if calls > n_new + 4:
                raise RuntimeError(f"probe pass K={K} b={b}: rows not finished after {calls} calls (max_new {n_new})")
        res["health"] = all(health)
        return res
    calls = 0
    while not all(done):
        out = ex.run({"op": "spec_decode", "k": int(K), "b": b, "n_rounds": int(n_rounds), "lanes": lanes,
                      "cancel": []})
        tk, cnt = pg.read_replicated(out.tokens), pg.read_replicated(out.counts)
        fin, st = pg.read_replicated(out.finished), pg.read_replicated(out.spec_stats)
        health.append(bool(pg.read_replicated(out.health)))
        for i in range(live):
            if done[i]:
                continue
            ln = lanes[i]
            toks[i].extend(int(t) for t in tk[ln, : int(cnt[ln])])
            res["counts"][i].append(int(cnt[ln]))
            res["hist"][i].append([int(x) for x in st[ln]])
            if n_rounds == 1:
                res["tau"][i].append(_stats_tau(st[ln]))
            done[i] = bool(fin[ln])
        calls += 1
        if calls > n_new + 4:
            raise RuntimeError(f"spec pass K={K} b={b}: rows not finished after {calls} calls (max_new {n_new})")
    res["health"] = all(health)
    return res


def _logit_diff(a, b) -> dict | None:
    """First bitwise difference of two f32 [P, R, V] verify-logit arrays (None: equal)."""
    x, y = np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32)
    if x.shape != y.shape:
        return {"shapes": [list(x.shape), list(y.shape)]}
    bad = np.flatnonzero(x.view(np.uint32).ravel() != y.view(np.uint32).ravel())
    if not bad.size:
        return None
    r, row, v = np.unravel_index(int(bad[0]), x.shape)
    return {"round": int(r), "verify_row": int(row), "vocab": int(v), "a": float(x[r, row, v]),
            "b": float(y[r, row, v]), "n_diff": int(bad.size)}


def _logits_sha(a) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a, np.float32).tobytes()).hexdigest()[:16]


def _rounds_diff(a: list, b: list) -> dict | None:
    """First difference of two per-round lists of per-verify-row logit hashes (None: equal)."""
    if a == b:
        return None
    n_diff = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            row = next((r for r, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            return {"round": j, "verify_row": row, "n_rounds_diff": n_diff, "n_rounds": [len(a), len(b)]}
    return {"round": min(len(a), len(b)), "verify_row": None, "n_rounds_diff": n_diff, "n_rounds": [len(a), len(b)]}


SPEC_FIELDS = ("tokens_rounds", "tau", "tokens_calls", "hist", "counts", "logits", "logits_rounds", "drafts",
               "probe_tau", "tokens_probe")


def spec_side(ctx: dict, case: dict, probe_progs, probe_only: bool = False) -> list[dict]:
    """Rounds, calls and probe passes of one (mode, K, bucket) case on the executor's current programs -> one dict
    per compared row (the fields of SPEC_FIELDS + health). probe_only (the control): the probe pass alone."""
    sp, prompts, K, b = case["sp"], case["prompts"], case["K"], case["b"]
    out = []
    for lanes, rows in _spec_lanes_rows(len(prompts), b, sp, ctx["cfg"].runtime.batch_lanes):
        smp = sample_rows(case["sample"] or [], len(rows))
        kw = dict(sampling=smp)
        r3 = spec_pass(ctx, prompts, lanes, rows, K, sp["spec_n_new"], n_rounds=sp["probe_rounds"],
                       probe=probe_progs.spec_program(int(K), int(b)), **kw)
        if probe_only:
            out += [{"lane": lanes[i], "prompt": p, "logits": r3["logits"][i],
                     "logits_rounds": r3["logits_rounds"][i], "health": r3["health"]} for i, p in enumerate(rows)]
            continue
        r1 = spec_pass(ctx, prompts, lanes, rows, K, sp["spec_n_new"], n_rounds=1, **kw)
        r2 = spec_pass(ctx, prompts, lanes, rows, K, sp["spec_n_new"], n_rounds=sp["spec_rounds_per_call"], **kw)
        for i, p in enumerate(rows):
            out.append({"lane": lanes[i], "prompt": p, "sampling": smp[i] if smp else None,
                        "tokens_rounds": r1["tokens"][i], "tau": r1["tau"][i], "tokens_calls": r2["tokens"][i],
                        "hist": r2["hist"][i], "counts": r2["counts"][i], "logits": r3["logits"][i],
                        "logits_rounds": r3["logits_rounds"][i], "drafts": r3["drafts"][i],
                        "probe_tau": r3["probe_tau"][i], "tokens_probe": r3["tokens"][i],
                        "health": bool(r1["health"] and r2["health"] and r3["health"])})
    return out


def spec_row_diff(a: dict, b: dict) -> dict:
    """Bitwise comparison of two spec_side rows: per field equal, the first token / round difference, logits diff."""
    eq, first = {}, {}
    for k in SPEC_FIELDS:
        if k in ("logits", "logits_rounds"):
            d = (_logit_diff if k == "logits" else _rounds_diff)(a[k], b[k])
            eq[k] = d is None
            if d is not None:
                first[k] = d
        else:
            eq[k] = a[k] == b[k]
            if not eq[k]:
                first[k] = _first_diff(a[k], b[k])
    return {"equal": all(eq.values()), "fields_equal": eq, "first_diff": first}


def plan_slots_path(cfg, K: int, b: int) -> dict:
    """Report only: which plan_slots the verify (b*(K+1) rows) takes under cfg (moe.use_slots_kernel)."""
    from ergo_tpu.model.moe import use_slots_kernel
    n = int(b) * (int(K) + 1) * int(cfg.model.num_experts_per_tok)
    return {"verify_routes": n, "max_routes": int(getattr(cfg.runtime, "plan_slots_kernel_max_routes", 128)),
            "kernel": bool(use_slots_kernel(cfg, n))}


def run_spec(ctx: dict, sp: dict, prompts: list[list[int]], vprogs: tuple, cprogs: tuple) -> dict:
    """Spec mode (module docstring): A-vs-A, production vs variant per (mode, K, bucket, row), spec control."""
    from ergo_tpu.runtime import programs as pg
    cfg = ctx["cfg"]
    (cfg_v, progs_v), (cfg_c, progs_c) = vprogs, cprogs
    P = int(sp["probe_rounds"])
    t0 = time.perf_counter()
    probe_p = pg.build_programs(cfg, ctx["mesh"], ctx.get("mask"), receipts=ctx.get("receipt"), probe_rounds=P)
    probe_v = pg.build_programs(cfg_v, ctx["mesh"], ctx.get("mask"), receipts=ctx.get("receipt"), probe_rounds=P)
    probe_c = pg.build_programs(cfg_c, ctx["mesh"], ctx.get("mask"), receipts=ctx.get("receipt"), probe_rounds=P)
    modes = [("greedy", None)]
    note = None
    if sp["sample"]:
        if sp["spec_sampling"]:
            modes.append(("sample", sp["sample"]))
        else:
            note = ("spec.sampling is false: sampled lanes never take spec_decode (they run the ordinary decode, "
                    "covered by the decode `sample` rows); no sampled spec rows")
    rows_out, aa, health = [], [], True
    ctl = None
    for mode, smp in modes:
        for ci, (K, b) in enumerate([(K, b) for K in sp["spec_ks"] for b in sp["spec_buckets"]]):
            case = {"sp": sp, "prompts": prompts, "K": int(K), "b": int(b), "sample": smp}
            prod = spec_side(ctx, case, probe_p)
            if ci == 0:             # A-vs-A on production, the first case of each mode
                again = spec_side(ctx, case, probe_p)
                ds = [spec_row_diff(x, y) for x, y in zip(prod, again)]
                aa.append({"mode": mode, "K": int(K), "b": int(b), "equal": all(d["equal"] for d in ds),
                           "first_diff": next((d["first_diff"] for d in ds if not d["equal"]), None)})
            with _running(ctx, cfg_v, progs_v) as vctx:
                var = spec_side(vctx, case, probe_v)
            if ctl is None and mode == "greedy":     # spec control: the probe pass of the first case
                with _running(ctx, cfg_c, progs_c) as cctx:
                    cr = spec_side(cctx, case, probe_c, probe_only=True)
                cd = [_logit_diff(x["logits"], y["logits"]) or _rounds_diff(x["logits_rounds"], y["logits_rounds"])
                      for x, y in zip(prod, cr)]
                ctl = {"K": int(K), "b": int(b), "logits_equal": all(d is None for d in cd),
                       "first_diff": next((d for d in cd if d is not None), None)}
            for x, y in zip(prod, var):
                d = spec_row_diff(x, y)
                health &= x["health"] and y["health"]
                rows_out.append({"mode": mode, "K": int(K), "bucket": int(b), "lane": x["lane"], "prompt": x["prompt"],
                                 "sampling": x["sampling"], **d, "n_tokens": len(x["tokens_calls"]),
                                 "n_rounds": len(x["tau"]), "probe_rounds_run": len(x["logits_rounds"]),
                                 "probe_tau_vs_rounds_equal": x["probe_tau"] == x["tau"],
                                 "rounds_vs_calls_equal": x["tokens_rounds"] == x["tokens_calls"],
                                 "probe_tokens_equal": x["tokens_probe"] == x["tokens_calls"],
                                 "logits_sha_production": _logits_sha(x["logits"]),
                                 "logits_sha_variant": _logits_sha(y["logits"]),
                                 "tokens_production": x["tokens_calls"], "tokens_variant": y["tokens_calls"],
                                 "tau_production": x["tau"], "tau_variant": y["tau"],
                                 "drafts_production": x["drafts"], "drafts_variant": y["drafts"]})
    n_exp = len(modes) * sum(len(r) for K in sp["spec_ks"] for b in sp["spec_buckets"]
                             for _, r in _spec_lanes_rows(len(prompts), b, sp, cfg.runtime.batch_lanes))
    return {"rows": rows_out, "aa": aa, "control": ctl, "health": health, "n_expected": n_exp,
            "modes": [m for m, _ in modes], "sample_note": note,
            "plan_slots": {f"K{K}/b{b}": {"production": plan_slots_path(cfg, K, b),
                                          "variant": plan_slots_path(cfg_v, K, b)}
                           for K in sp["spec_ks"] for b in sp["spec_buckets"]},
            "seconds": round(time.perf_counter() - t0, 1)}


def run_gate(ctx: dict) -> dict:
    from ergo_tpu.runtime import gates
    cfg = ctx["cfg"]
    spec = gates.gate_spec(ctx)
    sp = check_static(cfg.runtime, spec, cfg.spec if getattr(cfg.spec, "enabled", False) else None)
    prompts = _prompts(ctx, sp)
    db = _db()
    t0 = time.perf_counter()
    (cfg_v, progs_v), (cfg_c, progs_c) = db.variant_programs(ctx, [sp["variant"], sp["control_variant"]])
    build_s = time.perf_counter() - t0
    if sp["spec_only"]:
        return _finish_spec_only(ctx, sp, prompts, (cfg_v, progs_v), (cfg_c, progs_c), build_s)

    # A-vs-A (production determinism) and production references
    prod_scores = [gates.run_score(ctx, p) for p in prompts]
    aa = score_diff(prod_scores[0], gates.run_score(ctx, prompts[0]))
    t1 = time.perf_counter()
    with _running(ctx, cfg_v, progs_v) as vctx:
        var_scores = [gates.run_score(vctx, p) for p in prompts]
    with _running(ctx, cfg_c, progs_c) as cctx:
        ctl_score = gates.run_score(cctx, prompts[0])
    score_rows = []
    for p, a, b in zip(prompts, prod_scores, var_scores):
        d = score_diff(a, b)
        score_rows.append(dict(d, prompt_len=len(p), n_pos=int(len(a["argmax"]))))
    ctl = score_diff(prod_scores[0], ctl_score)

    decode_rows, sample_rows_out, health = [], [], True
    modes = [("greedy", None)] + ([("sample", sp["sample"])] if sp["sample"] else [])
    for mode, smp in modes:
        out = decode_rows if mode == "greedy" else sample_rows_out
        for b in sp["buckets"]:
            rows = bucket_rows(len(prompts), b, sp["fill_lanes"])
            params = sample_rows(smp or [], len(rows))
            tp, hp = _greedy(ctx, prompts, sp["n_new"], b, sp["permute_lanes"], sp["fill_lanes"], smp)
            with _running(ctx, cfg_v, progs_v) as vctx:
                tv, hv = _greedy(vctx, prompts, sp["n_new"], b, sp["permute_lanes"], sp["fill_lanes"], smp)
            health &= hp and hv
            for lane, (x, y) in enumerate(zip(tp, tv)):
                fd = _first_diff(x, y)
                out.append(dict({"bucket": b, "lane": lane, "prompt": rows[lane], "equal": fd is None,
                                 "first_diff": fd, "n_tokens": len(x), "tokens_production": x, "tokens_variant": y},
                                **({"sampling": params[lane]} if params else {})))
    sample_aa = None
    if sp["sample"]:            # sampling determinism: production sampled at the last bucket, twice
        b = sp["buckets"][-1]
        s_a, _ = _greedy(ctx, prompts, sp["n_new"], b, sp["permute_lanes"], sp["fill_lanes"], sp["sample"])
        s_b, _ = _greedy(ctx, prompts, sp["n_new"], b, sp["permute_lanes"], sp["fill_lanes"], sp["sample"])
        sample_aa = {"bucket": b, "equal": s_a == s_b,
                     "first_diff_row": next((i for i, (x, y) in enumerate(zip(s_a, s_b)) if x != y), None)}
    spec_res = run_spec(ctx, sp, prompts, (cfg_v, progs_v), (cfg_c, progs_c)) if sp["spec"] else None
    gates._reset(ctx["executor"])
    run_s = time.perf_counter() - t1

    reasons = spec_invalid(spec_res)
    if not aa["equal"]:
        reasons.append(f"production score not deterministic (A-vs-A differs at {aa.get('first_diff')}): a variant "
                       "difference would not be interpretable")
    if sample_aa is not None and not sample_aa["equal"]:
        reasons.append(f"production sampling not deterministic (sampled A-vs-A at b={sample_aa['bucket']} differs on "
                       f"row {sample_aa['first_diff_row']}): a sampled variant difference would not be interpretable")
    ok = (health and all(r["equal"] for r in score_rows) and all(r["equal"] for r in decode_rows)
          and all(r["equal"] for r in sample_rows_out))
    if spec_res is not None:
        ok = ok and spec_res["health"] and all(r["equal"] for r in spec_res["rows"])
    control = {"what": "score of prompt 0 under control_variant vs production (must differ)",
               "equal": ctl["equal"], "first_diff": ctl.get("first_diff"), "ok": ctl["equal"]}
    if spec_res is not None:
        sc = spec_res["control"] or {}
        control = {"what": "score of prompt 0 AND the spec probe pass (verify logits) of the first spec case under "
                           "control_variant vs production (each must differ; ok False only when both differ)",
                   "equal": ctl["equal"], "first_diff": ctl.get("first_diff"), "spec": sc,
                   "ok": bool(ctl["equal"] or sc.get("logits_equal", True))}
    res = {"variant": sp["variant"], "control_variant": sp["control_variant"], "n_new": sp["n_new"],
           "buckets": sp["buckets"], "permute_lanes": sp["permute_lanes"], "fill_lanes": sp["fill_lanes"],
           "sample_params": sp["sample"], "sample": sample_rows_out, "sample_aa": sample_aa,
           "lanes": {str(b): parity_lanes(b, cfg.runtime.batch_lanes, sp["permute_lanes"]) for b in sp["buckets"]},
           "prompt_lens": [len(p) for p in prompts],
           "health": health,
           "score": score_rows, "decode": decode_rows, "aa": aa, "ok": ok, "invalid_reasons": reasons,
           "n_compared": len(score_rows) + len(decode_rows) + len(sample_rows_out)
           + (len(spec_res["rows"]) if spec_res else 0),
           "n_expected": len(prompts) + len(modes) * sum(len(bucket_rows(len(prompts), b, sp["fill_lanes"]))
                                                         for b in sp["buckets"])
           + (spec_res["n_expected"] if spec_res else 0),
           "control": control,
           "timing_s": {"build_programs": round(build_s, 1), "run_incl_live_compiles": round(run_s, 1)}}
    if spec_res is not None:
        res.update(spec_summary(sp, spec_res))
    gates.gate_progress(ctx, "variant_parity", health=health, score_equal=[r["equal"] for r in score_rows],
                        decode_equal=[r["equal"] for r in decode_rows],
                        sample_equal=[r["equal"] for r in sample_rows_out], aa_equal=aa["equal"],
                        control_equal=ctl["equal"],
                        spec_equal=[r["equal"] for r in spec_res["rows"]] if spec_res else None)
    return gates.finish(ctx, "variant_parity", res)


def spec_invalid(spec_res: dict | None) -> list[str]:
    """INVALID reasons of the spec part: production spec passes not deterministic (A-vs-A)."""
    out = []
    for a in (spec_res or {}).get("aa") or []:
        if not a["equal"]:
            out.append(f"production spec_decode not deterministic (spec A-vs-A {a['mode']} K={a['K']} b={a['b']} "
                       f"differs: {a['first_diff']}): a spec variant difference would not be interpretable")
    return out


def spec_summary(sp: dict, spec_res: dict) -> dict:
    return {"spec": spec_res["rows"], "spec_aa": spec_res["aa"], "spec_modes": spec_res["modes"],
            "spec_sample_note": spec_res["sample_note"], "spec_plan_slots": spec_res["plan_slots"],
            "spec_params": {k: sp.get(k) for k in ("spec_ks", "spec_buckets", "spec_n_new", "probe_rounds",
                                                   "spec_rounds_per_call", "spec_sampling", "spec_only")},
            "spec_seconds": spec_res["seconds"],
            "spec_report": {"rounds_vs_calls_equal": all(r["rounds_vs_calls_equal"] for r in spec_res["rows"]),
                            "probe_tokens_equal": all(r["probe_tokens_equal"] for r in spec_res["rows"]),
                            "probe_tau_vs_rounds_equal": all(r["probe_tau_vs_rounds_equal"] for r in spec_res["rows"]),
                            "probe_rounds_run": sum(r["probe_rounds_run"] for r in spec_res["rows"])}}


def _finish_spec_only(ctx: dict, sp: dict, prompts: list[list[int]], vprogs: tuple, cprogs: tuple,
                      build_s: float) -> dict:
    """`spec_only`: the spec part alone (no score / plain decode), its own A-vs-A and control."""
    from ergo_tpu.runtime import gates
    t1 = time.perf_counter()
    spec_res = run_spec(ctx, sp, prompts, vprogs, cprogs)
    gates._reset(ctx["executor"])
    sc = spec_res["control"] or {}
    res = {"variant": sp["variant"], "control_variant": sp["control_variant"], "spec_only": True,
           "permute_lanes": sp["permute_lanes"], "fill_lanes": sp["fill_lanes"], "sample_params": sp["sample"],
           "prompt_lens": [len(p) for p in prompts], "health": spec_res["health"],
           "ok": bool(spec_res["health"] and all(r["equal"] for r in spec_res["rows"])),
           "invalid_reasons": spec_invalid(spec_res),
           "n_compared": len(spec_res["rows"]), "n_expected": spec_res["n_expected"],
           "control": {"what": "spec probe pass (verify logits) of the first spec case under control_variant vs "
                               "production (must differ)", "spec": sc, "ok": bool(sc.get("logits_equal", True))},
           "timing_s": {"build_programs": round(build_s, 1),
                        "run_incl_live_compiles": round(time.perf_counter() - t1, 1)}}
    res.update(spec_summary(sp, spec_res))
    gates.gate_progress(ctx, "variant_parity", health=spec_res["health"],
                        spec_equal=[r["equal"] for r in spec_res["rows"]],
                        spec_aa_equal=[a["equal"] for a in spec_res["aa"]], control=sc.get("logits_equal"))
    return gates.finish(ctx, "variant_parity", res)


def startup_programs(cfg, spec: dict) -> list[list]:
    """Production programs this step runs (AOT before READY when it is a gating step, DR#6 / DR#15): score chunks
    of every prompt (and its prefill chunks for greedy decode), decode[b] for every bucket. The variant / control
    programs are built and compiled inside the step."""
    from ergo_tpu.runtime import gates
    from ergo_tpu.runtime.engine import plan_prompt_chunks
    rt = cfg.runtime
    sp = resolve(spec, rt)
    lens = [len(p) for p in (spec.get("prompts") or spec.get("decode_prompts") or [])][: sp["n_prompts"]]
    if not lens:
        lens = gates._lengths_from_spec(spec, "decode_prompts", "decode_prompt_len", [64], rt.max_seq)
        lens = (lens[:1] + [lens[0] + 1])[: sp["n_prompts"]]
    keys: set[tuple] = {("decode", b) for b in sp["buckets"]}
    for n in lens:
        ch = {c for c, _ in plan_prompt_chunks(int(n), rt)}
        keys |= {("score", c) for c in ch} | {("prefill", c) for c in ch}
    return [list(k) for k in sorted(keys, key=lambda k: (k[0], k[1]))]


def main(argv: list[str] | None = None) -> int:
    print("variant_parity needs the loaded model: run it as a ladder step (`ergo launch --mode gate:ladder "
          "--gate-json @configs/ladder_mxfp8_epi.json`; see the module docstring for the gate keys)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
