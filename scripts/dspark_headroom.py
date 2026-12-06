"""DSpark acceptance headroom, offline on a host CPU (docs/analysis/dspark-headroom-2026-12-05.md).

Runs the REAL draft (fp32 NumPy math of ergo_tpu/spec/draft_ref.py, the VLLM variant that G-S0 checks) at every
anchor position of a sequence whose target taps are known, and records, per anchor p and draft depth k = 1..kmax:
  * the free-running greedy drafts d_k (what the engine proposes: Markov chain fed its own argmax);
  * the rank of the TARGET token t_k under the teacher-forced draft logits (Markov prev = the true token at p+k-1,
    U row k-1 of the block: U does not depend on the drafted tokens, only the Markov term does), 0 = draft argmax;
  * valid[p, k]: the true text at p+1..p+k-1 equals the target's greedy tokens, so the round is exactly what greedy
    spec decoding would see (the draft is then on the target path and teacher forcing == free running).
The target token t_k = target argmax of row p+k-1 (the oracle entry's `argmax`, row t predicts ids[t+1]).

Input: an oracle cache entry WITH taps (ergo_tpu/reference/cache.py Entry: ids, argmax, tap_h_out_L<i> for the
draft's target_layer_ids, i.e. the residual output of layers 1/16/31/46/61, SPEC-DECODE §2), the draft directory
(config.json + model.safetensors) and the target checkpoint (only tok_embeddings + output are read).

  run     python scripts/dspark_headroom.py run --entry E.npz --draft-dir D --target gs://.../Ergo-mxfp4 \
              --out ranks.npz [--kmax 7] [--batch 32] [--check 3] [--start 16]
  report  python scripts/dspark_headroom.py report --ranks ranks.npz [--tokenizer DIR] [--json out.json]
          per-depth acceptance (free-running chain and conditional on the target path), top-1/2/4 coverage, the
          empirical L of static trees (exact on valid samples) and tok/s at measured verify cost per row count.
  predict python scripts/dspark_headroom.py predict --reports rep1.json rep2.json [--tpu-by-position ...]
          the CPU rank structure applied to the TPU-measured chain: tok/s of trees at measured verify cost.

Host rules: nice 19, taskset to the upper cores, never on a host running a worker or the CPU oracle; the draft in
f32 is ~13 GB, the LM head f32 ~8.6 GB.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ergo_tpu.spec import draft_ref as DR  # noqa: E402

F32 = np.float32
RANK_CAP = 1 << 20

# measured verify / decode cost by rows at 2k (docs/analysis/single-chat-ceiling-2026-12-05.md "Measured"; ms)
VERIFY_MS = {1: 18.55, 2: 22.55, 5: 28.16, 6: 30.44, 8: 32.76, 16: 46.34}
ROUND_MS_K5 = 33.76            # measured ml2p round at K=5 (6 rows)
DRAFT_OVERHEAD_MS = ROUND_MS_K5 - VERIFY_MS[6]   # 3.32 ms: draft + accept + context, by difference (estimate)


def verify_ms(rows: int) -> float:
    """Measured points; between them the next tile up (rows 3-4 -> b5, 7 -> b8, 9-16 -> b16), as the K8 sweep showed
    (9 rows fall into the 16-row tile). Beyond 16: None."""
    for r in sorted(VERIFY_MS):
        if rows <= r:
            return VERIFY_MS[r]
    return float("nan")


# ------------------------------------------------------------------------------------------------ batched draft
def block_hidden_batched(p, cfg, embeds, positions, ctx_k, ctx_v, ctx_pos, anchor_pos):
    """draft_ref.block_hidden for B anchors at once. embeds [B, n, H], positions [B, n], ctx_k/v [L, T, Hkv, D] at
    ctx_pos [T]; anchor b sees context keys with position < anchor_pos[b] (and its own block, causal on causal
    layers). -> [B, n, H]."""
    B, n, H = embeds.shape
    D, hq, hkv, eps = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.rms_norm_eps
    rep = hq // hkv
    cos, sin = DR.rope_tables(cfg, int(max(positions.max(), ctx_pos.max(initial=0))) + 1)
    style = DR._rope_style(cfg, DR.VLLM)
    w = lambda name: DR._w(p, name)  # noqa: E731
    x = embeds.reshape(B * n, H).astype(F32)
    residual = None
    ctx_ok_base = ctx_pos[None, :] < anchor_pos[:, None]                       # [B, T]
    for i in range(cfg.num_hidden_layers):
        pre = f"layers.{i}."
        residual = x if residual is None else (x + residual).astype(F32)
        hs = DR.rms_norm(residual, w(pre + "input_layernorm.weight"), eps)
        a = pre + "self_attn."
        q = (hs @ w(a + "q_proj.weight").T).reshape(B, n, hq, D)
        k = (hs @ w(a + "k_proj.weight").T).reshape(B, n, hkv, D)
        v = (hs @ w(a + "v_proj.weight").T).reshape(B, n, hkv, D)
        q = DR.rope(DR.rms_norm(q, w(a + "q_norm.weight"), eps), positions, cos, sin, style)
        k = DR.rope(DR.rms_norm(k, w(a + "k_norm.weight"), eps), positions, cos, sin, style)
        qg = q.reshape(B, n, hkv, rep, D)
        s_c = np.einsum("bngrd,mgd->bgrnm", qg, ctx_k[i], optimize=True).astype(F32)   # [B, g, r, n, T]
        s_b = np.einsum("bngrd,bmgd->bgrnm", qg, k, optimize=True).astype(F32)          # [B, g, r, n, n]
        ok_c = np.broadcast_to(ctx_ok_base[:, None, :], (B, n, ctx_pos.shape[0])).copy()
        ok_b = np.ones((B, n, n), bool)
        if DR._variant_causal(cfg, DR.VLLM, i):
            ok_b &= np.tril(np.ones((n, n), bool))[None]
        win = cfg.layer_window(i)
        if win is not None:
            ok_c &= (positions[:, :, None] - ctx_pos[None, None, :]) < win
            ok_b &= (positions[:, :, None] - positions[:, None, :]) < win
        s = np.concatenate([s_c, s_b], axis=-1) * F32(D ** -0.5)
        ok = np.concatenate([ok_c, ok_b], axis=-1)[:, None, None]                     # [B, 1, 1, n, T+n]
        s = np.where(ok, s, -np.inf)
        s = s - s.max(axis=-1, keepdims=True)
        e = np.exp(s).astype(F32)
        att = (e / e.sum(axis=-1, keepdims=True)).astype(F32)
        T = ctx_pos.shape[0]
        o = (np.einsum("bgrnm,mgd->bngrd", att[..., :T], ctx_v[i], optimize=True)
             + np.einsum("bgrnm,bmgd->bngrd", att[..., T:], v, optimize=True)).astype(F32)
        o = o.reshape(B * n, hq * D) @ w(a + "o_proj.weight").T
        residual = (o + residual).astype(F32)
        hs = DR.rms_norm(residual, w(pre + "post_attention_layernorm.weight"), eps)
        m = pre + "mlp."
        x = ((DR.silu(hs @ w(m + "gate_proj.weight").T) * (hs @ w(m + "up_proj.weight").T))
             @ w(m + "down_proj.weight").T).astype(F32)
    return DR.rms_norm(x + residual, w("norm.weight"), eps).reshape(B, n, H)


def ranks_of(logits: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """0-based rank of tgt[i] in logits[i] (ties: lower index first, as argmax)."""
    lt = np.take_along_axis(logits, tgt[:, None], 1)
    gt = (logits > lt).sum(1)
    idx = np.arange(logits.shape[1])[None, :]
    eq_before = ((logits == lt) & (idx < tgt[:, None])).sum(1)
    return (gt + eq_before).astype(np.int64)


def log_softmax_at(logits: np.ndarray, cols: np.ndarray) -> np.ndarray:
    m = logits.max(1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(logits - m).sum(1))).astype(F32)
    return (np.take_along_axis(logits, cols[:, None], 1)[:, 0] - lse).astype(F32)


# ------------------------------------------------------------------------------------------------ run
def load_inputs(a):
    from ergo_tpu.reference.cache import Entry
    from ergo_tpu.loader.source import IndexedTensorSource, open_byte_source
    t0 = time.time()
    cfg, p = DR.load_draft(a.draft_dir)
    print(f"draft loaded {time.time() - t0:.0f}s, taps {cfg.target_layer_ids}", flush=True)
    ent = Entry(a.entry)
    ids = np.asarray(ent["ids"], np.int64)
    amax = np.asarray(ent["argmax"], np.int64)
    taps = np.concatenate([ent[f"tap_h_out_L{int(L)}"].astype(np.float32) for L in cfg.target_layer_ids], axis=-1)
    taps = taps.astype(DR.BF16).astype(F32)                      # the engine taps bf16(h) (SPEC-DECODE §2)
    print(f"entry: T={ids.shape[0]} taps {taps.shape} meta keys {sorted(ent.meta)[:8]}", flush=True)
    bs = open_byte_source(a.target)
    ts = IndexedTensorSource(bs)
    t0 = time.time()
    emb = ts.get("tok_embeddings.weight")
    head = ts.get("output.weight")
    print(f"target embed {emb.shape} {emb.dtype}, head {head.shape} {head.dtype} read {time.time() - t0:.0f}s",
          flush=True)
    return cfg, p, ids, amax, taps, emb, head, ent.meta


def cmd_run(a) -> int:
    cfg, p, ids, amax, taps, emb, head, meta = load_inputs(a)
    T, K = ids.shape[0], a.kmax
    n = max(K + 1, 2) if a.n_query is None else a.n_query
    if n < K or n > cfg.block_size:
        raise SystemExit(f"n_query {n} must be in [kmax, block_size]")
    head32 = np.asarray(head, F32)
    del head
    t0 = time.time()
    pos_all = np.arange(T)
    ctx_k, ctx_v = DR.context_from_taps(p, cfg, taps, pos_all)
    print(f"context K/V {ctx_k.shape} {time.time() - t0:.0f}s", flush=True)
    anchors = np.arange(a.start, T - 1)
    w1, w2 = DR._w(p, "markov_head.markov_w1.weight"), DR._w(p, "markov_head.markov_w2.weight")
    mask_row = DR.embed_rows(emb, np.array([cfg.mask_token_id]))[0]
    drafts = np.full((T, K), -1, np.int64)
    rank_t = np.full((T, K), -1, np.int64)
    lp_t = np.full((T, K), np.nan, F32)       # draft logprob of the target token (teacher-forced)
    lp_top = np.full((T, K), np.nan, F32)     # draft top-1 logprob (teacher-forced)
    for b0 in range(0, anchors.shape[0], a.batch):
        t1 = time.time()
        an = anchors[b0:b0 + a.batch]
        B = an.shape[0]
        emb_rows = np.broadcast_to(mask_row, (B, n, mask_row.shape[0])).copy()
        emb_rows[:, 0] = DR.embed_rows(emb, ids[an])
        positions = an[:, None] + np.arange(n)[None, :]
        h = block_hidden_batched(p, cfg, emb_rows, positions, ctx_k, ctx_v, pos_all, an)
        U = (h[:, :K].reshape(B * K, -1) @ head32.T).astype(F32).reshape(B, K, -1)
        # free-running greedy chain (engine drafts)
        prev = ids[an].copy()
        for k in range(K):
            lg = U[:, k] + (w1[prev] @ w2.T)
            d = lg.argmax(1)
            drafts[an, k] = d
            prev = d
        # teacher-forced: prev = true token at p+k-1 (anchor for k=1), target = target argmax of row p+k-1
        for k in range(K):
            rows = an + k                                    # row index whose argmax is the target at p+k+1-1
            ok = rows < T
            r = np.where(ok, rows, 0)
            prev = ids[r]
            lg = U[:, k] + (w1[prev] @ w2.T)
            tgt = amax[r]
            rk = ranks_of(lg, tgt)
            rank_t[an[ok], k] = rk[ok]
            lp_t[an[ok], k] = log_softmax_at(lg, tgt)[ok]
            lp_top[an[ok], k] = log_softmax_at(lg, lg.argmax(1))[ok]
        if a.check and b0 == 0:
            for j in range(min(a.check, B)):
                ref = DR.draft_round(p, cfg, embed_table=emb, lm_head=head32, anchor=int(ids[an[j]]),
                                     pos=int(an[j]), k=K, ctx_k=ctx_k[:, :an[j]], ctx_v=ctx_v[:, :an[j]],
                                     ctx_pos=pos_all[:an[j]], var=DR.Variant(n_query=n))
                rel = float(np.linalg.norm(ref["hidden"][:K] - h[j, :K]) / np.linalg.norm(ref["hidden"][:K]))
                print(f"check anchor {an[j]}: hidden rel {rel:.2e} drafts ref {ref['drafts'].tolist()} "
                      f"batched {drafts[an[j]].tolist()}", flush=True)
                if rel > 1e-3 or ref["drafts"].tolist() != drafts[an[j]].tolist():
                    print("CHECK FAILED: batched draft != draft_ref", flush=True)
                    return 1
        print(f"anchors {b0 + B}/{anchors.shape[0]} {time.time() - t1:.1f}s", flush=True)
    np.savez(a.out, ids=ids, argmax=amax, drafts=drafts, rank_t=rank_t, lp_t=lp_t, lp_top=lp_top,
             start=np.int64(a.start), kmax=np.int64(K), meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
    print(f"wrote {a.out}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ report
def tree_L(paths: np.ndarray, valid_len: np.ndarray, tree: set) -> tuple[float, int]:
    """Accepted drafts per round of a static tree (prefix-closed set of rank tuples), Kaplan-Meier over depth:
    a sample's rank path is known only to depth valid_len (censored after); S_k = prod_j P(path[:j+1] in tree |
    path[:j] in tree, depth j+1 known); accepted = sum_k S_k. No independence assumption across depths."""
    D = max(len(t) for t in tree)
    S, tot = 1.0, 0.0
    alive = np.ones(len(paths), bool)
    for k in range(D):
        known = alive & (valid_len > k)
        if not known.any():
            break
        inside = np.array([tuple(int(x) for x in p_[:k + 1]) in tree for p_ in paths]) & known
        S *= inside.sum() / known.sum()
        tot += S
        alive = inside
    return tot, int(len(paths))


def chain_tree(K: int) -> set:
    return {tuple([0] * k) for k in range(1, K + 1)}


def greedy_tree(prob_rank: np.ndarray, budget: int, max_rank: int = 4) -> set:
    """Best static tree with `budget` nodes under per-depth independent rank probabilities prob_rank[k, r]
    (node value = product of its path's rank probabilities; greedy = optimal for this monotone model)."""
    K = prob_rank.shape[0]
    tree, frontier = set(), {(r,): prob_rank[0, r] for r in range(max_rank)}
    while len(tree) < budget and frontier:
        node = max(frontier, key=frontier.get)
        val = frontier.pop(node)
        tree.add(node)
        if len(node) < K:
            for r in range(max_rank):
                frontier[node + (r,)] = val * prob_rank[len(node), r]
    return tree


def cmd_report(a) -> int:
    z = np.load(a.ranks)
    ids, amax, drafts, rank_t = z["ids"], z["argmax"], z["drafts"], z["rank_t"]
    lp_top = z["lp_top"]
    T, K, s0 = ids.shape[0], int(z["kmax"]), int(z["start"])
    agree_next = ids[1:] == amax[:-1]                    # agree_next[t]: true token t+1 == target argmax of row t
    an = np.arange(s0, T - K - 1)
    if a.anchor_on_target:                               # decode-faithful: the anchor itself is the target's token
        an = an[agree_next[an - 1]]
    # valid depth: rounds at p are exactly greedy-spec rounds up to depth v = 1 + #consecutive agreements
    vlen = np.zeros(T, np.int64)
    for p_ in an:
        v = 1
        while v < K and agree_next[p_ + v - 1]:
            v += 1
        vlen[p_] = v
    tgt = np.stack([amax[an + k] for k in range(K)], 1)                       # t_k at p+k+1-1 row
    dr = drafts[an]
    rk = rank_t[an]
    vl = vlen[an]
    out = {"T": int(T), "kmax": K, "n_anchors": int(an.shape[0]), "anchor_on_target": int(a.anchor_on_target),
           "target_agrees_with_text": round(float(agree_next[s0:].mean()), 4)}
    # free-running chain: accept while d_k == t_k and depth valid
    acc_pos, cond = [], []
    for k in range(K):
        on = (vl > k) & np.all(dr[:, :k] == tgt[:, :k], axis=1)              # reached depth k on the target path
        hit = on & (dr[:, k] == tgt[:, k])
        cond.append({"k": k + 1, "n": int(on.sum()), "accept": round(float(hit.sum() / max(on.sum(), 1)), 4),
                     "top2": round(float(((rk[:, k] < 2) & on).sum() / max(on.sum(), 1)), 4),
                     "top4": round(float(((rk[:, k] < 4) & on).sum() / max(on.sum(), 1)), 4),
                     "top8": round(float(((rk[:, k] < 8) & on).sum() / max(on.sum(), 1)), 4)})
    out["conditional_by_depth"] = cond
    a_k = np.array([c["accept"] for c in cond])
    out["chain_by_position_from_conditional"] = [round(float(np.prod(a_k[:k + 1])), 4) for k in range(K)]
    # per-depth rank distribution on the target path (teacher-forced; independent of the drafts' own choices)
    pr = np.zeros((K, 8))
    for k in range(K):
        on = (vl > k) & np.all(rk[:, :k] == 0, axis=1)                       # top-1 path so far (chain context)
        on_any = vl > k                                                        # any path (tree context)
        for r in range(8):
            pr[k, r] = ((rk[:, k] == r) & on_any).sum() / max(on_any.sum(), 1)
    out["rank_prob_by_depth_any_path"] = np.round(pr, 4).tolist()
    # static trees: empirical (exact on decided samples) and modelled (independent ranks)
    trees = {}
    k5 = min(5, K)
    caterpillar = chain_tree(k5) | {tuple([0] * k + [1]) for k in range(k5)}     # chain + rank-2 sibling per depth
    for name, tr in [("chain_K5", chain_tree(k5)), (f"chain_K{K}", chain_tree(K)),
                     ("caterpillar_K5", caterpillar)]:
        L_emp, used = tree_L(rk, vl, tr)
        trees[name] = {"nodes": len(tr), "rows": len(tr) + 1, "accepted_emp": round(L_emp, 4), "used": used}
    for budget in (5, 7, 10, 15):
        tr = greedy_tree(pr[:K], budget)
        L_emp, used = tree_L(rk, vl, tr)
        L_mod = sum(float(np.prod([pr[j, r] for j, r in enumerate(nd)])) for nd in tr)
        trees[f"greedy_{budget}"] = {"nodes": budget, "rows": budget + 1, "accepted_emp": round(L_emp, 4),
                                     "accepted_model": round(L_mod, 4), "used": used,
                                     "tree": sorted(tr, key=lambda t: (len(t), t))}
    for t in trees.values():
        rows = t["rows"]
        L = 1 + t["accepted_emp"]
        rnd = DRAFT_OVERHEAD_MS + verify_ms(rows)
        t.update(L_emp=round(L, 4), round_ms_est=round(rnd, 2), tok_s_est=round(1000 * L / rnd, 1))
    out["trees"] = trees
    # collapse by token class (target token at depth 1 and the anchor), position-1 acceptance
    acc1 = dr[:, 0] == tgt[:, 0]
    out["pos1_accept"] = round(float(acc1.mean()), 4)
    out["pos1_top2"] = round(float((rk[:, 0] < 2).mean()), 4)
    out["pos1_draft_conf_vs_accept"] = {}
    conf = np.exp(lp_top[an, 0])
    for lo, hi in [(0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        out["pos1_draft_conf_vs_accept"][f"{lo}-{hi}"] = {"n": int(m.sum()),
                                                         "accept": round(float(acc1[m].mean()), 4) if m.any() else None}
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(Path(a.tokenizer) / "tokenizer.json"))
        classes = {}

        def cls(t: int) -> str:
            s = tok.decode([int(t)], skip_special_tokens=False)
            if s.strip() == "" and "\n" in s:
                return "newline"
            if s.strip() == "":
                return "space"
            if s.startswith("<") and s.endswith(">"):
                return "special/tag"
            st = s.strip()
            if any(ch.isdigit() for ch in st):
                return "number"
            if all(not ch.isalnum() for ch in st):
                return "punct"
            return "word-start" if s[:1] == " " else "word-piece"
        for name, col in [("by_target_class", tgt[:, 0]), ("by_anchor_class", ids[an])]:
            d = {}
            for c in sorted({cls(t) for t in set(col.tolist())}):
                m = np.array([cls(t) == c for t in col.tolist()])
                d[c] = {"n": int(m.sum()), "accept1": round(float(acc1[m].mean()), 4),
                        "top2": round(float((rk[m, 0] < 2).mean()), 4)}
            classes[name] = d
        # region of the anchor's line: code (inside a ``` fence, or an indented / def / class / import line) vs prose
        region = np.empty(T, object)
        in_fence, line = False, ""
        for t in range(T):
            piece = tok.decode([int(ids[t])], skip_special_tokens=False)
            for ch in piece:
                if ch == "\n":
                    if line.strip().startswith("```"):
                        in_fence = not in_fence
                    line = ""
                else:
                    line += ch
            st = line.lstrip()
            code = in_fence or line.startswith("    ") or st.startswith(("def ", "class ", "import ", "from ", "@",
                                                                          "return ", "if ", "for "))
            region[t] = "code" if code else "prose"
        reg = region[an]
        d = {}
        for c in ("prose", "code"):
            m = reg == c
            if not m.any():
                continue
            row = {"n": int(m.sum()), "accept1": round(float(acc1[m].mean()), 4),
                   "top2_1": round(float((rk[m, 0] < 2).mean()), 4)}
            for k in range(1, K):
                on = m & (vl > k) & np.all(rk[:, :k] == 0, axis=1)
                row[f"cond_accept{k + 1}"] = round(float((rk[on, k] == 0).mean()), 4) if on.any() else None
                row[f"n{k + 1}"] = int(on.sum())
            d[c] = row
        classes["by_region"] = d
        out["pos1_classes"] = classes
    s = json.dumps(out, indent=1, default=str)
    print(s if len(s) < 6000 else s[:6000] + "\n...")
    if a.json:
        Path(a.json).write_text(s, encoding="utf-8")
    return 0


def cmd_predict(a) -> int:
    """Transfer the CPU-measured rank structure to the TPU-measured chain: per depth k the TPU conditional
    acceptance a_k (from by_position) is kept and the CPU share of the rejected mass that sits at draft rank 2
    (cap2_k = (top2 - top1) / (1 - top1), pooled over the reports) and at ranks 3-4 (cap4_k - cap2_k) is applied:
    P(rank 1) = a_k, P(rank 2) = cap2_k (1 - a_k), P(rank 3) = P(rank 4) = (cap4_k - cap2_k)(1 - a_k) / 2.
    Trees: greedy best static tree per node budget (independent depths, an estimate); tok/s = L / (draft overhead
    + measured verify ms of the row count). Also the no-cost bound: the K=5 chain with acceptance = top-2 coverage."""
    reps = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.reports]
    bp = [float(x) for x in a.tpu_by_position.split(",")]
    K = len(bp)
    a_k = [bp[0]] + [bp[k] / bp[k - 1] for k in range(1, K)]
    cap2, cap4 = [], []
    for k in range(K):
        n = sum(r["conditional_by_depth"][k]["n"] for r in reps)
        t1 = sum(r["conditional_by_depth"][k]["n"] * r["conditional_by_depth"][k]["accept"] for r in reps) / n
        t2 = sum(r["conditional_by_depth"][k]["n"] * r["conditional_by_depth"][k]["top2"] for r in reps) / n
        t4 = sum(r["conditional_by_depth"][k]["n"] * r["conditional_by_depth"][k]["top4"] for r in reps) / n
        cap2.append((t2 - t1) / (1 - t1))
        cap4.append((t4 - t1) / (1 - t1))
    pr = np.zeros((K, 4))
    for k in range(K):
        pr[k] = [a_k[k], cap2[k] * (1 - a_k[k])] + [(cap4[k] - cap2[k]) * (1 - a_k[k]) / 2] * 2
    c2 = pr[:, 0] + pr[:, 1]
    out = {"tpu_conditional": [round(x, 4) for x in a_k], "cpu_cap2": [round(x, 4) for x in cap2],
           "cpu_cap4": [round(x, 4) for x in cap4], "top2_coverage_tpu_est": [round(float(x), 4) for x in c2],
           "draft_overhead_ms": round(DRAFT_OVERHEAD_MS, 2)}
    L_chain = 1 + float(np.cumprod(pr[:, 0]).sum())
    L_c2 = 1 + float(np.cumprod(c2).sum())
    rows = []
    rows.append({"design": "chain K5 (today, measured L)", "rows": 6, "L": round(L_chain, 4),
                 "round_ms": ROUND_MS_K5, "tok_s": round(1000 * L_chain / ROUND_MS_K5, 1)})
    rows.append({"design": "chain K5 with acceptance = top-2 coverage (bound, no extra rows)", "rows": 6,
                 "L": round(L_c2, 4), "round_ms": ROUND_MS_K5, "tok_s": round(1000 * L_c2 / ROUND_MS_K5, 1)})
    nfull = sum(2 ** k for k in range(1, K + 1))
    rows.append({"design": f"full width-2 tree depth {K} (acceptance = top-2 coverage at every depth)",
                 "rows": nfull + 1, "L": round(L_c2, 4), "round_ms": None,
                 "tok_s": f"needs a {nfull + 1}-row verify (unmeasured; > 46.34 ms at 16 rows) -> < "
                          f"{1000 * L_c2 / (DRAFT_OVERHEAD_MS + VERIFY_MS[16]):.1f}"})
    cat = chain_tree(K) | {tuple([0] * k + [1]) for k in range(K)}
    for name, tr in [("caterpillar K5 (chain + rank-2 sibling per depth)", cat)] + \
            [(f"best static tree, {b} nodes", greedy_tree(pr, b, 4)) for b in (5, 6, 7, 10, 15)]:
        L = 1 + sum(float(np.prod([pr[j, r] for j, r in enumerate(nd)])) for nd in tr)
        rnd = DRAFT_OVERHEAD_MS + verify_ms(len(tr) + 1)
        rows.append({"design": name, "rows": len(tr) + 1, "L": round(L, 4), "round_ms": round(rnd, 2),
                     "tok_s": round(1000 * L / rnd, 1), "tree": sorted(tr, key=lambda t: (len(t), t))})
    out["designs"] = rows
    s = json.dumps(out, indent=1)
    print(s)
    if a.json:
        Path(a.json).write_text(s, encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--entry", required=True)
    r.add_argument("--draft-dir", required=True)
    r.add_argument("--target", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--kmax", type=int, default=7)
    r.add_argument("--n-query", type=int, default=None)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--start", type=int, default=16)
    r.add_argument("--check", type=int, default=3)
    q = sub.add_parser("report")
    q.add_argument("--ranks", required=True)
    q.add_argument("--tokenizer", default=None)
    q.add_argument("--json", default=None)
    q.add_argument("--anchor-on-target", type=int, default=1)
    pp = sub.add_parser("predict")
    pp.add_argument("--reports", nargs="+", required=True)
    pp.add_argument("--tpu-by-position", default="0.7595,0.5568,0.4356,0.3523,0.2803")   # ml2p 2k/b1 K5 [M]
    pp.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "report": cmd_report, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
