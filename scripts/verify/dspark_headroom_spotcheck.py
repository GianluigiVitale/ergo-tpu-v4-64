"""Independent spot check of dspark_headroom ranks npz: uses draft_ref.draft_round (not the batched path),
context from taps[:p] only with taps >= p replaced by noise (leakage test), teacher forcing with the TARGET token
(amax) as Markov prev (not the text token)."""
import json, sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from ergo_tpu.spec import draft_ref as DR
from ergo_tpu.reference.cache import Entry
from ergo_tpu.loader.source import IndexedTensorSource, open_byte_source

draft_dir, target, pairs = sys.argv[2], sys.argv[3], sys.argv[4:]
F32 = np.float32
cfg, p = DR.load_draft(draft_dir)
ts = IndexedTensorSource(open_byte_source(target))
emb = ts.get("tok_embeddings.weight")
head = np.asarray(ts.get("output.weight"), F32)
w1, w2 = DR._w(p, "markov_head.markov_w1.weight"), DR._w(p, "markov_head.markov_w2.weight")
rng = np.random.default_rng(0)
out = {}
for pr in pairs:
    entry, ranks = pr.split(":")
    z = np.load(ranks)
    ent = Entry(entry)
    ids = np.asarray(ent["ids"], np.int64); amax = np.asarray(ent["argmax"], np.int64)
    assert (ids == z["ids"]).all() and (amax == z["argmax"]).all()
    taps = np.concatenate([ent[f"tap_h_out_L{int(L)}"].astype(F32) for L in cfg.target_layer_ids], -1)
    taps = taps.astype(DR.BF16).astype(F32)
    T, K = ids.shape[0], int(z["kmax"])
    agree = ids[1:] == amax[:-1]
    cand = [q for q in range(17, T - K - 1) if agree[q - 1]]
    vlen = {q: 1 + next((j for j in range(K - 1) if not agree[q + j]), K - 1) for q in cand}
    deep = [q for q in cand if vlen[q] >= 4]
    sample = sorted(set(rng.choice(deep, 8, replace=False).tolist() + rng.choice(cand, 6, replace=False).tolist()))
    res = []
    for q in sample:
        t0 = time.time()
        tp = taps.copy()
        tp[q:] = rng.standard_normal(tp[q:].shape).astype(F32) * 50   # future taps = garbage
        ck, cv = DR.context_from_taps(p, cfg, tp[:q], np.arange(q))
        rd = DR.draft_round(p, cfg, embed_table=emb, lm_head=head, anchor=int(ids[q]), pos=q, k=K,
                            ctx_k=ck, ctx_v=cv, ctx_pos=np.arange(q))
        drafts_ok = rd["drafts"].tolist() == z["drafts"][q].tolist()
        rows = []
        for k in range(vlen[q]):
            prev = int(ids[q]) if k == 0 else int(amax[q + k - 1])        # target token at depth k (on valid)
            lg = rd["U"][k] + w2 @ w1[prev]
            t = int(amax[q + k])
            rk = int((lg > lg[t]).sum() + ((lg == lg[t]) & (np.arange(lg.size) < t)).sum())
            on_path = all(rd["drafts"][j] == amax[q + j] for j in range(k))
            rk_free = int((rd["logits"][k] > rd["logits"][k][t]).sum()) if on_path else None
            rows.append({"k": k + 1, "rank_tf": rk, "stored": int(z["rank_t"][q, k]), "rank_free": rk_free})
        ok = drafts_ok and all(r["rank_tf"] == r["stored"] and (r["rank_free"] is None or r["rank_free"] == r["rank_tf"])
                               for r in rows)
        res.append({"anchor": q, "vlen": vlen[q], "drafts_ok": drafts_ok, "ok": ok, "rows": rows})
        print(f"{ranks} anchor {q} vlen {vlen[q]} drafts_ok {drafts_ok} ok {ok} "
              f"ranks {[(r['rank_tf'], r['stored']) for r in rows]} {time.time() - t0:.1f}s", flush=True)
    out[ranks] = res
print("ALL_OK", all(r["ok"] for v in out.values() for r in v))
json.dump(out, open("spotcheck.json", "w"), indent=1)
