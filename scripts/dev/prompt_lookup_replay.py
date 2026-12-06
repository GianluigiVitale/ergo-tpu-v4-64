"""Offline prompt-lookup (n-gram) drafting replay on existing TARGET greedy outputs, plus an n-gram/DSpark hybrid.

No model is run. Each sequence is (prompt ids, target greedy ids). Under greedy decoding the target's output does not
depend on the drafter, so any drafter is replayed exactly: a draft token is accepted iff it equals the next target
token, a round commits accepted + 1 tokens (the verify's own next token).

Policies (one decode lane, one round = one target forward):
  plain       1 row, 1 token.
  ngram       draft = the K tokens that followed the most recent EARLIER occurrence of the longest suffix (length in
              [nmin, nmax]) of prompt + generated-so-far; the draft stops at the end of the known context. No match:
              a plain step (1 row). Rows = len(draft) + 1. Draft cost 0 ms (host side) [assumption].
  dspark      stochastic model of the measured DSpark K=5 acceptance: P(A >= i) = DSPARK_CUM[i-1] (A = accepted
              drafts), independent of context and of earlier rounds [assumption]; round cost DSPARK_ROUND_MS.
  hybrid      ngram (nmax = 4) when the longest suffix match has length >= m, else a dspark round. DSpark is assumed to
              keep its measured acceptance when it resumes after n-gram rounds and its catch-up on the n-gram-committed
              tokens is assumed to fit in its measured round cost [assumption].
  hybrid_oracle  hindsight upper bound for any match gate: ngram (nmax = 4, any match) only in rounds where its
              committed tokens per bucket-ms beat DSpark's mean rate (3.385 / 33.76 ms), else a dspark round.

Cost models for a verify of r rows (measured ms per rows: VERIFY_MS):
  bucket   r rounded up to the next measured row count (only measured numbers are used).
  interp   linear interpolation between measured row counts [estimate for unmeasured r].

Categories: mode = thinking (prompt ends with <ctrl1>, i.e. the reply starts in the thinking channel) / answer
(prompt ends with <ctrl1><ctrl2>, thinking closed) / raw (plain completion, no chat template); prompt short (< 256
tokens) / long; style code-like / prose (heuristic on the decoded reply: >= 4 backticks or symbol density >= 3%).

usage: python prompt_lookup_replay.py --todo pl_corpus_todo.json [--div l5-div-gate.json ...] --tokenizer DIR
           [--out result.json] [--seeds 400]
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import random
from collections import defaultdict

VERIFY_MS = {1: 18.55, 2: 22.55, 5: 28.16, 6: 30.44, 8: 32.76, 16: 46.34}   # [M] verify ms per rows (b1 = plain)
PLAIN_MS = 18.55                                                              # [M] plain decode step
DSPARK_K = 5
DSPARK_CUM = [0.760, 0.557, 0.436, 0.352, 0.280]                              # [M] P(A >= i), 2k ctx
DSPARK_ROUND_MS = 33.76                                                       # [M] draft + 6-row verify
CTRL1, CTRL2 = 8, 9                                                           # <ctrl1>, <ctrl2> token ids
SHORT_PROMPT = 256
NS = (1, 2, 3, 4)
KS = tuple(range(3, 11))
MS = (1, 2, 3, 4)


def verify_ms(rows: int, model: str) -> float:
    pts = sorted(VERIFY_MS)
    if rows in VERIFY_MS:
        return VERIFY_MS[rows]
    if model == "bucket":
        for r in pts:
            if r >= rows:
                return VERIFY_MS[r]
        raise ValueError(f"no measured verify for {rows} rows")
    lo = max(r for r in pts if r < rows)
    hi = min(r for r in pts if r > rows)
    return VERIFY_MS[lo] + (VERIFY_MS[hi] - VERIFY_MS[lo]) * (rows - lo) / (hi - lo)


class Seq:
    """One (prompt, gen) pair with an n-gram end-position index over prompt + gen."""

    def __init__(self, prompt, gen, src, nmax=4):
        self.p, self.g, self.src = len(prompt), len(gen), src
        self.s = list(prompt) + list(gen)
        self.idx = {}
        for n in range(1, nmax + 1):
            d = defaultdict(list)
            for e in range(n, len(self.s) + 1):           # occurrence s[e-n:e], ends in increasing order
                d[tuple(self.s[e - n:e])].append(e)
            self.idx[n] = d
        self._memo = {}

    def match(self, cur: int, nmin: int, nmax: int):
        """(length, end) of the longest suffix of s[:cur] (length in [nmin, nmax]) with an earlier occurrence ending
        before cur; end = position after that occurrence (most recent one). None if no match."""
        for n in range(min(nmax, cur), nmin - 1, -1):
            ends = self.idx[n].get(tuple(self.s[cur - n:cur]))
            if not ends:
                continue
            i = bisect.bisect_left(ends, cur) - 1            # largest end < cur (end == cur is the suffix itself)
            if i >= 0:
                return n, ends[i]
        return None

    def ngram_round(self, t: int, k: int, nmin: int, nmax: int):
        """At t generated tokens: (draft_len, accepted, match_len) or None if no match. Deterministic: memoized."""
        key = (t, k, nmin, nmax)
        if key not in self._memo:
            self._memo[key] = self._ngram_round(t, k, nmin, nmax)
        return self._memo[key]

    def _ngram_round(self, t: int, k: int, nmin: int, nmax: int):
        cur = self.p + t
        m = self.match(cur, nmin, nmax)
        if m is None:
            return None
        n, e = m
        draft = self.s[e:min(e + k, cur)]
        acc = 0
        while acc < len(draft) and cur + acc < len(self.s) and draft[acc] == self.s[cur + acc]:
            acc += 1
        return len(draft), acc, n


def dspark_accepts(rng: random.Random) -> int:
    u, a = rng.random(), 0
    for c in DSPARK_CUM:
        if u < c:
            a += 1
        else:
            break
    return a


def run(seq: Seq, policy: str, k=5, nmin=1, nmax=4, m=1, rng=None):
    """Replay one sequence. Returns totals: tokens, rounds, ms_bucket, ms_interp, drafted, any_acc, ng_rounds,
    ng_any_acc, acc_sum."""
    t = 0
    tot = dict(tokens=0, rounds=0, ms_bucket=0.0, ms_interp=0.0, drafted=0, any_acc=0, ng_rounds=0, ng_any_acc=0,
               acc_sum=0)
    while t < seq.g:
        left = seq.g - t
        if policy == "plain":
            step, mb, mi = 1, PLAIN_MS, PLAIN_MS
        elif policy == "dspark":
            a = dspark_accepts(rng)
            step, mb = min(a + 1, left), DSPARK_ROUND_MS
            mi = mb
            tot["drafted"] += 1
            tot["any_acc"] += a > 0
            tot["acc_sum"] += a
        else:
            if policy == "ngram":
                r = seq.ngram_round(t, k, nmin, nmax)
            else:                                            # hybrid
                r = seq.ngram_round(t, k, 1, 4)
                if r is not None and policy == "hybrid" and r[2] < m:
                    r = None
                if r is not None and policy == "hybrid_oracle":
                    d, a, _ = r                              # hindsight: n-gram only if it beats DSpark's mean rate
                    if min(a + 1, left) / verify_ms(d + 1, "bucket") <= (1 + sum(DSPARK_CUM)) / DSPARK_ROUND_MS:
                        r = None
            if r is None and policy in ("hybrid", "hybrid_oracle"):
                a = dspark_accepts(rng)
                step, mb, mi = min(a + 1, left), DSPARK_ROUND_MS, DSPARK_ROUND_MS
                tot["drafted"] += 1
                tot["any_acc"] += a > 0
                tot["acc_sum"] += a
            elif r is None:
                step, mb, mi = 1, PLAIN_MS, PLAIN_MS
            else:
                d, a, _ = r
                step = min(a + 1, left)
                mb, mi = verify_ms(d + 1, "bucket"), verify_ms(d + 1, "interp")
                tot["drafted"] += 1
                tot["any_acc"] += a > 0
                tot["ng_rounds"] += 1
                tot["ng_any_acc"] += a > 0
                tot["acc_sum"] += a
        t += step
        tot["tokens"] += step
        tot["rounds"] += 1
        tot["ms_bucket"] += mb
        tot["ms_interp"] += mi
    return tot


def summarize(tots):
    s = defaultdict(float)
    for x in tots:
        for key, v in x.items():
            s[key] += v
    r = max(s["rounds"], 1)
    return {
        "seqs": len(tots), "tokens": int(s["tokens"]), "rounds": round(s["rounds"], 1),
        "L": round(s["tokens"] / r, 3),
        "draft_rate": round(s["drafted"] / r, 3),
        "any_acc_rate": round(s["any_acc"] / r, 3),
        "any_acc_if_drafted": round(s["any_acc"] / max(s["drafted"], 1), 3),
        "ngram_share": round(s["ng_rounds"] / r, 3),
        "ngram_any_acc": round(s["ng_any_acc"] / max(s["ng_rounds"], 1), 3),
        "tok_s_bucket": round(1000 * s["tokens"] / max(s["ms_bucket"], 1e-9), 1),
        "tok_s_interp": round(1000 * s["tokens"] / max(s["ms_interp"], 1e-9), 1),
    }


def load(args, tok):
    raw = []
    for r in json.load(open(args.todo)):
        raw.append((r["prompt"], r["gen"], r["src"], r.get("n_seen", 1)))
    for f in args.div or []:
        for it in json.load(open(f, encoding="utf-8")).get("divergence_items", []):
            for key in ("want_ids", "got_ids"):
                if it.get(key) and it.get("prompt_ids"):
                    g = list(it[key])
                    if any(x < 0 for x in g):                # -1 marks the stop in these records: cut there
                        g = g[:next(i for i, x in enumerate(g) if x < 0)]
                    raw.append((it["prompt_ids"], g, f"smoke-div:{it.get('source', '')}:{key}", 1))
    seen, seqs = set(), []
    for p, g, src, n in raw:
        h = (tuple(p), tuple(g))
        if h in seen or len(g) < 2:
            continue
        seen.add(h)
        seqs.append({"prompt": p, "gen": g, "src": src, "n_seen": n})
    # canonical: one reply per distinct prompt (most often seen, then longest)
    byp = defaultdict(list)
    for s in seqs:
        byp[tuple(s["prompt"])].append(s)
    canon = [max(v, key=lambda s: (s["n_seen"], len(s["gen"]))) for v in byp.values()]
    for s in seqs:
        p = s["prompt"]
        s["mode"] = ("answer" if p[-2:] == [CTRL1, CTRL2] else "thinking" if p[-1] == CTRL1 else "raw")
        s["plen"] = "short" if len(p) < SHORT_PROMPT else "long"
        text = tok.decode(s["gen"]) if tok else ""
        sym = sum(text.count(c) for c in "`_(){}[]=<>/\\")
        s["style"] = "code" if (text.count("`") >= 4 or (text and sym / len(text) >= 0.03)) else "prose"
        s["text_head"] = text[:70]
    return seqs, canon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--todo", required=True)
    ap.add_argument("--div", nargs="*")
    ap.add_argument("--tokenizer")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=400)
    args = ap.parse_args()
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(args.tokenizer, "tokenizer.json"))
    seqs, canon = load(args, tok)
    for s in seqs:
        s["obj"] = Seq(s["prompt"], s["gen"], s["src"])

    def cats(pool):
        out = {"all": pool}
        for key in ("mode", "plen", "style"):
            for s in pool:
                out.setdefault(f"{key}={s[key]}", []).append(s)
        out["chat_only"] = [s for s in pool if s["mode"] != "raw"]
        return out

    res = {"assumptions": __doc__, "verify_ms": VERIFY_MS, "dspark_cum": DSPARK_CUM, "corpus": {}, "sets": {}}
    for setname, pool in (("canonical", canon), ("all_variants", seqs)):
        cs = cats(pool)
        res["corpus"][setname] = {c: {"seqs": len(v), "gen_tokens": sum(len(s["gen"]) for s in v)}
                                  for c, v in cs.items()}
        out = {}
        for c, v in cs.items():
            o = {"plain": summarize([run(s["obj"], "plain") for s in v])}
            rng = random.Random(1)
            o["dspark"] = summarize([run(s["obj"], "dspark", rng=rng) for s in v for _ in range(args.seeds)])
            for n in NS:
                for k in KS:
                    o[f"ngram_n{n}_exact_K{k}"] = summarize([run(s["obj"], "ngram", k, n, n) for s in v])
                    o[f"ngram_n{n}_fb_K{k}"] = summarize([run(s["obj"], "ngram", k, 1, n) for s in v])
            for m in MS:
                for k in KS:
                    rng = random.Random(2)
                    o[f"hybrid_m{m}_K{k}"] = summarize([run(s["obj"], "hybrid", k, m=m, rng=rng)
                                                        for s in v for _ in range(args.seeds)])
            for k in KS:
                rng = random.Random(3)
                o[f"hyboracle_K{k}"] = summarize([run(s["obj"], "hybrid_oracle", k, rng=rng)
                                                  for s in v for _ in range(args.seeds)])
            out[c] = o
        res["sets"][setname] = out
    res["sequences"] = [{key: s[key] for key in ("src", "mode", "plen", "style", "n_seen", "text_head")}
                        | {"prompt_len": len(s["prompt"]), "gen_len": len(s["gen"]), "canonical": s in canon}
                        for s in seqs]
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
    report(res)


def report(res):
    def best(o, prefix, key="tok_s_bucket"):
        cand = {n: v for n, v in o.items() if n.startswith(prefix)}
        n = max(cand, key=lambda x: cand[x][key])
        return n, cand[n]

    for setname, out in res["sets"].items():
        print(f"===== set {setname}")
        print("category              seqs  tok | plain  dspark(sim L, tok/s) | best ngram (bucket) L"
              " any_acc/if_drafted tok/s | best hybrid L ng_share tok/s | hindsight hybrid L tok/s")
        for c, o in out.items():
            bn, b = best(o, "ngram_")
            hn, h = best(o, "hybrid_")
            on, oo = best(o, "hyboracle_")
            print(f"{c:20s} {o['plain']['seqs']:4d} {o['plain']['tokens']:5d} | {o['plain']['tok_s_bucket']:5.1f}"
                  f"  {o['dspark']['L']:.2f} {o['dspark']['tok_s_bucket']:5.1f} | {bn:20s} {b['L']:.2f}"
                  f" {b['any_acc_rate']:.2f}/{b['any_acc_if_drafted']:.2f} {b['tok_s_bucket']:5.1f}"
                  f" | {hn:13s} {h['L']:.2f} {h['ngram_share']:.2f}"
                  f" {h['tok_s_bucket']:5.1f} | {on:14s} {oo['L']:.2f} {oo['tok_s_bucket']:5.1f}")
        o = out["all"]
        print("  ngram exact-n grid (all): L / any_acc_rate / tok_s_bucket / tok_s_interp")
        for n in NS:
            print(f"   n={n}: " + "  ".join(
                f"K{k}:{o[f'ngram_n{n}_exact_K{k}']['L']:.2f}/{o[f'ngram_n{n}_exact_K{k}']['any_acc_rate']:.2f}/"
                f"{o[f'ngram_n{n}_exact_K{k}']['tok_s_bucket']:.0f}/{o[f'ngram_n{n}_exact_K{k}']['tok_s_interp']:.0f}"
                for k in KS))
        print("  hybrid grid (all): L / ngram_share / tok_s_bucket / tok_s_interp")
        for m in MS:
            print(f"   m={m}: " + "  ".join(
                f"K{k}:{o[f'hybrid_m{m}_K{k}']['L']:.2f}/{o[f'hybrid_m{m}_K{k}']['ngram_share']:.2f}/"
                f"{o[f'hybrid_m{m}_K{k}']['tok_s_bucket']:.0f}/{o[f'hybrid_m{m}_K{k}']['tok_s_interp']:.0f}"
                for k in KS))


if __name__ == "__main__":
    main()
