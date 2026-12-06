# Independent recomputation from the ranks npz (own code): greedy-correct acceptance, exact tree L on decided samples.
import numpy as np, sys, itertools
R = sys.argv[1]
def load(f):
    z = np.load(f); ids, am, dr, rk = z["ids"], z["argmax"], z["drafts"], z["rank_t"]
    T, K = len(ids), int(z["kmax"])
    agree = ids[1:] == am[:-1]
    out = []
    for p in range(int(z["start"]), T - K - 1):
        if not agree[p - 1]: continue
        v = 1
        while v < K and agree[p + v - 1]: v += 1
        tg = am[p:p + K]
        # chain acceptance with free-running drafts, greedy-correct
        a = 0
        while a < v and dr[p, a] == tg[a]: a += 1
        out.append((p, v, a, rk[p, :K].copy(), dr[p] == tg))
    return out
def treeL(S, tree, D):
    # KM: per depth hazard among alive & known
    Sv, tot = 1.0, 0.0
    alive = [True] * len(S)
    for k in range(D):
        known = [al and s[1] > k for al, s in zip(alive, S)]
        if not any(known): break
        ins = [kn and tuple(int(x) for x in s[3][:k + 1]) in tree for kn, s in zip(known, S)]
        Sv *= sum(ins) / sum(known); tot += Sv; alive = ins
    return tot
VER = {6: 30.44, 8: 32.76, 16: 46.34}
def vms(r): return next(VER[x] for x in sorted(VER) if r <= x)
chain = {(0,) * k for k in range(1, 6)}
t8 = chain | {(1,), (1, 0)}
t7 = chain | {(1,)}
for f in ["ranks-91a4e11f.npz", "ranks-3e189bc4.npz"]:
    S = load(R + "/" + f)
    # consistency: free-running acceptance == teacher-forced rank-0 path
    bad = sum(1 for s in S for k in range(s[1]) if all(s[3][:k] == 0) and (s[3][k] == 0) != s[4][k])
    n = len(S); print(f, "anchors", n, "free/tf mismatch", bad)
    for k in range(5):
        on = [s for s in S if s[1] > k and all(s[3][:k] == 0)]
        t1 = np.mean([s[3][k] == 0 for s in on]); t2 = np.mean([s[3][k] < 2 for s in on])
        print(f"  d{k+1} n {len(on)} acc {t1:.4f} top2 {t2:.4f} cap2 {(t2-t1)/(1-t1):.3f}")
    # rank-1 at depth1, then child accept (target path through rank-2 node)
    sib = [s for s in S if s[3][0] == 1 and s[1] > 1]
    ch = [s for s in S if s[3][0] == 0 and s[1] > 1]
    print(f"  after rank2@d1: depth2 accept {np.mean([s[3][1]==0 for s in sib]):.3f} n {len(sib)}; after rank1@d1: {np.mean([s[3][1]==0 for s in ch]):.3f} n {len(ch)}")
    for name, tr in [("chain5", chain), ("t7", t7), ("t8", t8)]:
        L = 1 + treeL(S, tr, 5); rows = len(tr) + 1
        print(f"  {name} rows {rows} L {L:.4f} tok/s {1000*L/(3.32+vms(rows)):.1f}")
