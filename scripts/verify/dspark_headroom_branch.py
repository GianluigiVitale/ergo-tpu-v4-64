import numpy as np, sys
sys.path.insert(0, sys.argv[2]); exec(open(sys.argv[3]).read().split("VER =")[0].replace("R = sys.argv[1]", "R = sys.argv[1]"))
R = sys.argv[1]
def nodewise(S, tree):
    # P(reach node) = prod over path of P(rank at depth j == r_j | path[:j] matched, depth j known)
    tot = 0.0
    for nd in tree:
        P = 1.0
        for j in range(len(nd)):
            base = [s for s in S if s[1] > j and tuple(s[3][:j]) == nd[:j]]
            if not base: P = float("nan"); break
            P *= np.mean([s[3][j] == nd[j] for s in base])
        tot += P
    return 1 + tot
chain = {(0,) * k for k in range(1, 6)}
t8 = chain | {(1,), (1, 0)}
pool_off, pool_on = [], []
for f in ["ranks-91a4e11f.npz", "ranks-3e189bc4.npz"]:
    S = load(R + "/" + f)
    print(f, "chain", round(nodewise(S, chain), 4), "t8 nodewise", round(nodewise(S, t8), 4),
          "KM", round(1 + treeL(S, t8, 5), 4))
    # off-chain child acceptance at any depth: parent path has a nonzero rank, previous step on path
    for s in S:
        for j in range(1, min(s[1], 5)):
            if (s[3][:j] < 2).all() and s[3][j - 1] == 1:
                pool_off.append(s[3][j] == 0)
            if (s[3][:j] == 0).all():
                pool_on.append(s[3][j] == 0)
po, pn = np.mean(pool_off), np.mean(pool_on)
print(f"child-of-rank2 accept {po:.3f} n {len(pool_off)} vs on-chain {pn:.3f} n {len(pool_on)} ratio {po/pn:.3f}")
# corrected predict: TPU a_k, CPU cap2/cap4, off-chain rank-0 prob scaled by ratio (after a nonzero rank step)
bp = [0.7595, 0.5568, 0.4356, 0.3523, 0.2803]
a = [bp[0]] + [bp[k] / bp[k - 1] for k in range(1, 5)]
cap2 = [0.3307, 0.24, 0.2447, 0.2501, 0.2143]; cap4 = [0.5523, 0.47, 0.408, 0.5358, 0.4998]
VER = {6: 30.44, 8: 32.76, 16: 46.34}
def rnd(rows): return 3.32 + next(VER[x] for x in sorted(VER) if rows <= x)
for ratio in (1.0, po / pn):
    def pr(nd):
        k = len(nd) - 1; r = nd[-1]
        ak = a[k] * (ratio if (k > 0 and nd[k - 1] != 0) else 1.0)
        return [ak, cap2[k] * (1 - ak), (cap4[k] - cap2[k]) * (1 - ak) / 2, (cap4[k] - cap2[k]) * (1 - ak) / 2][r]
    def val(nd): return float(np.prod([pr(nd[:j + 1]) for j in range(len(nd))]))
    res = []
    for b in (5, 6, 7, 10, 15):
        tree, fr = set(), {(r,): val((r,)) for r in range(4)}
        while len(tree) < b:
            nd = max(fr, key=fr.get); fr.pop(nd); tree.add(nd)
            if len(nd) < 5:
                for r in range(4): fr[nd + (r,)] = val(nd + (r,))
        L = 1 + sum(val(nd) for nd in tree)
        res.append((b + 1, round(L, 4), round(1000 * L / rnd(b + 1), 1)))
    cat = chain | {(0,) * k + (1,) for k in range(5)}
    Lc = 1 + sum(val(nd) for nd in cat)
    print(f"ratio {ratio:.3f}: best trees (rows, L, tok/s) {res}; caterpillar L {Lc:.4f} tok/s {1000*Lc/rnd(11):.1f}")
    # break-even share s at depth 1 for chain+(1,)+(1,0) at 8 rows
    need = 1000 * 0 + (100.25 * rnd(8) / 1000 - 3.3845)
    print(f"   8-row break-even rank-2 share at d1: {need / (0.2405 * (1 + a[1] * (ratio))):.3f}")
