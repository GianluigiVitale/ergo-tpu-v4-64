import sys, re, json
from collections import defaultdict
sys.path.insert(0, '.')
import xprof_breakdown as X
from pathlib import Path
f = Path(sys.argv[1]); steps = int(sys.argv[2])
_, cores = X.executions_from_file(f, 'decode')
core = sorted(cores)[0]
agg = defaultdict(lambda: [0, 0]); 
for ex in cores[core]:
    ops = sorted(ex['ops'], key=lambda o: (o[0], -o[1]))
    self_t = [o[1] for o in ops]; stack = []
    for i, (a, d, n, c) in enumerate(ops):
        while stack and ops[stack[-1]][0] + ops[stack[-1]][1] <= a: stack.pop()
        if stack:
            p = stack[-1]; self_t[p] -= min(a + d, ops[p][0] + ops[p][1]) - a
        stack.append(i)
    for (a, d, n, c), s in zip(ops, self_t):
        base = re.sub(r'\.\d+$', '', n)
        agg[(c, base)][0] += max(0, s); agg[(c, base)][1] += 1
tot = defaultdict(float)
for (c, b), (t, k) in agg.items(): tot[c] += t
print(core, {c: round(v / steps / 1e9, 3) for c, v in tot.items()})
for c in ('glue', 'copy', 'all-reduce', 'control'):
    rows = sorted(((t, k, b) for (cc, b), (t, k) in agg.items() if cc == c), reverse=True)[:14]
    print('==', c)
    for t, k, b in rows: print('  %.3f ms/step  %5.1f/step  %s' % (t / steps / 1e9, k / steps, b[:90]))
