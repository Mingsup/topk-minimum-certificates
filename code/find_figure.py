"""Search for a small instance for the first figure: the whole top-k set needs many queries, "A covers
more than B" needs two, and all three weights are needed along the line. python find_figure.py <seconds>"""
import random
import sys
import time

import numpy as np

from brute import dmin, masks, value
from certificate import phi

d = [1, 1, -1, -1, 0, 0, 0]
n, k = len(d), 3
rng, t0, best = random.Random(5), time.time(), None
Q = masks(n); size = Q.sum(1)
while time.time() - t0 < float(sys.argv[1]):
    p = list(range(1, 3 * n + 1)); rng.shuffle(p)
    x = [sorted(p[3 * i:3 * i + 3]) for i in range(n)]
    l, t, u = zip(*x)
    top = sorted(range(n), key=lambda i: -t[i])[:k]
    if value(t, d, k) != 1:
        continue
    whole = int(size[(dmin(l, t, u, [int(i in top) for i in range(n)], k) >= k)].min())
    ok = dmin(l, t, u, d, k) >= 1
    need = int(size[ok].min()); sets = [q for q in np.flatnonzero(ok) if size[q] == need]
    if need != 2 or len(sets) != 1 or whole < 5:
        continue
    q = Q[sets[0]]
    if sorted(d[i] for i in range(n) if q[i]) not in ([-1, 1], [-1, 0], [0, 1]):
        continue
    L = [t[i] if q[i] else l[i] for i in range(n)]; U = [t[i] if q[i] else u[i] for i in range(n)]
    f = {w: [phi(L, U, d, k, w, c) >= 1 for c in range(3 * n + 1)] for w in (-1, 0, 1)}
    only = {w: sum(f[w][c] and not any(f[z][c] for z in f if z != w) for c in range(3 * n + 1)) for w in f}
    if min(only.values()) < 2:
        continue
    width = sum(b - a for a, b in zip(l, u))
    score = (whole, sorted(d[i] for i in range(n) if q[i]) == [-1, 1], min(only.values()), -width)
    if best is None or score > best[0]:
        best = (score, x, [i for i in range(n) if q[i]], only, sorted(top))
        print(best, flush=True)
