"""Checks of Theorem 1 and of the two polynomial cases against full enumeration.
python check_easy.py <seconds> <processes>"""
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

from brute import dmin, instance, masks, value
from certificate import INF, one_set, theorem1, to_ranks, two_sets_unit


def thm1(seed, sec):
    """Theorem 1 with arbitrary weights: certificate by definition <=> the cut condition."""
    rng = random.Random(seed); t0 = time.time(); n_ = bad = yes = 0
    while time.time() - t0 < sec:
        n = rng.randint(1, 6); k = rng.randint(1, n)
        W = sorted(rng.sample(range(-4, 6), rng.randint(1, 4)))
        d = [rng.choice(W) for _ in range(n)]
        l, t, u, G = to_ranks(*instance(rng, n)); D = value(t, d, k); low = dmin(l, t, u, d, k)
        Q = masks(n)
        for q in rng.sample(range(1 << n), min(1 << n, 12)):
            lq = [t[i] if Q[q, i] else l[i] for i in range(n)]; uq = [t[i] if Q[q, i] else u[i] for i in range(n)]
            for v in {D, D - 1, D - rng.randint(0, 6)}:
                a, b = low[q] >= v, theorem1(lq, uq, d, k, v, G, sorted(set(d)))
                n_ += 1; yes += a; bad += a != b
    return "Theorem 1", n_, bad, yes


def oneset(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while time.time() - t0 < sec:
        n = rng.randint(1, 8); k = rng.randint(1, n); A = [rng.random() < 0.5 for _ in range(n)]; d = [int(x) for x in A]
        l, t, u, G = to_ranks(*instance(rng, n)); D = value(t, d, k); low = dmin(l, t, u, d, k)
        w = [rng.randint(1, 9) for _ in range(n)] if rng.random() < .7 else [1] * n
        cost = masks(n) @ np.array(w)
        for v in {D, rng.randint(0, D)}:
            want = int(cost[low >= v].min()); got = one_set(l, t, u, G, A, k, v, w)
            n_ += 1; pos += want > 0; bad += want != got
    return "one set, any costs", n_, bad, pos


def twosets(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0; ex = None
    while time.time() - t0 < sec:
        n = rng.randint(2, 10); k = rng.randint(1, n); q = rng.random()
        d = [0 if rng.random() < q else rng.choice([-1, 1]) for _ in range(n)]
        lo, val, hi = instance(rng, n)
        l, t, u, G = to_ranks(lo, val, hi); D = value(t, d, k); low = dmin(l, t, u, d, k)
        size = masks(n).sum(1)
        for v in {D, D - 1, rng.randint(-k, D)}:
            want = int(size[low >= v].min()); got = two_sets_unit(l, t, u, G, d, k, v)
            n_ += 1; pos += want > 0
            if want != got:
                bad += 1; ex = ex or (lo, val, hi, d, k, v, want, got)
    return "two sets, unit costs", n_, bad, pos, ex


if __name__ == "__main__":
    sec, pc = float(sys.argv[1]), int(sys.argv[2])
    jobs = [(thm1, oneset, twosets, twosets)[i % 4] for i in range(pc)]
    with Pool(pc) as p:
        r = [p.apply_async(f, (100 + i, sec)) for i, f in enumerate(jobs)]
        r = [x.get() for x in r]
    for name in dict.fromkeys(x[0] for x in r):
        y = [x for x in r if x[0] == name]
        print(f"{name}: {sum(x[1] for x in y)} cases, {sum(x[2] for x in y)} wrong, nontrivial {sum(x[3] for x in y)}",
              next((x[4] for x in y if len(x) > 4 and x[4]), ""))
