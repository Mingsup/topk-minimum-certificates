"""Checks of the remaining statements, all by enumeration.  python check_extra.py <seconds> <processes>"""
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

import certificate as C
from brute import dmin, instance, masks, value


def after(l, t, u, q):
    """Intervals that remain after the queries q (a row of masks)."""
    return [b if x else a for a, b, x in zip(l, t, q)], [b if x else a for a, b, x in zip(u, t, q)]


def monotone(seed, sec):
    """Theorem 1, second part: w(c) = least w with |{I_c, d > w}| + |{H_c, d <= w}| >= k (or max W) never
    decreases with c, and for a certificate it satisfies Phi_w(c)(c) >= v at every cut."""
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while time.time() - t0 < sec:
        n = rng.randint(1, 7); k = rng.randint(1, n); W = sorted(rng.sample(range(-4, 6), rng.randint(1, 4)))
        d = [rng.choice(W) for _ in range(n)]; l, t, u, G = C.to_ranks(*instance(rng, n)); low = dmin(l, t, u, d, k)
        for q in rng.sample(range(1 << n), min(1 << n, 8)):
            L, U = after(l, t, u, masks(n)[q]); w = []
            for c in range(G + 1):
                w.append(next((x for x in W if sum(a > c and y > x for a, y in zip(L, d))
                               + sum(b > c and y <= x for b, y in zip(U, d)) >= k), W[-1]))
            v = int(low[q]); n_ += 1; pos += len(set(w)) > 2
            bad += w != sorted(w) or min(C.phi(L, U, d, k, x, c) for c, x in enumerate(w)) != v
    return "Theorem 1, monotone weights and the exact minimum", n_, bad, pos


def middle(seed, sec):
    """Theorem 3: weights -1, 0, 1 and one non-empty run of cuts for Phi_0."""
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while time.time() - t0 < sec:
        n = rng.randint(1, 8); k = rng.randint(1, n); d = [rng.choice([-1, 0, 1]) for _ in range(n)]
        l, t, u, G = C.to_ranks(*instance(rng, n)); D = value(t, d, k); low = dmin(l, t, u, d, k)
        for q in rng.sample(range(1 << n), min(1 << n, 8)):
            L, U = after(l, t, u, masks(n)[q])
            f = {w: [C.phi(L, U, d, k, w, c) for c in range(G + 1)] for w in (-1, 0, 1)}
            for v in {D, D - 1, D - rng.randint(0, 5)}:
                got = False
                for a in range(G + 1):
                    if a and f[-1][a - 1] < v:
                        break
                    for b in range(a, G + 1):
                        if f[0][b] < v:
                            break
                        got |= b == G or f[1][b + 1] >= v
                want = low[q] >= v; n_ += 1; pos += want; bad += want != got
    return "Theorem 3", n_, bad, pos


def exact(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while time.time() - t0 < sec:
        n = rng.randint(1, 7); k = rng.randint(1, n); A = [rng.random() < .5 for _ in range(n)]; d = [int(x) for x in A]
        l, t, u, G = C.to_ranks(*instance(rng, n)); D = value(t, d, k); w = [rng.randint(1, 9) for _ in range(n)]
        ok = (dmin(l, t, u, d, k) >= D) & (dmin(l, t, u, [-x for x in d], k) >= -D)
        want = int((masks(n) @ np.array(w))[ok].min()); n_ += 1; pos += want > 0
        bad += want != C.one_set_exact(l, t, u, G, A, k, D, w)
    return "one set, exact value, any costs", n_, bad, pos


def requests(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while time.time() - t0 < sec:
        price, low, size, top = [], np.zeros(1, int), np.zeros(1, int), 0
        for _ in range(rng.randint(2, 3)):
            n = rng.randint(2, 5); k = rng.randint(1, n); d = [rng.choice([-1, 0, 1]) for _ in range(n)]
            l, t, u, G = C.to_ranks(*instance(rng, n)); D = value(t, d, k); top += D
            price.append({v: C.two_sets_unit(l, t, u, G, d, k, v) for v in range(-k, D + 1)})
            low = np.add.outer(low, dmin(l, t, u, d, k)).ravel(); size = np.add.outer(size, masks(n).sum(1)).ravel()
        for V in {top, top - 1, top - 2}:
            want = int(size[low >= V].min()); n_ += 1; pos += want > 0; bad += want != C.many_requests(price, V)
    return "sum over several requests", n_, bad, pos


if __name__ == "__main__":
    sec, pc = float(sys.argv[1]), int(sys.argv[2])
    with Pool(pc) as p:
        r = [x.get() for x in [p.apply_async((monotone, middle, exact, requests)[i % 4], (300 + i, sec)) for i in range(pc)]]
    for name in dict.fromkeys(x[0] for x in r):
        y = [x for x in r if x[0] == name]
        print(f"{name}: {sum(x[1] for x in y)} cases, {sum(x[2] for x in y)} wrong, nontrivial {sum(x[3] for x in y)}")
