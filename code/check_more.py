"""Larger instances against the integer program, any costs against enumeration, and deliberate mistakes.
python check_more.py <seconds> <processes>"""
import random
import sys
import time
from multiprocessing import Pool

import certificate as C
import milp
from brute import dmin, instance, masks, value
import numpy as np


def costs(seed, sec):
    """Theorem 4 with random costs against all query sets."""
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0; ex = None
    while time.time() - t0 < sec:
        n = rng.randint(2, 9); k = rng.randint(1, n); q = rng.random() * .7
        d = [0 if rng.random() < q else rng.choice([-1, 1]) for _ in range(n)]
        lo, val, hi = instance(rng, n); l, t, u, G = C.to_ranks(lo, val, hi)
        D = value(t, d, k); low = dmin(l, t, u, d, k); w = [rng.randint(1, 9) for _ in range(n)]; cost = masks(n) @ np.array(w)
        v = rng.choice([D, D, D - 1]); want = int(cost[low >= v].min()); got = C.two_sets(l, t, u, G, d, k, v, w)
        n_ += 1; pos += want > 0
        if want != got:
            bad += 1; ex = ex or (lo, val, hi, d, k, v, w, want, got)
    return "two sets, any costs, enumeration", n_, bad, pos, ex


def big(rng, n):
    """Intervals of moderate width around the values, so that the middle part matters."""
    val = [rng.gauss(0, 1) for _ in range(n)]; s = rng.choice([.2, .5, 1, 2])
    lo = [x - abs(rng.gauss(0, s)) for x in val]; hi = [x + abs(rng.gauss(0, s)) for x in val]
    q = rng.choice([.2, .5, .8]); d = [0 if rng.random() < q else rng.choice([-1, 1]) for _ in range(n)]
    return C.to_ranks(lo, val, hi) + (d, rng.randint(max(1, n // 6), n // 2))


def large(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0; ex = None
    while time.time() - t0 < sec:
        l, t, u, G, d, k = big(rng, rng.choice([15, 25, 40])); D = value(t, d, k)
        v = rng.choice([D, D - 1, D - 3]); want = milp.solve(l, t, u, G, d, k, v)
        if want is None:
            continue
        got = C.two_sets_unit(l, t, u, G, d, k, v); n_ += 1; pos += want > 0
        if want != got:
            bad += 1; ex = ex or (l, t, u, G, d, k, v, want, got)
    return "two sets, unit costs, integer program (15-40 items)", n_, bad, pos, ex


def largecost(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0; ex = None
    while time.time() - t0 < sec:
        l, t, u, G, d, k = big(rng, rng.choice([12, 16])); D = value(t, d, k); w = [rng.randint(1, 9) for _ in l]
        want = milp.solve(l, t, u, G, d, k, D, w)
        if want is None:
            continue
        got = C.two_sets(l, t, u, G, d, k, D, w); n_ += 1; pos += want > 0
        if want != got:
            bad += 1; ex = ex or (l, t, u, G, d, k, D, w, want, got)
    return "two sets, any costs, integer program (12-16 items)", n_, bad, pos, ex


if __name__ == "__main__":
    sec, pc = float(sys.argv[1]), int(sys.argv[2])
    jobs = [(costs, large, largecost, large)[i % 4] for i in range(pc)]
    with Pool(pc) as p:
        r = [x.get() for x in [p.apply_async(f, (500 + i, sec)) for i, f in enumerate(jobs)]]
    for name in dict.fromkeys(x[0] for x in r):
        y = [x for x in r if x[0] == name]
        print(f"{name}: {sum(x[1] for x in y)} cases, {sum(x[2] for x in y)} wrong, nontrivial {sum(x[3] for x in y)}",
              next((x[4] for x in y if x[4]), ""))
