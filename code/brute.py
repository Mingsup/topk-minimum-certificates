"""Ground truth straight from the definitions, by listing every query set and every k-subset."""
import itertools
import random

import numpy as np

_cache = {}


def subsets(n, k):
    if (n, k) not in _cache:
        _cache[n, k] = np.array([[i in c for i in range(n)] for c in itertools.combinations(range(n), k)], bool)
    return _cache[n, k]


def masks(n):
    if n not in _cache:
        _cache[n] = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)
    return _cache[n]


def dmin(l, t, u, d, k):
    """For every query set Q (row order of masks(n)): the least total weight of a possible top-k set.
    S is possible iff every item of S can beat every item outside S: min_S u > max_{not S} l."""
    n = len(l)
    Q, S = masks(n), subsets(n, k)
    lo, hi = np.where(Q, t, l), np.where(Q, t, u)
    top = np.where(S[None], hi[:, None], 10 ** 9).min(2)
    out = np.where(S[None], -1, lo[:, None]).max(2)
    D = S @ np.array(d)
    return np.where(top > out, D[None], 10 ** 9).min(1)


def value(t, d, k):
    return sum(d[i] for i in sorted(range(len(t)), key=lambda i: -t[i])[:k])


def instance(rng, n, grid=None):
    """Random closed intervals on a small grid (many ties) or a fine one; some items already known."""
    g = grid or rng.choice([3, 6, 12, 1000])
    lo, val, hi = [], [], []
    wide = rng.random()
    for _ in range(n):
        x = sorted(rng.randint(0, g) for _ in range(3))
        if rng.random() < 0.15:
            x = [x[1]] * 3
        elif rng.random() < wide * 0.4:
            x = [0, x[1], g]
        lo.append(x[0]); val.append(x[1]); hi.append(x[2])
    return lo, val, hi
