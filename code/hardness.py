"""The two steps of the hardness proof, as code.

Step 1  tests on triples (graph 3-colouring) -> intervals of two heights with a load limit in every gap
Step 2  intervals with load limits            -> a certificate instance with weights -x, 0, y

A cover instance is a list of intervals (start event, end event, height) and, for every gap between
consecutive events, the load that the intervals we do NOT query may have there."""
import itertools

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


# ------------------------------------------------------------------ step 1
def tests_of_graph(n, edges):
    X, Y = (lambda v: 2 * v), (lambda v: 2 * v + 1)
    t = [(X(v), i, Y(v), j) for v in range(n) for i, j in ((3, 3), (3, 2), (2, 3))]
    t += [(X(a), i, X(b), i) for a, b in edges for i in (1, 2, 3)]
    return t + [(X(v), i, Y(v), j) for v in range(n) for i, j in ((2, 1), (1, 2), (1, 1))]


def sequence_exists(m, tests):
    """Is there a sequence of missing labels, never increasing, that passes all tests? (search over states)"""
    S = {(3,) * m}
    for A, i, B, j in tests:
        T = set()
        for s in S:
            T.update(itertools.product(*[range(1, x + 1) for x in s]))
        S = {s for s in T if not (s[A] == i and s[B] == j)}
    return bool(S)


def rows_to_cover(m, tests, a, b):
    """m triples. Rows F, H, t1, H, ..., tT, H, Z. One interval per offered column and row, unit cost."""
    col = lambda tr, i: 3 * tr + i - 1
    full = {c: b for c in range(3 * m)}
    rows = [{c: b for c in full if c % 3 != 2}, dict(full)]
    for A, i, B, j in tests:
        r = dict(full); r[col(A, i)] = a; r[col(B, j)] = a
        rows += [r, dict(full)]
    rows.append({c: b for c in full if c % 3 != 0})
    M = 2 * m
    iv, cols, live, ev = [], [], {}, 0
    caps, snaps = [0], []                                # load limits by gap; gaps where a row is complete
    def limit():
        light = sum(1 for q in live.values() if iv[q][2] == a)
        return b * (M - 1) + a if light == 2 else b * M
    for r in rows + [{}]:
        for c in range(3 * m):
            if c in live:
                iv[live.pop(c)][1] = ev; ev += 1; caps.append(limit())
            if c in r:
                iv.append([ev, None, r[c]]); cols.append(c); live[c] = len(iv) - 1; ev += 1; caps.append(limit())
        if r:
            snaps.append(ev)
    return [tuple(x) for x in iv], caps, M * len(rows), snaps, cols


def max_kept(iv, caps, limit=60):
    """Most intervals that can stay unqueried under the load limits (integer program)."""
    r, c, x = [], [], []
    for j, (s, e, h) in enumerate(iv):
        for g in range(s + 1, e + 1):                    # gap g lies between event g-1 and event g
            r.append(g); c.append(j); x.append(h)
    A = coo_matrix((x, (r, c)), (len(caps), len(iv))).tocsr()
    s = milp(-np.ones(len(iv)), constraints=LinearConstraint(A, -np.inf, np.array(caps, float)),
             integrality=np.ones(len(iv)), bounds=Bounds(0, 1), options=dict(time_limit=limit, mip_rel_gap=0))
    return round(-s.fun) if s.status == 0 else None


def target_reached(iv, caps, M, snaps, cols, prune=False):
    """Can M intervals stay unqueried in every row? At most M fit in any gap, so this is the same as
    reaching the target M * rows. Exact sweep over all sets of live intervals that may be kept (bit =
    column). prune: drop states that already violate P_t(r) >= P_last(r), the inequality of the proof."""
    ends, begins = {e: j for j, (_, e, _) in enumerate(iv)}, {s: j for j, (s, _, _) in enumerate(iv)}
    a, b = min(h for *_, h in iv), max(h for *_, h in iv)
    light, S, last, snaps, most = 0, np.zeros(1, np.uint32), max(snaps), set(snaps), 1
    final = sum(1 << cols[j] for j, (s, e, _) in enumerate(iv) if s < last <= e)
    for ev in range(2 * len(iv)):
        c = cols[begins[ev] if ev in begins else ends[ev]]   # columns before c already show the next row
        if ev in begins:
            bit = np.uint32(1 << c)
            light |= int(bit) if iv[begins[ev]][2] == a else 0
            S = np.concatenate([S, S | bit])
        else:
            bit = np.uint32(1 << c)
            light &= ~int(bit)
            S = np.unique(S & ~bit)
        n = np.bitwise_count(S).astype(int)
        S = S[b * n - (b - a) * np.bitwise_count(S & np.uint32(light)) <= caps[ev + 1]]
        if ev + 1 in snaps:
            S = S[np.bitwise_count(S) == M]
        if prune and ev + 1 <= last:
            p = (1 << c) - 1
            S = S[np.bitwise_count(S & np.uint32(p)) >= (p & final).bit_count()]
        most = max(most, len(S))
        if not len(S):
            return False, most
    return True, most


# ------------------------------------------------------------------ step 2
def cover_to_certificate(iv, need, x, y):
    """need[g]: height that must be queried in gap g; need[0] = need[-1] = 0. Heights are x or y.
    Height y becomes an item of weight +y whose lift range is the interval, height x an item of weight
    -x whose drop range is the interval. Known items adjust the deficit; neutral items fill the top k."""
    assert x != y and need[0] == need[-1] == 0
    K = len(need) - 1
    at = {}
    for j, (s, e, h) in enumerate(iv):
        at[s] = (j, "s"); at[e] = (j, "e")
    line, d = [], {}                                      # line: (item, role) from bottom to top
    known = 0
    for g in range(1, K + 1):
        j, side = at[g - 1]
        plus = iv[j][2] == y
        jump = y if plus and side == "s" else -x if not plus and side == "e" else 0
        w = 0
        while (need[g] - need[g - 1] - jump + x * w) % y or need[g] - need[g - 1] - jump + x * w < 0:
            w += 1
        up = (need[g] - need[g - 1] - jump + x * w) // y
        for _ in range(w):
            line.append((("k", known), "all")); d["k", known] = -x; known += 1
        c = ("c", j)
        d[c] = y if plus else -x
        if plus:
            line += [(c, "l")] if side == "s" else [(c, "t"), (c, "u")]
        else:
            line += [(c, "l"), (c, "t")] if side == "s" else [(c, "u")]
        for _ in range(up):
            line.append((("k", known), "all")); d["k", known] = y; known += 1
    m = len(iv)
    k = m + known + m
    zero = [("z", i) for i in range(k + m)]
    for z in zero:
        d[z] = 0
    line = [(z, "l") for z in zero] + line + [(z, "t") for z in zero] + [(z, "u") for z in zero]
    names = [("c", j) for j in range(m)] + zero + [("k", i) for i in range(known)]
    pos = {}
    for r, (it, role) in enumerate(line):
        for q in ("l", "t", "u") if role == "all" else (role,):
            pos[it, q] = r + 1
    col = lambda q: np.array([pos[it, q] for it in names])
    return dict(l=col("l"), t=col("t"), u=col("u"), d=np.array([d[it] for it in names]), k=k, v=0,
                G=len(line), core=m, neutral=len(zero))


def least(l, u, d, k, G):
    """Least total weight of a possible top-k set, cut by cut, filling the free places greedily."""
    W = np.unique(d)
    above = lambda r, w: np.bincount(r[d == w], minlength=G + 1)[::-1].cumsum()[::-1]
    I = np.array([np.append(above(l, w)[1:], 0) for w in W])      # row w, column c: items with l > c
    H = np.array([np.append(above(u, w)[1:], 0) for w in W])
    free = k - I.sum(0)
    ok = (free >= 0) & (H.sum(0) >= k)
    tot = W @ I
    for w, f in zip(W, H - I):
        take = np.minimum(np.maximum(free, 0), f)
        tot = tot + w * take
        free = free - take
    return tot[ok].min()
