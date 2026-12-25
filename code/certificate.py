"""Minimum certificates for weighted top-k counts.

Every item i has a weight d[i], a known interval and a hidden value. All end points and values are
first replaced by integer ranks 1..G (ties broken by item index), so different items never share a
rank. A cut c in 0..G separates ranks <= c from ranks > c.

  lift of i at c : l[i] <= c < t[i]   querying i moves it into I_c, the items surely above c
  drop of i at c : t[i] <= c < u[i]   querying i moves it out of H_c, the items possibly above c

  Phi_w(c) = w*k + sum_{I_c} (d-w)^+ - sum_{H_c} (w-d)^+

Theorem 1: Q proves "sum of d over the top k >= v" iff every cut has a weight w with Phi_w(c) >= v.
"""
import bisect
import heapq

import numpy as np

INF = 10 ** 9


def to_ranks(lo, val, hi):
    """Replace numbers by ranks. Ties between items go to the smaller index first."""
    n = len(lo)
    keys = sorted({(x, i) for i in range(n) for x in (lo[i], val[i], hi[i])})
    pos = {x: r + 1 for r, x in enumerate(keys)}
    return ([pos[lo[i], i] for i in range(n)], [pos[val[i], i] for i in range(n)],
            [pos[hi[i], i] for i in range(n)], len(keys))


def phi(l, u, d, k, w, c):
    return (w * k + sum(max(x - w, 0) for x, a in zip(d, l) if a > c)
            - sum(max(w - x, 0) for x, b in zip(d, u) if b > c))


def theorem1(l, u, d, k, v, G, W):
    """The condition of Theorem 1 for the intervals (l, u) that remain after the queries."""
    return all(any(phi(l, u, d, k, w, c) >= v for w in W) for c in range(G + 1))


# ---------------------------------------------------------------- one set, any query costs
def one_set(l, t, u, G, A, k, v, cost=None):
    """Cheapest proof that at least v of the top k lie in A (Theorem 2). O(N log N) with Fenwick trees."""
    n = len(l)
    cost = cost or [1] * n
    order = sorted(range(n), key=lambda i: cost[i])
    place = [0] * n
    for r, i in enumerate(order):
        place[i] = r + 1
    size = 1
    while size <= n:
        size *= 2

    class Tree:
        def __init__(s):
            s.cnt, s.sum, s.n = [0] * (size + 1), [0] * (size + 1), 0

        def add(s, i, sign):
            r, s.n = place[i], s.n + sign
            while r <= size:
                s.cnt[r] += sign
                s.sum[r] += sign * cost[i]
                r += r & -r

        def cheapest(s, m):
            if m <= 0:
                return 0
            if m > s.n:
                return INF
            r, tot, step = 0, 0, size
            while step:
                if r + step <= size and s.cnt[r + step] <= m:
                    r += step
                    m -= s.cnt[r]
                    tot += s.sum[r]
                step //= 2
            return tot

    at = [None] * (G + 2)
    for i in range(n):
        for r in {l[i], t[i], u[i]}:
            at[r] = i
    low, high = Tree(), Tree()
    sure = sum(1 for i in range(n) if A[i])            # members of A in I_a, at a = 0
    poss = n - sure                                     # outsiders in H_b, at b = 0
    best, prev = INF, None
    for c in range(G + 1):                              # c plays b; prev holds the cost at a = c-1
        i = at[c] if c else None
        if i is not None and not A[i]:
            if c == t[i] < u[i]:
                high.add(i, 1)
            if c == u[i]:
                poss -= 1
                if t[i] < u[i]:
                    high.add(i, -1)
        if prev is not None:
            best = min(best, prev + high.cheapest(poss - (k - v)))
        if i is not None and A[i]:
            if c == l[i]:
                sure -= 1
                if l[i] < t[i]:
                    low.add(i, 1)
            if c == t[i] > l[i]:
                low.add(i, -1)
        prev = low.cheapest(v - sure)
    return best


# ---------------------------------------------------------------- two sets
class Cells:
    """d in {-1, 0, 1}: P has weight 1, M has weight -1, the others are neutral.
    The ranks of P and M split the cuts into cells j = 0..J-1, cell j = cuts first[j] .. first[j+1]-1.
    Inside a cell Phi_0 is constant for every query set. Theorem 3: Q is a proof iff for some cells
    x <= y:  Phi_0 >= v on cells x..y,  Phi_-1 >= v at the last cut below x (if x > 0),
    Phi_1 >= v at the first cut above y (if y < J-1).
    Index x of low* refers to the cut just below cell x, index y of high* to the first cut of cell y."""

    def __init__(s, l, t, u, G, d, k, v):
        l, t, u, d = (np.asarray(x) for x in (l, t, u, d))
        s.first = np.unique(np.concatenate([[0]] + [x[d != 0] for x in (l, t, u)]))
        s.J = J = len(s.first)
        f = s.first
        above = lambda r, g, c: np.bincount(r, g, G + 2)[::-1].cumsum()[::-1][np.asarray(c) + 1].astype(int)
        s.low = k + v - above(l, 1. + d, np.maximum(f - 1, 0))      # deficit of Phi_-1
        s.low[0] = 0
        s.high = above(u, 1. - d, f) - (k - v)                      # deficit of Phi_1
        s.mid = v - above(l, 1. * (d == 1), f) + above(u, 1. * (d == -1), f)
        cell = lambda r: np.searchsorted(f, r)                      # ranks of P and M are cell starts
        s.idP, s.idM = np.flatnonzero((d == 1) & (l < t)), np.flatnonzero((d == -1) & (t < u))
        s.P = list(zip(cell(l[s.idP]).tolist(), cell(t[s.idP]).tolist()))   # lifted on cells [x, y)
        s.M = list(zip(cell(t[s.idM]).tolist(), cell(u[s.idM]).tolist()))   # dropped on cells [x, y)
        z = s.idZ = np.flatnonzero((d == 0) & (l < u))
        # neutral item i lifts at the cut below cell x for x in [a0, a1), drops at the start of y in [b0, b1)
        s.a0, s.a1 = np.searchsorted(f, l[z]), np.searchsorted(f, t[z])
        s.b0, s.b1 = np.searchsorted(f, t[z]), np.searchsorted(f, u[z])
        line = lambda x, y: np.cumsum(np.bincount(x, minlength=J + 1) - np.bincount(y, minlength=J + 1))
        s.zl, s.zh = line(s.a0, s.a1).tolist(), line(s.b0, s.b1).tolist()
        R = np.zeros((J + 1, J + 1), int)
        for x, y, g in ((s.a0, s.b0, 1), (s.a1, s.b0, -1), (s.a0, s.b1, -1), (s.a1, s.b1, 1)):
            np.add.at(R, (x, y), g)
        s.both = R.cumsum(0).cumsum(1).tolist()                     # neutral items useful at both ends
        s.low, s.high, s.mid = (np.maximum(x, 0).tolist() for x in (s.low, s.high, s.mid))
        s.start = int(np.searchsorted(f, np.sort(t)[len(t) - k], "right")) - 1 if k else J - 1


def side(need, two, one):
    """Fewest items with total gain >= need, given `two` items of gain 2 and `one` items of gain 1."""
    x = min(two, (need + 1) // 2)
    rest = max(0, need - 2 * x)
    return x + rest if rest <= one else INF


def two_sets_unit(l, t, u, G, d, k, v, info=None):
    """Fewest queries that prove D >= v. O(N log N + m^4 log m) with m = |P| + |M|."""
    T = Cells(l, t, u, G, d, k, v)
    J, best, runs = T.J, INF, 0
    startsM = [sorted(q[0] for q in T.M if q[0] <= y < q[1]) for y in range(J)]
    endsP = [sorted((q[1] for q in T.P if q[0] <= x - 1 < q[1]), reverse=True) for x in range(J)]
    lowest = [side(T.low[x], len(endsP[x]), T.zl[x]) for x in range(J)]
    highest = [side(T.high[y], len(startsM[y]), T.zh[y]) for y in range(J)]
    events = sorted(T.P + T.M)
    for x in sorted(range(J), key=lambda j: abs(j - T.start)):
        if lowest[x] >= best:
            continue
        for p in range(min(len(endsP[x]), (T.low[x] + 1) // 2), -1, -1):
            nx = max(0, T.low[x] - 2 * p)                 # left for neutral items at the lower end
            if nx > T.zl[x] or p + nx >= best:
                break                                     # smaller p only needs more
            runs += 1
            # greedy from left to right: p lifts at the lower end, then always the furthest right end
            forced = endsP[x][:p]
            skip = {}
            for e in forced:
                skip[e] = skip.get(e, 0) + 1
            stop = [0] * (J + 1)
            for e in forced:
                stop[e] += 1
            cover, count, picks, heap, i = sum(e > x for e in forced), p, [], [], 0
            for c in range(x, J):
                if c > x:
                    cover -= stop[c]
                while i < len(events) and events[i][0] <= c:
                    a, e = events[i]
                    i += 1
                    if a < x and skip.get(e, 0):
                        skip[e] -= 1                      # one of the forced lifts (equal ranges are equal)
                    elif e > c:
                        heapq.heappush(heap, -e)
                while cover < T.mid[c] and heap and -heap[0] > c:
                    e = -heapq.heappop(heap)
                    picks.append((c, e)); stop[e] += 1
                    cover += 1; count += 1
                if cover < T.mid[c] or count + nx >= best:
                    break
                y = c + 1
                if y == J:
                    best = min(best, count + nx)
                    break
                # at most `cover` of the chosen items can also serve at the upper end
                if highest[y] + count - cover >= best:
                    continue
                # a pick that covers every cell from c to y-1 may as well be a drop of M at y, if one fits
                got = r = 0
                for when, e in picks:
                    if e >= y:
                        while r < len(startsM[y]) and startsM[y][r] <= when:
                            r += 1
                        got += got < r
                for q in range(got, max(got, min(len(startsM[y]), (T.high[y] + 1) // 2)) + 1):
                    ny = max(0, T.high[y] - 2 * q)
                    if ny <= T.zh[y]:
                        best = min(best, count + q - got + nx + ny - min(nx, ny, T.both[x][y]))
    if info is not None:
        info.update(cells=J, runs=runs, m=len(T.P) + len(T.M))
    return best


def cheapest_cover(rows, iv, need):
    """Cheapest choice of intervals [x, y) with cost w so that row r is covered need[r] times.
    One unit of flow per interval at most: arcs x -> y (cost w, capacity 1) and r -> r+1 (cost 0,
    capacity F - need[r]), and F units go from node 0 to node `rows`."""
    F = len(iv)
    cov = [0] * rows
    for x, y, _ in iv:
        for r in range(x, y):
            cov[r] += 1
    if any(c < q for c, q in zip(cov, need)):
        return INF
    if F == 0:
        return 0
    head, cap, cost, adj = [], [], [], [[] for _ in range(rows + 1)]

    def arc(a, b, c, w):
        adj[a].append(len(head)); head.append(b); cap.append(c); cost.append(w)
        adj[b].append(len(head)); head.append(a); cap.append(0); cost.append(-w)
    for r in range(rows):
        arc(r, r + 1, F - max(0, need[r]), 0)
    for x, y, w in iv:
        arc(x, y, 1, w)
    left, total = F, 0
    while left:
        dist, via, queue, inq = [INF] * (rows + 1), [-1] * (rows + 1), [0], [False] * (rows + 1)
        dist[0] = 0
        for a in queue:                                  # Bellman-Ford with a queue
            inq[a] = False
            for e in adj[a]:
                if cap[e] and dist[a] + cost[e] < dist[head[e]]:
                    b = head[e]
                    dist[b] = dist[a] + cost[e]
                    via[b] = e
                    if not inq[b]:
                        inq[b] = True
                        queue.append(b)
        if dist[rows] >= INF:
            return INF
        push, b = left, rows
        while b:
            push = min(push, cap[via[b]]); b = head[via[b] ^ 1]
        b = rows
        while b:
            cap[via[b]] -= push; cap[via[b] ^ 1] += push; b = head[via[b] ^ 1]
        left -= push
        total += push * dist[rows]
    return total


def prefix(costs):
    s = [0]
    for w in sorted(costs):
        s.append(s[-1] + w)
    return s


def two_sets(l, t, u, G, d, k, v, cost):
    """Cheapest proof of D >= v for any nonnegative query costs (Theorem 4)."""
    T = Cells(l, t, u, G, d, k, v)
    J, best = T.J, INF
    wP, wM, wZ = ([cost[i] for i in x] for x in (T.idP, T.idM, T.idZ))
    lifts = [(T.a0 <= x) & (x < T.a1) for x in range(J)]
    drops = [(T.b0 <= y) & (y < T.b1) for y in range(J)]
    for x in range(J):
        for y in range(x + 1, J + 1):                     # middle = cells x..y-1, rows 1..y-x
            n = y - x + 2
            iv, pa, mb = [], 0, 0
            for (a, e), w in zip(T.P, wP):
                at = a <= x - 1 < e
                pa += at
                a, e = 0 if at else max(a, x) - x + 1, min(e, y) - x + 1
                if a < e:
                    iv.append((a, e, w))
            for (a, e), w in zip(T.M, wM):
                at = y < J and a <= y < e
                mb += at
                a, e = max(a, x) - x + 1, n if at else min(e, y) - x + 1
                if a < e:
                    iv.append((a, e, w))
            lx = lifts[x] if x else np.zeros(len(wZ), bool)
            ly = drops[y] if y < J else np.zeros(len(wZ), bool)
            pick = lambda s: prefix([w for w, b in zip(wZ, s) if b])
            zx, zy, zb = pick(lx & ~ly), pick(ly & ~lx), pick(lx & ly)
            hi = T.high[y] if y < J else 0
            for p in range(min(pa, (T.low[x] + 1) // 2) + 1):
                nx = max(0, T.low[x] - 2 * p)
                for q in range(min(mb, (hi + 1) // 2) + 1):
                    ny = max(0, hi - 2 * q)
                    z = min((zb[h] + zx[max(0, nx - h)] + zy[max(0, ny - h)] for h in range(len(zb))
                             if nx - h < len(zx) and ny - h < len(zy)), default=INF)
                    if z < best:
                        best = min(best, z + cheapest_cover(n, iv, [p] + T.mid[x:y] + [q]))
    return best


# ---------------------------------------------------------------- two easy extensions
def two_needs(only_x, only_y, both, x, y):
    """Cheapest choice with at least x items useful for the first need and y for the second."""
    sx, sy, sb = prefix(only_x), prefix(only_y), prefix(both)
    return min((sb[h] + sx[max(0, x - h)] + sy[max(0, y - h)] for h in range(len(sb))
                if x - h < len(sx) and y - h < len(sy)), default=INF)


def one_set_exact(l, t, u, G, A, k, v, cost):
    """Cheapest proof that exactly v of the top k lie in A: one pair of cuts (a, a+1) for "at least v",
    another pair (b, b+1) for "at most v", that is, at least k-v of the top k lie outside A."""
    best, n = INF, range(len(l))
    for a in range(G):
        for b in range(G):
            total = 0
            for inside, lift, drop, need in ((True, a, b + 1, v), (False, b, a + 1, k - v)):
                S = [i for i in n if bool(A[i]) == inside]
                up = {i for i in S if l[i] <= lift < t[i]}
                dn = {i for i in S if t[i] <= drop < u[i]}
                total += two_needs([cost[i] for i in up - dn], [cost[i] for i in dn - up], [cost[i] for i in up & dn],
                                   need - sum(l[i] > lift for i in S), sum(u[i] > drop for i in S) - need)
            best = min(best, total)
    return best


def many_requests(price, V):
    """price[j] = {v: cheapest proof of D_j >= v}. Cheapest proof of D_1 + ... + D_R >= V."""
    best = {0: 0}
    for p in price:
        new = {}
        for s, c in best.items():
            for v, w in p.items():
                new[s + v] = min(new.get(s + v, INF), c + w)
        best = new
    return min((c for s, c in best.items() if s >= V), default=INF)
