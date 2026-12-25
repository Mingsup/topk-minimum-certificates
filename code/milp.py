"""The same optimum from an integer program built directly on Theorem 1, for any weights."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def solve(l, t, u, G, d, k, v, cost=None, W=None, limit=60):
    n = len(l); W = sorted(W or set(d)); cost = [1] * n if cost is None else cost
    nv = n + (G + 1) * len(W)
    r, c, x, lb = [], [], [], []
    row = 0
    for cut in range(G + 1):
        for j, w in enumerate(W):                       # Phi_w(cut) >= v unless the switch is off
            base = w * k; top = 0
            for i in range(n):
                up, dn = max(d[i] - w, 0), max(w - d[i], 0)
                base += up * (l[i] > cut) - dn * (u[i] > cut)
                g = up * (l[i] <= cut < t[i]) + dn * (t[i] <= cut < u[i])
                if g:
                    r.append(row); c.append(i); x.append(g)
            big = max(0, v - base)
            r.append(row); c.append(n + cut * len(W) + j); x.append(-big)
            lb.append(v - base - big); row += 1
        for j in range(len(W)):
            r.append(row); c.append(n + cut * len(W) + j); x.append(1)
        lb.append(1); row += 1
    A = coo_matrix((x, (r, c)), (row, nv)).tocsr()
    obj = np.concatenate([np.array(cost, float), np.zeros(nv - n)])
    s = milp(obj, constraints=LinearConstraint(A, np.array(lb, float), np.inf), integrality=np.ones(nv),
             bounds=Bounds(0, 1), options=dict(time_limit=limit, mip_rel_gap=0))
    return round(s.fun) if s.status == 0 else None
