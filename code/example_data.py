"""Score intervals for the illustration, taken from the earlier recommendation study (GPU).
For each request: exact scores of one scorer, intervals after a part of the computation, and the
top-k lists of eight cheap models. python example_data.py <requests>"""
import sys
from pathlib import Path

import numpy as np
import torch

OLD = Path(__file__).resolve().parents[2] / "教师覆盖比较" / "code"
OUT = Path(__file__).resolve().parents[1] / "local-data"
sys.path.insert(0, str(OLD))
import boxes  # noqa: E402
from common import PRE, TEA, halves, load_ranks  # noqa: E402

if __name__ == "__main__":
    n = int(sys.argv[1])
    OUT.mkdir(exist_ok=True)
    (OUT / ".gitignore").write_text("*\n")
    sel = halves()[1][:n]
    rp, _, ot = load_ranks(sel)
    for t, keep in ((1, (32, 64, 96)), (2, (40, 80, 160))):
        cost, gen = boxes.levels(t, sel)
        total = 128 if t == 1 else 300
        idx = [int(np.argmin(np.abs(cost * total - c))) for c in keep]
        L, U, S = [], [], []
        for a in range(0, n, 25):
            lo, hi = gen(a, min(n, a + 25))
            L.append(lo[..., idx].cpu().numpy()); U.append(hi[..., idx].cpu().numpy()); S.append(lo[..., -1].cpu().numpy())
        L, U, S = (np.concatenate(x) for x in (L, U, S))
        assert (L <= S[..., None] + 1e-9).all() and (S[..., None] <= U + 1e-9).all()
        L, U = np.minimum(L, S[..., None]), np.maximum(U, S[..., None])
        np.savez(OUT / f"{TEA[t]}.npz", L=L, U=U, S=S, part=np.array(keep), total=total, rank=rp.cpu().numpy(), names=PRE)
        print(TEA[t], "requests", n, "items", S.shape[1], "parts kept", [round(cost[i] * total) for i in idx], flush=True)
