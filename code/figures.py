"""The two figures of the paper."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from brute import dmin, masks
from certificate import phi

OUT = Path(__file__).resolve().parents[1] / "paper"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.unicode_minus": False, "axes.formatter.use_mathtext": True, "font.size": 10, "pdf.fonttype": 42})
INK, SOFT, LINE, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
BLUE, ORANGE, GREY, PALE = "#257de0", "#f47230", "#8a8a8a", "#cce3fd"

ITEMS = [("a_1", [9, 16, 20], 1), ("a_2", [1, 11, 19], 1), ("b_1", [2, 6, 15], -1), ("b_2", [4, 5, 7], -1),
         ("c_1", [10, 12, 14], 0), ("c_2", [8, 17, 21], 0), ("c_3", [3, 13, 18], 0)]
QUERIED, K = {"a_1", "b_1"}, 3


def example():
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.4, 3.75), sharex=True, gridspec_kw=dict(height_ratios=[7, 3.1], hspace=0.12))
    col = {1: BLUE, -1: ORANGE, 0: GREY}
    for y, (name, (l, t, u), d) in enumerate(ITEMS):
        q = name in QUERIED
        a.plot([l, u], [y, y], color=col[d], lw=2, alpha=.3 if q else 1, solid_capstyle="butt", zorder=2)
        for x in (l, u):
            a.plot([x, x], [y - .17, y + .17], color=col[d], lw=2, alpha=.3 if q else 1, zorder=2)
        a.plot(t, y, "o", ms=8, mfc=col[d] if q else "white", mec=col[d], mew=1.6, zorder=3)
        if q:
            a.annotate("queried", (t, y), (0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=SOFT)
    a.set_yticks(range(len(ITEMS)), [f"${n}$" for n, *_ in ITEMS]); a.set_ylim(len(ITEMS) - .4, -.95)
    a.set_xlim(-.1, 22.1)
    h = [Line2D([], [], color=c, lw=2) for c in (BLUE, ORANGE, GREY)] + [
        Line2D([], [], marker="o", ls="", ms=7, mfc=f, mec=SOFT, mew=1.5) for f in (SOFT, "white")]
    a.legend(h, ["only in $A$", "only in $B$", "in both or neither", "score, revealed", "score, hidden"], ncol=5, loc="lower center",
             bbox_to_anchor=(.5, 1.0), frameon=False, fontsize=8.5, handlelength=1.3, columnspacing=1.4, handletextpad=.5)
    L = [x[1] if n in QUERIED else x[0] for n, x, _ in ITEMS]; U = [x[1] if n in QUERIED else x[2] for n, x, _ in ITEMS]
    D = [d for *_, d in ITEMS]
    for y, w in enumerate((-1, 0, 1)):
        for c in range(22):
            v = phi(L, U, D, K, w, c)
            b.add_patch(Rectangle((c + .04, y - .42), .92, .84, fc=PALE if v >= 1 else "white", ec=GRID, lw=.6))
            b.text(c + .5, y + .02, f"${v}$", ha="center", va="center", fontsize=8.5, color=INK if v >= 1 else SOFT)
    b.set_ylim(2.6, -.6); b.set_yticks(range(3), [r"$\Phi_{-1}$", r"$\Phi_0$", r"$\Phi_1$"])
    b.set_xticks([1, 5, 10, 15, 20]); b.set_xlabel("rank of the score (a cut lies between two ranks; shaded: at least 1)", fontsize=9, color=SOFT)
    for x in (a, b):
        x.tick_params(length=0, colors=INK, labelsize=9.5)
        for s in x.spines.values():
            s.set_visible(False)
    a.set_axisbelow(True); a.xaxis.grid(True, color=GRID, lw=.6)
    fig.savefig(OUT / "fig_example.pdf", bbox_inches="tight", pad_inches=.02); plt.close(fig)


def rows():
    """State (missing label of X, of Y) by row; the test (X,3;Y,3) is passed because X misses 1."""
    R = [("F", (3, 3)), ("H", (3, 3)), (r"\tau_1", (1, 3)), ("H", (1, 3)), ("Z", (1, 1))]
    fig, a = plt.subplots(figsize=(5.6, 2.55))
    for y, (name, miss) in enumerate(R):
        for tr in (0, 1):
            for lab in (1, 2, 3):
                if (name == "F" and lab == 3) or (name == "Z" and lab == 1):
                    continue
                x = tr * 3.5 + lab; keep = miss[tr] != lab; light = name == r"\tau_1" and lab == 3
                h = .36 if light else .7
                a.add_patch(Rectangle((x - .42, y - h / 2), .84, h, fc=BLUE if keep else "white", ec=BLUE if keep else GREY, lw=1.2))
                a.text(x, y + .01, "$a$" if light else "$b$", ha="center", va="center", fontsize=9, color="white" if keep else SOFT)
        a.text(.15, y, f"${name}$", ha="right", va="center", fontsize=10.5, color=INK)
        a.text(7.35, y, f"$X$ misses {miss[0]}, $Y$ misses {miss[1]}", ha="left", va="center", fontsize=9, color=INK)
    for tr, n in enumerate("XY"):
        a.text(tr * 3.5 + 2, -1.12, f"triple ${n}$", ha="center", va="center", fontsize=10, color=INK)
        for lab in (1, 2, 3):
            a.text(tr * 3.5 + lab, -.62, str(lab), ha="center", va="center", fontsize=9, color=SOFT)
    a.annotate("", (-.75, 4.4), (-.75, -.4), arrowprops=dict(arrowstyle="->", color=SOFT, lw=1))
    a.text(-1.0, 2, "order of the rows", rotation=90, ha="right", va="center", fontsize=9, color=SOFT)
    a.set_xlim(-1.5, 11.2); a.set_ylim(4.55, -1.45); a.axis("off")
    fig.savefig(OUT / "fig_rows.pdf", bbox_inches="tight", pad_inches=.02); plt.close(fig)


def confirm():
    """The numbers in the text: six scores identify T, two prove the comparison, in only one way."""
    l, t, u = zip(*[x for _, x, _ in ITEMS]); d = [x for *_, x in ITEMS]; n = len(t)
    top = sorted(range(n), key=lambda i: -t[i])[:K]; size = masks(n).sum(1)
    know = dmin(l, t, u, [int(i in top) for i in range(n)], K) == K; prove = dmin(l, t, u, d, K) >= 1
    assert size[know].min() == 6 and size[prove].min() == 2 and (size[prove] == 2).sum() == 1
    best = next(q for q, ok in zip(masks(n), prove) if ok and q.sum() == 2)
    assert {ITEMS[i][0] for i in range(n) if best[i]} == QUERIED
    print("figure 1: 6 scores identify T, 2 prove the comparison, only by", sorted(QUERIED))


if __name__ == "__main__":
    confirm(); example(); rows()
