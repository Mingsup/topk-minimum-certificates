"""Do the checks notice mistakes? Break one line of the fast algorithm at a time and count the
instances on which the result changes. python mutants.py <seconds per mutant>"""
import random
import sys
import time
import types
from multiprocessing import Pool

import certificate as C
from check_more import big
from brute import value

SRC = open("certificate.py", encoding="utf-8").read()
M = {
    "neutral items never serve both ends": ("- min(nx, ny, T.both[x][y])", "- 0"),
    "greedy picks never count at the upper end": ("got += got < r", "got += 0"),
    "only the largest p": ("(T.low[x] + 1) // 2), -1, -1):", "(T.low[x] + 1) // 2), -1, -99):"),
    "only one cell in the middle": ("if cover < T.mid[c] or count + nx >= best:", "if c > x or cover < T.mid[c] or count + nx >= best:"),
    "ignores Phi_0": ("s.mid = v - above", "s.mid = 0 * above"),
    "no control": ("nothing", "nothing"),
}


def run(name, sec):
    a, b = M[name]
    src = SRC if name == "no control" else SRC.replace(a, b)
    assert name == "no control" or SRC.count(a) == 1, (name, SRC.count(a))
    X = types.ModuleType("x"); exec(compile(src, "x", "exec"), X.__dict__)
    rng = random.Random(7); t0 = time.time(); n = diff = 0
    while time.time() - t0 < sec:
        l, t, u, G, d, k = big(rng, rng.choice([8, 15, 25, 40])); D = value(t, d, k); v = rng.choice([D, D - 1])
        n += 1; diff += X.two_sets_unit(l, t, u, G, d, k, v) != C.two_sets_unit(l, t, u, G, d, k, v)
    return name, n, diff


if __name__ == "__main__":
    with Pool(len(M)) as p:
        for name, n, diff in p.starmap(run, [(x, float(sys.argv[1])) for x in M]):
            print(f"{name}: {diff} of {n} instances change")
