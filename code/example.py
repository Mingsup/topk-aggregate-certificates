"""Hindsight optima for identification, one-list lower bounds, and pairwise
lower bounds, equality and signs. python example.py <requests> <processes>"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from certificate import one_set, two_sets_unit
from exact import exact_unit

ROOT = Path(__file__).resolve().parents[1]
K = 100


def ranks(lo, val, hi):
    """Array version of certificate.to_ranks."""
    n = len(lo)
    x, i = np.concatenate([lo, val, hi]), np.tile(np.arange(n), 3)
    o = np.lexsort((-i, x))     # Higher rank wins. A smaller item index wins ties.
    new = np.ones(3 * n, int)
    new[1:] = (x[o][1:] != x[o][:-1]) | (i[o][1:] != i[o][:-1])
    r = np.empty(3 * n, int)
    r[o] = np.cumsum(new)
    return r[:n], r[n:2 * n], r[2 * n:], int(new.sum())


def whole_set(l, t, u, k):
    """Fewest queries that leave only one possible top-k set: one cut must separate it from the rest."""
    if k == len(t):
        return 0
    s = np.sort(t)[::-1]
    top = t >= s[k - 1]
    c = np.arange(s[k], s[k - 1])
    a, b = np.sort(l[top]), np.sort(u[~top])
    return int((np.searchsorted(a, c, "right") + len(b) - np.searchsorted(b, c, "right")).min())


_data = {}


def load(scorer):
    if scorer not in _data:
        z = np.load(ROOT / "local-data" / f"{scorer}.npz")
        _data[scorer] = {q: z[q] for q in z.files}
    return _data[scorer]


def request(job):
    """One request, one scorer, one amount of partial computation, a share of the 28 pairs of lists."""
    scorer, part, q, share, shares = job
    z = load(scorer)
    lo, hi, s, rk = z["L"][q, :, part], z["U"][q, :, part], z["S"][q], z["rank"][:, q]
    l, t, u, G = ranks(lo, s, hi)
    top = t >= np.sort(t)[::-1][K - 1]
    mem = [x < K for x in rk]
    base = dict(scorer=scorer, part=int(z["part"][part]), request=q)
    whole = whole_set(l, t, u, K)
    one = []
    if share == 0:
        for A in mem:
            v = int((A & top).sum())
            one.append(dict(base, count=v, queries=one_set(l.tolist(), t.tolist(), u.tolist(), G, A.tolist(), K, v)))
    pairs = []
    for a, b in list(itertools.combinations(range(len(mem)), 2))[share::shares]:
        d = mem[a].astype(int) - mem[b].astype(int)
        D = int(d[top].sum())
        if D < 0:
            d, D = -d, -D
        t0 = time.time()
        lower = two_sets_unit(l, t, u, G, d, K, D)
        t1 = time.time()
        sign = two_sets_unit(l, t, u, G, d, K, 1) if D else None
        t2 = time.time()
        equality = exact_unit(l, t, u, d, K)
        assert (sign or 0) <= lower <= equality <= whole, (base,a,b,sign,lower,equality,whole)
        pairs.append(dict(base, a=a, b=b, m=int((d != 0).sum()), D=D, lower=lower, equality=equality,
                          sign=sign, sec=[round(t1 - t0, 3), round(t2 - t1, 3)]))
    return pairs, one, [dict(base, whole=whole)] if share == 0 else []


if __name__ == "__main__":
    n, pc, shares = int(sys.argv[1]), int(sys.argv[2]), 7
    if not 1 <= n <= 25 or pc < 1:
        raise ValueError("expected 1..25 requests and at least one worker")
    t0 = time.time()
    jobs = [(s, p, q, h, shares) for q in range(n) for s in ("dot", "tree") for p in (0, 1, 2) for h in range(shares)]
    with Pool(pc) as p:
        r = p.map(request, jobs, chunksize=1)
    pairs, one, whole = ([y for x in r for y in x[j]] for j in range(3))
    output = "example.json" if n == 25 else f"example_{n}.json"
    with open(ROOT / "results" / output, "w", encoding="utf-8") as f:
        json.dump(dict(k=K, requests=n, pairs=pairs, one=one, whole=whole), f)
    q = lambda x: "%d (%d-%d)" % tuple(np.percentile(x, (50, 25, 75)).round())
    for s in ("dot", "tree"):
        for part in sorted({y["part"] for y in pairs if y["scorer"] == s}):
            f = lambda z: [y for y in z if y["scorer"] == s and y["part"] == part]
            y = f(pairs); sec = [x for z in y for x in z["sec"]]
            print(f"{s} {part}: whole set {q([x['whole'] for x in f(whole)])} | one list {q([x['queries'] for x in f(one)])} |",
                  f"lower {q([x['lower'] for x in y])} | equality {q([x['equality'] for x in y])} | sign {q([x['sign'] for x in y if x['D']])} |",
                  f"pairs {len(y)}, D=0 in {sum(x['D'] == 0 for x in y)} | seconds {np.median(sec):.2f}, max {max(sec):.2f}")
    print("median size of the difference of two lists", np.median([x["m"] for x in pairs]), "median D", np.median([x["D"] for x in pairs]))
    print(f"{time.time() - t0:.0f} s")
