"""Ranks, random instances and the definition by enumeration (same conventions as the paper's code)."""
import itertools

import numpy as np


def to_ranks(lo, val, hi):
    """Replace numbers by ranks 1..G. Ties between items go to the smaller index."""
    n = len(lo)
    keys = sorted({(x, -i) for i in range(n) for x in (lo[i], val[i], hi[i])})
    pos = {x: r + 1 for r, x in enumerate(keys)}
    return ([pos[lo[i], -i] for i in range(n)], [pos[val[i], -i] for i in range(n)], [pos[hi[i], -i] for i in range(n)], len(keys))


def masks(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)


def extremes(L, S, U, d, k):
    """For every query set (row order of masks(n)): least and largest total weight of a possible top-k set.
    A set is possible iff each member can beat each outsider: min U over members > max L over outsiders."""
    n = len(L)
    Q = masks(n)
    sets = np.array([[i in c for i in range(n)] for c in itertools.combinations(range(n), k)], bool)
    lo, hi = np.where(Q, S, L), np.where(Q, S, U)
    ok = np.where(sets[None], hi[:, None], 10 ** 9).min(2) > np.where(sets[None], -1, lo[:, None]).max(2)
    D = (sets @ np.array(d))[None]
    return np.where(ok, D, 10 ** 9).min(1), np.where(ok, D, -10 ** 9).max(1)


def instance(rng, n, wide=None):
    """Closed random intervals on a small grid (many ties) or a fine one; some scores already known."""
    g = rng.choice([3, 6, 12, 1000])
    lo, val, hi = [], [], []
    w = rng.random() if wide is None else wide
    for _ in range(n):
        x = sorted(rng.randint(0, g) for _ in range(3))
        if rng.random() < 0.15 * (wide is None):
            x = [x[1]] * 3
        elif rng.random() < w * (0.4 if wide is None else 1):
            x = [0, x[1], g]
        lo.append(x[0]); val.append(x[1]); hi.append(x[2])
    return lo, val, hi
