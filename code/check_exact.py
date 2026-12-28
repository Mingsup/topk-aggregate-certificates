"""Reproducible independent checks for Theorem 6. Run from code/.

For each query set list all k-subsets with an endpoint witness. For tiny
cases also enumerate every low/true/high assignment directly on raw scores.
Neither oracle uses cuts, weight classes or an optimization solver.
"""
import argparse
from fractions import Fraction
from itertools import product
from multiprocessing import Pool
from random import Random

from certificate import to_ranks
from exact import exact_certificate, exact_unit
from exact_sweep import exact_sweep
import numpy as np


def reference(lo, val, hi, d, k, direct):
    n = len(d)
    full = (1 << n)-1
    masks = np.arange(1 << n, dtype=np.int64)
    bits = 1 << np.arange(n)
    Q = (masks[:, None] & bits) != 0
    order = sorted(range(n), key=lambda i: (-val[i], i))
    winners = sum(1 << i for i in order[:k])
    actual = sum(d[i] for i in order[:k])
    # Independent key encoding: higher raw score, then smaller index.
    keys = lambda v: np.array([n*z-i for i,z in enumerate(v)])
    low = np.where(Q, keys(val), keys(lo))
    high = np.where(Q, keys(val), keys(hi))
    chosen = np.flatnonzero(Q.sum(1) == k)
    S = Q[chosen]
    possible = (np.where(S[None], high[:,None], high.max()+1).min(2)
                > np.where(~S[None], low[:,None], low.min()-1).max(2))
    sums = [sum(d[i] for i in range(n) if s & (1 << i)) for s in chosen.tolist()]
    good = ~possible[:, [v != actual for v in sums]].any(1)
    variable = np.bitwise_or.reduce(np.where(possible, chosen ^ winners, 0), axis=1)
    # Test the structural characterization on *every* query mask.
    uniform = variable == 0
    for w in set(d):
        others = sum(1 << i for i,v in enumerate(d) if v != w)
        uniform |= (variable & others) == 0
    assert np.array_equal(uniform, good)
    if direct:
        bad = [False]*(full+1)
        for values in product(*(set(triple) for triple in zip(lo, val, hi))):
            top = sorted(range(n), key=lambda i: (-values[i], i))[:k]
            if sum(d[i] for i in top) != actual:
                same = sum(1 << i for i in range(n) if values[i] == val[i])
                bad[same] = True
        for i in range(n):
            for q in range(full+1):
                bad[q] |= bad[q | (1 << i)]
        assert np.array_equal(good, np.logical_not(bad))
    return good


def check(case, direct):
    lo, val, hi, d, k, cost = case
    l, t, u, _ = to_ranks(lo, val, hi)
    good = reference(lo, val, hi, d, k, direct)
    valid = [int(q) for q in np.flatnonzero(good)]
    unit = min(q.bit_count() for q in valid)
    target = min(sum(cost[i] for i in range(len(d)) if q & (1 << i)) for q in valid)
    for solve in (exact_certificate, exact_sweep):
        got, ids = solve(l, t, u, d, k, cost)
        assert len(set(ids)) == len(ids) and good[sum(1 << i for i in ids)], (case, ids)
        assert got == sum(cost[i] for i in ids) == target, (case, solve, got, target)
    assert exact_unit(l, t, u, d, k) == unit, (case, unit)
    return int(unit > 0), len(good)


def cases(seed, count):
    rng = Random(seed)
    for j in range(count):
        n = rng.randint(1, 8)
        k = rng.randint(1, n)
        grid = rng.choice([1, 2, 5, 100])
        triples = []
        for _ in range(n):
            a, b, c = sorted(rng.choices(range(grid+1), k=3))
            mode = rng.randrange(8)
            triples.append([(b,b,b), (a,a,c), (a,c,c), (0,b,grid), (a,b,c)][min(mode,4)])
        lo, val, hi = map(list, zip(*triples))
        palette = rng.choice([[-1,0,1], [-2,0,7], [0,1], [-4,1,2,9],
                              list(range(n)), [Fraction(-1,7),Fraction(1,3),Fraction(1,2)]])
        d = rng.choices(palette, k=n) if j % 11 else rng.sample(range(-40,41), n)
        cost = [rng.choice([0, 1, 7, 10**12, Fraction(rng.randrange(1,8),3)]) for _ in d]
        yield (lo, val, hi, d, k, cost), n <= 5


def batch(job):
    counts = [0]*4
    for case, direct in cases(*job):
        try:
            positive, masks = check(case, direct)
        except Exception:
            print("Failed case", case, flush=True)
            raise
        counts[0] += 1
        counts[1] += positive
        counts[2] += masks
        counts[3] += int(direct)
    return counts


def grid_checks():
    # Exhaust the 4 possible low/true/high triples on {0,1} at n=3,
    # all labelings by three unequally spaced weights, all k.
    count = 0
    for z in product([(0,0,0),(0,0,1),(0,1,1),(1,1,1)], repeat=3):
        lo, val, hi = map(list, zip(*z))
        for d in product([-1,0,2], repeat=3):
            for k in (1,2,3):
                check((lo,val,hi,d,k,[0,10**12,Fraction(2,3)]), True)
                count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--per-seed", type=int, default=1000)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required")
    with Pool(args.jobs) as pool:
        counts = pool.map(batch, [(s, args.per_seed) for s in range(5600,5700)])
    total, positive, masks, direct = map(sum, zip(*counts))
    print(f"exact value, general weights: {total} cases, 0 wrong, nontrivial {positive}")
    print(f"all query sets checked for the structural lemma: {masks}")
    print(f"random cases also checked by low/true/high enumeration: {direct}")
    print(f"exhaustive binary grid cases at n=3: {grid_checks()}, 0 wrong")
