"""Small tests for paper/group_rounding.tex. Run python code/check_group_rounding.py [trials].

We brute-force certificates and use an optimum only to select the corresponding
guess. For that guess we solve the row-hull LP by explicit subset enumeration,
recheck its solution as fractions, and optimize the rounded interval covers by
enumeration. This tests the proof, not the running time or all guesses.
"""
import random
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations

from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def subsets(items):
    items = tuple(items)
    for k in range(len(items) + 1):
        for t in combinations(items, k):
            yield frozenset(t)


def row_lp(cost, rows):
    # Each row is (demand, {group: (gain per item, active items)}).
    n = len(cost)
    idx, col, data, rhs = [], [], [], []
    nextvar = n

    def equation(pairs, value):
        for j, a in pairs:
            idx.append(len(rhs))
            col.append(j)
            data.append(a)
        rhs.append(value)

    for demand, groups in rows:
        gain = {i: h for h, active in groups.values() for i in active}
        assert len(gain) == sum(len(t) for _, t in groups.values())
        configs = [s for s in subsets(gain) if sum(gain[i] for i in s) >= demand]
        assert configs
        ids = list(range(nextvar, nextvar + len(configs)))
        nextvar += len(ids)
        equation([(j, 1) for j in ids], 1)
        for i in gain:
            equation([(i, -1)] + [(j, 1) for j, s in zip(ids, configs) if i in s], 0)
    if not rows:
        return [F(0)] * n
    mat = coo_matrix((data, (idx, col)), shape=(len(rhs), nextvar))
    res = linprog(cost + [0] * (nextvar - n), A_eq=mat, b_eq=rhs,
                  bounds=(0, 1), method="highs")
    assert res.success
    vals = [F(float(x)).limit_denominator(10**6) for x in res.x]
    assert all(0 <= v <= 1 for v in vals)
    check = [F(0)] * len(rhs)
    for r, j, a in zip(idx, col, data):
        check[r] += vals[j] * a
    assert check == rhs
    return vals[:n]


def rounded(cost, rows, scale, z):
    requirements = defaultdict(list)
    for demand, groups in rows:
        assert sum(F(1, scale[g]) for g in groups) <= 1
        covered = 0
        for g, (height, active) in groups.items():
            target = int(sum(min(1, scale[g] * z[i]) for i in active))
            requirements[g].append((active, target))
            covered += height * target
        assert covered >= demand
    chosen = set()
    for g, req in requirements.items():
        items = set().union(*(s for s, _ in req))
        for i in items:
            positions = [r for r, (s, _) in enumerate(req) if i in s]
            assert positions[-1] - positions[0] + 1 == len(positions)
        part = min((p for p in subsets(items) if all(len(p & s) >= b for s, b in req)),
                   key=lambda p: sum(cost[i] for i in p))
        assert sum(cost[i] for i in part) <= sum(cost[i] * min(1, scale[g] * z[i]) for i in items)
        chosen.update(part)
    return chosen


def trial(rng, m, joint, count):
    n = rng.randint(m, 8)
    k = rng.randint(1, n - 1)
    W = sorted(rng.sample(range(-7, 10), m))
    d = W + rng.choices(W, k=n-m)
    rng.shuffle(d)
    cost = rng.choices([0, 1, 1, 2, 3, 7], k=n)
    triples = [sorted(rng.choices(range(7), k=3)) for i in range(n)]
    keys = sorted({(v, -i) for i, t in enumerate(triples) for v in t})
    L, S, U = zip(*[[keys.index((v, -i)) + 1 for v in t] for i, t in enumerate(triples)])
    truth = sum(d[i] for i in sorted(range(n), key=S.__getitem__, reverse=True)[:k])
    low, high = truth - rng.randrange(4), truth + rng.randrange(4)
    V = set(range(n))
    bad = []
    for t in combinations(V, k):
        total = sum(d[i] for i in t)
        if total < low or joint and total > high:
            bad.append((t, V.difference(t)))

    def valid(q):
        return all(min(S[i] if i in q else U[i] for i in t) <=
                   max(S[j] if j in q else L[j] for j in out) for t, out in bad)

    def price(q):
        return sum(cost[i] for i in q)

    opt = min((q for q in subsets(V) if valid(q)), key=price)
    count["instances"] += 1
    count["positive optimum"] += int(price(opt) > 0)
    bound = 2 * m - (2 if joint else 4)
    scale = {(w, side): (m-1 if joint else bound if w in (W[0], W[-1]) else m-2)
             for w in W for side in (-1, 1)}
    rows = []
    for sign, v in ([(1, low), (-1, -high)] if joint else [(1, low)]):
        levels = sorted(sign * w for w in W)
        ws = []
        for c in range(len(keys) + 1):
            w = next((a for a in levels if sum(
                (S[i] if i in opt else (L[i] if sign*d[i] > a else U[i])) > c
                for i in V) >= k), levels[-1])
            ws.append(w)
        assert ws == sorted(ws)
        for c, w in enumerate(ws):
            extreme = not joint and w in (levels[0], levels[-1])
            if extreme and ((w == levels[0] and c+1 < len(ws) and ws[c+1] == w) or
                            (w == levels[-1] and c and ws[c-1] == w)):
                continue
            phi = w*k + sum(max(0, sign*d[i]-w) for i in V if L[i] > c)
            phi -= sum(max(0, w-sign*d[i]) for i in V if U[i] > c)
            if phi >= v:
                continue
            groups = {}
            for a in W:
                if sign*a == w:
                    continue
                side = 1 if sign*a > w else -1
                active = {i for i in V if d[i] == a and
                          (L[i] <= c < S[i] if side == 1 else S[i] <= c < U[i])}
                if active:
                    groups[a, side] = (abs(sign*a - w), active)
            assert sum(h * len(opt & t) for h, t in groups.values()) >= v - phi
            if extreme:
                for g, (_, t) in groups.items():
                    if opt & t:
                        rows.append((c, len(opt & t), {g: (1, t)}))
                        count["endpoint quotas"] += 1
            else:
                rows.append((c, v - phi, groups))
    rows = [(b, groups) for _, b, groups in sorted(rows, key=lambda r: r[0])]
    z = row_lp(cost, rows)
    value = sum(a*b for a, b in zip(z, cost))
    assert value <= price(opt)
    guess = rounded(cost, rows, scale, z)
    assert valid(guess) and price(guess) <= bound * value
    count["fractional LP"] += any(v.denominator > 1 for v in z)
    count["cost above optimum"] += price(guess) > price(opt)


def fractional_covers():
    """Two shorter intervals of the larger height and a long lighter one.

    Each of the three types may have parallel copies. The local LP reduces
    to a fractional triangle cover. Randomize the heights, costs and number
    of parallel copies. Also split each type's half mass over all copies,
    so the test includes entries strictly below the clipping threshold.
    """
    rng = random.Random(8812)
    for _ in range(160):
        x, y = sorted(rng.sample(range(1, 24), 2))
        cost = []
        blocks = []
        for j in range(3):
            start = len(cost)
            cost += [rng.randint(5, 9)] * rng.randint(1, 3)
            blocks.append(set(range(start, len(cost))))
        a, b, c = blocks
        # All small copies together must fall short on the middle row.
        y = max(y, len(c)*x + 1)
        rows = [(x, {y: (y, a), x: (x, c)}),
                (y, {y: (y, a | b), x: (x, c)}),
                (x, {y: (y, b), x: (x, c)})]
        lp = row_lp(cost, rows)
        split = [F(1, 2 * len(g)) for g in blocks for i in g]
        prices = [cost[min(g)] for g in blocks]
        for z in (lp, split):
            assert all(sum(z[i] for i in g) == F(1, 2) for g in blocks)
            q = rounded(cost, rows, {x: 2, y: 2}, z)
            assert all(len(g & q) == 1 for g in blocks)
            assert sum(cost[i] for i in q) == 2 * sum(p*r for p, r in zip(cost, z))
            assert sum(cost[i] for i in q) <= 2 * sum(sorted(prices)[:2])


def triangle():
    # Consecutive columns of heights 2,2,1. Each row hull is integral on its own.
    rows = [(1, {2: (2, {0}), 1: (1, {2})}),
            (2, {2: (2, {0, 1}), 1: (1, {2})}),
            (1, {2: (2, {1}), 1: (1, {2})})]
    z = row_lp([1]*3, rows)
    assert z == [F(1, 2)]*3
    assert rounded([1]*3, rows, {1: 2, 2: 2}, z) == {0, 1, 2}
    # Replacing the local hull by the plain inequality 3z >= 1 fails.
    assert int(2 * F(1, 3)) == 0 and row_lp([1], [(1, {3: (3, {0})})]) == [1]


if __name__ == "__main__":
    triangle()
    print("Triangle and weak-LP negative control passed.")
    fractional_covers()
    print("160 two-height cases passed for LP optima and split fractional solutions.")
    rng = random.Random(20261228)
    for joint in (False, True):
        stats = Counter()
        for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 100):
            for m in range(3, 7):
                trial(rng, m, joint, stats)
        print("joint" if joint else "one-sided", dict(stats))
