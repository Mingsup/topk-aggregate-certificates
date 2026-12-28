"""Minimum equality certificate in O(n^2 log n) arithmetic and comparison steps.

Theorem 6, arbitrary nonnegative query costs. Use ranks from to_ranks (1..G).
The simpler cubic implementation in exact.py provides an additional cross-check.
"""
from itertools import groupby
from exact import _whole


class _Costs:
    """Fenwick trees on one fixed order of items by (cost, index)."""
    def __init__(self, prices):
        self.prices = prices
        self.n = len(prices)
        self.count = [0] * (self.n+1)
        self.value = [0] * (self.n+1)
        self.size = 0

    def update(self, pos, delta):
        self.size += delta
        add = self.prices[pos] * delta
        j = pos + 1
        while j <= self.n:
            self.count[j] += delta
            self.value[j] += add
            j += j & -j

    def _select(self, k):
        """Zero-based position of the kth active cost and sum strictly before it."""
        assert 1 <= k <= self.size
        step, j, total = 1 << (self.n.bit_length()-1), 0, 0
        while step:
            if j+step <= self.n and self.count[j+step] < k:
                j += step
                total += self.value[j]
                k -= self.count[j]
            step >>= 1
        return j, total

    def at(self, k):
        return self.prices[self._select(k)[0]] if k > 0 else 0

    def cheapest(self, k):
        if k <= 0:
            return 0
        j, before = self._select(k)
        return before + self.prices[j]


def exact_sweep(l, t, u, d, k, cost=None):
    """Return (minimum cost, tuple of queried indices). Use Python int or Fraction costs."""
    n = len(t)
    if not 1 <= k <= n or any(len(v) != n for v in (d, l, u)):
        raise ValueError("invalid dimensions")
    cost = [1]*n if cost is None else list(cost)
    if len(cost) != n or any(v < 0 for v in cost):
        raise ValueError("expected n nonnegative costs")
    best, witness = _whole(l, t, u, k, cost)
    if best == 0:
        return best, witness

    pivot = sorted(t, reverse=True)[k-1]
    G = int(max(u))
    loc = [None]*(G+1)
    for i in range(n):
        loc[l[i]] = loc[t[i]] = loc[u[i]] = i
    solution = None
    for w, indices in groupby(sorted(range(n), key=d.__getitem__), key=d.__getitem__):
        group = sorted(indices, key=cost.__getitem__)
        P = [i for i in range(n) if d[i] != w and t[i] >= pivot]
        M = [i for i in range(n) if d[i] != w and t[i] < pivot]
        r = k-len(P)
        if not 0 < r < len(group):
            continue
        low = max((t[i] for i in M), default=0)
        high = min((t[i] for i in P), default=G+1)
        prices = [cost[i] for i in group]
        pos = [-1]*n
        for j, i in enumerate(group):
            pos[i] = j
        for a in sorted({v for i in group for v in (t[i],u[i]) if low <= v < high}):
            X, Y, B = (_Costs(prices) for _ in range(3))
            x = max(0, sum(u[i] > a for i in group)-r)
            for i in group:
                if t[i] <= a < u[i]:
                    X.update(pos[i], 1)
            if X.size < x:
                continue
            # At b=0 no lift is available or needed. Maintain the within-group
            # optimum even before the constraints on M become feasible.
            above, h = len(group), 0
            base = sum(cost[i] for i in P if l[i] <= a) + sum(cost[i] for i in M)
            for b in range(a+1):
                i = loc[b]
                if i is not None and pos[i] >= 0:
                    if b == l[i]:
                        above -= 1
                    if l[i] < t[i] and (b == l[i] or b == t[i]):
                        delta = 1 if b == l[i] else -1
                        if t[i] <= a < u[i]:
                            X.update(pos[i], -delta)
                            B.update(pos[i], delta)
                        else:
                            Y.update(pos[i], delta)
                elif i is not None and t[i] < pivot and u[i] == b:
                    base -= cost[i]
                y = max(0, r-above)
                lower, upper = max(0, x-X.size, y-Y.size), B.size
                if lower > upper:
                    break  # too few true scores above b, permanently
                # The leftmost optimum moves by at most two positions per rank.
                prev = h
                h = max(lower, prev-2)
                while h < upper and B.at(h+1) < X.at(x-h) + Y.at(y-h):
                    h += 1
                assert abs(prev-h) <= 2
                if b >= low and base < best:
                    value = base + B.cheapest(h) + X.cheapest(x-h) + Y.cheapest(y-h)
                    if value < best:
                        best = value
                        solution = (w, a, b, x, y, h)
    if solution is None:
        return best, witness

    w, a, b, x, y, h = solution
    must, only_x, only_y, both = [], [], [], []
    for i in sorted(range(n), key=cost.__getitem__):
        if d[i] != w:
            if (l[i] <= a if t[i] >= pivot else u[i] > b):
                must.append(i)
            continue
        drop, lift = t[i] <= a < u[i], l[i] <= b < t[i]
        if drop and lift:
            both.append(i)
        elif drop:
            only_x.append(i)
        elif lift:
            only_y.append(i)
    return best, tuple(must + only_x[:max(0,x-h)] + only_y[:max(0,y-h)] + both[:h])
