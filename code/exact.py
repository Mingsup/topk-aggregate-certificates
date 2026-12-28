"""Minimum cost of certifying equality D(S)=D(T), for any item weights.

Use the shared integer ranks of certificate.to_ranks. exact_certificate returns
(cost, tuple of queried indices). exact_unit is a vectorized value-only solver.
"""
from collections import defaultdict
from itertools import accumulate
import numpy as np


def _whole(l, t, u, k, cost):
    """Sweep the separating cuts of the realized top k."""
    n = len(t)
    if k == n:
        return 0, ()
    order = sorted(t, reverse=True)
    left, right = order[k], order[k-1] - 1
    events = defaultdict(int)
    def needed(i, a):
        return l[i] <= a if t[i] > a else u[i] > a
    current = sum(cost[i] for i in range(n) if needed(i, left))
    best, where = current, left
    for i in range(n):
        if t[i] > left:
            events[l[i]] += cost[i]
        else:
            events[u[i]] -= cost[i]
    for a in sorted(events):
        if left < a <= right:
            current += events[a]
            if current < best:
                best, where = current, a
    return best, tuple(i for i in range(n) if needed(i, where))


def _prefix(ids, cost):
    return list(accumulate((cost[i] for i in ids), initial=0))


def exact_certificate(l, t, u, d, k, cost=None):
    """O(n^3) comparisons and arithmetic operations. Use exact rational costs if needed."""
    n = len(t)
    if not 1 <= k <= n or len(d) != n or len(l) != n or len(u) != n:
        raise ValueError("invalid dimensions")
    cost = [1] * n if cost is None else list(cost)
    if len(cost) != n or any(x < 0 for x in cost):
        raise ValueError("expected n nonnegative costs")
    best, witness = _whole(l, t, u, k, cost)
    if best == 0:
        return best, witness
    pivot = sorted(t, reverse=True)[k-1]
    by_cost = sorted(range(n), key=cost.__getitem__)
    for w in set(d):
        group = [i for i in by_cost if d[i] == w]
        P = [i for i in range(n) if d[i] != w and t[i] >= pivot]
        M = [i for i in range(n) if d[i] != w and t[i] < pivot]
        r = k - len(P)
        if r == 0 or r == len(group):
            continue
        low = max((t[i] for i in M), default=0)
        high = min((t[i] for i in P), default=max(u)+1)
        # a is the (r+1)-st upper endpoint and b+1 the r-th lower endpoint
        # in the group after disclosure, unless the whole top k is fixed.
        cuts_a = {v for i in group for v in (t[i], u[i]) if low <= v < high}
        cuts_b = {v-1 for i in group for v in (t[i], l[i]) if low <= v-1 < high}
        for a in cuts_a:
            if sum(t[i] > a for i in group) > r:
                continue
            x = max(0, sum(u[i] > a for i in group) - r)
            for b in cuts_b:
                if b > a or sum(t[i] > b for i in group) < r:
                    continue
                y = max(0, r - sum(l[i] > b for i in group))
                must = [i for i in P if l[i] <= a] + [i for i in M if u[i] > b]
                base = sum(cost[i] for i in must)
                if base >= best:
                    continue
                only_x, only_y, both = [], [], []
                for i in group:
                    drop, lift = t[i] <= a < u[i], l[i] <= b < t[i]
                    if drop and lift:
                        both.append(i)
                    elif drop:
                        only_x.append(i)
                    elif lift:
                        only_y.append(i)
                sx, sy, sb = (_prefix(z, cost) for z in (only_x, only_y, both))
                take = None
                for h, price in enumerate(sb):
                    xx, yy = max(0, x-h), max(0, y-h)
                    if xx < len(sx) and yy < len(sy):
                        val = base + price + sx[xx] + sy[yy]
                        if val < best:
                            best, take = val, (xx, yy, h)
                if take is not None:
                    xx, yy, h = take
                    witness = tuple(must + only_x[:xx] + only_y[:yy] + both[:h])
    return best, witness


def _overlap(a, b, l, t, u):
    """Numbers of group items satisfying l <= b < t <= a < u, via rectangle sums."""
    x0, x1 = np.searchsorted(a, t), np.searchsorted(a, u)
    y0, y1 = np.searchsorted(b, l), np.searchsorted(b, t)
    z = np.zeros((len(a)+1, len(b)+1), dtype=np.int64)
    for x, y, delta in ((x0,y0,1), (x1,y0,-1), (x0,y1,-1), (x1,y1,1)):
        np.add.at(z, (x, y), delta)
    z.cumsum(axis=0, out=z)
    z.cumsum(axis=1, out=z)
    return z[:-1, :-1]


def exact_unit(l, t, u, d, k, *, observer=None):
    """Unit costs. Optionally pass cut costs to the reuse experiment."""
    l, t, u = map(np.asarray, (l, t, u))
    # Mixed signed and large unsigned Python integers can silently become
    # float64 under dtype inference, collapsing distinct weight classes.
    d = d if isinstance(d, np.ndarray) else np.asarray(d, dtype=object)
    n = len(t)
    if not 1 <= k <= n:
        raise ValueError("invalid k")
    if k == n:
        return 0
    top = np.sort(t)[::-1]
    selected = t >= top[k-1]
    def le(v, points):
        return np.searchsorted(np.sort(v), points, side="right")
    sep = np.arange(top[k], top[k-1])
    costs = le(l[selected], sep) + n-k-le(u[~selected], sep)
    best = int(costs.min())
    if observer is not None:
        observer.whole(selected, sep, costs)
    if not best:
        return 0
    for w in np.unique(d):
        group = d == w
        P, M = selected & ~group, ~selected & ~group
        r, size = k-int(P.sum()), int(group.sum())
        if r == 0 or r == size:
            continue
        lo, hi = int(t[M].max(initial=0)), int(t[P].min(initial=u.max()+1))
        L, T, U = l[group], t[group], u[group]
        if size <= n-size:
            a = np.unique(np.r_[T, U])
            b = np.unique(np.r_[T, L])-1
        else:
            # Equivalently, take a immediately below the lowest mandatory
            # winner's remaining lower endpoint and b at the highest mandatory
            # loser's upper endpoint. Include sentinels for empty groups.
            a = np.unique(np.r_[t[P], l[P], hi])-1
            b = np.unique(np.r_[t[M], u[M], lo])
        a = a[(a >= lo) & (a < hi) & (le(T, a) >= size-r)]
        b = b[(b >= lo) & (b < hi) & (le(T, b) <= size-r)]
        if not len(a) or not len(b):
            continue
        x = np.maximum(0, size-le(U, a)-r)
        y = np.maximum(0, r-size+le(L, b))
        left, right = le(l[P], a), int(M.sum())-le(u[M], b)
        # Block rows to bound peak memory for very large grids.
        for start in range(0, len(a), 512):
            block = slice(start, start+512)
            common = _overlap(a[block], b, L, T, U)
            saved = np.minimum(np.minimum(x[block,None], y), common)
            total = (x+left)[block,None] + (y+right) - saved
            total[a[block,None] < b] = n+1
            best = min(best, int(total.min()))
            if observer is not None:
                observer.grid(P, M, group, a[block], b, x[block], y, total)
    return best
