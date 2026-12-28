"""Check the separation results by enumerating raw scores and disclosure sets.

The endpoint oracle does not use cuts, group counts, the optimization routines
or the reduction proof. All assignments over {lower, realized, upper} suffice:
a possible winning set remains possible after pushing its unqueried members up
and its unqueried outsiders down. A completion is compatible with every subset
of the items on which it agrees with the realized scores.
"""
from collections import Counter
from itertools import product

import numpy as np

from certificate import to_ranks, two_sets_unit
from exact import exact_unit
from exact_sweep import exact_sweep
from hardness import cover_to_certificate


def oracle(L, t, U, d, k):
    n = len(t)
    full = (1 << n) - 1
    bit = np.arange(n)
    winner = sorted(range(n), key=lambda j: (-t[j], j))[:k]
    target = sum(d[j] for j in winner)
    topmask = sum(1 << j for j in winner)
    bad = np.zeros(1 << n, np.uint8)
    # The score arrays are small integers. The secondary key favors lower ids.
    triples = np.stack((L, t, U)).astype(np.int64)
    weights = np.asarray(d, np.int64)
    powers = 3 ** bit
    for start in range(0, 3**n, 32768):
        codes = np.arange(start, min(start+32768, 3**n))[:, None]
        values = triples[(codes // powers) % 3, bit]
        inside = np.argsort(values*n-bit, axis=1)[:, -k:]
        total = weights[inside].sum(axis=1)
        chosen = (1 << inside).sum(axis=1)
        match = ((values == t) << bit).sum(axis=1)
        flags = ((total < target).astype(np.uint8)
                 + 2*(total != target).astype(np.uint8)
                 + 4*(chosen != topmask).astype(np.uint8))
        np.bitwise_or.at(bad, match, flags)
    for i in range(n):
        pairs = bad.reshape(-1, 2, 1 << i)
        pairs[:, 0] |= pairs[:, 1]
    assert bad[full] == 0
    return bad, target


def pairings(left):
    if not left:
        yield ()
        return
    for j in range(1, len(left)):
        for tail in pairings(left[1:j]+left[j+1:]):
            yield ((left[0], left[j]),) + tail


def tiny():
    for n in (1, 2):
        for x, y in [(1, 2), (2, 1)]:
            for edges in pairings(tuple(range(2*n))):
                for h in product((x, y), repeat=n):
                    iv = [(*e,v) for e,v in zip(edges,h)]
                    demands = [range(1+sum(v for i,j,v in iv if i<g<=j))
                               for g in range(2*n+1)]
                    for need in product(*demands):
                        z = cover_to_certificate(iv, need, x, y)
                        yield iv, need, z


def optima(iv, need):
    """Enumerate all optimal covers on the original interval instance."""
    good = []
    for q in range(1 << len(iv)):
        if all(sum(v for j,(a,b,v) in enumerate(iv) if (q >> j)&1 and a<g<=b) >= r
               for g,r in enumerate(need)):
            good.append(q)
    best = min(q.bit_count() for q in good)
    return {q for q in good if q.bit_count() == best}


def expand(z, extra=0, strict=False):
    # Each increment of k adds two neutrals, preserving N = 2k.
    L,t,U,d = (z[q].tolist() for q in "ltud")
    k = z["k"]
    if extra:
        for r in range(2*extra):
            L.append(-2*extra+r)
            t.append(z["G"] - z["neutral"] + (r+1)/(2*extra+1))
            U.append(z["G"]+r+1)
            d.append(0)
        k += extra
        L,t,U,_ = to_ranks(L,t,U)
    if strict:
        L, t, U = ([3*v+shift for v in arr]
                   for arr,shift in ((L,-1),(t,0),(U,1)))
        assert all(a < b < c for a,b,c in zip(L,t,U))
        assert len(set(L+t+U)) == 3*len(d)
    return L,t,U,d,k


def check_small(iv, need, z, extra=0, strict=False):
    L,t,U,d,k = expand(z, extra, strict)
    n = len(iv)
    assert len(d) == 2*k
    neutral = sum(1 << j for j,v in enumerate(d) if v == 0)
    assert neutral.bit_count() == 2*k - sum(v != 0 for v in d)
    # Also test translation and positive scaling, with a nonzero target.
    if strict:
        d = [3*v-7 for v in d]
    bad, target = oracle(L,t,U,d,k)
    assert target == (-7*k if strict else 0)
    want = optima(iv,need)
    tau = min(want).bit_count()
    lower = set()
    for q, b in enumerate(bad.tolist()):
        cnt = (q & neutral).bit_count()
        assert (b & 2 == 0) == (cnt >= k)
        assert (b & 4 == 0) == ((q & neutral) == neutral)
        if b & 1 == 0 and q.bit_count() <= tau:
            lower.add(q)
    assert lower == want and tau <= n <= k//2
    assert all((q & neutral) == 0 for q in lower)
    return len(bad), 3**len(d)


def lists(k):
    # A = {anchor, p} plus k-2 shared items. B = {bottom, m} plus those same items.
    n = 2*k
    a = {0,2} | set(range(4,k+2))
    b = {1,3} | set(range(4,k+2))
    assert len(a) == len(b) == k and len(a & b) == k-2
    d = [int(i in a)-int(i in b) for i in range(n)]
    L,t,U = map(list,zip(*([(11,12,13),(-1,0,1),(3,7,8),(4,5,6)]+[(2,9,10)]*(n-4))))
    bad,target = oracle(L,t,U,d,k)
    assert target == 1
    for q, flags in enumerate(bad.tolist()):
        count = (q >> 4).bit_count()
        assert (flags & 1 == 0) == (bool(q & 4) or count >= k-1)
        assert (flags & 2 == 0) == (count >= k-1)
        assert (flags & 4 == 0) == (count == n-4)
    l,t,u,G = to_ranks(L,t,U)
    assert two_sets_unit(l,t,u,G,d,k,1) == 1
    assert exact_unit(l,t,u,d,k) == k-1
    return len(bad), 3**n


def crosscheck(z, extra, strict):
    L,t,U,d,k = expand(z, extra, strict)
    l,t,u,G = to_ranks(L,t,U)
    assert len(d)==2*k and all(0 <= a <= b <= c for a,b,c in zip(l,t,u))
    assert len([v for v in d if v==0]) > k
    assert exact_unit(l,t,u,d,k) == k
    val, ids = exact_sweep(l,t,u,d,k)
    assert val == len(set(ids)) == k and all(d[i]==0 for i in ids)
    # A separate order-statistic test for certainty of the entire set.
    winners = sorted(range(len(d)), key=t.__getitem__, reverse=True)[:k]
    sep = range(max(v for i,v in enumerate(t) if i not in winners), min(t[i] for i in winners))
    whole = min(sum((a<=c if s>c else e>c) for a,s,e in zip(l,t,u)) for c in sep)
    assert whole == d.count(0)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    report = Counter()
    for iv,need,z in tiny():
        crosscheck(z,0,False)
        crosscheck(z,2,True)
        report["base"] += 1
        if len(z["d"]) <= 10:
            for extra,strict in [(0,False), (int(len(z["d"])==8),True)]:
                masks,assignments = check_small(iv,need,z,extra,strict)
                report["oracle"] += 1
                report["masks"] += masks
                report["assignments"] += assignments
    print("reduction: original instances",report["base"],"plus one expanded strict copy each")
    print("reduction: complete score oracle on",report["oracle"],"instances,",
          report["masks"],"query sets,",report["assignments"],"score triples grid points")
    totals = [lists(k) for k in range(4,8)]
    print("two equal-size lists: k = 4,5,6,7,",sum(v for v,_ in totals),"query sets,",
          sum(v for _,v in totals),"score triples grid points")
    print("all checks passed")
