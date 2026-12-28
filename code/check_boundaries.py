"""Deterministic regressions for ties, large costs and adversarial equality cases."""
from fractions import Fraction
from random import Random
import numpy as np
import certificate as C
from example import ranks
from exact import exact_certificate, exact_unit
from exact_sweep import exact_sweep
from check_exact import check


def boundary():
    checks = 0
    for x in (0, Fraction(2, 7), 10**12, 10**400):
        # Either a single drop or a single lift is necessary and sufficient.
        for lo, val, hi, cost in [([0,1], [2,1], [2,1], [x,0]),
                                  ([1,0], [1,0], [1,2], [0,x])]:
            l, t, u, G = C.to_ranks(lo,val,hi)
            assert C.one_set(l,t,u,G,[1,0],1,1,cost) == x
            assert C.one_set_exact(l,t,u,G,[1,0],1,1,cost) == x
            assert C.two_sets(l,t,u,G,[1,-1],1,1,cost) == x
            assert C.many_requests([{0:0,1:x,2:C.INF},{1:x}],2) == 2*x
            check((lo,val,hi,[1,-1],1,cost), True)
            checks += 1
    for n in range(1,8):
        lo, val, hi = [0]*n, [0]*n, [1]*n
        l, t, u, G = C.to_ranks(lo,val,hi)
        assert t == sorted(t,reverse=True)
        assert all(np.array_equal(a,b) for a,b in zip((l,t,u,G),ranks(lo,val,hi)))
        for k in range(1,n+1):
            check((lo,val,hi,list(range(n)),k,[10**400]*n), True)
            checks += 1
    check(([0,0,-1],[0,0,-1],[1,1,-1],[2**63,2**63+1,-1],1,[3,4,5]), True)
    # For k=1 the lower bound is free while equality requires all n queries.
    for n in (1,2,8,32):
        l,t,u,G = C.to_ranks([0]*n+[1],[0]*n+[1],[2]*n+[1])
        assert C.one_set(l,t,u,G,[1]*n+[0],1,0) == 0
        assert exact_sweep(l,t,u,[1]*n+[0],1)[0] == n
        assert exact_unit(l,t,u,[1]*n+[0],1) == n
        checks += 1
    print("boundary cases:", checks+1, "passed")


def larger():
    rng = Random(2626)
    for count in range(2000):
        n = rng.randint(9, 60)
        k = rng.randint(1,n-1)
        bound = rng.choice((3,n,4*n))
        lo, val, hi = map(list,zip(*(sorted(rng.choices(range(bound),k=3)) for _ in range(n))))
        l,t,u,G = C.to_ranks(lo,val,hi)
        assert all(np.array_equal(a,b) for a,b in zip((l,t,u,G),ranks(lo,val,hi)))
        d = rng.choices([0,0,0,0,1,2,-3], k=n)
        cost = [rng.choice([0, 3, 3, 4, Fraction(5,3), 10**12]) for _ in d]
        if count % 3 == 0:
            cost = [1]*n
        got, ids = exact_sweep(l,t,u,d,k,cost)
        assert got == sum(cost[i] for i in ids) == exact_certificate(l,t,u,d,k,cost)[0]
        if count % 3 == 0:
            assert got == exact_unit(l,t,u,d,k)
        L,U = list(l),list(u)
        for i in ids:
            L[i] = U[i] = t[i]
        D = sum(d[i] for i in sorted(range(n), key=t.__getitem__, reverse=True)[:k])
        assert C.theorem1(L,U,d,k,D,G,set(d))
        assert C.theorem1(L,U,[-v for v in d],k,-D,G,{-v for v in d})
    print("larger cases (9 to 60 items), cubic vs sweep and both signs:", count+1, "passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    boundary()
    larger()
