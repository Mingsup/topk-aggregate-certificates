"""Check the equal-length list construction for fixed hit multipliers.

Test every core disclosure set with several patterns of neutral disclosures.
The reference evaluates the feasible prefixes before and after padding.
"""
from itertools import product
import random
import numpy as np

from check_hard import rand_cover
from hardness import cover_to_certificate, least


def check(x,y):
    rng = random.Random(27120 + 100*x + y)
    total = 0
    for n in range(1,5):
        for _ in range(20):
            iv,need = rand_cover(rng,n,x,y)
            ins = cover_to_certificate(iv,[max(0,z) for z in need],x,y)
            l,t,u,d,g,k = (ins[z] for z in ("l","t","u","d","G","k"))
            m = k+x+y
            a,b = set(np.flatnonzero(d==y)),set(np.flatnonzero(d==-x))
            N = len(d)
            a.update(range(N,N+x))
            b.update(range(N+x,N+x+y))
            end = N+x+y
            split = end+m-len(a)
            last = split+m-len(b)
            a.update(range(end,split))
            b.update(range(split,last))
            assert len(a)==len(b)==m and a.isdisjoint(b)
            pad = last-end
            def extend(v):
                return np.r_[v+pad,np.arange(g+pad+1,g+pad+x+y+1),np.arange(1,pad+1)]
            w = np.array([y*(i in a)-x*(i in b) for i in range(last)])
            assert np.array_equal(w[:N],d)
            T = set(np.argsort(extend(t))[-m:])
            assert (len(T&a),len(T&b)) == (x,y)
            for mask in product([False,True],repeat=n):
                for z in sorted({0,1,k-1,k,ins["neutral"]}):
                    q = np.zeros(N,dtype=bool)
                    q[:n] = mask
                    q[n:n+z] = True
                    lo,hi = np.where(q,t,l),np.where(q,t,u)
                    old = least(lo,hi,d,k,g)
                    new = least(extend(lo),extend(hi),w,m,g+pad+x+y)
                    assert old == new
                    total += 1
    print(f"{x}/{y}: 80 instances, {total} query patterns agree")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for x,y in ((2,1),(1,2),(19,20),(20,19)):
        check(x,y)
