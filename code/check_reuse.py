"""Exhaustive references for the containment test. Fixed random instances."""
from collections import Counter
from multiprocessing import Pool
from random import Random
import sys
import numpy as np

from brute import dmin, masks, instance, value
from certificate import to_ranks, two_sets_unit, INF
from reuse import Support, verdict
from refine_reuse import Families, refine
from check_reuse_remaining import decide
from finish_reuse import feasible


def check(seed):
    counts = Counter()
    rng = Random(seed)
    for case in range(500):
        n = rng.randint(1,8)
        k = rng.randint(1,n)
        l,t,u,G = to_ranks(*instance(rng,n))
        d = rng.choices([-1,0,0,1], k=n)
        if value(t,d,k)<0:
            d = [-v for v in d]
        D = value(t,d,k)
        low = dmin(l,t,u,d,k)
        high = -dmin(l,t,u,[-v for v in d],k)
        masks_ = masks(n)
        size = masks_.sum(axis=1)
        valid = (low==D) & (high==D)
        target = int(size[valid].min())
        opt = masks_[valid & (size==target)]
        E,U = Support(l,t,u,target).solve(d,k)
        families = Families(l,t,u,target).find(d,k)
        assert (E==opt).all(axis=1).any()
        assert np.array_equal(U,opt.any(axis=0))
        counts["instances"] += 1
        counts["query masks"] += 1 << n
        counts["multiple optima"] += int(len(opt)>1)
        for v in {D,1 if D else 0,rng.randint(-k,D)}:
            good = low >= v
            base = int(size[good].min())
            assert two_sets_unit(l,t,u,G,d,k,v) == base
            for allowed in (E,U,rng.choice(masks_)):
                ok = good & np.all(~masks_ | allowed,axis=1)
                expected = int(size[ok].min()) if ok.any() else INF
                assert two_sets_unit(l,t,u,G,d,k,v,allowed=allowed) == expected
                counts["restricted comparisons"] += 1
            result = verdict(l,t,u,G,d,k,v,base,E,U)
            minimal = masks_[good & (size==base)]
            nested = bool(np.all(~minimal[:,None,:] | opt[None,:,:],axis=2).any())
            complete, trials = refine(l,t,u,G,d,k,v,base,families,limit=None)
            assert (complete=="yes") == nested, (d,l,t,u,k,v,base,complete,nested)
            counts["refined "+complete] += 1
            branch, _ = decide(l,t,u,G,d,k,v,base,families)
            assert (branch=="yes") == nested, (d,l,t,u,k,v,base,branch,nested)
            counts["branch "+branch] += 1
            if result["status"] != "unresolved":
                assert (result["status"] == "yes") == nested
            if seed < 7204 or result["status"] == "unresolved":
                results = set()
                for family in families:
                    args = (np.asarray(l),np.asarray(t),np.asarray(u),G,
                            np.asarray(d),k,v,base,family)
                    status = feasible(*args)
                    assert status in ("yes","no")
                    assert feasible(*args,split=True)==status
                    results.add(status)
                assert ("yes" in results) == nested, (l,t,u,d,k,v,base,nested,results)
                counts["IP comparisons"] += 1
            counts[result["status"]] += 1
    return counts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        counts = sum(pool.map(check,range(7200,7240)),Counter())
    for name in sorted(counts):
        print(name,counts[name])
    print("all checks passed")
