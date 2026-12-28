"""Combinatorial recheck of the solver-dependent containment decisions.

For a nonzero variable weight, start by allowing the entire family union.
If its optimum already exceeds the budget, no subset works. Otherwise omit
one item at a time to meet class and total caps. Inside a class, an omitted
interval can be chosen inclusion-minimal by exchange. This step discards
no feasible solution. The search can be exponential. No timeout gives a
negative answer.
"""
from collections import Counter
from functools import lru_cache
import json
from multiprocessing import Pool
import sys

import numpy as np

from certificate import two_sets_unit
from example import ROOT, K, ranks, load
from refine_reuse import Families, rank_quota


def decide(l,t,u,G,d,k,v,base,options):
    calls = 0
    # Try families with fewer compulsory omissions first.
    def omissions(option):
        _,parts,caps,budget,sign = option
        return sum(int(p.sum()) for p,c in zip(parts,caps) if c) - budget if sign else 0
    for forced,parts,caps,budget,sign in sorted(options,key=omissions):
        def works(allowed, quota=None):
            nonlocal calls
            calls += 1
            cost = two_sets_unit(l,t,u,G,d,k,v,allowed=allowed,neutral_quota=quota)
            assert cost >= base
            return cost == base

        if not budget:
            if works(forced):
                return "yes", calls
            continue
        if not sign:
            if works(forced | np.logical_or.reduce(parts), rank_quota(parts,caps,budget)):
                return "yes", calls
            continue
        start,end = (l,t) if sign == 1 else (t,u)
        groups = tuple(tuple(np.flatnonzero(p).tolist()) if cap else ()
                       for p,cap in zip(parts,caps))

        def minimal(ids):
            # Sort by decreasing start and increasing end. Equal intervals
            # prefer keeping the smaller index.
            best = G + 1
            for i in sorted(ids,key=lambda i:(-start[i],end[i],-i)):
                if end[i] < best:
                    yield i
                    best = end[i]

        @lru_cache(None)
        def search(remaining):
            allowed = forced.copy()
            for ids in remaining:
                if ids:
                    allowed[list(ids)] = True
            if not works(allowed):
                return False
            choices = [(j,tuple(minimal(ids))) for j,ids in enumerate(remaining)
                       if len(ids) > caps[j]]
            if choices:
                choices = [min(choices,key=lambda z:len(z[1]))]
            elif sum(map(len,remaining)) <= budget:
                return True
            else:
                choices = [(j,tuple(minimal(ids))) for j,ids in enumerate(remaining)]
            for j,omit in choices:
                for i in omit:
                    updated = list(remaining)
                    updated[j] = tuple(h for h in remaining[j] if h!=i)
                    if search(tuple(updated)):
                        return True
            return False

        found = search(groups)
        search.cache_clear()
        if found:
            return "yes", calls
    return "no", calls


def check(job):
    index,row,key = job
    z = load(row["scorer"])
    i = row["request"]
    p, = np.flatnonzero(z["part"]==row["part"])
    l,t,u,G = ranks(z["L"][i,:,p],z["S"][i],z["U"][i,:,p])
    mem = (z["rank"][:,i]<K).astype(int)
    d = mem[row["a"]]-mem[row["b"]]
    top = t >= np.sort(t)[-K]
    if d[top].sum()<0:
        d = -d
    assert d[top].sum()==row["D"]
    options = Families(l,t,u,row["equality"]).find(d,K)
    v = row["D"] if key == "lower" else 1
    base = row[key]["base"]
    assert two_sets_unit(l,t,u,G,d,K,v) == base
    result,calls = decide(l,t,u,G,d,K,v,base,options)
    assert result == row[key]["status"], (index,key,result)
    return index,key,result,calls


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    rows = json.loads((ROOT/"results"/"reuse_after_refinement.json").read_text())
    jobs = [(i,r,key) for i,r in enumerate(rows) for key in ("lower","sign")
            if r.get(key,{}).get("integer_program")]
    counts = Counter()
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        for index,key,status,calls in pool.imap_unordered(check,jobs):
            counts[key,status] += 1
            print(index,key,status,calls,flush=True)
    print("Combinatorial decisions",len(jobs),sorted(counts.items()),"all agree.")
