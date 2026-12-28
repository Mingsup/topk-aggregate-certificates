"""Test co-occurrence within each minimum equality disclosure family.

Run after reuse.py. Each optimum cut pair yields three disjoint classes,
a quota on each class, and a total quota. On neutral classes optimize by
ranks. For items of one sign enumerate undominated choices with a work
limit: if interrupted, never infer nonexistence.
"""
from collections import Counter
from itertools import groupby
from multiprocessing import Pool
import json
import sys

import numpy as np

from certificate import two_sets_unit
from example import ROOT, K, ranks, load
from reuse import Support
from exact import exact_unit


class Families(Support):
    def __init__(self,l,t,u,target):
        super().__init__(l,t,u,target)
        self.options = []

    def whole(self, top, cuts, costs):
        for c in cuts[costs == self.target]:
            self.options.append((np.where(top,self.l<=c,self.u>c), (), (), 0, 0))

    def grid(self,P,M,g,aa,bb,xx,yy,total):
        for i,j in np.argwhere(total == self.target):
            a,b,x,y = aa[i],bb[j],int(xx[i]),int(yy[j])
            forced = (P & (self.l <= a)) | (M & (self.u > b))
            drop = g & (self.t <= a) & (a < self.u)
            lift = g & (self.l <= b) & (b < self.t)
            both = drop & lift
            saved = min(x,y,int(both.sum()))
            parts = (drop & ~lift,lift & ~drop,both)
            caps = (x-saved,y-saved,int(both.sum()))
            budget = x+y-saved
            assert forced.sum()+budget == self.target
            self.options.append((forced,parts,caps,budget,int(self.d[g][0])))

    def find(self,d,k):
        self.d = np.asarray(d)
        assert exact_unit(self.l,self.t,self.u,d,k,observer=self) == self.target
        if not self.target:
            return [(self.union,(),(),0,0)]
        assert self.options
        return self.options


def rank_quota(parts,caps,budget):
    """Replace neutral counts by truncated partition ranks at each pair of ends."""
    def apply(T):
        J = T.J
        L = np.zeros(J,dtype=int)
        R = np.zeros(J,dtype=int)
        common = np.zeros((J,J),dtype=int)
        union = np.zeros_like(common)
        def line(a,b):
            return np.cumsum(np.bincount(a,minlength=J+1)-np.bincount(b,minlength=J+1))[:J]
        for group,cap in zip(parts,caps):
            if not cap:
                continue
            use = group[T.idZ]
            a,b,c,d = (v[use] for v in (T.a0,T.a1,T.b0,T.b1))
            left,right = line(a,b),line(c,d)
            diff = np.zeros((J+1,J+1),dtype=int)
            for x,y,delta in ((a,c,1),(a,d,-1),(b,c,-1),(b,d,1)):
                np.add.at(diff,(x,y),delta)
            both = diff.cumsum(0).cumsum(1)[:J,:J]
            L += np.minimum(left,cap)
            R += np.minimum(right,cap)
            common += np.minimum(both,cap)
            union += np.minimum(left[:,None]+right-both,cap)
        T.zl = np.minimum(L,budget).tolist()
        T.zh = np.minimum(R,budget).tolist()
        T.both = np.minimum(common,budget).tolist()
        T.union = np.minimum(union,budget)
    return apply


def undominated(ids, count, start, end):
    """Prefer a superset of a useful gain interval. Equal ranges favor lower ids."""
    order = sorted(ids,key=lambda i:(start[i],-end[i],i))
    stops = [end[i] for i in order]
    def visit(j,remaining,blocked):
        if not remaining:
            yield ()
            return
        if remaining > len(order)-j:
            return
        # Earlier skipped intervals start no later. Selecting an interval
        # ending no later than one of them is unnecessary by exchange.
        if stops[j] > blocked:
            for rest in visit(j+1,remaining-1,blocked):
                yield (order[j],)+rest
        if remaining < len(order)-j:
            yield from visit(j+1,remaining,max(blocked,stops[j]))
    yield from visit(0,count,-1)


def signed_masks(forced,parts,caps,budget,sign,l,t,u):
    start,end = (l,t) if sign==1 else (t,u)
    groups = [np.flatnonzero(v).tolist() for v in parts]
    x,y,z = (min(len(a),c) for a,c in zip(groups,caps))
    for h in range(min(z,budget),max(0,budget-x-y)-1,-1):
        for i in range(max(0,budget-h-y),min(x,budget-h)+1):
            for A in undominated(groups[0],i,start,end):
                for B in undominated(groups[1],budget-h-i,start,end):
                    for C in undominated(groups[2],h,start,end):
                        allowed = forced.copy()
                        allowed[list(A+B+C)] = True
                        yield allowed


def refine(l,t,u,G,d,k,v,base,options,limit=300):
    """For each family minimize one-sided cost over subsets of an equality optimum."""
    tried = 0
    for forced,parts,caps,budget,sign in sorted(options,key=lambda f:abs(f[-1])):
        if not budget:
            trials = [(forced,None)]
        elif sign == 0:
            allowed = forced | np.logical_or.reduce(parts)
            trials = [(allowed,rank_quota(parts,caps,budget))]
        else:
            trials = ((m,None) for m in signed_masks(forced,parts,caps,budget,sign,l,t,u))
        seen = False
        for mask,quota in trials:
            if tried == limit:
                return "unresolved", tried
            tried += 1
            seen = True
            cost = two_sets_unit(l,t,u,G,d,k,v,allowed=mask,neutral_quota=quota)
            assert base <= cost < float("inf")
            if cost == base:
                return "yes", tried
        assert seen
    return "no", tried


def work(job):
    row,limit = job
    z = load(row["scorer"])
    i = row["request"]
    p, = np.flatnonzero(z["part"]==row["part"])
    l,t,u,G = ranks(z["L"][i,:,p],z["S"][i],z["U"][i,:,p])
    mem = (z["rank"][:,i]<K).astype(int)
    d = mem[row["a"]]-mem[row["b"]]
    top = t >= np.sort(t)[-K]
    if d[top].sum()<0:
        d = -d
    assert d[top].sum() == row["D"]
    options = Families(l,t,u,row["equality"]).find(d,K)
    changes = {}
    for key,v in (("lower",row["D"]),("sign",1)):
        if key in row and row[key]["status"]=="unresolved":
            changes[key] = refine(l,t,u,G,d,K,v,row[key]["base"],options,limit)
    return changes


def summarize(rows):
    for key in ("lower","sign"):
        for group in [None]+sorted({(r["scorer"],r["part"]) for r in rows}):
            z = [r[key] for r in rows if key in r and (not group or (r["scorer"],r["part"])==group)]
            print(key,group or "total",len(z),dict(Counter(t["status"] for t in z)),
                  "free",sum(t["base"]==0 for t in z),
                  "max trials",max(t.get("trials",0) for t in z))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    rows = json.loads((ROOT/"results"/"reuse.json").read_text())
    selected = [r for r in rows if any(r.get(s,{}).get("status")=="unresolved" for s in ("lower","sign"))]
    limit = int(sys.argv[2]) if len(sys.argv)>2 else 300
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        for r,changes in zip(selected,pool.imap(work,[(r,limit) for r in selected])):
            for key,(status,trials) in changes.items():
                r[key].update(status=status,trials=trials)
    summarize(rows)
    (ROOT/"results"/"reuse_refined.json").write_text(json.dumps(rows),encoding="utf-8")
