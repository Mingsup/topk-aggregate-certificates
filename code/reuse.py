"""Can a minimum equality proof contain a minimum one-sided proof?

The candidate masks are one optimal equality disclosure E and the union U
of every optimal equality disclosure. The restricted optima satisfy
OPT <= OPT(U) <= min_{E' optimal} OPT(E') <= OPT(E). For this existence
question, equality on the right with OPT suffices for yes, a strict gap on
the left suffices for no. All remaining cases are reported as unresolved.
"""
from collections import Counter
from itertools import groupby
import json
from multiprocessing import Pool
import sys

import numpy as np

from certificate import two_sets_unit
from exact import exact_unit
from example import ROOT, K, load, ranks


class Support:
    def __init__(self, l, t, u, target):
        self.l, self.t, self.u = (np.asarray(v) for v in (l,t,u))
        self.target = target
        self.union = np.zeros(len(t), bool)
        self.first = None if target else self.union.copy()

    def whole(self, top, cuts, costs):
        # A minimum whole-set solution is also an equality optimum only
        # when the two optimal costs agree.
        for c in cuts[costs == self.target]:
            forced = np.where(top, self.l <= c, self.u > c)
            self.union |= forced
            if self.first is None:
                self.first = forced

    def grid(self, P, M, group, aa, bb, xx, yy, total):
        if not self.target:
            return
        for i,j in np.argwhere(total == self.target):
            a,b,x,y = aa[i],bb[j],int(xx[i]),int(yy[j])
            forced = (P & (self.l <= a)) | (M & (self.u > b))
            drop = group & (self.t <= a) & (a < self.u)
            lift = group & (self.l <= b) & (b < self.t)
            both = drop & lift
            count = int(both.sum())
            saved = min(x,y,count)
            self.union |= forced
            if x or y:
                self.union |= both
            if x > saved:
                self.union |= drop & ~lift
            if y > saved:
                self.union |= lift & ~drop
            if self.first is None:
                # Maximize the number serving both, then break ties by item id.
                h = min(count,max(x,y))
                self.first = forced.copy()
                for mask,take in ((both,h), (drop & ~lift,max(0,x-h)),
                                  (lift & ~drop,max(0,y-h))):
                    self.first[np.flatnonzero(mask)[:take]] = True

    def solve(self, d, k):
        assert exact_unit(self.l,self.t,self.u,d,k,observer=self) == self.target
        assert self.first is not None and self.first.sum() == self.target
        assert np.all(~self.first | self.union)
        return self.first, self.union


def verdict(l,t,u,G,d,k,v,base,E,U):
    if base == 0:
        return dict(status="yes", first=0, union=0)
    first = two_sets_unit(l,t,u,G,d,k,v,allowed=E)
    assert base <= first <= E.sum()
    if first == base:
        return dict(status="yes",first=int(first),union=int(base))
    union = first if np.array_equal(E,U) else two_sets_unit(l,t,u,G,d,k,v,allowed=U)
    assert base <= union <= first
    return dict(status="no" if union>base else "unresolved",first=int(first),union=int(union))


def batch(rows):
    z = load(rows[0]["scorer"])
    i = rows[0]["request"]
    part, = np.flatnonzero(z["part"] == rows[0]["part"])
    l,t,u,G = ranks(z["L"][i,:,part],z["S"][i],z["U"][i,:,part])
    mem = (z["rank"][:,i] < K).astype(int)
    top = t >= np.sort(t)[-K]
    output = []
    for row in rows:
        d = mem[row["a"]]-mem[row["b"]]
        if d[top].sum() < 0:
            d = -d
        assert d[top].sum() == row["D"]
        E,U = Support(l,t,u,row["equality"]).solve(d,K)
        record = {key:row[key] for key in ("scorer","request","part","a","b","D","equality")}
        record.update(union_size=int(U.sum()))
        for key,v in (("lower",row["D"]),("sign",1)):
            if row[key] is None:
                continue
            result = verdict(l,t,u,G,d,K,v,row[key],E,U)
            record[key] = dict(result, base=row[key])
        output.append(record)
    return output


def report(rows):
    print("settings",len(rows),"unique equality optimum",sum(r["union_size"]==r["equality"] for r in rows))
    for key in ("lower","sign"):
        for group in [None]+sorted({(r["scorer"],r["part"]) for r in rows}):
            z = [r[key] for r in rows if key in r and (not group or (r["scorer"],r["part"])==group)]
            print(key,group or "total",len(z),dict(Counter(t["status"] for t in z)),
                  "free",sum(t["base"]==0 for t in z),
                  "largest certified penalty",max(t["union"]-t["base"] for t in z))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    rows = json.loads((ROOT/"results"/"example.json").read_text())["pairs"]
    assert len(rows)==4200
    chunks = []
    for _, group in groupby(rows,key=lambda r:(r["scorer"],r["request"],r["part"])):
        z = list(group)
        chunks.extend(z[i:i+4] for i in range(0,len(z),4))
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        out = [r for block in pool.imap(batch,chunks) for r in block]
    assert len(out)==4200
    report(out)
    (ROOT/"results"/"reuse.json").write_text(json.dumps(out),encoding="utf-8")
