"""Resolve remaining containment tests by feasibility on whole one-sided cells.

For each optimum equality family, a subcertificate extends to an equality
optimum iff it uses only available items and respects the three class
quotas and their sum cap. Use one binary per item, with at most three
auxiliary binaries per cell. We independently verify every positive answer.
"""
import sys
import json
from multiprocessing import Pool
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

from certificate import Cells, side
from refine_reuse import Families, summarize
from example import ROOT,K,ranks,load
from hardness import least


def feasible(l,t,u,G,d,k,v,base,family,seconds=60,split=False,region=None):
    forced,parts,caps,budget,sign = family
    eligible = forced.copy()
    for p,cap in zip(parts,caps):
        if cap and budget:
            eligible |= p
    T = Cells(l,t,u,G,d,k,v,allowed=eligible)
    if split:
        # Necessary conditions for a middle run [x,y). Enumerate one end
        # explicitly, using independent bounds before applying class quotas.
        J = T.J
        left = [side(T.low[x],sum(a<x<=b for a,b in T.P),T.zl[x]) for x in range(J)]
        right = [side(T.high[y],sum(a<=y<b for a,b in T.M),T.zh[y]) for y in range(J)] + [0]
        last_bad = -1
        status = "no"
        for y in range(1,J+1):
            if T.mid[y-1] > sum(a<y<=b for a,b in T.P+T.M):
                last_bad = y-1
            if right[y] > base:
                continue
            starts = [x for x in range(last_bad+1,y)
                      if left[x] <= base and left[x]+right[y]-(T.both[x][y] if y<J else 0)<=base]
            if starts:
                ans = feasible(l,t,u,G,d,k,v,base,family,seconds,
                               region=(min(starts),max(starts),y))
                if ans == "yes":
                    return ans
                if ans != "no":
                    status = "unresolved"
        return status
    # Compress identical query contributions within each quota class.
    by_type = {}
    for j in np.flatnonzero(eligible):
        color = next((h for h,p in enumerate(parts) if p[j]),-1)
        a,b,c = (int(np.searchsorted(T.first,r)) for r in (l[j],t[j],u[j]))
        key = (color,int(d[j]),a,b,c)
        by_type.setdefault(key,[]).append(j)
    items = list(by_type.values())
    limits = [len(group) for group in items]
    index = np.asarray([group[0] for group in items],dtype=int)
    ll,tt,uu,dd = (x[index] for x in (l,t,u,d))
    nr = len(index)
    ri,ci,data,lb = [],[],[],[]
    def row(cols,weights,bound):
        ri.extend([len(lb)]*len(cols))
        ci.extend(cols)
        data.extend(weights)
        lb.append(bound)
    row(range(nr),[-1]*nr,-base)
    if parts:
        for p,cap in list(zip(parts,caps))+[(~forced,budget)]:
            nz = np.flatnonzero(p[index])
            if sum(limits[j] for j in nz)>cap:
                row(nz,[-1]*len(nz),-cap)
    for j,first in enumerate(T.first):
        last = T.first[j+1]-1 if j+1 < T.J else G
        deficits = (T.low[j+1] if j+1<T.J else max(0,k+v), T.mid[j], T.high[j])
        active_weights = (0,1,2)
        if region is not None:
            lo,hi,y = region
            if j < lo-1 or j > y:
                continue  # by monotonicity of the prefix and suffix conditions
            active_weights = (2,) if j==y else (0,) if j<lo else (1,) if j>=hi else (0,1)
        if any(deficits[h]==0 for h in active_weights):
            continue
        gains = (((ll<=last)&(last<tt))*(1+dd),
                 ((dd==1)&(ll<=first)&(first<tt)) | ((dd==-1)&(tt<=first)&(first<uu)),
                 ((tt<=first)&(first<uu))*(1-dd))
        choices = []
        for h in active_weights:
            deficit,gain = deficits[h],gains[h]
            idx = np.flatnonzero(gain)
            if sum(int(gain[h])*limits[h] for h in idx)<deficit:
                continue
            choices.append((idx,gain[idx].astype(int),int(deficit)))
        if not choices:
            return "no"
        if len(choices)==1:
            row(*choices[0])
        else:
            active = []
            for ix,gain,need in choices:
                active.append(len(limits))
                limits.append(1)
                row([*ix,active[-1]],[*gain,-need],0)
            row(active,[1]*len(active),1)
    if not limits:
        return "yes" if base==0 else "no"
    A = coo_matrix((data,(ri,ci)),shape=(len(lb),len(limits))).tocsc()
    result = milp(np.zeros(len(limits)),integrality=np.ones(len(limits)),
                  bounds=Bounds(0,limits),constraints=LinearConstraint(A,lb,np.inf),
                  options=dict(time_limit=seconds,mip_rel_gap=0))
    if result.status == 2:
        return "no"
    if result.x is None:
        return "unresolved"
    rounded = np.rint(result.x).astype(int)
    if not (np.all(rounded>=0) and np.all(rounded<=limits) and np.all(A@rounded>=lb)):
        return "unresolved"
    chosen = np.zeros(len(t),bool)
    for group,cnt in zip(items,rounded[:nr]):
        chosen[group[:cnt]] = True
    assert int(chosen.sum()) == base and not (chosen & ~eligible).any()
    assert all((chosen & p).sum()<=cap for p,cap in zip(parts,caps))
    assert (chosen & ~forced).sum()<=budget
    assert least(np.where(chosen,t,l),np.where(chosen,t,u),d,k,G)>=v
    # Construct the full optimum disclosure and verify both bounds as well.
    full = chosen | forced
    left = budget - int((chosen & ~forced).sum())
    for p,cap in zip(parts,caps):
        ids = np.flatnonzero(p & ~full)[:min(left,cap-int((p & full).sum()))]
        full[ids] = True
        left -= len(ids)
    assert not left and full.sum()==forced.sum()+budget
    L,U = np.where(full,t,l),np.where(full,t,u)
    target = int(d[np.argsort(t)[-k:]].sum())
    assert least(L,U,d,k,G)==target and least(L,U,-d,k,G)==-target
    return "yes"


def work(job):
    row,split = job
    z = load(row["scorer"])
    i = row["request"]
    p, = np.flatnonzero(z["part"]==row["part"])
    l,t,u,G = ranks(z["L"][i,:,p],z["S"][i],z["U"][i,:,p])
    mem = (z["rank"][:,i]<K).astype(int)
    d = mem[row["a"]]-mem[row["b"]]
    if d[t>=np.sort(t)[-K]].sum()<0:
        d = -d
    options = Families(l,t,u,row["equality"]).find(d,K)
    results = {}
    for key,v in (("lower",row["D"]),("sign",1)):
        if key in row and row[key]["status"]=="unresolved":
            answers = []
            for family in options:
                answers.append(feasible(l,t,u,G,d,K,v,row[key]["base"],family,split=split))
                if answers[-1]=="yes":
                    break
            results[key] = "yes" if "yes" in answers else "no" if set(answers)=={"no"} else "unresolved"
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    # By default solve every case that the union screen could not decide.
    after_refinement = "--after-refinement" in sys.argv
    source = "reuse_refined.json" if after_refinement else "reuse.json"
    dest = "reuse_after_refinement.json" if after_refinement else "reuse_final.json"
    split = "--split" in sys.argv
    if split:
        source, dest = "reuse_final.json", "reuse_split.json"
    rows = json.loads((ROOT/"results"/source).read_text())
    selected = [r for r in rows if any(r.get(s,{}).get("status")=="unresolved" for s in ("lower","sign"))]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        for r,changes in zip(selected,pool.imap(work,[(r,split) for r in selected])):
            for key,status in changes.items():
                r[key].update(status=status, integer_program=True)
    summarize(rows)
    (ROOT/"results"/dest).write_text(json.dumps(rows),encoding="utf-8")
