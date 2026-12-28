"""Audit the archived 25-user example, including sensitivity to the legacy tie offset.

Adding the offset back in float64 is a sensitivity check, not an exact recovery
of pre-export model scores. Only changed rank grids need a new optimization.
"""
from collections import Counter
from multiprocessing import Pool
import json
import sys
import numpy as np
import example as E


def without_offset(job):
    who, p, i = job
    z = E.load(who)
    offset = 1e-13 * np.arange(z["S"].shape[1])
    # E.request reads views of these arrays, restore them before the next job.
    views = [z["L"][i,:,p], z["S"][i], z["U"][i,:,p]]
    old = [x.copy() for x in views]
    try:
        for v in views:
            v += offset
        return E.request((who,p,i,0,1))
    finally:
        for v, saved in zip(views,old):
            v[:] = saved


def key(t):
    return t["scorer"], t["part"], t["request"]


def main(pc):
    z = json.loads((E.ROOT/"results"/"example.json").read_text())
    assert z["requests"] == 25 and z["k"] == E.K
    whole = {key(t):t["whole"] for t in z["whole"]}
    one = {}
    for t in z["one"]:
        one.setdefault(key(t),[]).append(t)
    pairs = {(key(t),t["a"],t["b"]):t for t in z["pairs"]}
    assert (len(whole),len(one),len(pairs)) == (150,150,4200)
    assert all(len(v)==8 for v in one.values())
    outcomes = Counter()
    for t in pairs.values():
        w = whole[key(t)]
        assert (t["sign"] is None) == (t["D"] == 0)
        assert (t["sign"] or 0) <= t["lower"] <= t["equality"] <= w
        outcomes[t["lower"] < t["equality"], t["equality"] < w] += 1
    print("strict inequalities (lower < equality, equality < whole):", dict(outcomes))
    jobs = []
    for who in ["dot","tree"]:
        a = E.load(who)
        s = a["S"][:,:,None]
        assert np.isfinite(s).all() and np.isfinite(a["L"]).all() and np.isfinite(a["U"]).all()
        assert np.all((a["L"] <= s) & (s <= a["U"]))
        assert ((a["rank"] < E.K).sum(-1)==E.K).all()
        offset = 1e-13 * np.arange(s.shape[1])
        for i in range(25):
            for p in range(3):
                vals = a["L"][i,:,p], a["S"][i], a["U"][i,:,p]
                old = E.ranks(*vals)
                new = E.ranks(*(v+offset for v in vals))
                if any(not np.array_equal(x,y) for x,y in zip(old,new)):
                    jobs.append((who,p,i))
        print(who, a["L"].size, "finite intervals contain their scores, rank grids changed:",
              sum(j[0]==who for j in jobs), "of 75", flush=True)
    change = Counter()
    with Pool(pc) as pool:
        for ps,os,ws in pool.imap_unordered(without_offset,jobs):
            for t in ws:
                change["whole"] += t["whole"] != whole[key(t)]
            for t,v in zip(os,one[key(ws[0])]):
                change["one"] += t!=v
            for t in ps:
                v = pairs[key(t),t["a"],t["b"]]
                for field in ("D","lower","equality","sign"):
                    change[field] += t[field]!=v[field]
    print("changes after offset reversal, excluding timings:",dict(change))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    main(int(sys.argv[1]) if len(sys.argv)>1 else 4)
