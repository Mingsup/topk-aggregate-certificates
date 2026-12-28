"""Cross-check the illustrative containment gap by integer feasibility at adjacent budgets."""
import json
import numpy as np
from example import K, ROOT, load, ranks
from reuse import Support
from finish_reuse import feasible


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    rows = json.loads((ROOT/"results"/"reuse.json").read_text())
    rec = max((r for r in rows if "sign" in r),
              key=lambda r:r["sign"]["union"]-r["sign"]["base"])
    print("largest union lower bound on extra queries to certify a strict win",rec,flush=True)
    z = load(rec["scorer"])
    i = rec["request"]
    p, = np.flatnonzero(z["part"] == rec["part"])
    l,t,u,G = ranks(z["L"][i,:,p],z["S"][i],z["U"][i,:,p])
    mem = (z["rank"][:,i] < K).astype(int)
    d = mem[rec["a"]] - mem[rec["b"]]
    top = t >= np.sort(t)[-K]
    if d[top].sum() < 0:
        d = -d
    assert int(d[top].sum()) == rec["D"]
    E,U = Support(l,t,u,rec["equality"]).solve(d,K)
    assert rec["sign"]["first"] == rec["sign"]["union"]
    for name,mask in (("base",np.ones(len(t),bool)),("union",U),("first",E)):
        limit = rec["sign"][name]
        # Each eligible set here already certifies equality.
        for budget,expected in ((limit-1,"no"),(limit,"yes")):
            answer = feasible(l,t,u,G,d,K,1,budget,(mask,(),(),0,0),seconds=120)
            print(name,budget,answer,flush=True)
            assert answer == expected
