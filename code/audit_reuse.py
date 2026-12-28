"""Reconcile the two containment workflows, by setting and target."""
from collections import Counter
from statistics import median
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]/"results"


def read(part):
    chunks = json.loads((root/("reuse"+part+".json")).read_text())
    keys = ("scorer","part","request","a","b")
    data = {tuple(r[k] for k in keys):r for r in chunks}
    assert len(chunks) == len(data) == 4200
    return data


def main():
    names = ("","_refined","_after_refinement","_final","_split")
    runs = [read(name) for name in names]
    assert all(data.keys()==runs[0].keys() for data in runs)
    for task in ("lower","sign"):
        counts = {name:Counter() for name in names}
        users = Counter()
        for key,initial in runs[0].items():
            present = task=="lower" or initial["D"]>0
            assert all((task in data[key])==present for data in runs)
            if not present:
                continue
            final = runs[-1][key][task]["status"]
            assert final in ("yes","no") and final == runs[2][key][task]["status"]
            if final == "no":
                users[key[2]] += 1
            for name,data in zip(names,runs):
                r = data[key][task]
                assert r["status"] in ("unresolved",final)
                assert all(r[k]==initial[task][k] for k in ("base","first","union"))
                assert r["base"]<=r["union"]<=r["first"]<=initial["equality"]
                counts[name][r["status"]] += 1
        print(task,"settings with no nested pair, by user: users",len(users),
              "min",min(users.values()),"max",max(users.values()))
        for name,c in counts.items():
            print("reuse"+name,dict(c))
        failed = [r[task] for r in runs[2].values()
                  if r.get(task,{}).get("status")=="no"]
        low = [max(1,x["union"]-x["base"]) for x in failed]
        high = [x["first"]-x["base"] for x in failed]
        assert all(a<=b for a,b in zip(low,high))
        matched = [x["first"]-x["base"] for x in failed if x["union"]==x["first"]]
        print(task,"median penalty bounds",median(low),median(high),
              "among",len(failed),"failures")
        print(task,"matching union/first costs",len(matched),"median",median(matched))
    print("Every resolved result agrees across workflows. No outstanding targets.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    main()
