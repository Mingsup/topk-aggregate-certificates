"""Tables of the paper from the saved results."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "paper"
ROWS = [
    ("easy", "Theorem 1", r"Theorem~\ref{thm:criterion}, any weights", "all $k$-subsets", r"$N\le 6$"),
    ("extra", "Theorem 1, monotone weights and the exact minimum", r"Theorem~\ref{thm:criterion}, monotone $w(c)$", "all $k$-subsets", r"$N\le 7$"),
    ("easy", "one set, any costs", r"Theorem~\ref{thm:one}, any costs", "all query sets", r"$N\le 8$"),
    ("extra", "one set, exact value, any costs", "exact value, one list, any costs", "all query sets", r"$N\le 7$"),
    ("extra", "Theorem 3", r"Theorem~\ref{thm:middle}", "all $k$-subsets", r"$N\le 8$"),
    ("easy", "two sets, unit costs", "two lists, equal costs", "all query sets", r"$N\le 10$"),
    ("more", "two sets, unit costs, integer program (15-40 items)", "two lists, equal costs", "integer program", r"$15\le N\le 40$"),
    ("more", "two sets, any costs, enumeration", "two lists, any costs", "all query sets", r"$N\le 9$"),
    ("more", "two sets, any costs, integer program (12-16 items)", "two lists, any costs", "integer program", r"$12\le N\le 16$"),
    ("extra", "sum over several requests", "sum over 2--3 requests", "all query sets", r"$N\le 5$ each"),
    ("exact", "exact value, general weights", r"Theorem~\ref{thm:exact}, arbitrary weights", "all query sets", r"$N\le 8$"),
    ("hard", "step 2, all query sets", r"Lemma~\ref{lem:embed}", "enumeration", r"$n\le 6$"),
    ("hard", "step 2, integer program on the whole instance", r"Lemma~\ref{lem:embed}", "integer program", r"$3\le n\le 7$"),
    ("hard", "step 1, random tests", r"Lemma~\ref{lem:tests}, random tests", "exact sweep", "2--3 triples"),
    ("hard", "colouring lemma, all graphs with up to 4 vertices", r"Lemma~\ref{lem:colour}, all graphs", "search over states", r"$\le 4$ vertices"),
]


def checks():
    got = {}
    for f in ("easy", "more", "extra", "hard", "exact"):
        p = (RES if f == "exact" else RES / "recheck") / f"check_{f}.txt"
        if f == "hard":
            p = RES / "recheck" / "check_hard_fixed.txt"
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"(.*): (\d+) cases, (\d+) wrong, nontrivial (\d+)", line)
            if m:
                got[f, m[1]] = [int(x) for x in m.groups()[1:]]
    num = lambda x: f"{x:,}".replace(",", "{,}")
    body, missing = [], []
    for f, key, a, b, c in ROWS:
        if (f, key) in got:
            n, bad, pos = got[f, key]
            body.append(f"{a} & {b} & {c} & {num(n)} & {num(pos)} & {bad} \\\\")
        else:
            missing.append(key); body.append(f"{a} & {b} & {c} & -- & -- & -- \\\\")
    (OUT / "table_checks.tex").write_text(r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{Checks against reference programs. ``Non-trivial'' counts cases requiring a query.
For criteria it counts certificates, except that for monotonicity it counts cases with
more than two different selected weights. For Lemmas~\ref{lem:tests} and~\ref{lem:colour}
it counts infeasible tests and non-$3$-colourable graphs, respectively.}\smallskip
\label{tab:checks}
\begin{tabular}{@{}lllrrr@{}}
\toprule
Statement & Compared with & Size & Cases & Non-trivial & Wrong \\
\midrule
""" + "\n".join(body) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")
    print("missing:", missing, "| wrong in total:", sum(x[1] for x in got.values()))


def example():
    z = json.loads((RES / "example.json").read_text())
    q = lambda x: f"{np.median(x):,g}".replace(",", "{,}")
    total, name = dict(dot=128, tree=300), dict(dot="Inner product", tree="Tree ensemble")
    body = []
    for s in ("dot", "tree"):
        for i, part in enumerate(sorted({x["part"] for x in z["pairs"] if x["scorer"] == s})):
            f = lambda key: [x for x in z[key] if x["scorer"] == s and x["part"] == part]
            p = f("pairs")
            whole = {x["request"]: x["whole"] for x in f("whole")}
            assert len(whole) == len(f("whole")) == z["requests"]
            assert len(p) == 28 * len(whole) and min(whole.values()) > 0
            def saving(key):
                vals = []
                for x in p:
                    if key == "sign" and x["D"] == 0:
                        assert x[key] is None
                        continue
                    w = whole[x["request"]]
                    assert 0 <= x[key] <= w
                    vals.append(100 * (w - x[key]) / w)
                print(s, part, key, len(vals), np.percentile(vals, (25, 50, 75)))
                return f"{np.median(vals):.2f}" + r"\%"
            cells = [q([x["whole"] for x in f("whole")]), q([x["queries"] for x in f("one")]),
                     q([x["lower"] for x in p]), q([x["equality"] for x in p]),
                     q([x["sign"] for x in p if x["D"]]), saving("equality"), saving("sign")]
            body.append(f"{name[s] if i == 0 else ''} & {part} of {total[s]} & " + " & ".join(cells) + r" \\")
        body.append(r"\addlinespace" if s == "dot" else "")
    zero = len({(x["request"], x["scorer"], x["a"], x["b"]) for x in z["pairs"] if x["D"] == 0})
    allp = len({(x["request"], x["scorer"], x["a"], x["b"]) for x in z["pairs"]})
    (OUT / "numbers.tex").write_text("\\newcommand{\\exreq}{%d}\n" % z["requests"], encoding="utf-8")
    (OUT / "table_example.tex").write_text(r"""\begin{table}[t]
\centering\small
\caption{Median minimum queries out of $10{,}728$ scores for $k=100$.
One list certifies $|S\cap A|\ge |T\cap A|$.
Lower and Equality certify $D(S)\ge D(T)$ and $D(S)=D(T)$, respectively.
Sign certifies $D(S)\ge 1$ and excludes the %d ties among %d comparisons
before repeating each comparison at three computation levels.
The last two columns give median percentage savings relative to identifying $T$,
computed within each comparison before taking the median.}\smallskip
\label{tab:example}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrrrrrr@{}}
\toprule
& & \multicolumn{5}{c}{Queries} & \multicolumn{2}{c}{Savings vs.\ $T$}\\
\cmidrule(lr){3-7}\cmidrule(l){8-9}
Scorer & Computed & $T$ & One list & Lower & Equality & Sign & Equality & Sign \\
\midrule
""" % (zero, allp) + "\n".join(body) + r"""\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")
    sec = [x for p in z["pairs"] for x in p["sec"]]
    print("example: requests", z["requests"], "ties", zero, "of", allp, "| seconds median", np.median(sec), "95%", np.percentile(sec, 95),
          "max", max(sec), "| m median", np.median([x["m"] for x in z["pairs"]]))


if __name__ == "__main__":
    checks(); example()
