"""Reduction from multicoloured clique to 'every possible total lies between v and v + t', weights -1, 0, 1.

Vertices (g, a), g < q colours, a < n; class p = g*n + a. One segment per test, one test per non-edge, the list of
non-edges is repeated q(n-1)+1 times. Odd segments use items of weight +1, even segments items of weight -1."""


def build(q, n, nonedges, rounds=None, v=None, t=None):
    t = 2 * q + 2 if t is None else t             # any t >= 2q + 1 and any v with v <= 0 <= v + t
    v = -(t // 2) if v is None else v
    tests = list(nonedges) * (q * (n - 1) + 1 if rounds is None else rounds)
    P, M = q * n, len(tests)
    tok = []                                     # from low to high: ("L"|"S"|"U", segment, class) or ("K", weight)
    known = lambda w, m=1: tok.extend([("K", w)] * m)
    for g in range(q):                           # start zone
        known(-1)
        tok.extend(("L", 0, g * n + a) for a in range(n))
    for j, bad in enumerate(tests):
        e = 1 if j % 2 == 0 else -1              # weight of the items of this segment
        for p in range(P):
            if p not in bad:
                known(-e)
                tok.append(("S", j, p))
        known(e, q - 1)
        tok.append(("test", j))
        known(-e, t - q - 1)
        for p in range(P):
            if p in bad:
                tok.append(("S", j, p))
                known(-e)
        for p in range(P):                       # hand over, or the end zone
            tok.append(("U", j, p))
            if j + 1 < M:
                tok.append(("L", j + 1, p))
            elif p % n == n - 1:
                known(-e)
    known(-1, 0 if M % 2 else t)                 # up to v + t, then down to 0
    known(1, v + t)
    nc, kap = P * M, sum(x[0] == "K" for x in tok)
    k = 2 * nc + kap
    L, S, U, d, rank, name, cutname = [], [], [], [], 0, {}, {}
    neutrals = k + nc
    rank = neutrals
    first = rank
    for x in tok:
        if x[0] == "test":
            cutname[rank] = x[1]
            continue
        rank += 1
        if x[0] == "K":
            L.append(rank); S.append(rank); U.append(rank); d.append(x[1])
        elif x[0] == "L":
            name[x[1:]] = len(L)
            L.append(rank); S.append(None); U.append(None); d.append(1 if x[1] % 2 == 0 else -1)
        else:
            (S if x[0] == "S" else U)[name[x[1:]]] = rank
    last = rank
    for i in range(neutrals):
        L.append(1 + i); S.append(last + 1 + i); U.append(last + 1 + neutrals + i); d.append(0)
    return dict(L=L, S=S, U=U, d=d, k=k, G=last + 2 * neutrals, v=v, t=t, core=name, first=first, last=last,
                M=M, P=P, tests=tests, cutname=cutname, budget=nc - q * M)


def rows(B):
    """For every core cut: items of the two loads and the two capacities."""
    core = list(B["core"].values())
    kn = [i for i in range(len(B["L"])) if B["d"][i]]
    out = []
    for c in range(B["first"], B["last"] + 1):
        delta = sum(B["d"][i] for i in kn if B["S"][i] > c)
        a = [i for i in core if (B["L"][i] <= c < B["S"][i] if B["d"][i] > 0 else B["S"][i] <= c < B["U"][i])]
        b = [i for i in core if (B["S"][i] <= c < B["U"][i] if B["d"][i] > 0 else B["L"][i] <= c < B["S"][i])]
        out.append((a, delta - B["v"], b, B["v"] + B["t"] - delta))
    return out
