"""Checks for the theorem on claims with a tolerance. Usage: python check.py SECONDS PROCESSES
(a)  two weights, any tolerance; and two lists: the union of two one-sided optima
(b)  every certificate of small instances, grouped by guess, against the algorithm of the proof; the middle zone alone
(c)  the construction against its two loads, and its optimum (integer program) against a search for cliques
last: deliberately broken versions of the algorithm and of the construction"""
import itertools
import random
import sys
import time
from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

import hard
import window
from common import extremes, instance, masks, to_ranks

POOLS = [[-1, 0, 1], [0, 0, 0, 1, -1], [0, 0, 0, 0, 1, 2, -1, -2], [0, 0, 1, 3], [0, 1], [0, 0, 0, 2, -3, 5], [0, 0, 0, 0, 0, 1, -1, 7]]


def example(rng, seed):
    """Weights, intervals, k and t. One third each: anything; long intervals; a wide middle zone with short items inside."""
    mode = rng.randrange(3)
    if mode < 2:
        n = 8 if mode else rng.randint(3, 8)
        box = instance(rng, n, 0.7 if mode else None)
        d = [rng.choice(rng.choice(POOLS[1:3]) if mode else POOLS[seed % 7]) for _ in range(n)]
        t = rng.choice([1, 2] if mode else [0, 1, 1, 2, 2, 3, 4, 6])
        return mode, box, d, rng.randint(1, n - 1), t
    wide, short = rng.choice([(5, 3), (5, 4), (6, 3), (4, 3), (4, 4)])
    x = [sorted((rng.randint(0, 9), rng.randint(0, 99), rng.randint(90, 99))) for _ in range(wide)]
    x += [sorted(rng.randint(15, 85) for _ in range(3)) for _ in range(short)]
    beta, pool = rng.choice([(0, [-1, 1]), (0, [-1, 1, 1]), (0, [-1, 1, 2]), (0, [-2, 1]), (3, [1, 5]), (3, [2, 4, 5])])
    d = [beta] * wide + [rng.choice(pool) for _ in range(short)]
    n, order = wide + short, None
    order = rng.sample(range(n), n)
    x, d = [x[i] for i in order], [d[i] for i in order]
    return mode, tuple(list(c) for c in zip(*x)), d, rng.randint(2, n - 2), rng.choice([0, 1, 1, 1, 2])


def disturb(rng, I, sk):
    """Change one entry of a guess at random."""
    sk = sk._asdict()
    f = rng.choice(["cm", "cp", "Em", "Ep", "X", "Y", "X", "Y", "beta"])
    if f in ("cm", "cp"):
        sk[f] = min(I.G, max(0, sk[f] + rng.choice([-2, -1, 1, 2])))
    elif f in ("Em", "Ep"):
        c = sk["cm" if f == "Em" else "cp"]
        can = [i for i in range(len(I.L)) if I.L[i] <= c < I.U[i] and I.d[i] != sk["beta"]]
        if can:
            sk[f] = sk[f] ^ {rng.choice(can)}
    elif f == "beta":
        if sk["beta"] is not None:
            sk["beta"] = rng.choice(I.d)
    elif sk[f]:
        ev = [list(e) for e in sk[f]]
        j = rng.randrange(len(ev))
        if rng.random() < 0.5:
            ev[j][1] = not ev[j][1]
        else:
            ev[j][0] = min(I.G, max(1, ev[j][0] + rng.choice([-2, -1, 1, 2])))
        sk[f] = tuple(sorted(tuple(e) for e in ev))
    if sk["beta"] is None:                            # no middle zone: one cut, one set
        sk["cp"], sk["Ep"] = sk["cm"], sk["Em"]
    return window.Skel(**sk)


def legal(I, rho, g):
    """The shape that the algorithm enumerates."""
    if not 0 <= g.cm <= g.cp <= I.G or any(y <= g.cp for y, _ in g.Y) or any(x > g.cm for x, _ in g.X):
        return False
    size = rho + 2
    if g.beta is None:
        return 1 <= len(g.X) <= rho + 1 and 1 <= len(g.Y) <= size and len(g.Em) == len(g.X) + len(g.Y) - 2
    return (len(g.X) == len(g.Y) == size and all(I.d[i] != g.beta for i in g.Em | g.Ep)
            and all(I.L[i] <= c < I.U[i] for c, E in ((g.cm, g.Em), (g.cp, g.Ep)) for i in E)
            and all(sum(I.d[i] < g.beta for i in E) <= rho and sum(I.d[i] > g.beta for i in E) <= rho for E in (g.Em, g.Ep)))


def part_b(seed, secs, W=window):
    rng, t0, C = random.Random(seed), time.time(), Counter()
    while time.time() - t0 < secs:
        mode, box, d, k, t = example(rng, seed)
        n = len(d)
        L, S, U, G = to_ranks(*box)
        gaps = [abs(x - y) for x in d for y in d if x != y]
        rho = t // min(gaps) if gaps else 0
        lo = sum(d[i] for i in sorted(range(n), key=lambda i: -S[i])[:k]) - rng.randint(0, t)
        I = W.Inst(L, S, U, d, [rng.randint(0, 4) for _ in range(n)], k, G, lo, lo + t)
        own, mn, mx = W.owner(I), *extremes(L, S, U, d, k)
        groups, best = {}, 10 ** 9
        for row, z in enumerate(masks(n)):
            Q = frozenset(i for i in range(n) if z[i])
            if any(L[i] == U[i] for i in Q):
                continue
            good = bool(mn[row] >= lo and mx[row] <= lo + t)
            C["query sets"] += 1
            C["WRONG condition at the cuts"] += window.holds(I, Q) != good
            if good:
                sk, co = window.skeleton(I, Q, rho, own), sum(I.cost[i] for i in Q)
                C["WRONG a certificate whose guess is not enumerated"] += not legal(I, rho, sk)
                groups[sk], best = min(groups.get(sk, 10 ** 9), co), min(best, co)
        opt = 10 ** 9
        for sk, co in groups.items():
            C["guesses that belong to certificates"] += 1
            C["  with a middle zone"] += sk.beta is not None
            C["  with a middle zone and other weights in it"] += sk.beta is not None and bool(sk.Em | sk.Ep)
            res = W.solve(I, own, rho, sk)
            bad = res is None or res[0] > co or not window.holds(I, res[1]) or sum(I.cost[i] for i in res[1]) != res[0]
            C["WRONG result for such a guess"] += bad
            if res is not None:
                opt = min(opt, res[0])
        C["instances"] += 1
        C["  that need queries"] += best > 0
        C["  with t > 0 and more than one weight"] += rho > 0
        C["WRONG optimum"] += opt != best
        sks = list(groups)
        for _ in range(40):                           # other guesses: any answer must still be a certificate
            a, b = rng.choice(sks), rng.choice(sks)
            g = window.Skel(a.beta, a.cm, rng.choice([a.cp, b.cp]), a.Em, rng.choice([a.Ep, b.Ep]), rng.choice([a.X, b.X]), rng.choice([a.Y, b.Y]))
            if a.beta is None:
                g = g._replace(cp=a.cm, Ep=a.Em)
            for _ in range(rng.randint(0, 2)):
                g = disturb(rng, I, g)
            if not legal(I, rho, g):
                continue
            C["other guesses"] += g not in groups
            res = W.solve(I, own, rho, g)
            if res is not None:
                C["  that gave an answer"] += g not in groups
                C["WRONG answer to another guess"] += not window.holds(I, res[1]) or res[0] < best
    return C


def part_middle(seed, secs, W=window):
    """The middle zone alone, in larger instances with a window as narrow as possible: the cheapest decisions for the
    items that begin inside it, by trying all of them and testing every cut from the definition."""
    rng, t0, C = random.Random(500 + seed), time.time(), Counter()
    while time.time() - t0 < secs:
        b = rng.randint(3, 7)
        beta, pool = rng.choice([(0, [-1, 1]), (0, [-1, 1, 2]), (0, [-2, 1]), (3, [1, 5]), (3, [2, 4, 5])])
        x = [sorted(rng.sample(range(100, 160), 3)) for _ in range(b)]
        d = [rng.choice(pool) for _ in range(b)]
        path = [sum(d[i] - beta for i in range(b) if x[i][1] > c) for c in range(99, 161)]
        t = max(path) - min(path) + rng.choice([0, 0, 1, 2])
        rho = t // min(abs(p - q) for p in d + [beta] for q in d + [beta] if p != q)
        if rho > 4:
            continue
        k, wide = b + rho + 1, b + 2 * rho + 2
        x += [[rng.randint(0, 90), rng.randint(91, 250), rng.randint(251, 300)] for _ in range(wide)]
        d += [beta] * wide
        L, S, U, G = to_ranks(*zip(*x))
        lo = k * beta + min(path) - rng.randint(0, t - max(path) + min(path))
        I = window.Inst(L, S, U, d, [rng.randint(0, 4) for _ in d], k, G, lo, lo + t)
        own, first, last = window.owner(I), wide, min(U[b:]) - 1       # all wide items lie across these cuts
        cm = rng.randint(first, last)
        cp = rng.randint(cm, last)
        if rng.random() < 0.5:
            cm, cp = min(cm, first + b), max(cp, last - b)
        best, loose = {}, {}
        for z in masks(b):
            Q = frozenset(i for i in range(b) if z[i])
            F = [f for f in window.cuts(I, Q) if cm <= f[0] <= cp]
            assert len(F) == cp - cm + 1 and all(r > rho and q > rho for _, r, q, _, _ in F)
            key = tuple(frozenset(i for i in F[e][4] if i < b) for e in (0, -1))
            co, slack = sum(I.cost[i] for i in Q if cm < L[i] <= cp), 9
            for c, r, q, base, m in F:
                w = sorted(d[i] for i in m)
                slack = min(slack, base + sum(w[:r]) - lo, lo + t - base - sum(w[len(w) - r:]))
            if slack >= 0:
                best[key] = min(best.get(key, 99), co)
            if slack >= -1:
                loose[key] = min(loose.get(key, 99), co)
        C["middle zones"] += 1
        for key in loose:
            res = W.middle(I, own, rho, beta, cm, cp, *key)
            C["pairs of end sets"] += 1
            C["  where the window decides (one unit more would be cheaper)"] += best.get(key, 99) > loose[key]
            C["WRONG middle zone"] += (99 if res is None else res[0]) != best.get(key, 99)
    return C


def as_inst(B):
    return window.Inst(B["L"], B["S"], B["U"], B["d"], [1] * len(B["L"]), B["k"], B["G"], B["v"], B["v"] + B["t"])


def pairs_of(q, n):
    return [(g * n + a, h * n + b) for g, h in itertools.combinations(range(q), 2) for a in range(n) for b in range(n)]


def window_for(rng, q):
    t = 2 * q + rng.randint(1, 3)
    return -rng.randint(0, t), t


def meets(R, keep):
    return all(sum(i in keep for i in a) <= ca and sum(i in keep for i in b) <= cb for a, ca, b, cb in R)


def part_c_loads(seed, secs):
    rng, t0, C = random.Random(seed), time.time(), Counter()
    while time.time() - t0 < secs:
        q, n = rng.choice([(2, 1), (2, 2), (3, 1), (2, 2)])
        pairs = pairs_of(q, n)
        B = hard.build(q, n, rng.sample(pairs, min(rng.randint(1, 2), len(pairs))), rng.randint(1, 2), *window_for(rng, q))
        I, R, core = as_inst(B), hard.rows(B), list(B["core"].values())
        neutral = [i for i in range(len(I.L)) if not I.d[i]]
        for _ in range(25):
            keep = {i for i in core if rng.random() < rng.choice([0.3, 0.5, 0.7])}
            if rng.random() < 0.6:
                v = [g * n + rng.randrange(n) for g in range(q)]
                keep = {B["core"][j, p] for j in range(B["M"]) for p in v} ^ set(rng.sample(core, rng.randint(0, 2)))
            Q = set(core) - keep
            if rng.random() < 0.5:
                Q |= set(rng.sample(neutral, rng.randint(0, len(core))))
            ok = meets(R, keep)
            C["query sets against the two loads"] += 1
            C["of these certificates"] += ok
            ends = [(base + sum(w[:r]), base + sum(w[len(w) - r:])) for _, r, _, base, m in window.cuts(I, frozenset(Q))
                    for w in [sorted(I.d[i] for i in m)]]
            low, high = min(e[0] for e in ends), max(e[1] for e in ends)
            C["WRONG loads"] += ok != (I.lo <= low and high <= I.hi)
            C["WRONG spread at most t"] += ok != (high - low <= B["t"])
    return C


def clique(q, n, non):
    non = {frozenset(e) for e in non}
    for pick in itertools.product(range(n), repeat=q):
        v = [g * n + a for g, a in enumerate(pick)]
        if not any(frozenset(e) in non for e in itertools.combinations(v, 2)):
            return v


def part_c_clique(seed, secs, build=hard.build):
    rng, t0, C = random.Random(1000 + seed), time.time(), Counter()
    while time.time() - t0 < secs:
        q, n = rng.choice([(2, 2), (2, 3), (3, 2), (3, 2), (3, 2), (4, 1)])
        pairs, dens = pairs_of(q, n), rng.choice([0.35, 0.5, 0.65, 0.9])
        non = [e for e in pairs if rng.random() < dens] or [pairs[0]]
        rng.shuffle(non)
        B = build(q, n, non, None, *window_for(rng, q))
        R, core = hard.rows(B), list(B["core"].values())
        pos, A = {i: j for j, i in enumerate(core)}, {}
        for a, ca, b, cb in R:
            for s, c in ((a, ca), (b, cb)):
                if len(s) > c:
                    A[tuple(s)] = min(c, A.get(tuple(s), c))
        m = lil_matrix((len(A), len(core)))
        for r, s in enumerate(A):
            for i in s:
                m[r, pos[i]] = 1
        res = milp(-np.ones(len(core)), constraints=LinearConstraint(m.tocsr(), -np.inf, list(A.values())),
                   integrality=np.ones(len(core)), bounds=Bounds(0, 1), options=dict(time_limit=20))
        if res.status != 0:
            C["integer programs not finished"] += 1
            continue
        kept, v = round(-res.fun), clique(q, n, non)
        C["graphs"] += 1
        C["graphs with a clique"] += v is not None
        C["WRONG answer about the clique"] += (kept >= q * B["M"]) != (v is not None)
        if v is not None:
            C["WRONG clique solution"] += not meets(R, {B["core"][j, p] for j in range(B["M"]) for p in v})
    return C


def two_needs(items, x, y, cost):
    key = lambda f: sorted(cost[i] for a, b, i in items if (a, b) == f)
    both, one, two = key((1, 1)), key((1, 0)), key((0, 1))
    vals = [sum(both[:j]) + sum(one[:max(x - j, 0)]) + sum(two[:max(y - j, 0)]) for j in range(len(both) + 1)
            if x - j <= len(one) and y - j <= len(two)]
    return min(vals, default=None)


def two_weights(L, S, U, G, A, k, v, t, cost):
    n, best = len(L), None
    B = [i for i in range(n) if i not in A]
    for a in range(G + 1):
        for b in range(G + 1):
            p = two_needs([(L[i] <= a < S[i], S[i] <= b < U[i], i) for i in A], v - sum(L[i] > a for i in A), sum(U[i] > b for i in A) - v - t, cost)
            q = two_needs([(S[i] <= a < U[i], L[i] <= b < S[i], i) for i in B], sum(U[i] > a for i in B) - k + v, k - v - t - sum(L[i] > b for i in B), cost)
            if p is not None and q is not None:
                best = p + q if best is None else min(best, p + q)
    return best


def part_a(seed, secs):
    rng, t0, C = random.Random(seed), time.time(), Counter()
    while time.time() - t0 < secs:
        n = rng.randint(2, 7)
        L, S, U, G = to_ranks(*instance(rng, n))
        k, cost, t = rng.randint(1, n - 1), [rng.randint(0, 4) for _ in range(n)], rng.randint(0, 4)
        lists = rng.random() < 0.4
        d = [rng.choice([-1, 0, 1] if lists else [0, 1]) for _ in range(n)]
        v = sum(d[i] for i in sorted(range(n), key=lambda i: -S[i])[:k]) - rng.randint(0, t)
        mn, mx = extremes(L, S, U, d, k)
        price = masks(n) @ np.array(cost)
        both = price[(mn >= v) & (mx <= v + t)].min()
        if lists:
            lo, hi = price[mn >= v].min(), price[mx <= v + t].min()
            C["two lists: instances"] += 1
            C["two lists: window costs less than both sides separately"] += both < lo + hi
            C["WRONG two lists: optimum outside max..sum of the two sides"] += not max(lo, hi) <= both <= lo + hi
        else:
            C["two weights: instances"] += 1
            C["two weights: instances that need queries"] += both > 0
            C["WRONG two weights"] += two_weights(L, S, U, G, [i for i in range(n) if d[i]], k, v, t, cost) != both
    return C


BROKEN = {"(b) an item that becomes certain is not taken out of M": ("if not ev[x]:", "if False:"),
          "(b) decisions forced by the ranks are ignored": ("if forced.get(i, False) is False:", "if True:"),
          "(b) middle zone: lower side one unit too lax": (">= I.lo and b + sum", ">= I.lo - 1 and b + sum"),
          "(b) middle zone: upper side one unit too lax": ("for i in E) <= I.hi)", "for i in E) <= I.hi + 1)"),
          "(b) middle zone: final set not compared": ("return states.get(Ep)", "return min(states.values(), default=None)"),
          "(b) one neutral item too few left unqueried": ("a = nu - sum(", "a = max(nu - 1, 0) - sum(")}


def control(kind, secs):
    if kind.startswith("(c)"):
        C = part_c_clique(5, secs, lambda q, n, non, rounds, v, t: hard.build(q, n, non, 1, v, t))
        return kind, C["graphs"], C["WRONG answer about the clique"]
    src = open(window.__file__, encoding="utf-8").read()
    assert BROKEN[kind][0] in src
    ns = {"__name__": "broken"}
    exec(compile(src.replace(*BROKEN[kind]), "broken", "exec"), ns)
    solve = ns["solve"]

    class W:
        Inst, owner, middle = window.Inst, window.owner, staticmethod(ns["middle"])

        def solve(*a):
            try:
                return solve(*a)
            except (AssertionError, IndexError, ValueError):
                return None
    C = part_b(77, secs / 2, W) + part_middle(77, secs / 2, W)
    return kind, C["instances"] + C["middle zones"], sum(v for key, v in C.items() if key.startswith("WRONG"))


if __name__ == "__main__":
    from multiprocessing import Pool
    secs, procs = float(sys.argv[1]), int(sys.argv[2])
    with Pool(procs) as pool:
        jobs = [("b", pool.apply_async(part_b, (s, secs))) for s in range(max(1, procs // 2))]
        jobs += [("b", pool.apply_async(part_middle, (s, secs))) for s in range(2)]
        jobs += [("c", pool.apply_async(part_c_clique, (s, secs))) for s in range(max(1, procs // 4))]
        jobs += [("c", pool.apply_async(part_c_loads, (0, secs))), ("a", pool.apply_async(part_a, (0, secs)))]
        ctl = [pool.apply_async(control, (kind, secs / 4)) for kind in [*BROKEN, "(c) the list of tests is not repeated"]]
        got = {p: Counter() for p in "abc"}
        for p, j in jobs:
            got[p].update(j.get())
        for p in "abc":
            print(f"part ({p})")
            for key in sorted(got[p], key=lambda s: (s.startswith("WRONG"), s)):
                print(f"  {key}: {got[p][key]}")
        print("wrong in total", sum(v for C in got.values() for key, v in C.items() if key.startswith("WRONG")))
        print("broken versions (mismatches are expected here)")
        for j in ctl:
            print("  %s: %d instances, %d mismatches" % j.get())
