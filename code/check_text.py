"""Checks the proofs of Lemmas 2-4 as they are written. The constructions are built here again from the text
of the paper, the claims made on the way are tested one by one, and the results are compared with
hardness.py. (The other checks test hardness.py, so they cannot see a wrong sentence in the paper.)
python check_text.py <seconds> <processes>"""
import itertools
import random
import sys
import time
from math import gcd
from multiprocessing import Pool

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import hardness as H

PAIRS = [(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (3, 5), (5, 2), (4, 3), (1, 7)]


def choose(x, y, delta):
    """Lemma 2: u, w >= 0 with y u - x w = delta."""
    start = max(0, -(delta // x))                         # the rounded-up value of -delta / x
    w = [w for w in range(start, start + y) if (x * w + delta) % y == 0]
    assert len(w) == 1
    return (delta + x * w[0]) // y, w[0]


def numbers(_, sec):
    """The choice of u_g, w_g for all coprime x != y up to 12 and all |delta| up to 400."""
    n = bad = old = 0
    for x, y in itertools.product(range(1, 13), repeat=2):
        if x != y and gcd(x, y) == 1:
            for delta in range(-400, 401):
                u, w = choose(x, y, delta); n += 1
                bad += not (u >= 0 and w >= 0 and y * u - x * w == delta and w <= abs(delta) / x + y)
                old += w >= y
    return "Lemma 2, choice of u and w", n, bad, old


def build(iv, r, x, y):
    """The instance of Lemma 2. iv: (first event, last event, height) with events 1..K, r[g]: demand of gap g.
    Returns the ranks, the weights, k, G and for every cut of part 2 its place (before / after event g, gap g)."""
    n, K = len(iv), len(r) - 1
    first, last = {s: j for j, (s, *_) in enumerate(iv)}, {q[1]: j for j, q in enumerate(iv)}
    assert sorted([*first, *last]) == list(range(1, K + 1)) and r[0] == r[K] == 0 and min(r) >= 0
    d, part2, place = [y if q[2] == y else -x for q in iv], [], []
    for g in range(1, K + 1):
        begins = g in first; j = first[g] if begins else last[g]; high = iv[j][2] == y
        jump = y if high and begins else -x if not high and not begins else 0
        u, w = choose(x, y, r[g] - r[g - 1] - jump)
        assert abs(r[g] - r[g - 1] - jump) <= (n + 1) * max(x, y)
        for _ in range(w):
            part2.append((len(d), "LsU")); d.append(-x); place.append(("before", g))
        if high:
            part2.append((j, "L" if begins else "s")); place.append(("after", g))
            if not begins:
                part2.append((j, "U")); place.append(("after", g))
        else:
            if begins:
                part2.append((j, "L")); place.append(("before", g))
            part2.append((j, "s" if begins else "U")); place.append(("after", g))
        for _ in range(u):
            part2.append((len(d), "LsU")); d.append(y); place.append(("after", g))
        place[-1] = ("gap", g)
    k = 2 * n + len(d) - n
    neutral = range(len(d), len(d) + k + n); d += [0] * (k + n)
    line = [(i, "L") for i in neutral] + part2 + [(i, "s") for i in neutral] + [(i, "U") for i in neutral]
    pos = {q: np.zeros(len(d), int) for q in "LsU"}
    for rank, (i, what) in enumerate(line, 1):
        for q in what:
            pos[q][i] = rank
    return pos["L"], pos["s"], pos["U"], np.array(d), k, len(line), [("gap", 0)] + place, k + n


def phi0(L, U, d, G):
    """Phi_0 at the cuts 0..G, directly from its definition."""
    up = lambda q, z: np.append(np.bincount(q, weights=z, minlength=G + 1)[::-1].cumsum()[::-1][1:], 0)
    return np.rint(up(L, np.maximum(d, 0)) - up(U, np.maximum(-d, 0))).astype(int)


def same_as_code(iv, r, x, y, L, s, U, d, k, G):
    I = H.cover_to_certificate([(a - 1, b - 1, h) for a, b, h, *_ in iv], r, x, y); n = len(iv)
    key = lambda l, t, u, w: sorted(zip(l.tolist(), t.tolist(), u.tolist(), w.tolist()))
    return I["k"] == k and I["G"] == G and all((I[q][:n] == z[:n]).all() for q, z in zip("ltud", (L, s, U, d))) \
        and key(I["l"], I["t"], I["u"], I["d"]) == key(L, s, U, d)


def deficits(L, U, d, G, r, place, bottom):
    """'The deficit equals the demand': the claims about -Phi_0 before any query."""
    f = -phi0(L, U, d, G); top = bottom + len(place) - 1
    ok = (f[:bottom + 1] == 0).all() and (f[top:] == 0).all()
    for c, (kind, g) in enumerate(place, bottom):
        ok = ok and (f[c] == r[g] if kind == "gap" else f[c] <= r[g - (kind == "before")])
    return bool(ok)


def lemma2(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while time.time() - t0 < sec:
        x, y = rng.choice(PAIRS); n = rng.randint(1, 7); ev = list(range(1, 2 * n + 1)); rng.shuffle(ev)
        iv = [(*sorted(ev[2 * j:2 * j + 2]), rng.choice([x, y])) for j in range(n)]
        live = [sum(h for a, b, h in iv if a <= g < b) for g in range(2 * n + 1)]
        r = [rng.choice([0, q, rng.randint(0, q)]) for q in live]
        L, s, U, d, k, G, place, bottom = build(iv, r, x, y)
        bad += not deficits(L, U, d, G, r, place, bottom)
        bad += not same_as_code(iv, r, x, y, L, s, U, d, k, G)
        bad += d[np.argsort(-s)[:k]].any()                # T consists of neutral items
        for _ in range(12):                               # any Q with at most n queries, also useless ones
            q = rng.sample(range(n), rng.randint(0, n)); q += rng.sample(range(n, len(d)), rng.randint(0, n - len(q)))
            Q = np.zeros(len(d), bool); Q[q] = True; l, u = np.where(Q, s, L), np.where(Q, s, U)
            cover = all(sum(iv[j][2] for j in q if j < n and iv[j][0] <= g < iv[j][1]) >= r[g] for g in range(2 * n + 1))
            part = phi0(l, u, d, G)[bottom:bottom + len(place)]
            n_ += 1; pos += cover and any(r)
            bad += (H.least(l, u, d, k, G) >= 0) != cover or bool((part >= 0).all()) != cover
    return "Lemma 2, all claims, query sets with at most n items", n_, bad, pos


def rows(R, tests, a, b):
    """The covering problem of Lemma 3. Intervals: (first event, last event, height, row, column)."""
    mu, cols = 2 * R, range(3 * R); full = {c: b for c in cols}
    R_ = [{c: b for c in cols if c % 3 != 2}, full]       # F, H
    for A, i, B, j in tests:
        R_ += [{**full, 3 * A + i - 1: a, 3 * B + j - 1: a}, full]
    R_.append({c: b for c in cols if c % 3 != 0})         # Z
    iv, live, alive, g = [], {}, [()], 0
    for h, row in enumerate(R_ + [{}]):
        for c in cols:
            if c in live:
                g += 1; iv[live.pop(c)][1] = g; alive.append(tuple(live.values()))
            if c in row:
                g += 1; live[c] = len(iv); iv.append([g, None, row[c], h, c]); alive.append(tuple(live.values()))
    limit = []
    for S in alive:
        light = sum(iv[j][2] == a for j in S); assert light <= 2
        limit.append(b * (mu - 1) + a if light == 2 else b * mu)
    r = [max(0, sum(iv[j][2] for j in S) - z) for S, z in zip(alive, limit)]
    return [tuple(q) for q in iv], r, limit, alive, len(iv) - mu * len(R_)


def valid_states(R, tests):
    """A sequence of states that never increase and pass the tests, or None."""
    layer, back = {(3,) * R: None}, []
    for A, i, B, j in tests:
        new = {}
        for s in layer:
            for z in itertools.product(*[range(1, q + 1) for q in s]):
                if not (z[A] == i and z[B] == j):
                    new.setdefault(z, s)
        back.append(new); layer = new
        if not new:
            return None
    s = next(iter(layer)); out = []
    for new in reversed(back):
        out.append(s); s = new[s]
    return out[::-1]


def chosen(iv, states, R):
    """The intervals that are not kept: those of the missing labels, row by row."""
    by_row = [(3,) * R] * 2 + [s for s in states for _ in range(2)] + [(1,) * R]
    return [j for j, (*_, h, c) in enumerate(iv) if by_row[h][c // 3] == c % 3 + 1]


def through_both(iv, r, C, R, states, a, b, alive):
    """States -> cover with C intervals -> certificate with C queries, for both roles of the two heights."""
    q = chosen(iv, states, R); inside = set(q)
    ok = len(q) == C and all(sum(iv[j][2] for j in S if j in inside) >= z for S, z in zip(alive, r))
    for x, y in ((a, b), (b, a)):
        L, s, U, d, k, G, place, bottom = build([z[:3] for z in iv], r, x, y)
        Q = np.zeros(len(d), bool); Q[q] = True
        ok = ok and deficits(L, U, d, G, r, place, bottom) and same_as_code(iv, r, x, y, L, s, U, d, k, G)
        ok = ok and H.least(np.where(Q, s, L), np.where(Q, s, U), d, k, G) >= 0
        Q[q[len(q) // 2]] = False                         # one query fewer must fail if every row is needed
        ok = ok and H.least(np.where(Q, s, L), np.where(Q, s, U), d, k, G) < 0
    return ok


def smallest_cover(iv, r, alive):
    A = np.zeros((len(r), len(iv)))
    for g, S in enumerate(alive):
        for j in S:
            A[g, j] = iv[j][2]
    s = milp(np.ones(len(iv)), constraints=LinearConstraint(A, np.array(r, float), np.inf), integrality=np.ones(len(iv)),
             bounds=Bounds(0, 1), options=dict(time_limit=10, mip_rel_gap=0))
    return round(s.fun) if s.status == 0 else None


def lemma3(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while time.time() - t0 < sec:
        R = rng.choice([2, 2, 3]); a, b = rng.choice([(1, 2), (2, 3), (1, 3), (2, 5)]); T = []
        for _ in range(rng.randint(1, 14)):
            A, B = rng.sample(range(R), 2); T.append((A, rng.randint(1, 3), B, rng.randint(1, 3)))
        if rng.random() < .5:                             # lists without valid states are rare, so force some
            T += [(0, i, 1, j) for i, j in rng.sample([(i, j) for i in (1, 2, 3) for j in (1, 2, 3)], 9)] * 2
        iv, r, limit, alive, C = rows(R, T, a, b); states = valid_states(R, T)
        old = H.rows_to_cover(R, T, a, b)
        ok = [(p - 1, q - 1, h) for p, q, h, *_ in iv] == old[0] and limit[1:] == old[1][1:] and r[0] == r[-1] == 0
        if states:
            ok = ok and through_both(iv, r, C, R, states, a, b, alive)
        if len(iv) <= 150:
            least = smallest_cover(iv, r, alive)
            if least is None:
                continue
            ok = ok and (least <= C) == (states is not None)
        n_ += 1; pos += states is None; bad += not ok
    return "Lemma 3 and on to certificates, random tests", n_, bad, pos


def graph(name, sec):
    """From a colouring to a certificate with C queries, through Lemmas 4, 3 and 2."""
    n, e, col = {"triangle": (3, [(0, 1), (0, 2), (1, 2)], (1, 2, 3)),
                 "K4 minus an edge": (4, [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], (1, 1, 2, 3))}[name]
    T = H.tests_of_graph(n, e); state = tuple(q for c in col for q in (c, 4 - c))
    assert not any(state[A] == i and state[B] == j for A, i, B, j in T)
    iv, r, _, alive, C = rows(2 * n, T, 1, 2)
    return f"{name}: certificate with C = {C} queries from a colouring", 1, int(not through_both(iv, r, C, 2 * n, [state] * len(T), 1, 2, alive)), 1


def call(job):
    f, s, sec = job
    return f(s, sec)


if __name__ == "__main__":
    sec, pc = float(sys.argv[1]), int(sys.argv[2])
    jobs = [(numbers, 0), (graph, "triangle"), (graph, "K4 minus an edge")] + [((lemma2, lemma3)[i % 2], 1700 + i) for i in range(max(2, pc - 3))]
    out = {}
    with Pool(pc) as p:
        for x in p.imap_unordered(call, [(f, s, sec) for f, s in jobs]):
            out.setdefault(x[0], []).append(x[1:])
    note = {"Lemma 2, choice of u and w": "w >= y needed", "Lemma 3 and on to certificates, random tests": "no valid states"}
    for name, y in sorted(out.items()):
        n, bad, pos = (sum(z) for z in zip(*y))
        print(f"{name}: {n} cases, {bad} wrong, {note.get(name, 'nontrivial')} {pos}")
    print("wrong in total", sum(z[1] for y in out.values() for z in y))
