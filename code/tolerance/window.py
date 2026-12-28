"""Certificates for a two-sided claim lo <= D(S) <= hi, integer weights. Follows the proof step by step.

Ranks 1..G, a cut c in 0..G separates ranks <= c from ranks > c.
I_c = {L^Q > c}, H_c = {U^Q > c}, M_c = H_c - I_c (unqueried items with L <= c < U).
r_c = k - |I_c| free places, z_c = |H_c| - k items of M_c left out. Feasible cut: r_c >= 0 and z_c >= 0.
"""
from collections import namedtuple

Inst = namedtuple("Inst", "L S U d cost k G lo hi")


def owner(I):
    own = [None] * (I.G + 2)
    for i in range(len(I.L)):
        for x in (I.L[i], I.S[i], I.U[i]):
            own[x] = i
    return own


def cuts(I, Q):
    """For every feasible cut: (c, r, z, weight of I_c, members of M_c)."""
    n, out = len(I.L), []
    lq = [I.S[i] if i in Q else I.L[i] for i in range(n)]
    uq = [I.S[i] if i in Q else I.U[i] for i in range(n)]
    for c in range(I.G + 1):
        a = [i for i in range(n) if lq[i] > c]
        m = [i for i in range(n) if lq[i] <= c < uq[i]]
        r, z = I.k - len(a), len(a) + len(m) - I.k
        if r >= 0 and z >= 0:
            out.append((c, r, z, sum(I.d[i] for i in a), m))
    return out


def holds(I, Q):
    for c, r, z, base, m in cuts(I, Q):
        w = sorted(I.d[i] for i in m)
        if base + sum(w[:r]) < I.lo or base + sum(w[len(w) - r:]) > I.hi:
            return False
    return True


Skel = namedtuple("Skel", "beta cm cp Em Ep X Y")


def skeleton(I, Q, rho, own):
    """The guess that belongs to a certificate Q. Asserts the structure lemma on the way."""
    F = cuts(I, Q)
    c0, c1 = F[0][0], F[-1][0]
    assert F[0][1] == 0 and F[-1][2] == 0 and len(F) == c1 - c0 + 1
    mid = [f for f in F if f[1] > rho and f[2] > rho]
    if mid:
        betas = set()
        for c, r, z, base, m in mid:
            w = sorted(I.d[i] for i in m)
            assert w[rho] == w[len(w) - 1 - rho], "structure lemma"
            betas.add(w[rho])
        assert len(betas) == 1, "one common weight"
        beta, cm, cp = betas.pop(), mid[0][0], mid[-1][0]
        assert mid[0][1] == rho + 1 and mid[-1][2] == rho + 1 and len(mid) == cp - cm + 1
        Em = frozenset(i for i in mid[0][4] if I.d[i] != beta)
        Ep = frozenset(i for i in mid[-1][4] if I.d[i] != beta)
    else:
        f = [f for f in F if f[1] <= rho][-1]
        assert f[2] <= rho + 1
        beta, cm, cp, Em = None, f[0], f[0], frozenset(f[4])
        Ep = Em
    done = lambda i: i in Q or I.L[i] == I.U[i]
    X = tuple((x, done(own[x])) for x in range(c0, cm + 1)
              if (I.S if done(own[x]) else I.L)[own[x]] == x)
    Y = tuple((y, done(own[y])) for y in range(cp + 1, c1 + 2)
              if (I.S if done(own[y]) else I.U)[own[y]] == y)
    return Skel(beta, cm, cp, Em, Ep, X, Y)


def reflect(I):
    """Choose the complement: ranks reversed, k -> N - k, window reversed."""
    g, tot = I.G + 1, sum(I.d)
    return Inst([g - x for x in I.U], [g - x for x in I.S], [g - x for x in I.L], I.d, I.cost,
                len(I.L) - I.k, I.G, tot - I.hi, tot - I.lo)


def lower(I, own, rho, beta, cm, E, X):
    """Cuts below cm. Returns (cost, queried items with U <= cm, forced status of beta items across cm, nu)."""
    ev = dict(X)
    if len(ev) != len(X) or not X:
        return None
    c0, r = min(ev), len(X) - 1
    if max(ev) > cm or r > rho + 1:
        return None
    forced = {}
    for x in range(c0, cm + 1):
        i = own[x]
        if I.L[i] == I.U[i]:
            if ev.get(x) is not True:
                return None
            continue
        if x in ev:
            if (I.S if ev[x] else I.L)[i] != x:
                return None
            st = ev[x]
        elif I.L[i] == x == I.S[i]:
            return None
        elif I.L[i] == x:
            st = True
        elif I.S[i] == x:
            st = False
        else:
            continue
        if forced.setdefault(i, st) != st:
            return None
    n = len(I.L)
    for i in range(n):
        if I.L[i] <= cm < I.U[i] and (beta is None or I.d[i] != beta):
            if forced.get(i, i not in E) != (i not in E):
                return None
    above = [i for i in range(n) if I.S[i] > cm]
    nu = len(above) - sum(I.S[i] > cm for i in E) - (I.k - r)
    if nu < 0 or beta is None and nu:
        return None
    base = sum(I.d[i] for i in above) - sum(I.d[i] for i in E if I.S[i] > cm) - (nu * beta if nu else 0)
    w = sorted(I.d[i] for i in E)
    if beta is None:
        if len(w) < r:
            return None
        lam, mu = tuple(w[:r]), tuple(w[len(w) - r:])
    else:
        light, heavy = [x for x in w if x < beta], [x for x in w if x > beta]
        if len(light) > rho or len(heavy) > rho or r != rho + 1:
            return None
        lam, mu = tuple(light + [beta] * (r - len(light))), tuple([beta] * (r - len(heavy)) + heavy)
    ok = lambda s: I.lo <= base + sum(s[0]) and base + sum(s[1]) <= I.hi
    states = {(lam, mu): (0, ())} if ok((lam, mu)) else {}
    for x in range(cm, c0, -1):                    # from cut x to cut x - 1
        i, new = own[x], {}

        def put(s, v):
            if s not in new or v < new[s]:
                new[s] = v
        if I.U[i] == x and I.L[i] < x:
            for (la, m), (co, q) in states.items():
                if forced.get(i, False) is False:  # leave i unqueried, it joins M
                    put((tuple(sorted(la + (I.d[i],))[:r]), tuple(sorted(m + (I.d[i],))[len(m) + 1 - r:])), (co, q))
                if forced.get(i, True) is True:
                    put((la, m), (co + I.cost[i], q + (i,)))
            states, new = new, {}
        if x in ev:
            r -= 1
            base += I.d[i]
            for (la, m), v in states.items():
                la, m = list(la), list(m)
                if not ev[x]:                      # i leaves M and is surely in from now on
                    assert I.d[i] in la or I.d[i] >= la[-1]
                    la.remove(I.d[i]) if I.d[i] in la else la.pop()
                    m.remove(I.d[i]) if I.d[i] in m else m.pop(0)
                else:
                    la.pop()
                    m.pop(0)
                put((tuple(la), tuple(m)), v)
            states = new
        states = {s: v for s, v in states.items() if ok(s)}
    if not states:
        return None
    co, q = min(states.values())
    i = own[c0]
    if ev[c0] and I.U[i] == c0 and I.L[i] < c0:
        co, q = co + I.cost[i], q + (i,)
    return co, q, {j: s for j, s in forced.items() if I.U[j] > cm}, nu


def middle(I, own, rho, beta, cm, cp, Em, Ep):
    def ok(c, E):
        b = I.k * beta + sum(I.d[i] - beta for i in range(len(I.L)) if I.S[i] > c) - sum(I.d[i] - beta for i in E if I.S[i] > c)
        return (sum(I.d[i] < beta for i in E) <= rho and sum(I.d[i] > beta for i in E) <= rho
                and b - sum(max(beta - I.d[i], 0) for i in E) >= I.lo and b + sum(max(I.d[i] - beta, 0) for i in E) <= I.hi)
    states = {Em: (0, ())} if ok(cm, Em) else {}
    for x in range(cm + 1, cp + 1):
        i, new = own[x], {}
        if I.d[i] != beta and I.L[i] < I.U[i] and x in (I.L[i], I.U[i]):
            for E, (co, q) in states.items():
                opts = [(E | {i}, (co, q)), (E, (co + I.cost[i], q + (i,)))] if I.L[i] == x else [(E - {i}, (co, q))]
                for e, v in opts:
                    if e not in new or v < new[e]:
                        new[e] = v
            states = new
        states = {e: v for e, v in states.items() if ok(x, e)}
    return states.get(Ep)


def neutral(I, beta, cm, cp, forced, nu, nup):
    """Weight-beta items with U > cm and L <= cp: exactly nu (nup) of group A (B) stay unqueried."""
    items = [i for i in range(len(I.L)) if I.d[i] == beta and I.L[i] < I.U[i] and I.U[i] > cm and I.L[i] <= cp]
    A = {i for i in items if I.L[i] <= cm < I.S[i]}
    B = {i for i in items if I.S[i] <= cp < I.U[i]}
    q = [i for i in items if forced.get(i) is True]
    a = nu - sum(forced.get(i) is False for i in A)
    b = nup - sum(forced.get(i) is False for i in B)
    free = [i for i in items if i not in forced]
    key = lambda s: sorted((i for i in free if i in s), key=lambda i: -I.cost[i])
    both, oa, ob = key(A & B), key(A - B), key(B - A)
    best = None
    for j in range(len(both) + 1):
        if 0 <= a - j <= len(oa) and 0 <= b - j <= len(ob):
            Q = q + both[j:] + oa[a - j:] + ob[b - j:]
            co = sum(I.cost[i] for i in Q)
            if best is None or co < best[0]:
                best = co, tuple(Q)
    return best


def solve(I, own, rho, sk):
    """Cheapest certificate with the given skeleton, or None."""
    R = reflect(I)
    lo = lower(I, own, rho, sk.beta, sk.cm, sk.Em, sk.X)
    up = lower(R, owner(R), rho, sk.beta, I.G - sk.cp, sk.Ep, tuple((I.G + 1 - y, s) for y, s in sk.Y))
    if lo is None or up is None:
        return None
    straddle = [i for i in range(len(I.L)) if I.L[i] <= sk.cm < I.U[i] and i not in sk.Em and I.d[i] != sk.beta]
    parts = [(sum(I.cost[i] for i in straddle), tuple(straddle)), lo[:2], up[:2]]
    if sk.beta is not None:
        mid = middle(I, own, rho, sk.beta, sk.cm, sk.cp, sk.Em, sk.Ep)
        forced = {i: s for i, s in lo[2].items() if I.d[i] == sk.beta}
        for i, s in up[2].items():
            if I.d[i] == sk.beta and forced.setdefault(i, s) != s:
                return None
        ne = neutral(I, sk.beta, sk.cm, sk.cp, forced, lo[3], up[3])
        if mid is None or ne is None:
            return None
        parts += [mid, ne]
    q = [i for p in parts for i in p[1]]
    assert len(q) == len(set(q)), "an item was decided twice"
    return sum(p[0] for p in parts), frozenset(q)
