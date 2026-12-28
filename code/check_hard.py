"""Checks of the reduction. Use --fixed <workers> for the paper's fixed seed batches,
or <seconds> <workers> for a time-limited smoke test."""
import itertools
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

import hardness as H
import milp

HEIGHTS = [(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (2, 4), (3, 5)]


def rand_cover(rng, m, x, y):
    ev = list(range(2 * m)); rng.shuffle(ev)
    iv = [tuple(sorted(ev[2 * j:2 * j + 2])) + (rng.choice([x, y]),) for j in range(m)]
    g = int(np.gcd(x, y)); need = [0]
    for q in range(1, 2 * m):
        live = sum(h for s, e, h in iv if s < q <= e)
        # Include demands between attainable multiples for non-coprime heights.
        need.append(rng.randint(-g, live))
    return iv, need + [0]


def running(sec, t0, completed):
    if isinstance(sec,tuple):
        return completed < sec[0]
    return time.time() - t0 < sec


def embed(seed, sec):
    """Step 2: fewest intervals that meet the demand = fewest queries, over all query sets of core and
    neutral items (neutral items are interchangeable, known items have nothing to query)."""
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while running(sec,t0,n_):
        x, y = rng.choice(HEIGHTS); m = rng.randint(1, 6); iv, need = rand_cover(rng, m, x, y)
        I = H.cover_to_certificate(iv, need, x, y); l, t, u, d = (I[q] for q in "ltud")
        cover = np.array([[s < g <= e for g in range(2 * m + 1)] for s, e, _ in iv]) * np.array([h for *_, h in iv])[:, None]
        want = got = 10 ** 9
        for q in itertools.product([0, 1], repeat=m):
            if (np.array(q) @ cover >= need).all():
                want = min(want, sum(q))
            for z in range(m - sum(q) + 1):
                Q = np.zeros(len(l), bool); Q[:m] = q; Q[m:m + z] = True
                if sum(q) + z < got and H.least(np.where(Q, t, l), np.where(Q, t, u), d, I["k"], I["G"]) >= 0:
                    got = sum(q) + z
        n_ += 1; pos += want > 0; bad += want != got
    return "step 2, all query sets", n_, bad, pos


def embed_ip(seed, sec):
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    skipped = 0
    while running(sec,t0,n_+skipped):
        x, y = rng.choice(HEIGHTS[:6]); m = rng.randint(3, 7); iv, need = rand_cover(rng, m, x, y)
        I = H.cover_to_certificate(iv, need, x, y)
        kept = H.max_kept(iv, [sum(h for s, e, h in iv if s < g <= e) - need[g] for g in range(2 * m + 1)])
        got = milp.solve(*(I[q].tolist() for q in "ltu"), I["G"], I["d"].tolist(), I["k"], 0, W=[-x, 0, y])
        if got is None or kept is None:
            skipped += 1
            continue
        n_ += 1; pos += kept < m; bad += got != m - kept
    return "step 2, integer program on the whole instance", n_, bad, pos, skipped


def tests(seed, sec):
    """Step 1 with random test lists on 2-3 triples: the target is reached <=> a valid sequence exists."""
    rng = random.Random(seed); t0 = time.time(); n_ = bad = pos = 0
    while running(sec,t0,n_):
        m = rng.choice([2, 2, 3]); a, b = rng.choice([(1, 2), (2, 3), (1, 5)]); T = []
        for _ in range(rng.randint(10, 45) if m == 2 else rng.randint(10, 60)):
            A, B = rng.sample(range(m), 2); T.append((A, rng.randint(1, 3), B, rng.randint(1, 3)))
        iv, caps, full, snaps, cols = H.rows_to_cover(m, T, a, b); want = H.sequence_exists(m, T)
        n_ += 1; pos += not want; bad += H.target_reached(iv, caps, 2 * m, snaps, cols)[0] != want
        if n_ % 50 == 0 and len(T) < 12:                 # the target is also the true maximum when reached
            got = H.max_kept(iv, caps, 5)
            bad += got is not None and ((got == full) != want or got > full)
    return "step 1, random tests", n_, bad, pos


def graphs(_, sec):
    """Lemma on colourings: every graph with at most 4 vertices, state search only."""
    n_ = bad = pos = 0
    for n in range(1, 5):
        E = list(itertools.combinations(range(n), 2))
        for s in range(1 << len(E)):
            e = [E[i] for i in range(len(E)) if s >> i & 1]
            col = any(all(c[a] != c[b] for a, b in e) for c in itertools.product(range(3), repeat=n))
            n_ += 1; pos += not col; bad += H.sequence_exists(2 * n, H.tests_of_graph(n, e)) != col
    return "colouring lemma, all graphs with up to 4 vertices", n_, bad, pos


GRAPHS = {"triangle": (3, [(0, 1), (0, 2), (1, 2)], True),
          "K4": (4, list(itertools.combinations(range(4), 2)), False),
          "K4 minus an edge": (4, list(itertools.combinations(range(4), 2))[1:], True)}


def call(job):
    f, s, sec = job
    return f(s, sec)


def whole(name, sec):
    """The full step 1 for a graph, light = 1 and heavy = 2, decided by a state sweep."""
    n, e, col = GRAPHS[name]; t0 = time.time()
    iv, caps, full, snaps, cols = H.rows_to_cover(2 * n, H.tests_of_graph(n, e), 1, 2)
    got, most = H.target_reached(iv, caps, 4 * n, snaps, cols, n > 3)
    return f"step 1 for {name} ({len(iv)} intervals): target reached {got}, 3-colourable {col}, at most {most} states, {time.time() - t0:.0f} s", 1, int(got not in (col, None)), int(got is None)


if __name__ == "__main__":
    fixed, pc = sys.argv[1]=="--fixed", int(sys.argv[2])
    jobs = [(graphs,0,0)] + [(whole,g,0) for g in GRAPHS]
    if fixed:
        # Neither the seed schedule nor the number of cases depends on worker speed.
        for i in range(40):
            jobs += [(embed,27000+3*i,(2000,)),(tests,27001+3*i,(500,)),
                     (embed_ip,27002+3*i,(250,))]
    else:
        jobs.extend(((embed,tests,embed_ip)[i % 3],900+i,float(sys.argv[1])) for i in range(max(3,pc-4)))
    out = {}
    with Pool(pc) as p:
        for i,x in enumerate(p.imap_unordered(call, jobs),1):
            out.setdefault(x[0], []).append(x)
            if fixed and i % 20 == 0:
                print(f"finished {i}/{len(jobs)} batches", flush=True)
            if x[0].startswith("step 1 for"):
                print(x[0], flush=True)
    for name, y in out.items():
        if not name.startswith("step 1 for"):
            print(f"{name}: {sum(x[1] for x in y)} cases, {sum(x[2] for x in y)} wrong, nontrivial {sum(x[3] for x in y)}")
    print("incomplete step 2 IP comparisons",sum(x[4] for y in out.values() for x in y if len(x)>4))
    wrong = sum(x[2] for y in out.values() for x in y)
    print("wrong in total", wrong)
    if wrong:
        raise SystemExit(1)
