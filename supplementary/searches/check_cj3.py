import math, random, sys, time, json
import numpy as np
from model import *
rng = random.Random(int(sys.argv[1]))
fixed_draws = int(sys.argv[2].split("=",1)[1]) if sys.argv[2].startswith("draws=") else None
budget = float(sys.argv[2]) if fixed_draws is None else math.inf
out = []
t0 = time.time()

def argmax_s(f, sN):
    xs = list(np.linspace(0, 4 * sN, 61)) + list(np.exp(np.linspace(math.log(4 * sN), math.log(2.0), 40))[1:])
    v = [f(math.expm1(x)) for x in xs]; order = np.argsort(v)[::-1]; best = (v[order[0]], xs[order[0]]); second = None
    cands = []
    for j in order[:2]:
        lo, hi = xs[max(j - 1, 0)], xs[min(j + 1, len(xs) - 1)]; loc = (v[j], xs[j])
        for _ in range(4):
            g = np.linspace(lo, hi, 21); w = [f(math.expm1(x)) for x in g]; i = int(np.argmax(w))
            if w[i] > loc[0]: loc = (w[i], g[i])
            lo, hi = g[max(i - 1, 0)], g[min(i + 1, 20)]
        cands.append(loc)
    cands.sort(reverse=True)
    return math.expm1(cands[0][1]), cands[0][0], (cands[0][0] - cands[1][0], abs(math.expm1(cands[0][1]) - math.expm1(cands[1][1])))

while (len(out) < fixed_draws if fixed_draws is not None else time.time() - t0 < budget):
    th = rng.uniform(1.5, 10); n = rng.uniform(0.005, 0.03)
    P = dict(th=th, n=n, rho=n + rng.uniform(0.005, 0.06), de=rng.uniform(0.01, 0.2))
    eta = math.exp(rng.uniform(math.log(0.02), math.log(2))); k = math.exp(rng.uniform(math.log(0.02), math.log(0.6)))
    sN = maximise(lambda s: WN_x(math.log1p(s), **P), 0.0, hi_x=3.0, ngrid=300, refine=6)[0]; ib = math.sqrt(1 + sN) - 1
    ios = np.exp(np.linspace(math.log(0.3 * ib), math.log(6 * sN), 34))
    ss = np.array([argmax_s(lambda s: solve(s, io, eta=eta, k=k, **P), sN)[0] for io in ios])
    tol = 2e-4 * sN + 1e-7
    up = float(np.max(np.diff(ss))); free = ss >= ios - tol
    nfree = int(free.sum()); interval = bool(np.all(free[:nfree])) and not bool(np.any(free[nfree:]))
    thr_lo = float(ios[nfree - 1]) if nfree else 0.0; thr_hi = float(ios[nfree]) if nfree < len(ios) else float('inf')
    inside = (thr_hi >= ib * (1 - 1e-6)) and (thr_lo <= sN * (1 + 1e-6))
    out.append(dict(P, eta=eta, k=k, sN=sN, ib=ib, up=up, tol=tol, interval=interval, thr_lo=thr_lo, thr_hi=thr_hi, inside=inside))
json.dump(out, open(f"cj3_{sys.argv[1]}.json", "w")); print(len(out), "draws")
