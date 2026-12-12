import math, sys, json, time, numpy as np
from scipy.optimize import differential_evolution
from model import *
N0 = 0.02
def psi(s, th): return (1 + s) ** (-th) * (s + 1 / (1 + th))
def econ(th, la, lb, le):
    a, b, e = math.exp(la), math.exp(lb), math.exp(le)
    P = dict(th=th, n=N0, rho=N0 * (1 + b), de=N0 * a); eta = e * N0
    sN = maximise(lambda s: WN_x(math.log1p(s), **P), 0.0, hi_x=3.0, ngrid=300, refine=6)[0]
    return P, eta, sN
def best(f, sN, n=301):
    xs = np.concatenate([np.linspace(0, math.log1p(3 * sN), n), np.linspace(math.log1p(3 * sN), 1.5, 20)[1:]])
    v = np.array([f(math.expm1(x)) for x in xs]); j = int(np.argmax(v)); a, b = xs[max(j - 1, 0)], xs[min(j + 1, len(xs) - 1)]; bx, bv = xs[j], v[j]
    for _ in range(3):
        g = np.linspace(a, b, 21); w = [f(math.expm1(x)) for x in g]; i = int(np.argmax(w))
        if w[i] > bv: bv, bx = w[i], g[i]
        a, b = g[max(i - 1, 0)], g[min(i + 1, 20)]
    return math.expm1(bx)
LOG = []
def S1(v):
    th, la, lb, le, frac = v; P, eta, sN = econ(th, la, lb, le); io_on = frac * sN; k = (io_on / (1 + io_on)) / psi(sN, th); val = -9.0
    for r in np.linspace(max(1.0005, frac - 0.03), frac + 0.15, 16):
        io = r * sN; s = best(lambda s_: solve(s_, io, eta=eta, k=k, **P), sN)
        val = max(val, r if s >= io else (s - io) / sN)
    LOG.append((val, list(map(float, v)))); return -val
def S1p(v):
    th, la, lb, le, frac = v; P, eta, sN = econ(th, la, lb, le); io_on = frac * sN; k = (io_on / (1 + io_on)) / psi(sN, th); val = -9.0
    for r in np.linspace(max(1.0005, frac - 0.03), frac + 0.15, 16):
        io = r * sN; s = best(lambda s_: solve(s_, io, eta=eta, k=k, **P), max(sN, io))
        val = max(val, th * math.log1p(io) if s >= io else (s - io) / sN - 1.0)
    LOG.append((val, list(map(float, v)))); return -val
def S2(v):
    th, la, lb, le, frac = v; P, eta, sN = econ(th, la, lb, le); sm = 1 / ((1 + th) * (th - 1))
    if sN > sm: LOG.append((-1 - (sN - sm) / sm, list(map(float, v)))); return 1 + (sN - sm) / sm
    io_on = frac * sN; k = (io_on / (1 + io_on)) / psi(sN, th)
    ss = [best(lambda s_: solve(s_, io, eta=eta, k=k, **P), sN) for io in io_on * np.linspace(0.985, 1.10, 24)]
    val = float(np.max(np.diff(ss))) / sN; LOG.append((val, list(map(float, v)))); return -val
def S2b(v):
    th, la, lb, le, frac = v; P, eta, sN = econ(th, la, lb, le); sm = 1 / ((1 + th) * (th - 1))
    if sN > sm: LOG.append((-9 - (sN - sm) / sm, list(map(float, v)))); return 9 + (sN - sm) / sm
    io_on = frac * sN; k = (io_on / (1 + io_on)) / psi(sN, th); ios = io_on * np.linspace(0.985, 1.10, 24)
    ss = np.array([best(lambda s_: solve(s_, io, eta=eta, k=k, **P), sN) for io in ios])
    used = np.array([io / (1 + io) > k * psi(s, th) for io, s in zip(ios, ss)])
    d = np.diff(ss) / sN / (np.diff(ios) / sN); m = used[1:]
    val = float(d[m].max()) if m.any() else -5.0
    LOG.append((val, list(map(float, v)))); return -val
def S3(v):
    th, la, lb, le, lk = v; P, eta, sN = econ(th, la, lb, le); k = math.exp(lk); ib = math.sqrt(1 + sN) - 1; val = -9.0
    for r in (0.3, 0.6, 0.85, 1.0):
        io = r * ib; s = best(lambda s_: solve(s_, io, eta=eta, k=k, **P), sN); val = max(val, (io - s) / sN)
    LOG.append((val, list(map(float, v)))); return -val
import os
THMAX = float(os.environ.get('THMAX', '10'))
B4 = [(1.5, THMAX), (math.log(1 / 3), math.log(40)), (math.log(1 / 6), math.log(12)), (math.log(0.67), math.log(400))]
which, seed, maxiter = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
caseA = [9.666, math.log(0.0355 / 0.0285), math.log((0.038 - 0.0285) / 0.0285), math.log(1.6277 / 0.0285)]
if which == "S1": f, bnds, x0 = S1, B4 + [(0.9, 1.6)], caseA + [1.12]
if which == "S1p": f, bnds, x0 = S1p, B4 + [(0.9, 3.0)], [22.171, 0.4, -1.3, 5.7844, 1.6]
if which == "S2": f, bnds, x0 = S2, B4 + [(0.5, 1.6)], [5.0, math.log(1.0), math.log(0.3), math.log(50.0), 1.0]
if which == "S2b": f, bnds, x0 = S2b, B4 + [(0.5, 1.6)], [5.0, math.log(1.0), math.log(0.3), math.log(50.0), 1.0]
if which == "S3": f, bnds, x0 = S3, B4 + [(math.log(0.005), math.log(3.0))], [4.0, math.log(2.5), 0.0, math.log(10.0), math.log(0.05)]
t0 = time.time()
r = differential_evolution(f, bnds, seed=seed, maxiter=maxiter, popsize=8, polish=False, x0=x0, tol=0, atol=0, init="sobol")
LOG.sort(key=lambda t: -t[0])
print(f"{which} seed {seed}: {len(LOG)} evaluations in {time.time()-t0:.0f}s; largest value {LOG[0][0]:.5f} at {[round(x, 4) for x in LOG[0][1]]}")
print("   distribution of objective over all evaluations (min, median, 95th, max):", [round(float(x), 5) for x in np.percentile([l[0] for l in LOG], [0, 50, 95, 100])])
json.dump(LOG[:50], open(f"adv_{which}_{seed}_th{int(THMAX)}.json", "w"))
