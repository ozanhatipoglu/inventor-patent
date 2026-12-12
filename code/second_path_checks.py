import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table4
import mix3_random as mr
from aipatent_mix3 import _vbar_vec
from aipatent_model import pareto

res = pickle.load(open(sys.argv[1], "rb"))
print("(1) Break-even false-denial rate against exclusion, the economies of the k > 0 cells with k set to zero")
for phi in (0.5, 1.0):
    rec = sorted([x for x in res if (x["phi"], x["m"], x["kpos"]) == (phi, 1.0, True)], key=lambda x: x["i"])
    rec0 = [x for x in res if (x["phi"], x["m"], x["kpos"]) == (phi, 1.0, False)]
    ec = mr.economies(phi, True, 400); a0 = np.empty(400)
    for i, (q, io, eta, k) in enumerate(ec):
        assert abs(k - rec[i]["k"]) < 1e-15 and abs(eta - rec[i]["eta"]) < 1e-15
        wo = table4.w_origin(q, io, eta, 0.0)[0]; we = table4.w_origin(q, io, eta, 0.0, lo=io)[0]
        a0[i] = 1 - np.exp(-q.get("beta", q["theta"]) * (wo - we))
    ak = np.array([x["aE"] for x in rec]); d = ak - a0
    print(f"  phi={phi}: median with k>0 {np.median(ak):.4f}; same economies with k=0 {np.median(a0):.4f}; the k=0 cell of Table 4 (other draws) {np.median([x['aE'] for x in rec0]):.4f}")
    print(f"           rate lower with k>0 in {int(np.sum(d < 0))} of 400, higher in {int(np.sum(d > 0))}, equal in {int(np.sum(d == 0))}; smallest fall {-d.max():.4f}, largest fall {-d.min():.4f}, median fall {np.median(-d):.4f}")

def count_validating(theta, n, rho, delta, s, iota, eta, k, m, omega, mu):
    c, pib, ell = pareto(s, theta); Dl = rho + delta + mu - n; gam = iota / (1 + iota)
    A = omega * c * eta * m * k / Dl
    ebar = s / (1 + s) * min(gam / (1 + m * eta / Dl), Dl / (m * (Dl + eta)))
    est = (k * c * pib - gam) / (A - 1) if A != 1 else np.nan
    e = np.unique(np.concatenate([np.linspace(0, gam, 40001)[:-1], gam * np.logspace(-12, 0, 6001)[:-1], [0.0]]))
    X = (gam - e) / (Dl * k)
    f = X - c * _vbar_vec(mu, k * X, theta, n, rho, s, delta, iota, eta, m, omega)
    sg = np.sign(f); sg = sg[sg != 0]
    roots = int(np.sum(sg[1:] != sg[:-1]))
    j = np.where(np.sign(f[1:]) != np.sign(f[:-1]))[0]
    top = np.nan
    if len(j):
        fe = lambda ee: (gam - ee) / (Dl * k) - c * _vbar_vec(mu, np.array([(gam - ee) / Dl]), theta, n, rho, s, delta, iota, eta, m, omega)[0]
        lo, hi = e[j[0]], e[j[0] + 1]; flo = fe(lo)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.sign(fe(mid)) == np.sign(flo): lo = mid
            else: hi = mid
        top = 0.5 * (lo + hi)
    return A, est, ebar, roots, top, k * c * pib - gam

print("\n(2) Solutions of free entry on which idea holders validate")
ex = dict(theta=8.8102, n=0.00810, rho=0.02918, delta=0.00326, eta=0.29214, k=1.9915, iota=0.05839, m=1.0, s=0.005993, omega=0.8694, mu=0.004275)
A, est, ebar, roots, top, gap = count_validating(**ex)
print(f"  example: A = {A:.1f}, k c pibar - gamma = {gap:.4f}, e* = {est:.2e}, ebar = {ebar:.2e}; validating solutions found: {roots}")
rng = np.random.default_rng(31); inside = []; outside = []
for (q, io, eta, k) in mr.economies(0.5, True, 400) * 6:
    th = q["theta"]; m = float(rng.choice([1.0, 4.0])); om = rng.uniform(0.05, 1); s = rng.uniform(1e-4, 1) * io
    c, pib, ell = pareto(s, th); mu = rng.uniform(0.2, 1) * q["n"] / (q.get("beta", th) * ell)
    A, est, ebar, roots, top, gap = count_validating(th, q["n"], q["rho"], q["delta"], s, io, eta, k, m, om, mu)
    if A > 1 and gap > 0:
        (inside if est <= ebar else outside).append((roots, top, est))
ri = np.array([r for r, _, _ in inside]); ro = np.array([r for r, _, _ in outside])
print(f"  half a step, k in [0.02,0.6], m in {{1,4}}, omega in [0.05,1], s <= iota, mu between 0.2 and 1 times its value without machines:")
print(f"    draws with A > 1 and k c pibar > gamma: {len(inside) + len(outside)} of 2400")
print(f"    e* <= ebar: {len(inside)} draws; number of validating solutions: " + ", ".join(f"{v} in {int(np.sum(ri == v))}" for v in np.unique(ri))
      + f"; largest relative gap between the highest one and e*: {max(abs(t / e - 1) for _, t, e in inside):.1e}" if len(inside) else "")
print(f"    e* >  ebar: {len(outside)} draws; number of validating solutions: " + ", ".join(f"{v} in {int(np.sum(ro == v))}" for v in np.unique(ro)))
