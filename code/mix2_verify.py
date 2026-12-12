import sys, numpy as np
sys.path.insert(1, sys.argv[1])
import independent_model as am
from aipatent_mix import solve_mix
from aipatent_mix2 import solve_mix2

rng = np.random.default_rng(20261203)
def draw(kpos=True):
    th = rng.uniform(1.5, 21); be = th * rng.uniform(0.05, 1); n = rng.uniform(0.005, 0.03)
    io = rng.uniform(0.01, 0.6); s = rng.uniform(0, io)
    q = dict(theta=th, beta=be, n=n, rho=n + rng.uniform(0.005, 0.06), delta=rng.uniform(0.001, 0.2))
    return q, io, s, n * np.exp(rng.uniform(np.log(0.3), np.log(1000))), (rng.uniform(0, 0.8) if kpos else 0.0), float(rng.choice([1, 2, 3, 4, 8, 30]))

e1 = 0.0
for _ in range(1500):
    q, io, s, eta, k, m = draw(); om = rng.choice([0.0, 1.0, rng.uniform()])
    e1 = max(e1, abs(solve_mix2(s=s, iota=io, eta=eta, k=k, m=m, omega=om, shelve=False, **q)["W"] - solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=om, **q)["W"]))
print(f"1. shelve=False against aipatent_mix.solve_mix, 1500 economies: max |dW| = {e1:.1e}")

res = np.zeros(4); nmix = nN = nsh = 0; dW = []; tot = 0.0
for _ in range(3000):
    q, io, s, eta, k, m = draw(); om = rng.choice([1.0, rng.uniform(), rng.uniform()])
    r = solve_mix2(s=s, iota=io, eta=eta, k=k, m=m, omega=om, **q)
    if r["regime"] == "N": nN += 1; continue
    nmix += 1; tot = max(tot, abs(r["total"] - 1))
    p = dict(q, iota=io, s=s, eta=eta, k=k, m=m, allow_shelve=True)
    a = am.assemble(r["mu"], r["X"], om, p)
    res = np.maximum(res, [abs(a["fe"]) / r["X"], abs(a["gr"]) / q["n"], abs(a["W"] - r["W"]), abs(a["used"] - r["used"])])
    if r["shelved"] > 1e-6:
        nsh += 1; dW.append(r["W"] - solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=om, **q)["W"])
print(f"2. the solver's path in the independent model's equations (shelving allowed), {nmix} validating paths: free-entry residual/X {res[0]:.1e}, growth residual/n {res[1]:.1e}, |dW| {res[2]:.1e}, |d used| {res[3]:.1e};"
      f" shares sum to one within {tot:.1e}; no-follow-on fallback {nN}")
dW = np.array(dW)
print(f"4. shelving chosen by more than 1e-6 of pioneers in {nsh} of {nmix}; W(shelving) - W(no shelving) at the same step: median {np.median(dW):+.5f}, min {dW.min():+.5f}, max {dW.max():+.5f}")

n3 = 0
for _ in range(1500):
    q, io, s, eta, k, m = draw(kpos=False); om = rng.uniform(0.02, 1.0)
    n3 += solve_mix2(s=s, iota=io, eta=eta, k=0.0, m=m, omega=om, **q)["shelved"] > 0
print(f"3. k = 0: shelving chosen in {n3} of 1500 economies")

cases = [dict(theta=8.08, m=4.0, k=0.588, s=0.0, iota=0.0638, eta=1.266, omega=1.0), dict(theta=9.33, m=4.0, k=0.582, s=0.0, iota=0.0551, eta=0.303, omega=1.0)]
print("5. free-entry roots with g >= 0 at the solved mu, 2000-point grid, in randomly drawn economies (m in {2,4}, k in [0.02,0.6], omega in [0.3,1]):")
r5 = np.random.default_rng(11); multi = {False: 0, True: 0}; M = 4000; ex = []
for i in range(M):
    th = r5.uniform(1.5, 10); n = r5.uniform(0.005, 0.03)
    q = dict(theta=th, n=n, delta=n * np.exp(r5.uniform(np.log(1 / 3), np.log(40))), rho=n * (1 + np.exp(r5.uniform(np.log(1 / 6), np.log(12)))))
    eta = n * np.exp(r5.uniform(np.log(0.67), np.log(400))); k = r5.uniform(0.02, 0.6); io = np.expm1(r5.choice([0.5, 1.0]) / th)
    m = float(r5.choice([2, 4])); s = r5.choice([0.0, r5.uniform(0, io)]); om = r5.uniform(0.3, 1.0)
    for sh in (False, True):
        r = solve_mix2(s=s, iota=io, eta=eta, k=k, m=m, omega=om, shelve=sh, **q)
        if r["regime"] == "N": continue
        p = dict(q, iota=io, s=s, eta=eta, k=k, m=m, allow_shelve=sh)
        roots = am.X_roots(r["mu"], om, p, ngrid=400)
        if len(roots) > 1:
            multi[sh] += 1
            if len(ex) < 6: ex.append((i, sh, th, m, k, eta, om, r["X"], [round(x, 5) for x in roots]))
print(f"   more than one root: without shelving {multi[False]} of {M}; with shelving {multi[True]} of {M}")
for x in ex: print("   draw %d shelving=%s theta=%.2f m=%g k=%.3f eta=%.3f omega=%.3f solver X=%.5f roots %s" % x)

e6 = 0.0; c6 = 0
for _ in range(600):
    q, io, s, eta, k, m = draw(); om = rng.uniform(0, 1.0); al = rng.uniform(0.02, 0.6)
    a = solve_mix2(s=s, iota=io, eta=eta, k=k, m=m, omega=om, alpha=al, **q); b = solve_mix2(s=s, iota=io, eta=eta, k=(1 - al) * k, m=m, omega=om, **q)
    if a["regime"] != b["regime"]: continue
    c6 += 1; e6 = max(e6, abs(a["W"] - b["W"] - np.log(1 - al) / q["beta"]))
print(f"6. identity W(alpha;k) = W(0;(1-alpha)k) + ln(1-alpha)/beta with shelving, {c6} economies: max error {e6:.1e}")

q = dict(theta=4.0, n=0.02, rho=0.04, delta=0.05); kw = dict(s=0.03, iota=0.08, eta=0.2, m=1.0, omega=1.0)
from scipy.optimize import brentq
k0 = brentq(lambda k: solve_mix(k=k, **kw, **q)["g"] if solve_mix(k=k, **kw, **q)["regime"] == "mix" else -1e-9, 0.2, 0.6, xtol=1e-12)
for lab, f in (("no shelving", lambda k: solve_mix(k=k, **kw, **q)), ("shelving", lambda k: solve_mix2(k=k, **kw, **q))):
    lo, hi = f(k0 - 1e-7), f(k0 + 1e-7)
    print(f"7. baseline parameters, one holder, laissez-faire, g = 0 at k = {k0:.5f}; {lab}: W just below {lo['W']:.5f} ({lo['regime']}, used {lo['used']:.3f}), just above {hi['W']:.5f} ({hi['regime']})")
