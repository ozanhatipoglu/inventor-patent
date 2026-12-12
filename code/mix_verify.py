import numpy as np
from aipatent_ext import solve
from aipatent_mix import solve_mix
from aipatent_model import pioneer_value_C, pioneer_value_D, pareto
from fg_limit import W_fg

rng = np.random.default_rng(20261202)
def draw(kpos=True, hi_theta=20):
    th = rng.uniform(1.5, hi_theta); be = th * rng.uniform(0.05, 1); n = rng.uniform(0.005, 0.03)
    q = dict(theta=th, beta=be, n=n, rho=n + rng.uniform(0.005, 0.06), delta=rng.uniform(0.01, 0.2))
    io = rng.uniform(0.01, 0.6); s = rng.uniform(0, io)
    eta = n * np.exp(rng.uniform(np.log(0.67), np.log(400))); k = rng.uniform(0.0, 0.6) if kpos else 0.0
    return q, io, s, eta, k

e0 = 0.0; e1 = {1.0: 0.0, 2.0: 0.0, 4.0: 0.0}; nN = {1.0: 0, 2.0: 0, 4.0: 0}; tot = 0.0; gr = 0.0; incons = 0; N = 600
for _ in range(N):
    q, io, s, eta, k = draw()
    a = solve_mix(s=s, iota=io, eta=eta, k=k, m=4.0, omega=0.0, **q); b = solve(s=s, iota=io, eta=eta, k=k, vs=1.0, mode="origin", **q)
    e0 = max(e0, abs(a["W"] - b["W"])); tot = max(tot, abs(a["total"] - 1)); gr = max(gr, abs(a["growth"] - q["n"] / q["beta"]))
    for m in e1:
        a = solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=1.0, **q); b = solve(s=s, iota=io, eta=eta, k=k, m=m, mode="lf", **q)
        e1[m] = max(e1[m], abs(a["W"] - b["W"])); nN[m] += a["regime"] == "N"; incons += not a["consistent"]
        tot = max(tot, abs(a["total"] - 1)); gr = max(gr, abs(a["growth"] - q["n"] / q["beta"]))
        om = rng.uniform(0.02, 0.98); a = solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=om, **q)
        tot = max(tot, abs(a["total"] - 1)); gr = max(gr, abs(a["growth"] - q["n"] / q["beta"])); incons += not a["consistent"]
print(f"1. omega=0 vs origin-test solver, {N} draws with k in [0,0.6]: max |dW| = {e0:.1e}")
print(f"2. omega=1 vs laissez-faire solver, m=1,2,4: max |dW| = " + ", ".join(f"{v:.1e}" for v in e1.values())
      + f"   (no-follow-on fallback in {nN[1.0]}, {nN[2.0]}, {nN[4.0]} draws)")
print(f"4. max |sum of state shares - 1| = {tot:.1e};  max |growth - n/beta| = {gr:.1e};  fallback not an equilibrium in {incons} of {6*N} solves")

for m in (1.0, 2.0, 4.0):
    mx = {1e6: 0.0, 1e8: 0.0, 1e10: 0.0}; cnt = 0
    for _ in range(300):
        q, io, s, eta, k = draw(kpos=False)
        if m > 1:
            io = rng.uniform(0.01, 0.5 / (m - 1)); s = rng.uniform(0, io)
            lam = max(1 / (1 - (m - 1) * io), 1 + s)
            if ((1 + s) / lam) ** q["theta"] < 1e-3: continue
        om = rng.uniform(0.05, 0.95); cf = W_fg(s, io, om, m, **q)
        if not np.isfinite(cf): continue
        cnt += 1
        for e in mx: mx[e] = max(mx[e], abs(cf - solve_mix(s=s, iota=io, eta=e, k=0.0, m=m, omega=om, **q)["W"]))
    print(f"3. m={m:g}, interior omega, {cnt} draws: max |closed form - solver| at eta=1e6, 1e8, 1e10: " + ", ".join(f"{v:.1e}" for v in mx.values()))

multi = 0; M = 300
for _ in range(M):
    q, io, s, eta, k = draw(); k = max(k, 0.02); m = rng.choice([1.0, 2.0, 4.0]); om = rng.uniform(0.05, 1.0)
    r = solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=om, **q)
    if r["regime"] == "N": continue
    th, n, rho, dl = q["theta"], q["n"], q["rho"], q["delta"]; c = pareto(s, th)[0]; mu = r["mu"]
    f = lambda X: X - c * ((1 - om) * pioneer_value_C(mu, k * X, th, n, rho, s, dl, io, eta, 1.0)[0] + om * pioneer_value_D(mu, k * X, th, n, rho, s, dl, io, eta, m)[0])
    g = np.array([f(x) for x in np.linspace(1e-9, 3 * r["X"], 400)])
    multi += np.sum(np.sign(g[1:]) != np.sign(g[:-1])) > 1
print(f"5. more than one root of the free-entry condition on (0, 3X] at the solved mu: {multi} of {M} draws")

e6 = 0.0
for _ in range(300):
    q, io, s, eta, k = draw(); m = rng.choice([1.0, 2.0, 4.0]); om = rng.uniform(0, 1.0); al = rng.uniform(0.02, 0.6)
    a = solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=om, alpha=al, **q); b = solve_mix(s=s, iota=io, eta=eta, k=(1 - al) * k, m=m, omega=om, **q)
    if a["regime"] != b["regime"]: continue
    e6 = max(e6, abs(a["W"] - b["W"] - np.log(1 - al) / q["beta"]))
print(f"6. scaling identity W(alpha;k) = W(0;(1-alpha)k) + ln(1-alpha)/beta, 300 draws: max error {e6:.1e}")
