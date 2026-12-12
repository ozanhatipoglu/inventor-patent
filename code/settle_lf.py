import numpy as np
from scipy.optimize import brentq
from aipatent_ext import solve, best
from aipatent_model import pareto
B = dict(theta=4.0, n=0.02, rho=0.04, delta=0.05)
def Wo(s, **p): return solve(s=s, mode="origin", **p)["W"]
def Wl(s, **p): return solve(s=s, mode="lf", **p)["W"]
def branches(iota, ms=(1.0, 2.0, 4.0), smax=1.0, **p):
    mo = ms[-1]
    wo, so = best(lambda s: Wo(s, iota=iota, m=mo, **p), 0.0, smax)
    we, _ = best(lambda s: Wo(s, iota=iota, m=mo, **p), iota, smax)
    wl = {m: best(lambda s: Wl(s, iota=iota, m=m, **p), 0.0, iota, step=min(0.004, iota / 8))[0] for m in ms}
    return wo, so, we, wl

print("A. Free, immediate follow-ons (k=0, eta=1e7). phi = theta*ln(1+iota) = follow-on in units of the mean human step")
print("   phi   iota  | W_origin  W_E     W_LF m=1  m=2     m=4    | cost: E only  full m=1  full m=4 | alpha*: E only  m=1    m=4")
for phi in (0.10, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0):
    io = np.expm1(phi / 4.0); wo, so, we, wl = branches(io, eta=1e7, k=0.0, **B)
    c0 = wo - we; c1 = wo - max(we, wl[1.0]); c4 = wo - max(we, wl[4.0])
    print(f"   {phi:4.2f}  {io:.6f} | {wo:7.4f}  {we:7.4f}  {wl[1.0]:7.4f}  {wl[2.0]:7.4f}  {wl[4.0]:7.4f} |   {c0:.4f}    {c1:.4f}    {c4:.4f}  |"
          f"   {1-np.exp(-4*c0):.3f}      {1-np.exp(-4*c1):.3f}  {1-np.exp(-4*c4):.3f}")

print("\nA2. Closed form for one holder (m=1) in the limit: X_LF = c_s*pibar(s)/((1+iota)*Delta), all else as under the origin test at the same s")
mx = 0.0; R_ok = True
rng = np.random.default_rng(1)
for _ in range(400):
    th = rng.uniform(1.5, 10); n = rng.uniform(0.005, 0.03); rho = n + rng.uniform(0.005, 0.06); de = rng.uniform(0.01, 0.2)
    io = rng.uniform(0.01, 0.8); s = rng.uniform(0, io)
    q = dict(theta=th, n=n, rho=rho, delta=de)
    a = solve(s=s, iota=io, eta=1e7, k=0.0, m=1.0, mode="lf", **q); o = solve(s=s, iota=io, eta=1e7, k=0.0, mode="origin", **q)
    c, pib, ell = pareto(s, th)
    X = c * pib / ((1 + io) * o["Delta"])
    w = np.log(X) / th - (1 + 1 / th) * np.log(o["Lam"] + X * o["mu"] / c) - o["L"]
    mx = max(mx, abs(w - a["W"]))
    if o["h"] <= 1 / (1 + th) and a["W"] > o["W"] + 1e-9: R_ok = False
print(f"   max |closed form - solver| over 400 draws: {mx:.1e};  W_LF(m=1) <= W_origin at the same step whenever h <= 1/(1+theta): {R_ok}")

print("\nB. General economy, baseline, follow-on = half a mean human step (iota=0.1331). Entries: cost of size test in log points x100 (winning branch)")
io = np.expm1(0.5 / 4.0)
for m in (1.0, 4.0):
    print(f"   m = {m:g} holders        k=0            k=0.05         k=0.2          k=0.5")
    for eta in (0.1, 0.5, 2.0, 10.0):
        row = []
        for k in (0.0, 0.05, 0.2, 0.5):
            wo, so, we, wl = branches(io, ms=(m,), eta=eta, k=k, **B)
            row.append(f"{100*(wo-we):5.2f}->{100*(wo-max(we, wl[m])):5.2f} ({'LF' if wl[m] > we else 'E '})")
        print(f"   eta={eta:5.1f}   " + "  ".join(row))

print("\nC. Random economies: is W_origin >= W_LF, and how often does LF beat E?")
rng = np.random.default_rng(2); n_lf = {1.0: 0, 4.0: 0}; n_viol = {1.0: 0, 4.0: 0}; worst = {1.0: 0.0, 4.0: 0.0}; N = 400; ex = None
for i in range(N):
    th = rng.uniform(1.5, 10); n = rng.uniform(0.005, 0.03); q = dict(theta=th, n=n, rho=n + rng.uniform(0.005, 0.06), delta=rng.uniform(0.01, 0.2))
    eta = n * np.exp(rng.uniform(np.log(0.67), np.log(400))); k = rng.choice([0.0, rng.uniform(0.02, 0.6)]); io = np.expm1(rng.uniform(0.05, 2.0) / th)
    for m in (1.0, 4.0):
        wo, so, we, wl = branches(io, ms=(m,), eta=eta, k=k, **q)
        n_lf[m] += wl[m] > we + 1e-10
        if wl[m] > wo + 1e-9:
            n_viol[m] += 1
            if wl[m] - wo > worst[m]: worst[m] = wl[m] - wo; ex = (m, q, eta, k, io, wl[m] - wo)
for m in (1.0, 4.0):
    print(f"   m={m:g}: LF beats E in {n_lf[m]} of {N};  LF beats the origin test in {n_viol[m]} (largest margin {worst[m]:.4f})")
if ex: print("   example where LF beats origin:", ex[0], {a: round(b, 4) for a, b in ex[1].items()}, "eta=%.4f k=%.3f iota=%.4f margin=%.5f" % ex[2:])
