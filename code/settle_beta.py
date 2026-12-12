import numpy as np
from scipy.optimize import brentq, minimize_scalar
from aipatent_ext import solve, best
rng = np.random.default_rng(20261128)
def draw():
    th = rng.uniform(1.5, 25); n = rng.uniform(0.005, 0.03)
    return dict(theta=th, beta=th * rng.uniform(0.03, 1.0), n=n, rho=n * (1 + np.exp(rng.uniform(np.log(1 / 6), np.log(12)))), delta=n * np.exp(rng.uniform(np.log(1 / 3), np.log(40))))
WN = lambda s, **q: solve(s=s, eta=0.0, **q)["W"]

mx = 0.0; mn = np.inf
for _ in range(3000):
    q = draw(); th, be, n, rho, de = q["theta"], q["beta"], q["n"], q["rho"], q["delta"]
    mu0 = n * th / be; D0 = rho + de + mu0 - n; Q0 = 1 - mu0 / ((1 + th) * (mu0 + de)) + mu0 / ((1 + th) * D0); kb = th * (1 + be) / (be * (1 + th))
    form = th * mu0 / (be * D0) - kb * mu0 ** 2 / (Q0 * D0 ** 2) + mu0 ** 2 / (mu0 + de) ** 2 * (kb / Q0 - 1)
    h = 1e-7; fd = (WN(h, **q) - WN(0.0, **q)) / h
    mx = max(mx, abs(fd - form) / abs(form)); mn = min(mn, form * be)
print(f"(a) W_N'(0): closed form vs finite difference, 3000 draws with beta/theta in [0.03,1]: max relative gap {mx:.1e}; smallest beta*W_N'(0) = {mn:.3e}")

bad = 0
for _ in range(1500):
    q = draw(); g = np.concatenate([np.linspace(0, 0.01, 401), np.linspace(0.01, 3, 600)[1:]])
    v = np.array([WN(s, **q) for s in g]); dv = np.sign(np.diff(v)); dv = dv[dv != 0]
    bad += int(np.sum(np.diff(dv) != 0) != 1 or dv[0] < 0)
print(f"(b) W_N single-peaked on [0,3]: violated in {bad} of 1500 draws")

mx = 0.0
for _ in range(1000):
    q = draw(); s = rng.uniform(0, 0.6); io = rng.uniform(0.005, 0.6)
    w = solve(s=s, iota=io, eta=1e8, k=0.0, mode="origin", **q)["W"]
    mx = max(mx, abs(w - q["theta"] / q["beta"] * np.log1p(io) - WN((1 + s) * (1 + io) - 1, **q)))
print(f"(c) limit map with beta, 1000 draws (eta=1e8, k=0): max difference {mx:.1e}")

mx = 0.0
for _ in range(300):
    q = draw(); s = rng.uniform(0, 0.4); io = rng.uniform(0.02, 0.6); eta = rng.uniform(0.02, 2); k = rng.uniform(0.02, 0.6); al = rng.uniform(0.05, 0.7)
    a = solve(s=s, iota=io, eta=eta, k=k, alpha=al, **q)["W"]; b = solve(s=s, iota=io, eta=eta, k=k * (1 - al), **q)["W"] + np.log(1 - al) / q["beta"]
    mx = max(mx, abs(a - b))
print(f"(d) false-denial identity with beta, 300 draws: max difference {mx:.1e}")

print("(e) limit economy, alpha* = 1-exp(-beta*cost), 400 draws per phi with beta/theta in [0.03,1]:  phi | formula | min  median  max")
for phi in (0.25, 0.5, 1.0, 2.0):
    out = []
    for _ in range(400):
        q = draw(); io = np.expm1(phi / q["theta"])
        sN = minimize_scalar(lambda s: -WN(s, **q), bounds=(0, 3), method="bounded", options=dict(xatol=1e-9)).x
        cost = WN(max(io, sN), **q) - WN(max((1 + io) ** 2 - 1, sN), **q); out.append(1 - np.exp(-q["beta"] * cost))
    print(f"      {phi:4.2f} | {1-np.exp(-phi)*(1+2*phi)/(1+phi):.3f} | {min(out):.3f}  {np.median(out):.3f}  {max(out):.3f}")

print("(f) calibrations: theta from the mean step, beta = n/growth.  Follow-on = half a mean step.")
print("    theta  beta   n     growth  mean step | s_N*    thr*theta  patents/line-yr  research share | iota    cost(%c)  alpha*  | LF(m=1) better than exclusion?")
for th, n, g in ((4.0, 0.02, 0.005), (4.0, 0.01, 0.015), (8.7, 0.01, 0.015), (15.0, 0.01, 0.015), (21.0, 0.01, 0.015), (15.0, 0.01, 0.010), (15.0, 0.01, 0.020), (15.0, 0.02, 0.015)):
    q = dict(theta=th, beta=n / g, n=n, rho=0.04, delta=0.05)
    sN = minimize_scalar(lambda s: -WN(s, **q), bounds=(0, 3), method="bounded", options=dict(xatol=1e-10)).x
    o = solve(s=sN, eta=0.0, **q); io = np.expm1(0.5 / th)
    cost = WN(max(io, sN), **q) - WN(max((1 + io) ** 2 - 1, sN), **q)
    wl, _ = best(lambda s: solve(s=s, iota=io, eta=1e7, k=0.0, m=1.0, mode="lf", **q)["W"], 0.0, io, step=io / 16)
    we = q["theta"] / q["beta"] * np.log1p(io) + WN(max((1 + io) ** 2 - 1, sN), **q)
    print(f"    {th:5.1f}  {n/g:4.2f}  {n:.2f}  {100*g:4.1f}%   {100*(np.exp(1/th + np.log1p(sN)) - 1):4.1f}%    | {sN:.4f}  {th*np.log(np.sqrt(1+sN)):.3f}      {o['mu']:.3f}            {o['h']:.3f}          | {io:.4f}  {100*np.expm1(cost):5.1f}     {1-np.exp(-q['beta']*cost):.3f}   | {'yes' if wl > we else 'no'} ({wl-we:+.3f})")

print("(g) alpha* and cost (% of consumption) by follow-on size in mean-step units; sigma = theta*ln(1+s_N*) is the no-AI best step in the same units")
print("    theta  beta  sigma | phi=0.25        0.5           1.0           1.5           2.0")
for th, be in ((4.0, 4.0), (8.7, 2 / 3), (15.0, 2 / 3), (21.0, 2 / 3), (15.0, 1.5), (15.0, 3.0)):
    q = dict(theta=th, beta=be, n=0.02 if be == th else 0.01, rho=0.04, delta=0.05)
    sN = minimize_scalar(lambda s: -WN(s, **q), bounds=(0, 3), method="bounded", options=dict(xatol=1e-10)).x
    row = []
    for phi in (0.25, 0.5, 1.0, 1.5, 2.0):
        io = np.expm1(phi / th); cost = WN(max(io, sN), **q) - WN(max((1 + io) ** 2 - 1, sN), **q)
        row.append(f"{1-np.exp(-be*cost):.3f} ({100*np.expm1(cost):4.1f}%)")
    print(f"    {th:5.1f}  {be:4.2f}  {th*np.log1p(sN):.3f} | " + "  ".join(row))
