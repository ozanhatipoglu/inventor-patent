import numpy as np
from scipy.optimize import brentq, minimize_scalar
from aipatent_fd import steady_state_g
rng = np.random.default_rng(20261127)

def draw():
    th = rng.uniform(1.5, 10); n = rng.uniform(0.005, 0.03); rho = n + rng.uniform(0.005, 0.06)
    return dict(theta=th, n=n, rho=rho, delta=rng.uniform(0.01, 0.2))
def WN(s, **p): return steady_state_g(s=s, eta=0.0, iota=0.1, **p)["W"]
def psi(s, th): return (1 + s) ** (-th) * (s + 1 / (1 + th))
def best(f, lo, hi):
    g = np.linspace(lo, hi, int(round((hi - lo) / 0.004)) + 1); v = np.array([f(s) for s in g]); j = int(np.argmax(v))
    a, b = max(lo, g[j] - 0.004), min(hi, g[j] + 0.004)
    if b > a:
        g2 = np.linspace(a, b, int(round((b - a) / 0.0001)) + 1); v2 = np.array([f(s) for s in g2]); j2 = int(np.argmax(v2))
        if v2[j2] > v[j]: return v2[j2], g2[j2]
    return v[j], g[j]

mx = 0.0; nfail = 0
for _ in range(2000):
    p = draw(); s = rng.uniform(0, 0.8); io = rng.uniform(0.01, 0.6); eta = rng.uniform(0.02, 2); k = rng.uniform(0.02, 0.6)
    try: o = steady_state_g(s=s, iota=io, eta=eta, k=k, origin=True, **p)
    except Exception: nfail += 1; continue
    c = (1 + s) ** (-p["theta"])
    f = np.log(o["X"]) / p["theta"] - (1 + 1 / p["theta"]) * np.log(o["Lam"] + o["X"] * (o["mu"] / c + k * o["F"])) - o["lnlam"]
    mx = max(mx, abs(f - o["W"]))
print(f"Lemma 1   max |formula - solver| over 2000 draws: {mx:.1e}   solver failures: {nfail}")

mx = 0.0; mn = np.inf
for _ in range(2000):
    p = draw(); th, n, rho, de = p["theta"], p["n"], p["rho"], p["delta"]
    Q0 = 1 - n / (1 + th) * (1 / (n + de) - 1 / (rho + de))
    form = n / (rho + de) * (1 - n / (Q0 * (rho + de))) + n ** 2 / (n + de) ** 2 * (1 / Q0 - 1)
    h = 1e-6; fd = (WN(h, **p) - WN(0.0, **p)) / h
    mx = max(mx, abs(fd - form) / form); mn = min(mn, form)
print(f"Prop. 1   max relative gap, closed form vs finite difference: {mx:.1e}   smallest W_N'(0): {mn:.2e}")

bad = 0
for _ in range(1500):
    p = draw(); g = np.concatenate([np.linspace(0, 0.01, 401), np.linspace(0.01, 3, 600)[1:]])
    v = np.array([WN(s, **p) for s in g]); dv = np.sign(np.diff(v)); dv = dv[dv != 0]
    bad += int(np.sum(np.diff(dv) != 0) != 1 or dv[0] < 0)
print(f"Assump. Q W_N rises then falls, once on [0,3]: violated in {bad} of 1500 draws")

mis = 0; mx = 0.0; nv = 0
for _ in range(3000):
    p = draw(); s = rng.uniform(0, 0.8); io = rng.uniform(0.005, 0.3); eta = rng.uniform(0.02, 2); k = rng.uniform(0.02, 0.6)
    o = steady_state_g(s=s, iota=io, eta=eta, k=k, origin=True, **p)
    pred = io / (1 + io) > k * psi(s, p["theta"]); act = o["phi_lam"] > 0
    mis += int(pred != act)
    if not pred: nv += 1; mx = max(mx, abs(o["W"] - WN(s, **p)))
print(f"Prop. 2   condition misclassifies {mis} of 3000 draws; in the {nv} no-validation draws max |W - W_N| = {mx:.1e}")

mx = 0.0
for _ in range(1000):
    p = draw(); s = rng.uniform(0, 0.6); io = rng.uniform(0.005, 0.6)
    o = steady_state_g(s=s, iota=io, eta=1e9, k=0.0, origin=True, **p)
    mx = max(mx, abs(o["W"] - np.log1p(io) - WN((1 + s) * (1 + io) - 1, **p)))
print(f"Prop. 3   max |W - ln(1+iota) - W_N(S)| over 1000 draws (eta=1e9, k=0): {mx:.1e}")

p = dict(theta=4.0, n=0.02, rho=0.04, delta=0.05)
sN = minimize_scalar(lambda s: -WN(s, **p), bounds=(0, 1), method="bounded", options=dict(xatol=1e-10)).x
ib = np.sqrt(1 + sN) - 1
print(f"Theorem 1 baseline: s_N* = {sN:.5f}, threshold sqrt(1+s_N*)-1 = {ib:.5f}")
Wlim = lambda s, io, al=0.0: steady_state_g(s=s, iota=io, eta=1e9, k=0.0, origin=True, alpha=al, **p)["W"]
print("          iota   | best step: solver  formula | gap: solver   formula | alpha*: solver  formula")
for io in (0.5 * ib, 0.99 * ib, 1.01 * ib, 0.03, 0.08, 0.15, 0.25, 0.40):
    wo, so = best(lambda s: Wlim(s, io), 0.0, 1.0); wz, _ = best(lambda s: Wlim(s, io), io, 1.0)
    sform = max(0.0, (1 + sN) / (1 + io) - 1); gform = WN(max(io, sN), **p) - WN(max((1 + io) ** 2 - 1, sN), **p)
    if wo - wz > 1e-9:
        a_sol = brentq(lambda a: best(lambda s: Wlim(s, io, a), 0.0, 1.0)[0] - wz, 0.0, 0.99, xtol=1e-7)
    else: a_sol = 0.0
    print(f"          {io:.5f} |   {so:.4f}   {sform:.4f}       | {wo-wz:.6f}  {gform:.6f}   |  {a_sol:.5f}  {1-np.exp(-4*gform):.5f}")

viol = 0; slack = np.inf; viol2 = 0
for _ in range(3000):
    q = draw(); th, n, rho, de = q["theta"], q["n"], q["rho"], q["delta"]
    s = rng.uniform(0, 3); io = rng.uniform(0.005, 3); eta = rng.uniform(0.02, 2); k = rng.uniform(0.02, 0.6)
    Cbar = -np.log(rho + de - n) / th + (1 + 1 / th) * np.log(1 + n / de)
    Clow = -np.log((1 + th) * (rho + de)) / th - (1 + 1 / th) * np.log(1 + n * (1 + k) / (rho + de - n)) - n / (th * (n + de)) - n / (th * de)
    try:
        w = steady_state_g(s=s, iota=io, eta=eta, k=k, origin=True, **q)["W"]; w0 = steady_state_g(s=0.0, iota=io, eta=eta, k=k, origin=True, **q)["W"]
    except Exception: continue
    viol += int(w > -np.log1p(s) + Cbar + 1e-12); viol2 += int(w0 < Clow - 1e-12)
print(f"Prop. 4   upper bound violated in {viol}, lower bound in {viol2}, of 3000 draws")

Wg = lambda s, io, eta, k, al=0.0: steady_state_g(s=s, iota=io, eta=eta, k=k, origin=True, alpha=al, **p)["W"]
print("General economy, baseline.  iota | gap | alpha* | lower bound 1-exp(-theta gap)")
for io in (0.08, 0.15, 0.25, 0.40):
    wo, _ = best(lambda s: Wg(s, io, 0.2, 0.2), 0.0, 1.0); wz, _ = best(lambda s: Wg(s, io, 0.2, 0.2), io, 1.0)
    a = brentq(lambda a: best(lambda s: Wg(s, io, 0.2, 0.2, a), 0.0, 0.6)[0] - wz, 0.0, 0.95, xtol=1e-5)
    print(f"          {io:.2f} | {wo-wz:.4f} | {a:.3f} | {1-np.exp(-4*(wo-wz)):.3f}")
print("General economy: is the best step nonincreasing in iota, and where is the threshold?  s_N* = %.4f, sqrt(1+s_N*)-1 = %.4f" % (sN, ib))
for eta, k in ((0.2, 0.2), (0.2, 0.05), (1.0, 0.05), (5.0, 0.01), (0.05, 0.5), (1.0, 0.5)):
    ios = np.linspace(0.005, 0.40, 40); ss = np.array([best(lambda s: Wg(s, io, eta, k), 0.0, 1.0)[1] for io in ios])
    thr = brentq(lambda i: best(lambda s: Wg(s, i, eta, k), 0.0, 1.0)[1] - i, 0.002, 0.3, xtol=1e-4)
    print(f"          eta={eta:4.2f} k={k:4.2f}: largest increase of s*(iota) between grid points = {max(0.0, np.max(np.diff(ss))):.4f};  threshold = {thr:.4f}")
ks = np.linspace(0.0, 0.8, 17); mono = True
for io in (0.08, 0.15, 0.25, 0.40):
    v = np.array([best(lambda s: Wg(s, io, 0.2, k), 0.0, 1.0)[0] for k in ks]); mono &= bool(np.all(np.diff(v) <= 1e-10))
print("W_origin nonincreasing in k on [0, 0.8] at the four baseline iota:", mono)
