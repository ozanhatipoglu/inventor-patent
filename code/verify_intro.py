import numpy as np
from scipy.optimize import brentq, minimize_scalar
from aipatent_ext import solve, best
from fg_limit import W_fg
def setup(**q):
    WN = lambda s: solve(s=s, eta=0.0, **q)["W"]
    sN = minimize_scalar(lambda s: -WN(s), bounds=(0, 3), method="bounded", options=dict(xatol=1e-10)).x
    return WN, sN
def astar(phi, WN, sN, **q):
    io = np.expm1(phi / q["theta"]); return 1 - np.exp(-q["beta"] * (WN(max(io, sN)) - WN(max((1 + io) ** 2 - 1, sN))))
def three(phi, R=True, **q):
    th, be, n, rho, de = q["theta"], q["beta"], q["n"], q["rho"], q["delta"]; io = np.expm1(phi / th); g = n / be; o = {}
    for j in (1, 2):
        pib = 1 - th / ((1 + th) * (1 + io) ** j); l = (1 + j * phi) / th; mu = g * th / (1 + j * phi); D = rho + de - n + mu; p = mu / (mu + de)
        o[j] = (pib, l, D, p, 1 - p * pib + mu * pib / D)
    Rv = (1 + be) * np.log(o[2][4] / o[1][4]) + be * (o[2][3] * o[2][1] - o[1][3] * o[1][1]) if R else 0.0
    return 1 - np.exp(-phi) * o[2][0] / o[1][0] * o[1][2] / o[2][2] * np.exp(-Rv)
C = [dict(theta=t, beta=2 / 3, n=0.01, rho=0.04, delta=0.05) for t in (8.7, 15.0, 21.0)]
print("A. Growth-matching calibrations (growth 1.5%): threshold sigma/2 and alpha* at half, one, two mean steps")
for q in C:
    WN, sN = setup(**q); a = [astar(p, WN, sN, **q) for p in (0.5, 1.0, 2.0)]
    print(f"   theta={q['theta']:4.1f}: sigma/2 = {q['theta']*np.log1p(sN)/2:.3f} | alpha* = {a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f} | three-factor at one and two steps: {three(1.0, False, **q):.3f}, {three(2.0, False, **q):.3f} | sigma = {q['theta']*np.log1p(sN):.3f}")
print("B. Three-factor formula against the exact rate, random draws with reach at least sigma (theta in [1.5,25], beta/theta in [0.03,1], phi in [0.1,3])")
rng = np.random.default_rng(11); e3 = []; e4 = []
while len(e3) < 1500:
    th = rng.uniform(1.5, 25); n = rng.uniform(0.005, 0.03)
    q = dict(theta=th, beta=th * rng.uniform(0.03, 1), n=n, rho=n * (1 + np.exp(rng.uniform(np.log(1 / 6), np.log(12)))), delta=n * np.exp(rng.uniform(np.log(1 / 3), np.log(40))))
    phi = rng.uniform(0.1, 3); WN, sN = setup(**q)
    if np.expm1(phi / th) < sN: continue
    t = astar(phi, WN, sN, **q); e3.append(abs(three(phi, False, **q) - t)); e4.append(abs(three(phi, True, **q) - t))
print(f"   1,500 draws: mean |three-factor - exact| = {np.mean(e3):.4f}, max = {np.max(e3):.3f};  with R included the identity holds to {np.max(e4):.1e}")
print("C. False grants: break-even rate omega* at half a step and one step, one and four holders")
for q in C[1:]:
    WN, sN = setup(**q); out = []
    for phi in (0.5, 1.0):
        io = np.expm1(phi / q["theta"]); WE = q["theta"] / q["beta"] * np.log1p(io) + WN(max((1 + io) ** 2 - 1, sN))
        for m in (1.0, 4.0):
            B = lambda om: best(lambda s: W_fg(s, io, om, m, **q), 0.0, io, step=io / 40, fine=io / 2000)[0]
            out.append(f"phi={phi} m={m:g}: {brentq(lambda om: B(om) - WE, 0.0, 1.0, xtol=1e-6):.3f}")
    print(f"   theta={q['theta']:4.1f}: " + "; ".join(out))
print("D. Research share under the origin test, largest over s <= iota, against the bound 1/(1+beta)")
for th, be, n in ((4.0, 4.0, 0.02), (4.0, 2 / 3, 0.01), (8.7, 2 / 3, 0.01), (15.0, 2 / 3, 0.01), (21.0, 2 / 3, 0.01), (15.0, 1.0, 0.01), (15.0, 0.5, 0.01), (15.0, 4 / 3, 0.02)):
    q = dict(theta=th, beta=be, n=n, rho=0.04, delta=0.05); hs = []
    for phi in (0.5, 1.0, 2.0):
        io = np.expm1(phi / th); hs.append(max(solve(s=s, iota=io, eta=1e8, k=0.0, mode="origin", **q)["h"] for s in np.linspace(0, io, 41)))
    print(f"   theta={th:4.1f} beta={be:.2f}: max h = {hs[0]:.3f}, {hs[1]:.3f}, {hs[2]:.3f} at phi = 0.5, 1, 2;  bound = {1/(1+be):.3f}")
