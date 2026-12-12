import numpy as np
from scipy.optimize import minimize_scalar
from aipatent_ext import solve

CALS = [(4.0, 4.0, 0.02), (4.0, 2 / 3, 0.01), (8.7, 2 / 3, 0.01), (15.0, 2 / 3, 0.01), (21.0, 2 / 3, 0.01),
        (15.0, 1.0, 0.01), (15.0, 0.5, 0.01), (15.0, 4 / 3, 0.02)]

def steps(q, phi):
    sN = minimize_scalar(lambda s: -solve(s=s, eta=0.0, **q)["W"], bounds=(0, 3), method="bounded",
                         options=dict(xatol=1e-11)).x
    io = np.expm1(phi / q["theta"])
    return sN, max(io, sN), max((1 + io) ** 2 - 1, sN)

print("(1) mean profit share 1 - Lambda at S_E (size test) and S_O (origin test)")
for th, be, n in CALS:
    q = dict(theta=th, beta=be, n=n, rho=0.04, delta=0.05)
    row = []
    for phi in (0.5, 1.0, 2.0):
        sN, SO, SE = steps(q, phi)
        e, o = (1 - solve(s=S, eta=0.0, **q)["Lam"] for S in (SE, SO))
        row.append(f"phi={phi}: {e:.4f} vs {o:.4f} ({'S_E larger' if e > o else 'S_O larger'})")
    print(f"  theta={th:4.1f} beta={be:.4f} n={n:.2f}: " + "; ".join(row))

print("(2) mu/Delta on the origin test's balanced path, phi = 0.5, 1, 2")
for th, be, n in [(4.0, 4.0, 0.02), (15.0, 2 / 3, 0.01), (21.0, 2 / 3, 0.01)]:
    q = dict(theta=th, beta=be, n=n, rho=0.04, delta=0.05)
    v = []
    for phi in (0.5, 1.0, 2.0):
        sN, SO, SE = steps(q, phi)
        mu = solve(s=SO, eta=0.0, **q)["mu"]
        v.append(mu / (q["rho"] + q["delta"] + mu - n))
    print(f"  theta={th:4.1f}: " + "  ".join(f"{x:.3f}" for x in v))

print("(3) threshold sqrt(1+s_N*) - 1 in percent of quality")
for th, be, n in CALS:
    q = dict(theta=th, beta=be, n=n, rho=0.04, delta=0.05)
    sN = steps(q, 1.0)[0]
    print(f"  theta={th:4.1f} beta={be:.4f} n={n:.2f}: s_N* = {sN:.4f}, threshold {100 * (np.sqrt(1 + sN) - 1):.2f} percent")

print("(4) adopting the size test: R/(1-h_O); below one means research is idle on impact (compare Table 10, idle years)")
for th, be, n in [(4.0, 4.0, 0.02), (15.0, 2 / 3, 0.01), (21.0, 2 / 3, 0.01)]:
    q = dict(theta=th, beta=be, n=n, rho=0.04, delta=0.05)
    out = []
    for phi in (0.5, 1.0, 2.0):
        sN, SO, SE = steps(q, phi)
        c = lambda S: (1 + S) ** (-th); pb = lambda S: 1 - th / ((1 + th) * (1 + S))
        o = solve(s=SO, eta=0.0, **q); DO = q["rho"] + q["delta"] + o["mu"] - n
        R = c(SE) * pb(SE) / (c(SO) * pb(SO)) * DO / (q["rho"] + q["delta"] - n)
        out.append(f"phi={phi}: c ratio {c(SE)/c(SO):.3f}, pibar ratio {pb(SE)/pb(SO):.3f}, Delta_O/(rho+delta-n) {DO/(q['rho']+q['delta']-n):.3f}, R/(1-h_O) {R/(1-o['h']):.3f}")
    print(f"  theta={th:4.1f}: " + " | ".join(out))

print("(5) growth n/theta at theta = 15, n = 0.01: %.4f percent; mean improving draw exp(1/theta)-1: " % (100 * 0.01 / 15)
      + ", ".join(f"theta={th:g}: {100*np.expm1(1/th):.1f}%" for th in (8.7, 15.0, 21.0)))
