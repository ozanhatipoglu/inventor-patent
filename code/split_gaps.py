import numpy as np
from scipy.optimize import minimize_scalar
from aipatent_ext import solve

def WN(S, q):
    return solve(s=S, eta=0.0, **q)["W"]

def gap(q, phi):
    sN = minimize_scalar(lambda s: -WN(s, q), bounds=(0, 3), method="bounded", options=dict(xatol=1e-11)).x
    io = np.expm1(phi / q["theta"])
    g = WN(max(io, sN), q) - WN(max((1 + io) ** 2 - 1, sN), q)
    return g, 1 - np.exp(-q["beta"] * g)

print("theta beta  n     rho  | gap W_O-W_E, log points [alpha*] at phi = 0.5, 1, 2 | ratio of gaps to the split beta = 2/3")
base = {}
for th in (15.0, 8.7, 21.0):
    for be, n, rho in ((2 / 3, 0.01, 0.04), (8 / 3, 0.04, 0.05), (8 / 3, 0.04, 0.06)):
        q = dict(theta=th, beta=be, n=n, rho=rho, delta=0.05)
        out = [gap(q, phi) for phi in (0.5, 1.0, 2.0)]
        if be < 1:
            base[th] = out
        ratio = "  ".join(f"{a[0] / b[0]:.2f}" for a, b in zip(out, base[th]))
        print(f"{th:5.1f} {be:5.3f} {n:4.2f} {rho:5.2f} | " + "  ".join(f"{100 * g:7.2f} [{a:.3f}]" for g, a in out) + f" | {ratio}")
