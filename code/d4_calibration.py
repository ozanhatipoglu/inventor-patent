import numpy as np
from scipy.optimize import minimize_scalar
from aipatent_ext import solve

ROWS = [("baseline", 4.0, 4.0, 0.02, 0.04),
        ("", 4.0, 2 / 3, 0.01, 0.04),
        ("growth-matching", 8.7, 2 / 3, 0.01, 0.04), ("growth-matching", 15.0, 2 / 3, 0.01, 0.04), ("growth-matching", 21.0, 2 / 3, 0.01, 0.04),
        ("split beta=8/3", 8.7, 8 / 3, 0.04, 0.05), ("split beta=8/3", 15.0, 8 / 3, 0.04, 0.05), ("split beta=8/3", 21.0, 8 / 3, 0.04, 0.05)]

print("label            theta  beta   n     rho  | growth  draw    | s_N*    refused  patented step  h      profit share  mu+delta  life (years)")
for lab, th, be, n, rho in ROWS:
    q = dict(theta=th, beta=be, n=n, rho=rho, delta=0.05)
    sN = minimize_scalar(lambda s: -solve(s=s, eta=0.0, **q)["W"], bounds=(0, 3), method="bounded", options=dict(xatol=1e-11)).x
    o = solve(s=sN, eta=0.0, **q)
    ell = np.log1p(sN) + 1 / th
    print(f"{lab:16s} {th:5.1f}  {be:.4f} {n:.2f}  {rho:.2f} | {100*n/be:4.2f}%  {100*np.expm1(1/th):5.1f}%  | {sN:.9f}  {1-(1+sN)**(-th):.3f}    {100*np.expm1(ell):5.1f}%         {o['h']:.3f}  {1-o['Lam']:.3f}         {o['mu']+0.05:.3f}     {1/(o['mu']+0.05):5.1f}")
