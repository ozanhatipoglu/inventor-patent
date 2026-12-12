import numpy as np
from fg_limit import W_fg
from aipatent_ext import solve
rng = np.random.default_rng(6)
for m in (2.0, 4.0):
    mx = {1e6: 0.0, 1e8: 0.0, 1e10: 0.0}; cnt = 0
    for _ in range(400):
        th = rng.uniform(1.5, 20); be = th * rng.uniform(0.05, 1); n = rng.uniform(0.005, 0.03)
        q = dict(theta=th, beta=be, n=n, rho=n + rng.uniform(0.005, 0.06), delta=rng.uniform(0.01, 0.2)); io = rng.uniform(0.01, 0.5 / (m - 1)); s = rng.uniform(0, io)
        lam = max(1 / (1 - (m - 1) * io), 1 + s)
        if ((1 + s) / lam) ** th < 1e-3: continue
        cnt += 1; a = W_fg(s, io, 1.0, m, **q)
        for eta in mx: mx[eta] = max(mx[eta], abs(a - solve(s=s, iota=io, eta=eta, k=0.0, m=m, mode="lf", **q)["W"]))
    print(f"m={m:g}: {cnt} draws; max |closed form - solver| at eta=1e6, 1e8, 1e10: " + ", ".join(f"{v:.1e}" for v in mx.values()))
