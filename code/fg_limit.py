import numpy as np
from scipy.optimize import brentq, minimize_scalar
from aipatent_ext import solve, best

def W_fg(s, iota, omega, m, theta=4.0, beta=None, n=0.02, rho=0.04, delta=0.05):
    beta = theta if beta is None else beta
    S = (1 + s) * (1 + iota) - 1; li = np.log1p(iota); g = iota / (1 + iota)
    mu = n / (beta * (np.log1p(S) + 1 / theta)); Delta = rho + delta + mu - n; p = mu / (mu + delta); c = (1 + s) ** (-theta)
    lam = np.inf if (m - 1) * iota >= 1 else max(1 / (1 - (m - 1) * iota), 1 + s)
    qB = 0.0 if np.isinf(lam) else ((1 + s) / lam) ** theta
    Iall = theta / ((theta + 1) * (1 + s)); Ib = qB * theta / ((theta + 1) * lam) if qB > 0 else 0.0
    Jall = np.log1p(s) + 1 / theta; Jb = qB * (np.log(lam) + 1 / theta) if qB > 0 else 0.0
    V = (1 - omega) * (1 - Iall / (1 + iota)) + omega * (qB * (1 - m * g) - Ib / (1 + iota))
    if V <= 0: return -np.inf
    X = c * V / Delta
    inv = (1 - omega) * Iall / (1 + iota) + omega * (Ib + 1 - qB) / (1 + iota)
    Lam = 1 - p + p * inv; L = p * (Jall + li - omega * (Jall - Jb))
    return np.log(X) / beta - (1 + 1 / beta) * np.log(Lam + X * mu / c) - L

if __name__ == "__main__":
    rng = np.random.default_rng(5); mx0 = 0.0; mx1 = {1.0: 0.0, 2.0: 0.0, 4.0: 0.0}
    for _ in range(300):
        th = rng.uniform(1.5, 20); be = th * rng.uniform(0.05, 1); n = rng.uniform(0.005, 0.03)
        q = dict(theta=th, beta=be, n=n, rho=n + rng.uniform(0.005, 0.06), delta=rng.uniform(0.01, 0.2)); io = rng.uniform(0.01, 0.6); s = rng.uniform(0, io)
        mx0 = max(mx0, abs(W_fg(s, io, 0.0, 4.0, **q) - solve(s=s, iota=io, eta=1e8, k=0.0, mode="origin", **q)["W"]))
        for m in (1.0, 2.0, 4.0):
            a = W_fg(s, io, 1.0, m, **q)
            if np.isfinite(a) and a > -3: mx1[m] = max(mx1[m], abs(a - solve(s=s, iota=io, eta=1e8, k=0.0, m=m, mode="lf", **q)["W"]))
    print(f"end points against the solver at eta=1e8, 300 draws: omega=0 vs origin test {mx0:.1e}; omega=1 vs laissez-faire, m=1,2,4: " + ", ".join(f"{v:.1e}" for v in mx1.values()))

    def table(tag, **q):
        th = q["theta"]; be = q.get("beta", th)
        WN = lambda s: solve(s=s, eta=0.0, **q)["W"]
        sN = minimize_scalar(lambda s: -WN(s), bounds=(0, 3), method="bounded", options=dict(xatol=1e-10)).x
        print(f"\n{tag}: theta={th:g}, beta={be:.3g}, growth {100*q['n']/be:.1f}%.  Rows: follow-on in mean steps, holders.")
        print("  phi  m | omega* (break-even false-grant rate, no false denials) | alpha*(omega) at omega = 0     0.1    0.25   0.5    1.0")
        for phi in (0.5, 1.0, 2.0):
            io = np.expm1(phi / th)
            WE = th / be * np.log1p(io) + WN(max((1 + io) ** 2 - 1, sN))
            for m in (1.0, 2.0, 4.0):
                B = lambda om: best(lambda s: W_fg(s, io, om, m, **q), 0.0, io, step=io / 40, fine=io / 2000)[0]
                target = max(WE, B(1.0))
                om_star = 1.0 if B(1.0) >= WE else brentq(lambda om: B(om) - WE, 0.0, 1.0, xtol=1e-6)
                al = [max(0.0, 1 - np.exp(-be * (B(om) - target))) for om in (0.0, 0.1, 0.25, 0.5, 1.0)]
                note = "any" if B(1.0) >= WE else f"{om_star:.3f}"
                print(f"  {phi:3.1f}  {m:g} |   {note:>6s}                                                 |                    " + "  ".join(f"{a:.3f}" for a in al))
    table("Baseline", theta=4.0, n=0.02, rho=0.04, delta=0.05)
    table("Growth-matching", theta=15.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)
    table("Growth-matching, small steps", theta=21.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)
