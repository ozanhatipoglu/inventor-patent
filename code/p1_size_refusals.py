import numpy as np
from scipy.optimize import minimize_scalar, brentq
from aipatent_ext import solve

def W_limit(ceff, Einv, Elog, iota, theta, beta, n, rho, delta):
    pib = 1 - Einv / (1 + iota); ell = Elog + np.log1p(iota)
    mu = n / (beta * ell); Delta = rho + delta + mu - n; p = mu / (mu + delta)
    X = ceff * pib / Delta
    return np.log(X) / beta - (1 + 1 / beta) * np.log(1 - p * pib + X * mu / ceff) - p * ell

def moments(s, alpha, theta, rule):
    x0 = 1 + s; c = x0 ** (-theta)
    if rule == "random" or alpha == 0:
        return (1 - alpha) * c, theta / ((theta + 1) * x0), np.log(x0) + 1 / theta
    if rule == "small":
        x1 = x0 * (1 - alpha) ** (-1 / theta)
        return (1 - alpha) * c, theta / ((theta + 1) * x1), np.log(x1) + 1 / theta
    if rule == "large":
        b = x0 * alpha ** (-1 / theta)
        Einv = theta / ((theta + 1) * x0) * (1 - alpha ** ((theta + 1) / theta))
        Elog = np.log(x0) - alpha * np.log(b) + (1 - alpha) / theta
        return (1 - alpha) * c, Einv / (1 - alpha), Elog / (1 - alpha)
    raise ValueError(rule)

def argmax(f, lo=0.0, hi=1.5, npts=601):
    g = np.linspace(lo, hi, npts); v = np.array([f(x) for x in g]); i = int(np.argmax(v))
    a, b = g[max(i - 1, 0)], g[min(i + 1, npts - 1)]
    r = minimize_scalar(lambda x: -f(x), bounds=(a, b), method="bounded", options=dict(xatol=1e-12))
    return (r.x, -r.fun) if -r.fun >= v[i] else (g[i], v[i])

def setup(theta, beta, n, rho, delta, phi):
    q = dict(theta=theta, beta=beta, n=n, rho=rho, delta=delta)
    WN = lambda S: W_limit(*moments(S, 0.0, theta, "random"), 0.0, **q)
    sN, _ = argmax(WN, 0.0, 1.0)
    io = np.expm1(phi / theta)
    WE = theta / beta * np.log1p(io) + WN(max((1 + io) ** 2 - 1, sN))
    return q, WN, sN, io, WE

def breakeven(theta, beta, n, phi, rule, rechoose=True, rho=0.04, delta=0.05):
    q, WN, sN, io, WE = setup(theta, beta, n, rho, delta, phi)
    W = lambda s, a: W_limit(*moments(s, a, theta, rule), io, **q)
    s0, W0 = argmax(lambda s: W(s, 0.0))
    if W0 <= WE + 1e-13:
        return 0.0
    WO = (lambda a: argmax(lambda s: W(s, a))[1]) if rechoose else (lambda a: W(s0, a))
    return brentq(lambda a: WO(a) - WE, 0.0, 1 - 1e-9, xtol=1e-10)

if __name__ == "__main__":
    rng = np.random.default_rng(1); mx = 0.0
    for _ in range(60):
        th = rng.uniform(4, 21); be = rng.uniform(0.5, 3); io = rng.uniform(0.01, 0.3); s = rng.uniform(0, 0.2)
        q = dict(theta=th, beta=be, n=0.01, rho=0.04, delta=0.05)
        mx = max(mx, abs(W_limit(*moments(s, 0.0, th, "random"), io, **q) - solve(s=s, iota=io, eta=1e8, k=0.0, mode="origin", **q)["W"]))
    print(f"closed form against the solver at eta = 1e8, k = 0, 60 random economies: largest difference {mx:.1e}")
    th, s, a = 15.0, 0.02, 0.3; x0 = 1 + s; u = rng.uniform(size=2_000_000); lam = x0 * u ** (-1 / th)
    b = x0 * a ** (-1 / th); keep = lam <= b; _, Ei, El = moments(s, a, th, "large")
    print(f"largest-first moments, theta=15, s=0.02, alpha=0.3: E[1/lam] {Ei:.6f} (MC {np.mean(1/lam[keep]):.6f}), E[ln lam] {El:.6f} (MC {np.mean(np.log(lam[keep])):.6f})")
    cals = [("theta=8.7, beta=2/3", 8.7, 2 / 3, 0.01, 0.04), ("theta=15, beta=2/3", 15.0, 2 / 3, 0.01, 0.04),
            ("theta=21, beta=2/3", 21.0, 2 / 3, 0.01, 0.04), ("baseline theta=beta=4", 4.0, 4.0, 0.02, 0.04),
            ("theta=15, beta=8/3 (rho=0.05)", 15.0, 8 / 3, 0.04, 0.05)]
    print("\nBreak-even refused share of patentable human inventions; step chosen again at each rate.")
    print("calibration                      phi | random  smallest-first  largest-first | step held fixed: random  smallest  largest")
    for tag, th, be, n, rho in cals:
        for phi in (0.5, 1.0, 2.0):
            r = [breakeven(th, be, n, phi, rule, True, rho) for rule in ("random", "small", "large")]
            f = [breakeven(th, be, n, phi, rule, False, rho) for rule in ("random", "small", "large")]
            print(f"{tag:32s} {phi:3.1f} | {r[0]:.3f}   {r[1]:.3f}           {r[2]:.3f}         |                  {f[0]:.3f}    {f[1]:.3f}      {f[2]:.3f}")
    print("\nFor reference, the size test's own refusal share 1 - exp(-phi): " + ", ".join(f"phi={p}: {1-np.exp(-p):.3f}" for p in (0.5, 1.0, 2.0)))
