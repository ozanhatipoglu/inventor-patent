import numpy as np
from scipy.optimize import brentq
from aipatent_model import pareto, pioneer_value_C, pioneer_value_D, _state_N, _state_D, _state_C

def solve(theta=4.0, beta=None, n=0.02, rho=0.04, s=0.03, delta=0.05, iota=0.08, eta=0.2, k=0.2, m=4.0,
          mode="origin", alpha=0.0, vs=None):
    beta = theta if beta is None else beta
    vs = 1.0 if vs is None else vs
    c0, pibar, ell = pareto(s, theta)
    c = c0 * (1.0 - alpha)
    gi, li = iota / (1 + iota), np.log1p(iota)
    reg = "N" if eta == 0 else {"origin": "U", "lf": "D"}[mode]
    if reg == "D" and np.isinf(eta):
        raise ValueError("legacy laissez-faire solver requires a finite arrival rate; use the exact k=0 limit in fg_limit.py")
    if reg == "D" and s > iota + 1e-15:
        raise ValueError("laissez-faire needs s <= iota")
    out = dict(lam_star=np.nan, qB=np.nan, lam_hat=np.nan, phi=np.nan)
    if reg == "D":
        A, Bq = beta * ell, beta * li
        q1 = A * eta + Bq * eta - n
        mu = 2 * n * eta / (q1 + np.sqrt(q1 ** 2 + 4 * A * n * eta))
        Delta = rho + delta + mu - n
        f = lambda X: X - c * pioneer_value_D(mu, k * X, theta, n, rho, s, delta, iota, eta, m)[0]
        lo = c * pibar / (Delta + eta)
        hi = c * (pibar + eta / ((1 + iota) * Delta)) / (Delta + eta) + 1e-12
        X = lo if f(lo) >= 0 else brentq(f, lo * 0.5, hi, xtol=1e-15, rtol=1e-14)
        _, lam_star, qB, g = pioneer_value_D(mu, k * X, theta, n, rho, s, delta, iota, eta, m)
        if g >= 0:
            st = _state_D(mu, theta, s, delta, iota, eta, lam_star, qB); out.update(lam_star=lam_star, qB=qB)
        else:
            reg = "N"
    if reg == "N":
        mu = n / (beta * ell); Delta = rho + delta + mu - n; X = c * pibar / Delta
        st = _state_N(mu, theta, s, delta)
    if reg == "U":
        def inner(mu):
            Delta = rho + delta + mu - n
            if k == 0:
                X = c * pioneer_value_C(mu, 0.0, theta, n, rho, s, delta, iota, eta, vs)[0]
            else:
                f = lambda X: X - c * pioneer_value_C(mu, k * X, theta, n, rho, s, delta, iota, eta, vs)[0]
                lo = c * pibar / Delta
                hi = c * (pibar / Delta + gi / Delta * theta / ((theta + 1) * (1 + s))) + 1e-12
                X = lo if f(lo) >= 0 else brentq(f, lo, hi, xtol=1e-15, rtol=1e-14)
            _, lam_hat, phi = pioneer_value_C(mu, k * X, theta, n, rho, s, delta, iota, eta, vs)
            return X, lam_hat, phi, _state_C(mu, theta, s, delta, iota, eta, 0.0, lam_hat, phi)
        res = lambda mu: beta * (mu * ell + inner(mu)[3]["F"] * li) - n
        mu_hi = n / (beta * ell)
        mu = mu_hi if res(mu_hi) <= 1e-15 else brentq(res, 1e-13, mu_hi, xtol=1e-17, rtol=1e-14)
        X, lam_hat, phi, st = inner(mu); Delta = rho + delta + mu - n
        out.update(lam_hat=lam_hat, phi=phi)
    F, Lam, L = st["F"], st["Lam"], st["lnlam"]
    d = X / (Lam + X * (mu / c + F * k))
    h = (mu / c + F * k) * d
    out.update(regime=reg, mu=mu, Delta=Delta, X=X, d=d, h=h, F=F, Lam=Lam, L=L, growth=mu * ell + F * li,
               W=np.log(d) / beta + np.log(1 - h) - np.log(Lam) - L)
    return out

def best(f, lo, hi, step=0.004, fine=0.0001):
    if lo >= hi and lo > 0:
        hi = 2.0 * lo
    hi = max(hi, lo)
    g = np.linspace(lo, hi, int(round((hi - lo) / step)) + 1); v = np.array([f(x) for x in g]); j = int(np.argmax(v))
    a, b = max(lo, g[j] - step), min(hi, g[j] + step)
    if b > a:
        g2 = np.linspace(a, b, int(round((b - a) / fine)) + 1); v2 = np.array([f(x) for x in g2]); j2 = int(np.argmax(v2))
        if v2[j2] > v[j]:
            return v2[j2], g2[j2]
    return v[j], g[j]
