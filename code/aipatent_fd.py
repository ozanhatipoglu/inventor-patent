import numpy as np
from scipy.optimize import brentq
from aipatent_model import (pareto, regime_of, pioneer_value_C, pioneer_value_D,
                            _state_N, _state_D, _state_C)

def steady_state_g(theta=4.0, n=0.02, rho=0.04, s=0.03, b=0.0, delta=0.05, iota=0.08, eta=0.2,
                   k=0.2, vs=0.5, m=4.0, diffuse=False, origin=False, alpha=0.0):
    c0, pibar, ell = pareto(s, theta)
    c = c0 * (1.0 - alpha)
    ellg = 1.0 / (theta * c) if diffuse else ell
    gi, li = iota / (1 + iota), np.log1p(iota)
    reg = regime_of(s, b, iota, eta)
    if origin and reg != "N":
        reg = "U"
    out = dict(regime=reg, note="", lam_star=np.nan, qB=np.nan)
    vs = vs if m <= 1 else 1.0
    if reg == "D":
        A, Bq = theta * ellg, theta * li
        q1 = A * eta + Bq * eta - n
        mu = (-q1 + np.sqrt(q1 ** 2 + 4 * A * n * eta)) / (2 * A)
        Delta = rho + delta + mu - n
        f = lambda X: X - c * pioneer_value_D(mu, k * X, theta, n, rho, s, delta, iota, eta, m)[0]
        lo = c * pibar / (Delta + eta)
        hi = c * (pibar + eta / ((1 + iota) * Delta)) / (Delta + eta) + 1e-12
        X = lo if f(lo) >= 0 else brentq(f, lo, hi, xtol=1e-14)
        _, lam_star, qB, g = pioneer_value_D(mu, k * X, theta, n, rho, s, delta, iota, eta, m)
        if g >= 0:
            st = _state_D(mu, theta, s, delta, iota, eta, lam_star, qB)
            out.update(eta_eff=eta, lam_hat=np.nan, phi_lam=np.nan, lam_star=lam_star, qB=qB)
        else:
            reg = "N"
    if reg == "N":
        mu = n / (theta * ellg)
        Delta = rho + delta + mu - n
        X = c * pibar / Delta
        st = _state_N(mu, theta, s, delta)
        out.update(eta_eff=0.0, lam_hat=np.nan, phi_lam=np.nan)
    if reg in ("C", "U"):
        def inner(mu):
            Delta = rho + delta + mu - n
            f = lambda X: X - c * pioneer_value_C(mu, k * X, theta, n, rho, s, delta, iota, eta, vs)[0]
            lo = c * pibar / Delta
            hi = c * (pibar / Delta + gi / Delta * theta / ((theta + 1) * (1 + s))) + 1e-12
            X = lo if (k == 0 or f(lo) >= 0) else brentq(f, lo, hi, xtol=1e-14)
            if k == 0:
                X = c * pioneer_value_C(mu, 0.0, theta, n, rho, s, delta, iota, eta, vs)[0]
            _, lam_hat, phi = pioneer_value_C(mu, k * X, theta, n, rho, s, delta, iota, eta, vs)
            etaX = eta if (reg == "C" and gi / Delta >= k * X) else 0.0
            st = _state_C(mu, theta, s, delta, iota, eta, etaX, lam_hat, phi)
            return X, lam_hat, phi, etaX, st
        res = lambda mu: theta * (mu * ellg + inner(mu)[4]["F"] * li) - n
        mu_hi = n / (theta * ellg)
        mu = mu_hi if res(mu_hi) <= 1e-15 else brentq(res, 1e-12, mu_hi, xtol=1e-16)
        X, lam_hat, phi, etaX, st = inner(mu)
        Delta = rho + delta + mu - n
        out.update(eta_eff=etaX, lam_hat=lam_hat, phi_lam=phi)
    F, Lam, lnlam = st["F"], st["Lam"], st["lnlam"]
    d = X / (Lam + X * (mu / c + F * k))
    hE, hI = mu * d / c, F * k * d
    M = -np.log(Lam) - lnlam
    out.update(mu=mu, x=mu / c, Delta=Delta, X=X, d=d, hE=hE, hI=hI, F=F, Lam=Lam, lnlam=lnlam, M=M,
               shares=st["shares"], growth=mu * ellg + F * li,
               live=sum(v for kk, v in st["shares"].items() if kk[0] in "PF" and kk != "FX"),
               W=np.log(d) / theta + np.log(1 - hE - hI) + M, regime_eff=reg, kappa=k * X)
    return out
