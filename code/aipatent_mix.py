import numpy as np
from scipy.optimize import brentq
from aipatent_model import pareto, pioneer_value_C, pioneer_value_D, _state_N

def _states(mu, theta, s, delta, iota, eta, om, lam_hat, phi, lam_star, qB):
    c, pibar, ell = pareto(s, theta)
    li = np.log1p(iota)
    Iall, Jall = theta / ((theta + 1) * (1 + s)), ell
    if phi == 0.0:
        IA, JA = 0.0, 0.0
    elif np.isinf(lam_hat):
        IA, JA = Iall, Jall
    else:
        IA = Iall - theta / (theta + 1) * (1 + s) ** theta * lam_hat ** (-theta - 1)
        JA = Jall - (1 - phi) * (np.log(lam_hat) + 1 / theta)
    IB, JB = (qB * theta / ((theta + 1) * lam_star), qB * (np.log(lam_star) + 1 / theta)) if qB > 0 else (0.0, 0.0)
    P0 = mu / (mu + delta + eta)
    a = eta * P0 / (mu + delta)
    PC, PC_I, PC_J = a * ((1 - om) * phi + om * qB), a * ((1 - om) * IA + om * IB), a * ((1 - om) * JA + om * JB)
    PN, PN_I, PN_J = a * (1 - om) * (1 - phi), a * (1 - om) * (Iall - IA), a * (1 - om) * (Jall - JA)
    XO = delta * P0 / (mu + eta)
    F = eta * om * (P0 * (1 - qB) + XO) / (mu + delta)
    XN = (delta * PN + eta * (1 - om) * XO) / mu
    XC = delta * PC / mu
    FX = delta * F / mu
    Lam = P0 * Iall + PN_I + PC_I / (1 + iota) + F / (1 + iota) + XO + XN + XC + FX
    lnlam = P0 * Jall + PN_J + PC_J + PC * li + F * li
    flow = eta * (1 - om) * P0 * phi + eta * om * (P0 + XO)
    return dict(Lam=Lam, lnlam=lnlam, F=flow, total=P0 + PC + PN + F + XO + XN + XC + FX,
                shares=dict(PO=P0, PC=PC, PN=PN, F=F, XO=XO, XN=XN, XC=XC, FX=FX))

def solve_mix(theta=4.0, beta=None, n=0.02, rho=0.04, s=0.03, delta=0.05, iota=0.08, eta=0.2, k=0.2, m=4.0,
              omega=0.0, alpha=0.0):
    beta = theta if beta is None else beta
    if omega > 0 and s > iota + 1e-15:
        raise ValueError("false grants need s <= iota")
    c0, pibar, ell = pareto(s, theta)
    c = c0 * (1.0 - alpha)
    gi, li = iota / (1 + iota), np.log1p(iota)

    def vbar(mu, kap):
        vU = pioneer_value_C(mu, kap, theta, n, rho, s, delta, iota, eta, 1.0)[0]
        vD = pioneer_value_D(mu, kap, theta, n, rho, s, delta, iota, eta, m)[0] if omega > 0 else 0.0
        return (1 - omega) * vU + omega * vD

    def inner(mu):
        Delta = rho + delta + mu - n
        if k == 0:
            X = c * vbar(mu, 0.0)
        else:
            f = lambda X: X - c * vbar(mu, k * X)
            X = brentq(f, 1e-14, 1.02 * c * (1 + gi) / Delta + 1e-12, xtol=1e-16, rtol=1e-14)
        _, lam_hat, phi = pioneer_value_C(mu, k * X, theta, n, rho, s, delta, iota, eta, 1.0)
        _, lam_star, qB, g = pioneer_value_D(mu, k * X, theta, n, rho, s, delta, iota, eta, m)
        st = _states(mu, theta, s, delta, iota, eta, omega, lam_hat, phi, lam_star, qB)
        return X, lam_hat, phi, lam_star, qB, g, st

    res = lambda mu: beta * (mu * ell + inner(mu)[6]["F"] * li) - n
    mu_hi = n / (beta * ell)
    mu = mu_hi if res(mu_hi) <= 1e-15 else brentq(res, 1e-13, mu_hi, xtol=1e-17, rtol=1e-14)
    X, lam_hat, phi, lam_star, qB, g, st = inner(mu)
    Delta = rho + delta + mu - n
    regime, consistent = "mix", True
    if omega > 0 and g < 0:
        mu = mu_hi; Delta = rho + delta + mu - n; X = c * pibar / Delta
        st = dict(_state_N(mu, theta, s, delta), total=1.0); regime = "N"; phi = 0.0; qB = np.nan
        consistent = gi - Delta * k * X < 0
    F, Lam, L = st["F"], st["Lam"], st["lnlam"]
    d = X / (Lam + X * (mu / c + F * k))
    h = (mu / c + F * k) * d
    return dict(regime=regime, consistent=consistent, mu=mu, Delta=Delta, X=X, d=d, h=h, F=F, Lam=Lam, L=L, g=g,
                lam_hat=lam_hat, phi=phi, lam_star=lam_star, qB=qB, total=st["total"], shares=st.get("shares"),
                growth=mu * ell + F * li, used=F / mu, W=np.log(d) / beta + np.log(1 - h) - np.log(Lam) - L)
