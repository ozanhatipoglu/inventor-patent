import math
import numpy as np
from scipy.optimize import brentq
from aipatent_model import pareto, pioneer_value_C, _state_N

def _piece(theta, s, a, b):
    lo = a if a > 1.0 + s else 1.0 + s
    if not b > lo:
        return 0.0, 0.0, 0.0
    S0 = ((1 + s) / lo) ** theta
    P, I, J = S0, theta / (theta + 1) * S0 / lo, S0 * (math.log(lo) + 1 / theta)
    if b != math.inf:
        S1 = ((1 + s) / b) ** theta
        P -= S1; I -= theta / (theta + 1) * S1 / b; J -= S1 * (math.log(b) + 1 / theta)
    return P, I, J

def _D_rules(mu, kap, theta, n, rho, s, delta, iota, eta, m, shelve):
    Delta = rho + delta + mu - n
    gam = iota / (1 + iota)
    g = gam - Delta * kap
    gp = g if g > 0 else 0.0
    fin = m != math.inf
    K = (1 / (1 + iota) - (m - 1) * gp) if fin else -math.inf
    den = (Delta * kap - m * gp * eta / Delta) if (shelve and fin) else -1.0
    zero = (0.0, 0.0, 0.0)
    if den <= 0:
        lamB = 1 / ((1 + iota) * K) if K > 0 else math.inf
        Pi, Ii, Ji = _piece(theta, s, lamB, math.inf)
        Pd, Id, Jd = _piece(theta, s, 1.0 + s, lamB)
        EvD = ((K * Pi - Ii / (1 + iota)) if Pi > 0 else 0.0) / Delta
        return g, dict(impl=(Pi, Ii, Ji), shelve=zero, disp=(Pd, Id, Jd)), EvD
    Kz = 1 - m * gp * (Delta + eta) / Delta
    edges = [1.0 + s, gam / den]
    if K > 0:
        edges.append(1 / ((1 + iota) * K))
    if Kz > 0:
        edges.append(1 / Kz)
    edges = sorted(set(x for x in edges if x >= 1.0 + s)) + [math.inf]
    out = dict(impl=[0.0, 0.0, 0.0], shelve=[0.0, 0.0, 0.0], disp=[0.0, 0.0, 0.0])
    for a, b in zip(edges[:-1], edges[1:]):
        mid = math.sqrt(a * b) if b != math.inf else 2 * a + 1
        vi, vs = K - 1 / (mid * (1 + iota)), Kz - 1 / mid
        act = "impl" if vi >= max(vs, 0.0) else ("shelve" if vs > 0 else "disp")
        pc = _piece(theta, s, a, b)
        for j in range(3):
            out[act][j] += pc[j]
    Pi, Ii, _ = out["impl"]
    Ps, Is, _ = out["shelve"]
    EvD = ((K * Pi - Ii / (1 + iota)) if Pi > 0 else 0.0) / Delta + ((Kz * Ps - Is) if Ps > 0 else 0.0) / Delta
    return g, out, EvD

def _states2(mu, theta, s, delta, iota, eta, om, lam_hat, phi, D):
    c, pibar, ell = pareto(s, theta)
    li = np.log1p(iota)
    Iall, Jall = theta / ((theta + 1) * (1 + s)), ell
    PA, IA, JA = _piece(theta, s, 1.0 + s, float(lam_hat)) if phi > 0 else (0.0, 0.0, 0.0)
    (Pi, Ii, Ji), (Ps, Is, Js), (Pd, Id, Jd) = D["impl"], D["shelve"], D["disp"]
    P0 = mu / (mu + delta + eta)
    a = eta * P0 / (mu + delta)
    PC, PC_I, PC_J = a * ((1 - om) * PA + om * Pi), a * ((1 - om) * IA + om * Ii), a * ((1 - om) * JA + om * Ji)
    PN, PN_I, PN_J = a * (1 - om) * (1 - PA), a * (1 - om) * (Iall - IA), a * (1 - om) * (Jall - JA)
    PS, PS_I, PS_J = a * om * Ps, a * om * Is, a * om * Js
    XO = delta * P0 / (mu + eta)
    XS = delta * PS / (mu + eta)
    F = (eta * om * (P0 * Pd + XO) + eta * XS) / (mu + delta)
    XN = (delta * PN + eta * (1 - om) * XO) / mu
    XC = delta * PC / mu
    FX = delta * F / mu
    Lam = P0 * Iall + PN_I + PS_I + PC_I / (1 + iota) + F / (1 + iota) + XO + XS + XN + XC + FX
    lnlam = P0 * Jall + PN_J + PS_J + PC_J + PC * li + F * li
    flow = eta * (1 - om) * P0 * PA + eta * om * (P0 * (Pi + Pd) + XO) + eta * XS
    return dict(Lam=Lam, lnlam=lnlam, F=flow, total=P0 + PC + PN + PS + F + XO + XS + XN + XC + FX,
                shares=dict(PO=P0, PC=PC, PN=PN, PS=PS, F=F, XO=XO, XS=XS, XN=XN, XC=XC, FX=FX))

def solve_mix2(theta=4.0, beta=None, n=0.02, rho=0.04, s=0.03, delta=0.05, iota=0.08, eta=0.2, k=0.2, m=4.0,
               omega=0.0, alpha=0.0, shelve=True):
    beta = theta if beta is None else beta
    if omega > 0 and s > iota + 1e-15:
        raise ValueError("false grants need s <= iota")
    c0, pibar, ell = pareto(s, theta)
    c = c0 * (1.0 - alpha)
    gi, li = iota / (1 + iota), np.log1p(iota)
    a7 = (theta, n, rho, s, delta, iota, eta)

    def vbar(mu, kap):
        Delta = rho + delta + mu - n
        vU = pioneer_value_C(mu, kap, *a7, 1.0)[0]
        vD = (pibar + eta * _D_rules(mu, kap, *a7, m, shelve)[2]) / (Delta + eta) if omega > 0 else 0.0
        return (1 - omega) * vU + omega * vD

    def inner(mu):
        Delta = rho + delta + mu - n
        if k == 0:
            X = c * vbar(mu, 0.0)
        else:
            X = brentq(lambda X: X - c * vbar(mu, k * X), 1e-14, 1.02 * c * (1 + gi) / Delta + 1e-12, xtol=1e-16, rtol=1e-14)
        _, lam_hat, phi = pioneer_value_C(mu, k * X, *a7, 1.0)
        g, D, _ = _D_rules(mu, k * X, *a7, m, shelve)
        return X, lam_hat, phi, g, D, _states2(mu, theta, s, delta, iota, eta, omega, lam_hat, phi, D)

    res = lambda mu: beta * (mu * ell + inner(mu)[5]["F"] * li) - n
    mu_hi = n / (beta * ell)
    mu = mu_hi if res(mu_hi) <= 1e-15 else brentq(res, 1e-13, mu_hi, xtol=1e-17, rtol=1e-14)
    X, lam_hat, phi, g, D, st = inner(mu)
    Delta = rho + delta + mu - n
    regime, consistent = "mix", True
    if omega > 0 and g < 0:
        mu = mu_hi; Delta = rho + delta + mu - n; X = c * pibar / Delta
        st = dict(_state_N(mu, theta, s, delta), total=1.0); regime = "N"; phi = 0.0
        consistent = gi - Delta * k * X < 0
    F, Lam, L = st["F"], st["Lam"], st["lnlam"]
    d = X / (Lam + X * (mu / c + F * k))
    h = (mu / c + F * k) * d
    return dict(regime=regime, consistent=consistent, mu=mu, Delta=Delta, X=X, d=d, h=h, F=F, Lam=Lam, L=L, g=g,
                lam_hat=lam_hat, phi=phi, shelved=(D["shelve"][0] if regime == "mix" else 0.0),
                bought=(D["impl"][0] if regime == "mix" else 0.0), total=st["total"], shares=st.get("shares"),
                growth=mu * ell + F * li, used=F / mu, W=np.log(d) / beta + np.log(1 - h) - np.log(Lam) - L)
