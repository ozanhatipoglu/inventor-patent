import math
import numpy as np
from scipy.optimize import brentq
from aipatent_model import pareto, pioneer_value_C, _state_N
from aipatent_mix2 import _D_rules, _states2, solve_mix2

NGRID, NDET, NMU = 160, 4, 25
STATS = dict(solves=0, checked=0, multi=0, fallback=0, fallback_fixed=0, changed=0, crossings2=0, branch_solves=0)

def reset_stats():
    for key in STATS:
        STATS[key] = 0

def _vbar_vec(mu, kap, theta, n, rho, s, delta, iota, eta, m, omega):
    kap = np.asarray(kap, dtype=float)
    c, pibar, ell = pareto(s, theta)
    Delta = rho + delta + mu - n
    gam = iota / (1 + iota)
    lo = 1.0 + s
    S = lambda x: (lo / np.maximum(x, lo)) ** theta
    I = lambda x: theta / (theta + 1) * S(x) / np.maximum(x, lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam_hat = np.where(kap > 0, gam / (Delta * np.where(kap > 0, kap, 1.0)), np.inf)
        use = lam_hat > lo
        G = np.where(use, gam / Delta * (I(lo) - I(lam_hat)) - kap * (1 - S(lam_hat)), 0.0)
        vU = pibar / Delta + eta / (Delta + eta) * G
        g = gam - Delta * kap
        gp = np.maximum(g, 0.0)
        K = 1 / (1 + iota) - (m - 1) * gp
        den = Delta * kap - m * gp * eta / Delta
        Kz = 1 - m * gp * (Delta + eta) / Delta
        lamS = np.where(den > 0, gam / np.where(den > 0, den, 1.0), np.inf)
        lamB = np.where(K > 0, 1 / ((1 + iota) * np.where(K > 0, K, 1.0)), np.inf)
        lamZ = np.where(Kz > 0, 1 / np.where(Kz > 0, Kz, 1.0), np.inf)
        a1 = np.maximum(lamB, lo); b1 = np.maximum(lamS, a1)
        P1, I1 = S(a1) - S(b1), I(a1) - I(b1)
        a2 = np.maximum(np.maximum(lamS, lamZ), lo)
        P2, I2 = S(a2), I(a2)
        EvD = (np.where(P1 > 0, K * P1 - I1 / (1 + iota), 0.0) + np.where(P2 > 0, Kz * P2 - I2, 0.0)) / Delta
    vD = (pibar + eta * EvD) / (Delta + eta)
    return (1 - omega) * vU + omega * vD

def solve_mix3(theta=4.0, beta=None, n=0.02, rho=0.04, s=0.03, delta=0.05, iota=0.08, eta=0.2, k=0.2, m=4.0,
               omega=0.0, alpha=0.0, shelve=True, select="lowest", legacy=None):
    STATS["solves"] += 1
    r0 = dict(legacy) if legacy is not None else solve_mix2(theta=theta, beta=beta, n=n, rho=rho, s=s, delta=delta, iota=iota,
                                                            eta=eta, k=k, m=m, omega=omega, alpha=alpha, shelve=shelve)
    r0.update(nval=1, n0=1, npaths=1, select=select, changed=False, branch=False, W_legacy=r0["W"], legacy_regime=r0["regime"])
    if select == "legacy" or omega <= 0 or k <= 0 or m == math.inf or not shelve:
        return r0
    beta = theta if beta is None else beta
    c0, pibar, ell = pareto(s, theta)
    c = c0 * (1.0 - alpha)
    gi, li = iota / (1 + iota), np.log1p(iota)
    a7 = (theta, n, rho, s, delta, iota, eta)
    mu_hi = n / (beta * ell)
    which = 0 if select == "lowest" else -1
    STATS["checked"] += 1

    def Xmax(mu):
        return gi / ((rho + delta + mu - n) * k)

    def fvec(mu, xs):
        return xs - c * _vbar_vec(mu, k * xs, *a7, m, omega)

    def fsc(mu, X):
        Delta = rho + delta + mu - n
        vU = pioneer_value_C(mu, k * X, *a7, 1.0)[0]
        vD = (pibar + eta * _D_rules(mu, k * X, *a7, m, True)[2]) / (Delta + eta)
        return X - c * ((1 - omega) * vU + omega * vD)

    def brackets(mu):
        xm = Xmax(mu)
        xs = np.linspace(xm * 1e-9, xm, NGRID)
        fs = fvec(mu, xs)
        idx = np.nonzero(fs[:-1] * fs[1:] < 0)[0]
        return xs, fs, idx

    def nroots(mu):
        xs, fs, idx = brackets(mu)
        return len(idx) + int(fs[-1] == 0)

    def root(mu, w):
        xs, fs, idx = brackets(mu)
        if fs[-1] == 0 and (w == -1 or len(idx) == 0):
            return xs[-1]
        if len(idx) == 0:
            return None
        i = idx[w]
        return brentq(lambda X: fsc(mu, X), xs[i], xs[i + 1], xtol=1e-16, rtol=1e-14)

    def at(mu, X):
        _, lam_hat, phi = pioneer_value_C(mu, k * X, *a7, 1.0)
        g, D, _ = _D_rules(mu, k * X, *a7, m, True)
        return lam_hat, phi, g, D, _states2(mu, theta, s, delta, iota, eta, omega, lam_hat, phi, D)

    def resid(mu, w):
        X = root(mu, w)
        if X is None:
            return None
        return beta * (mu * ell + at(mu, X)[4]["F"] * li) - n

    def branch(w):
        grid = mu_hi * np.concatenate(([1e-6], np.linspace(0.02, 1.0, NMU - 1)))
        vals = [resid(x, w) for x in grid]
        found = []
        if vals[-1] is not None and vals[-1] <= 1e-15:
            found.append(mu_hi)

        class _Gone(Exception):
            pass

        def rr(x):
            v = resid(x, w)
            if v is None:
                raise _Gone
            return v
        for i in range(NMU - 2, -1, -1):
            a, b = vals[i], vals[i + 1]
            if a is None or b is None or a * b > 0 or (a == 0 and b == 0):
                continue
            try:
                mu = brentq(rr, grid[i], grid[i + 1], xtol=1e-17, rtol=1e-13)
            except _Gone:
                continue
            v = resid(mu, w)
            if v is not None and abs(v) < 1e-9:
                found.append(mu)
        if not found:
            return None
        mu = max(found)
        return mu, root(mu, w), len(found)

    validating = r0["regime"] == "mix" and r0["g"] >= 0
    det = [nroots(x) for x in mu_hi * np.linspace(0.02, 1.0, NDET)]
    n0 = nroots(r0["mu"]) if validating else 0
    r0["nval"] = r0["n0"] = n0
    if not validating:
        STATS["fallback"] += 1
    if validating and n0 <= 1 and max(det) <= 1:
        return r0
    if not validating and max(det) == 0 and all(nroots(x) == 0 for x in mu_hi * np.linspace(0.005, 1.0, 3 * NDET + 1)):
        return r0
    if validating and (n0 > 1 or max(det) > 1):
        STATS["multi"] += 1
    STATS["branch_solves"] += 1
    if validating and which == 0 and n0 > 1 and abs(r0["X"] - root(r0["mu"], 0)) <= 1e-9 * r0["X"]:
        r0.update(branch=True)
        return r0
    sol = branch(which)
    if sol is None:
        sol = branch(-1 - which)
    if sol is None:
        return r0
    mu, X, ncross = sol
    if ncross > 1:
        STATS["crossings2"] += 1
    lam_hat, phi, g, D, st = at(mu, X)
    Delta = rho + delta + mu - n
    F, Lam, L = st["F"], st["Lam"], st["lnlam"]
    d = X / (Lam + X * (mu / c + F * k))
    h = (mu / c + F * k) * d
    W = np.log(d) / beta + np.log(1 - h) - np.log(Lam) - L
    changed = (not validating) or abs(W - r0["W"]) > 1e-9
    if not validating:
        STATS["fallback_fixed"] += 1
    if changed:
        STATS["changed"] += 1
    return dict(regime="mix", consistent=True, mu=mu, Delta=Delta, X=X, d=d, h=h, F=F, Lam=Lam, L=L, g=g,
                lam_hat=lam_hat, phi=phi, shelved=D["shelve"][0], bought=D["impl"][0], total=st["total"],
                shares=st.get("shares"), growth=mu * ell + F * li, used=F / mu, W=W,
                nval=nroots(mu), n0=n0, npaths=ncross, select=select, changed=changed, branch=True, W_legacy=r0["W"],
                legacy_regime=r0["regime"])
