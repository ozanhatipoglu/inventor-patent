import numpy as np
from scipy.optimize import brentq

def pareto(s, theta):
    c = (1.0 + s) ** (-theta)
    pibar = 1.0 - theta / ((1.0 + theta) * (1.0 + s))
    ell = np.log1p(s) + 1.0 / theta
    return c, pibar, ell

def regime_of(s, b, iota, eta):
    if eta <= 0 or iota <= 0:
        return "N"
    if iota >= max(s, b):
        return "D"
    return "C" if iota >= s else "U"

def pioneer_value_C(mu, kappa, theta, n, rho, s, delta, iota, eta, vs):
    c, pibar, ell = pareto(s, theta)
    Delta = rho + delta + mu - n
    Bv = iota / ((1.0 + iota) * Delta)
    lam_hat = np.inf if kappa <= 0 else Bv / kappa
    if lam_hat <= 1.0 + s:
        G, phi = 0.0, 0.0
    else:
        tail = 0.0 if np.isinf(lam_hat) else ((1.0 + s) / lam_hat) ** theta
        phi = 1.0 - tail
        trunc = 0.0 if np.isinf(lam_hat) else (1.0 + s) ** theta * lam_hat ** (-theta - 1.0)
        G = Bv * theta / (theta + 1.0) * (1.0 / (1.0 + s) - trunc) - kappa * phi
    effective_rate = 0.0 if vs == 0.0 else eta * vs
    arrival_weight = 1.0 if np.isinf(effective_rate) else effective_rate / (Delta + effective_rate)
    vbar = pibar / Delta + arrival_weight * G
    return vbar, lam_hat, phi

def pioneer_value_D(mu, xi, theta, n, rho, s, delta, iota, eta, m):
    c, pibar, ell = pareto(s, theta)
    Delta = rho + delta + mu - n
    g = iota / (1.0 + iota) - Delta * xi
    kap = 1.0 / (1.0 + iota) - (m - 1.0) * max(g, 0.0) if np.isfinite(m) else -np.inf
    if kap <= 0:
        lam_star, qB, Om = np.inf, 0.0, 0.0
    else:
        lam_star = max(1.0 / ((1.0 + iota) * kap), 1.0 + s)
        qB = ((1.0 + s) / lam_star) ** theta
        Om = qB / Delta * (kap - theta / ((1.0 + theta) * (1.0 + iota) * lam_star))
    return (pibar + eta * Om) / (Delta + eta), lam_star, qB, g

def _state_N(mu, theta, s, delta):
    c, pibar, ell = pareto(s, theta)
    p = mu / (mu + delta)
    return dict(shares=dict(PO=p, X=1 - p), Lam=1 - p * pibar, lnlam=p * ell, F=0.0)

def _state_D(mu, theta, s, delta, iota, eta, lam_star, qB):
    c, pibar, ell = pareto(s, theta)
    li = np.log1p(iota)
    pPOb = mu * qB / (mu + delta + eta)
    pPOd = mu * (1 - qB) / (mu + delta + eta)
    pPC = eta * pPOb / (mu + delta)
    pXO = delta * (pPOb + pPOd) / (mu + eta)
    pXC = delta * pPC / mu
    pF = eta * (pPOd + pXO) / (mu + delta)
    pFX = delta * pF / mu
    Ib, Jb = (theta / ((theta + 1) * lam_star), np.log(lam_star) + 1 / theta) if qB > 0 else (0.0, 0.0)
    Id, Jd = (((theta / ((theta + 1) * (1 + s)) - qB * Ib) / (1 - qB), (ell - qB * Jb) / (1 - qB))
              if qB < 1 else (0.0, 0.0))
    Lam = pPOb * Ib + pPC * Ib / (1 + iota) + pPOd * Id + pF / (1 + iota) + pXO + pXC + pFX
    lnlam = pPOb * Jb + pPC * (Jb + li) + pPOd * Jd + pF * li
    return dict(shares=dict(POb=pPOb, POd=pPOd, PC=pPC, XO=pXO, XC=pXC, F=pF, FX=pFX),
                Lam=Lam, lnlam=lnlam, F=eta * (pPOb + pPOd + pXO))

def _state_C(mu, theta, s, delta, iota, eta, etaX, lam_hat, phi):
    c, pibar, ell = pareto(s, theta)
    li = np.log1p(iota)
    pPOs = mu * phi / (mu + delta + eta)
    pPOl = mu * (1 - phi) / (mu + delta)
    first_adoption_flow = mu * phi if np.isinf(eta) else eta * pPOs
    pPC = first_adoption_flow / (mu + delta)
    pXO = delta * (pPOs + pPOl) / (mu + etaX)
    pXC = delta * pPC / mu
    pF = etaX * pXO / (mu + delta)
    pFX = delta * pF / mu
    if np.isinf(lam_hat) or phi == 0.0:
        trunc, Jl = 0.0, 0.0
        if phi == 0.0:
            trunc, Jl = theta / ((theta + 1) * (1 + s)), ell
        Il = trunc
    else:
        Il = theta / (theta + 1) * (1 + s) ** theta * lam_hat ** (-theta - 1)
        Jl = (1 - phi) * (np.log(lam_hat) + 1 / theta)
    Is = theta / ((theta + 1) * (1 + s)) - Il
    Js = ell - Jl
    ms = (Is / phi, Js / phi) if phi > 0 else (0.0, 0.0)
    ml = (Il / (1 - phi), Jl / (1 - phi)) if phi < 1 else (0.0, 0.0)
    Lam = (pPOs * ms[0] + pPC * ms[0] / (1 + iota) + pPOl * ml[0] + pF / (1 + iota) + pXO + pXC + pFX)
    lnlam = pPOs * ms[1] + pPC * (ms[1] + li) + pPOl * ml[1] + pF * li
    return dict(shares=dict(POs=pPOs, POl=pPOl, PC=pPC, XO=pXO, XC=pXC, F=pF, FX=pFX),
                Lam=Lam, lnlam=lnlam, F=first_adoption_flow + etaX * pXO)

def steady_state(theta=4.0, n=0.02, rho=0.04, s=0.03, b=0.0, delta=0.05,
                 iota=0.08, eta=0.2, k=0.2, vs=0.5, m=4.0):
    c, pibar, ell = pareto(s, theta)
    gi, li = iota / (1 + iota), np.log1p(iota)
    reg = regime_of(s, b, iota, eta)
    out = dict(regime=reg, note="", lam_star=np.nan, qB=np.nan)
    vs = vs if m <= 1 else 1.0
    if reg == "D":
        A, Bq = theta * ell, theta * li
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
            muN = n / (theta * ell); DN = rho + delta + muN - n
            if gi / DN < k * c * pibar / DN:
                out["note"] = "a second steady state without follow-ons also exists"
            if np.isfinite(m) and qB > 0 and k * X > m * eta * g / Delta ** 2:
                out["note"] += " shelving may beat implementing"
            out.update(eta_eff=eta, lam_hat=np.nan, phi_lam=np.nan, lam_star=lam_star, qB=qB,
                       to_expiry=qB * delta / (delta + mu) + (1 - qB) * delta / (delta + mu + eta))
        else:
            reg = "N"; out["note"] = "follow-on not privately worth validating in regime D"
    if reg == "N":
        mu = n / (theta * ell)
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
        res = lambda mu: theta * (mu * ell + inner(mu)[4]["F"] * li) - n
        mu_hi = n / (theta * ell)
        mu = mu_hi if res(mu_hi) <= 1e-15 else brentq(res, 1e-9, mu_hi, xtol=1e-15)
        X, lam_hat, phi, etaX, st = inner(mu)
        Delta = rho + delta + mu - n
        out.update(eta_eff=etaX, lam_hat=lam_hat, phi_lam=phi)
    F, Lam, lnlam = st["F"], st["Lam"], st["lnlam"]
    d = X / (Lam + X * (mu / c + F * k))
    hE, hI = mu * d / c, F * k * d
    M = -np.log(Lam) - lnlam
    out.update(mu=mu, Delta=Delta, X=X, d=d, w=X / d, hE=hE, hI=hI, F=F, phi=F / mu,
               pi_share=hI / (hE + hI), Lam=Lam, lnlam=lnlam, M=M, shares=st["shares"],
               growth=theta * (mu * ell + F * li) / theta,
               W=np.log(d) / theta + np.log(1 - hE - hI) + M, regime_eff=reg)
    return out

def transition_N(delta_new, delta_old, theta, n, rho, s, T=1200.0, dt=0.1, omega=0.3, tol=1e-10, maxit=4000):
    c, pibar, ell = pareto(s, theta)
    old = steady_state(theta=theta, n=n, rho=rho, s=s, delta=delta_old, eta=0.0)
    new = steady_state(theta=theta, n=n, rho=rho, s=s, delta=delta_new, eta=0.0)
    N = int(round(T / dt)); t = np.arange(N + 1) * dt
    mu = np.full(N + 1, new["mu"]); ustar = 1.0 / new["Delta"]
    for it in range(maxit):
        chi = rho + delta_new + mu - n
        u = np.empty(N + 1); u[N] = ustar
        for i in range(N - 1, -1, -1):
            e = np.exp(-chi[i] * dt); u[i] = (1 - e) / chi[i] + e * u[i + 1]
        d = np.empty(N + 1); p = np.empty(N + 1); h = np.empty(N + 1); mun = np.empty(N + 1)
        d[0], p[0] = old["d"], old["shares"]["PO"]
        for i in range(N + 1):
            h[i] = max(0.0, 1 - (1 - p[i] * pibar) * d[i] / (c * pibar * u[i])); mun[i] = h[i] * c / d[i]
            if i < N:
                d[i + 1] = d[i] * np.exp((theta * mun[i] * ell - n) * dt)
                p[i + 1] = p[i] + dt * (mun[i] * (1 - p[i]) - delta_new * p[i])
        err = np.abs(mun - mu).max()
        mu = (1 - omega) * mu + omega * mun
        if err < tol:
            break
    lnc = np.log(d) / theta + n * t / theta + np.log(1 - h) - np.log(1 - p * pibar) - p * ell
    disc = np.exp(-(rho - n) * t)
    U = np.trapezoid(disc * lnc, t) + disc[-1] * (lnc[-1] / (rho - n) + (n / theta) / (rho - n) ** 2)
    return dict(t=t, d=d, p=p, h=h, mu=mu, u=u, U=U, it=it, err=err, new=new, old=old)
