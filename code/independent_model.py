import numpy as np
from scipy.optimize import brentq

def piece(theta, s, a, b):
    lo = max(a, 1.0 + s)
    if not b > lo: return 0.0, 0.0, 0.0
    S = lambda x: ((1 + s) / x) ** theta if np.isfinite(x) else 0.0
    I = lambda x: theta / (theta + 1) * (1 + s) ** theta * x ** (-theta - 1) if np.isfinite(x) else 0.0
    J = lambda x: S(x) * (np.log(x) + 1 / theta) if np.isfinite(x) else 0.0
    return S(lo) - S(b), I(lo) - I(b), J(lo) - J(b)

def rules(mu, kap, p):
    th, n, rho, s, dl, io, eta, m, shelve = p["theta"], p["n"], p["rho"], p["s"], p["delta"], p["iota"], p["eta"], p["m"], p.get("allow_shelve", False)
    Dl = rho + dl + mu - n; gam = io / (1 + io); g = gam - Dl * kap
    brk = []
    lam_hat = gam / (Dl * kap) if kap > 0 else np.inf; brk.append(lam_hat)
    K = 1 - Dl * kap - m * g
    lam_B = 1 / ((1 + io) * K) if K > 0 else np.inf; brk.append(lam_B)
    lam_S = np.inf; lam_Z = np.inf
    if shelve:
        den = Dl * kap - m * g * eta / Dl
        lam_S = gam / den if den > 0 else np.inf
        Kz = 1 - m * g * (Dl + eta) / Dl
        lam_Z = 1 / Kz if Kz > 0 else np.inf
        brk += [lam_S, lam_Z]
    def aU(lam): return "use" if gam / (lam * Dl) - kap >= 0 else "dead"
    def vals(lam):
        impl = (K - 1 / (lam * (1 + io))) / Dl
        sh = (1 - m * g * (Dl + eta) / Dl - 1 / lam) / Dl if shelve else -np.inf
        return impl, sh
    def aD(lam):
        impl, sh = vals(lam)
        if impl >= max(sh, 0.0): return "impl"
        if sh > 0: return "shelve"
        return "disp"
    edges = sorted(set([1 + s] + [b for b in brk if np.isfinite(b) and b > 1 + s])) + [np.inf]
    cls = []
    for a, b in zip(edges[:-1], edges[1:]):
        mid = np.sqrt(a * b) if np.isfinite(b) else 2 * a + 1
        P, I, J = piece(th, s, a, b)
        if P > 0: cls.append(dict(a=a, b=b, P=P, I=I, J=J, aU=aU(mid), aD=aD(mid)))
    return dict(Delta=Dl, gam=gam, g=g, K=K, lam_hat=lam_hat, lam_B=lam_B, lam_S=lam_S, lam_Z=lam_Z, cls=cls)

def vbar(mu, kap, om, p):
    R = rules(mu, kap, p); Dl, gam, g, K = R["Delta"], R["gam"], R["g"], R["K"]
    io, eta, m = p["iota"], p["eta"], p["m"]
    EU = ED = Epi = 0.0
    for c in R["cls"]:
        P, I = c["P"], c["I"]
        Epi += P - I
        EU += (P - I) / Dl + ((gam * I / Dl - kap * P) if c["aU"] == "use" else 0.0)
        if c["aD"] == "impl": ED += (K * P - I / (1 + io)) / Dl
        elif c["aD"] == "shelve": ED += ((1 - m * g * (Dl + eta) / Dl) * P - I) / Dl
    return (Epi + eta * ((1 - om) * EU + om * ED)) / (Dl + eta), R

def states(mu, om, R, p):
    th, s, dl, io, eta = p["theta"], p["s"], p["delta"], p["iota"], p["eta"]
    cls = R["cls"]; nc = len(cls); names = []
    for j in range(nc): names += [f"PO{j}", f"PC{j}", f"PN{j}", f"PS{j}"]
    names += ["F", "XO", "XN", "XC", "XS", "FX"]; ix = {a: i for i, a in enumerate(names)}; N = len(names)
    Q = np.zeros((N, N))
    def add(a, b, r): Q[ix[a], ix[b]] += r
    for a in names:
        for j, c in enumerate(cls): add(a, f"PO{j}", mu * c["P"])
    for j, c in enumerate(cls):
        add(f"PO{j}", "XO", dl)
        add(f"PO{j}", f"PC{j}" if c["aU"] == "use" else f"PN{j}", eta * (1 - om))
        add(f"PO{j}", {"impl": f"PC{j}", "disp": "F", "shelve": f"PS{j}"}[c["aD"]], eta * om)
        add(f"PC{j}", "XC", dl); add(f"PN{j}", "XN", dl); add(f"PS{j}", "XS", dl)
    add("F", "FX", dl); add("XO", "XN", eta * (1 - om)); add("XO", "F", eta * om); add("XS", "F", eta)
    Q -= np.diag(Q.sum(1))
    M = np.vstack([Q.T, np.ones(N)]); rhs = np.zeros(N + 1); rhs[-1] = 1
    pi = np.linalg.lstsq(M, rhs, rcond=None)[0]; sh = dict(zip(names, pi))
    Lam = L = flow = 0.0; agg = dict(PO=0.0, PC=0.0, PN=0.0, PS=0.0)
    for j, c in enumerate(cls):
        i1, j1 = c["I"] / c["P"], c["J"] / c["P"]
        plain = sh[f"PO{j}"] + sh[f"PN{j}"] + sh[f"PS{j}"]
        Lam += plain * i1 + sh[f"PC{j}"] * i1 / (1 + io); L += (plain + sh[f"PC{j}"]) * j1 + sh[f"PC{j}"] * np.log1p(io)
        flow += sh[f"PO{j}"] * eta * ((1 - om) * (c["aU"] == "use") + om * (c["aD"] in ("impl", "disp")))
        for a in agg: agg[a] += sh[f"{a}{j}"]
    Lam += sh["F"] / (1 + io) + sh["XO"] + sh["XN"] + sh["XC"] + sh["XS"] + sh["FX"]; L += sh["F"] * np.log1p(io)
    flow += eta * om * sh["XO"] + eta * sh["XS"]
    agg.update({a: sh[a] for a in ("F", "XO", "XN", "XC", "XS", "FX")})
    return dict(shares=agg, Lam=Lam, L=L, flow=flow, resid=float(np.abs(pi @ Q).max()), total=float(pi.sum()))

def assemble(mu, X, om, p):
    th, be, n, s, k = p["theta"], p.get("beta", p["theta"]), p["n"], p["s"], p["k"]
    c = (1 + s) ** (-th) * (1 - p.get("alpha", 0.0)); ell = np.log1p(s) + 1 / th
    v, R = vbar(mu, k * X, om, p); st = states(mu, om, R, p)
    F, Lam, L = st["flow"], st["Lam"], st["L"]
    d = X / (Lam + X * (mu / c + F * k)); h = (mu / c + F * k) * d
    return dict(mu=mu, X=X, fe=X - c * v, gr=be * (mu * ell + F * np.log1p(p["iota"])) - n, W=np.log(d) / be + np.log(1 - h) - np.log(Lam) - L,
                d=d, h=h, F=F, used=F / mu, Lam=Lam, L=L, g=R["g"], R=R, st=st)

def X_roots(mu, om, p, ngrid=240):
    th, n, rho, s, dl, io, k = p["theta"], p["n"], p["rho"], p["s"], p["delta"], p["iota"], p["k"]
    c = (1 + s) ** (-th) * (1 - p.get("alpha", 0.0)); Dl = rho + dl + mu - n; gam = io / (1 + io)
    if k == 0: return [c * vbar(mu, 0.0, om, p)[0]]
    Xmax = gam / (Dl * k)
    f = lambda X: X - c * vbar(mu, k * X, om, p)[0]
    xs = np.linspace(Xmax * 1e-9, Xmax, ngrid); fs = np.array([f(x) for x in xs]); out = []
    for i in range(ngrid - 1):
        if fs[i] == 0: out.append(xs[i])
        elif fs[i] * fs[i + 1] < 0: out.append(brentq(f, xs[i], xs[i + 1], xtol=1e-15, rtol=1e-13))
    if fs[-1] == 0: out.append(xs[-1])
    return out

def paths(om, p, nmu=160, ngrid=240):
    th, be, n, s = p["theta"], p.get("beta", p["theta"]), p["n"], p["s"]; ell = np.log1p(s) + 1 / th
    mu_hi = n / (be * ell); mus = mu_hi * np.linspace(1e-4, 1.0, nmu)
    def gr(mu, which):
        r = X_roots(mu, om, p, ngrid)
        if len(r) <= which: return None
        return assemble(mu, r[which], om, p)["gr"]
    sols = []
    for which in range(3):
        vals = [gr(mu, which) for mu in mus]
        for i in range(nmu - 1):
            a, b = vals[i], vals[i + 1]
            if a is None or b is None: continue
            if a * b < 0:
                try:
                    mu = brentq(lambda x: (gr(x, which) if gr(x, which) is not None else np.nan), mus[i], mus[i + 1], xtol=1e-16, rtol=1e-13)
                    sols.append(assemble(mu, X_roots(mu, om, p, ngrid)[which], om, p))
                except Exception as e: pass
        if vals[-1] is not None and abs(vals[-1]) < 1e-13: sols.append(assemble(mu_hi, X_roots(mu_hi, om, p, ngrid)[which], om, p))
    return sols

def path_N(p):
    th, be, n, rho, s, dl, io, k = p["theta"], p.get("beta", p["theta"]), p["n"], p["rho"], p["s"], p["delta"], p["iota"], p["k"]
    c = (1 + s) ** (-th) * (1 - p.get("alpha", 0.0)); ell = np.log1p(s) + 1 / th; pib = 1 - th / ((1 + th) * (1 + s))
    mu = n / (be * ell); Dl = rho + dl + mu - n; X = c * pib / Dl; pp = mu / (mu + dl)
    Lam = 1 - pp * pib; L = pp * ell; d = X / (Lam + X * mu / c); h = mu / c * d
    return dict(mu=mu, X=X, W=np.log(d) / be + np.log(1 - h) - np.log(Lam) - L, is_eq=(io / (1 + io) - Dl * k * X) < 0)
