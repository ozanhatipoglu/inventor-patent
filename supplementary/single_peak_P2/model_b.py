import math
from scipy.optimize import brentq

INF = float("inf")

def prim(s, th):
    a = 1.0 + s
    c = a ** (-th)
    pib = 1.0 - th / ((1.0 + th) * a)
    ell = math.log(a) + 1.0 / th
    return a, c, pib, ell

def WN(s, th, n, rho, de):
    a, c, pib, ell = prim(s, th)
    mu = n / (th * ell)
    D = rho + de + mu - n
    p = mu / (mu + de)
    X = c * pib / D
    Lam = 1.0 - p * pib
    d = X / (Lam + X * mu / c)
    h = (mu / c) * d
    return math.log(d) / th + math.log(1.0 - h) - math.log(Lam) - p * ell

def _inner(mu, s, iota, th, n, rho, de, eta, k, alpha, be=None):
    a, c, pib, ell = prim(s, th)
    c_eff = (1.0 - alpha) * c
    g = iota / (1.0 + iota)
    D = rho + de + mu - n
    phi = 1.0 if eta == INF else eta / (D + eta)
    E1 = 1.0 - pib

    def parts(Y):
        if k == 0.0:
            return 1.0, E1
        lh = g / (k * Y)
        if lh <= a:
            return 0.0, 0.0
        r = a / lh
        q = 1.0 - r ** th
        e = th / ((1.0 + th) * a) * (1.0 - r ** (th + 1.0))
        return q, e

    def resid(Y):
        q, e = parts(Y)
        return Y - c_eff * (pib + phi * (g * e - k * Y * q))

    lo, hi = c_eff * pib, c_eff * (pib + phi * g * E1)
    if resid(lo) >= 0.0:
        Y = lo
    else:
        Y = brentq(resid, lo, hi * (1 + 1e-12) + 1e-300, xtol=1e-16, rtol=1e-15)
    q, e = parts(Y)
    X = Y / D
    f_share = 1.0 if eta == INF else eta / (mu + de + eta)
    F = f_share * mu * q
    return dict(a=a, c=c, c_eff=c_eff, pib=pib, ell=ell, g=g, D=D, Y=Y, X=X,
                q=q, e=e, F=F, f_share=f_share, mu=mu)

def growth_resid(mu, s, iota, th, n, rho, de, eta, k, alpha, be=None):
    be = th if be is None else be
    o = _inner(mu, s, iota, th, n, rho, de, eta, k, alpha)
    return be * (mu * o["ell"] + o["F"] * math.log1p(iota)) - n

def solve(s, iota, th, n, rho, de, eta, k, alpha=0.0, full=False, be=None):
    be = th if be is None else be
    a, c, pib, ell = prim(s, th)
    mu_hi = n / (be * ell)
    args = (s, iota, th, n, rho, de, eta, k, alpha, be)
    if growth_resid(mu_hi, *args) <= 0.0:
        mu = mu_hi
    else:
        mu = brentq(growth_resid, mu_hi * 1e-12, mu_hi, args=args, xtol=1e-18, rtol=1e-14)
    o = _inner(mu, *args[:-1])
    p = mu / (mu + de)
    pC = o["F"] / (mu + de)
    Lam = 1.0 - p * pib - o["g"] * (o["f_share"] * mu / (mu + de)) * o["e"]
    L = p * ell + pC * math.log1p(iota)
    X = o["X"]
    den = Lam + X * (mu / o["c_eff"] + k * o["F"])
    d = X / den
    h = (mu / o["c_eff"] + k * o["F"]) * d
    W = math.log(d) / be + math.log(1.0 - h) - math.log(Lam) - L
    if full:
        o.update(p=p, pC=pC, Lam=Lam, L=L, d=d, h=h, W=W, den=den)
        return o
    return W

def W_lemma(o, th, k):
    return (math.log(o["X"]) / th
            - (1 + 1 / th) * math.log(o["Lam"] + o["X"] * (o["mu"] / o["c_eff"] + k * o["F"]))
            - o["L"])

def maximise(f, lo, hi_x=8.0, ngrid=400, refine=3):
    x0 = math.log1p(lo)
    xa, xb = x0, max(hi_x, x0 + 1.0)
    best = None
    for _ in range(refine + 1):
        xs = [xa + (xb - xa) * i / ngrid for i in range(ngrid + 1)]
        vals = [f(math.expm1(x)) for x in xs]
        j = max(range(len(xs)), key=lambda i: vals[i])
        best = (math.expm1(xs[j]), vals[j])
        xa, xb = xs[max(j - 1, 0)], xs[min(j + 1, ngrid)]
    return best

def WN_x(x, th, n, rho, de):
    pib = 1.0 - th / (1.0 + th) * math.exp(-x)
    ell = x + 1.0 / th
    mu = n / (th * ell)
    D = rho + de + mu - n
    p = mu / (mu + de)
    Q = 1.0 - p * pib + mu * pib / D
    return -x + math.log(pib / D) / th - (1 + 1 / th) * math.log(Q) - p * ell

def WNb_x(x, th, be, n, rho, de):
    pib = 1.0 - th / (1.0 + th) * math.exp(-x)
    ell = x + 1.0 / th
    mu = n / (be * ell)
    D = rho + de + mu - n
    p = mu / (mu + de)
    Q = 1.0 - p * pib + mu * pib / D
    return -(th / be) * x + math.log(pib / D) / be - (1 + 1 / be) * math.log(Q) - p * ell
