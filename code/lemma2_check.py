import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aipatent_ext import solve as solve_ext
from aipatent_mix2 import solve_mix2

def bisect(f, lo, hi, it=70):
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)

def moments(y, s, theta, gam, k):
    if gam == 0: return 0.0, 0.0, 0.0
    if k * y * (1 + s) >= gam: return 0.0, 0.0, 0.0
    r = k * y * (1 + s) / gam
    G = 1 - r ** theta
    m1 = theta / ((1 + theta) * (1 + s)) * (1 - r ** (theta + 1))
    return G, m1, gam * m1 - k * y * G

def path(theta, beta, n, rho, delta, s, iota, eta, k):
    c = (1 + s) ** (-theta); pib = 1 - theta / ((1 + theta) * (1 + s)); ell = np.log1p(s) + 1 / theta; gam = iota / (1 + iota)
    def y_of(mu):
        Dl = rho + delta + mu - n
        return bisect(lambda y: y - c * (pib + eta / (Dl + eta) * moments(y, s, theta, gam, k)[2]), 0.0, c * (pib + gam))
    def F_of(mu):
        return eta * mu * moments(y_of(mu), s, theta, gam, k)[0] / (mu + delta + eta)
    phi = lambda mu: beta * (mu * ell + F_of(mu) * np.log1p(iota)) - n
    mu = bisect(phi, 0.0, n / (beta * ell))
    Dl = rho + delta + mu - n; y = y_of(mu); X = y / Dl; G, m1, _ = moments(y, s, theta, gam, k)
    p = mu / (mu + delta); a = eta * mu / ((mu + delta + eta) * (mu + delta)); F = eta * mu * G / (mu + delta + eta)
    Lam = 1 - p * pib - a * gam * m1; L = p * ell + a * G * np.log1p(iota)
    d = X / (Lam + X * (mu / c + k * F)); h = (mu / c + k * F) * d
    W = np.log(d) / beta + np.log(1 - h) - np.log(Lam) - L
    return dict(mu=mu, X=X, W=W, F=F, G=G, Lam=Lam, L=L, d=d, h=h, y_of=y_of, phi=phi)

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rng = np.random.default_rng(20261204)
    dmu = dX = dW = dmu2 = dW2 = 0.0; viol_y = viol_phi = 0; used = unused = partial = 0
    for i in range(N):
        th = rng.uniform(1.5, 25); be = th * (1.0 if i % 2 == 0 else rng.uniform(0.03, 1)); n = rng.uniform(0.005, 0.03)
        de = n * np.exp(rng.uniform(np.log(1 / 3), np.log(40))); rho = n * (1 + np.exp(rng.uniform(np.log(1 / 6), np.log(12))))
        eta = n * np.exp(rng.uniform(np.log(0.05), np.log(4000))); k = 0.0 if i % 5 == 0 else np.exp(rng.uniform(np.log(0.002), np.log(3)))
        io = np.expm1(rng.uniform(0.05, 3) / th); s = np.expm1(rng.uniform(0, 3) / th) if i % 7 else 0.0
        r = path(th, be, n, rho, de, s, io, eta, k)
        a = solve_ext(theta=th, beta=be, n=n, rho=rho, delta=de, s=s, iota=io, eta=eta, k=k, vs=1.0, mode="origin")
        b = solve_mix2(theta=th, beta=be, n=n, rho=rho, delta=de, s=s, iota=io, eta=eta, k=k, m=1.0, omega=0.0)
        dmu = max(dmu, abs(r["mu"] / a["mu"] - 1)); dX = max(dX, abs(r["X"] / a["X"] - 1)); dW = max(dW, abs(r["W"] - a["W"]))
        dmu2 = max(dmu2, abs(r["mu"] / b["mu"] - 1)); dW2 = max(dW2, abs(r["W"] - b["W"]))
        used += r["G"] == 1.0; unused += r["G"] == 0.0; partial += 0 < r["G"] < 1
        g = np.linspace(1e-6, 1.0, 25) * n / (be * (np.log1p(s) + 1 / th))
        ys = np.array([r["y_of"](m) for m in g]); ph = np.array([r["phi"](m) for m in g])
        viol_y += bool(np.any(np.diff(ys) > 1e-12 * ys[:-1])); viol_phi += bool(np.any(np.diff(ph) <= 0))
    print(f"{N} draws: theta in [1.5,25], beta/theta = 1 (half) or in [0.03,1], eta/n in [0.05,4000], k = 0 (one in five) or in [0.002,3],"
          f" reach 0.05 to 3 steps, step s up to 3 mean log steps")
    print(f"  everyone uses the improvement in {used}, nobody in {unused}, some in {partial}")
    print(f"  against aipatent_ext.solve (origin): max relative gap in mu {dmu:.1e}, in X {dX:.1e}; max |W gap| {dW:.1e}")
    print(f"  against aipatent_mix2.solve_mix2 (omega = 0): max relative gap in mu {dmu2:.1e}; max |W gap| {dW2:.1e}")
    print(f"  y(mu) increasing somewhere on a grid of 25: {viol_y} draws; growth residual not strictly increasing: {viol_phi} draws")
    q = dict(theta=4.0, beta=4.0, n=0.02, rho=0.04, delta=0.05, s=0.03, eta=0.5)
    r0 = path(iota=0.0, k=0.0, **q)
    for pw in (0.5, 1.0, 2.0):
        gaps = []
        for t in (1e-2, 1e-4, 1e-6):
            r = path(iota=t ** pw, k=t, **q); gaps.append((abs(r["W"] - r0["W"]), r["G"]))
        print(f"  iota = t^{pw:g}, k = t, t = 1e-2, 1e-4, 1e-6: |W - W_N| = " + ", ".join(f"{g:.1e}" for g, _ in gaps) + "; G = " + ", ".join(f"{G:.3f}" for _, G in gaps))
