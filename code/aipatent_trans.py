import numpy as np
from scipy.integrate import solve_bvp

def par(S, theta):
    return (1 + S) ** (-theta), 1 - theta / ((1 + theta) * (1 + S)), np.log1p(S) + 1 / theta

def bgp(theta, beta, n, rho, delta, S, alpha=0.0, tau=0.0):
    c0, pibar, ell = par(S, theta); c = c0 * (1 - alpha)
    mu = n / (beta * ell); Delta = rho + delta + mu - n; u = 1 / Delta
    X = c * pibar * (1 - tau) * u; p = mu / (mu + delta); Lam = 1 - p * pibar
    d = X / (Lam + X * mu / c); h = mu * d / c
    return dict(mu=mu, u=u, d=d, h=h, p=p, Lam=Lam, W=np.log(d) / beta + np.log(1 - h) - np.log(Lam) - p * ell)

def _flow(lnd, p0, p1, u, P):
    c, pb0, pb1, tau = P["c"], P["pb0"], P["pb1"], P["tau"]
    Lam = 1 - p0 * pb0 - p1 * pb1
    mu = np.maximum(0.0, c * np.exp(-lnd) - Lam / (pb1 * (1 - tau) * u))
    return mu, Lam

def _index(lnd, p0, p1, u, P):
    mu, Lam = _flow(lnd, p0, p1, u, P)
    h = mu * np.exp(lnd) / P["c"]
    return lnd / P["beta"] + np.log(1 - h) - np.log(Lam) - p0 * P["ell0"] - p1 * P["ell1"], mu, h

def transition(theta, beta, n, rho, delta, S0, S1, alpha=0.0, tau=0.0, start=None, method="bvp", T=None, tol=1e-6,
               dt=0.05, damp=0.3, maxit=5000, u_init=None):
    c1, pb1, ell1 = par(S1, theta); _, pb0, ell0 = par(S0, theta)
    old = bgp(theta, beta, n, rho, delta, S0); new = bgp(theta, beta, n, rho, delta, S1, alpha, tau)
    st = dict(d=old["d"], p0=old["p"]) if start is None else start
    P = dict(c=c1 * (1 - alpha), pb0=pb0, pb1=pb1, ell0=ell0, ell1=ell1, tau=tau, beta=beta)
    T = (10.0 / n) if T is None else T
    r = rho - n
    if method == "bvp":
        kap = n; xmax = 1 - np.exp(-kap * T)
        def rhs(x, y):
            lnd, p0, p1, u, _ = y
            mu, _ = _flow(lnd, p0, p1, u, P)
            jac = 1 / (kap * (1 - x))
            w, _, _ = _index(lnd, p0, p1, u, P)
            return np.vstack([(beta * mu * ell1 - n), -(mu + delta) * p0, mu * (1 - p1) - delta * p1,
                              (rho + delta + mu - n) * u - 1, (1 - x) ** (r / kap) * (w - old["W"])]) * jac
        def bc(ya, yb):
            muT, _ = _flow(yb[0], yb[1], yb[2], yb[3], P)
            return np.array([ya[0] - np.log(st["d"]), ya[1] - st["p0"], ya[2], (rho + delta + muT - n) * yb[3] - 1, ya[4]])
        x = np.unique(np.concatenate([np.linspace(0, xmax, 400), 1 - np.exp(-kap * np.linspace(0, min(T, 60.0), 400))]))
        t = -np.log1p(-x) / kap
        y = np.vstack([np.log(st["d"]) + (np.log(new["d"]) - np.log(st["d"])) * (1 - np.exp(-n * t)), st["p0"] * np.exp(-(new["mu"] + delta) * t),
                       new["p"] * (1 - np.exp(-(new["mu"] + delta) * t)), np.full_like(x, new["u"]), np.zeros_like(x)])
        sol = solve_bvp(rhs, bc, x, y, tol=tol, max_nodes=200000, verbose=0)
        x = sol.x; t = -np.log1p(-x) / kap; lnd, p0, p1, u, cum = sol.y
        w, mu, h = _index(lnd, p0, p1, u, P)
        dU = cum[-1] + np.exp(-r * t[-1]) * (w[-1] - old["W"]) / r
        ok = sol.status == 0; info = dict(nodes=x.size, rms=float(sol.rms_residuals.max()), status=sol.status)
        dense = lambda tt: sol.sol(1 - np.exp(-kap * np.asarray(tt)))[:4]
    else:
        t = np.unique(np.concatenate([np.arange(0, 60.0, dt), 60.0 * np.exp(np.linspace(0, np.log(T / 60.0), int(40 * np.log(T / 60.0) / dt ** 0.5) + 2))]))
        N = t.size - 1; h_ = np.diff(t)
        u = np.full(N + 1, new["u"]) if u_init is None else np.interp(t, u_init[0], u_init[1])
        lnd = np.empty(N + 1); p0 = np.empty(N + 1); p1 = np.empty(N + 1); mu = np.empty(N + 1)
        cc, tt = P["c"], pb1 * (1 - tau)
        def f(ld, a0, a1, uu):
            m_ = max(0.0, cc * np.exp(-ld) - (1 - a0 * pb0 - a1 * pb1) / (tt * uu))
            return m_, beta * m_ * ell1 - n, -(m_ + delta) * a0, m_ * (1 - a1) - delta * a1
        for it in range(maxit):
            lnd[0], p0[0], p1[0] = np.log(st["d"]), st["p0"], 0.0
            for i in range(N):
                m_, k1, k2, k3 = f(lnd[i], p0[i], p1[i], u[i]); mu[i] = m_; s_ = h_[i]
                _, l1, l2, l3 = f(lnd[i] + s_ * k1, p0[i] + s_ * k2, p1[i] + s_ * k3, u[i + 1])
                lnd[i + 1] = lnd[i] + 0.5 * s_ * (k1 + l1); p0[i + 1] = p0[i] + 0.5 * s_ * (k2 + l2); p1[i + 1] = p1[i] + 0.5 * s_ * (k3 + l3)
            mu[N] = f(lnd[N], p0[N], p1[N], u[N])[0]
            chi = rho + delta + mu - n; un = np.empty(N + 1); un[N] = 1 / chi[N]
            for i in range(N - 1, -1, -1):
                cb = 0.5 * (chi[i] + chi[i + 1]); e = np.exp(-cb * h_[i]); un[i] = (1 - e) / cb + e * un[i + 1]
            err = np.abs(un / u - 1).max()
            if err < tol or maxit == 1: break
            u = (1 - damp) * u + damp * un
        w, mu, h = _index(lnd, p0, p1, u, P)
        fz = np.exp(-r * t) * (w - old["W"]); dU = np.trapezoid(fz, t) + np.exp(-r * t[-1]) * (w[-1] - old["W"]) / r
        ok = err < tol; info = dict(it=it, err=float(err), nodes=N + 1); dense = None
    return dict(t=t, d=np.exp(lnd), p0=p0, p1=p1, u=u, mu=mu, h=h, w=w, dU=dU, G=r * dU, gap=new["W"] - old["W"], old=old, new=new, ok=ok, info=info, dense=dense, P=P)

def shoot(theta, beta, n, rho, delta, S0, S1, alpha=0.0, tau=0.0, horizon=400.0, nbis=70):
    from scipy.integrate import solve_ivp
    c1, pb1, ell1 = par(S1, theta); _, pb0, ell0 = par(S0, theta)
    old = bgp(theta, beta, n, rho, delta, S0); new = bgp(theta, beta, n, rho, delta, S1, alpha, tau)
    P = dict(c=c1 * (1 - alpha), pb0=pb0, pb1=pb1, ell0=ell0, ell1=ell1, tau=tau, beta=beta)
    def rhs(t, y):
        mu, _ = _flow(y[0], y[1], y[2], max(y[3], 1e-12), P)
        return [beta * mu * ell1 - n, -(mu + delta) * y[1], mu * (1 - y[2]) - delta * y[2], (rho + delta + mu - n) * y[3] - 1]
    hi_ev = lambda t, y: y[3] - 20 * new["u"]; hi_ev.terminal = True
    lo_ev = lambda t, y: y[3] - new["u"] / 20; lo_ev.terminal = True
    def run(u0):
        return solve_ivp(rhs, (0, horizon), [np.log(old["d"]), old["p"], 0.0, u0], method="LSODA", events=[hi_ev, lo_ev], rtol=1e-10, atol=1e-12, dense_output=True)
    lo, hi = new["u"] / 20 * 1.0001, 20 * new["u"] * 0.9999
    for _ in range(nbis):
        mid = 0.5 * (lo + hi); s = run(mid)
        if s.t_events[0].size: hi = mid
        elif s.t_events[1].size: lo = mid
        else: break
    mid = 0.5 * (lo + hi); s = run(mid)
    return dict(u0=mid, sol=s, t_end=s.t[-1], P=P, old=old, new=new)
