import warnings, numpy as np
warnings.filterwarnings("ignore")
from aipatent_trans import transition, bgp, par
from aipatent_ext import solve
from aipatent_model import transition_N
from trans_tables import setup, cals_all

e = 0.0
for th, be in ((4.0, 4.0), (4.0, 0.7), (15.0, 2 / 3), (21.0, 2 / 3)):
    for S in (0.0, 0.03, 0.2, 1.0):
        e = max(e, abs(bgp(th, be, 0.02, 0.04, 0.05, S)["W"] - solve(theta=th, beta=be, n=0.02, rho=0.04, delta=0.05, s=S, eta=0.0)["W"]))
print(f"1. balanced path against aipatent_ext.solve, 16 cases: max |dW| = {e:.1e}")
q = dict(theta=4.0, beta=4.0, n=0.02, rho=0.04, delta=0.05)
r = transition(S0=0.03, S1=0.03, **q); print(f"2. no change of policy: G = {r['G']:.1e}, max |w_t - W| = {np.abs(r['w'] - r['old']['W']).max():.1e}")
old = bgp(4.0, 4.0, 0.02, 0.04, 0.05, 0.03)
print("3. change of the term from 20 years at s = 0.03, welfare change in percent of consumption:")
for Tn, ref in ((5, -10.21), (10, -5.60), (50, 4.21), (100, 5.22)):
    res = []
    for meth, kw in (("bvp", {}), ("iter", dict(tol=1e-9))):
        r = transition(S0=0.03, S1=0.03, start=dict(d=old["d"], p0=old["p"]), method=meth, **kw, **dict(q, delta=1 / Tn))
        res.append(100 * (np.exp(r["G"] + r["old"]["W"] - old["W"]) - 1))
    nt = []
    for dt in (0.1, 0.025):
        a = transition_N(1 / Tn, 0.05, 4.0, 0.02, 0.04, 0.03, T=1200.0, dt=dt); t = a["t"]
        Uold = np.trapezoid(np.exp(-0.02 * t) * (old["W"] + 0.02 * t / 4), t) + np.exp(-0.02 * t[-1]) * ((old["W"] + 0.02 * t[-1] / 4) / 0.02 + (0.02 / 4) / 0.02 ** 2)
        nt.append(100 * (np.exp(0.02 * (a["U"] - Uold)) - 1))
    print(f"   to {Tn:3d} years: collocation {res[0]:+.3f}, iteration {res[1]:+.3f}; the iterative solver with step 0.1: {nt[0]:+.3f}, with step 0.025: {nt[1]:+.3f}; reference value: {ref:+.2f}")

from aipatent_trans import shoot, _index
worst = np.zeros(4); n4 = 0; end = 0.0; uerr = 0.0; sweep = np.zeros(3); n4b = 0; sh = np.zeros(3); n4c = 0; tmin = 1e9
for ci, (tag, qq) in enumerate(cals_all):
    for phi in (0.5, 1.0, 2.0):
        io, sN, SO, SE = setup(qq, phi)
        for kw in ({}, dict(alpha=0.2), dict(tau=0.1), dict(alpha=0.4, tau=0.05)):
            a = transition(S0=SE, S1=SO, **qq, **kw); assert a["ok"], (tag, phi, kw, a["info"])
            if ci == 0:
                b = transition(S0=SE, S1=SO, method="iter", tol=1e-9, **qq, **kw); assert b["ok"]; n4 += 1
                worst = np.maximum(worst, [abs(a["G"] - b["G"]), abs(a["h"][0] - b["h"][0]), abs(a["mu"][0] - b["mu"][0]), np.abs(np.interp(b["t"], a["t"], a["w"]) - b["w"]).max()])
            s1 = transition(S0=SE, S1=SO, method="iter", maxit=1, u_init=(a["t"], a["u"]), **qq, **kw); n4b += 1
            sweep = np.maximum(sweep, [s1["info"]["err"], np.abs(np.interp(s1["t"], a["t"], a["w"]) - s1["w"]).max(), abs(s1["G"] - a["G"])])
            end = max(end, abs(a["w"][-1] - a["new"]["W"]))
            t = np.concatenate([np.arange(0, 300.0, 0.01), np.arange(300.0, a["t"][-1], 0.25)]); y = a["dense"](t)
            mu = _index(y[0], y[1], y[2], y[3], a["P"])[1]; chi = qq["rho"] + qq["delta"] + mu - qq["n"]
            I = np.concatenate([[0], np.cumsum(0.5 * (chi[1:] + chi[:-1]) * np.diff(t))])
            for t0 in (0.0, 5.0, 25.0, 100.0):
                i0 = np.searchsorted(t, t0); f = np.exp(-(I[i0:] - I[i0]))
                v = np.trapezoid(f, t[i0:]) + f[-1] / chi[-1]
                uerr = max(uerr, abs(v / y[3][i0] - 1))
            if kw in ({}, dict(alpha=0.2)):
                z = shoot(S0=SE, S1=SO, **qq, **kw); n4c += 1; tmin = min(tmin, z["t_end"])
                ts = np.linspace(0, min(30.0, 0.6 * z["t_end"]), 61); ys = z["sol"].sol(ts); ws, _, hs = _index(ys[0], ys[1], ys[2], ys[3], z["P"])
                sh = np.maximum(sh, [abs(z["u0"] / a["u"][0] - 1), abs(hs[0] - a["h"][0]), np.abs(ws - np.interp(ts, a["t"], a["w"])).max()])
print(f"4a. baseline: collocation against the iteration run to convergence, {n4} paths: max |dG| {worst[0]:.1e} log points, |dh_0| {worst[1]:.1e}, |dmu_0| {worst[2]:.1e}, max_t |dw_t| {worst[3]:.1e}")
print(f"4b. one sweep of the iterative map from the collocation path, {n4b} paths (9 reform cells x 4 error settings): max relative change in u_t {sweep[0]:.1e}, max_t |dw_t| {sweep[1]:.1e}, |dG| {sweep[2]:.1e}")
print(f"4c. forward shooting on u_0 by bisection, {n4c} paths: max |u_0/u_0(collocation) - 1| {sh[0]:.1e}, |dh_0| {sh[1]:.1e}, max |dw_t| over the first 30 years, or 0.6 of the time the shot path lasts if shorter, {sh[2]:.1e}; the shot path stays within [u*/20, 20u*] for at least {tmin:.0f} years")
print(f"5. |w_T - W_new| at the end of the path: max {end:.1e}")
print(f"6. u_t against quadrature of discounted profits along the path, dates 0, 5, 25, 100: max relative gap {uerr:.1e}")

e7 = 0.0
for tag, qq in cals_all:
    io, sN, SO, SE = setup(qq, 1.0); o = bgp(S=SE, **qq)
    for al in (0.1, 0.3, 0.6):
        a = transition(S0=SE, S1=SO, alpha=al, **qq)
        b = transition(S0=SE, S1=SO, start=dict(d=o["d"] / (1 - al), p0=o["p"]), **qq)
        e7 = max(e7, abs(a["G"] - (b["G"] + np.log(1 - al) / qq["beta"])))
print(f"7. false denials as an initial condition, 9 cases: max |G(alpha; d0) - G(0; d0/(1-alpha)) - ln(1-alpha)/beta| = {e7:.1e}")

rng = np.random.default_rng(8); qq = cals_all[1][1]; io, sN, SO, SE = setup(qq, 1.0); a = transition(S0=SE, S1=SO, **qq)
th, dl = qq["theta"], qq["delta"]; N = 400_000; o = a["old"]
state = (rng.uniform(size=N) < o["p"]).astype(int)
lam = np.where(state == 1, (1 + SE) * rng.uniform(size=N) ** (-1 / th), 1.0)
dts = 0.02; tgrid = np.arange(0, 60.0 + dts / 2, dts); muf = np.interp(tgrid, a["t"], a["mu"]); chk = {5.0: None, 20.0: None, 60.0: None}; gaps = np.zeros(4)
for i, tt in enumerate(tgrid):
    if any(abs(tt - c) < dts / 2 for c in chk):
        j = np.searchsorted(a["t"], tt); w0 = np.interp(tt, a["t"], a["p0"]); w1 = np.interp(tt, a["t"], a["p1"])
        Lam = 1 - w0 * par(SE, th)[1] - w1 * par(SO, th)[1]; L = w0 * par(SE, th)[2] + w1 * par(SO, th)[2]
        gaps = np.maximum(gaps, [abs((state == 1).mean() - w0), abs((state == 2).mean() - w1), abs((1 / lam).mean() - Lam), abs(np.log(lam).mean() - L)])
    ph = 1 - np.exp(-muf[i] * dts); u1 = rng.uniform(size=N); hit = u1 < ph; exp_ = (~hit) & (u1 < ph + (1 - ph) * (1 - np.exp(-dl * dts))) & (state > 0)
    lam[hit] = (1 + SO) * rng.uniform(size=hit.sum()) ** (-1 / th); state[hit] = 2
    lam[exp_] = 1.0; state[exp_] = 0
print(f"8. {N:,} simulated lines along the solved mu_t (growth-matching, one step), dates 5, 20, 60: max gap in the share under old patents {gaps[0]:.1e}, under new patents {gaps[1]:.1e}, mean inverse markup {gaps[2]:.1e}, mean log markup {gaps[3]:.1e}")
