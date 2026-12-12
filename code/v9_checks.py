import warnings, numpy as np
from scipy.optimize import minimize_scalar
from aipatent_ext import solve
from aipatent_trans import transition, bgp, _index
from trans_tables import setup
import d6_threshold_map as D6
warnings.filterwarnings("ignore")

rows = [(4.0, 4.0, 0.02, 0.04), (4.0, 2 / 3, 0.01, 0.04), (8.7, 2 / 3, 0.01, 0.04), (15.0, 2 / 3, 0.01, 0.04),
        (21.0, 2 / 3, 0.01, 0.04), (8.7, 8 / 3, 0.04, 0.05), (15.0, 8 / 3, 0.04, 0.05), (21.0, 8 / 3, 0.04, 0.05)]
err = np.zeros(4)
for th, be, n, rho in rows:
    q = dict(theta=th, beta=be, n=n, rho=rho, delta=0.05)
    s = minimize_scalar(lambda x: -solve(s=x, eta=0.0, **q)["W"], bounds=(0, 3), method="bounded", options=dict(xatol=1e-11)).x
    o = solve(s=s, eta=0.0, **q)
    ell = np.log1p(s) + 1 / th; mu = n / (be * ell); p = mu / (mu + 0.05); pib = 1 - th / ((1 + th) * (1 + s))
    D = rho + 0.05 + mu - n; h = (mu * pib / D) / (1 - p * pib + mu * pib / D)
    err = np.maximum(err, [abs((1 - (1 + s) ** -th) - (1 - (1 + s) ** -th)), abs((1 - o["Lam"]) - p * pib),
                           abs(1 / (o["mu"] + 0.05) - 1 / (mu + 0.05)), abs(o["h"] - h)])
print(f"(a) Table 3, 8 rows, solver against closed forms: max |d profit share| {err[1]:.1e}, |d life| {err[2]:.1e} years, |d h| {err[3]:.1e}")

for th in (15.0, 21.0):
    q = dict(theta=th, beta=8 / 3, n=0.04, rho=0.05, delta=0.05)
    io, sN, SO, SE = setup(q, 1.0)
    a = transition(S0=SE, S1=SO, **q); assert a["ok"]
    end = abs(a["w"][-1] - a["new"]["W"])
    t = np.concatenate([np.arange(0, 300.0, 0.01), np.arange(300.0, a["t"][-1], 0.25)]); y = a["dense"](t)
    mu = _index(y[0], y[1], y[2], y[3], a["P"])[1]; chi = q["rho"] + q["delta"] + mu - q["n"]
    I = np.concatenate([[0], np.cumsum(0.5 * (chi[1:] + chi[:-1]) * np.diff(t))]); uerr = 0.0
    for t0 in (0.0, 5.0, 25.0, 100.0):
        i0 = np.searchsorted(t, t0); f = np.exp(-(I[i0:] - I[i0]))
        uerr = max(uerr, abs((np.trapezoid(f, t[i0:]) + f[-1] / chi[-1]) / y[3][i0] - 1))
    o = bgp(S=SE, **q); e7 = 0.0
    for al in (0.1, 0.3, 0.6):
        A = transition(S0=SE, S1=SO, alpha=al, **q)
        B = transition(S0=SE, S1=SO, start=dict(d=o["d"] / (1 - al), p0=o["p"]), **q)
        e7 = max(e7, abs(A["G"] - (B["G"] + np.log(1 - al) / q["beta"])))
    print(f"(b) beta=8/3, theta={th:g}: |w_T - W_new| {end:.1e}; u_t against quadrature, max relative gap {uerr:.1e}; Lemma 5 identity, 3 rates: {e7:.1e}")

D6.q_of = lambda theta: dict(theta=4.0, beta=4.0, n=0.02, rho=0.04, delta=0.05)
for eta, ref in ((0.2, 0.0189), (2.0, 0.0162), (20.0, 0.0159)):
    th, e, k, ib, ih, note = D6.cell((4.0, eta, 0.0))
    print(f"(c) baseline, eta={eta:g}, k=0: threshold {100*ih:.3f} percent (Section 5.1: {100*ref:.2f}); closed form {100*ib:.3f} {note}")
