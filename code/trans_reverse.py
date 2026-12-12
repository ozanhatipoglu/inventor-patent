import sys, warnings, numpy as np
from scipy.optimize import brentq
warnings.filterwarnings("ignore")
from aipatent_trans import transition, bgp, par
from trans_tables import setup, cals_all, first_root

def GR(q, SO, SE, alpha=0.0, tau=0.0):
    st = bgp(S=SO, alpha=alpha, tau=tau, **q)
    r = transition(S0=SO, S1=SE, start=dict(d=st["d"], p0=st["p"]), **q)
    if not r["ok"]: raise RuntimeError("no convergence")
    return r["G"] + r["old"]["W"] - st["W"], r, st

for tag, q in cals_all:
    th, be = q["theta"], q["beta"]
    print(f"\n{tag}: theta={th:g}, beta={be:.3g}, n={q['n']:g}")
    for phi in (0.5, 1.0, 2.0):
        io, sN, SO, SE = setup(q, phi)
        g0, r, st = GR(q, SO, SE); gap = bgp(S=SE, **q)["W"] - st["W"]
        t = np.linspace(0, 400, 40001); y = r["dense"](t)
        from aipatent_trans import _index
        w, mu, h = _index(y[0], y[1], y[2], y[3], r["P"]); rel = w - st["W"]
        idle = t[np.argmax(h > 1e-9)] if h[0] <= 1e-9 else 0.0
        cross = t[np.argmax(rel < 0)] if rel[0] > 0 else 0.0
        a_b = 1 - np.exp(be * gap)
        a_w = first_root(lambda a: -GR(q, SO, SE, alpha=a)[0], 0.0, 0.95, npts=20)
        rr = (io / (1 + io)) / par(SO, th)[1]
        Wt = lambda tau: bgp(S=SO, tau=tau, **q)["W"] - bgp(S=SE, **q)["W"]
        w_b = brentq(Wt, 0, rr, xtol=1e-7) / rr if (rr < 1 and Wt(rr) < 0) else np.inf
        w_w = first_root(lambda tau: -GR(q, SO, SE, tau=tau)[0], 0.0, min(1.0, rr), npts=11) / rr
        print(f" phi={phi:3.1f}: long-run change {100*gap:8.2f}; welfare change G_R {100*g0:7.2f} ({g0/gap:.2f} of it) | consumption on impact {100*rel[0]:+6.2f}, falls below the old path at year {cross:5.1f}; research stops for {idle:5.1f} years (h: {st['h']:.3f} -> {h[0]:.3f} -> {r['new']['h']:.3f})"
              f" | adopting the size test pays if the origin test wrongly refuses more than: balanced paths {a_b:.3f}, welfare {a_w:.3f}; or wrongly grants (one holder) more than: balanced paths {w_b:.3f}, welfare {w_w:.3f}")
        sys.stdout.flush()
