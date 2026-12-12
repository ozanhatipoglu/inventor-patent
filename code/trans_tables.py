import sys, warnings, numpy as np
from scipy.optimize import brentq, minimize_scalar
from aipatent_trans import transition, bgp, par
warnings.filterwarnings("ignore")

def setup(q, phi):
    th = q["theta"]; io = np.expm1(phi / th)
    sN = minimize_scalar(lambda S: -bgp(S=S, **q)["W"], bounds=(0, 3), method="bounded", options=dict(xatol=1e-10)).x
    return io, sN, max(io, sN), max((1 + io) ** 2 - 1, sN)

FAILS = []
def G(q, S0, S1, **kw):
    r = transition(S0=S0, S1=S1, **q, **kw)
    if not r["ok"]: r = transition(S0=S0, S1=S1, method="iter", tol=1e-8, **q, **kw)
    if not r["ok"]: r = transition(S0=S0, S1=S1, method="iter", tol=1e-8, damp=0.05, maxit=20000, **q, **kw)
    if not r["ok"]: FAILS.append((S0, S1, kw)); raise RuntimeError("no convergence")
    return r

def first_root(f, lo, hi, npts=10, xtol=1e-5):
    xs = np.linspace(lo, hi, npts); prev = None
    for x in xs:
        try: v = f(x)
        except RuntimeError: return np.nan
        if v <= 0: return x if prev is None else brentq(f, prev, x, xtol=xtol)
        prev = x
    return np.inf

cals_all = [("Baseline", dict(theta=4.0, beta=4.0, n=0.02, rho=0.04, delta=0.05)),
        ("Growth-matching", dict(theta=15.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)),
        ("Growth-matching, small steps", dict(theta=21.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05))]
if __name__ == "__main__":
    cals = [cals_all[int(sys.argv[1])]] if len(sys.argv) > 1 else cals_all
    for tag, q in cals:
        th, be, n, rho = q["theta"], q["beta"], q["n"], q["rho"]
        print(f"\n{tag}: theta={th:g}, beta={be:.3g}, n={n:g}, rho={rho:g}, n/rho={n/rho:.2f}")
        for phi in (0.5, 1.0, 2.0):
            io, sN, SO, SE = setup(q, phi)
            o, e = bgp(S=SO, **q), bgp(S=SE, **q)
            r = G(q, SE, SO); t, w = r["t"], r["w"]; gap = r["gap"]
            comp = dict(d=(np.log(o["d"]) - np.log(e["d"])) / be, h=np.log(1 - o["h"]) - np.log(1 - e["h"]), M=(-np.log(o["Lam"]) - o["p"] * par(SO, th)[2]) - (-np.log(e["Lam"]) - e["p"] * par(SE, th)[2]))
            at = lambda yr: float(np.interp(yr, t, w - r["old"]["W"]))
            cross = next((t[i] for i in range(len(t)) if (w[i] - r["old"]["W"]) > 0), np.nan)
            rule = comp["h"] + comp["M"] + n / rho * comp["d"]
            best = minimize_scalar(lambda S: -G(q, SE, S)["G"], bounds=(io, max(SE, io + 1e-6)), method="bounded", options=dict(xatol=1e-5))
            rev = G(q, SO, SE)
            a_bgp = 1 - np.exp(-be * gap)
            a_w = first_root(lambda a: G(q, SE, SO, alpha=a)["G"], 0.0, 0.9, npts=19) if r["G"] > 0 else 0.0
            def Gbest(a): return -minimize_scalar(lambda S: -G(q, SE, S, alpha=a)["G"], bounds=(io, max(SE, io + 1e-6)), method="bounded", options=dict(xatol=1e-3)).fun
            a_w2 = first_root(Gbest, 0.0, 0.9, npts=10, xtol=1e-3)
            rr = (io / (1 + io)) / par(SO, th)[1]
            Wt = lambda tau: bgp(S=SO, tau=tau, **q)["W"] - e["W"]
            w_bgp = brentq(Wt, 0, rr, xtol=1e-7) / rr if (rr < 1 and Wt(rr) < 0) else np.inf
            Gt = lambda tau: G(q, SE, SO, tau=tau)["G"]
            w_w = first_root(Gt, 0.0, min(1.0, rr), npts=11) / rr
            print(f" phi={phi:3.1f}: iota={io:.4f} s_N*={sN:.4f} S_O={SO:.4f} S_E={SE:.4f} | long-run gap {100*gap:7.2f} = level {100*comp['d']:7.2f} + research share {100*comp['h']:6.2f} + markup dispersion {100*comp['M']:6.2f}"
                  f" | welfare gain G {100*r['G']:6.2f} ({r['G']/gap:.2f} of the gap; rule h+M+(n/rho)d {100*rule:6.2f})")
            print(f"          path of consumption against the old path: impact {100*at(0):+6.2f}, crosses zero at year {cross:5.1f}, at 10y {100*at(10):+6.2f}, 25y {100*at(25):+6.2f}, 50y {100*at(50):+6.2f}, 100y {100*at(100):+6.2f}; h: {e['h']:.3f} -> impact {r['h'][0]:.3f} -> {o['h']:.3f}; mu: {e['mu']:.3f} -> impact {r['mu'][0]:.3f} -> {o['mu']:.3f}")
            print(f"          welfare-best origin step S={best.x:.4f} (G {100*-best.fun:6.2f}); reverse reform (origin path -> size test): G {100*rev['G']:7.2f} against long-run {100*rev['gap']:7.2f}")
            print(f"          break-even false-denial rate: balanced paths {a_bgp:.3f}; welfare, step S_O {a_w:.3f}; welfare, step re-chosen {a_w2:.3f}"
                  f" | break-even false-grant rate, one holder, step S_O: balanced paths {w_bgp:.3f}; welfare {w_w:.3f}")
            sys.stdout.flush()
    print("solves that did not converge:", len(FAILS))
