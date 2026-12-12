import sys, numpy as np
from scipy.optimize import brentq
from aipatent_mix import solve_mix
from aipatent_ext import best
from fg_limit import W_fg

OMS = np.array([0, .025, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, 1.0])

def B(q, io, eta, k, m, om, alpha=0.0, arg=False):
    if np.isinf(eta):
        v, s = best(lambda s: W_fg(s, io, om, m, **q), 0.0, io, step=io / 40, fine=io / 2000)
        v += np.log(1 - alpha) / q.get("beta", q["theta"])
    else:
        v, s = best(lambda s: solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=om, alpha=alpha, **q)["W"], 0.0, io, step=io / 40, fine=io / 2000)
    return (v, s) if arg else v

def W_all(q, io, eta, k):
    if np.isinf(eta):
        f = lambda s: (W_fg(s, io, 0.0, 1.0, **q) if s <= io else
                       q["theta"] / q.get("beta", q["theta"]) * np.log1p(io) + solve_mix(s=(1 + s) * (1 + io) - 1, eta=1e-300, iota=io, k=0.0, omega=0.0, **q)["W"])
    else:
        f = lambda s: solve_mix(s=s, iota=io, eta=eta, k=k, omega=0.0, **q)["W"]
    return best(f, 0.0, 1.5)[0], best(f, io + 1e-9, 1.5)[0]

def frontier(q, io, eta, k, m, oms=OMS):
    be = q.get("beta", q["theta"])
    WO, WE = W_all(q, io, eta, k)
    Bv = np.array([B(q, io, eta, k, m, om) for om in oms]); target = max(WE, Bv[-1])
    gap = Bv - target
    if gap[0] <= 1e-12: om_star = "-"
    elif np.all(gap[:-1] > 1e-12) and Bv[-1] >= WE - 1e-12: om_star = "any"
    else:
        j = int(np.argmax(gap <= 0)); om_star = f"{brentq(lambda om: B(q, io, eta, k, m, om) - target, oms[j - 1], oms[j], xtol=1e-5):.3f}"
    def a_star(om):
        b0 = B(q, io, eta, k, m, om)
        if b0 <= target: return 0.0
        if np.isinf(eta) or k == 0: return 1 - np.exp(-be * (b0 - target))
        return brentq(lambda a: B(q, io, eta, k * (1 - a), m, om) + np.log(1 - a) / be - target, 0.0, 0.999, xtol=1e-6)
    return dict(WO=WO, WE=WE, WLF=Bv[-1], B=Bv, target=target, om_star=om_star, a_star=a_star, up=100 * (Bv.max() - Bv[0]),
                nonmono=bool(np.any(np.diff(Bv) > 1e-9)))

def used(q, io, eta, k, m, om):
    if np.isinf(eta): return np.nan
    _, s = B(q, io, eta, k, m, om, arg=True)
    return solve_mix(s=s, iota=io, eta=eta, k=k, m=m, omega=om, **q)["used"]

if __name__ == "__main__":
    cals = [("Baseline", dict(theta=4.0, n=0.02, rho=0.04, delta=0.05)),
            ("Growth-matching", dict(theta=15.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)),
            ("Growth-matching, small steps", dict(theta=21.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05))]
    cells = [(np.inf, 0.0), (1.0, 0.0), (0.2, 0.0), (0.05, 0.0), (1.0, 0.2), (0.2, 0.2), (0.05, 0.2), (0.2, 0.5)]
    for tag, q in cals:
        th = q["theta"]; be = q.get("beta", th)
        print(f"\n{tag}: theta={th:g}, beta={be:.3g}, n={q['n']:g}, growth {100*q['n']/be:.1f}%")
        print("  phi  m   eta    k | 100(W_O-W_E) 100(W_O-W_LF) | omega* | alpha* at om=0   0.1    0.25   0.5 |  used(0) used(1) |  up   ")
        for phi in (0.5, 1.0, 2.0):
            io = np.expm1(phi / th)
            for m in (1.0, 4.0):
                for eta, k in cells:
                    r = frontier(q, io, eta, k, m)
                    al = [r["a_star"](om) for om in (0.0, 0.1, 0.25, 0.5)]
                    print(f"  {phi:3.1f}  {m:g}  {eta:5.2f}  {k:3.1f} |   {100*(r['WO']-r['WE']):7.3f}     {100*(r['WO']-r['WLF']):8.3f}   | {r['om_star']:>6s} |          " + "  ".join(f"{a:.3f}" for a in al)
                          + f" |  {used(q, io, eta, k, m, 0.0):5.2f}   {used(q, io, eta, k, m, 1.0):5.2f}  | {r['up']:6.3f}{' *' if r['nonmono'] else ''}")
                    sys.stdout.flush()
