import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_tables
import mix3_random as mr
from aipatent_mix import solve_mix

CALS = [("Baseline", dict(theta=4.0, n=0.02, rho=0.04, delta=0.05)),
        ("Growth-matching", dict(theta=15.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)),
        ("Growth-matching, small steps", dict(theta=21.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05))]
CELLS = [(np.inf, 0.0), (1.0, 0.0), (0.2, 0.0), (0.05, 0.0), (1.0, 0.2), (0.2, 0.2), (0.05, 0.2), (0.2, 0.5)]

def cell(q, io, eta, k, m):
    mr._cache.clear()
    mix_tables.solve_mix = solve_mix if k == 0 else mr._solver("lowest")
    r = mix_tables.frontier(q, io, eta, k, m)
    al = [r["a_star"](om) for om in (0.0, 0.1, 0.25, 0.5)]
    return r, al, mix_tables.used(q, io, eta, k, m, 0.0), mix_tables.used(q, io, eta, k, m, 1.0)

if __name__ == "__main__":
    full = len(sys.argv) > 1 and sys.argv[1] == "all"
    keep = {}
    for tag, q in (CALS if full else CALS[1:2]):
        th = q["theta"]; be = q.get("beta", th)
        print(f"\n{tag}: theta={th:g}, beta={be:.3g}, n={q['n']:g}, growth {100*q['n']/be:.1f}%")
        print("  phi  m   eta    k | 100(W_O-W_E) 100(W_O-W_LF) | omega* | alpha* at om=0   0.1    0.25   0.5 |  used(0) used(1) |  up   ")
        for phi in ((0.5, 1.0, 2.0) if full else (1.0,)):
            io = np.expm1(phi / th)
            for m in (1.0, 4.0):
                for eta, k in CELLS:
                    r, al, u0, u1 = cell(q, io, eta, k, m)
                    print(f"  {phi:3.1f}  {m:g}  {eta:5.2f}  {k:3.1f} |   {100*(r['WO']-r['WE']):7.3f}     {100*(r['WO']-r['WLF']):8.3f}   | {r['om_star']:>6s} |          " + "  ".join(f"{a:.3f}" for a in al)
                          + f" |  {u0:5.2f}   {u1:5.2f}  | {r['up']:6.3f}{' *' if r['nonmono'] else ''}")
                    sys.stdout.flush()
                    if th == 15.0 and phi == 1.0:
                        keep[(eta, k, m)] = (r["om_star"], al[0], al[2], u0)
    print("\nLaTeX rows of Table 5 (theta = 15, reach of one step):")
    for eta, k in CELLS:
        o1, a10, a125, u = keep[(eta, k, 1.0)]; o4, a40, a425, _ = keep[(eta, k, 4.0)]
        used = 1.0 if np.isinf(eta) else u
        lab = "$\\infty$" if np.isinf(eta) else f"{eta:g}"
        print(f"{lab} & {k:g} & {used:.2f} & {o1} & {a10:.3f} & {a125:.3f} & {o4} & {a40:.3f} & {a425:.3f}" + "\\\\")
