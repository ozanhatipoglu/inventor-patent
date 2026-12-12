import sys, warnings, numpy as np
from aipatent_trans import bgp, par
from trans_tables import setup, G, first_root, FAILS
warnings.filterwarnings("ignore")

cals = [("Split beta=8/3", dict(theta=15.0, beta=8 / 3, n=0.04, rho=0.05, delta=0.05)),
        ("Split beta=8/3, small steps", dict(theta=21.0, beta=8 / 3, n=0.04, rho=0.05, delta=0.05))]
for tag, q in cals:
    th, be, n, rho = q["theta"], q["beta"], q["n"], q["rho"]
    print(f"\n{tag}: theta={th:g}, beta={be:.4f}, n={n:g}, rho={rho:g}")
    for phi in (0.5, 1.0, 2.0):
        io, sN, SO, SE = setup(q, phi)
        o, e = bgp(S=SO, **q), bgp(S=SE, **q)
        r = G(q, SE, SO); t, w = r["t"], r["w"]; gap = r["gap"]
        comp = dict(d=(np.log(o["d"]) - np.log(e["d"])) / be, h=np.log(1 - o["h"]) - np.log(1 - e["h"]),
                    M=(-np.log(o["Lam"]) - o["p"] * par(SO, th)[2]) - (-np.log(e["Lam"]) - e["p"] * par(SE, th)[2]))
        at = lambda yr: float(np.interp(yr, t, w - r["old"]["W"]))
        half = next((t[i] for i in range(len(t)) if (w[i] - r["old"]["W"]) >= 0.5 * gap), np.nan)
        rev = G(q, SO, SE)
        a_bgp = 1 - np.exp(-be * gap)
        a_w = first_root(lambda a: G(q, SE, SO, alpha=a)["G"], 0.0, 0.9, npts=19) if r["G"] > 0 else 0.0
        print(f" phi={phi:3.1f}: long-run gap {100*gap:7.2f} = level {100*comp['d']:6.2f} + research {100*comp['h']:5.2f} + markups {100*comp['M']:5.2f}"
              f" | G {100*r['G']:6.2f} ({r['G']/gap:.2f} of the gap) | h {e['h']:.3f} -> {r['h'][0]:.3f} -> {o['h']:.3f} | impact {100*at(0):+6.2f}"
              f" | half the gap closed at year {half:5.1f} | reverse G_R {100*rev['G']:7.2f} | alpha*: balanced {a_bgp:.3f}, welfare {a_w:.3f} | collocation nodes {r['info'].get('nodes')}, status {r['info'].get('status')}")
        sys.stdout.flush()
print("solves that did not converge:", len(FAILS))
