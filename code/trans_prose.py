import os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import trans_tables as tt
print("cal             phi | to origin: h before, impact, ratio | mu before, impact, ratio | c0 log pts x100, fall in percent | fixed-share rule / gap, G / gap || to size: h before, impact, ratio | idle years | G_R")
for tag, q in tt.cals_all:
    for phi in (0.5, 1.0, 2.0):
        io_, sN, SO, SE = tt.setup(q, phi)
        o, e = tt.bgp(S=SO, **q), tt.bgp(S=SE, **q)
        f = tt.G(q, SE, SO); r = tt.G(q, SO, SE)
        be, n, rho, th = q["beta"], q["n"], q["rho"], q["theta"]
        comp_d = (np.log(o["d"]) - np.log(e["d"])) / be; comp_h = np.log(1 - o["h"]) - np.log(1 - e["h"])
        comp_M = (-np.log(o["Lam"]) - o["p"] * tt.par(SO, th)[2]) - (-np.log(e["Lam"]) - e["p"] * tt.par(SE, th)[2])
        rule = (comp_h + comp_M + n / rho * comp_d) / f["gap"]
        c0 = f["w"][0] - f["old"]["W"]
        idle = float(np.sum(np.diff(r["t"])[(r["h"][:-1] <= 1e-9)]))
        print(f"{tag[:15]:15s} {phi:3.1f} | {e['h']:.4f} {f['h'][0]:.4f} {f['h'][0]/e['h']:6.3f} | {e['mu']:.4f} {f['mu'][0]:.4f} {f['mu'][0]/e['mu']:6.2f} | {100*c0:8.2f} {100*(1-np.exp(c0)):6.2f} |"
              f" {rule:.3f} {f['G']/f['gap']:.3f} || {o['h']:.4f} {r['h'][0]:.4f} {r['h'][0]/o['h']:6.3f} | {idle:6.1f} | {100*r['G']:7.2f}")
