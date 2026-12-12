import json

import numpy as np
from scipy.optimize import minimize_scalar

from aipatent_ext import best, solve
from fg_limit import W_fg
from p2_blocking import Bhat

CALS = {"baseline": dict(theta=4.0, n=0.02, rho=0.04, delta=0.05),
        "theta8.7": dict(theta=8.7, beta=2 / 3, n=0.01, rho=0.04, delta=0.05),
        "theta15": dict(theta=15.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05),
        "theta21": dict(theta=21.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)}
TABLE_G1 = {
    (0.5, 1): [0.052, 0.023, 0, 0, 0], (0.5, 4): [0.052, 0, 0, 0, 0],
    (1.0, 1): [0.337, 0.304, 0.249, 0.129, 0], (1.0, 4): [0.337, 0.270, 0.138, 0, 0],
    (2.0, 1): [0.658, 0.636, 0.597, 0.503, 0], (2.0, 4): [0.738, 0.712, 0.661, 0.507, 0]}

def sN_of(q):
    WN = lambda s: solve(s=s, eta=0.0, **q)["W"]
    return minimize_scalar(lambda s: -WN(s), bounds=(0, 3), method="bounded", options=dict(xatol=1e-10)).x, WN

def main():
    out = {"panel_a": {}, "panel_b": {}, "check": []}
    phis = np.linspace(0.0, 2.5, 251)
    for tag, q in CALS.items():
        th = q["theta"]; be = q.get("beta", th)
        sN, WN = sN_of(q)
        sigma = th * np.log1p(sN)
        gap = []
        for phi in phis:
            if phi == 0.0:
                gap.append(0.0); continue
            io = np.expm1(phi / th)
            WO = WN(max(io, sN)); WE = WN(max((1 + io) ** 2 - 1, sN))
            gap.append(WO - WE)
        gap = np.array(gap)
        out["panel_a"][tag] = dict(sigma=sigma, sN=sN, phi=phis.tolist(), gap=gap.tolist(),
                                   alpha=(1 - np.exp(-be * gap)).tolist())
        print(f"{tag:9s} s_N*={sN:.5f}  sigma={sigma:.4f}  threshold sigma/2={sigma/2:.4f}  "
              f"alpha* at phi=0.5,1,2: " + ", ".join(f"{1-np.exp(-be*np.interp(p, phis, gap)):.3f}" for p in (0.5, 1, 2)))
    q = CALS["theta15"]; th = q["theta"]; be = q["beta"]; sN, WN = sN_of(q)
    oms = np.linspace(0.0, 1.0, 101)
    for phi in (0.5, 1.0, 2.0):
        io = np.expm1(phi / th); lift = th / be * np.log1p(io)
        WE = lift + WN(max((1 + io) ** 2 - 1, sN))
        rec = {}
        for m in (1.0, 4.0):
            B = lambda om: best(lambda s: W_fg(s, io, om, m, **q), 0.0, io, step=io / 40, fine=io / 2000)[0]
            target = max(WE, B(1.0))
            al = [max(0.0, 1 - np.exp(-be * (B(om) - target))) for om in oms]
            rec[f"disp_m{int(m)}"] = al
            tab = [max(0.0, 1 - np.exp(-be * (B(om) - target))) for om in (0.0, 0.1, 0.25, 0.5, 1.0)]
            ref = TABLE_G1[(phi, int(m))]
            dev = max(abs(round(a, 3) - r) for a, r in zip(tab, ref))
            out["check"].append(dict(phi=phi, m=int(m), computed=[round(float(a), 3) for a in tab], table=ref, max_dev=dev))
            print(f"phi={phi} m={int(m)}: computed {[round(float(a), 3) for a in tab]}  Table G.1 {ref}  max dev {dev:.3f}")
        xi = 0.5
        target_b = max(WE, Bhat(xi, io, q))
        rec["block_xi0.5"] = [max(0.0, 1 - np.exp(-be * (Bhat(om * xi, io, q) - target_b))) for om in oms]
        out["panel_b"][str(phi)] = dict(omega=oms.tolist(), **rec)
        print(f"phi={phi} blocking xi=1/2: alpha* at omega=0, 0.5, 1: "
              + ", ".join(f"{rec['block_xi0.5'][i]:.3f}" for i in (0, 50, 100)))
    json.dump(out, open("reach_data.json", "w"), indent=1)

if __name__ == "__main__":
    main()
