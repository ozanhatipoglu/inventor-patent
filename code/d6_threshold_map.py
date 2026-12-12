import sys, time, warnings, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
from aipatent_ext import solve, best
warnings.filterwarnings("ignore")

ETAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 1e8]
KS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
THETAS = [8.7, 15.0, 21.0]
SMAX, STEP, FINE = 0.30, 0.002, 1e-4

def q_of(theta):
    return dict(theta=theta, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)

def ibar(theta):
    q = q_of(theta)
    sN = minimize_scalar(lambda s: -solve(s=s, eta=0.0, **q)["W"], bounds=(0, 1), method="bounded", options=dict(xatol=1e-11)).x
    return np.sqrt(1 + sN) - 1, sN

def costless(iota, eta, k, q):
    W = lambda s: solve(s=s, iota=iota, eta=eta, k=k, mode="origin", **q)["W"]
    lo = best(W, 0.0, iota, step=min(STEP, iota / 10), fine=FINE / 10)[0]
    hi = best(W, iota, max(SMAX, 2 * iota), step=STEP, fine=FINE)[0]
    return hi >= lo - 1e-12

def cell(args):
    theta, eta, k = args
    q = q_of(theta); ib, sN = ibar(theta)
    grid = ib * np.arange(0.9, 4.0001, 0.05); prev = None
    for x in grid:
        if not costless(x, eta, k, q):
            if prev is None:
                return theta, eta, k, ib, np.nan, "costly at 0.9 iota_bar"
            a, b = prev, x
            for _ in range(22):
                mid = 0.5 * (a + b)
                if costless(mid, eta, k, q): a = mid
                else: b = mid
            return theta, eta, k, ib, 0.5 * (a + b), ""
        prev = x
    return theta, eta, k, ib, np.inf, "costless up to 4 iota_bar"

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    t0 = time.time()
    jobs = [(th, e, k) for th in THETAS for k in KS for e in ETAS]
    with Pool(nproc) as pool:
        out = pool.map(cell, jobs)
    with open("d6_threshold_map.csv", "w") as f:
        f.write("theta,eta,k,iota_bar,iota_hat,ratio,note\n")
        for th, e, k, ib, ih, note in out:
            f.write(f"{th},{e:g},{k},{ib:.8f},{ih:.8f},{ih/ib:.4f},{note}\n")
    for th in THETAS:
        ib, sN = ibar(th)
        print(f"\ntheta={th:g}, beta=2/3: s_N* = {sN:.5f}, iota_bar = {ib:.5f} ({100*ib:.2f} percent). iota_hat/iota_bar:")
        print("   k \\ eta " + "".join(f"{('inf' if e > 1e7 else f'{e:g}'):>8s}" for e in ETAS))
        for k in KS:
            row = [r for r in out if r[0] == th and r[2] == k]
            print(f"  {k:7.2f}  " + "".join(f"{(r[4]/r[3]):8.3f}" for r in row))
    print(f"\n{len(jobs)} cells, {time.time()-t0:.0f}s on {nproc} processes")
