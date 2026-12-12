import os, sys, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import brentq
import mix_tables
import mix3_random as mr
from aipatent_mix2 import solve_mix2
from aipatent_ext import best

CELLS = [(phi, m, kpos) for kpos in (False, True) for phi in (0.5, 1.0) for m in (1.0, 4.0)]

def _solver(k):
    return solve_mix2 if k == 0 else mr._solver("lowest")

def w_origin(q, io, eta, k, lo=0.0):
    f = lambda s: _solver(k)(s=s, iota=io, eta=eta, k=k, omega=0.0, **q)["W"]
    return best(f, lo, 1.5)

def a_star(q, io, eta, k, wo, target):
    be = q.get("beta", q["theta"])
    if wo <= target + 1e-12:
        return 0.0, 0.0, 0
    a0 = 1 - np.exp(-be * (wo - target))
    if k == 0:
        return a0, a0, 0
    g = lambda a: 1 - np.exp(-be * (w_origin(q, io, eta, k * (1 - a))[0] - target))
    a = a0
    for it in range(1, 41):
        a1 = g(a)
        if abs(a1 - a) < 1e-6:
            return a1, a0, it
        a = a1
    h = lambda a: w_origin(q, io, eta, k * (1 - a))[0] + np.log(1 - a) / be - target
    return brentq(h, 0.0, 0.999, xtol=1e-6), a0, -1

def one(job):
    phi, m, kpos, i, (q, io, eta, k) = job
    mr._cache.clear(); t0 = time.time()
    wo, so = w_origin(q, io, eta, k)
    we, se = w_origin(q, io, eta, k, lo=io)
    mix_tables.solve_mix = _solver(k)
    wlf, slf = mix_tables.B(q, io, eta, k, m, 1.0, arg=True)
    aE, aE0, itE = a_star(q, io, eta, k, wo, we)
    if wlf > we:
        aB, aB0, itB = a_star(q, io, eta, k, wo, wlf)
    else:
        aB, aB0, itB = aE, aE0, itE
    return dict(phi=phi, m=m, kpos=kpos, i=i, q=q, iota=io, eta=eta, k=k, WO=wo, sO=so, WE=we, sE=se, WLF=wlf, sLF=slf,
                aE=aE, aB=aB, aE0=aE0, aB0=aB0, itE=itE, itB=itB, sec=time.time() - t0)

def line(recs):
    f = lambda key: np.array([x[key] for x in recs], dtype=float)
    wo, we, wl = f("WO"), f("WE"), f("WLF")
    qs = lambda v: f"{np.median(v):.3f} [{np.quantile(v, .1):.3f}, {np.quantile(v, .9):.3f}]"
    x = recs[0]
    return (f"phi={x['phi']:4.2f} m={x['m']:g} {'k>0' if x['kpos'] else 'k=0'} N={len(recs)}: LF>E {np.mean(wl > we + 1e-10):.4f}"
            f"  LF>origin by >1e-4 {np.mean(wl > wo + 1e-4):.4f}  by >1e-9 {np.mean(wl > wo + 1e-9):.4f}  max LF-origin {np.max(wl - wo):+.4f}"
            f" | a_E median {np.median(f('aE')):.3f} | a_B {qs(f('aB'))} || conversion at k: a_E {np.median(f('aE0')):.3f}, a_B {qs(f('aB0'))}"
            f" | max |a_E - a_E0| {np.max(np.abs(f('aE') - f('aE0'))):.4f}, max |a_B - a_B0| {np.max(np.abs(f('aB') - f('aB0'))):.4f}"
            f" | fixed-point iterations max {int(max(f('itE').max(), f('itB').max()))}, brentq fallbacks {int(np.sum(f('itE') < 0) + np.sum(f('itB') < 0))}"
            f" | {f('sec').sum():.0f}s")

if __name__ == "__main__":
    out = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2; N = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    os.makedirs(out, exist_ok=True)
    jobs = [(phi, m, kpos, i, e) for (phi, m, kpos) in CELLS for i, e in enumerate(mr.economies(phi, kpos, N))]
    from multiprocessing import Pool
    res = []; t0 = time.time(); prog = open(os.path.join(out, "table4.progress"), "w")
    with Pool(nproc) as pool:
        for j, r in enumerate(pool.imap(one, jobs, chunksize=4)):
            res.append(r)
            if j % 50 == 0:
                prog.write(f"{j + 1}/{len(jobs)} {time.time() - t0:.0f}s\n"); prog.flush()
    pickle.dump(res, open(os.path.join(out, "table4.pkl"), "wb"))
    with open(os.path.join(out, "table4.out"), "w") as fh:
        for (phi, m, kpos) in CELLS:
            s = line([x for x in res if (x["phi"], x["m"], x["kpos"]) == (phi, m, kpos)])
            print(s); fh.write(s + "\n")
        fh.write(f"total {time.time() - t0:.0f}s on {nproc} processes\n")
    prog.write("done\n"); prog.close()
