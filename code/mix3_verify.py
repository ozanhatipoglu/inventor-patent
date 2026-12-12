import os, sys, time
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), sys.argv[1]]
import independent_model as am
from aipatent_model import pareto, pioneer_value_C
from aipatent_mix2 import _D_rules, solve_mix2
import aipatent_mix3 as m3
from aipatent_mix3 import solve_mix3, _vbar_vec

rng = np.random.default_rng(2026_12_04)
e = 0.0; nk = 0
for _ in range(4000):
    th = rng.uniform(1.5, 21); n = rng.uniform(0.005, 0.03); io = rng.uniform(0.01, 0.6); s = rng.uniform(0, io)
    rho = n + rng.uniform(0.005, 0.06); dl = rng.uniform(0.0005, 0.2); mu = rng.uniform(1e-4, 0.3)
    eta = n * np.exp(rng.uniform(np.log(0.3), np.log(1000))); m = float(rng.choice([1, 2, 4, 8, 30])); om = rng.uniform()
    Dl = rho + dl + mu - n; gam = io / (1 + io)
    kap = np.concatenate(([0.0], gam / Dl * rng.uniform(0, 1.6, 7)))
    a7 = (th, n, rho, s, dl, io, eta); pib = pareto(s, th)[1]
    v = _vbar_vec(mu, kap, *a7, m, om)
    for j, kp in enumerate(kap):
        sc = (1 - om) * pioneer_value_C(mu, kp, *a7, 1.0)[0] + om * (pib + eta * _D_rules(mu, kp, *a7, m, True)[2]) / (Dl + eta)
        e = max(e, abs(v[j] - sc) / max(abs(sc), 1e-300)); nk += 1
print(f"1. vectorised vbar against the scalar one, {nk} (mu, kappa) points, m in (1,2,4,8,30): max relative gap {e:.1e}")

def draw(r):
    th = r.uniform(1.5, 10); n = r.uniform(0.005, 0.03)
    q = dict(theta=th, n=n, delta=n * np.exp(r.uniform(np.log(1 / 3), np.log(40))), rho=n * (1 + np.exp(r.uniform(np.log(1 / 6), np.log(12)))))
    eta = n * np.exp(r.uniform(np.log(0.67), np.log(400))); k = r.uniform(0.02, 0.6); io = np.expm1(r.choice([0.5, 1.0]) / th)
    m = float(r.choice([1.0, 2.0, 4.0])); s = r.choice([0.0, r.uniform(0, io)]); om = r.uniform(0.05, 1.0)
    return q, io, eta, k, m, s, om

r5 = np.random.default_rng(77); M = 6000; t0 = time.time()
res = dict(lowest=[], highest=[]); cnt = dict(valid=0, multi=0, fb=0, fbfix=0, n=0)
gfe = ggr = gW = 0.0; notlow = nothigh = 0; nchk = 0; dLo = []; dHi = []; dLH = []
for _ in range(M):
    q, io, eta, k, m, s, om = draw(r5)
    kw = dict(s=s, iota=io, eta=eta, k=k, m=m, omega=om, **q)
    rl = solve_mix2(**kw); lo = solve_mix3(select="lowest", **kw); hi = solve_mix3(select="highest", **kw)
    cnt["n"] += 1; cnt["fb"] += rl["regime"] == "N"; cnt["fbfix"] += rl["regime"] == "N" and lo["regime"] == "mix"
    p = dict(q, beta=q["theta"], s=s, iota=io, eta=eta, k=k, m=m, allow_shelve=True)
    for tag, r in (("lowest", lo), ("highest", hi)):
        if r["regime"] != "mix": continue
        a = am.assemble(r["mu"], r["X"], om, p); nchk += 1
        gfe = max(gfe, abs(a["fe"]) / r["X"]); ggr = max(ggr, abs(a["gr"])); gW = max(gW, abs(a["W"] - r["W"]))
        assert a["g"] >= -1e-12
        roots = am.X_roots(r["mu"], om, p, ngrid=400)
        if tag == "lowest": notlow += abs(r["X"] - min(roots)) > 1e-7 * r["X"]
        else: nothigh += abs(r["X"] - max(roots)) > 1e-7 * r["X"]
        if tag == "lowest": cnt["valid"] += 1; cnt["multi"] += len(roots) > 1
    dLo.append(lo["W"] - rl["W"]); dHi.append(hi["W"] - rl["W"]); dLH.append(hi["W"] - lo["W"])
dLo, dHi, dLH = map(np.array, (dLo, dHi, dLH))
print(f"2. {M} random economies (theta 1.5-10, k 0.02-0.6, m in 1,2,4, omega 0.05-1), {time.time()-t0:.0f}s:")
print(f"   paths checked in the independent model: {nchk}; max |free entry|/X {gfe:.1e}, max |growth residual| {ggr:.1e}, max |W - independent W| {gW:.1e}")
print(f"   'lowest' not on the independent model's lowest validating root at its mu: {notlow}; 'highest' not on the highest: {nothigh}")
print(f"   validating paths {cnt['valid']}; of these with more than one validating root at the solved mu: {cnt['multi']}")
print(f"3. earlier solver on the path without follow-ons: {cnt['fb']}; of these a validating path exists (now returned): {cnt['fbfix']}")
print(f"4. W(lowest) - W(earlier): nonzero (>1e-9) in {np.sum(np.abs(dLo) > 1e-9)} of {M}, min {dLo.min():.4f}, max {dLo.max():.4f}")
print(f"   W(highest) - W(earlier): nonzero in {np.sum(np.abs(dHi) > 1e-9)}, min {dHi.min():.4f}, max {dHi.max():.4f}")
print(f"   W(highest) - W(lowest): nonzero in {np.sum(np.abs(dLH) > 1e-9)}, min {dLH.min():.4f}, max {dLH.max():.4f}")
print(f"   solver counters: {m3.STATS}")
