import sys, math, random
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "code"))
import aipatent_ext as A
import model_b as B
rng = random.Random(77)
def draw(lo=0.03):
    th = rng.uniform(1.5, 25); n = rng.uniform(0.005, 0.03)
    return dict(th=th, be=th * rng.uniform(lo, 1.0), n=n, rho=n * (1 + math.exp(rng.uniform(math.log(1/6), math.log(12)))), de=n * math.exp(rng.uniform(math.log(1/3), math.log(40))))
def dW0(th, be, n, rho, de):
    mu0 = n * th / be; D0 = rho + de + mu0 - n; Q0 = 1 - mu0 / ((1 + th) * (mu0 + de)) + mu0 / ((1 + th) * D0); kb = th * (1 + be) / (be * (1 + th))
    return th * mu0 / (be * D0) * (1 - (1 + be) * mu0 / ((1 + th) * Q0 * D0)) + mu0 ** 2 / (mu0 + de) ** 2 * (kb / Q0 - 1)
mx = 0; mn = 1e9; neg_above = 0; N2 = 0
for _ in range(4000):
    q = draw(); e = 1e-6; fd = (B.WNb_x(e, **q) - B.WNb_x(-e, **q)) / (2 * e); f = dW0(**q)
    mx = max(mx, abs(fd - f) / abs(f)); mn = min(mn, f * q["be"])
    q2 = dict(q); q2["be"] = q["th"] * rng.uniform(1.0, 5.0); N2 += 1; neg_above += dW0(**q2) <= 0
print(f"(ii) W_N'(0) formula vs central difference, 4000 draws: max relative gap {mx:.1e}; smallest beta*W_N'(0) = {mn:.3e}; "
      f"with beta in (theta, 5 theta]: W_N'(0) <= 0 in {neg_above} of {N2}")
mx = 0
for _ in range(600):
    q = draw(); s = rng.uniform(0, 0.5); io = rng.uniform(0.01, 0.6); eta = math.exp(rng.uniform(math.log(0.02), math.log(5))); k = rng.choice([0.0, rng.uniform(0.02, 0.6)])
    a = A.solve(theta=q["th"], beta=q["be"], n=q["n"], rho=q["rho"], delta=q["de"], s=s, iota=io, eta=eta, k=k, m=4.0, mode="origin")["W"]
    mx = max(mx, abs(a - B.solve(s, io, q["th"], q["n"], q["rho"], q["de"], eta, k, be=q["be"])))
print(f"     author's solver vs mine with beta, general economy, 600 draws: max gap {mx:.1e}")
mx3 = 0; mx5 = 0
for _ in range(1500):
    q = draw(); s = rng.uniform(0, 0.6); io = rng.uniform(0.005, 0.8)
    w = B.solve(s, io, q["th"], q["n"], q["rho"], q["de"], B.INF, 0.0, be=q["be"])
    mx3 = max(mx3, abs(w - q["th"] / q["be"] * math.log1p(io) - B.WNb_x(math.log1p(s) + math.log1p(io), **q)))
    eta = math.exp(rng.uniform(-4, 2)); k = rng.uniform(0.02, 0.8); al = rng.uniform(0, 0.95)
    lhs = B.solve(s, io, q["th"], q["n"], q["rho"], q["de"], eta, k, alpha=al, be=q["be"])
    rhs = B.solve(s, io, q["th"], q["n"], q["rho"], q["de"], eta, (1 - al) * k, be=q["be"]) + math.log(1 - al) / q["be"]
    mx5 = max(mx5, abs(lhs - rhs))
print(f"(iii) limit map with beta at eta=inf, 1500 draws: max gap {mx3:.1e};  (v) false-denial identity: max gap {mx5:.1e}")
xs = np.concatenate([[0.0], np.exp(np.linspace(math.log(1e-9), math.log(50), 3000))])
cnt = {}; worst = None; N = 6000
for i in range(N):
    q = draw(lo=0.01 if i % 2 else 0.03)
    v = np.array([B.WNb_x(x, **q) for x in xs]); dv = np.diff(v); sc = 1e-12 * (1 + np.abs(v[:-1]))
    sg = np.sign(np.where(np.abs(dv) < sc, 0, dv)); sg = sg[sg != 0]; ch = int(np.sum(sg[1:] != sg[:-1])); key = (ch, int(sg[0]))
    cnt[key] = cnt.get(key, 0) + 1
    if key != (1, 1) and worst is None: worst = (key, q, float(xs[int(np.argmax(v))]))
print(f"single peak of W_N for beta<theta, {N} draws, beta/theta in [0.01,1], x up to 50: (turning points, first sign) counts = {cnt}")
if worst: print("   first exception:", worst)
