import sys, math, random
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "code"))
import aipatent_ext as A
from aipatent_model import pioneer_value_D, pareto
import model_b as B
rng = random.Random(5)

print("== T4. Break-even rate with beta: 1 - alpha* = exp(-phi) * pib2/pib1 * Delta1/Delta2 * exp(-R2), for iota >= s_N* ==")
def pieces(x, th, be, n, rho, de):
    pib = 1 - th / (1 + th) * math.exp(-x); ell = x + 1 / th; mu = n / (be * ell); D = rho + de + mu - n; p = mu / (mu + de)
    return pib, D, 1 - p * pib + mu * pib / D, p * ell
rows = []
for _ in range(6000):
    th = rng.uniform(1.5, 25); n = rng.uniform(0.005, 0.03); q = dict(th=th, be=th * rng.uniform(0.03, 1.0), n=n, rho=n * (1 + math.exp(rng.uniform(math.log(1/6), math.log(12)))), de=n * math.exp(rng.uniform(math.log(1/3), math.log(40))))
    xN = B.maximise(lambda s: B.WNb_x(math.log1p(s), **q), 0.0, hi_x=4.0, ngrid=300, refine=5)[0]; xN = math.log1p(xN)
    phi = math.exp(rng.uniform(math.log(0.1), math.log(3))); x1 = phi / th
    if x1 < xN: continue
    a_true = 1 - math.exp(-q["be"] * (B.WNb_x(x1, **q) - B.WNb_x(2 * x1, **q)))
    p1, D1, Q1, l1 = pieces(x1, **q); p2, D2, Q2, l2 = pieces(2 * x1, **q)
    two = 1 - math.exp(-phi) * p2 / p1; three = 1 - math.exp(-phi) * p2 / p1 * D1 / D2
    rows.append((q["be"] / th, a_true - two, a_true - three))
R = np.array(rows); print(f"   draws with iota >= s_N*: {len(R)} of 6000")
for lo, hi in [(0.03, 0.2), (0.2, 0.6), (0.6, 1.0)]:
    s = (R[:, 0] >= lo) & (R[:, 0] < hi)
    print(f"   beta/theta in [{lo},{hi}): n={s.sum():4d}  two-factor error: mean abs {np.abs(R[s,1]).mean():.3f}, range [{R[s,1].min():+.3f},{R[s,1].max():+.3f}]   "
          f"three-factor error: mean abs {np.abs(R[s,2]).mean():.3f}, range [{R[s,2].min():+.3f},{R[s,2].max():+.3f}]")
print("   the calibrations, follow-on = 1 mean step (iota >= s_N* in each):  theta beta | true  two-factor  three-factor")
for th, be, n in ((4.0, 4.0, .02), (8.7, 2/3, .01), (15.0, 2/3, .01), (21.0, 2/3, .01), (15.0, 1.5, .01)):
    q = dict(th=th, be=be, n=n, rho=0.04, de=0.05); x1 = 1.0 / th
    a_true = 1 - math.exp(-be * (B.WNb_x(x1, **q) - B.WNb_x(2 * x1, **q))); p1, D1, Q1, l1 = pieces(x1, **q); p2, D2, Q2, l2 = pieces(2 * x1, **q)
    print(f"      {th:5.1f} {be:4.2f} | {a_true:.3f}   {1-math.exp(-1.0)*p2/p1:.3f}      {1-math.exp(-1.0)*p2/p1*D1/D2:.3f}")

print("\n== T5. Theorem 2 (near the limit): cost of the exclusion branch on a fine grid around iota_bar ==")
def scan(P, eta, k, label):
    sN = B.maximise(lambda s: B.WN_x(math.log1p(s), **P), 0.0, hi_x=3.0, ngrid=400, refine=6)[0]; ib = math.sqrt(1 + sN) - 1
    def best(io, lo):
        xs = np.linspace(math.log1p(lo), math.log1p(max(4 * sN, 2 * io)), 1201); v = [B.solve(math.expm1(x), io, eta=eta, k=k, **P) for x in xs]; j = int(np.argmax(v))
        a, b = xs[max(j - 1, 0)], xs[min(j + 1, 1200)]; bv, bx = v[j], xs[j]
        for _ in range(4):
            g = np.linspace(a, b, 31); w = [B.solve(math.expm1(x), io, eta=eta, k=k, **P) for x in g]; i = int(np.argmax(w))
            if w[i] > bv: bv, bx = w[i], g[i]
            a, b = g[max(i - 1, 0)], g[min(i + 1, 30)]
        return bv, math.expm1(bx)
    ios = np.concatenate([np.linspace(0.05, 0.9, 8) * ib, np.linspace(0.92, 1.6, 35) * ib, np.linspace(1.7, 8, 12) * ib])
    flags = []; ss = []
    for io in ios:
        wo, so = best(io, 0.0); we, _ = best(io, io); flags.append(max(wo, we) - we < 1e-11); ss.append(so)
    flags = np.array(flags); nfree = int(flags.sum()); interval = bool(np.all(flags[:nfree])) and not flags[nfree:].any()
    mono = bool(np.all(np.diff(ss) <= 1e-7))
    print(f"   {label} eta={eta:g} k={k:g}: iota_bar={ib:.5f}; costless set is an initial interval: {interval}; best step nonincreasing: {mono}; "
          f"threshold between {ios[nfree-1]/ib:.3f} and {ios[min(nfree, len(ios)-1)]/ib:.3f} iota_bar")
Bs = dict(th=4.0, n=0.02, rho=0.04, de=0.05); Hi = dict(th=9.666, n=0.0285, rho=0.0380, de=0.0355)
for eta, k in [(20, 0.0), (20, 0.01), (200, 0.002), (2000, 0.0005), (20, 0.05)]: scan(Bs, eta, k, "baseline          ")
for eta, k in [(200, 0.002), (2000, 0.0005), (20, 0.02)]: scan(Hi, eta, k, "theta=9.67 economy")

print("\n== T6. Laissez-faire with several holders and costly validation: is the free-entry root unique? ==")
rng2 = np.random.default_rng(200); multi = 0; tot = 0; ex = None
for i in range(400):
    th = rng2.uniform(1.5, 10); n = rng2.uniform(0.005, 0.03); de = n * np.exp(rng2.uniform(np.log(1/3), np.log(40))); rho = n * (1 + np.exp(rng2.uniform(np.log(1/6), np.log(12))))
    eta = n * np.exp(rng2.uniform(np.log(0.67), np.log(400))); k = rng2.uniform(0.02, 0.6); phi = rng2.choice([0.25, 0.5, 1.0]); io = np.expm1(phi / th); s = rng2.uniform(0, io)
    c, pibar, ell = pareto(s, th); li = np.log1p(io); Aq, Bq = th * ell, th * li; q1 = Aq * eta + Bq * eta - n; mu = 2 * n * eta / (q1 + np.sqrt(q1**2 + 4 * Aq * n * eta)); D = rho + de + mu - n
    lo = c * pibar / (D + eta); hi = c * (pibar + eta / ((1 + io) * D)) / (D + eta)
    Xs = np.exp(np.linspace(np.log(lo * 0.5), np.log(hi * 1.001), 600))
    f = np.array([X - c * pioneer_value_D(mu, k * X, th, n, rho, s, de, io, eta, 4.0)[0] for X in Xs])
    nroots = int(np.sum(np.sign(f[1:]) != np.sign(f[:-1]))); tot += 1
    if nroots > 1:
        multi += 1
        if ex is None: ex = (dict(theta=round(th, 3), n=round(n, 4), rho=round(rho, 4), delta=round(de, 4), eta=round(eta, 4), k=round(k, 3), iota=round(io, 4), s=round(s, 4)), nroots,
                             [round(float(Xs[j]), 6) for j in np.where(np.sign(f[1:]) != np.sign(f[:-1]))[0]])
print(f"   m=4, k>0, 400 economies drawn as in the general-economy cells: more than one root of X = c_s*v(X) in {multi}")
if ex: print("   example:", ex)
