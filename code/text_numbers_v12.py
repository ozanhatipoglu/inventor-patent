import numpy as np
from scipy.optimize import minimize_scalar, brentq

DELTA = 0.05
CAL = [("baseline", 4.0, 4.0, 0.02, 0.04), ("theta=4, beta=2/3", 4.0, 2 / 3, 0.01, 0.04),
       ("theta=8.7, beta=2/3", 8.7, 2 / 3, 0.01, 0.04), ("theta=15, beta=2/3", 15.0, 2 / 3, 0.01, 0.04),
       ("theta=21, beta=2/3", 21.0, 2 / 3, 0.01, 0.04), ("theta=8.7, beta=8/3", 8.7, 8 / 3, 0.04, 0.05),
       ("theta=15, beta=8/3", 15.0, 8 / 3, 0.04, 0.05), ("theta=21, beta=8/3", 21.0, 8 / 3, 0.04, 0.05)]

def moments(s, th):
    return (1 + s) ** (-th), 1 - th / ((1 + th) * (1 + s)), np.log(1 + s) + 1 / th

def level(X, mu, c, Lam, L, be):
    q = X * mu / c
    return np.log(X) / be - (1 + 1 / be) * np.log(Lam + q) - L, q / (Lam + q)

def W_N(S, th, be, n, rho):
    c, pib, ell = moments(S, th)
    mu = n / (be * ell); D = rho + DELTA + mu - n; p = mu / (mu + DELTA)
    return level(c * pib / D, mu, c, 1 - p * pib, p * ell, be)[0]

def argmax(f, lo, hi, n=4001):
    xs = np.linspace(lo, hi, n); v = np.array([f(x) for x in xs]); i = int(np.argmax(v))
    a, b = xs[max(i - 1, 0)], xs[min(i + 1, n - 1)]
    r = minimize_scalar(lambda x: -f(x), bounds=(a, b), method="bounded", options={"xatol": 1e-12})
    return (r.x, -r.fun) if -r.fun >= v[i] else (xs[i], v[i])

def W_origin(s, sM, th, be, n, rho, omega=0.0, xi=0.0, term="own"):
    S = (1 + s) * (1 + sM) - 1; g = sM / (1 + sM)
    c, pib_s, _ = moments(s, th); _, pib_S, ell_S = moments(S, th)
    mu = n / (be * ell_S); D = rho + DELTA + mu - n; p = mu / (mu + DELTA)
    if term == "own":
        vbar = pib_S / D - omega * xi * g * (1 - pib_s) / (D + DELTA)
        I = DELTA * omega * mu / ((mu + 2 * DELTA) * (mu + DELTA))
    else:
        vbar = pib_S / D - omega * xi * g * (1 - pib_s) / D
        I = 0.0
    return level(c * vbar, mu, c, 1 - p * pib_S - I * g, p * ell_S + I * np.log(1 + sM), be)

def W_displace(s, sM, th, be, n, rho, omega):
    W0, h = W_origin(s, sM, th, be, n, rho)
    S = (1 + s) * (1 + sM) - 1; r = (sM / (1 + sM)) / moments(S, th)[1]
    return W0 + np.log(1 - omega * r) / be - (1 + 1 / be) * np.log(1 - h * omega * r)

def best_steps(sM, th, be, n, rho, sN):
    c0 = th / be * np.log(1 + sM)
    WO = c0 + W_N(max(sM, sN), th, be, n, rho)
    WE = c0 + W_N(max((1 + sM) ** 2 - 1, sN), th, be, n, rho)
    return WO, WE

print("(1) Threshold and untargeted moments at s_N* (economy without AI)")
print(f"{'calibration':22s} {'s_N*':>7s} {'sbar_M %':>9s} {'ln(1+sbar)/(1/theta)':>21s} {'ln(1+sbar)/ell(s_N*)':>21s} "
      f"{'share refused':>14s} {'draw %':>7s} {'patented %':>11s}")
SN = {}
for name, th, be, n, rho in CAL:
    sN = argmax(lambda S: W_N(S, th, be, n, rho), 0.0, 0.6)[0]; SN[name] = sN
    sbar = np.sqrt(1 + sN) - 1; ell = moments(sN, th)[2]
    print(f"{name:22s} {sN:7.4f} {100 * sbar:9.3f} {th * np.log(1 + sbar):21.3f} {np.log(1 + sbar) / ell:21.3f} "
          f"{1 - (1 + sN) ** (-th):14.3f} {100 * np.expm1(1 / th):7.2f} {100 * np.expm1(ell):11.2f}")

print("\n(2) Dropping the remainder R of Proposition 6 (rows with s_M >= s_N*)")
for name, th, be, n, rho in CAL:
    for phi in (0.5, 1.0, 2.0):
        sM = np.expm1(phi / th)
        if sM < SN[name]:
            continue
        WO, WE = best_steps(sM, th, be, n, rho, SN[name])
        a = 1 - np.exp(-be * (WO - WE))
        pib = lambda j: 1 - th / ((1 + th) * (1 + sM) ** j)
        mu = lambda j: (n / be) * th / (1 + j * phi); D = lambda j: rho + DELTA - n + mu(j)
        lead = np.exp(-phi) * pib(2) / pib(1) * D(1) / D(2)
        print(f"  {name:22s} phi={phi:3.1f}  alpha*={a:.4f}  without R={1 - lead:.4f}  change={a - (1 - lead):+.4f}")

print("\n(3) Break-even false-grant rate, one holder, displacement (Proposition 7, Corollary 2)")
for name, th, be, n, rho in CAL[3:5]:
    sM = np.expm1(1.0 / th); WO, WE = best_steps(sM, th, be, n, rho, SN[name])
    B = lambda om: argmax(lambda s: W_displace(s, sM, th, be, n, rho, om), 0.0, sM, 801)[1]
    target = max(WE, B(1.0))
    print(f"  {name:22s} phi=1  omega* = {brentq(lambda om: B(om) - target, 0.0, 1.0, xtol=1e-9):.4f}")

print("\n(4) Appendix E: blocking patents with their own term, limit economy, one typical improvement")
for name, th, be, n, rho in CAL[3:5]:
    sM = np.expm1(1.0 / th); WO, WE = best_steps(sM, th, be, n, rho, SN[name])
    Bown = lambda om, xi: argmax(lambda s: W_origin(s, sM, th, be, n, rho, om, xi, "own")[0], 0.0, sM, 801)[1]
    Blap = lambda x: argmax(lambda s: W_origin(s, sM, th, be, n, rho, 1.0, x, "lapse")[0], 0.0, sM, 801)[1]
    xbar = 1.0 if Blap(1.0) >= WE else brentq(lambda x: Blap(x) - WE, 0.0, 1.0, xtol=1e-9)
    lf0 = Bown(1.0, 0.0)
    om1 = brentq(lambda om: Bown(om, 1.0) - WE, 0.0, 1.0, xtol=1e-9) if Bown(1.0, 1.0) < WE else 1.0
    print(f"  {name:22s} 100(W_O-W_E) = {100 * (WO - WE):.3f}; xi=0: 100(laissez-faire - W_E) = {100 * (lf0 - WE):.3f}"
          f" (beats W_O: {lf0 > WO}); xi=1: break-even omega = {om1:.4f}; xbar under Assumption 5 = {xbar:.4f}")
    grid = [Bown(om, 0.0) for om in np.linspace(0, 1, 11)]
    print(f"  {'':22s} xi=0: maximum over s <= s_M strictly increasing in omega on 11 points: {bool(np.all(np.diff(grid) > 0))};"
          f" s_M = {sM:.4f} <= 1/beta = {1 / be:.3f}")
