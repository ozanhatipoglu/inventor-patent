import numpy as np
from scipy.optimize import brentq
from aipatent_ext import best
from fg_limit import W_fg

def pib(s, theta):
    return 1 - theta / ((1 + theta) * (1 + s))

def W_block(s, iota, x_omega_xi, theta, beta, n, rho, delta, direct=False):
    S = (1 + s) * (1 + iota) - 1; g = iota / (1 + iota)
    ell = np.log1p(S) + 1 / theta; mu = n / (beta * ell); Delta = rho + delta + mu - n; p = mu / (mu + delta)
    c = (1 + s) ** (-theta); pS = pib(S, theta)
    rB = g * (1 - pib(s, theta)) / pS
    X = c * pS * (1 - x_omega_xi * rB) / Delta
    return np.log(X) / beta - (1 + 1 / beta) * np.log(1 - p * pS + X * mu / c) - p * ell

def W_block_formula(s, iota, x, theta, beta, n, rho, delta):
    S = (1 + s) * (1 + iota) - 1; g = iota / (1 + iota)
    ell = np.log1p(S) + 1 / theta; mu = n / (beta * ell); Delta = rho + delta + mu - n; p = mu / (mu + delta)
    pS = pib(S, theta); W0 = W_block(s, iota, 0.0, theta, beta, n, rho, delta)
    ho = (mu * pS / Delta) / (1 - p * pS + mu * pS / Delta)
    xr = x * g * (1 - pib(s, theta)) / pS
    return W0 + np.log(1 - xr) / beta - (1 + 1 / beta) * np.log(1 - ho * xr)

def Bhat(x, iota, q):
    return best(lambda s: W_block(s, iota, x, **q), 0.0, iota, step=iota / 40, fine=iota / 2000)[0]

def WN(S, q):
    return W_block(S, 0.0, 0.0, **q)

if __name__ == "__main__":
    rng = np.random.default_rng(7); mx = 0.0; mx0 = 0.0
    for _ in range(200):
        th = rng.uniform(3, 21); be = rng.uniform(0.5, th); io = rng.uniform(0.01, 0.5); s = rng.uniform(0, io); x = rng.uniform(0, 1)
        q = dict(theta=th, beta=be, n=0.01, rho=0.04, delta=0.05)
        mx = max(mx, abs(W_block(s, io, x, **q) - W_block_formula(s, io, x, **q)))
        mx0 = max(mx0, abs(W_block(s, io, 0.0, **q) - W_fg(s, io, 0.0, 1.0, **q)))
    print(f"direct value against Proposition 7(iv) algebra, 200 draws: {mx:.1e}; at omega*xi = 0 against fg_limit.W_fg (origin test): {mx0:.1e}")

    cals = [("theta=15, beta=2/3", dict(theta=15.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)),
            ("theta=21, beta=2/3", dict(theta=21.0, beta=2 / 3, n=0.01, rho=0.04, delta=0.05)),
            ("baseline theta=beta=4", dict(theta=4.0, beta=4.0, n=0.02, rho=0.04, delta=0.05))]
    print("\nxbar: largest omega*xi at which the origin test with wrongful grants matches exclusion; 'any' if blocking")
    print("laissez-faire (omega = 1) with xi = 1 is itself at least as good as exclusion. omega*_1: the paper's one-holder rate.")
    print("calibration              phi | xbar    | omega*_1 (paper, Table 6) | ratio of tax rates at s=0: r_B/r = 1-pibar(0)")
    for tag, q in cals:
        th = q["theta"]
        sN = best(lambda S: WN(S, q), 0.0, 1.0, step=0.002, fine=1e-6)[1]
        for phi in (0.5, 1.0, 2.0):
            io = np.expm1(phi / th)
            WE = th / q["beta"] * np.log1p(io) + WN(max((1 + io) ** 2 - 1, sN), q)
            if Bhat(0.0, io, q) <= WE:
                xb = "none"
            elif Bhat(1.0, io, q) >= WE:
                xb = "any"
            else:
                xb = f"{brentq(lambda x: Bhat(x, io, q) - WE, 0.0, 1.0, xtol=1e-7):.3f}"
            B1 = lambda om: best(lambda s: W_fg(s, io, om, 1.0, **q), 0.0, io, step=io / 40, fine=io / 2000)[0]
            o1 = "any" if B1(1.0) >= WE else f"{brentq(lambda om: B1(om) - WE, 0.0, 1.0, xtol=1e-7):.3f}"
            print(f"{tag:24s} {phi:3.1f} | {xb:>6s}  | {o1:>6s}                     | {1 - pib(0.0, th):.4f}")
