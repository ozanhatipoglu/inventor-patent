import numpy as np
from aipatent_mix import _states
from aipatent_model import pareto

def simulate(mu, theta, s, delta, iota, eta, om, lam_hat, lam_star, N, rng):
    tau = rng.exponential(1 / mu, N); te = rng.exponential(1 / delta, N); ta = rng.exponential(1 / eta, N)
    lam = (1 + s) * rng.uniform(size=N) ** (-1 / theta); D = rng.uniform(size=N) < om; tf = rng.exponential(1 / delta, N)
    seg = lambda a, b: np.clip(np.minimum(b, tau) - np.minimum(a, tau), 0, None)
    alive = ta < te
    cons = alive & ((~D & (lam <= lam_hat)) | (D & (lam >= lam_star)))
    entr = D & ~(alive & (lam >= lam_star))
    inv = np.zeros(N); ln = np.zeros(N)
    end_plain = np.where((cons | (entr & alive)), ta, te)
    inv += seg(0, end_plain) / lam; ln += seg(0, end_plain) * np.log(lam)
    t = seg(ta, te) * cons; inv += t / (lam * (1 + iota)); ln += t * np.log(lam * (1 + iota))
    t = seg(ta, ta + tf) * entr; inv += t / (1 + iota); ln += t * np.log1p(iota)
    covered = seg(0, end_plain) + seg(ta, te) * cons + seg(ta, ta + tf) * entr
    inv += tau - covered
    impl = (cons | entr) & (ta < tau)
    T = tau.sum()
    return inv.sum() / T, ln.sum() / T, impl.sum() / T

rng = np.random.default_rng(7); N = 2_000_000; rows = []
for _ in range(8):
    theta = rng.uniform(2, 15); s = rng.uniform(0, 0.1); iota = s + rng.uniform(0.02, 0.3); mu = rng.uniform(0.02, 0.3)
    delta = rng.uniform(0.02, 0.15); eta = rng.uniform(0.03, 1.0); om = rng.uniform(0.05, 0.95)
    lam_hat = (1 + s) * rng.uniform(1.0, 1.5); lam_star = (1 + s) * rng.uniform(1.0, 1.4)
    phi = 1 - ((1 + s) / lam_hat) ** theta; qB = ((1 + s) / lam_star) ** theta
    st = _states(mu, theta, s, delta, iota, eta, om, lam_hat, phi, lam_star, qB)
    a, b, c = simulate(mu, theta, s, delta, iota, eta, om, lam_hat, lam_star, N, rng)
    rows.append((abs(a - st["Lam"]), abs(b - st["lnlam"]), abs(c - st["F"]) / st["F"]))
    print(f"theta={theta:5.2f} mu={mu:.3f} delta={delta:.3f} eta={eta:.3f} omega={om:.2f} | 1/markup: formula {st['Lam']:.5f} sim {a:.5f} | ln markup: {st['lnlam']:.5f} {b:.5f} | follow-ons per unit time: {st['F']:.5f} {c:.5f}")
r = np.array(rows)
print(f"largest gaps over 8 parameter draws, {N:,} episodes each: 1/markup {r[:,0].max():.1e}, ln markup {r[:,1].max():.1e}, follow-on flow (relative) {r[:,2].max():.1e}")
