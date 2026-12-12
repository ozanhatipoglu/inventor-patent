import time, warnings, numpy as np
import aipatent_trans as AT
from trans_tables import setup, cals_all
warnings.filterwarnings("ignore")

_flow_max = AT._flow

def make_smooth(eps):
    def _flow(lnd, p0, p1, u, P):
        c, pb0, pb1, tau = P["c"], P["pb0"], P["pb1"], P["tau"]
        Lam = 1 - p0 * pb0 - p1 * pb1
        x = c * np.exp(-lnd) - Lam / (pb1 * (1 - tau) * u)
        mu = eps * np.logaddexp(0.0, x / eps)
        return mu, Lam
    return _flow

def rhs(y, P, q):
    lnd, p0, p1, u = y
    mu, _ = _flow_max(lnd, p0, p1, u, P)
    return np.array([q["beta"] * mu * P["ell1"] - q["n"], -(mu + q["delta"]) * p0, mu * (1 - p1) - q["delta"] * p1,
                     (q["rho"] + q["delta"] + mu - q["n"]) * u - 1])

def eigen(q, S0, S1):
    th = q["theta"]
    c1, pb1, ell1 = AT.par(S1, th); _, pb0, ell0 = AT.par(S0, th)
    P = dict(c=c1, pb0=pb0, pb1=pb1, ell0=ell0, ell1=ell1, tau=0.0, beta=q["beta"])
    nb = AT.bgp(S=S1, **q); y0 = np.array([np.log(nb["d"]), 0.0, nb["p"], nb["u"]])
    res = np.abs(rhs(y0, P, q)).max()
    J = np.empty((4, 4))
    for j in range(4):
        e = np.zeros(4); hstep = 1e-6 * max(1.0, abs(y0[j])); e[j] = hstep
        J[:, j] = (rhs(y0 + e, P, q) - rhs(y0 - e, P, q)) / (2 * hstep)
    return np.sort(np.linalg.eigvals(J).real), res, nb["h"]

if __name__ == "__main__":
    print("(1) Eigenvalues of the Jacobian at the new balanced path (real parts, per year), and the residual of the system there")
    for tag, q in cals_all:
        for phi in (0.5, 1.0, 2.0):
            io, sN, SO, SE = setup(q, phi)
            for lab, S0, S1 in (("to origin", SE, SO), ("to size", SO, SE)):
                ev, res, h = eigen(q, S0, S1)
                npos = int((ev > 0).sum())
                print(f"  {tag:30s} phi={phi:3.1f} {lab:9s}: " + "  ".join(f"{x:+.6f}" for x in ev) + f"  | positive: {npos} | residual {res:.1e} | h new {h:.3f}")

    print("\n(2) Welfare change (log points) with the kink as it is and smoothed; collocation tolerance 1e-6 unless stated")
    print("  case                                   max, tol 1e-6 | max, tol 1e-8 | eps=1e-4 | eps=1e-5 | largest difference")
    for tag, q in cals_all:
        for phi in (0.5, 1.0, 2.0):
            io, sN, SO, SE = setup(q, phi)
            for lab, S0, S1 in (("G   (to origin)", SE, SO), ("G_R (to size)", SO, SE)):
                AT._flow = _flow_max
                g0 = AT.transition(S0=S0, S1=S1, **q)["G"]
                g1 = AT.transition(S0=S0, S1=S1, tol=1e-8, **q)["G"]
                gs = []
                for eps in (1e-4, 1e-5):
                    AT._flow = make_smooth(eps)
                    r = AT.transition(S0=S0, S1=S1, **q); gs.append(r["G"] if r["ok"] else np.nan)
                AT._flow = _flow_max
                d = np.nanmax(np.abs(np.array([g1] + gs) - g0))
                print(f"  {tag[:12]:12s} phi={phi:3.1f} {lab:16s}  {100*g0:9.3f}     | {100*g1:9.3f}     | {100*gs[0]:8.3f} | {100*gs[1]:8.3f} | {100*d:.4f}")

    print("\n(3) The damped iteration on the path of u (switch to the origin test, phi = 1): largest relative change of u in the last sweep")
    for tag, q in cals_all:
        io, sN, SO, SE = setup(q, 1.0)
        ref = AT.transition(S0=SE, S1=SO, **q)
        for damp, maxit in ((0.3, 400), (0.05, 2000), (0.01, 2000)):
            t0 = time.time(); r = AT.transition(S0=SE, S1=SO, method="iter", tol=1e-8, damp=damp, maxit=maxit, **q)
            print(f"  {tag:30s} damp={damp:4.2f}, {maxit} sweeps: residual {r['info']['err']:.1e}, converged {r['ok']}, "
                  f"G {100*r['G']:.3f} (collocation {100*ref['G']:.3f}), {time.time()-t0:.0f}s")
