import os, sys, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_tables
import aipatent_mix3 as m3
from mix_tables import frontier
from aipatent_mix2 import solve_mix2

RULES = ("legacy", "lowest", "highest")
CELLS = [(0.5, 1.0), (0.5, 4.0), (1.0, 1.0), (1.0, 4.0)]
_cache = {}
COUNT = dict(solves=0, checked=0, multi=0, fallback=0, fallback_fixed=0, low_ne_legacy=0, high_ne_low=0, crossings2=0)

def _pair(kw):
    key = tuple(sorted(kw.items()))
    if key not in _cache:
        r0 = solve_mix2(**kw)
        lo = m3.solve_mix3(select="lowest", legacy=r0, **kw)
        _cache[key] = dict(legacy=dict(W=lo["W_legacy"], used=np.nan), lowest=lo, r0=r0, kw=kw)
        if not lo["branch"]:
            _cache[key]["highest"] = lo
        pos = kw.get("omega", 0.0) > 0 and kw.get("k", 0.0) > 0
        COUNT["solves"] += 1; COUNT["checked"] += pos
        if pos:
            fb = lo["legacy_regime"] == "N"
            COUNT["multi"] += (not fb) and lo["n0"] > 1
            COUNT["fallback"] += fb; COUNT["fallback_fixed"] += fb and lo["regime"] == "mix"
            COUNT["low_ne_legacy"] += abs(lo["W"] - lo["W_legacy"]) > 1e-9
            COUNT["crossings2"] += lo["npaths"] > 1
    return _cache[key]

def _get(kw, rule):
    c = _pair(kw)
    if rule == "highest" and "highest" not in c:
        hi = c["highest"] = m3.solve_mix3(select="highest", legacy=c["r0"], **kw)
        COUNT["high_ne_low"] += abs(hi["W"] - c["lowest"]["W"]) > 1e-9; COUNT["crossings2"] += hi["npaths"] > 1
    return c[rule]

def reset_count():
    for key in COUNT:
        COUNT[key] = 0

def _solver(rule):
    return lambda **kw: _get(kw, rule)

def economies(phi, kpos=True, N=400):
    rng = np.random.default_rng(4000); out = []
    for _ in range(N):
        th = rng.uniform(1.5, 10); n = rng.uniform(0.005, 0.03)
        q = dict(theta=th, n=n, delta=n * np.exp(rng.uniform(np.log(1 / 3), np.log(40))), rho=n * (1 + np.exp(rng.uniform(np.log(1 / 6), np.log(12)))))
        eta = n * np.exp(rng.uniform(np.log(0.67), np.log(400))); k = rng.uniform(0.02, 0.6) if kpos else 0.0; io = np.expm1(phi / th)
        out.append((q, io, eta, k))
    return out

def one(job):
    phi, m, i, (q, io, eta, k) = job
    _cache.clear(); reset_count(); rec = dict(phi=phi, m=m, i=i, q=q, iota=io, eta=eta, k=k); t0 = time.time()
    for rule in RULES:
        mix_tables.solve_mix = _solver(rule)
        r = frontier(q, io, eta, k, m)
        rec[rule] = dict(om_star=r["om_star"], B=r["B"], WO=r["WO"], WE=r["WE"], WLF=r["WLF"], target=r["target"])
    rec["stats"] = dict(COUNT)
    rec["sec"] = time.time() - t0
    return rec

def line(recs, rule):
    val = lambda o: {"-": 0.0, "any": 1.0}[o] if o in ("-", "any") else float(o)
    rows = []
    for x in recs:
        r = x[rule]; B = r["B"]; t = r["target"]; ahead = B[0] > t; th = x["q"]["theta"]
        rows.append((val(r["om_star"]), r["om_star"] == "-", r["om_star"] == "any", ahead and B[3] >= t - 1e-12, ahead and B[6] >= t - 1e-12,
                     ahead and B[9] >= t - 1e-12, 100 * (B.max() - B[0]), 100 * (B.max() - r["WO"]), 100 * (r["WLF"] - r["WO"]), r["WLF"] > r["WE"],
                     1 - np.exp(-th * max(r["WO"] - r["WE"], 0)), 1 - np.exp(-th * max(r["WO"] - t, 0))))
    a = np.array(rows, dtype=float)
    qs = lambda v: f"{np.median(v):.3f} [{np.quantile(v, .1):.3f}, {np.quantile(v, .9):.3f}]"
    return (f"{rule:8s}| omega* {qs(a[:,0])} | share '-' {a[:,1].mean():.3f} 'any' {a[:,2].mean():.3f}"
            f" | still ahead at omega=0.1: {a[:,3].mean():.3f}, 0.25: {a[:,4].mean():.3f}, 0.5: {a[:,5].mean():.3f}"
            f" | B(om) > B(0) + 1e-4 for some om: {np.mean(a[:,6] > 1e-2):.3f}, largest {a[:,6].max()/100:.4f}"
            f" | max_om B(om) > W_O + 1e-4: {np.mean(a[:,7] > 1e-2):.3f}, largest {a[:,7].max()/100:.4f}"
            f" | W_LF > W_O + 1e-4: {np.mean(a[:,8] > 1e-2):.4f}, largest {a[:,8].max()/100:.4f} | W_LF > W_E: {a[:,9].mean():.3f}"
            f" | median break-even false-denial rate, exclusion only {np.median(a[:,10]):.3f}, better branch {qs(a[:,11])}")

def report(phi, m, recs):
    print(f"\nphi={phi:4.2f} m={m:g} k>0 N={len(recs)} shelving allowed")
    for rule in RULES:
        print("  " + line(recs, rule))
    st = {key: sum(x["stats"][key] for x in recs) for key in recs[0]["stats"]}
    ec = lambda key: sum(x["stats"][key] > 0 for x in recs)
    dB = lambda a, b: np.array([np.abs(x[a]["B"] - x[b]["B"]).max() for x in recs])
    print(f"  distinct solves {st['solves']} (omega>0 and k>0: {st['checked']}); earlier solver's path validates and free entry has several validating roots at its mu: {st['multi']} solves in {ec('multi')} economies;"
          f" legacy on the path without follow-ons: {st['fallback']}, of which a validating path exists: {st['fallback_fixed']} solves in {ec('fallback_fixed')} economies;"
          f" W_lowest != W_legacy in {st['low_ne_legacy']} solves ({ec('low_ne_legacy')} economies); W_highest != W_lowest in {st['high_ne_low']} of the solves the highest rule visited ({ec('high_ne_low')} economies);"
          f" growth residual crossing more than once on a branch: {st['crossings2']} solves in {ec('crossings2')} economies")
    for a, b in (("lowest", "legacy"), ("highest", "lowest")):
        d = dB(a, b)
        print(f"  max_om |B_{a} - B_{b}|: > 1e-4 in {np.mean(d > 1e-4):.4f} of economies, largest {d.max():.4f}")
    sys.stdout.flush()

def grid(phi, m, out, N=400, ns=21):
    reset_count(); dlo = dhi = 0.0; ec_multi = ec_fix = 0; t0 = time.time()
    prog = open(os.path.join(out, f"mix3g_{phi}_{m:g}.progress"), "w")
    for i, (q, io, eta, k) in enumerate(economies(phi, True, N)):
        _cache.clear(); a = dict(COUNT)
        for om in mix_tables.OMS[1:]:
            for s in np.linspace(0.0, io, ns):
                kw = dict(s=s, iota=io, eta=eta, k=k, m=m, omega=om, alpha=0.0, **q)
                lo, hi, lg = _get(kw, "lowest"), _get(kw, "highest"), _get(kw, "legacy")
                dlo = max(dlo, abs(lo["W"] - lg["W"])); dhi = max(dhi, abs(hi["W"] - lo["W"]))
        ec_multi += COUNT["multi"] > a["multi"]; ec_fix += COUNT["fallback_fixed"] > a["fallback_fixed"]
        prog.write(f"{i} total {time.time()-t0:.0f}s\n"); prog.flush()
    st = COUNT
    print(f"phi={phi:4.2f} m={m:g} k>0 N={N}, grid of {ns} steps by 14 false-grant rates: {st['checked']} solves;"
          f" several validating roots in {st['multi']} solves ({ec_multi} economies); legacy on the path without follow-ons in {st['fallback']}, of which a validating path exists in"
          f" {st['fallback_fixed']} ({ec_fix} economies); max |W_lowest - W_legacy| {dlo:.2e}, max |W_highest - W_lowest| {dhi:.2e}; {time.time()-t0:.0f}s")
    sys.stdout.flush()

if __name__ == "__main__":
    out = sys.argv[1]
    if sys.argv[2] == "grid":
        grid(float(sys.argv[3]), float(sys.argv[4]), out, int(sys.argv[5]) if len(sys.argv) > 5 else 400)
    else:
        phi, m = float(sys.argv[2]), float(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 400
        t0 = time.time(); recs = []
        prog = open(os.path.join(out, f"mix3r_{phi}_{m:g}.progress"), "w")
        for job in [(phi, m, i, e) for i, e in enumerate(economies(phi, True, N))]:
            rec = one(job); recs.append(rec); prog.write(f"{rec['i']} {rec['sec']:.1f}s total {time.time()-t0:.0f}s\n"); prog.flush()
        pickle.dump(recs, open(os.path.join(out, f"mix3r_{phi}_{m:g}.pkl"), "wb"))
        report(phi, m, recs)
        print(f"wall time {time.time()-t0:.0f}s")
