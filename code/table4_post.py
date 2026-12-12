import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table4

out, dec = sys.argv[1], sys.argv[2]
res = pickle.load(open(os.path.join(out, "table4.pkl"), "rb"))
cell = lambda phi, m, kpos: sorted([x for x in res if (x["phi"], x["m"], x["kpos"]) == (phi, m, kpos)], key=lambda x: x["i"])
f = lambda recs, key: np.array([x[key] for x in recs], dtype=float)

print("Table 4 (exact break-even rates)")
for kpos in (False, True):
    for phi in (0.5, 1.0):
        for m in (1.0, 4.0):
            r = cell(phi, m, kpos); wo, we, wl = f(r, "WO"), f(r, "WE"), f(r, "WLF"); aE, aB = f(r, "aE"), f(r, "aB")
            print(f"{phi:.2f} & $m={m:g}$, $k{'>' if kpos else '='}0$ & {np.mean(wl > we + 1e-10):.2f} & {np.mean(wl > wo + 1e-4):.2f} & {np.median(aE):.3f} & "
                  f"{np.median(aB):.3f} [{np.quantile(aB, .1):.3f}, {np.quantile(aB, .9):.3f}]\\\\"
                  f"   % shares to 3 digits {np.mean(wl > we + 1e-10):.4f} {np.mean(wl > wo + 1e-4):.4f}; LF>origin by any margin {np.mean(wl > wo + 1e-9):.4f}; largest margin {np.max(wl - wo):+.4f};"
                  f" conversion at k: {np.median(f(r, 'aE0')):.3f}, {np.median(f(r, 'aB0')):.3f} [{np.quantile(f(r, 'aB0'), .1):.3f}, {np.quantile(f(r, 'aB0'), .9):.3f}];"
                  f" mean exact minus conversion {np.mean(aE - f(r, 'aE0')):.4f} (E), {np.mean(aB - f(r, 'aB0')):.4f} (better), largest {np.max(aE - f(r, 'aE0')):.4f}, smallest {np.min(aE - f(r, 'aE0')):.2e};"
                  f" brentq fallbacks {int(np.sum(f(r, 'itE') < 0) + np.sum(f(r, 'itB') < 0))}")

print("\nCheck against the stored records, half a step, costly validation")
hi_rows = {}
for m in (1.0, 4.0):
    old = sorted(pickle.load(open(os.path.join(dec, f"mix3r_0.5_{m:g}.pkl"), "rb")), key=lambda x: x["i"]); new = cell(0.5, m, True)
    assert len(old) == len(new) and all(abs(a["k"] - b["k"]) < 1e-15 and abs(a["eta"] - b["eta"]) < 1e-15 for a, b in zip(old, new))
    d = lambda key: max(abs(a["lowest"][key] - b[key]) for a, b in zip(old, new))
    print(f"  m={m:g}: max |W_O gap| {d('WO'):.1e}, |W_E gap| {d('WE'):.1e}, |W_LF gap| {d('WLF'):.1e}")
    a_lo = f(new, "aB"); a_hi = a_lo.copy(); nre = 0
    for j, (a, b) in enumerate(zip(old, new)):
        wl_hi = a["highest"]["WLF"]
        if abs(wl_hi - b["WLF"]) > 1e-12:
            nre += 1
            t = max(b["WE"], wl_hi)
            a_hi[j] = table4.a_star(b["q"], b["iota"], b["eta"], b["k"], b["WO"], t)[0]
    hi_rows[m] = (np.median(a_lo), np.median(a_hi), nre, np.max(np.abs(a_hi - a_lo)))
print("\nTable 7, last row (exact): median break-even false-denial rate against the better branch, lowest / highest rule")
for m in (1.0, 4.0):
    lo, hi, nre, dm = hi_rows[m]
    print(f"  m={m:g}: {lo:.3f} / {hi:.3f}   (W_LF differs between the rules in {nre} economies; largest change in the rate {dm:.4f})")
