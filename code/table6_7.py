import os, sys, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mix_tables
import mix3_random as mr
from aipatent_mix import solve_mix

CELLS = [(phi, m, kpos) for kpos in (False, True) for phi in (0.5, 1.0) for m in (1.0, 4.0)]
val = lambda o: {"-": 0.0, "any": 1.0}[o] if o in ("-", "any") else float(o)

def rd(x, nd):
    return f"{x:.{nd}f}"

def one(job):
    phi, m, kpos, i, (q, io, eta, k) = job
    mr._cache.clear(); t0 = time.time()
    rec = dict(phi=phi, m=m, kpos=kpos, i=i, q=q, iota=io, eta=eta, k=k)
    mix_tables.solve_mix = solve_mix
    rec["limit"] = mix_tables.frontier(q, io, np.inf, 0.0, m)["om_star"]
    for rule in (("lowest", "highest") if (kpos and phi == 0.5) else ("lowest",)):
        mix_tables.solve_mix = mr._solver(rule) if kpos else solve_mix
        r = mix_tables.frontier(q, io, eta, k, m)
        rec[rule] = dict(om_star=r["om_star"], B=r["B"], WO=r["WO"], WE=r["WE"], WLF=r["WLF"], target=r["target"])
    rec["sec"] = time.time() - t0
    return rec

def stats(recs, rule):
    d = {}; f = lambda key: [x[rule][key] for x in recs]
    v = np.array([val(o) for o in f("om_star")]); lim = np.array([val(x["limit"]) for x in recs])
    d["om"] = (np.median(v), np.quantile(v, .1), np.quantile(v, .9)); d["lim"] = (np.median(lim), np.quantile(lim, .1), np.quantile(lim, .9))
    d["dash"] = np.mean([o == "-" for o in f("om_star")]); d["any"] = np.mean([o == "any" for o in f("om_star")])
    for j, tag in ((3, "a10"), (6, "a25"), (9, "a50")):
        d[tag] = np.mean([(x[rule]["B"][0] > x[rule]["target"] + 1e-12) and (x[rule]["B"][j] >= x[rule]["target"] - 1e-12) for x in recs])
    up = np.array([x[rule]["B"].max() - x[rule]["B"][0] for x in recs]); d["up"], d["upmax"] = np.mean(up > 1e-4), up.max()
    lfo = np.array([x[rule]["WLF"] - x[rule]["WO"] for x in recs]); d["lfo"], d["lfomax"] = np.mean(lfo > 1e-4), lfo.max()
    d["lfe"] = np.mean([x[rule]["WLF"] > x[rule]["WE"] for x in recs])
    return d

def report(res, out, N):
    cell = lambda phi, m, kpos: sorted([x for x in res if (x["phi"], x["m"], x["kpos"]) == (phi, m, kpos)], key=lambda x: x["i"])
    for m in (1.0, 4.0):
        pickle.dump(cell(0.5, m, True), open(os.path.join(out, f"mix3r_0.5_{m:g}.pkl"), "wb"))
    L = []
    L.append(f"Table 6. Wrongful grants in random economies ({N} economies per cell; rule 'lowest' where k > 0)")
    L.append("phi & holders, validation & omega* [10th, 90th] & limit omega* [10th, 90th] & any & ahead 0.1 & 0.25 & 0.5 & helps: share & largest gain")
    for kpos in (False, True):
        for phi in (0.5, 1.0):
            for m in (1.0, 4.0):
                d = stats(cell(phi, m, kpos), "lowest")
                L.append(f"{phi:.2f} & ${m:g}$, $k{'>' if kpos else '='}0$ & {d['om'][0]:.3f} [{d['om'][1]:.2f}, {d['om'][2]:.2f}] & {d['lim'][0]:.3f} [{d['lim'][1]:.2f}, {d['lim'][2]:.2f}] & {rd(d['any'], 2)}"
                         f" & {rd(d['a10'], 2)} & {rd(d['a25'], 2)} & {rd(d['a50'], 2)} & {rd(d['up'], 2)} & {d['upmax']:.4f}\\\\"
                         f"   % not ahead at omega=0: {d['dash']:.3f}; LF beats exclusion {d['lfe']:.4f}; LF beats origin by > 1e-4: {d['lfo']:.4f}, largest margin {d['lfomax']:+.4f}")
    L.append("")
    L.append("Table 7. Half a step, costly validation: lowest and highest validating path (one holder: lowest, highest; four holders: lowest, highest)")
    S = {(m, rule): stats(cell(0.5, m, True), rule) for m in (1.0, 4.0) for rule in ("lowest", "highest")}
    rows = [("Median $\\omega^*$", lambda d: f"{d['om'][0]:.3f}"), ("Not ahead at $\\omega=0$", lambda d: rd(d['dash'], 3)), ("Ahead at every $\\omega$", lambda d: rd(d['any'], 3)),
            ("Still ahead at $\\omega=0.1$", lambda d: rd(d['a10'], 3)), ("Still ahead at $\\omega=0.25$", lambda d: rd(d['a25'], 3)), ("Still ahead at $\\omega=0.5$", lambda d: rd(d['a50'], 3)),
            ("Some granting helps: share", lambda d: rd(d['up'], 3)), ("\\quad largest gain", lambda d: f"{d['upmax']:.4f}"),
            ("Laissez-faire beats exclusion", lambda d: rd(d['lfe'], 3)), ("Laissez-faire beats origin by $>10^{-4}$", lambda d: rd(d['lfo'], 3)), ("\\quad largest margin", lambda d: f"{d['lfomax']:.4f}")]
    for name, f in rows:
        L.append(f"{name} & " + " & ".join(f(S[(m, rule)]) for m in (1.0, 4.0) for rule in ("lowest", "highest")) + "\\\\")
    L.append("(last row of Table 7, the median break-even false-denial rate: table4_post.py)")
    for m in (1.0, 4.0):
        c = cell(0.5, m, True)
        nd = sum(abs(x["highest"]["WLF"] - x["lowest"]["WLF"]) > 1e-12 or np.abs(x["highest"]["B"] - x["lowest"]["B"]).max() > 1e-12 for x in c)
        L.append(f"half a step, m={m:g}, k>0: the two rules differ in {nd} of {len(c)} economies; smallest k among them "
                 + (f"{min(x['k'] for x in c if np.abs(x['highest']['B'] - x['lowest']['B']).max() > 1e-12):.3f}" if nd else "n/a"))
    return L

if __name__ == "__main__":
    out = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "report":
        res = pickle.load(open(os.path.join(out, "table6_7.pkl"), "rb"))
        L = report(res, out, len(res) // len(CELLS))
        open(os.path.join(out, "table6_7.out"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); sys.exit(0)
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2; N = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    os.makedirs(out, exist_ok=True)
    jobs = [(phi, m, kpos, i, e) for (phi, m, kpos) in CELLS for i, e in enumerate(mr.economies(phi, kpos, N))]
    from multiprocessing import Pool
    res = []; t0 = time.time(); prog = open(os.path.join(out, "table6_7.progress"), "w")
    with Pool(nproc) as pool:
        for j, r in enumerate(pool.imap(one, jobs, chunksize=4)):
            res.append(r)
            if j % 50 == 0:
                prog.write(f"{j + 1}/{len(jobs)} {time.time() - t0:.0f}s\n"); prog.flush()
    pickle.dump(res, open(os.path.join(out, "table6_7.pkl"), "wb"))
    L = report(res, out, N)
    L.append(f"total {time.time() - t0:.0f}s on {nproc} processes")
    open(os.path.join(out, "table6_7.out"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    prog.write("done\n"); prog.close()
