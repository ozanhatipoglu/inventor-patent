import os, sys, subprocess, time

ROOT = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(ROOT, "code"); OUT = os.path.join(ROOT, "output")
args = sys.argv[1:]
quick = "--quick" in args
nproc = args[args.index("--nproc") + 1] if "--nproc" in args else "2"
only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
N = ["12"] if quick else []

STAGES = [
    [("table6_7", "table6_7.py", [OUT, nproc] + N, False)],
    [("table5", "table5.py", [] if quick else ["all"], True), ("trans_tables", "trans_tables.py", [], True)],
    [("trans_reverse", "trans_reverse.py", [], True), ("settle_lf", "settle_lf.py", [], True)],
    [("settle_beta", "settle_beta.py", [], True), ("fg_limit", "fg_limit.py", [], True)],
    [("trans_figure", "trans_figure.py", [], True), ("trans_prose", "trans_prose.py", [], True)],
    [("thm1a_K", "thm1a_K.py", [], True), ("verify_intro", "verify_intro.py", [], True)],
    [("table4", "table4.py", [OUT, nproc] + N, False)],
    [("table4_post", "table4_post.py", [OUT, OUT], True), ("second_path_checks", "second_path_checks.py", [os.path.join(OUT, "table4.pkl")], True)],
    [("lemma2_check", "lemma2_check.py", ["300" if quick else "3000"], True), ("proofs_check", "proofs_check.py", [], True)],
    [("mix_verify", "mix_verify.py", [], True), ("mix2_verify", "mix2_verify.py", [CODE], True)],
    [("mix3_verify", "mix3_verify.py", [CODE], True), ("mix_sim", "mix_sim.py", [], True)],
    [("trans_verify", "trans_verify.py", [], True), ("fg_check", "fg_check.py", [], True)],
    [("split_gaps", "split_gaps.py", [], True), ("text_numbers_v8", "text_numbers_v8.py", [], True),
     ("d4_calibration", "d4_calibration.py", [], True), ("p1_size_refusals", "p1_size_refusals.py", [], True),
     ("p2_blocking", "p2_blocking.py", [], True)],
    [("d6_threshold_map", "d6_threshold_map.py", [nproc], True), ("d4_split_transition", "d4_split_transition.py", [], True)],
    [("d6_threshold_figure", "d6_threshold_figure.py", [], False), ("d3_transition_checks", "d3_transition_checks.py", [], True)],
    [("v9_checks", "v9_checks.py", [], True), ("text_numbers_v12", "text_numbers_v12.py", [], True),
     ("appendix_numbers", "appendix_numbers.py", [], True)],
    [("reach_data", "reach_data.py", [], True)],
    [("reach_figure", "reach_figure.py", [], False)],
]

os.makedirs(OUT, exist_ok=True)
env = dict(os.environ, PYTHONPATH=CODE + os.pathsep + os.environ.get("PYTHONPATH", ""), MPLBACKEND="Agg")
log = open(os.path.join(OUT, "run_all.log"), "a"); failed = []; t_all = time.time()

def say(s):
    print(s); sys.stdout.flush(); log.write(s + "\n"); log.flush()

say(f"run_all.py {' '.join(args)}   started {time.strftime('%Y-%m-%d %H:%M:%S')}   python {sys.version.split()[0]}")
for stage in STAGES:
    procs = []
    for name, prog, a, capture in stage:
        if only is not None and name not in only:
            continue
        if quick and name == "second_path_checks":
            say(f"  {name:14s} skipped in --quick (it needs the 400 economies of table4.pkl)"); continue
        fh = open(os.path.join(OUT, name + ".out"), "w") if capture else subprocess.DEVNULL
        eh = open(os.path.join(OUT, name + ".err"), "w")
        procs.append((name, time.time(), subprocess.Popen([sys.executable, os.path.join(CODE, prog)] + a, cwd=OUT, env=env, stdout=fh, stderr=eh, text=True), fh, eh))
    while procs:
        for item in list(procs):
            name, t0, p, fh, eh = item
            if p.poll() is None:
                continue
            procs.remove(item); eh.close()
            if fh is not subprocess.DEVNULL:
                fh.close()
            ef = os.path.join(OUT, name + ".err"); err = open(ef).read().strip()
            if p.returncode == 0 and not err:
                os.remove(ef)
            say(f"  {name:14s} {'ok    ' if p.returncode == 0 else 'FAILED'} {time.time() - t0:7.0f}s" + ("   (messages in " + name + ".err)" if err and p.returncode == 0 else ""))
            if p.returncode != 0:
                failed.append(name); say("    " + "\n    ".join(err.split("\n")[-6:]))
        time.sleep(0.5)
say(f"finished in {time.time() - t_all:.0f}s; failed: {', '.join(failed) if failed else 'none'}")
sys.exit(1 if failed else 0)
