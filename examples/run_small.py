"""Small end-to-end example: runs every scheduling method of the package on a few small instances.

  python examples/run_small.py OUT.json                   quick set (4 transmitters, 8 nodes, 600 s)
  python examples/run_small.py OUT.json --full            adds one paper-size instance (9 transmitters, 20 nodes, 3910 s)
  python examples/run_small.py OUT.json --nproc 4         number of parallel processes (default 4)
  python examples/run_small.py --compare A.json B.json    compares two outputs bit by bit (wall-clock fields excluded)

Only seeds 80000-80001 are used. They are regression seeds and do not belong to any reported experiment. The command-line
drivers in code/ restrict these seeds to a few methods, so this script calls the same solver functions directly."""
import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", "code"))
TIMING = {"sec", "secs", "prep_sec", "build_sec", "solve_sec", "sec_total"}          # wall-clock fields, never compared

OBS = {"period": 5, "delay": 1, "loss": 0.05, "noise": 0.01, "mode": "dr", "e_rep": 1e-4, "dr_node": True}
CFGS = {"linear": {}, "measured": {"rect": "xiaoA"}, "position": {"rect": "xiaoA", "pos_sigma": 0.2}, "phase": {"rect": "xiaoA", "arr": {"phase_deg": 20.0}},
        "element": {"rect": "xiaoA", "arr": {"fail": 0.1}}, "gain": {"rect": "xiaoA", "gerr_db": 3.0}, "fading": {"rect": "xiaoA", "fade": {"K_db": -4.3}},
        "restart": {"rect": "xiaoA", "node": {"h_on": 0.08, "e_rst_s": 2.0}, "obs": OBS}, "slot2": {"rect": "xiaoA", "dt": 2.0}, "slot05": {"rect": "xiaoA", "dt": 0.5}}
EXACT = {"short_storage": {"autonomy_s": 10.0}}                                # makes a 12 s integer program nontrivial but solvable
SMALL, PAPER = (4, 8, 1, 600), (9, 20, 1, 3910)
VARIANTS = [["haste_h1", "haste_fn1", {"H": 1}], ["fluid_sel", "fluid", {"cell": 0.125, "n_occ": 8}], ["fluidrs_sel", "fluid_rs", {"cell": 0.5, "n_occ": 4}],
            ["xu_sel", "xu_all", {"V": 10.0, "zeta": 0.3}], ["pdws_nomem", "pdws", {"kappa": 0.0}], ["pdws_eLin", "pdws", {"emax_rect": False}],
            ["pdws_scale", "pdws", {"scale_C": True}], ["pdws_Vc", "pdws", {"V": 20.0, "ct": 2.0, "kappa0": 5.0, "scale_C": True}]]     # as in configs/main
DRIVER = {"E": ("addendum", "add_run", ["E1_formal_A", "E2_formal", "E3_diag"]), "F": ("addendum_F", "F_run", ["F_formal", "REG_zero"]),
          "G": ("addendum_G", "G_run", ["G_formal"]), "H": ("addendum_H", "H_run", ["H_cond"])}


def tasks(full):
    t = [("main", SMALL, 80000, 2.0, c) for c in CFGS] + [("main", SMALL, 80001, 1.6, "measured"), ("exact", SMALL, 80000, 2.0, "short_storage")]
    t += [(g, SMALL, s, 2.0, c) for g in DRIVER for s, c in ((80000, "measured"), (80001, "restart"))] + [("H", SMALL, 80000, 2.0, "position")]
    if full:
        t += [(g, PAPER, 80000, 1.2, "measured") for g in ("main", *DRIVER)]
    return t


def solve(group, size, seed, rho, cname, code):
    """One instance, all methods of one group. Runs in its own process (the addenda reuse module names)."""
    os.environ["DWS_REGRESS_REF"] = "1"                                       # unlocks 80000-80999 only
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(code, "sim_v2"))
    from config import make_cfg
    from instance import prepare
    N, K, sc, T = size
    T_score = 600 if T == 600 else 3600
    cfg = make_cfg(**{**CFGS, **EXACT}[cname])
    inst, dec, ctx, inst1, kw0, info = prepare(N, K, sc, seed, rho, cfg, T, T_score)
    r = {k: {} for k in ("J", "U", "m", "E", "sha", "sec", "err", "tau", "diag", "obs", "consist", "econsist")}
    r["info"] = info
    if group == "main":
        import run
        occ = {}
        skip = {"dws0_nl"} if cname == "linear" else {"greedy_pred", "haste_fn1"} if cname == "slot05" else set()      # not defined there
        for m in [*run.method_table(), *VARIANTS]:
            if (m if isinstance(m, str) else m[1]) in skip:
                continue
            run.run_one(m, inst, dec, ctx, inst1, kw0, seed, occ, r)
        return r
    if group == "exact":                                                      # clairvoyant LP (600 s) and integer program (first 12 s)
        import exact
        for tag, relax, ts in (("lp", True, T_score), ("milp", False, 12)):
            s, inf = exact.solve(inst, ctx, ts, relax=relax, tl=600.0, gap=1e-4, lam=0.5)
            r["m"][tag] = {k: v for k, v in inf.items() if isinstance(v, (int, float, str, bool, type(None)))}
            r["sha"][tag] = None if s is None else run_sha(s)
        return r
    folder, mod, specs = DRIVER[group]
    sys.path.insert(0, os.path.join(code, folder))
    D = importlib.import_module(mod)
    table = getattr(D, "ALL_METHODS", D.METHODS)
    import add_policies as AP
    import policies as P
    arms, seen = [], set()
    for sp in specs:
        with open(os.path.join(code, folder, "specs", sp + ".json")) as f:
            for a in json.load(f)["arms"]:
                k = json.dumps(a[1:])
                if a[1] == "pdws_r" and "node" not in CFGS[cname]:                # defined only for nodes that can restart
                    continue
                if k not in seen:
                    seen.add(k); arms.append([sp + ":" + a[0], a[1], dict(a[2], c=dict(a[2]["c"], **{"4": a[2]["c"]["9"]})) if isinstance(a[2].get("c"), dict) else a[2]])
    fut, occ, lp, scheds = None, {}, {}, {}
    hs = [a[2]["H"] for a in arms if table[a[1]][0] == "gpred"]
    if hs:
        h = [x for x in AP.FUT_HS if x <= max(hs)]
        fut = {int(a): b for a, b in zip(h, AP.build_fut(dec, h))}
    for a in arms:
        if table[a[1]][0] == "fluid":
            k = (a[2]["M"], a[2]["c"])
            if k not in occ:
                occ[k] = P.estimate_occ(inst1, kw0, seed, n_inst=k[0], cell=k[1])
    for a in arms:
        if group == "E":
            D.run_arm(a, inst, dec, ctx, r, 7200, fut, scheds, None)
        elif group == "F":
            D.run_arm(a, inst, dec, ctx, r, 7200, fut, scheds)
        else:
            D.run_arm(a, inst, dec, ctx, r, 7200, fut, occ, lp, scheds)
    return r


def run_sha(s):
    import hashlib
    import numpy as np
    return hashlib.sha1(np.ascontiguousarray(s).tobytes()).hexdigest()


def plain(o):
    return o.item() if hasattr(o, "item") and getattr(o, "ndim", 0) == 0 else o.tolist() if hasattr(o, "tolist") else str(o)


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in TIMING}
    return [strip(v) for v in o] if isinstance(o, list) else o


def n_leaf(o):
    return sum(map(n_leaf, o.values())) if isinstance(o, dict) else sum(map(n_leaf, o)) if isinstance(o, list) else 1


def compare(a, b):
    A, B = strip(json.load(open(a))), strip(json.load(open(b)))
    bad = [k for k in sorted(set(A) | set(B)) if json.dumps(A.get(k), sort_keys=True) != json.dumps(B.get(k), sort_keys=True)]
    print(f"{len(A)} task(s), {sum(len(v['sha']) for v in A.values())} method runs, {n_leaf(A)} values compared; differing tasks: {bad or 'none'}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?"); ap.add_argument("--full", action="store_true"); ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--code", default=CODE, help="code directory (default: ../code)")
    ap.add_argument("--compare", nargs=2); ap.add_argument("--task", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))
    if a.task:
        g, size, seed, rho, c = json.loads(a.task)
        r = solve(g, size, seed, rho, c, os.path.abspath(a.code))
        with open(a.out, "w") as f:
            json.dump(r, f, default=plain, ensure_ascii=False)
        return
    if not a.out:
        ap.error("OUT.json is required")
    T = tasks(a.full)
    with tempfile.TemporaryDirectory() as tmp:
        def go(i):
            p = os.path.join(tmp, f"{i}.json")
            q = subprocess.run([sys.executable, os.path.abspath(__file__), p, "--code", a.code, "--task", json.dumps(T[i])], capture_output=True, text=True,
                               env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
            if q.returncode:
                raise SystemExit(f"task {T[i]} failed:\n{q.stderr[-3000:]}")
            return json.load(open(p))
        with ThreadPoolExecutor(a.nproc) as ex:
            R = list(ex.map(go, range(len(T))))
    res = {f"{g}|N{s[0]}K{s[1]}T{s[3]}|seed{seed}|rho{rho}|{c}": r for (g, s, seed, rho, c), r in zip(T, R)}
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    err = {k: r["err"] for k, r in res.items() if r["err"]}
    con = {(k, m): v for k, r in res.items() for m, v in {**r["consist"], **r["econsist"]}.items() if v != "ok"}
    for k, r in res.items():
        print(f"{k:44s} {len(r['sha']):3d} methods" + (f"   J: P-DWS {r['J']['pdws']:.4f}, greedy {r['J']['greedy']:.4f}" if k.startswith("main") else ""))
    print("errors:", err or "none"); print("replay mismatches:", con or "none")
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()
