import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import json, sys, time, traceback, argparse
from multiprocessing import Pool
import numpy as np

RHOS_NET = (0.9, 1.0, 1.1, 1.2)
CASES = [(9, 20, 1), (16, 40, 2)]
T, T_SCORE = 3910, 3600
CHEAP = ("lyap0", "greedy", "greedy_pred", "soc_rule0", "soc_rule02", "haste_fn1", "xu_all",
         "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs")


def make(N, K, sc, seed, rho):
    import gate0_v4 as G, sim, off_expect as OE
    G.setup(sc)
    kw0 = G.inst_kw()
    e = OE.load(N, K, T, kw0)
    kw = dict(kw0, calib="phys_open_spill_net", off_expect=e)
    return sim.make_instance(N, K, T, rho, seed, **kw), kw0


def agg_lb(inst):
    import sim, beam
    TS = T_SCORE; N, K = inst.N, inst.K
    av = inst.avail[:, :TS]; Praw = sim.rx_power(inst.tx, inst.pos[:, :TS])
    s_av = 0.0
    for t in range(TS):
        S = beam.spill_matrix(inst.tx, inst.pos[:, t], inst.nel, inst.spill_eps)
        tot = np.where(Praw[:, :, t] > 0, S.sum(axis=2), 0.0).max(axis=1)
        s_av += float((tot * av[:, t]).sum()) * sim.DT
    d = inst.load * TS * sim.DT; D = d.sum()
    su = max(D - s_av - inst.b0.sum(), 0.0)
    return dict(agg_lb_J=float(0.5 * su / (K * d.max()) + 0.5 * su / D), D=float(D), S_av=float(s_av), B0=float(inst.b0.sum()))


def job(c):
    N, K, sc, seed, rho, group, feas = c
    import sim, fast, methods, baselines2 as B, baselines3 as B3, baselines_v4 as V
    r = dict(N=N, K=K, seed=seed, rho_net=rho, T=T, group=group, J={}, sec={}, err={}, mpc_log={})
    try:
        inst, kw = make(N, K, sc, seed, rho)
        r.update(load_mW=float(inst.load.mean() * 1e3), load_mW_max=float(inst.load.max() * 1e3),
                 off_frac=float(1 - inst.avail[:, :T_SCORE].mean()), n_events=len(inst.person_events))
        if group == "cheap":
            t0 = time.time(); r.update(agg_lb(inst)); r["sec"]["agg_lb"] = round(time.time() - t0, 1)
            occ = a = None
            arms = {"lyap0": lambda: B.lyapunov(inst, 0.0), "greedy": lambda: methods.greedy(inst), "greedy_pred": lambda: fast.greedy_pred(inst, v2=True),
                    "soc_rule0": lambda: B.soc_rule(inst, band=0.0), "soc_rule02": lambda: B.soc_rule(inst, band=0.2),
                    "haste_fn1": lambda: B3.haste_rolling(inst, weight="need", task="fill"), "xu_all": lambda: B3.xu_tusa(inst, request="all"),
                    "sawada_rr": lambda: V.sawada(inst, "rr"), "sawada_mm": lambda: V.sawada(inst, "mm"), "sawada_mmw": lambda: V.sawada(inst, "mmw"),
                    "fluid": lambda: V.fluid_lp(inst, occ, a, resolve=False), "fluid_rs": lambda: V.fluid_lp(inst, occ, a, resolve=True)}
            assert tuple(arms) == CHEAP
        else:
            raise ValueError(group)
        for name, fn in arms.items():
            t0 = time.time()
            try:
                if name.startswith("fluid") and occ is None:
                    occ, a = V.estimate_occ(inst, kw, seed)
                out = fn()
                s = out[0] if isinstance(out, tuple) else out
                if isinstance(out, tuple) and isinstance(out[1], dict):
                    r["mpc_log"][name] = {k: v for k, v in out[1].items() if isinstance(v, (int, float, str, type(None)))}
                r["J"][name] = float(sim.simulate(inst, s, T_score=T_SCORE)["J"])
            except Exception:
                r["err"][name] = traceback.format_exc()[-600:]
            r["sec"][name] = round(time.time() - t0, 1)
    except Exception:
        r["err"]["inst"] = traceback.format_exc()[-800:]
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("nproc", type=int)
    ap.add_argument("--group", choices=("cheap",), required=True)
    ap.add_argument("--feas", action="store_true")
    ap.add_argument("--seeds", type=int, nargs=2, default=None)
    ap.add_argument("--rhos", type=float, nargs="+", default=None)
    a = ap.parse_args()
    base = 90_000 if a.feas else 80_000
    lo, hi = a.seeds if a.seeds else ((0, 2) if a.feas else (0, 40))
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                d = json.loads(l)
            except json.JSONDecodeError:
                continue
            done.add((d["N"], d["seed"], d["rho_net"], d["group"]))
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        with open(a.out, "rb") as fb:
            fb.seek(-1, 2); last = fb.read(1)
        if last != b"\n":
            with open(a.out, "ab") as fb:
                fb.write(b"\n")
    cfg = [(N, K, sc, base + s, rho, a.group, a.feas) for s in range(lo, hi) for (N, K, sc) in CASES for rho in RHOS_NET
           if (N, base + s, rho, a.group) not in done and (a.rhos is None or rho in a.rhos)]
    print(time.strftime("%H:%M:%S"), "jobs", len(cfg), "skipped", len(done), flush=True)
    with Pool(a.nproc, maxtasksperchild=1) as p, open(a.out, "a") as f:
        for r in p.imap_unordered(job, cfg):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(time.strftime("%H:%M:%S"), r["N"], r["rho_net"], r["seed"], round(r.get("load_mW", -1), 2),
                  {k: round(v, 3) for k, v in r["J"].items()}, "err:", list(r["err"]), flush=True)
