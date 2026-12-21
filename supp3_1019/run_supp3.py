import os, sys, json, time, dataclasses
from common import *

RATES_D = (1 / 1800, 1 / 3600, 1 / 7200)
FAST = ("lyap0", "greedy", "soc_rule0", "soc_rule02", "xu_all", "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs")
HEAVY = ("greedy_pred", "haste_fn1")
GRID = {"xu_all": ("V", (1.0, 3.0, 10.0, 30.0, 100.0), 10.0),
        "soc_rule02": ("band", (0.1, 0.2, 0.3, 0.5), 0.2),
        "sawada_rr": ("FRAME", (5, 10, 20, 30), 10), "sawada_mm": ("FRAME", (5, 10, 20, 30), 10), "sawada_mmw": ("FRAME", (5, 10, 20, 30), 10),
        "fluid": ("CELL", (0.25, 0.5, 1.0), 0.5), "fluid_rs": ("CELL", (0.25, 0.5, 1.0), 0.5)}
MIS = {"p_stop_x0.5": dict(p_stop=0.25), "p_stop_x1.5": dict(p_stop=0.75),
       "takt_x0.5": dict(takt_s=10.0), "takt_x1.5": dict(takt_s=30.0),
       "rate_x0.5": dict(outage_rate=1 / 1800), "rate_x2": dict(outage_rate=1 / 450)}


def cheap_arms(inst, kw, seed, names, cfg=None):
    import methods, fast, baselines2 as B, baselines3 as B3, baselines_v4 as V
    cfg = cfg or {}
    st = {}

    def fluid(resolve, name):
        def f():
            old = V.CELL; V.CELL = cfg.get(name, old)
            try:
                occ, a = V.estimate_occ(inst, kw, seed)
                return V.fluid_lp(inst, occ, a, resolve=resolve)
            finally:
                V.CELL = old
        return f

    def saw(mode, name):
        def f():
            old = V.FRAME; V.FRAME = int(cfg.get(name, old))
            try:
                return V.sawada(inst, mode)
            finally:
                V.FRAME = old
        return f
    allf = {"lyap0": lambda: B.lyapunov(inst, 0.0), "greedy": lambda: methods.greedy(inst), "greedy_pred": lambda: fast.greedy_pred(inst, v2=True),
            "soc_rule0": lambda: B.soc_rule(inst, band=0.0), "soc_rule02": lambda: B.soc_rule(inst, band=cfg.get("soc_rule02", 0.2)),
            "haste_fn1": lambda: B3.haste_rolling(inst, weight="need", task="fill"),
            "xu_all": lambda: B3.xu_tusa(inst, V=cfg.get("xu_all", 10.0), request="all"),
            "sawada_rr": saw("rr", "sawada_rr"), "sawada_mm": saw("mm", "sawada_mm"), "sawada_mmw": saw("mmw", "sawada_mmw"),
            "fluid": fluid(False, "fluid"), "fluid_rs": fluid(True, "fluid_rs")}
    return {n: allf[n] for n in names}


def base_row(N, seed, rho, **extra):
    return dict(N=N, seed=seed, rho_net=rho, res={}, sec={}, err={}, **extra)


def job_lp(c):
    N, seed, rho = c
    import numpy as np, sim, methods, baselines2 as B
    import scipy.sparse as sp
    from scipy.optimize import linprog
    r = base_row(N, seed, rho)
    inst, _ = make(N, seed, rho)
    r["res"]["lyap0"] = score(inst, B.lyapunov(inst, 0.0))
    TS = R.T_SCORE
    tr = dataclasses.replace(inst, T=TS, pos=inst.pos[:, :TS], P=inst.P[:, :, :TS], on=inst.on[:TS], avail=inst.avail[:, :TS],
                             arc=inst.arc[:, :TS], present=inst.present[:TS])
    t0 = time.time()
    Ps = np.zeros((N, inst.K, inst.K, TS))
    for t in range(TS):
        Ps[..., t] = sim.spill_at(tr, t)
    win = dict(demand_full=tr.load * sim.DT * TS, prior=np.zeros(inst.K), term=False, P_spill=Ps, return_lp=True)
    _, M = methods.optimal(tr, relax=True, window=win)
    cc, A, lo, hi, lb, ub = M["c"], M["A"].tocsr(), M["lo"], M["hi"], M["lb"], M["ub"]
    eq = lo == hi; ubr = (~eq) & np.isfinite(hi); lbr = (~eq) & np.isfinite(lo)
    r["build_secs"] = time.time() - t0; t1 = time.time()
    res = linprog(cc, A_ub=sp.vstack([A[ubr], -A[lbr]]).tocsr(), b_ub=np.concatenate([hi[ubr], -lo[lbr]]), A_eq=A[eq], b_eq=hi[eq],
                  bounds=np.column_stack([lb, ub]), method="highs-ipm", options=dict(time_limit=14400, disp=False))
    r.update(lp_obj=(float(res.fun) if res.x is not None else None), status=int(res.status), msg=str(res.message),
             lp_secs=time.time() - t1, nx=M["nx"], nrow=int(A.shape[0]), nnz=int(A.nnz))
    if res.x is not None:
        nx = M["nx"]; Kk = tr.K; off_u = 2 * nx + Kk * TS
        u = res.x[off_u:off_u + Kk * TS].reshape(Kk, TS).sum(axis=1) / (tr.load * TS)
        r.update(lp_U_mean=float(u.mean()), lp_U_max=float(u.max()))
    return r


def job_h(c):
    N, seed, rho = c
    import baselines2 as B
    from lyap_var import lyapunov_var
    r = base_row(N, seed, rho)
    inst, _ = make(N, seed, rho)
    run_arms(r, inst, {"lyap0": lambda: B.lyapunov(inst, 0.0),
                       "lyap0_rawnorm": lambda: B.lyapunov(inst, 0.0, norm=False),
                       "lyap0_forget": lambda: lyapunov_var(inst, 0.0, forget=True)})
    return r


def job_b1(c):
    N, seed, rho = c
    r = base_row(N, seed, rho)
    inst, kw = make(N, seed, rho)
    names = FAST + (HEAVY if seed < 80_010 else ())
    run_arms(r, inst, cheap_arms(inst, kw, seed, names))
    return r


def job_idev(c):
    N, seed, rho = c
    r = base_row(N, seed, rho)
    inst, kw = make(N, seed, rho)
    arms = {"lyap0": cheap_arms(inst, kw, seed, ("lyap0",))["lyap0"]}
    for m, (_, vals, _) in GRID.items():
        for v in vals:
            arms[f"{m}@{v}"] = cheap_arms(inst, kw, seed, (m,), {m: v})[m]
    run_arms(r, inst, arms)
    return r


def chosen():
    import numpy as np
    rows = [json.loads(l) for l in open(os.path.join(HERE, "idev.jsonl"))]
    assert len(rows) == 40 and not any("inst" in r["err"] for r in rows), "idev 不全或实例出错"
    out = {}
    for m, (_, vals, dflt) in GRID.items():
        ok = [v for v in vals if all(f"{m}@{v}" in r["res"] for r in rows)]
        assert dflt in ok, (m, "默认档出错")
        vals = ok
        mj = {v: float(np.mean([r["res"][f"{m}@{v}"]["J"] for r in rows])) for v in vals}
        best = min(mj.values())
        out[m] = dict(mean_J=mj, chosen=(dflt if mj[dflt] - best <= 1e-12 else min(vals, key=lambda v: (mj[v], v != dflt))))
    return out


def job_itest(c):
    N, seed, rho, cfg = c
    r = base_row(N, seed, rho, cfg=cfg)
    inst, kw = make(N, seed, rho)
    run_arms(r, inst, cheap_arms(inst, kw, seed, ("lyap0",) + tuple(cfg), cfg))
    return r


def dprep():
    import functools, gate0_v4 as G, off_expect as OE
    for N, K, sc in CASES:
        for rate in RATES_D:
            G.setup(sc)
            kw0 = dict(G.inst_kw(), outage_rate_per_s=rate)
            try:
                OE.load(N, K, R.T, kw0); print("已有", N, rate, flush=True); continue
            except FileNotFoundError:
                pass
            out = OE.compute(N, K, R.T, kw0, functools.partial(G.setup, sc), nproc=int(sys.argv[2]))
            print("ē", N, rate, out["mean_all"], flush=True)


def job_dcheap(c):
    N, seed, rho, rate = c
    r = base_row(N, seed, rho, rate=rate)
    inst, kw = make(N, seed, rho, rate)
    r.update(off_frac=float(1 - inst.avail[:, :R.T_SCORE].mean()), n_events=len(inst.person_events), load_mW=float(inst.load.mean() * 1e3))
    run_arms(r, inst, cheap_arms(inst, kw, seed, FAST))
    return r


if __name__ == "__main__":
    stage, nproc = sys.argv[1], int(sys.argv[2])
    out = os.path.join(HERE, f"{stage}.jsonl")
    k3 = lambda d: (d["N"], d["seed"], d["rho_net"]) if isinstance(d, dict) else tuple(d[:3])
    if stage == "lp":
        drive(out, [(9, 80_000 + s, rho) for rho in (1.0, 1.2) for s in range(10)], job_lp, k3, nproc)
    elif stage == "h":
        drive(out, [(N, s, rho) for s in TEST for N, _, _ in CASES for rho in RHOS], job_h, k3, nproc)
    elif stage == "b1":
        drive(out, [(N, s, rho) for s in TEST for N, _, _ in CASES for rho in RHOS], job_b1, k3, nproc)
    elif stage == "idev":
        drive(out, [(N, s, rho) for s in DEV for N, _, _ in CASES for rho in RHOS], job_idev, k3, nproc)
    elif stage == "itest":
        ch = chosen()
        json.dump(ch, open(os.path.join(HERE, "i_chosen.json"), "w"), indent=1)
        cfg = {m: v["chosen"] for m, v in ch.items() if v["chosen"] != GRID[m][2]}
        print("选中且非默认:", cfg, flush=True)
        if cfg:
            drive(out, [(N, s, rho, cfg) for s in TEST for N, _, _ in CASES for rho in RHOS], job_itest, k3, nproc)
    elif stage == "dprep":
        dprep()
    elif stage == "dcheap":
        k4 = lambda d: (d["N"], d["seed"], d["rho_net"], d["rate"]) if isinstance(d, dict) else tuple(d)
        drive(out, [(N, 80_000 + s, rho, rate) for rate in RATES_D for s in range(20) for N, _, _ in CASES for rho in RHOS], job_dcheap, k4, nproc)
    else:
        raise SystemExit(stage)
