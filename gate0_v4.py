import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import json, sys, time, traceback
from multiprocessing import Pool
import numpy as np

Q, SCAN, SPEED, ST_MULT, TAKT, JIT = 2.0, 45.0, 0.2, 2, 20.0, 0.25
OUTAGE_RATE = 1 / 900
CASES = [(9, 20, 1), (16, 40, 2)]
RHOS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
SEEDS = range(10)
T, T_SCORE = 3910, 3600


def setup(sc):
    import sim
    sim.set_phys(Q, SCAN); sim.set_line(SPEED); sim.set_scale(sc, station_density=True, station_mult=ST_MULT)


def inst_kw():
    import sim
    return dict(calib="phys_open_spill", outage_rate_per_s=OUTAGE_RATE, outage_len=sim.OUTAGE_LEN_DEFAULT, conveyor="accum", line_stop=True,
                p_stop=0.5, stop_mode="zone", spill=True, dwell_mode="takt", takt_s=TAKT, takt_jit=JIT, person_dest="line")


def job(c):
    N, K, sc, seed, rho, T_ = c
    import sim, fast, methods, baselines2 as B, baselines3 as B3, baselines_v4 as V
    setup(sc)
    kw = inst_kw()
    r = dict(N=N, K=K, seed=seed, rho=rho, T=T_, err={}, J={}, sec={})
    try:
        inst = sim.make_instance(N, K, T_, rho, 90_000 + seed, **kw)
        r["load_mW"] = float(inst.load.mean() * 1e3); r["load_mW_max"] = float(inst.load.max() * 1e3)
        r["n_stations"] = len(sim.STATIONS) if hasattr(sim, "STATIONS") else None
        occ = a = None
        arms = {"lyap0": lambda: B.lyapunov(inst, 0.0), "greedy": lambda: methods.greedy(inst), "greedy_pred": lambda: fast.greedy_pred(inst, v2=True),
                "soc_rule0": lambda: B.soc_rule(inst, band=0.0), "soc_rule02": lambda: B.soc_rule(inst, band=0.2),
                "haste_fn1": lambda: B3.haste_rolling(inst, weight="need", task="fill"), "xu_all": lambda: B3.xu_tusa(inst, request="all"),
                "sawada_rr": lambda: V.sawada(inst, "rr"), "sawada_mm": lambda: V.sawada(inst, "mm"), "sawada_mmw": lambda: V.sawada(inst, "mmw"),
                "fluid": lambda: V.fluid_lp(inst, occ, a, resolve=False), "fluid_rs": lambda: V.fluid_lp(inst, occ, a, resolve=True)}
        for name, fn in arms.items():
            t0 = time.time()
            try:
                if name.startswith("fluid") and occ is None:
                    occ, a = V.estimate_occ(inst, kw, seed)
                s = fn(); s = s[0] if isinstance(s, tuple) else s
                r["J"][name] = float(sim.simulate(inst, s, T_score=min(T_SCORE, T_))["J"])
            except Exception:
                r["err"][name] = traceback.format_exc()[-600:]
            r["sec"][name] = round(time.time() - t0, 1)
    except Exception:
        r["err"]["inst"] = traceback.format_exc()[-800:]
    return r


def summarize(rows):
    from collections import defaultdict
    ARMS = ("lyap0", "greedy", "greedy_pred", "soc_rule0", "soc_rule02", "haste_fn1", "xu_all",
            "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs")
    g = defaultdict(dict)
    for r in rows:
        if r.get("T") == T:
            g[(r["N"], r["rho"])][r["seed"]] = r
    ok_any = {N: False for (N, _, _) in CASES}; incomplete = 0
    print("N  rho   mW    lyap0  最强便宜对手        差     有效")
    for N, _, _ in CASES:
        for rho in RHOS:
            rs = list(g.get((N, rho), {}).values())
            done = len(rs) == len(SEEDS) and all(not r["err"] and all(a in r["J"] and np.isfinite(r["J"][a]) for a in ARMS) for r in rs)
            if not done:
                incomplete += 1
                nerr = sum(bool(r["err"]) for r in rs)
                print(f"{N:<2} {rho:<4} 未完成 (种子 {len(rs)}/{len(SEEDS)},有错 {nerr})")
                continue
            mw = np.mean([r["load_mW"] for r in rs])
            m = {a: np.mean([r["J"][a] for r in rs]) for a in ARMS}
            opp = {a: v for a, v in m.items() if a != "lyap0"}
            best = min(opp, key=opp.get); gap = opp[best] - m["lyap0"]
            ok = (1 <= mw <= 5) and m["lyap0"] <= 0.05 and gap >= 0.02
            ok_any[N] |= ok
            print(f"{N:<2} {rho:<4} {mw:5.2f}  {m['lyap0']:.3f}  {best:<12} {opp[best]:.3f}  {gap:+.3f}  {'是' if ok else '否'}")
    if incomplete:
        print("关卡0: 未完成", incomplete, "档", ok_any)
    else:
        print("关卡0:", "通过" if all(ok_any.values()) else "不通过", ok_any)


if __name__ == "__main__":
    out, nproc = sys.argv[1], int(sys.argv[2])
    if "--summary" in sys.argv:
        summarize([json.loads(l) for l in open(out)]); sys.exit()
    if "--smoke" in sys.argv:
        cfg = [(9, 20, 1, 0, 1.0, 1200), (16, 40, 2, 0, 1.0, 1200)]
    else:
        cfg = [(N, K, sc, s, rho, T) for s in SEEDS for (N, K, sc) in CASES for rho in RHOS]
    with Pool(nproc, maxtasksperchild=1) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, cfg):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(time.strftime("%H:%M:%S"), r["N"], r["rho"], r["seed"], {k: round(v, 3) for k, v in r["J"].items()}, "err:", list(r["err"]), flush=True)
