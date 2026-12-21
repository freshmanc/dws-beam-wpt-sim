import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import json, sys, time, traceback
from multiprocessing import Pool, current_process
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import run_v4_main as R

BIG = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
SLOW = ("haste_fn1", "greedy_pred")

SEQ = os.environ.get("TIME_SEQ") == "1"

def init():
    if SEQ: return
    i = (current_process()._identity[0] - 1) % len(BIG)
    os.sched_setaffinity(0, {BIG[i]})

def job(c):
    N, K, sc, seed, name = c
    import sim, fast, methods, baselines2 as B, baselines3 as B3, baselines_v4 as V
    r = dict(N=N, seed=seed, rho_net=1.0, method=name, cpu=sorted(os.sched_getaffinity(0)))
    try:
        inst, kw = R.make(N, K, sc, seed, 1.0)
        occ = a = None
        if name.startswith("fluid"):
            t0 = time.perf_counter(); occ, a = V.estimate_occ(inst, kw, seed); r["occ_s"] = time.perf_counter() - t0
        arms = {"lyap0": lambda: B.lyapunov(inst, 0.0), "greedy": lambda: methods.greedy(inst), "greedy_pred": lambda: fast.greedy_pred(inst, v2=True),
                "soc_rule0": lambda: B.soc_rule(inst, band=0.0), "soc_rule02": lambda: B.soc_rule(inst, band=0.2),
                "haste_fn1": lambda: B3.haste_rolling(inst, weight="need", task="fill"), "xu_all": lambda: B3.xu_tusa(inst, request="all"),
                "sawada_rr": lambda: V.sawada(inst, "rr"), "sawada_mm": lambda: V.sawada(inst, "mm"), "sawada_mmw": lambda: V.sawada(inst, "mmw"),
                "fluid": lambda: V.fluid_lp(inst, occ, a, resolve=False), "fluid_rs": lambda: V.fluid_lp(inst, occ, a, resolve=True)}
        assert tuple(arms) == R.CHEAP
        t0 = time.perf_counter(); out = arms[name](); w = time.perf_counter() - t0
        s = out[0] if isinstance(out, tuple) else out
        r.update(wall_s=w, per_decision_ms=1000 * w / inst.T, J=float(sim.simulate(inst, s, T_score=R.T_SCORE)["J"]))
    except Exception:
        r["err"] = traceback.format_exc()[-800:]
    return r

if __name__ == "__main__":
    out = sys.argv[1]
    done = set()
    if os.path.exists(out):
        for l in open(out):
            try: d = json.loads(l)
            except json.JSONDecodeError: continue
            if "err" not in d: done.add((d["N"], d["seed"], d["method"]))
        with open(out, "rb") as fb:
            fb.seek(0, 2)
            if fb.tell() > 0:
                fb.seek(-1, 2)
                if fb.read(1) != b"\n": open(out, "ab").write(b"\n")
    cfg = [(N, K, sc, 80_000 + s, m) for m in R.CHEAP for (N, K, sc) in R.CASES for s in range(10)]
    cfg.sort(key=lambda c: (c[4] not in SLOW, -c[0]))
    cfg = [c for c in cfg if (c[0], c[3], c[4]) not in done]
    print(len(cfg), "jobs", flush=True)
    with Pool(1 if SEQ else len(BIG), initializer=init) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, cfg):
            f.write(json.dumps(r) + "\n"); f.flush()
    print("done", flush=True)
