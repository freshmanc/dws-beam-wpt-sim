import os, sys, json, time, traceback
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from multiprocessing import Pool
import run_v4_main as R

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "supp2.jsonl")


def job(c):
    N, K, sc, seed, rho = c
    import sim, baselines2 as B
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from lyap_blind import lyapunov_blind as LB
    r = dict(N=N, K=K, seed=seed, rho_net=rho, J={}, sec={}, err={})
    try:
        inst, _ = R.make(N, K, sc, seed, rho)
        arms = {"lyap0": lambda: B.lyapunov(inst, 0.0),
                "lyap0_nospill": lambda: B.lyapunov(inst, 0.0, spill_aware=False),
                "lyap0_blind": lambda: LB(inst, 0.0, spill_aware=False, blind_room=True),
                "lyap0_blind_state": lambda: LB(inst, 0.0, spill_aware=False, blind_room=True, blind_state=True)}
        for name, fn in arms.items():
            t0 = time.time()
            try:
                r["J"][name] = float(sim.simulate(inst, fn(), T_score=R.T_SCORE)["J"])
            except Exception:
                r["err"][name] = traceback.format_exc()[-600:]
            r["sec"][name] = round(time.time() - t0, 1)
    except Exception:
        r["err"]["inst"] = traceback.format_exc()[-800:]
    return r


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try:
                d = json.loads(l); done.add((d["N"], d["seed"], d["rho_net"]))
            except json.JSONDecodeError:
                pass
    cfg = [(N, K, sc, 80000 + s, rho) for s in range(40) for (N, K, sc) in R.CASES for rho in R.RHOS_NET if (N, 80000 + s, rho) not in done]
    print(time.strftime("%H:%M:%S"), "jobs", len(cfg), "skipped", len(done), flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10, maxtasksperchild=1) as p, open(OUT, "a") as f:
        for r in p.imap_unordered(job, cfg):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(time.strftime("%H:%M:%S"), r["N"], r["rho_net"], r["seed"], {k: round(v, 4) for k, v in r["J"].items()}, "err:", list(r["err"]), flush=True)
