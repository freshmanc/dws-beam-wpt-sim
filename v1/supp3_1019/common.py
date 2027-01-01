import os, sys, json, time, traceback
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import run_v4_main as R

CASES = R.CASES
RHOS = R.RHOS_NET
TEST = [80_000 + s for s in range(40)]
DEV = [90_000 + s for s in range(2, 7)]
K_SC = {N: (K, sc) for N, K, sc in CASES}


def make(N, seed, rho, rate=None):
    K, sc = K_SC[N]
    if rate is None:
        return R.make(N, K, sc, seed, rho)
    import gate0_v4 as G, sim, off_expect as OE
    G.setup(sc)
    kw0 = dict(G.inst_kw(), outage_rate_per_s=rate)
    e = OE.load(N, K, R.T, kw0)
    kw = dict(kw0, calib="phys_open_spill_net", off_expect=e)
    return sim.make_instance(N, K, R.T, rho, seed, **kw), kw0


def score(inst, sched):
    import sim
    o = sim.simulate(inst, sched, T_score=R.T_SCORE)
    return {k: float(o[k]) for k in ("J", "U_mean", "U_max")}


def run_arms(r, inst, arms):
    for name, fn in arms.items():
        t0 = time.time()
        try:
            out = fn()
            s = out[0] if isinstance(out, tuple) else out
            if isinstance(out, tuple) and isinstance(out[1], dict):
                r.setdefault("mpc_log", {})[name] = {k: v for k, v in out[1].items() if isinstance(v, (int, float, str, type(None)))}
            r["res"][name] = score(inst, s)
        except Exception:
            r["err"][name] = traceback.format_exc()[-600:]
        r["sec"][name] = round(time.time() - t0, 1)


def done_keys(path, keyf):
    d = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                d.add(keyf(json.loads(l)))
            except json.JSONDecodeError:
                pass
        if os.path.getsize(path) > 0:
            with open(path, "rb") as fb:
                fb.seek(-1, 2); last = fb.read(1)
            if last != b"\n":
                open(path, "ab").write(b"\n")
    return d


def drive(out, cfg, job, keyf, nproc):
    from multiprocessing import Pool
    done = done_keys(out, keyf)
    cfg = [c for c in cfg if keyf(c) not in done]
    print(time.strftime("%H:%M:%S"), out, "jobs", len(cfg), "skipped", len(done), flush=True)
    with Pool(nproc, maxtasksperchild=1) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, cfg):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(time.strftime("%H:%M:%S"), {k: r[k] for k in r if k not in ("res", "sec", "err", "mpc_log")},
                  {k: round(v["J"], 4) for k, v in r["res"].items()}, "err:", list(r["err"]), flush=True)
