import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import json, hashlib
import numpy as np

N_DRAW = 200
SEED0 = 9_000_000
_DIR = os.path.dirname(os.path.abspath(__file__))


def _comp_sha(N, kw):
    import sim
    q = sim.Q_COMP if kw.get("comp_table") is None else kw["comp_table"]
    if q == "geom":
        return "geom"
    f = os.path.join(_DIR, f"compliance_q{float(q):g}.json")
    return hashlib.sha1(open(f, "rb").read()).hexdigest()


def _setting(N, K, T, kw):
    import sim
    kw = {k: v for k, v in kw.items() if k not in ("spill", "calib", "off_expect")}
    return dict(N=N, K=K, T=T, kw={k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(kw.items())},
                Q_SCAN=sim.Q_SCAN, SCAN_MAX_DEG=sim.SCAN_MAX_DEG, SPEED=sim.SPEED, FIELD=float(sim.FIELD),
                STATION_ARCS=[round(float(a), 9) for a in sim.STATION_ARCS], Q_COMP=getattr(sim, "Q_COMP", None),
                COMP_SHA=_comp_sha(N, kw), WALK_SPEED=float(sim.WALK_SPEED), H_TX=float(sim.H_TX), LOOP_LEN=round(float(sim.LOOP_LEN), 9),
                n_draw=N_DRAW, seed0=SEED0)


def _path(setting):
    h = hashlib.sha1(json.dumps(setting, sort_keys=True).encode()).hexdigest()[:12]
    return os.path.join(_DIR, f"off_expect_N{setting['N']}_{h}.json")


def _one(args):
    N, K, T, kw, i = args
    import sim
    kw = dict(kw); kw.update(spill=False, calib="phys_open")
    ins = sim.make_instance(N, K, T, 1.0, SEED0 + i, **kw)
    return (1.0 - ins.avail.mean(axis=1)) if ins.avail is not None else np.zeros(N)


def compute(N, K, T, kw, setup, nproc=10):
    from multiprocessing import Pool
    assert kw.get("stop_mode", "legacy") != "legacy", "legacy 停机 avail 为 None,ē 会算成 0"
    setup()
    st = _setting(N, K, T, kw)
    with Pool(nproc, initializer=setup) as p:
        offs = np.array(p.map(_one, [(N, K, T, kw, i) for i in range(N_DRAW)]))
    out = dict(setting=st, e=offs.mean(axis=0).tolist(), se=(offs.std(axis=0, ddof=1) / np.sqrt(N_DRAW)).tolist(),
               mean_all=float(offs.mean()), sd_inst=float(offs.mean(axis=1).std(ddof=1)))
    json.dump(out, open(_path(st), "w"), indent=1)
    return out


def load(N, K, T, kw):
    st = _setting(N, K, T, kw)
    p = _path(st)
    if not os.path.exists(p):
        raise FileNotFoundError(f"无此设定的 ē 存档,先跑 compute:{p}")
    d = json.load(open(p))
    if d["setting"] != json.loads(json.dumps(st)):
        raise ValueError("ē 存档设定与当前不符")
    return np.array(d["e"])
