import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.join(os.path.dirname(HERE), "supp3_1019")
sys.path.insert(0, S3)
from common import ROOT, R, CASES, RHOS, TEST, DEV, K_SC, make, score, run_arms, drive
import run_supp3 as S

AUTONOMY = (75.0, 150.0, 600.0, 1200.0)
GRID_EXT = {"xu_all": (300.0, 1000.0, 3000.0, 10000.0),
            "soc_rule02": (0.0, 0.05),
            "sawada_rr": (1, 2, 3), "sawada_mm": (1, 2, 3), "sawada_mmw": (1, 2, 3),
            "fluid": (0.0625, 0.125)}
ENDPT = tuple(GRID_EXT)


def make_s(N, seed, rho, autonomy):
    K, sc = K_SC[N]
    import gate0_v4 as G, sim, off_expect as OE
    G.setup(sc)
    kw0 = G.inst_kw()
    e = OE.load(N, K, R.T, kw0)
    kw = dict(kw0, calib="phys_open_spill_net", off_expect=e, autonomy_s=autonomy)
    return sim.make_instance(N, K, R.T, rho, seed, **kw), kw0


def job_s(c):
    N, seed, rho, a = c
    r = S.base_row(N, seed, rho, autonomy=a)
    inst, kw = make_s(N, seed, rho, a)
    r.update(off_frac=float(1 - inst.avail[:, :R.T_SCORE].mean()), load_mW=float(inst.load.mean() * 1e3))
    run_arms(r, inst, S.cheap_arms(inst, kw, seed, S.FAST))
    return r


def job_idev2(c):
    N, seed, rho = c
    r = S.base_row(N, seed, rho)
    inst, kw = make(N, seed, rho)
    arms = {"lyap0": S.cheap_arms(inst, kw, seed, ("lyap0",))["lyap0"]}
    for m, vals in GRID_EXT.items():
        for v in vals:
            arms[f"{m}@{v}"] = S.cheap_arms(inst, kw, seed, (m,), {m: v})[m]
    run_arms(r, inst, arms)
    return r


def chosen2():
    import numpy as np
    old = {(r["N"], r["seed"], r["rho_net"]): r for r in map(json.loads, open(os.path.join(S3, "idev.jsonl")))}
    new = {(r["N"], r["seed"], r["rho_net"]): r for r in map(json.loads, open(os.path.join(HERE, "idev2.jsonl")))}
    assert len(old) == 40 and set(old) == set(new), "idev2 不全或与 idev 键不同"
    assert all(new[k]["res"]["lyap0"]["J"] == old[k]["res"]["lyap0"]["J"] for k in old), "idev2 与 idev 实例不同(lyap0 J 不等)"
    out = {}
    for m in ENDPT:
        _, vals0, dflt = S.GRID[m]
        vals = list(vals0) + list(GRID_EXT[m])
        ok = [v for v in vals if all(f"{m}@{v}" in old[k]["res"] or f"{m}@{v}" in new[k]["res"] for k in old)]
        assert dflt in ok, (m, "默认档出错")
        J = lambda v, k: (old[k]["res"].get(f"{m}@{v}") or new[k]["res"][f"{m}@{v}"])["J"]
        mj = {v: float(np.mean([J(v, k) for k in old])) for v in ok}
        best = min(mj.values())
        ch = dflt if mj[dflt] - best <= 1e-12 else min(ok, key=lambda v: (mj[v], v != dflt))
        ext = sorted(GRID_EXT[m] + tuple(vals0))
        out[m] = dict(mean_J={str(k): v for k, v in mj.items()}, chosen=ch, chosen_supp3=json.load(open(os.path.join(S3, "i_chosen.json")))[m]["chosen"],
                      at_new_endpoint=bool(ch in (ext[0], ext[-1])), err_excluded=[v for v in vals if v not in ok])
    return out


def job_itest2(c):
    N, seed, rho, cfg = c
    r = S.base_row(N, seed, rho, cfg=cfg)
    inst, kw = make(N, seed, rho)
    run_arms(r, inst, S.cheap_arms(inst, kw, seed, ("lyap0",) + tuple(cfg), cfg))
    return r


if __name__ == "__main__":
    stage, nproc = sys.argv[1], int(sys.argv[2])
    out = os.path.join(HERE, f"{stage}.jsonl")
    k3 = lambda d: (d["N"], d["seed"], d["rho_net"]) if isinstance(d, dict) else tuple(d[:3])
    if stage == "s":
        k4 = lambda d: (d["N"], d["seed"], d["rho_net"], d["autonomy"]) if isinstance(d, dict) else tuple(d)
        drive(out, [(N, s, rho, a) for a in AUTONOMY for s in TEST for N, _, _ in CASES for rho in RHOS], job_s, k4, nproc)
    elif stage == "idev2":
        drive(out, [(N, s, rho) for s in DEV for N, _, _ in CASES for rho in RHOS], job_idev2, k3, nproc)
    elif stage == "itest2":
        ch = chosen2()
        json.dump(ch, open(os.path.join(HERE, "i2_chosen.json"), "w"), indent=1)
        cfg = {m: v["chosen"] for m, v in ch.items() if v["chosen"] != v["chosen_supp3"]}
        print("选中值相对 supp3 有变:", cfg, flush=True)
        if cfg:
            drive(out, [(N, s, rho, cfg) for s in TEST for N, _, _ in CASES for rho in RHOS], job_itest2, k3, nproc)
    else:
        raise SystemExit(stage)
