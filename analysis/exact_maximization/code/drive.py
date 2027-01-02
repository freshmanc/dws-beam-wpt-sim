"""闭环驱动。用法:python drive.py SEED RHO RECT(lin|xiaoA) MODE OUTDIR [SECONDS 上限] [NMAX 只跑前 n 个决策时隙,测时用]
MODE: frozen(直接调未包装 pdws) | greedy(新驱动 + 原 _greedy_slot) | gtrue(贪心,真实曲线估值) | bnb(精确) | milp(分段整数规划) | 
      chk(轨迹由原贪心走,逐时隙另求 bnb 与 milp 最优值作比较)
只在运行时把 policies._greedy_slot 换成注入函数;policies.py 文件不改。"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, hashlib
import numpy as np
from slot_solver import *
import policies as P
from config import make_cfg
from instance import prepare
from world import Run, settle
from provenance import code_manifest


class Stop(Exception):
    pass


def main(seed, rho, rect, mode, outdir, tmax=7200.0, nmax=10**9, N=9, K=20, sc=1):
    assert 91000 <= seed <= 91003, "只许开发种子 91000–91003"
    cfg = make_cfg() if rect == "lin" else make_cfg(rect=rect)
    inst, dec, ctx, *_ = prepare(N, K, sc, seed, rho, cfg)
    orig = P._greedy_slot; rc = ctx.rect; rec = []; t0 = time.time()

    def inject(inst_, t, prev, Wp, room, dt, rs, spill_aware=True):
        if len(rec) >= nmax or time.time() - t0 > tmax: raise Stop()
        assert spill_aware
        g = None
        if mode == "greedy":
            a = time.perf_counter(); row = orig(inst_, t, prev, Wp, room, dt, rs); rec.append(dict(t=t, s=time.perf_counter() - a)); return row
        a = time.perf_counter(); s = make_slot(inst_, t, prev, Wp, room, dt, rs, rc); d = dict(t=t)
        if mode == "gtrue":
            row = greedy_true(s); d["s"] = time.perf_counter() - a
        elif mode == "bnb":
            row, v, d["nodes"], ok = solve_bnb(s); d["s"] = time.perf_counter() - a; assert ok; d["opt"] = s.F(row)
            assert abs(v - d["opt"]) <= 1e-9 * max(v, 1e-12), (v, d["opt"])
        elif mode == "milp":
            row, d["ub"], d["st"], d["nseg"] = solve_milp(s); d["s"] = time.perf_counter() - a; d["val"] = s.F(row)
        elif mode == "chk":
            row = orig(inst_, t, prev, Wp, room, dt, rs)
            rb, _, d["nodes"], ok = solve_bnb(s); assert ok; d["s"] = time.perf_counter() - a; d["opt"] = s.F(rb)
            if not os.environ.get("NO_MILP"): a = time.perf_counter(); rm, d["ub"], d["st"], _ = solve_milp(s, gap=(1e-10 if rc is None else MIP_GAP)); d["s_milp"] = time.perf_counter() - a; d["val"] = s.F(rm)
        if mode in ("bnb", "milp", "chk"):                                   # 同一时隙状态下的贪心值(不计入用时)
            rg = row if mode == "chk" else orig(inst_, t, prev, Wp, room, dt, rs)
            d["g"] = s.F(rg); d["gt"] = s.F(greedy_true(s)); d["same"] = bool(np.array_equal(rg, row))
            pos = Wp > 0; d["margin"] = float((room - em)[pos].min()) if pos.any() else None
        rec.append(d); return np.asarray(row, dtype=int)

    em = P.emax_geo(inst, ctx)
    res = dict(seed=seed, rho=rho, rect=rect, mode=mode, N=N, K=K, code_sha=code_manifest()[0], rho_sw=ctx.rho_sw, full=False)
    diag = {}; run = Run(inst, dec, ctx)
    if mode != "frozen": P._greedy_slot = inject
    try:
        sched = P.pdws(dec, run, diag=diag, **P.PDWS_SPECS["pdws"]); res["full"] = True
    except Stop:
        sched = None
    finally:
        P._greedy_slot = orig
    res["wall"] = time.time() - t0
    if sched is not None:
        o = settle(inst, dec, sched, ctx); lv = run.truth.result(); res["live_eq_replay"] = (lv["U"] == o["U"] and lv["J"] == o["J"])
        res.update(J=o["J"], U=o["U"], U_mean=o["U_mean"], U_max=o["U_max"], e_deliv=o["e_deliv"], m=o,
                   sched_sha=hashlib.sha1(np.ascontiguousarray(sched).tobytes()).hexdigest(), n_idle=int((sched[:3600] < 0).sum()),
                   n_switch=int((sched[1:3600] != sched[:3599]).sum()))
        np.save(os.path.join(outdir, f"sched_{rect}_{seed}_{mode}.npy"), sched)
    res["diag"] = diag; res["rec"] = rec
    json.dump(res, open(os.path.join(outdir, f"{rect}_{seed}_{mode}{'' if sched is not None else '_partial'}.json"), "w"), default=float)
    s = np.array([r["s"] for r in rec]) if rec else np.zeros(1)
    print(seed, rho, rect, mode, "full", res["full"], "n", len(rec), "J", res.get("J"), "mean/med/max s", s.mean(), np.median(s), s.max(), "wall", round(res["wall"], 1), "viol", diag.get("viol"), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), float(a[2]), a[3], a[4], a[5], *( [float(a[6])] if len(a) > 6 else []), *([int(a[7])] if len(a) > 7 else []))
