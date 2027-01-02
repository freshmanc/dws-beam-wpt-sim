"""N=16 K=40 只估用时:沿原贪心轨迹前 400 个时隙,只计时,不出 J。"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from slot_solver import *
import policies as P
from config import make_cfg
from instance import prepare
from world import Run
orig = P._greedy_slot
class Stop(Exception): pass
for seed, rho in ((91000, .9), (91003, 1.2)):
    inst, dec, ctx, *_ = prepare(16, 40, 2, seed, rho, make_cfg(rect="xiaoA")); ts = []; nd = []; bad = [0]; ts_m = []
    def w(i, t, prev, Wp, room, dt, rs, sa=True):
        if len(ts) >= 400: raise Stop()
        a = time.perf_counter(); s = make_slot(i, t, prev, Wp, room, dt, rs, ctx.rect); _, _, n, ok = solve_bnb(s, 20_000_000); ts.append(time.perf_counter() - a); nd.append(n); bad[0] += (not ok)
        if len(ts) % 80 == 1: a = time.perf_counter(); solve_milp(s, tl=60); ts_m.append(time.perf_counter() - a)
        return orig(i, t, prev, Wp, room, dt, rs, sa)
    P._greedy_slot = w
    try: P.pdws(dec, Run(inst, dec, ctx), **P.PDWS_SPECS["pdws"])
    except Stop: pass
    finally: P._greedy_slot = orig
    x = np.array(ts) * 1e3; print("N16", seed, rho, "时隙", len(x), "ms 均/中/最大 %.3f %.3f %.2f" % (x.mean(), np.median(x), x.max()), "节点最大", max(nd), "未证完", bad[0], "整数规划 s", [round(v, 2) for v in ts_m], flush=True)
