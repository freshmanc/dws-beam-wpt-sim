"""真实时隙子实例对拍:开发实例 91000–91003(xiaoA),沿原贪心轨迹抽时隙,随机取 4 台发射机、全部 20 个节点,分支定界 vs 穷举。"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from slot_solver import *
import policies as P
from config import make_cfg
from instance import prepare
from world import Run
rng = np.random.default_rng(5); orig = P._greedy_slot; cnt = 0; worst = 0.0; combos = 0
for seed, rho in ((91000, .9), (91001, 1.0), (91002, 1.1), (91003, 1.2)):
    inst, dec, ctx, *_ = prepare(9, 20, 1, seed, rho, make_cfg(rect="xiaoA"))
    def w(i, t, prev, Wp, room, dt, rs, sa=True):
        global cnt, worst, combos
        if t % 78 == 0 and (Wp > 0).any():
            s = make_slot(i, t, prev, Wp, room, dt, rs, ctx.rect); ix = np.sort(rng.choice(9, 4, replace=False))
            s = Slot(s.R[ix], s.stay[ix], Wp, room, rs, dt, ctx.rect)
            _, ve, m = solve_enum(s); rb, vb, _, ok = solve_bnb(s); assert ok
            worst = max(worst, abs(s.F(rb) - ve) / max(ve, 1e-300)); cnt += 1; combos += m
        return orig(i, t, prev, Wp, room, dt, rs, sa)
    P._greedy_slot = w
    try: P.pdws(dec, Run(inst, dec, ctx), **P.PDWS_SPECS["pdws"])
    finally: P._greedy_slot = orig
print("真实时隙子实例", cnt, "个,穷举组合共", combos, ",分支定界 vs 穷举最大相对差 %.2e" % worst)
