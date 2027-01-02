"""N=9 完整子问题:独立 C 穷举(全部组合)vs 分支定界。每个开发实例沿原贪心轨迹取每隔 100 秒一个时隙(最优值为 0 的跳过)。"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from slot_solver import *
import policies as P
from config import make_cfg
from instance import prepare
from world import Run
E = ctypes.CDLL(os.path.join(HERE, "fullenum.so")); E.enumerate_all.restype = ctypes.c_longlong
D = ctypes.c_double; pt = lambda x, ty: x.ctypes.data_as(ctypes.POINTER(ty)); orig = P._greedy_slot
seed, rho = int(sys.argv[1]), float(sys.argv[2])
inst, dec, ctx, *_ = prepare(9, 20, 1, seed, rho, make_cfg(rect="xiaoA")); want = list(range(50, 3900, 100)); L = []
def w(i, t, prev, Wp, room, dt, rs, sa=True):
    if t in want and (Wp > 0).any(): L.append((t, make_slot(i, t, prev.copy(), Wp.copy(), room.copy(), dt, rs, ctx.rect)))
    return orig(i, t, prev, Wp, room, dt, rs, sa)
P._greedy_slot = w
P.pdws(dec, Run(inst, dec, ctx), **P.PDWS_SPECS["pdws"])
c, a, _ = curve(ctx.rect)
for t, s in L:
    q = np.flatnonzero(s.Wp > 0); R = np.ascontiguousarray(s.R[:, :, q]); st = np.ascontiguousarray(s.stay, dtype=np.int32); rc = np.ascontiguousarray((R > 0).any(axis=2), dtype=np.int32)
    b = D(); a0 = time.time()
    n = E.enumerate_all(9, 20, len(q), pt(R, D), pt(st, ctypes.c_int), pt(np.ascontiguousarray(s.Wp[q]), D), pt(np.ascontiguousarray(s.room[q]), D), D(ctx.rect["eta_max"]), D(c), D(a), D(ctx.rect["m_w"]), D(s.rho), D(s.dt), pt(rc, ctypes.c_int), ctypes.byref(b))
    rb, _, nn, ok = solve_bnb(s); v = s.F(rb)
    if b.value == 0 and v == 0: continue
    print(seed, t, "组合", n, "穷举", b.value, "分支定界", v, "相对差 %.1e" % ((b.value - v) / b.value), "搜索节点", nn, ok, "穷举 s", round(time.time() - a0, 1), flush=True)
