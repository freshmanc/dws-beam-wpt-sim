"""每时隙子问题的精确求解(新模块,不改 sim_v2 任何文件)。

F_t 表达式(与补充材料 eq:s-F 及非线性 ε 的定义一致,也与 policies.pdws / world.rect_energy 的量一致):
  F_t(a) = Σ_k Wp_k · min{ ε_k(a), room_k }
  ε_k(a) = dt·[ρ_sw f(p_stay,k) + (1−ρ_sw) f(p_all,k)]
  p_all,k  = Σ_{n: a_n≠空闲} R[n,a_n,k];p_stay,k = 只对 a_n = a_n(t−1)(或 prev=−2,首次免付)的 n 求和
  R = sim.spill_at(dec,t)/η:射频功率,含溢出、按区停机、扫描角不可达置 0
  Wp = W⁺,room = C − b̃ + d(影子余量),都由 pdws 原样传入
线性时 f(p)=η p,F_t 就是 _greedy_slot 所最大化的式子。
"""
import ctypes, math, os, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "..", "..", "..", "code", "sim_v2")
import sys
if WORK not in sys.path:
    sys.path.insert(0, WORK)
import _paths  # noqa
import sim
from world import rect_out, rect_energy

EPS = 0.01          # 分段误差(事先定)
MIP_GAP = 1e-4      # 整数规划停止误差(事先定);先验 β = (1−MIP_GAP)/(1+EPS)
PRESOLVE = False    # HiGHS 预处理在小实例对拍中返回过错误的“最优”与错误上界(400 例里 2 例),故关闭
BNB_TOL = 1e-12     # 分支定界剪枝的相对容差

_lib = ctypes.CDLL(os.path.join(HERE, "bnb.so"))
_lib.solve.restype = ctypes.c_longlong


class Slot:
    """一个时隙的子问题。"""
    def __init__(self, R, stay, Wp, room, rho, dt, rect):
        self.R, self.stay, self.Wp, self.room, self.rho, self.dt, self.rect = R, stay, Wp, room, rho, dt, rect
        self.N, self.J, self.K = R.shape

    def f(self, p):
        return sim.ETA * np.asarray(p, float) if self.rect is None else rect_out(np.asarray(p, float), self.rect)

    def eps_k(self, row):
        pa = np.zeros(self.K); ps = np.zeros(self.K)
        for n, j in enumerate(row):
            if j >= 0:
                pa += self.R[n, j]
                if self.stay[n, j]:
                    ps += self.R[n, j]
        if self.rect is None:
            return self.dt * (self.rho * self.f(ps) + (1 - self.rho) * self.f(pa))
        return rect_energy(pa, ps, self.rect, self.dt, self.rho)

    def F(self, row):
        return float((self.Wp * np.minimum(self.eps_k(row), self.room)).sum())


def make_slot(inst, t, prev, Wp, room, dt, rho, rect):
    R = sim.spill_at(inst, t) / sim.ETA
    stay = (prev[:, None] == np.arange(inst.K)[None, :]) | (prev[:, None] == -2)
    return Slot(R, stay, Wp, room, rho, dt, rect)


def curve(r):
    """(c[W], a, 封顶点 pcap[W]):f = η_max p/(1+(c/p)^a),封顶 m。"""
    a = 10 * r["s"] / math.log(10.0); c = 1e-3 * 10 ** (r["p_half_dbm"] / 10)
    lo, hi = 1e-6, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid * r["eta_max"] / (1 + (c / mid) ** a) >= r["m_w"]: hi = mid
        else: lo = mid
    return c, a, hi


def solve_bnb(s, maxn=2_000_000_000):
    """返回 (row, 值, 搜索节点数, 是否证到最优)。"""
    P = np.flatnonzero(s.Wp > 0)
    row = -np.ones(s.N, dtype=np.int32)
    if len(P) == 0:
        return row.astype(int), 0.0, 0, True
    R = np.ascontiguousarray(s.R[:, :, P], dtype=np.float64); st = np.ascontiguousarray(s.stay, dtype=np.int32)
    W = np.ascontiguousarray(s.Wp[P]); rm = np.ascontiguousarray(s.room[P])
    c = a = m = em = pc = 0.0
    if s.rect is not None:
        assert 10 * s.rect["s"] / math.log(10.0) < 1                      # a<1:封顶前凸,割线上界成立
        c, a, pc = curve(s.rect); m = s.rect["m_w"]; em = s.rect["eta_max"]
    D = ctypes.c_double; p = lambda x, ty: x.ctypes.data_as(ctypes.POINTER(ty)); v = D()
    nn = _lib.solve(s.N, s.J, len(P), p(R, D), p(st, ctypes.c_int), p(W, D), p(rm, D), int(s.rect is None), D(sim.ETA), D(em), D(c), D(a), D(m), D(pc),
                    D(s.rho), D(s.dt), D(BNB_TOL), ctypes.c_longlong(maxn), p(row, ctypes.c_int), ctypes.byref(v))
    return row.astype(int), v.value, abs(nn), nn >= 0


def breakpoints(f, r, lo, hi, eps):
    """[lo,hi] 上的折线 f̂,f ≤ f̂ ≤ (1+eps) f;返回 [(p0,p1,α,β)]。封顶前凸,弦在曲线上方;逐段取到最长(二分)。封顶后用常数段。"""
    if r is None:
        return [(lo, hi, 0.0, sim.ETA)]
    _, _, pc = curve(r); seg = []; p0 = lo; top = min(hi, pc)
    def chord(p0, p1):
        b = (f(p1) - f(p0)) / (p1 - p0); return f(p0) - b * p0, b
    def ok(p1):
        al, be = chord(p0, p1); x = np.geomspace(p0, p1, 60); return float(np.max((al + be * x) / f(x))) <= 1 + 0.995 * eps
    while p0 < top * (1 - 1e-12):
        if ok(top): p1 = top
        else:
            a, b = p0 * (1 + 1e-9), top
            for _ in range(45):
                mid = 0.5 * (a + b); a, b = (mid, b) if ok(mid) else (a, mid)
            p1 = a
        seg.append((p0, p1) + chord(p0, p1)); p0 = p1
    if hi > pc: seg.append((max(pc, lo), hi, r["m_w"], 0.0))
    if not seg: seg = [(lo, hi * (1 + 1e-9), float(f(hi)), 0.0)]
    return seg


_seg_cache = {}
def solve_milp(s, eps=EPS, gap=MIP_GAP, tl=600.0):
    """带选段 0/1 变量的分段线性整数规划。低功率段:每个节点、每条曲线的首个分段点放在本时隙该节点可能的最小正输入(低功率段写法),
    更低的正输入不会出现,输入为 0 时不选段、输出 0。返回 (row, F̂ 的上界 ub≥max F, 状态, 段变量数)。"""
    U = 1e3                                                               # mW / mJ
    P = np.flatnonzero(s.Wp > 0); row0 = -np.ones(s.N, dtype=int)
    if len(P) == 0: return row0, 0.0, 0, 0
    val = (s.R[:, :, P] > 0).any(axis=2)
    pairs = np.argwhere(val)
    if len(pairs) == 0: return row0, 0.0, 0, 0
    nx = len(pairs); wm = s.Wp.max()
    r_, c_, v_ = [], [], []; lo, hi = [], []; cost = [0.0] * nx; integ = [1] * nx; vlo = [0.0] * nx; vhi = [1.0] * nx; nrow = 0
    def add(cs, vs, l, h):
        nonlocal nrow
        r_.extend([nrow] * len(cs)); c_.extend(cs); v_.extend(vs); lo.append(l); hi.append(h); nrow += 1
    def var(obj, it, l, h):
        cost.append(obj); integ.append(it); vlo.append(l); vhi.append(h); return len(cost) - 1
    for n in range(s.N):
        ix = np.flatnonzero(pairs[:, 0] == n)
        if len(ix): add(list(ix), [1.0] * len(ix), -np.inf, 1.0)
    st = s.stay[pairs[:, 0], pairs[:, 1]]; nseg = 0
    for k in P:
        rk = s.R[pairs[:, 0], pairs[:, 1], k]
        ycs, yvs = [], []
        for w, mask in ((1 - s.rho, rk > 0), (s.rho, (rk > 0) & st)):
            ix = np.flatnonzero(mask)
            if len(ix) == 0: continue
            pmin = float(rk[ix].min()); pmax = sum(float(rk[ix][pairs[ix, 0] == n].max()) for n in set(pairs[ix, 0]))
            segs = breakpoints(s.f, s.rect, pmin, max(pmax, pmin) * (1 + 1e-9), eps)
            ds, qs = [], []
            for (p0, p1, al, be) in segs:
                d = var(0.0, 1, 0.0, 1.0); q = var(0.0, 0, 0.0, p1 * U); ds.append(d); qs.append(q)
                add([q, d], [1.0, -p1 * U], -np.inf, 0.0); add([q, d], [1.0, -p0 * U], 0.0, np.inf)
                ycs += [d, q]; yvs += [-w * s.dt * al * U, -w * s.dt * be]
            nseg += len(segs)
            add(ds, [1.0] * len(ds), -np.inf, 1.0)
            add(qs + list(ix), [1.0] * len(qs) + list(-rk[ix] * U), -np.inf, 0.0)      # q ≤ p(f̂ 递增,最优时取等)
        if not ycs: continue
        y = var(-s.Wp[k] / wm, 0, 0.0, max(s.room[k], 0.0) * U)
        add([y] + ycs, [1.0] + yvs, -np.inf, 0.0)
    A = coo_matrix((v_, (r_, c_)), shape=(nrow, len(cost))).tocsr()
    r = milp(np.array(cost), constraints=LinearConstraint(A, lo, hi), integrality=np.array(integ), bounds=Bounds(vlo, vhi),
             options=dict(disp=False, mip_rel_gap=gap, time_limit=tl, presolve=PRESOLVE))
    row = row0.copy()
    if r.x is not None:
        for i, (n, j) in enumerate(pairs):
            if r.x[i] > 0.5: row[n] = j
    db = getattr(r, "mip_dual_bound", None)
    ub = -(db if db is not None and np.isfinite(db) else r.fun) * wm / U
    return row, float(ub), r.status, nseg


def solve_enum(s):
    """穷举 (可达目标+空闲) 的全部组合;只给小实例。"""
    import itertools
    ch = [[-1] + [int(j) for j in np.flatnonzero((s.R[n] > 0).any(axis=1))] for n in range(s.N)]
    best, br, m = 0.0, [-1] * s.N, 0
    for a in itertools.product(*ch):
        v = s.F(a); m += 1
        if v > best: best, br = v, list(a)
    return np.array(br), best, m


def greedy_true(s):
    """与 _greedy_slot 同样逐步挑最大增量,但增量按真实曲线的 F_t 计算。"""
    row = -np.ones(s.N, dtype=int); pa = np.zeros(s.K); ps = np.zeros(s.K); free = np.ones(s.N, bool); cur = 0.0
    while free.any():
        A = pa + s.R; S = ps + s.R * s.stay[:, :, None]
        e = s.dt * (s.rho * s.f(S) + (1 - s.rho) * s.f(A))
        v = (s.Wp * np.minimum(e, s.room)).sum(axis=2) - cur
        v[~free] = -1.0
        v[~(s.R > 0).any(axis=2)] = -1.0
        n, k = np.unravel_index(np.argmax(v), v.shape)
        if v[n, k] <= 1e-15 * max(cur, 1e-300): break
        row[n] = k; pa += s.R[n, k]
        if s.stay[n, k]: ps += s.R[n, k]
        free[n] = False; cur = s.F(row)
    return row
