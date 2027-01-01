"""addendum_G/G_policies.py —— 预注册补充 G 的可调 Fluid-RS(规则 §3,Fluid-RS-X)。
线性规划本身直接调冻结的 policies._fluid_lp / _fluid_lp_spill;份额的算法、得分、并列取法照冻结的 policies.fluid_lp(resolve=True)。
c=0.5、M=4、m=1、L=0、D=0、B0、Q=10^6 时须与冻结的 fluid_rs 逐位相同,只把 L 改成 1 时与 fluid_rs_s 逐位相同(§8 第 1 项)。
M 只决定传进来的占用估计 occ,这里只拿它做共用表的键。
lp:同一个实例里各组参数共用的线性规划解,键 = (L, c, M, 停机组合);同一输入解出来逐位相同,所以只省时间、不改结果。
只给 §8 检查用、正式运行不许用的三个口子:spill(换掉溢出张量)、extra=False(s' 的附加项置零)、B="Bpos"(只留能收到 > 1e-12 的候选)。
结算始终走 run.energy,不受它们影响。"""
from __future__ import annotations

import numpy as np

import add_policies as AP  # noqa: F401  (它负责把 sim_v2 放进 sys.path)
import sim
import policies as P


def extra_income(x, S, Pc, occ):
    """规则 §3 第 4 条 s' 的附加项:Σ_{n,k≠j,c} x[n,k,c]·Σ_{c'} occ[j,c']·min(1, S[n,c,c']/Pc[n,c']),Pc=0 的项取 0。返回 (K,)。"""
    W = np.minimum(1.0, np.divide(S, Pc[:, None, :], out=np.zeros_like(S), where=Pc[:, None, :] > 0))
    g = np.einsum("ncd,jd->ncj", W, occ)                          # n 照格 c 时,j 平均抵扣几份
    z = np.einsum("nkc,ncj->kj", x, g)
    np.fill_diagonal(z, 0.0)
    return z.sum(axis=0)


class Shares:
    """shares(av) → (每个节点每秒入账 s_k 或 s'_k, 有没有份额 ok[n, 格])。s_k、ok 的算式与冻结 fluid_lp 的 resolve=True 相同。"""

    def __init__(self, inst, occ, c, M, L, D, lp, extra=True):
        C = occ.shape[1]
        assert C == int(np.ceil(sim.LOOP_LEN / c)), "占用估计的格数和格宽不配"
        self.inst, self.occ, self.L, self.prime, self.lp = inst, occ, L, bool(L and D and extra), lp
        self.key = (int(L), float(c), int(M))
        centers = sim.arc_to_xy((np.arange(C) + 0.5) * c)
        self.Pc = sim.rx_power(inst.tx, centers)
        self.S = None
        if L:
            import beam
            self.S = beam.spill_matrix(inst.tx, centers, inst.nel, inst.spill_eps)
        self.done = {}

    def x(self, av):
        k = (*self.key, av.tobytes())
        if k not in self.lp:
            aa = av.astype(float)
            self.lp[k] = P._fluid_lp_spill(self.Pc * aa[:, None], self.S, self.inst.load, self.occ, aa) if self.L else P._fluid_lp(self.Pc, self.inst.load, self.occ, aa)
        return self.lp[k]

    def __call__(self, av):
        k = av.tobytes()
        if k not in self.done:
            x = self.x(av)
            s = x.sum(axis=(0, 2))
            if self.prime:
                s = s + extra_income(x, self.S, self.Pc, self.occ)
            self.done[k] = (s, x.sum(axis=1) > 1e-12)
        return self.done[k]


def fluid_x(dec, run, occ, c=0.5, M=4, m=1, L=0, D=0, B="B0", b=None, beta=None, Q=1e6, lp=None, spill=None, extra=True):
    assert B in ("B0", "B1", "B2", "B3", "Bpos") and (b is not None) == (B == "B2") and (beta is not None) == (B == "B3")
    assert L in (0, 1) and D in (0, 1) and m >= 0 and Q >= 0
    inst = dec
    assert getattr(inst, "_refined", 1) == 1 and run.ctx.hold <= 1, "只支持 dt=1"
    spill = spill or sim.spill_at
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    shares = Shares(inst, occ, c, M, L, D, {} if lp is None else lp, extra)
    cells = P._cells(inst.arc, c)
    sched = -np.ones((T, N), dtype=int)
    debt = np.zeros(K); cur = np.full(N, -1)                      # cur:现任目标,停机时隙保留
    prev = np.full(N, -2, dtype=int)                              # 上一时隙的指派,只用来算切换折扣,口径同 F_policies.soc_s
    for t in range(T):
        av = inst.avail[:, t] if inst.avail is not None else np.ones(N, bool)
        sk, ok = shares(av)
        debt += sk
        e_in = np.zeros(K)
        if inst.on[t]:
            ct = cells[:, t]
            S = spill(inst, t) if D or B != "B0" else None
            if B != "B0":
                bel = run.belief()
                soc = bel / inst.cap
                room = inst.cap - bel + run.cons() * dt
                e3 = S * dt * P._frac(prev, K, rho)[:, :, None]
            for n in range(N):
                if not av[n]:
                    cur[n] = -1; continue
                p = inst.P[n, :, t]
                cand = p > 0
                if B != "B0":
                    own = np.diagonal(e3[n])
                    got = np.minimum(own, np.maximum(room - e_in, 0.0))
                    pos = cand & (got > 1e-12)
                    if B == "B1":
                        half = cand & (got >= 0.5 * own)
                        cand = half if half.any() else pos
                    else:
                        cand = pos
                        if B == "B2" and cand.any():
                            cand = cand & (soc <= soc[cand].min() + b)
                if not cand.any():
                    cur[n] = -1; continue
                w = debt - np.where(ok[n, ct], 0.0, Q)
                if B == "B3":
                    w = w + beta * (1.0 - soc)
                score = np.where(cand, w, -np.inf)
                k = int(np.argmax(score))
                if cur[n] >= 0 and cand[cur[n]] and score[cur[n]] >= score[k] - m:
                    k = int(cur[n])
                sched[t, n] = k; debt[k] -= 1.0; cur[n] = k
                if D:
                    j = np.flatnonzero((p > 0) & (S[n, k] > 0))
                    j = j[j != k]
                    debt[j] -= np.minimum(1.0, S[n, k, j] / p[j])
                if B != "B0":
                    e_in += e3[n, k]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched
