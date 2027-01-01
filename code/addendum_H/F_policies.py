"""addendum_F/F_policies.py —— 预注册补充 F 的新方法(规则 §3):SoC-0.2 和 Greedy-P 打分时把溢出也算上。
Greedy 的溢出版直接用 add_policies.greedy_x(spill_aware=True),不在这里另写。
主循环和 add_policies.soc_rule_x、gpred_x 相同,只改两处:得分按这束波送到全部节点的电求和;指派后从剩余容量里扣掉送到各节点的电。
  soc_s  :S01–S58 全部参数;缺省参数须与冻结的 soc_rule(spill_aware=True) 逐位相同(§8 第 1 项)。
  gpred_s:R 两种写法 D、B;紧迫度 U1–U5;归一 abs、load。
spill 参数缺省就是冻结的 sim.spill_at;只有 §8 第 2 项检查会换成“非对准项置零”的版本。结算始终走 run.energy,不受它影响。"""
from __future__ import annotations

import numpy as np

import add_policies as AP  # noqa: F401  (它负责把 sim_v2 放进 sys.path)
import sim
from policies import _frac


def soc_s(dec, run, band=0.2, q=0, norm="abs", spill=None):
    """SoC-0.2-S:候选只看对准目标可收能量 > 1e-12;候选里取电量最低一档;档内选 Σ_k eff[n,j,k]·max(1−soc_k,0.001)^q·norm_k 最大的 j。"""
    assert norm in ("abs", "load") and q >= 0 and band >= 0
    spill = spill or sim.spill_at
    inst = dec
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    sched = -np.ones((T, N), dtype=int)
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        b = run.belief(); cons = run.cons()
        if inst.on[t]:
            if run.decide_now(t):
                soc = b / inst.cap
                room = inst.cap - b + cons * dt
                frac = _frac(prev, K, rho)
                e = inst.P[:, :, t] * dt * frac
                e3 = spill(inst, t) * dt * frac[:, :, None]            # (n, 对准 j, 收到的 k)
                u = np.maximum(1.0 - soc, 0.001) ** q if q != 0 else None
                for n in range(N):
                    left = np.maximum(room - e_in, 0.0)
                    cand = np.minimum(e[n], left) > 1e-12
                    if not cand.any():
                        continue
                    tier = cand & (soc <= soc[cand].min() + band)
                    x = np.minimum(e3[n], left[None, :])
                    if norm == "load":
                        x = x / (inst.load * dt)[None, :]
                    if u is not None:
                        x = x * u[None, :]
                    k = int(np.argmax(np.where(tier, x.sum(axis=1), -1.0)))
                    sched[t, n] = k
                    e_in += e3[n, k]
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched


def gp_urgency(u, h, soc):
    """h = 剩余电量还能撑几秒。U1–U4 的算式与 gpred_x 相同;U5 = Greedy 选中的形式。"""
    if u == "U1":
        return 1.0 / (h + 1.0)
    if u == "U2":
        return (1.0 + h / 30.0) ** (-1.0)
    if u == "U3":
        return (1.0 + h / 100.0) ** (-2.0)
    if u == "U4":
        return np.maximum(1.0 - soc, 0.001)
    assert u == "U5", u
    return (1.0 + h / 300.0) ** (-4.0)


def gpred_s(dec, run, fut_tab, a=1.0, u="U1", R="D", norm="abs", spill=None):
    """Greedy-P-S:选 Σ_k w_k·norm_k·R^a·eff[n,j,k] 最大的 (n,j)。
    R="D":P[n,k]/fut_k(n 直接对准 k 时的当前功率);R="B":Ps[n,j,k]/fut_k(这一束波实际给 k 的功率)。都不乘切换折扣。"""
    assert R in ("D", "B") and norm in ("abs", "load") and a > 0
    spill = spill or sim.spill_at
    inst = dec
    assert getattr(inst, "_refined", 1) == 1, "预测贪心不支持 dt=0.5(预测器按 1 s 步长)"
    assert getattr(inst, "stop_mode", "legacy") != "legacy"
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    sched = -np.ones((T, N), dtype=int)
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        bd = run.belief(); cons = run.cons()
        if inst.on[t]:
            if run.decide_now(t):
                fut = np.maximum(fut_tab[t], 1e-15)
                w = gp_urgency(u, bd / inst.load / dt, bd / inst.cap)
                if norm == "load":
                    w = w / (inst.load * dt)
                room = inst.cap - bd + cons * dt
                frac = _frac(prev, K, rho)
                S = spill(inst, t)
                e3 = S * dt * frac[:, :, None]
                pw = inst.P[:, :, t][:, None, :] if R == "D" else S     # D:(N,1,K);B:(N,K,K)
                gain = w * pw / fut if a == 1 else w * (pw / fut) ** a
                free = np.ones(N, dtype=bool)
                while free.any():
                    val = (gain * np.minimum(e3, np.maximum(room - e_in, 0.0)[None, None, :])).sum(axis=2)
                    val[~free] = -1.0
                    n, k = np.unravel_index(np.argmax(val), val.shape)
                    if val[n, k] <= 0:
                        break
                    sched[t, n] = k
                    e_in += e3[n, k]
                    free[n] = False
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched
