"""sim_v2/exact.py —— 小实例全知最优(R25)与全知 LP 松弛下界。
求解核心 milp_core.optimal 是前期冻结代码里全知最优求解函数的逐语句提取(与结算同口径:溢出、按区停、切换、储能截断、缺电)。

- solve(inst, ctx, T_score, relax=False, tl, gap, lam):截取前 T_score 秒建整窗问题;目标 J=(1−λ)·mean U + λ·max U,λ 为参数。
  relax=False:整数最优(R25,scipy milp);relax=True:LP 松弛(同一模型矩阵,linprog 的 HiGHS 内点法),是同口径下任何调度 J 的下界。
  整数解应再用 world.settle 结算一遍核对。
- relax_lp(inst, ctx, T_score, lam, cap_inf=False):全知 LP 松弛下界;cap_inf=True 时再去掉储能上限(C→∞,b0 不变),
  这是比 relax=True 更松、但仍然有效的下界(去掉约束只会让最优值更小)。
  审查 M7:原来的 cap_scale=0(“无储能”)是给问题加约束,得到的不是下界,已删除;论文里不得把任何“加约束”的解叫下界。
只支持 dt=1、线性整流、理想节点、无观测层/位置误差/阵元误差/增益失配(断言)。"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

import _paths  # noqa: F401
import sim
import milp_core


def _check(ctx):
    c = ctx.cfg
    assert ctx.dt == 1.0 and ctx.hold == 1, "exact 只支持 dt=1"
    assert ctx.rect is None, "exact 只支持线性整流(MILP 是线性能量模型)"
    assert c["node"] is None and c["obs"] is None and c["pos_sigma"] == 0 and c["arr"] is None and c["gerr_db"] == 0, "exact 只支持理想世界"
    assert c["eps_settle"] is None or c["eps_settle"] == c["eps_sched"]


def solve(inst, ctx, T_score, relax=False, tl=14400.0, gap=1e-4, lam=None, cap_inf=False):
    _check(ctx)
    lam = ctx.lam if lam is None else float(lam)
    TS = int(T_score)
    tr = dataclasses.replace(inst, T=TS, pos=inst.pos[:, :TS], P=inst.P[:, :, :TS], on=inst.on[:TS], avail=inst.avail[:, :TS],
                             arc=inst.arc[:, :TS], present=inst.present[:TS])
    if cap_inf:
        assert relax, "去掉储能上限只用于松弛下界"
        tr = dataclasses.replace(tr, cap=np.full(inst.K, 1e12))
    t0 = time.time()
    Ps = np.zeros((tr.N, tr.K, tr.K, TS))
    for t in range(TS):
        Ps[..., t] = sim.spill_at(tr, t)
    win = dict(demand_full=tr.load * sim.DT * TS, prior=np.zeros(tr.K), term=False, P_spill=Ps)
    build = time.time() - t0
    old = milp_core.LAMBDA_FAIR
    milp_core.LAMBDA_FAIR = lam
    try:
        if not relax:
            t1 = time.time()
            sched, info = milp_core.optimal(tr, time_limit=tl, relax=False, gap=gap, window=win)
            info["solve_sec"] = time.time() - t1
        else:                                                  # LP 松弛:取出同一模型的矩阵,用 HiGHS 内点法(linprog highs-ipm)解
            import scipy.sparse as sp
            from scipy.optimize import linprog
            win["return_lp"] = True
            _, M = milp_core.optimal(tr, relax=True, window=win)
            c, A, lo, hi, lb, ub = M["c"], M["A"].tocsr(), M["lo"], M["hi"], M["lb"], M["ub"]
            eq = lo == hi; ubr = (~eq) & np.isfinite(hi); lbr = (~eq) & np.isfinite(lo)
            build = time.time() - t0
            t1 = time.time()
            res = linprog(c, A_ub=sp.vstack([A[ubr], -A[lbr]]).tocsr(), b_ub=np.concatenate([hi[ubr], -lo[lbr]]), A_eq=A[eq], b_eq=hi[eq],
                          bounds=np.column_stack([lb, ub]), method="highs-ipm", options=dict(time_limit=tl, disp=False))
            sched = None
            info = dict(obj=(float(res.fun) if res.x is not None and res.status == 0 else None), status=int(res.status), msg=str(res.message),
                        has_x=res.x is not None, nx=M["nx"], solve_sec=time.time() - t1)
    finally:
        milp_core.LAMBDA_FAIR = old
    info.update(build_sec=build, lam=lam, relax=relax, cap_inf=cap_inf)
    return sched, info


def relax_lp(inst, ctx, T_score, lam=None, cap_inf=False, tl=14400.0):
    """全知 LP 松弛下界(见文件头)。返回 (下界 J, info)。"""
    _, info = solve(inst, ctx, T_score, relax=True, tl=tl, lam=lam, cap_inf=cap_inf)
    return info.get("obj"), info
