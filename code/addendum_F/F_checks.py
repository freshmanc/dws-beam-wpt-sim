"""addendum_F/F_checks.py —— 规则 §8 第 1、2、3 项检查用的代码,正式运行不用。

  soc_s0 / greedy_s0 / gpred_s0:只把打分用的溢出张量非对准项置零,结算仍用真实溢出(§8 第 2 项,供 REG_zero.json 用)。
  loop_soc / loop_greedy / loop_gpred:照规则 §3 的文字单独写的逐项循环版,不用数组运算,不调 F_policies / add_policies 的打分代码。
用法:
  python F_checks.py frozen REG_spill.jsonl REF_frozen.jsonl   两边的排程 sha1、J、U 逐位比对;后者由冻结的 sim_v2/run.py 跑出(§8 第 1 项)
  python F_checks.py loops NPROC      只用开发种子 91000 的短时段,逐个选择比对(§8 第 3 项)
循环版和数组版各自从头跑,各用自己的闭环状态,所以有一个选择不同,后面的电量也会跟着不同。"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
import types
from multiprocessing import Pool

import numpy as np

import F_run as FR                       # 种子保护、缓存、绑核都用它的
import F_policies as FP
import add_policies as AP
import add_log as AL
import sim


# ── §8 第 1 项 ───────────────────────────────────────────────────────────────
FROZEN_PAIRS = [("pdws", "pdws"), ("dws0", "dws0"), ("pdws_ns", "pdws_nospill"), ("S19", "soc02_s"), ("G02", "greedy_s")]


def cmd_frozen(new, ref):
    def rd(p):
        return {(d["label"], d["cfg_hash"], d["N"], d["K"], float(d["sc"]), d["rho_net"], d["seed"]): d for d in map(json.loads, open(p))}
    A, B = rd(new), rd(ref)
    ok = set(A) == set(B) and len(A) == 32 and all(d["code_sha"] == FR.FROZEN_CODE for d in B.values()) and all(d["add_sha"] == FR.add_manifest()[0] for d in A.values())
    print(f"实例:新 {len(A)},冻结 {len(B)},键相同 {set(A) == set(B)}")
    for a, b in FROZEN_PAIRS:
        c = [0, 0, 0, 0]
        for k in A:
            x, y = A[k], B.get(k, dict(sha={}, J={}, U={}))
            if a in x["J"] and b in y["J"]:
                s, j, u = x["sha"][a] == y["sha"][b], x["J"][a] == y["J"][b], x["U"][a] == y["U"][b]
                c[0] += s; c[1] += j; c[2] += u; c[3] += s and j and u
        ok &= c[3] == len(A) == 32
        print(f"{a:8s} 对冻结代码的 {b:13s} 实例 {len(A)}  排程 {c[0]}  J {c[1]}  U {c[2]}  全同 {c[3]}  {'过' if c[3] == len(A) else '不过'}")
    print("对冻结代码:", "全部一致" if ok else "有不一致")
    return ok


# ── §8 第 2 项 ───────────────────────────────────────────────────────────────
def diag_spill(inst, t):
    S = sim.spill_at(inst, t)
    k = np.arange(inst.K)
    Z = np.zeros_like(S)
    Z[:, k, k] = S[:, k, k]
    return Z


def soc_s0(dec, run, **kw):
    return FP.soc_s(dec, run, spill=diag_spill, **kw)


def gpred_s0(dec, run, **kw):
    return FP.gpred_s(dec, run, spill=diag_spill, **kw)


def greedy_s0(dec, run, **kw):
    """greedy_x 没有 spill 参数:只在 add_policies 这一个模块里临时把 sim 换成“spill_at 置零”的替身;
    结算在 world.py 里用它自己的 sim,不受影响。greedy_x 从 sim 只用到 spill_at。"""
    old = AP.sim
    AP.sim = types.SimpleNamespace(spill_at=diag_spill)
    try:
        return AP.greedy_x(dec, run, spill_aware=True, **kw)
    finally:
        AP.sim = old


# ── §8 第 3 项:逐项循环版 ───────────────────────────────────────────────────
def beam_table(inst, t, prev, dt, rho):
    """E[n][j][k]:n 对准 j 时 k 这一秒收到的电,含切换折扣;S[n][j][k]:同一束波给 k 的功率。"""
    S = sim.spill_at(inst, t).tolist()
    E = []
    for n in range(inst.N):
        E.append([])
        for j in range(inst.K):
            keep = prev[n] == -2 or prev[n] == j
            f = 1.0 if keep else 1.0 - rho
            E[n].append([S[n][j][k] * dt * f for k in range(inst.K)])
    return S, E


def drive(inst, run, choose):
    """闭环外壳:choose(t, 电量, 剩余容量, prev) 返回这一秒每台发射机的目标。"""
    out, prev = [], [-2] * inst.N
    for t in range(inst.T):
        if inst.on[t]:
            b = [float(x) for x in run.belief()]
            use = [float(x) for x in run.cons()]
            room = [float(inst.cap[k]) - b[k] + use[k] * run.dt for k in range(inst.K)]
            row = choose(t, b, room, prev)
            e = run.energy(t, np.array(row), np.array(prev))
            prev = list(row)
        else:
            row = [-1] * inst.N
            prev = [p if p == -2 else -1 for p in prev]
            e = np.zeros(inst.K)
        run.step(t, e, bool(inst.on[t]))
        out.append(row)
    return np.array(out)


def norm_k(inst, k, norm, dt):
    return 1.0 if norm == "abs" else 1.0 / (float(inst.load[k]) * dt)


def loop_soc(inst, run, band, q, norm):
    def choose(t, b, room, prev):
        _, E = beam_table(inst, t, prev, run.dt, run.rho_sw)
        soc = [b[k] / float(inst.cap[k]) for k in range(inst.K)]
        got = [0.0] * inst.K
        row = [-1] * inst.N
        for n in range(inst.N):
            left = [max(room[k] - got[k], 0.0) for k in range(inst.K)]
            cands = [j for j in range(inst.K) if min(E[n][j][j], left[j]) > 1e-12]
            if not cands:
                continue
            low = min(soc[j] for j in cands)
            best, bj = -1.0, None
            for j in cands:
                if soc[j] > low + band:
                    continue
                s = 0.0
                for k in range(inst.K):
                    s += min(E[n][j][k], left[k]) * max(1.0 - soc[k], 0.001) ** q * norm_k(inst, k, norm, run.dt)
                if s > best:
                    best, bj = s, j
            row[n] = bj
            for k in range(inst.K):
                got[k] += E[n][bj][k]
        return row
    return drive(inst, run, choose)


def pick_pairs(inst, E, room, worth):
    """反复在没指派的发射机里找得分最大的 (n,j);worth(n,j,k) 是 k 每收到 1 J 的价值。"""
    row = [-1] * inst.N
    got = [0.0] * inst.K
    W = [[[worth(n, j, k) for k in range(inst.K)] for j in range(inst.K)] for n in range(inst.N)]
    while True:
        best, bn, bj = 0.0, None, None
        left = [max(room[k] - got[k], 0.0) for k in range(inst.K)]
        for n in range(inst.N):
            if row[n] != -1:
                continue
            for j in range(inst.K):
                s = 0.0
                for k in range(inst.K):
                    if E[n][j][k] > 0.0 and left[k] > 0.0:
                        s += W[n][j][k] * min(E[n][j][k], left[k])
                if s > best:
                    best, bn, bj = s, n, j
        if bn is None:
            return row
        row[bn] = bj
        for k in range(inst.K):
            got[k] += E[bn][bj][k]


def loop_greedy(inst, run, form="pow", h0=1.0, p=1.0, tau_u=None, norm="abs"):
    def choose(t, b, room, prev):
        _, E = beam_table(inst, t, prev, run.dt, run.rho_sw)
        w = []
        for k in range(inst.K):
            h = b[k] / (float(inst.load[k]) * run.dt)
            if form == "pow":
                x = 1.0 / (1.0 + h / h0) ** p
            elif form == "exp":
                x = math.exp(-h / tau_u)
            else:
                x = max(1.0 - b[k] / float(inst.cap[k]), 0.001) ** p
            w.append(x * norm_k(inst, k, norm, run.dt))
        return pick_pairs(inst, E, room, lambda n, j, k: w[k])
    return drive(inst, run, choose)


def loop_gpred(inst, run, fut_tab, a, u, R, norm="abs"):
    def choose(t, b, room, prev):
        S, E = beam_table(inst, t, prev, run.dt, run.rho_sw)
        w = []
        for k in range(inst.K):
            h = b[k] / (float(inst.load[k]) * run.dt)
            w.append({"U1": 1 / (1 + h), "U2": 1 / (1 + h / 30), "U3": 1 / (1 + h / 100) ** 2,
                      "U4": max(1 - b[k] / float(inst.cap[k]), 0.001), "U5": 1 / (1 + h / 300) ** 4}[u] * norm_k(inst, k, norm, run.dt))
        f = [max(float(fut_tab[t][k]), 1e-15) for k in range(inst.K)]
        if R == "D":
            return pick_pairs(inst, E, room, lambda n, j, k: w[k] * (S[n][k][k] / f[k]) ** a)
        return pick_pairs(inst, E, room, lambda n, j, k: w[k] * (S[n][j][k] / f[k]) ** a)
    return drive(inst, run, choose)


SOC = [dict(band=0.2, q=0, norm="abs"), dict(band=0.3, q=2, norm="abs"), dict(band=0.3, q=4, norm="load"), dict(band=1.0, q=1, norm="load"), dict(band=0.0, q=0, norm="load")]
GRE = [dict(form="pow", h0=1.0, p=1, norm="abs"), dict(form="pow", h0=300.0, p=4, norm="abs"), dict(form="pow", h0=1000.0, p=8, norm="load"),
       dict(form="lin", p=2, norm="load"), dict(form="exp", tau_u=30.0, norm="load")]
GPR = [dict(H=H, a=a, u=u, R=R, norm=n) for R in ("D", "B") for H, a, u, n in
       ((60, 1, "U1", "abs"), (60, 0.5, "U3", "abs"), (300, 0.25, "U5", "abs"), (60, 1, "U2", "abs"), (30, 0.5, "U5", "abs"), (60, 0.5, "U4", "abs"), (60, 2, "U5", "abs"), (60, 0.5, "U5", "load"), (60, 1, "U3", "load"))]


def loop_job(c):
    (N, K, sc), rho, rect, Tn = c
    from config import make_cfg
    FR.set_guard("regress", (91000, 91001), "F_checks")
    inst, dec, ctx, *_ = FR.guarded_prepare(N, K, sc, 91000, rho, make_cfg(**rect))
    fut = FR.load_fut(dec, 91000, 300)[0]
    kk = np.arange(K)
    res = [dict(diag_same=all(np.array_equal(sim.spill_at(dec, t)[:, kk, kk], dec.P[:, :, t]) for t in range(0, dec.T)))]      # P[n,k] = Ps[n,k,k]
    d = copy.copy(dec); d.T = Tn                              # 只跑前 Tn 秒
    for m, kws in (("soc_s", SOC), ("greedy_s", GRE), ("gpred_s", GPR)):
        for kw in kws:
            r1, r2 = AL.CountRun(inst, d, ctx), AL.CountRun(inst, d, ctx)
            if m == "soc_s":
                a, b = FP.soc_s(d, r1, **kw), loop_soc(d, r2, **kw)
            elif m == "greedy_s":
                a, b = AP.greedy_x(d, r1, spill_aware=True, **kw), loop_greedy(d, r2, **kw)
            else:
                k = dict(kw); H = k.pop("H")
                a, b = FP.gpred_s(d, r1, fut_tab=fut[H], **k), loop_gpred(d, r2, fut[H], **k)
            on = d.on[:Tn]
            bad = np.flatnonzero((a != b).any(axis=1))
            res.append(dict(m=m, kw=kw, N=N, rho=rho, rect=rect.get("rect", "lin"), choices=int(on.sum()) * N, fired=int((a[on] >= 0).sum()),
                            diff=int((a != b).sum()), first=int(bad[0]) if len(bad) else None, batt=bool(np.array_equal(r1.truth.b, r2.truth.b))))
    return res


def cmd_loops(nproc):
    FR.bind(nproc)
    jobs = [((16, 40, 2), rho, rect, 400) for rho in (1.0, 1.2) for rect in ({}, {"rect": "xiaoA"})] + [((9, 20, 1), rho, rect, 1200) for rho in (1.0, 1.2) for rect in ({}, {"rect": "xiaoA"})]
    tot = [0, 0, 0, 0]; diag = 0
    print(time.strftime("%F %T"), "逐项循环比对,", len(jobs), "个短时段,add", FR.add_manifest()[0], flush=True)
    with Pool(nproc, maxtasksperchild=1) as p:
        for res in p.imap_unordered(loop_job, jobs):
            diag += res.pop(0)["diag_same"]
            for r in res:
                ok = r["diff"] == 0 and r["batt"]
                tot[0] += 1; tot[1] += ok; tot[2] += r["choices"]; tot[3] += r["diff"]
                print(f"{'过  ' if ok else '不过'} {r['m']:8s} N{r['N']:<2d} ρ={r['rho']} {r['rect']:5s} 选择 {r['choices']} 其中发射 {r['fired']} 不同 {r['diff']} 首个不同时刻 {r['first']} 末态电量逐位相同 {r['batt']} {r['kw']}", flush=True)
    ok = tot[0] == tot[1] and diag == len(jobs)
    print(f"对准项 Ps[n,k,k] 与 P[n,k] 全程逐位相同:{diag}/{len(jobs)} 个实例")
    print(f"逐项循环比对:{tot[0]} 组,全同 {tot[1]};选择 {tot[2]} 个,不同 {tot[3]} 个;{'全部一致' if ok else '有不一致'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "loops":
        sys.exit(0 if cmd_loops(int(sys.argv[2])) else 1)
    if len(sys.argv) == 4 and sys.argv[1] == "frozen":
        sys.exit(0 if cmd_frozen(*sys.argv[2:]) else 1)
    raise SystemExit(__doc__)
