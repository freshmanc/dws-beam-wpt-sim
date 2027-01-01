"""addendum_G/G_checks.py —— 规则 §8 第 1、2、3、4、5 项检查用的代码,正式运行不用。

  fluid_x0:打分用的溢出张量非对准项置零,s' 的附加项也置零,结算仍用真实溢出(第 3 项,供 REG_pairs.json 用)。
  loop_fluid、loop_extra:照规则 §3 的文字单独写的逐项循环版,不用数组运算,不调 G_policies 的打分代码。
用法:
  python G_checks.py ref SPEC OUT NPROC       用冻结的 sim_v2/run.py 原样跑 SPEC;只把它的占用缓存目录改到本目录 ref_cache/,不往 sim_v2/ 写东西
  python G_checks.py main                     第 1 项:out/REG_main 对 out/REF_frozen、out/REF_F
  python G_checks.py occ NPROC                第 2 项:共用的占用样本对冻结的 _estimate_occ
  python G_checks.py loops NPROC              第 4 项:只用种子 91000 的短时段
  python G_checks.py confirm                  第 5 项:out/G_confirm 对 out/REF_frozen_confirm(start_dev.sh 用)
循环版和数组版各自从头跑,各用自己的闭环状态,所以有一个选择不同,后面的电量也会跟着不同。"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import G_run as GR                       # 种子保护、缓存、绑核都用它的
import G_policies as GP
import add_log as AL
import policies as P
import sim
from config import make_cfg

HERE = GR.HERE
RECTS = ({}, {"rect": "xiaoA"})


# ── 冻结代码参照 ─────────────────────────────────────────────────────────────
def cmd_ref(spec_path, out, nproc):
    GR.bind(nproc)
    import run as RUN
    spec = json.load(open(spec_path))
    for s in range(*spec["seeds"]):
        GR._allowed(s, "dev", None)                            # 只许 91000–91019
    RUN.HERE = os.path.join(HERE, "ref_cache")                 # run.py 只用这个变量定占用缓存目录
    sys.argv = ["run.py", spec_path, out, str(nproc)]
    RUN.main()


def rows(name):
    return [json.loads(l) for l in open(os.path.join(HERE, "out", name + ".jsonl"))]


def compare(new, ref, pairs, n):
    """逐实例比排程 sha1、J、U。n:应有的实例数。"""
    key = lambda d: (d["label"], d["cfg_hash"], d["N"], d["K"], float(d["sc"]), d["rho_net"], d["seed"])
    A, B = {key(d): d for d in rows(new)}, {key(d): d for d in rows(ref)}
    ok = set(A) == set(B) and len(A) == n == len(rows(new)) == len(rows(ref)) and all(d["code_sha"] == GR.FROZEN_CODE for d in [*A.values(), *B.values()]) \
        and all(d["add_sha"] == GR.add_manifest()[0] for d in A.values())
    print(f"{new} 对 {ref}:实例 {len(A)}/{len(B)},应有 {n},键和版本相符 {ok}")
    for a, b in pairs:
        c = [0, 0, 0, 0]
        for k in A:
            x, y = A[k], B.get(k, dict(sha={}, J={}, U={}))
            if a in x["J"] and b in y["J"]:
                s, j, u = x["sha"][a] == y["sha"][b], x["J"][a] == y["J"][b], x["U"][a] == y["U"][b]
                c[0] += s; c[1] += j; c[2] += u; c[3] += s and j and u
        ok &= c[3] == n
        print(f"  {a:11s} 对 {b:11s} 排程 {c[0]}  J {c[1]}  U {c[2]}  全同 {c[3]}/{n}  {'过' if c[3] == n else '不过'}")
    return ok


def cmd_main():
    a = compare("REG_main", "REF_frozen", [("pdws", "pdws"), ("dws0", "dws0"), ("fluid_def", "fluid_rs"), ("fluid_defS", "fluid_rs_s")], 32)
    b = compare("REG_main", "REF_F", [(x, x) for x in ("soc02_F", "greedy_F", "gpred_F")], 32)
    print("第 1 项:", "全部一致" if a and b else "有不一致")
    return a and b


def cmd_confirm():
    ok = compare("G_confirm", "REF_frozen_confirm", [("fluid_def", "fluid_rs"), ("fluid_defS", "fluid_rs_s")], 160)
    print("第 5 项:", "全部一致" if ok else "有不一致,停下待处理")
    return ok


# ── 第 2 项 ──────────────────────────────────────────────────────────────────
OCC_CM = [(M, c) for c in (0.125, 0.25, 0.5, 1.0) for M in (4, 16)]


def occ_check_job(c):
    """一个 (N, 种子):4 个实例(2 个 ρ × 2 种整流)× 8 种 (c, M),冻结的 _estimate_occ 原样调用。
    它对同一个样本种子会反复生成同一个实例;这里把 sim.make_instance 按全部实参记住,实参有任何不同都会重新生成。返回还报实际生成了几份。"""
    (N, K, sc), seed = c
    GR.set_guard("regress", (seed, seed + 1), "G_checks")
    out, mk, tab = [], sim.make_instance, {}
    inst = [(rho, rect, GR.guarded_prepare(N, K, sc, seed, rho, make_cfg(**rect))) for rho in (0.9, 1.2) for rect in RECTS]

    def memo(*a, **kw):
        k = json.dumps([a, sorted(kw.items())], default=lambda x: x.tolist() if isinstance(x, np.ndarray) else repr(x))
        if k not in tab:
            tab[k] = mk(*a, **kw)
        return tab[k]
    P.OCC_CACHE = None
    for rho, rect, (_, dec, _, inst1, kw0, _) in inst:
        mine, seeds = GR.load_occ(dec, sc, seed, set(OCC_CM))
        assert seeds == [7_000_000 + 1000 * seed + i for i in range(16)]
        for M, cell in OCC_CM:
            sim.make_instance = memo
            try:
                occ, a = P.estimate_occ(inst1, kw0, seed, n_inst=M, cell=cell)
            finally:
                sim.make_instance = mk
            o2, a2 = mine[M, cell]
            out.append((N, seed, rho, rect.get("rect", "lin"), cell, M, bool(occ.shape == o2.shape and np.array_equal(occ, o2)), bool(np.array_equal(a, a2))))
    return out, len(tab)


def cmd_occ(nproc):
    GR.bind(nproc)
    jobs = [(tuple(c), s) for c in ((16, 40, 2), (9, 20, 1)) for s in (91000, 91001)]
    n = good = 0
    with Pool(nproc, maxtasksperchild=1) as p:
        for res, gen in p.imap_unordered(occ_check_job, jobs):
            ok = sum(r[6] and r[7] for r in res); n += len(res); good += ok
            print(f"N{res[0][0]} s{res[0][1]}:{ok}/{len(res)} 逐位相同,冻结代码实际生成样本 {gen} 份", [r for r in res if not (r[6] and r[7])], flush=True)
    print(f"第 2 项:{good}/{n}", "全部一致" if good == n == 128 else "有不一致")
    return good == n == 128


# ── 第 3 项 ──────────────────────────────────────────────────────────────────
def diag_spill(inst, t):
    S = sim.spill_at(inst, t)
    k = np.arange(inst.K)
    Z = np.zeros_like(S)
    Z[:, k, k] = S[:, k, k]
    return Z


def fluid_x0(dec, run, **kw):
    return GP.fluid_x(dec, run, spill=diag_spill, extra=False, **kw)


# ── 第 4 项:逐项循环版 ──────────────────────────────────────────────────────
def loop_extra(x, S, Pc, occ):
    """s' 的附加项,逐项加。x 里绝大多数是 0,只走不为 0 的项。"""
    N, K, C = x.shape
    add = [0.0] * K
    oc = [[(c2, float(occ[j, c2])) for c2 in range(C) if occ[j, c2] != 0.0] for j in range(K)]
    for n, k, c in zip(*[v.tolist() for v in np.nonzero(x)]):
        row, pc, xv = S[n, c].tolist(), Pc[n].tolist(), float(x[n, k, c])
        for j in range(K):
            if j == k:
                continue
            g = 0.0
            for c2, o in oc[j]:
                if pc[c2] > 0.0:
                    g += o * min(1.0, row[c2] / pc[c2])
            add[j] += xv * g
    return add


def loop_fluid(inst, run, occ, sol, st, c, M, m, L, D, B, Q, b=None, beta=None):
    """sol(停机组合) → (入账, x)。st:计数器,看各条规则在这一段里有没有真的起作用。"""
    N, K, dt = inst.N, inst.K, run.dt
    debt, cur, prev, out = [0.0] * K, [None] * N, [-2] * N, []
    share = {}
    for t in range(inst.T):
        up = [bool(inst.avail[n, t]) for n in range(N)]
        key = tuple(up)
        if key not in share:
            inc, x = sol(inst.avail[:, t])
            tot = x.sum(axis=1).tolist()                         # 份额对所有节点合计
            share[key] = ([float(v) for v in inc], tot)
        inc, tot = share[key]
        for k in range(K):
            debt[k] = debt[k] + inc[k]
        row = [-1] * N
        if not inst.on[t]:
            prev = [p if p == -2 else -1 for p in prev]
            run.step(t, np.zeros(K), False)
            out.append(row); continue
        S = sim.spill_at(inst, t).tolist()
        bat, use = [float(v) for v in run.belief()], [float(v) for v in run.cons()]
        cap = [float(v) for v in inst.cap]
        soc = [bat[k] / cap[k] for k in range(K)]
        room = [cap[k] - bat[k] + use[k] * dt for k in range(K)]
        got = [0.0] * K
        for n in range(N):
            if not up[n]:
                cur[n] = None; continue
            Pn = [float(inst.P[n, k, t]) for k in range(K)]
            disc = [1.0 if prev[n] == -2 or prev[n] == k else 1.0 - run.rho_sw for k in range(K)]
            own = [S[n][k][k] * dt * disc[k] for k in range(K)]
            eff = [min(own[k], max(room[k] - got[k], 0.0)) for k in range(K)]
            see = [k for k in range(K) if Pn[k] > 0.0]
            if B == "B0":
                cand = see
            else:
                pos = [k for k in see if eff[k] > 1e-12]
                cand = pos
                if B == "B1":
                    half = [k for k in see if eff[k] >= 0.5 * own[k]]
                    st["B1退回"] += not half and bool(pos)
                    cand = half or pos
                elif B == "B2" and pos:
                    low = min(soc[k] for k in pos)
                    cand = [k for k in pos if soc[k] <= low + b]
                st["B筛掉候选"] += len(cand) < len(see)
            if not cand:
                cur[n] = None; continue
            sc = {}
            for k in cand:
                cell = int((float(inst.arc[k, t]) % sim.LOOP_LEN) // c)
                none = not tot[n][cell] > 1e-12
                st["无份额候选"] += none
                sc[k] = debt[k] - (Q if none else 0.0)
                if B == "B3":
                    sc[k] = sc[k] + beta * (1.0 - soc[k])
            best = max(sc.values())
            pick = min(k for k in cand if sc[k] == best)
            if cur[n] in sc and sc[cur[n]] >= best - m:
                st["靠门槛留任"] += cur[n] != pick
                pick = cur[n]
            row[n] = pick; cur[n] = pick
            debt[pick] = debt[pick] - 1.0
            if D:
                for j in range(K):
                    if j != pick and Pn[j] > 0.0 and S[n][pick][j] > 0.0:
                        debt[j] = debt[j] - min(1.0, S[n][pick][j] / Pn[j]); st["溢出抵扣"] += 1
            for k in range(K):
                got[k] = got[k] + S[n][pick][k] * dt * disc[pick]
        e = run.energy(t, np.array(row), np.array(prev))
        prev = list(row)
        run.step(t, e, True)
        out.append(row)
    st["停机组合"] = max(st["停机组合"], len(share))
    return np.array(out)


def loop_grid():
    g = [dict(L=L, D=D, m=m, Q=Q, **B) for B in (dict(B="B0"), dict(B="B1"), dict(B="B2", b=0.2), dict(B="B3", beta=30.0)) for L in (0, 1) for D in (0, 1) for m in (0, 1, 4) for Q in (1e6, 0.0)]
    g += [dict(L=L, D=D, m=m, Q=1e6, **B) for B in (dict(B="B2", b=0.5), dict(B="B3", beta=3.0), dict(B="B3", beta=300.0)) for L, D in ((0, 0), (1, 1)) for m in (1, 16)]
    return [dict(c=0.5, M=4, **k) for k in g] + [dict(c=c, M=M, L=1, D=1, m=1, Q=1e6, B="B2", b=0.2) for c, M in ((0.25, 16), (1.0, 4), (0.125, 4))]


NEW_ST = lambda: {k: 0 for k in ("B筛掉候选", "B1退回", "无份额候选", "靠门槛留任", "溢出抵扣", "停机组合")}


def loop_job(c):
    (N, K, sc), rho, rect, Tn = c
    GR.install_memo()
    GR.set_guard("regress", (91000, 91001), "G_checks")
    inst, dec, ctx, *_ = GR.guarded_prepare(N, K, sc, 91000, rho, make_cfg(**rect))
    grid = loop_grid()
    occ = GR.load_occ(dec, sc, 91000, {(k["M"], k["c"]) for k in grid})[0]
    d = copy.copy(dec); d.T = Tn                              # 只跑前 Tn 秒
    lp, res, ex, sols = {}, [], [], {}
    for kw in grid:
        o = occ[kw["M"], kw["c"]][0]

        def sol(av, kw=kw, o=o):
            k = (kw["L"], kw["D"], kw["c"], kw["M"], av.tobytes())
            if k not in sols:
                sh = GP.Shares(d, o, kw["c"], kw["M"], kw["L"], kw["D"], lp)
                x, inc = sh.x(av), sh(av)[0]
                if kw["L"] and kw["D"]:                             # s' 另用循环算一遍;入账仍用数组版的,免得末位差带进排程
                    me = [float(x[:, j].sum()) + e for j, e in enumerate(loop_extra(x, sh.S, sh.Pc, o))]
                    s0 = x.sum(axis=(0, 2))
                    ex.append((max(0.0 if p == q else abs(p - q) / max(abs(p), abs(q)) for p, q in zip(inc.tolist(), me)), float(np.max(inc[s0 > 0] / s0[s0 > 0], initial=1.0))))      # 全部停机时两边都是 0
                sols[k] = (inc, x)
            return sols[k]
        r1, r2, st = AL.CountRun(inst, d, ctx), AL.CountRun(inst, d, ctx), NEW_ST()
        a, b = GP.fluid_x(d, r1, occ=o, lp=lp, **kw), loop_fluid(d, r2, o, sol, st, **kw)
        on = d.on[:Tn]
        bad = np.flatnonzero((a != b).any(axis=1))
        res.append(dict(kw=kw, choices=int(on.sum()) * N, fired=int((a[on] >= 0).sum()), diff=int((a != b).sum()), first=int(bad[0]) if len(bad) else None,
                        batt=bool(np.array_equal(r1.truth.b, r2.truth.b)), st=st))
    return (N, rho, rect.get("rect", "lin")), res, ex


def cmd_loops(nproc):
    GR.bind(nproc)
    jobs = [((16, 40, 2), rho, rect, 500) for rho in (1.0, 1.2) for rect in RECTS] + [((9, 20, 1), rho, rect, 1200) for rho in (1.0, 1.2) for rect in RECTS]
    tot, ex, S = [0, 0, 0, 0], [], NEW_ST()
    print(time.strftime("%F %T"), "逐项循环比对,", len(jobs), "个短时段 ×", len(loop_grid()), "组参数,add", GR.add_manifest()[0], flush=True)
    with Pool(nproc, maxtasksperchild=1) as p:
        for (N, rho, rect), res, e in p.imap_unordered(loop_job, jobs):
            ex += e
            for r in res:
                ok = r["diff"] == 0 and r["batt"]
                tot[0] += 1; tot[1] += ok; tot[2] += r["choices"]; tot[3] += r["diff"]
                for k in S:
                    S[k] = max(S[k], r["st"][k]) if k == "停机组合" else S[k] + r["st"][k]
                print(f"{'过  ' if ok else '不过'} N{N:<2d} ρ={rho} {rect:5s} 选择 {r['choices']} 其中发射 {r['fired']} 不同 {r['diff']} 首个不同时刻 {r['first']} 末态电量逐位相同 {r['batt']} {r['st']} {r['kw']}", flush=True)
    good = sum(v[0] <= 1e-12 for v in ex)
    ok = tot[0] == tot[1] > 0 and good == len(ex) > 0 and all(S.values())
    print("各条规则起作用的次数(都须大于 0):", S)
    print(f"s' 逐项循环:{good}/{len(ex)} 个停机组合相对误差 ≤1e-12,最大 {max(v[0] for v in ex):.1e};s'/s 最大 {max(v[1] for v in ex):.2f}")
    print(f"第 4 项:{tot[1]}/{tot[0]} 组全同;选择 {tot[2]} 个,不同 {tot[3]} 个;s' {good}/{len(ex)};{'全部一致' if ok else '有不一致'}")
    return ok


if __name__ == "__main__":
    C = dict(main=cmd_main, confirm=cmd_confirm, occ=lambda n: cmd_occ(int(n)), loops=lambda n: cmd_loops(int(n)))
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "ref":
        cmd_ref(a[1], a[2], int(a[3]))
    elif a and a[0] in C and len(a) == (2 if a[0] in ("occ", "loops") else 1):
        sys.exit(0 if C[a[0]](*a[1:]) else 1)
    else:
        raise SystemExit(__doc__)
