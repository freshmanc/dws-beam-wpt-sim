"""addendum_H/H_checks.py —— 规则 §8 的检查代码,正式运行不用。只用种子 91000、91001,输出里没有 J。

  python H_checks.py cfg                     条件、方法参数和原件核对
  python H_checks.py ref SPEC OUT NPROC      用冻结的 sim_v2/run.py 原样跑 SPEC(只跑 pdws、dws0,不往 sim_v2/ 写东西)
  python H_checks.py main                    逐位比对:基准对 addendum_G;六种非理想条件、四种规模对冻结代码;溢出矩阵记与不记
  python H_checks.py occ NPROC               六种 (N,K) 的占用样本对冻结的 _estimate_occ
  python H_checks.py fut NPROC               预测量缓存:抽样时刻对冻结的逐时隙预测;把以后的事全部打乱,结果不变
  python H_checks.py blind NPROC             四个采用版只看得到该看的量(见 Blind、View 两个类)
  python H_checks.py timing                  单例耗时、内存,推算正式段
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import sys
import time
import types
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

import H_run as HR                       # 种子保护、缓存、绑核都用它的
import H_specs as HS
import add_log as AL
import policies as P
import predict as PR
import sim
import world
from config import make_cfg

HERE, FG = HR.HERE, os.path.dirname(HR.HERE)
ADOPT = HS.ARMS[2:]
CASES = HS.MAIN + HS.SCALE


def rows(name):
    return list(HR.read_rows(os.path.join(HERE, "out", name + ".jsonl")))


def rd(p):
    with open(p) as f:
        return json.load(f)


# ── 条件和参数的出处 ────────────────────────────────────────────────────────
def cmd_cfg():
    ok = True
    with open(os.path.join(FG, "prereg_frozen", "PREREG_REV1_1.md"), encoding="utf-8") as f:
        sha = {n: h for h, n in re.findall(r"^spec_sha1:\s*([0-9a-f]{40})\s+(\S+)\s*$", f.read(), flags=re.M)}
    S = {}
    for n in ("R21", "R23", "R24", "R27", "R28", "M2"):
        p = os.path.join(HERE, "specs_S6", n + ".json")
        with open(p, "rb") as f:
            h = hashlib.sha1(f.read()).hexdigest()
        c = h == sha[n + ".json"]; ok &= c; S[n] = rd(p)
        print(f"{'过  ' if c else '不过'} {n}.json 的 sha1 和主预注册里冻结的相同")
    for lab, src in HS.SRC.items():
        c = S[src]["cfgs"][lab] == HS.CONDS[lab] and S[src]["cases"] == HS.MAIN and S[src]["rhos"] == HS.RH; ok &= c
        print(f"{'过  ' if c else '不过'} 条件 {lab} 和 {src} 逐字相同")
    c = all(x in S["R24"]["cases"] for x in HS.SCALE) and S["R24"]["rhos"] == HS.RH_S and S["R24"]["cfgs"] == HS.BASE; ok &= c
    print(f"{'过  ' if c else '不过'} 四种规模都在 R24 里,ρ 和整流相同")
    g = {a[0]: a for a in rd(os.path.join(FG, "addendum_G", "specs", "G_formal.json"))["arms"]}
    c = [g["pdws"], g["dws0"], g["soc02_F"], g["greedy_F"], g["gpred_F"]] == HS.ARMS[:5] and g["fluid_adopt"][1:] == HS.ARMS[5][1:]; ok &= c
    print(f"{'过  ' if c else '不过'} 六个方法的参数和补充 G 正式段逐字相同")
    c = all(rd(os.path.join(HERE, "specs", n + ".json")) == s for n, s in json.loads(json.dumps(HS.all_specs())).items()); ok &= c
    print(f"{'过  ' if c else '不过'} specs/ 和 H_specs.py 生成的相同")
    f = [HS.formal("cond"), HS.formal("scale")]; n = sum(len(HR.expand(s)) for s in f)
    c = n == 2560 and n * 6 == 15360; ok &= c
    print(f"{'过  ' if c else '不过'} 正式段 {n} 个实例、{n * 6} 次运行")
    print("条件和参数核对:", "全部一致" if ok else "有不一致")
    return ok


# ── 冻结代码参照、逐位比对 ─────────────────────────────────────────────────
def cmd_ref(spec_path, out, nproc):
    HR.bind(nproc)
    import run as RUN
    spec = rd(spec_path)
    assert set(spec["methods"]) == {"pdws", "dws0"}                # 都不用占用缓存,所以不会往 sim_v2/ 写东西
    for s in range(*spec["seeds"]):
        HR._allowed(s, "regress", None)
    sys.argv = ["run.py", spec_path, out, str(nproc)]
    RUN.main()


def compare(new, ref, arms, n, sub=False):
    """逐实例比排程 sha1、J、U。n:应有的实例数。sub:new 比 ref 多,只比 ref 里有的。"""
    key = lambda d: (d["label"], d["cfg_hash"], d["N"], d["K"], float(d["sc"]), d["rho_net"], d["seed"])
    A, B = {key(d): d for d in rows(new)}, {key(d): d for d in rows(ref)}
    if sub:
        A = {k: v for k, v in A.items() if k in B}
    ok = set(A) == set(B) and len(A) == n == len(rows(ref)) and all(d["code_sha"] == HR.FROZEN_CODE for d in [*A.values(), *B.values()]) and all(d["add_sha"] == HR.add_manifest()[0] for d in A.values())
    print(f"{new} 对 {ref}:实例 {len(A)}/{len(B)},应有 {n},键和版本相符 {ok}")
    tot, by = 0, defaultdict(lambda: [0, 0])
    for a in arms:
        c = [0, 0, 0, 0]
        for k in A:
            x, y = A[k], B.get(k, dict(sha={}, J={}, U={}))
            good = False
            if a in x["J"] and a in y["J"]:
                s, j, u = x["sha"][a] == y["sha"][a], x["J"][a] == y["J"][a], x["U"][a] == y["U"][a]
                good = s and j and u
                c[0] += s; c[1] += j; c[2] += u; c[3] += good
            t = by[k[0], k[2], k[3]]; t[0] += good; t[1] += 1
        ok &= c[3] == n; tot += c[3]
        print(f"  {a:9s} 排程 {c[0]}  J {c[1]}  U {c[2]}  全同 {c[3]}/{n}  {'过' if c[3] == n else '不过'}")
    print("  按条件:", ";".join(f"{k[0]} N{k[1]}K{k[2]} {v[0]}/{v[1]}" for k, v in sorted(by.items())))
    print(f"  小计 {tot}/{n * len(arms)}")
    return ok


def cmd_main():
    al = [a[0] for a in HS.ARMS]
    r = [compare("REG_base", "REF_G", al, 16), compare("REG_cond", "REF_cond", al[:2], 96), compare("REG_scale", "REF_scale", al[:2], 16), compare("REG_scale", "REG_memo40", al, 2, sub=True)]
    print("逐位比对:", "全部一致" if all(r) else "有不一致", r)
    return all(r)


# ── 占用样本 ────────────────────────────────────────────────────────────────
def occ_job(c):
    (N, K, sc), seed = c
    HR.set_guard("regress", (seed, seed + 1), "H_checks")
    _, dec, _, inst1, kw0, _ = HR.guarded_prepare(N, K, sc, seed, 1.0, make_cfg())
    mine, seeds = HR.load_occ(dec, sc, seed, {(4, 0.5)})
    P.OCC_CACHE = None
    occ, a = P.estimate_occ(inst1, kw0, seed)                     # 冻结缺省就是 4 个样本、格宽 0.5
    o2, a2 = mine[4, 0.5]
    return N, K, seed, bool(occ.shape == o2.shape and np.array_equal(occ, o2) and np.array_equal(a, a2) and seeds == [7_000_000 + 1000 * seed + i for i in range(4)])


def cmd_occ(nproc):
    HR.bind(nproc)
    with Pool(nproc, maxtasksperchild=1) as p:
        R = list(p.imap_unordered(occ_job, [(tuple(c), s) for c in sorted(CASES, key=lambda c: -c[0] * c[1]) for s in (91000, 91001)]))
    for r in sorted(R):
        print(f"N{r[0]} K{r[1]} s{r[2]} 逐位相同 {r[3]}")
    n = sum(r[3] for r in R)
    print(f"占用样本:{n}/{len(R)}", "全部一致" if n == len(R) == 12 else "有不一致")
    return n == len(R) == 12


# ── 预测量 ─────────────────────────────────────────────────────────────────
def future_scrambled(dec, t, rng):
    """t 之后的位置、停机、人员全部换成乱数;t 及以前不变;t 时还没进来的人员从名单里删掉,正在场的人什么时候走也抹掉。"""
    d = copy.copy(dec)
    for f in ("arc", "pos", "P", "avail", "on", "present", "person_pos"):
        setattr(d, f, getattr(dec, f).copy())
    n = dec.T - t - 1
    d.arc[:, t + 1:] = rng.uniform(0, 500, (dec.K, n))
    d.pos[:, t + 1:] = sim.arc_to_xy(d.arc[:, t + 1:])
    d.P[:, :, t + 1:] = rng.uniform(0, 1e-2, (dec.N, dec.K, n))
    d.avail[:, t + 1:] = rng.random((dec.N, n)) < .5
    d.on[t + 1:] = rng.random(n) < .5
    d.present[t + 1:] = rng.random(n) < .5
    d.person_pos[t + 1:] = rng.uniform(0, 10, (n, 2))
    d.person_events = []
    for e in dec.person_events:
        if int(e["t_in"]) <= t:
            e = copy.deepcopy(e)
            if int(e["t_out"]) > t:
                e["t_out"] = t + 1
                if "t_leave" in e and t < e["t_leave"]:
                    e["t_leave"] = float("nan")
                if "xy" in e:
                    e["xy"] = np.array(e["xy"], dtype=float); e["xy"][max(0, t + 1 - e["a"]):] = np.nan
            d.person_events.append(e)
    return d


def direct(inst, t, H):
    """冻结 greedy_pred 里逐时隙算 fut 的原式。"""
    h = min(H, inst.T - t)
    av, pres = PR._v3_events_mean(inst, t, h)
    return (sim.rx_power(inst.tx, sim.arc_to_xy(PR._predict_arcs_accum_pres(inst, t, h, pres))) * av[:, None, :]).max(axis=0).mean(axis=1)


def fut_job(c):
    (N, K, sc), seed, sigma = c
    HR.set_guard("regress", (seed, seed + 1), "H_checks")
    inst, dec, *_ = HR.guarded_prepare(N, K, sc, seed, 1.0, make_cfg(pos_sigma=sigma))
    tab = HR.load_fut(dec, sc, seed, sigma, 30)[0][30]
    rng = np.random.default_rng(5)
    on = np.flatnonzero(dec.on)
    act = [int(t) for t in on if any(int(e["t_in"]) <= t < int(e["t_out"]) for e in dec.person_events)]      # 有人在场时最容易偷看到以后
    ts = sorted({int(t) for t in rng.choice(on, 40, replace=False)} | {int(t) for t in rng.choice(act, min(40, len(act)), replace=False)} | {int(on[-1])})
    same = sum(np.array_equal(direct(dec, t, 30), tab[t]) for t in ts)
    caus = sum(np.array_equal(direct(future_scrambled(dec, t, rng), t, 30), tab[t]) for t in ts)
    other = sum(not np.array_equal(direct(inst, t, 30), tab[t]) for t in ts)                                  # 换成准确位置算,有几个不同
    fin = bool(np.isfinite(tab[on]).all() and (tab[on] >= 0).all() and np.isnan(tab[~dec.on]).all())
    return N, K, seed, sigma, len(ts), same, caus, other, fin


def cmd_fut(nproc):
    HR.bind(nproc)
    jobs = [(tuple(c), s, sg) for c in sorted(CASES, key=lambda c: -c[0] * c[1]) for s in (91000, 91001) for sg in ((0.0, 0.2) if c in HS.MAIN else (0.0,))]
    ok, n = True, [0, 0, 0]
    with Pool(nproc, maxtasksperchild=1) as p:
        for N, K, s, sg, m, a, b, o, fin in p.imap_unordered(fut_job, jobs):
            c = a == b == m and fin and (o > 0 if sg > 0 else o == 0); ok &= c; n[0] += m; n[1] += a; n[2] += b
            print(f"{'过  ' if c else '不过'} N{N} K{K} s{s} {HR.view_tag(sg)}:抽 {m} 个时刻,对冻结逐时隙预测相同 {a},打乱以后的事仍相同 {b},换成准确位置算会不同 {o},数值正常 {fin}", flush=True)
    print(f"预测量:对冻结 {n[1]}/{n[0]},打乱以后 {n[2]}/{n[0]},{len(jobs)} 份缓存", "全部一致" if ok else "有不一致")
    return ok


# ── 只看得到该看的量 ─────────────────────────────────────────────────────────
class Blind:
    """交给方法的 run。只开放:估计电量 belief()、推算耗电 cons()(都是副本)、时隙长度、切换损失、决策周期。
    energy() 返回全 NaN,step() 也只返回 NaN:真实送达、真实缺电都看不到;真值由里面真正的 run 推进。访问别的任何东西都报错。"""

    def __init__(self, real):
        o = object.__setattr__
        o(self, "_r", real); o(self, "_e", None); o(self, "dt", real.dt); o(self, "rho_sw", real.rho_sw); o(self, "ctx", types.SimpleNamespace(hold=real.ctx.hold))

    def __getattr__(self, k):
        raise PermissionError(f"方法想读 run.{k}")

    def belief(self):
        return np.array(self._r.belief())

    def cons(self):
        return np.array(self._r.cons())

    def decide_now(self, t):
        return self._r.decide_now(t)

    def energy(self, t, row, prev):
        object.__setattr__(self, "_e", self._r.energy(t, row, prev))
        return np.full(self._r.inst.K, np.nan)

    def step(self, t, e_in, on_slot=True):
        self._r.step(t, self._e if on_slot else np.zeros(self._r.inst.K), on_slot)
        object.__setattr__(self, "_e", None)
        return np.full(self._r.inst.K, np.nan), None


SEE = {"T", "N", "K", "tx", "pos", "arc", "P", "avail", "on", "load", "cap", "nel", "spill_eps", "stop_mode", "_refined"}


class View:
    """交给方法的实例:调度器视图 dec,只开放 SEE 里的项,并记下真的读过哪些。"""

    def __init__(self, dec):
        self.__dict__["_d"] = dec; self.__dict__["_seen"] = set()

    def __getattr__(self, k):
        if k not in SEE:
            raise PermissionError(f"方法想读 inst.{k}")
        self._seen.add(k)
        return getattr(self._d, k)


TRUTH_KEYS = ("_fade", "_truth_cache", "gerr", "W", "F")


def view_ok(inst, dec, cfg):
    """视图本身:没有定位误差时位置和真值是同一份;有时位置、弧长、功率都由带误差的弧长算出,误差大小对,停住的秒读数不变。衰落、坏单元、增益偏差都不在视图里。"""
    bad = [k for k in dec.__dict__ if any((k[0] if isinstance(k, tuple) else k) == x for x in TRUTH_KEYS)]
    if cfg["pos_sigma"] == 0:
        return not bad and all(getattr(dec, f) is getattr(inst, f) for f in ("arc", "pos", "P"))
    P0 = sim.rx_power(inst.tx, sim.arc_to_xy(dec.arc)) * inst.avail[:, None, :]
    er = dec.arc - inst.arc
    mv = inst.arc[:, 1:] != inst.arc[:, :-1]
    return not bad and np.array_equal(dec.pos, sim.arc_to_xy(dec.arc)) and np.array_equal(dec.P, P0) and abs(er[:, 1:][mv].std() / cfg["pos_sigma"] - 1) < 0.02 and bool((dec.arc[:, 1:] == dec.arc[:, :-1])[~mv].all())


def blind_job(c):
    (N, K, sc), seed, rho, lab, kw = c
    t0 = time.time()
    HR.install_memo(K)
    HR.set_guard("regress", (seed, seed + 1), "H_checks")
    cfg = make_cfg(**kw)
    inst, dec, ctx, *_ = HR.guarded_prepare(N, K, sc, seed, rho, cfg)
    fut = HR.load_fut(dec, sc, seed, cfg["pos_sigma"], 30)[0][30]
    occ = HR.load_occ(dec, sc, seed, {(4, 0.5)})[0][4, 0.5][0]
    real = world.Run(inst, dec, ctx)
    bel = real.belief() is (real.obs.be if cfg["obs"] is not None else real.truth.b)           # 有观测层时给方法的是估计电量
    lp, res = {}, []
    on = np.flatnonzero(dec.on)
    Tc = int(on[on >= 900][0])                                                                 # 打乱检查只跑前 Tc+1 秒
    d2 = future_scrambled(dec, Tc, np.random.default_rng(7))
    d1 = copy.copy(dec); d1.T = d2.T = Tc + 1
    fut2 = fut.copy(); fut2[Tc + 1:] = np.random.default_rng(8).uniform(0, 1, fut2[Tc + 1:].shape)
    for al, name, x in ADOPT:
        fn = HR.METHODS[name][1]
        kw_ = lambda f: {**{k: v for k, v in x.items() if k != "H"}, **({"fut_tab": f} if name == "gpred_s" else dict(occ=occ, lp=lp) if name == "fluid_x" else {})}
        v, r, err, sha, near, used = View(dec), world.Run(inst, dec, ctx), "", "", False, 0.0
        try:
            sha = HR.sched_sha(fn(v, Blind(r), **kw_(fut)))
            a, b = fn(View(d1), Blind(world.Run(inst, dec, ctx)), **kw_(fut)), fn(View(d2), Blind(world.Run(inst, dec, ctx)), **kw_(fut2))
            near = bool(np.array_equal(a, b))
            if r.obs is not None:
                used = float(np.mean(np.abs(r.obs.be - r.truth.b) > 1e-12))                     # 结束时估计电量和真电量不同的节点占比
        except Exception as e:                                                                 # noqa: BLE001
            err = repr(e)
        res.append((al, sha, near, err, sorted(v._seen), used))
    return (lab, cfg_key(cfg), N, K, rho, seed), view_ok(inst, dec, cfg), bel, res, time.time() - t0


def cfg_key(cfg):
    return HR.cfg_hash(cfg)


def cmd_blind(nproc):
    HR.bind(nproc)
    ref = {(d["label"], d["cfg_hash"], d["N"], d["K"], d["rho_net"], d["seed"]): d["sha"] for n in ("REG_base", "REG_cond", "REG_scale") for d in rows(n)}
    jobs = [(tuple(c), 91000, rho, lab, kw) for c in HS.MAIN for rho in HS.RH for lab, kw in {**HS.BASE, **HS.CONDS}.items()] + [(tuple(c), 91000, rho, "A", HS.A) for c in HS.SCALE for rho in HS.RH_S]
    jobs.sort(key=lambda j: -j[0][0] * j[0][1])
    n, good, vw, seen = 0, defaultdict(lambda: [0, 0, 0]), 0, defaultdict(set)
    with Pool(nproc, maxtasksperchild=1) as p:
        for k, vo, bel, res, sec in p.imap_unordered(blind_job, jobs):
            n += 1; vw += vo and bel
            msg = []
            for al, sha, near, err, sn, used in res:
                g = good[al]; s = sha == ref[k][al]
                g[0] += s; g[1] += near; g[2] += not err; seen[al] |= set(sn)
                msg.append(f"{al} {'同' if s else '不同'}/{'同' if near else '不同'}{' ' + err if err else ''}")
            print(f"{k[0]} N{k[2]} K{k[3]} ρ={k[4]} 视图对 {vo} 电量来源对 {bel};遮住真值后的排程/打乱以后的排程:", ";".join(msg), f"{sec:.0f}s", flush=True)
    for al, s in seen.items():
        print(f"{al} 读过的实例项:{sorted(s)}")
    ok = vw == n == 64 and len(good) == 4 and all(v == [n, n, n] for v in good.values())
    print(f"只看该看的量:视图 {vw}/{n};" + ";".join(f"{a} 遮真值 {v[0]}/{n}、打乱以后 {v[1]}/{n}、没有越权 {v[2]}/{n}" for a, v in good.items()), "全部通过" if ok else "有不过的")
    return ok


# ── 耗时 ───────────────────────────────────────────────────────────────────
def cmd_timing():
    tot, cases = 0.0, defaultdict(list)
    for n in ("REG_base", "REG_cond", "REG_scale"):
        for d in rows(n):
            cases[d["label"], d["N"], d["K"]].append(d)
    print("条件 规模  实例数  准备秒  各方法秒  合计均值  合计最大  内存MB最大  正式段实例数  正式段核时h")
    for k, v in sorted(cases.items(), key=lambda x: (x[0][0], x[0][1] * x[0][2])):
        pr, s = np.mean([d["info"]["prep_sec"] for d in v]), [d["info"]["prep_sec"] + d["info"]["occ_sec"] + sum(d["sec"].values()) for d in v]
        m = 40 * (4 if [k[1], k[2]] in [c[:2] for c in HS.MAIN] else 2)
        h = m * np.mean(s) / 3600; tot += h
        print(f"{k[0]:9s} N{k[1]:<2d}K{k[2]:<2d} {len(v):3d} {pr:6.1f}  " + " ".join(f"{a} {np.mean([d['sec'][a] for d in v]):.1f}" for a in v[0]["sec"]) + f"  {np.mean(s):6.1f} {max(s):6.1f} {max(d['info']['maxrss_MB'] for d in v):6d} {m:4d} {h:6.2f}")
    c = 0.0
    for f, per in (("occ_REG_base", 4), ("occ_REG_scale", 4), ("cache_REG_cond", 1), ("cache_REG_base", 1), ("cache_REG_scale", 1)):
        L = open(os.path.join(HERE, "logs", f + ".log")).read()
        x = [float(v) for v in re.findall(r" i\d+ ([\d.]+)s", L)] + [float(a) + float(b) for a, b in re.findall(r"实例 ([\d.]+)s 预测 ([\d.]+)s", L)]
        h = sum(x) / 2 * 40 / 3600; c += h                       # 检查用 2 个种子,正式 40 个
        print(f"{f}:{len(x)} 份,平均 {np.mean(x):.1f} s,最大 {max(x):.1f} s,正式段 {h:.2f} 核时")
    print(f"正式段估计:准备数据 {c:.1f} 核时 = {c / 8:.1f} h;跑实例 {tot:.1f} 核时 = {tot / 8:.1f} h;合计 {(c + tot) / 8:.1f} h(8 进程,按检查时 8 进程并发的实测秒数)")
    return True


if __name__ == "__main__":
    C = dict(cfg=cmd_cfg, main=cmd_main, timing=cmd_timing, occ=lambda n: cmd_occ(int(n)), fut=lambda n: cmd_fut(int(n)), blind=lambda n: cmd_blind(int(n)))
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "ref":
        cmd_ref(a[1], a[2], int(a[3]))
    elif a and a[0] in C and len(a) == (2 if a[0] in ("occ", "fut", "blind") else 1):
        sys.exit(0 if C[a[0]](*a[1:]) else 1)
    else:
        raise SystemExit(__doc__)
