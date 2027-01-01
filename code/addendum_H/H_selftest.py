"""addendum_H/H_selftest.py —— 汇总脚本和种子保护在合成数据上自检(已知答案;不生成任何实例)。由 H_summ.py selftest 调用。"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import tempfile

import numpy as np

import H_run as HR
import H_summ as H

S6, FS, HS = H.S6, H.FS, H.HS
ok = [0, 0]


def chk(nm, c):
    ok[not c] += 1; print(("过  " if c else "不过 ") + nm, flush=True)


def refused(fn, word=""):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
        return False
    except (SystemExit, AssertionError) as e:
        return word in str(e)


near = lambda a, b, e=1e-12: abs(a - b) <= e
GAP = {"dws0": .004, "soc02_F": .03, "greedy_F": .02, "gpred_F": .04, "fluid_G": .05}
KEYS = [c for i in HS.COND for c in H.cells(i)]


def synth(over={}, gap=GAP):
    """over[(条件号, 臂)] 改成别的差。U_mean = J − 0.01、U_max = J + 0.01。"""
    D = {}
    for i in HS.COND:
        for j, c in enumerate(H.cells(i)):
            for s in H.SEEDS:
                p = .1 + .01 * j + 1e-4 * (s - 85000)
                x = {"pdws": p, **{a: p + over.get((i, a), g) + 1e-5 * (s - 85019.5) for a, g in gap.items()}}
                D[(*c, s)] = {a: dict(J=v, m=dict(U_mean=v - .01, U_max=v + .01)) for a, v in x.items()}
    return D


def prev128(p=.5):
    return [dict(family="X", id="x", N=9, rho=1.0, p=p, p_holm=1.0, incomplete=False, tier="测不出差别") for _ in range(128)]


def main():
    v = np.arange(1, 11) / 1000
    chk("Wilcoxon:10 个全正 → 2/2^10;[1,2,3,-4] → 0.875;全 0 → p=1 标全平", near(S6.wilcoxon_p(v)[0], 2 / 2 ** 10) and near(S6.wilcoxon_p([1, 2, 3, -4])[0], .875) and S6.wilcoxon_p(np.zeros(8)) == (1.0, True))
    chk("Holm 手算", np.allclose(S6.holm([.01, .04, .03, .005]), [.03, .06, .06, .02]))
    chk("五档(含方向不一致)", [S6.tier(*x) for x in ((True, .02, .02), (True, .005, .005), (False, .02, .02), (True, -.005, -.005), (True, -.02, -.02), (True, .02, -.001))] == ["胜", "小胜", "测不出差别", "小输", "输", "方向不一致"])
    # 条件和格
    chk("第 0–6 项各 8 格、第 7–10 项各 2 格,共 64 格互不相同;ρ≥1.0 六格、ρ=0.9 两格", [len(H.cells(i)) for i in HS.COND] == [8] * 7 + [2] * 4 and len(set(KEYS)) == 64 and [len(c) for _, c in H.groups(3)] == [8, 6, 2] and len(H.groups(8)) == 1)
    ex = {(lab, N, K, rho) for st in ("cond", "scale") for (N, K, sc), s, rho, lab, _ in HR.expand(HS.formal(st))}
    chk("正式 spec 展开的格 = 汇总用的格;2560 个实例、15360 次运行", ex == set(KEYS) and sum(len(HR.expand(HS.formal(x))) for x in ("cond", "scale")) == 2560)
    # GH
    D = synth({(1, "greedy_F"): -.02, (2, "greedy_F"): -.005, (3, "greedy_F"): .005, (4, "greedy_F"): 0., (7, "fluid_G"): -.02})
    G = H.gh(D)
    t = {(r["cond"], r["o"]): r for r in G}
    chk("GH:40 个;第 0 项不在里面;植入 −0.02/−0.005/+0.005/0 → 输/小输/小胜/测不出", len(G) == 40 and {r["cond"] for r in G} == set(range(1, 11)) and [t[i, "greedy"]["tier"] for i in (1, 2, 3, 4, 5)] == ["输", "小输", "小胜", "测不出差别", "胜"] and t[7, "fluid"]["tier"] == "输")
    chk("族内 Holm = 40 项手算", np.allclose([r["p_holm"] for r in G], S6.holm([r["p"] for r in G])))
    rng = np.random.default_rng(3)
    R = copy.deepcopy(D)
    for c in R.values():
        for a in c.values():
            a["J"] = float(rng.uniform(.1, .3)); a["m"] = dict(U_mean=a["J"] * .8, U_max=a["J"] * 1.2)
    hand = [np.mean([R[(*c, s)]["soc02_F"]["J"] - R[(*c, s)]["pdws"]["J"] for c in H.cells(6)]) for s in H.SEEDS]
    g6 = {(r["cond"], r["o"]): r for r in H.gh(R)}[6, "soc02"]
    chk("按种子聚合:每个种子 8 格平均,40 个单元,p、均值 = 手算", g6["n"] == 40 and near(g6["mean"], np.mean(hand)) and near(g6["p"], S6.wilcoxon_p(hand)[0], 1e-15))
    M = synth()
    for s in H.SEEDS[:4]:
        del M[(*H.cells(8)[0], s)]["gpred_F"]
    a4 = {(r["cond"], r["o"]): r for r in H.gh(M)}
    del M[(*H.cells(8)[1], H.SEEDS[4])]["pdws"]
    a5 = {(r["cond"], r["o"]): r for r in H.gh(M)}
    chk("缺一格就剔除整个种子:剔 4 个照常检验;剔 5 个记未完成、p=1、族仍 40;不影响别的条件", a4[8, "gpred"]["excluded"] == 4 and a4[8, "gpred"]["tier"] == "胜" and a5[8, "gpred"]["tier"] == "未完成" and a5[8, "gpred"]["p"] == 1.0 and len(a5) == 40 and a5[8, "soc02"]["excluded"] == 1 and a5[9, "gpred"]["excluded"] == 0)
    # 168 合并
    pv = prev128()
    for i, r in enumerate(pv):
        r["p"] = 10. ** -(4 + i % 9)
    C = H.combine(pv, G); ps = [x["p"] for x in pv + G]
    o = np.argsort(ps, kind="stable"); run, hd = 0., [0.] * 168
    for i, k in enumerate(o):
        run = max(run, min(1., (168 - i) * ps[k])); hd[k] = run
    chk("168 项合并 Holm = 手算;原 p 和以前的判读不变;项数不对就拒绝", len(C) == 168 and np.allclose([x["p_holm_all"] for x in C], hd, rtol=1e-12) and [x["p"] for x in C] == ps and C[0]["tier"] == "测不出差别" and refused(lambda: H.combine(pv[:127], G)))
    # 估计值
    es = H.estimates(R)
    E = {(x["cond"], x["cells"], x["kind"], x["which"], x["lam"]): x for x in es}
    cs = H.cells(2, lambda r: r >= 1.0)
    pa, oa = (np.array([sum(R[(*c, s)][a]["J"] for c in cs) for s in H.SEEDS]) for a in ("pdws", "greedy_F"))
    ix = np.random.default_rng(0).integers(0, 40, (10000, 40))
    bt = 1 - pa[ix].sum(1) / oa[ix].sum(1)
    x = E[2, "ρ≥1.0", "对手", "greedy", .5]
    chk("整簇重抽:r 和区间 = 手算", near(x["r"], 1 - pa.sum() / oa.sum()) and near(x["ci"][0], np.percentile(bt, 2.5), 1e-10) and near(x["ci"][1], np.percentile(bt, 97.5), 1e-10))
    c9 = H.cells(9); f = lambda a, k: sum(R[(*c, s)][a]["m"][k] for c in c9 for s in H.SEEDS)
    chk("换 λ:λ=0 是平均断电、λ=1 是最大断电的 r", near(E[9, "全部格", "换λ", "gpred", 0]["r"], 1 - f("pdws", "U_mean") / f("gpred_F", "U_mean")) and near(E[9, "全部格", "换λ", "dws0", 1]["r"], 1 - f("pdws", "U_max") / f("dws0", "U_max")))
    b = {i: [x["which"] for x in H.estimates(synth({(i_, "fluid_G"): .01 for i_ in (5,)})) if x["cond"] == i and x["kind"] == "最强"] for i in (0, 5, 8)}
    chk("最强对手:按条件各挑各的;相等按 SoC-0.2、Greedy、Greedy-P、Fluid-RS", b == {0: ["greedy"] * 3, 5: ["fluid"] * 3, 8: ["greedy"]} and H.strongest(synth(gap={**GAP, "soc02_F": .02}), H.cells(0)) == "soc02")
    Md = copy.deepcopy(synth()); del Md[(*H.cells(1)[0], H.SEEDS[0])]["fluid_G"]                # N9 ρ=0.9
    q = {(x["cells"], x["kind"], x["which"]): x["dropped"] for x in H.estimates(Md) if x["cond"] == 1 and x["lam"] == .5}
    chk("缺一格:最强和该对手剔除 1;ρ≥1.0 和别的对手不受影响", (q["全部格", "最强", "greedy"], q["全部格", "对手", "fluid"], q["全部格", "对手", "greedy"], q["ρ≥1.0", "对手", "fluid"]) == (1, 1, 0, 0))
    tb, var = H.levels(R)
    chk("逐格表 64 格 × 6 臂;对变体 11 行、只描述", len(tb) == 384 and len(var) == 11 and near(tb[0]["J"], np.mean([R[(*KEYS[0], s)]["pdws"]["J"] for s in H.SEEDS])))
    # 写法
    V = lambda D_: H.verdict(H.gh(D_), H.estimates(D_))
    L, al = V(synth())
    chk("写法:四个都胜 → “在该条件下仍更好”并给最强对手降幅;10 个都成立才许写全部", [k for _, k, _ in L] == ["更好"] * 10 and "对最强对手(Greedy)" in L[0][2] and al.startswith("可以写"))
    L, al = V(D); K = {i: (k, t_) for i, k, t_ in L}
    chk("写法:输 → 点名并进“不利结果”;测不出 → 点名不写“相当”;小胜算成立;总说法不许写全部", K[1][0] == "输" and "Greedy(输)" in K[1][1] and "不利结果" in K[1][1] and "Greedy(小输)" in K[2][1] and K[3][0] == "更好" and K[4][0] == "测不出" and "不写“相当”" in K[4][1] and "Fluid-RS(输)" in K[7][1] and al.startswith("不写") and "6 个成立" in al)
    L, _ = V(synth({(6, "greedy_F"): -.02, (6, "soc02_F"): 0.}))
    chk("写法:同时有输和测不出 → 两个都点名", "Greedy(输)" in L[5][2] and "SoC-0.2(测不出差别)" in L[5][2])
    chk("写法:降幅区间含 0 会标出", "区间含 0" in V(synth({(4, a): 0. for a in GAP}))[0][3][2])
    # 全流程(临时目录,假数)
    h0, g0 = H.HERE, H.FG
    tmp = tempfile.mkdtemp(prefix="H_selftest_")
    try:
        H.FG, H.HERE = tmp, os.path.join(tmp, "addendum_H")
        for d in ("addendum_H/out", "addendum_H/specs", "addendum/report", "addendum_F/report", "addendum_G/report"):
            os.makedirs(os.path.join(tmp, d))
        Dz = synth()

        def fake(st, drop=(), add="a"):
            s = HS.formal(st); json.dump(s, open(os.path.join(H.HERE, "specs", f"H_{st}.json"), "w"))
            with open(os.path.join(H.HERE, "out", f"H_{st}.jsonl"), "w") as f:
                for (N, K, sc), seed, rho, lab, cf in HR.expand(s):
                    x = {a: v_ for a, v_ in Dz[lab, N, K, rho, seed].items() if (a, lab, N, K, rho, seed) not in drop}
                    f.write(json.dumps(dict(exp="H", stage=st, N=N, K=K, sc=sc, seed=seed, rho_net=rho, label=lab, cfg_hash=HR.cfg_hash(cf), arms=s["arms"], arms_hash=HR.cfg_hash(s["arms"]), code_sha="c", add_sha=add, prereg_sha256="p", appendix_sha256="q",
                                            J={a: v_["J"] for a, v_ in x.items()}, m={a: dict(v_["m"], ebal_resid=0.0) for a, v_ in x.items()}, err={a: "timeout" for a in H.ARMS if a not in x}, consist={}, econsist={})) + "\n")
        T = prev128()
        parts = {"addendum/report/E1": T[:72], "addendum/report/E2": T[72:96], "addendum_F/report/F": T[96:120]}
        for n, x in parts.items():
            json.dump(dict(tests=x), open(os.path.join(tmp, n + ".json"), "w"))
        sh = {k: HR.sha256_file(os.path.join(tmp, n + ".json")) for k, n in zip(("E1", "E2", "F"), parts)}
        json.dump(dict(tests=T[120:], combined=T, read_only_sha256=sh), open(os.path.join(tmp, "addendum_G/report/G.json"), "w"))
        fake("cond"); fake("scale", drop={("gpred_F", "A", 25, 55, 1.2, 85003)})
        with contextlib.redirect_stdout(io.StringIO()):
            H.cmd_formal(strict=False)
        js, md = H_js(), open(os.path.join(H.HERE, "report", "H.md")).read()
        j = {(r["cond"], r["o"]): r for r in js["tests"]}
        chk("全流程:读两个 spec → 40 项全胜、168 项、超时的那个种子剔除 1、总说法对、记 4 个只读哈希", [r["tier"] for r in js["tests"]] == ["胜"] * 40 and len(js["combined"]) == 168 and j[8, "gpred"]["excluded"] == 1 and j[8, "fluid"]["excluded"] == 0 and "可以写" in md and set(js["read_only_sha256"]) == {"E1", "E2", "F", "G"})
        chk("默认(strict)时版本不同就拒绝", refused(H.cmd_formal))
        fake("scale", add="b"); chk("两个 spec 代码版本不同 → 拒绝", refused(lambda: H.cmd_formal(False), "不同的代码"))
        fake("scale"); p = os.path.join(H.HERE, "out", "H_cond.jsonl"); ls = open(p).readlines()
        open(p, "w").writelines(ls[:-1]); chk("少一行 → 不汇总", refused(lambda: H.cmd_formal(False), "没有全部完成"))
        fake("cond", drop={(a, "A", 9, 20, r, s) for a in ("pdws", "dws0") for r in HS.RH for s in range(85000, 85020)})
        chk("出错超过条目 1% → 不汇总", refused(lambda: H.cmd_formal(False), "没有全部完成"))
        fake("cond"); json.dump(dict(tests=T[:72], x=1), open(os.path.join(tmp, "addendum/report/E1.json"), "w"))
        chk("补充 E 的报告被换过 → 拒绝", refused(lambda: H.cmd_formal(False), "不是同一份"))
    finally:
        H.HERE, H.FG = h0, g0
        shutil.rmtree(tmp)
    if os.path.exists(os.path.join(H.FG, "addendum_G", "report", "G.json")):
        pr, _ = H.read_prev()
        chk("真的 128 项读得到,和补充 G 合并表的 p 一一相同(只读)", len(pr) == 128)
    # 种子保护、启动拒绝、文件名
    F = dict(exp="H"); no = lambda s, p, f=None: refused(lambda: HR._allowed(s, p, f))
    chk("种子:80000–84999、85040、90999、91002–91019 对 regress/formal 全拒绝", all(no(s, p, f) for s in (80000, 81000, 82000, 83000, 84000, 84079, 84999, 85040, 90999, 91002, 91019) for p, f in (("regress", None), ("formal", F))))
    chk("种子:85000–85039 没有正式放行就拒绝;91000、91001 检查放行、formal 拒绝", all(no(s, p) for s in (85000, 85039) for p in ("regress", "formal")) and not no(91000, "regress") and not no(91001, "regress") and no(91000, "formal", F))
    HR._G.clear()
    chk("没过 set_guard,两个实例入口都拒绝;放行 91000 后要 91001、85000 仍拒绝", refused(lambda: HR.guarded_prepare(9, 20, 1, 91000, 1.0, dict(pos_sigma=0.)), "放行") and refused(lambda: HR.guarded_occ_sample(9, 20, 1, 91000, 0), "放行")
        and (HR.set_guard("regress", (91000, 91001)) or all(refused(lambda s=s: HR.guarded_occ_sample(9, 20, 1, s, 0), "放行") for s in (91001, 85000))))
    HR._G.clear()
    p0 = HR.PREREG_SHA
    HR.PREREG_SHA = ""; a_ = refused(lambda: HR.check_spec(HS.formal("cond")), "没冻结") and refused(lambda: HR.formal_check(HS.formal("cond"), "x"), "没冻结") and not refused(lambda: HR.check_spec(HS.all_specs()["REG_cond"]))
    HR.PREREG_SHA = "x"; fs = HS.formal("scale")
    b_ = not refused(lambda: HR.check_spec(fs)) and all(refused(lambda z=z: HR.check_spec({**fs, **z})) for z in (dict(seeds=[85000, 85041]), dict(rhos=[1.0]), dict(memo_max=40), dict(arms=fs["arms"][:5]), dict(cfgs=HS.CONDS), dict(purpose="regress")))
    HR.PREREG_SHA = p0
    chk("规则没冻结 → 正式段拒绝、检查放行;冻结后只放行写死的 spec,种子、ρ、方法、条件改一点都拒绝", a_ and b_)
    if not os.path.exists(HR.APPENDIX):
        chk("没有附录 → 正式放行失败,没有写锁文件", refused(lambda: HR.formal_check(HS.formal("cond"), "H_cond.json")) and not os.path.exists(HR.LOCK))
    fp = {HR.fut_path(N, K, sg, 91000, 30) for N, K, _ in HS.MAIN + HS.SCALE for sg in (0., .02, .2)}
    op = {HR.occ_path(N, K, 91000, i) for N, K, _ in HS.MAIN + HS.SCALE for i in range(4)}
    sn = {HR.sched_name(dict(N=N, K=K, seed=91000, rho_net=1.0, label="A")) for N, K, _ in HS.MAIN + HS.SCALE}
    chk("文件名:预测量按 N、K、视图,占用样本按 N、K、样本号,排程按 N、K,都不撞名", (len(fp), len(op), len(sn)) == (18, 24, 6))
    print(f"自检:过 {ok[0]},不过 {ok[1]}")
    return ok[1] == 0


def H_js():
    with open(os.path.join(H.HERE, "report", "H.json")) as f:
        return json.load(f)
