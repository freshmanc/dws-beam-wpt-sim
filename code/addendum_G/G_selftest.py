"""addendum_G/G_selftest.py —— §8 第 8 项:汇总脚本在合成数据上自检(已知答案;不生成任何实例)。由 G_summ.py selftest 调用。"""
from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
import os
import shutil
import tempfile

import numpy as np

import G_run as GR
import G_summ as G

S6, FS, GS = G.S6, G.FS, G.GS
CELLS, OVER = G.CELLS, G.OVER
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


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


near = lambda a, b, e=1e-12: abs(a - b) <= e
AD = {"soc02": "soc02_F", "greedy": "greedy_F", "gpred": "gpred_F", "fluid": "fluid_adopt"}
GAP = {"dws0": .01, "soc02_F": .03, "greedy_F": .02, "gpred_F": .04, "fluid_adopt": .05, "fluid_def": .06}


def synth(over={}, seeds=G.GSEEDS, gap=GAP):
    """over[(臂, ρ)] 改成别的差。U_mean = J − 0.01、U_max = J + 0.01。"""
    D = {}
    for c in CELLS:
        for i, s in enumerate(seeds):
            p = .1 + 1e-4 * i
            x = {"pdws": p, **{a: p + over.get((a, c[1]), g) + 1e-5 * (i - 39.5) for a, g in gap.items()}}
            D[(*c, s)] = {a: dict(J=j, m=dict(U_mean=j - .01, U_max=j + .01)) for a, j in x.items()}
    return D


def fake_E():
    return [dict(family="X", id="x", N=9, rho=1.0, p=.5, p_holm=1.0, incomplete=False) for _ in range(96)]


def fake_F(bad={}):
    """补充 F 的 24 项:真实情形是只有 ρ=1.2 全胜;其余每个 ρ 放一个小输。"""
    T = [dict(family="FX3", id="f", o=m, N=c[0], rho=c[1], p=1e-12, p_holm=2e-11, incomplete=False, tier="小输" if m == "greedy" and c[0] == 9 and c[1] < 1.2 else "胜") for m in G.M3 for c in CELLS]
    for t in T:
        t.update(bad.get((t["o"], t["N"], t["rho"]), {}))
    return dict(tests=T, estimates=[dict(cells="ρ≥1.0 六格", o="三者中最强", which="greedy", r=.0985, ci=[.0876, .1107])])


DF = {k: {a.replace("_F", "_adopt"): v for a, v in x.items()} for k, x in synth(seeds=G.FSEEDS).items()}


def main():
    # 1. 检验、Holm、五档
    v = np.arange(1, 11) / 1000
    chk("Wilcoxon:10 个全正且互不相同 → 2/2^10;[1,2,3,-4] → 0.875;全 0 → p=1 标全平", near(S6.wilcoxon_p(v)[0], 2 / 2 ** 10) and near(S6.wilcoxon_p([1, 2, 3, -4])[0], .875) and S6.wilcoxon_p(np.zeros(8)) == (1.0, True))
    chk("Holm 手算:[0.01,0.04,0.03,0.005] → [0.03,0.06,0.06,0.02]", np.allclose(S6.holm([.01, .04, .03, .005]), [.03, .06, .06, .02]))
    chk("五档(含方向不一致)", [S6.tier(*x) for x in ((True, .02, .02), (True, .005, .005), (False, .02, .02), (True, -.005, -.005), (True, -.02, -.02), (True, .02, -.001))] == ["胜", "小胜", "测不出差别", "小输", "输", "方向不一致"])
    # 2. 网格(照规则 §4 另写一遍)
    g = {a[0]: a[2] for a in GS.grid1()}
    LD = [(0, 0), (1, 0), (0, 1), (1, 1)]
    w = [(L, D, B, b, None, m, 1e6) for (L, D), (B, b), m in itertools.product(LD, [("B0", None), ("B1", None), ("B2", .2), ("B2", .5)], (0, 1, 4))] \
        + [(L, D, "B3", None, be, m, 1e6) for (L, D), be, m in itertools.product([LD[0], LD[2], LD[3]], (3, 30, 300), (1, 4))] \
        + [(L, D, B, b, None, 1, 0) for (L, D), (B, b) in itertools.product([LD[0], LD[2], LD[3]], [("B0", None), ("B2", .5)])]
    tup = lambda k: (k["L"], k["D"], k["B"], k.get("b"), k.get("beta"), k["m"], k["Q"])
    chk("第一段 72 组逐组相同,c=0.5、M=4;R02 = 原版,R14 = 原版+S;72 组互不相同", [tup(k) for k in g.values()] == w and list(g) == [f"R{i:02d}" for i in range(1, 73)] and all((k["c"], k["M"]) == (.5, 4) for k in g.values())
        and g["R02"] == GS.ORIG == dict(c=.5, M=4, m=1, L=0, D=0, B="B0", Q=1e6) and g["R14"] == dict(GS.ORIG, L=1) and len({json.dumps(k, sort_keys=True) for k in g.values()}) == 72)
    g2 = {a[0]: a[2] for a in GS.grid2(g["R60"])}
    chk("第二段:R73–R79 按 c、M 的顺序去掉 (0.5,4),R80 是 m=16;其余参数同第一段选中的", [(i, k["c"], k["M"], k["m"]) for i, k in g2.items()] == [("R73", .125, 4, g["R60"]["m"]), ("R74", .125, 16, g["R60"]["m"]), ("R75", .25, 4, g["R60"]["m"]),
        ("R76", .25, 16, g["R60"]["m"]), ("R77", .5, 16, g["R60"]["m"]), ("R78", 1., 4, g["R60"]["m"]), ("R79", 1., 16, g["R60"]["m"]), ("R80", .5, 4, 16)] and all({x: k[x] for x in ("L", "D", "B", "Q", "beta")} == {x: g["R60"][x] for x in ("L", "D", "B", "Q", "beta")} for k in g2.values()))
    # 3. 选参、端点、采用规则
    chk("选参:平局里有原版取原版;没有原版取编号小;刚过 0.1% 不算平局", G.select({"R02": 1.0005, "R01": 1.0, "R50": .9999}) == ("R02", ["R01", "R02", "R50"]) and G.select({"R02": 1.1, "R30": 1.0, "R07": 1.0009}) == ("R07", ["R07", "R30"]) and G.select({"R02": 1.00101, "R09": 1.0}) == ("R09", ["R09"]))
    al = list(g.values())
    chk("端点:R02 无(m=1 在中间);R01 m 最小;R09(b=0.2,m=4)m 最大、b 最小;R50(β=3,m=4)m 最大、β 最小", G.endpoints(g["R02"], al) == [] and G.endpoints(g["R01"], al) == ["m=0(最小)"] and G.endpoints(g["R09"], al) == ["m=4(最大)", "b=0.2(最小)"] and G.endpoints(g["R50"], al) == ["m=4(最大)", "beta=3(最小)"])
    chk("采用:取最小;完全相等按 乙、甲、甲S;乙=甲S 时它排在甲前面", FS.adopt_rule([("乙", .4), ("甲", .4), ("甲S", .4)]) == "乙" and FS.adopt_rule([("乙", .5), ("甲", .4), ("甲S", .4)]) == "甲" and FS.adopt_rule([("乙", .5), ("甲", .4), ("甲S", .3)]) == "甲S"
        and G.adopt_list("fluid_defS")[0] == ("乙=甲S", "fluid_defS") and G.adopt_list("fluid_def")[0] == ("乙=甲", "fluid_def") and len(G.adopt_list(None)) == 3)
    # 4. GX
    R = G.gx(synth({("fluid_adopt", .9): -.02, ("fluid_adopt", 1.0): -.005, ("fluid_adopt", 1.1): .005}), G.GSEEDS, "fluid_adopt")
    chk("GX:8 个;植入 −0.02/−0.005/+0.005/+0.05 → 输/小输/小胜/胜;p_Holm = 族内手算", [(r["N"], r["tier"]) for r in R] == [(N, t) for N in (9, 16) for t in ("输", "小输", "小胜", "胜")] and np.allclose([r["p_holm"] for r in R], S6.holm([r["p"] for r in R])) and near(R[0]["p"], S6.wilcoxon_p([-.02 + 1e-5 * (i - 39.5) for i in range(80)])[0], 1e-15))
    D8 = synth()
    for s in G.GSEEDS[:8]:
        del D8[9, 1.0, s]["fluid_adopt"]
    a8 = G.gx(D8, G.GSEEDS, "fluid_adopt")[1]
    del D8[9, 1.0, G.GSEEDS[8]]["pdws"]
    a9 = G.gx(D8, G.GSEEDS, "fluid_adopt")
    chk("剔除 8/80 照常检验;9/80 记未完成、p=1、族仍是 8", a8["excluded"] == 8 and a8["tier"] == "胜" and a9[1]["tier"] == "未完成" and a9[1]["p"] == 1.0 and len(a9) == 8 and not a9[1]["sig"])
    # 5. 128 项合并 Holm
    E, F = fake_E(), fake_F()
    for i, r in enumerate(F["tests"]):
        r["p"] = 10. ** -(10 + i % 5)
    C = G.combine(E, F["tests"], R)
    ps = [x["p"] for x in E + F["tests"] + R]
    o = np.argsort(ps, kind="stable"); run, hand = 0., [0.] * 128
    for i, k in enumerate(o):
        run = max(run, min(1., (128 - i) * ps[k])); hand[k] = run
    chk("合并 Holm:128 项 = 手算;原 p 不变;项数不对就拒绝", len(C) == 128 and np.allclose([x["p_holm_all"] for x in C], hand, rtol=1e-12) and [x["p"] for x in C] == ps and refused(lambda: G.combine(E[:95], F["tests"], R)))
    # 6. §7 写法
    M0, O0 = dict(which="greedy", r=.09, ci=[.07, .11]), dict(r=.3, ci=[.2, .4], lower=False)
    def V(over={}, bad={}, main=M0, orig=O0):
        f = fake_F(bad)
        return G.verdict(G.combine(fake_E(), f["tests"], G.gx(synth(over), G.GSEEDS, "fluid_adopt")), main, orig, f["estimates"][0])
    has = lambda L, *ws: any(all(w in x for w in ws) for x in L)
    chk("§7:GX 在 ρ=1.2 两项成立 → “对四个对照只在 ρ=1.2 时更好”;补充 F 的小输照旧点出", has(V(), "对四个对照只在 ρ=1.2 时更好") and has(V(), "摘要必须点出", "Greedy N9 ρ=1.0 小输(补充 F)", "Greedy N9 ρ=1.1") and not has(V(), "摘要必须点出", "ρ=0.9"))
    chk("§7:GX 在 ρ=1.2 测不出 → 不按 ρ 概括并点名;小胜也算成立", has(V({("fluid_adopt", 1.2): 0.}), "不写按 ρ 概括") and has(V({("fluid_adopt", 1.2): 0.}), "点名", "Fluid-RS N9 ρ=1.2 测不出差别") and has(V({("fluid_adopt", 1.2): .005}), "只在 ρ=1.2"))
    chk("§7:GX 在 ρ=1.0 小输 → 摘要点出并标 GX", has(V({("fluid_adopt", 1.0): -.005}), "摘要必须点出", "Fluid-RS N16 ρ=1.0 小输(GX)"))
    chk("§7:族内判胜但合并 Holm 不显著 → 不成立,点名并注明", has(V(bad={("gpred", 16, 1.2): dict(p=.01, p_holm=.04)}), "不写按 ρ 概括") and has(V(bad={("gpred", 16, 1.2): dict(p=.01, p_holm=.04)}), "点名", "Greedy-P N16 ρ=1.2 胜,合并 Holm 下不显著"))
    chk("§7:ρ=1.1 全部成立(和补充 F 矛盾)→ 停下查错", has(V(bad={("greedy", 9, 1.1): dict(tier="胜")}), "先查错") and not has(V(), "先查错"))
    chk("§7:区间含 0 / r 为负 → 不写“更低”;正常 → 可写", has(V(main=dict(M0, ci=[-.01, .1])), "照实写测不出") and has(V(main=dict(M0, r=-.02, ci=[-.03, -.01])), "照实写更高") and has(V(), "可以写“更低”"))
    chk("§7:原版低于采用版 → 写明并给对原版的 r;否则不出现;补充 F 的主要数字同处给出", has(V(orig=dict(O0, lower=True)), "原版 Fluid-RS", "+30.00%") and not has(V(), "原版 Fluid-RS") and has(V(), "前一批种子", "+9.85%"))
    # 7. 估计值:整簇重抽、最强的选法、缺格
    rng = np.random.default_rng(5)
    Dr = {(*c, s): {k: dict(J=float(x), m=dict(U_mean=float(x) * .8, U_max=float(x) * 1.2)) for k, x in zip(["pdws", "dws0", *AD.values(), "fluid_def"], rng.uniform(.1, .3, 7))} for c in CELLS for s in G.GSEEDS}
    for c in OVER:
        for s in G.GSEEDS:
            Dr[(*c, s)]["fluid_adopt"]["J"] *= .8
    for s in G.GSEEDS:
        Dr[9, 1.2, s]["soc02_F"]["J"] *= .3
    es = {(x["cells"], x["o"]): x for x in G.estimates(Dr, G.GSEEDS, AD)}
    pa, oa = (np.array([[Dr[(*c, s)][a]["J"] for c in OVER] for s in G.GSEEDS]) for a in ("pdws", "fluid_adopt"))
    ix = np.random.default_rng(0).integers(0, 80, (10000, 80))
    bt = [1 - pa[r_].sum() / oa[r_].sum() for r_ in ix]
    x = es["ρ≥1.0 六格", "四者中最强"]
    chk("整簇重抽:六格 r 和区间 = 逐次手算(同一组种子下标用于全部六格)", x["which"] == "fluid" and near(x["r"], 1 - pa.sum() / oa.sum()) and near(x["ci"][0], np.percentile(bt, 2.5), 1e-10) and near(x["ci"][1], np.percentile(bt, 97.5), 1e-10))
    De = synth(gap={**GAP, "soc02_F": .02, "fluid_adopt": .02})
    chk("“四者中最强”按各格组选:N9 ρ=1.2 是 SoC-0.2;完全相等按 SoC-0.2、Greedy、Greedy-P、Fluid-RS;共 12 组 × 5 个", es["N9 ρ=1.2", "四者中最强"]["which"] == "soc02" and len(es) == 60 and G.strongest(De, G.GSEEDS, OVER, AD) == "soc02"
        and G.strongest(synth(gap={**GAP, "fluid_adopt": .02}), G.GSEEDS, OVER, AD) == "greedy")
    Dk = copy.deepcopy(Dr); del Dk[16, 1.0, G.GSEEDS[3]]["gpred_F"]
    e2 = {(x["cells"], x["o"]): x["dropped"] for x in G.estimates(Dk, G.GSEEDS, AD)}
    chk("缺一格的种子整个不用:六格 Greedy-P、最强各剔除 1;Fluid-RS 和 ρ≥1.1 不受影响", [e2[k] for k in (("ρ≥1.0 六格", "Greedy-P"), ("ρ≥1.0 六格", "四者中最强"), ("ρ≥1.0 六格", "Fluid-RS"), ("ρ≥1.1 四格", "四者中最强"))] == [1, 1, 0, 0])
    tb = G.two_batches(DF, Dr, AD)[1]
    fa, fb = (np.array([sum(DF[(*c, s)][a]["J"] for c in OVER) for s in G.FSEEDS]) for a in ("pdws", "greedy_adopt"))
    ga, gb = (np.array([sum(Dr[(*c, s)][a]["J"] for c in OVER) for s in G.GSEEDS]) for a in ("pdws", "greedy_F"))
    i1 = np.random.default_rng(1).integers(0, 80, (10000, 80))
    dd = [(1 - ga[q].sum() / gb[q].sum()) - (1 - fa[p].sum() / fb[p].sum()) for p, q in zip(ix, i1)]
    chk("两批六格 r 之差和区间 = 手算(两批各自重抽)", near(tb["diff"], (1 - ga.sum() / gb.sum()) - (1 - fa.sum() / fb.sum())) and near(tb["ci"][0], np.percentile(dd, 2.5), 1e-10) and near(tb["ci"][1], np.percentile(dd, 97.5), 1e-10))
    ou, lam = G.outage(synth(), G.GSEEDS, AD)
    q = {(x["o"], x["lam"]): x["r"] for x in lam}
    pm = 6 * (.1 + 1e-4 * 39.5)
    chk("断电拆分和换 λ:λ=0.5 与 J 的 r 相同;λ=0、1 = 手算;每格 7 个臂", near(q["Greedy", .5], 1 - pm / (pm + .12)) and near(q["Greedy", 0], 1 - (pm - .06) / (pm + .06)) and near(q["Greedy", 1], 1 - (pm + .06) / (pm + .18)) and len(ou) == 56 and len(lam) == 20)
    # 8. 全流程:合成输出 → select1 → select2 → adopt → formal(临时目录,只写假数,不生成实例)
    h0, e0, f0 = G.HERE, G.E_DIR, G.F_DIR
    tmp = tempfile.mkdtemp(prefix="G_selftest_")
    try:
        G.HERE, G.E_DIR, G.F_DIR = (os.path.join(tmp, x) for x in "GEF")
        for d_ in ("G/out", "G/specs", "E/report", "F/report", "F/out"):
            os.makedirs(os.path.join(tmp, d_))
        d0, GS.D = GS.D, os.path.join(tmp, "G", "specs")
        try:
            GS.main()                                           # 重新生成没填过的 spec
        finally:
            GS.D = d0

        def fake(n, Jf, drop=(), add="a"):
            s = G.rd_spec(n)
            with open(G.out_path(n), "w") as f:
                for (N, K, sc), seed, rho, lab, cf in GR.expand(s):
                    J = {a[0]: Jf(a[0], N, rho, seed, lab) for a in s["arms"] if (a[0], seed, N) not in drop}
                    f.write(json.dumps(dict(exp=s["exp"], stage=s["stage"], N=N, K=K, sc=sc, seed=seed, rho_net=rho, label=lab, cfg_hash=GR.cfg_hash(cf), arms=s["arms"], arms_hash=GR.cfg_hash(s["arms"]), code_sha="c", add_sha=add,
                                            prereg_sha256="p", appendix_sha256=None, J=J, m={a: dict(ebal_resid=0.0, U_mean=j - .01, U_max=j + .01) for a, j in J.items()},
                                            err={a[0]: "timeout" for a in s["arms"] if a[0] not in J}, consist={}, econsist={}, info={})) + "\n")
        base = lambda N, rho, seed, lab: .1 + .1 * (rho - .9) + 1e-4 * (seed % 1000) + (.01 if lab == "A" else 0) + N * 1e-3
        J1 = lambda best: (lambda a, N, rho, s, lab: base(N, rho, s, lab) + best.get(a, .03))
        fake("G_tune1", J1({"R58": .0, "R61": .005, "R30": -.01}), drop={("R30", 91000, 9)})
        quiet(G.cmd_select1); s2 = G.rd_spec("G_tune2"); p1 = G.rd(os.path.join(G.HERE, "params", "G_select1.json"))
        chk("全流程 select1:选中 R58,出错的 R30(J 更低)不入选;自动生成第二段 8 组,参数齐全", p1["sel"] == "R58" and p1["errors"] == {"R30": 3} and "R30" not in p1["S_table"] and [a[0] for a in s2["arms"]] == [f"R{i}" for i in range(73, 81)] and not GR.nulls(s2["arms"])
            and s2["seeds"] == [91000, 91010] and s2["stage"] == "tune2" and s2["arms"][0][2] == dict(g["R58"], c=.125))
        fake("G_tune2", J1({"R76": -.02, "R80": -.01}))
        quiet(G.cmd_select2); p2 = G.rd(os.path.join(G.HERE, "params", "G_select.json")); cs = G.rd_spec("G_confirm")
        chk("全流程 select2:在 80 组里选中 R76,填进确认段(3 个臂,M=16)", p2["sel"] == "R76" and len(p2["S_table"]) == 79 and [a[0] for a in cs["arms"]] == ["fluid_sel", "fluid_def", "fluid_defS"] and cs["arms"][0][2] == dict(g["R58"], c=.25, M=16) and GR.need_M(cs) == 16)
        s_ = G.rd_spec("G_confirm"); s_["arms"] = [["fluid_sel", "fluid_x", None], *s_["arms"][1:]]; G_blank = json.dumps(s_)
        fake("G_tune2", J1({"R76": -.02}), add="b")
        chk("两段代码版本不同 → 拒绝", refused(G.cmd_select2, "版本不同"))
        for best, want_sel, same, n_arm in (({"R58": .0}, "R58", None, 3), ({"R02": .0, "R01": .0}, "R02", "fluid_def", 2), ({"R14": .0}, "R14", "fluid_defS", 2)):
            open(G.spec_path("G_confirm"), "w").write(G_blank); os.remove(G.spec_path("G_tune2"))
            fake("G_tune1", J1(best)); quiet(G.cmd_select1); fake("G_tune2", J1({})); quiet(G.cmd_select2)
            p_ = G.rd(os.path.join(G.HERE, "params", "G_select.json"))
            chk(f"选中 {want_sel}:确认段 {n_arm} 个臂,相同的不重复跑", p_["sel"] == want_sel and p_["same_as"] == same and len(G.rd_spec("G_confirm")["arms"]) == n_arm)
        open(G.spec_path("G_confirm"), "w").write(G_blank); os.remove(G.spec_path("G_tune2"))
        fake("G_tune1", J1({"R58": .0})); quiet(G.cmd_select1); fake("G_tune2", J1({"R76": -.02})); quiet(G.cmd_select2)
        cf = lambda q_: (lambda a, N, rho, s, lab: base(N, rho, s, lab) + q_[a] * (3 if lab == "lin" and a == "fluid_sel" else 1))
        F_blank = open(G.spec_path("G_formal")).read()
        fake("G_confirm", cf(dict(fluid_sel=.01, fluid_def=.021, fluid_defS=.03)))
        chk("第 5 项不过 → adopt 停下,不填正式 spec", refused(lambda: G.cmd_adopt(lambda: False), "第 5 项") and open(G.spec_path("G_formal")).read() == F_blank)
        quiet(G.cmd_adopt, lambda: True); q1, f1 = G.rd(os.path.join(G.HERE, "params", "G_adopt.json")), G.rd_spec("G_formal")
        t1 = open(G.spec_path("G_formal")).read(); quiet(G.cmd_adopt, lambda: True)
        chk("采用乙(线性 0.03+曲线A 0.01 = 0.04 < 甲 0.042):正式段 7 个臂,不看单独一种整流;再跑一次不变", q1["version"] == "乙" and q1["config"] == "R76" and [a[0] for a in f1["arms"]] == ["pdws", "dws0", "fluid_adopt", "fluid_def", "soc02_F", "greedy_F", "gpred_F"] and f1["adopt_same"] == {} and f1["arms"][2][2] == dict(g["R58"], c=.25, M=16)
            and not GR.nulls(f1["arms"]) and open(G.spec_path("G_formal")).read() == t1)
        open(G.spec_path("G_formal"), "w").write(F_blank)
        fake("G_confirm", cf(dict(fluid_sel=.02, fluid_def=.021, fluid_defS=.03)))
        quiet(G.cmd_adopt, lambda: True); f2 = G.rd_spec("G_formal")
        chk("采用甲(原版):正式段少跑一个臂", f2["adopt_same"] == {"fluid_adopt": "fluid_def"} and [a[0] for a in f2["arms"]] == ["pdws", "dws0", "fluid_def", "soc02_F", "greedy_F", "gpred_F"])
        fake("G_confirm", cf(dict(fluid_sel=.02, fluid_def=.021, fluid_defS=.03)), drop={("fluid_defS", 91010, 9)})
        chk("确认段有出错 → 停下", refused(lambda: G.cmd_adopt(lambda: True)))
        for i, (n, k_) in enumerate((("E1", 72), ("E2", 24))):
            json.dump(dict(tests=fake_E()[:k_]), open(os.path.join(G.E_DIR, "report", n + ".json"), "w"))
        Fj = dict(fake_F(), E_report_sha256={n: GR.sha256_file(os.path.join(G.E_DIR, "report", n + ".json")) for n in ("E1", "E2")})
        json.dump(Fj, open(os.path.join(G.F_DIR, "report", "F.json"), "w"))
        with open(os.path.join(G.F_DIR, "out", "F_formal.jsonl"), "w") as f:
            for (N, rho, s), x in DF.items():
                f.write(json.dumps(dict(N=N, rho_net=rho, seed=s, J={a: v_["J"] for a, v_ in x.items()})) + "\n")
        gj = dict(GAP, pdws=0)
        for tag, blk in (("采用版不是原版", t1), ("采用版就是原版", json.dumps(f2))):
            open(G.spec_path("G_formal"), "w").write(blk)
            fake("G_formal", lambda a, N, rho, s, lab: base(N, rho, s, lab) + gj[a] + 1e-6 * (s - 84000) * (a != "pdws"))
            quiet(G.cmd_formal, strict=False)
            js, md = G.rd(os.path.join(G.HERE, "report", "G.json")), open(os.path.join(G.HERE, "report", "G.md")).read()
            P0 = np.mean([base(N, r, s, "A") for N, r in OVER for s in G.GSEEDS])
            chk(f"全流程 formal({tag}):主要数字 = 手算;8 项全胜;128 项;结论句对", near(js["estimates"][0]["r"], 1 - P0 / (P0 + .02 + 1e-6 * 39.5), 1e-9) and js["estimates"][0]["which"] == "greedy" and [t["tier"] for t in js["tests"]] == ["胜"] * 8
                and len(js["combined"]) == 128 and "只在 ρ=1.2 时更好" in md and len(js["describe"]) == 7 and set(js["read_only_sha256"]) == {"E1", "E2", "F", "F_formal"} and tag in md)
        L_ = open(G.out_path("G_formal")).readlines()
        open(G.out_path("G_formal"), "w").writelines(L_[:-1])
        chk("正式段少一行 → 不汇总", refused(lambda: G.cmd_formal(strict=False), "没有全部完成"))
        open(G.out_path("G_formal"), "w").writelines(L_)
        json.dump(dict(tests=fake_E()[:72], x=1), open(os.path.join(G.E_DIR, "report", "E1.json"), "w"))
        chk("补充 E 的报告被换过 → 拒绝", refused(lambda: G.cmd_formal(strict=False), "不是同一份"))
    finally:
        G.HERE, G.E_DIR, G.F_DIR = h0, e0, f0
        shutil.rmtree(tmp)
    # 9. 种子保护、冻结(只核放行逻辑,不生成实例)
    no = lambda s, p, f=None: refused(lambda: GR._allowed(s, p, f))
    chk("种子:80000–83999、84080、90999、91020 对 dev/regress/formal 全拒绝", all(no(s, p, f) for s in (80000, 81000, 81999, 82000, 83000, 83079, 83999, 84080, 90999, 91020) for p, f in (("dev", None), ("regress", None), ("formal", dict(exp="G")))))
    chk("种子:84000–84079 没有正式放行就拒绝;91000–91019 开发放行、formal 拒绝", all(no(s, p) for s in (84000, 84079) for p in ("dev", "regress", "formal")) and not no(91000, "dev") and not no(91019, "regress") and no(91000, "formal", dict(exp="G")))
    GR._G.clear()
    chk("没过 set_guard:实例和占用样本两个入口都拒绝;放行 91000 后要 91001、84000 仍拒绝", refused(lambda: GR.guarded_prepare(9, 20, 1, 91000, 1.0, None), "放行") and refused(lambda: GR.guarded_occ_sample(9, 20, 1, 91000, 0), "放行")
        and (GR.set_guard("dev", (91000, 91001)) or all(refused(lambda s=s: GR.guarded_occ_sample(9, 20, 1, s, 0), "放行") for s in (91001, 84000))))
    GR._G.clear()
    p0, sp = GR.PREREG_SHA, dict(GS.tune("tune1", GS.grid1()), timeout_s=7200, cases=GS.CASES)
    sm = G.rd_spec("SMOKE_G"); rg = G.rd_spec("REG_pairs")
    GR.PREREG_SHA = ""
    a_ = refused(lambda: GR.check_spec(sp), "没冻结") and not refused(lambda: GR.check_spec(sm)) and not refused(lambda: GR.check_spec(rg))
    GR.PREREG_SHA = "x"
    b_ = not refused(lambda: GR.check_spec(sp)) and refused(lambda: GR.check_spec(dict(sp, seeds=[91000, 91020]))) and refused(lambda: GR.check_spec(dict(sp, arms=[["a", "fluid_x0", GS.ORIG]]))) and refused(lambda: GR.check_spec(dict(sp, arms=[["a", "fluid_x", dict(GS.ORIG, B="Bpos")]])))
    GR.PREREG_SHA = p0
    chk("规则没冻结 → 选参拒绝,SMOKE、REG 放行;冻结后选参放行,种子段写错、用检查专用版本仍拒绝", a_ and b_)
    if not os.path.exists(GR.APPENDIX):
        chk("没有附录 → 正式放行失败,且没有写锁文件", refused(lambda: GR.formal_check(G.rd_spec("G_formal"), G.spec_path("G_formal"))) and not os.path.exists(GR.LOCK))
    print(f"第 8 项 自检:过 {ok[0]},不过 {ok[1]}")
    return ok[1] == 0

