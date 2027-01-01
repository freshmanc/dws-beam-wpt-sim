"""addendum_G/G_summ.py —— 预注册补充 G 的两段选参、确认与采用、正式段检验和汇总。

用法(输出固定在 out/<spec 名>.jsonl,spec 固定在 specs/):
  python G_summ.py selftest     合成数据自检(§8 第 8 项);不生成任何实例
  python G_summ.py select1      第一段 72 组里选,生成第二段的 specs/G_tune2.json(§4、§5.1)
  python G_summ.py select2      全部 80 组里选,填 G_confirm
  python G_summ.py adopt        先核 §8 第 5 项(确认段原版对冻结代码),再按 §5.3 定采用版,填 G_formal
  python G_summ.py formal       正式段全部完成且核查通过才计算(§6、§7)
定参结果写 params/*.json;汇总写 report/G.md 和 G.json。
统计函数用冻结的 sim_v2/summ_s6.py;配对、整簇重抽、端点等直接用 F_summ.py(与补充 F 的原件相同,只用它的纯函数)。
补充 E、F 的东西(E1.json、E2.json、F.json、F_formal.jsonl)只读,并记 SHA-256。"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(FG, "sim_v2")]
import summ_s6 as S6  # noqa: E402
import F_summ as FS  # noqa: E402
import G_specs as GS  # noqa: E402

E_DIR, F_DIR = os.path.join(FG, "addendum"), os.path.join(FG, "addendum_F")
CELLS, OVER, GROUPS, GOOD, pc = FS.CELLS, FS.OVER, FS.GROUPS, FS.GOOD, FS.pc
GSEEDS, FSEEDS = list(range(84000, 84080)), FS.FSEEDS
NAME = {"soc02": "SoC-0.2", "greedy": "Greedy", "gpred": "Greedy-P", "fluid": "Fluid-RS"}        # 也是并列时的先后顺序(§6)
M3 = ["soc02", "greedy", "gpred"]
RHOS = (0.9, 1.0, 1.1, 1.2)
LAMS = (0, 0.25, 0.5, 0.75, 1)
ORIG_ID, ORIG_S_ID = "R02", "R14"


# ── 读写 ───────────────────────────────────────────────────────────────────────
def spec_path(n):
    return os.path.join(HERE, "specs", n + ".json")


def out_path(n):
    return os.path.join(HERE, "out", n + ".jsonl")


def rd(p):
    with open(p) as f:
        return json.load(f)


def rd_spec(n):
    return rd(spec_path(n))


def wr_spec(n, s):
    with open(spec_path(n), "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1); f.write("\n")
    print("已写", n)


def save(kind, name, obj):
    os.makedirs(os.path.join(HERE, kind), exist_ok=True)
    f = os.path.join(HERE, kind, name)
    with open(f, "w") as g:
        g.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, indent=1))
    print("写出", f)


def load(n):
    """读一个 spec 的输出,核完整性与版本,返回 {label: {(N,ρ,seed): {臂: dict(J,m,E)}}} 和行里的版本。"""
    import G_run as GR
    spec, out = rd_spec(n), out_path(n)
    c = GR.check(spec, out)
    if not c["done"]:
        raise SystemExit(f"{n} 没有全部完成或核查不过,不汇总:{c}")
    D, ver, want = defaultdict(dict), set(), GR.cfg_hash(spec["arms"])
    for d in GR.read_rows(out):
        assert d["arms_hash"] == want, f"{n} 的输出和现在的 spec 参数不同"
        ver.add((d["code_sha"], d["add_sha"], d["prereg_sha256"], d["appendix_sha256"]))
        k = (d["N"], d["rho_net"], d["seed"])
        assert k not in D[d["label"]], k
        D[d["label"]][k] = {m: dict(J=d["J"][m], m=d["m"][m]) for m in d["J"]}
    if len(ver) != 1:
        raise SystemExit(f"{n} 的输出混有不同的代码/规则版本:{ver}")
    return D, ver.pop()


# ── 两段选参(§5.1)──────────────────────────────────────────────────────────
def select(S, orig=ORIG_ID):
    """S:{编号: 六格平均 J 之和}(只含没有出错的组)。S_i ≤ 1.001·S_min 算平局:平局里有原版就取原版,否则取编号小的。"""
    lo = min(S.values())
    tie = sorted(i for i, s in S.items() if s <= 1.001 * lo)
    return (orig if orig in tie else tie[0]), tie


NUMERIC = ("c", "M", "m", "b", "beta")


def endpoints(kw, grid):
    """数值参数 c、M、m、b、β:其余参数都相同的那几组里至少有两个取值,而选中的是最大或最小。L、D、B、Q 是开关,不算。"""
    r = []
    for k in NUMERIC:
        if k in kw:
            vs = sorted({g[k] for g in grid if g.keys() == kw.keys() and all(g[x] == kw[x] for x in kw if x != k)})
            if len(vs) > 1 and kw[k] in (vs[0], vs[-1]):
                r.append(f"{k}={kw[k]:g}({'最小' if kw[k] == vs[0] else '最大'})")
    return r


def tune_sums(n):
    arms = {a[0]: a[2] for a in rd_spec(n)["arms"]}
    D, ver = load(n)
    D = D["lin"]
    assert len(D) == 60 and {k[:2] for k in D} == set(OVER)
    bad = {i: sum(i not in v for v in D.values()) for i in arms}
    return arms, {i: FS.sum_cells(D, i, OVER) for i in arms if not bad[i]}, {i: b for i, b in bad.items() if b}, ver


def show(tag, r):
    vs = f"{r['S'] / r['S_orig'] - 1:+.2%}" if r["S_orig"] else "原版出错"
    print(f"{tag}:选中 {r['sel']} {r['kw']},平局 {r['tie']},端点 {r['endpoints'] or '无'},对原版 {vs},出错 {r['errors'] or '无'}")


def pick(arms, S, err):
    if not S:
        raise SystemExit("没有一组是不出错的,停下待处理")
    sel, tie = select(S)
    return dict(sel=sel, kw=arms[sel], S=S[sel], S_min=min(S.values()), S_orig=S.get(ORIG_ID), tie=tie, endpoints=endpoints(arms[sel], list(arms.values())), errors=err,
                S_table=dict(sorted(S.items(), key=lambda x: x[1])))


def cmd_select1():
    arms, S, err, _ = tune_sums("G_tune1")
    assert arms == {a[0]: a[2] for a in GS.grid1()}
    r = pick(arms, S, err)
    new = dict(GS.tune("tune2", GS.grid2(r["kw"])), timeout_s=7200, cases=GS.CASES)
    if os.path.exists(spec_path("G_tune2")):
        assert rd_spec("G_tune2") == new, "第二段的 spec 已经生成而且不同"
    else:
        wr_spec("G_tune2", new)
    save("params", "G_select1.json", r); show("第一段", r)


def cmd_select2():
    a1, S1, e1, v1 = tune_sums("G_tune1"); a2, S2, e2, v2 = tune_sums("G_tune2")
    assert v1 == v2, "两段的代码版本不同"
    r1 = pick(a1, S1, e1)
    assert a2 == {a[0]: a[2] for a in GS.grid2(r1["kw"])}, "第二段的参数不是由第一段选中的那组来的"
    r = pick({**a1, **a2}, {**S1, **S2}, {**e1, **e2})
    r["same_as"] = "fluid_def" if r["kw"] == GS.ORIG else "fluid_defS" if r["kw"] == GS.ORIG_S else None
    s = rd_spec("G_confirm")
    want = ([] if r["same_as"] else [["fluid_sel", "fluid_x", r["kw"]]]) + [["fluid_def", "fluid_x", GS.ORIG], ["fluid_defS", "fluid_x", GS.ORIG_S]]
    if s["arms"] != want:
        assert s["arms"][0][2] is None, "G_confirm 已填成别的值"
        s["arms"] = want; wr_spec("G_confirm", s)
    save("params", "G_select.json", r); show("两段合起来", r)


# ── 确认段、采用(§5.2、§5.3)─────────────────────────────────────────────────
def adopt_list(same_as):
    """按 乙、甲、甲S 排好的 [(版本名, 臂)];乙和甲或甲S 相同时只跑一次,仍排在乙的位置。"""
    if same_as == "fluid_def":
        return [("乙=甲", "fluid_def"), ("甲S", "fluid_defS")]
    if same_as == "fluid_defS":
        return [("乙=甲S", "fluid_defS"), ("甲", "fluid_def")]
    return [("乙", "fluid_sel"), ("甲", "fluid_def"), ("甲S", "fluid_defS")]


def cmd_adopt(check=None):
    if check is None:
        import G_checks
        check = G_checks.cmd_confirm
    if not check():
        raise SystemExit("确认段对冻结代码不一致(§8 第 5 项),停下待处理")
    P, s = rd(os.path.join(HERE, "params", "G_select.json")), rd_spec("G_confirm")
    arms = {a[0]: a for a in s["arms"]}
    D = load("G_confirm")[0]
    miss = {a: n for a in arms if (n := sum(a not in v for lab in D for v in D[lab].values()))}
    if miss:
        raise SystemExit(f"确认段有出错的臂 {miss},按 §5.3 停下待处理")
    assert set(D) == {"lin", "A"} and all(len(D[lab]) == 80 for lab in D)
    T = adopt_list(P["same_as"])
    assert {al for _, al in T} == set(arms)
    S = {al: {lab: FS.sum_cells(D[lab], al, OVER) for lab in ("lin", "A")} for _, al in T}
    tot = {al: S[al]["lin"] + S[al]["A"] for al in S}
    al = FS.adopt_rule([(al, tot[al]) for _, al in T])
    ver = {b: a for a, b in T}[al]
    q = dict(version=ver, arm=al, kw=arms[al][2], is_orig=al == "fluid_def", S=S, S_total=tot, config=P["sel"] if ver.startswith("乙") else {"甲": ORIG_ID, "甲S": ORIG_S_ID}[ver],
             endpoints=P["endpoints"] if ver.startswith("乙") else [])
    f = rd_spec("G_formal")
    same = {"fluid_adopt": "fluid_def"} if q["is_orig"] else {}
    want = [a for a in f["arms"] if a[0] in ("pdws", "dws0")] + ([] if q["is_orig"] else [["fluid_adopt", "fluid_x", q["kw"]]]) + [["fluid_def", "fluid_x", GS.ORIG]] + GS.F3
    if f["arms"] != want or f.get("adopt_same") != same:
        assert "adopt_same" not in f, "G_formal 已填成别的值"
        f["arms"], f["adopt_same"] = want, same; wr_spec("G_formal", f)
    save("params", "G_adopt.json", q)
    print(f"Fluid-RS:采用 {ver} {q['config']} {q['kw']};六格两种整流相加 " + ",".join(f"{a} {v:.5f}" for a, v in tot.items()) + (f";网格端点 {q['endpoints']}" if q["endpoints"] else ""))


# ── 正式段(§6)──────────────────────────────────────────────────────────────
def gx(D, seeds, fl):
    out = []
    for c in CELLS:
        st = S6.stats_units(*FS.pair_vals(D, seeds, c, "pdws", fl))
        excl = len(seeds) - st["n"]
        st.update(family="GX", id="P-DWS 对 Fluid-RS 采用版", o="fluid", N=c[0], rho=c[1], units_expected=len(seeds), excluded=excl, incomplete=FS.too_many(excl, len(seeds)))
        if st["incomplete"]:
            st["p"] = 1.0
        out.append(st)
    for r, a in zip(out, S6.holm([r["p"] for r in out])):
        r["p_holm"] = float(a); r["sig"] = bool(a <= S6.ALPHA) and not r["incomplete"]
        r["tier"] = "未完成" if r["incomplete"] else "测不出差别(全平)" if r["all_tie"] else S6.tier(r["sig"], r["hl"], r["mean"])
    return out


def combine(E, F, G):
    """96+24+8=128 项一起做一次 Holm;p 值不变。返回和输入同序的表。"""
    al = E + F + G
    assert (len(E), len(F), len(G)) == (96, 24, 8)
    return [dict(family=r["family"], id=r["id"], o=r.get("o"), N=r["N"], rho=r["rho"], p=r["p"], p_holm=r["p_holm"], tier=r.get("tier"), p_holm_all=float(a), sig_all=bool(a <= S6.ALPHA) and not r["incomplete"])
            for r, a in zip(al, S6.holm([r["p"] for r in al]))]


def strongest(D, seeds, cells, ad):
    use = [s for s in seeds if all(x in D.get((*c, s), {}) for c in cells for x in ("pdws", *ad.values()))]
    if not use:
        return None
    return min(NAME, key=lambda m: sum(D[(*c, s)][ad[m]]["J"] for c in cells for s in use))          # min 取第一个最小值,NAME 的顺序就是并列的顺序


def estimates(D, seeds, ad):
    out = []
    for lab, cs in GROUPS:
        b = strongest(D, seeds, cs, ad)
        if b:
            r, ci, n = FS.reduction(D, seeds, "pdws", ad[b], cs, need=tuple(ad.values()))
            out.append(dict(cells=lab, o="四者中最强", which=b, r=r, ci=ci, n=n, dropped=len(seeds) - n))
        for m in NAME:
            r, ci, n = FS.reduction(D, seeds, "pdws", ad[m], cs)
            out.append(dict(cells=lab, o=NAME[m], which=m, r=r, ci=ci, n=n, dropped=len(seeds) - n))
    return out


def describe(D, seeds, ad):
    cmp = [(f"P-DWS 对 {NAME[m]} 采用版", "pdws", ad[m]) for m in M3] + [("dws0 对 Fluid-RS 采用版", "dws0", ad["fluid"]), ("P-DWS 对 dws0", "pdws", "dws0"),
           ("Fluid-RS 采用版对原版", ad["fluid"], "fluid_def"), ("P-DWS 对原版 Fluid-RS", "pdws", "fluid_def")]
    out = []
    for kind, a, b in cmp:
        row = dict(kind=kind, a=a, b=b, same=a == b, cells=[], groups=[])
        for c in CELLS:
            st = S6.stats_units(*FS.pair_vals(D, seeds, c, a, b))
            row["cells"].append(dict(N=c[0], rho=c[1], n=st["n"], mean=st["mean"], ci=st["ci"], hl=st["hl"], wtl=st["wtl"]))
        for lab, cs in GROUPS[:4]:
            r, ci, n = FS.reduction(D, seeds, a, b, cs)
            row["groups"].append(dict(cells=lab, r=r, ci=ci, n=n))
        out.append(row)
    return out


def six(D, seeds, m, o):
    """每个种子的六格 J 之和(缺格的种子不用):(P-DWS, 对照)。"""
    use = [s for s in seeds if all(x in D.get((*c, s), {}) for c in OVER for x in (m, o))]
    return [np.array([sum(D[(*c, s)][x]["J"] for c in OVER) for s in use]) for x in (m, o)]


def two_batches(DF, DG, ad):
    """补充 G 减补充 F 的六格 r。两批种子互相独立,各自整簇重抽 10000 次再相减:F 用下标表 default_rng(0)(和它自己的报告相同),G 用 default_rng(1)。"""
    out = []
    for m in M3:
        q = []
        for D, seeds, o, rs in ((DF, FSEEDS, m + "_adopt", 0), (DG, GSEEDS, ad[m], 1)):
            a, b = six(D, seeds, "pdws", o)
            ix = np.random.default_rng(rs).integers(0, len(a), (S6.B_BOOT, len(a)))
            q.append((1 - a.sum() / b.sum(), 1 - a[ix].sum(axis=1) / b[ix].sum(axis=1)))
        d = q[1][1] - q[0][1]
        out.append(dict(o=NAME[m], r_F=float(q[0][0]), r_G=float(q[1][0]), diff=float(q[1][0] - q[0][0]), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]))
    return out


def outage(D, seeds, ad):
    """逐格的平均断电 U_mean、最大断电 U_max;λ 改成别的值时 P-DWS 对四个采用版的六格 r(J_λ = (1−λ)·U_mean + λ·U_max)。"""
    arms = list(dict.fromkeys(["pdws", "dws0", *ad.values(), "fluid_def"]))
    tab = [dict(N=c[0], rho=c[1], arm=a, U_mean=float(np.mean(v)), U_max=float(np.mean(w))) for c in CELLS for a in arms
           for v, w in [zip(*[(D[(*c, s)][a]["m"]["U_mean"], D[(*c, s)][a]["m"]["U_max"]) for s in seeds if a in D.get((*c, s), {})])]]
    lam = []
    for m in NAME:
        for la in LAMS:
            D2 = {k: {a: dict(J=(1 - la) * v[a]["m"]["U_mean"] + la * v[a]["m"]["U_max"]) for a in ("pdws", ad[m]) if a in v} for k, v in D.items() if k[:2] in OVER}
            r, ci, n = FS.reduction(D2, seeds, "pdws", ad[m], OVER)
            lam.append(dict(o=NAME[m], lam=la, r=r, ci=ci, n=n))
    return tab, lam


# ── §7 写法 ──────────────────────────────────────────────────────────────────
def name(r):
    return f"{NAME[r['o']]} N{r['N']} ρ={r['rho']}"


def verdict(al, main, orig, F_main):
    """al:128 项合并表。main:六格“四者中最强”。orig:P-DWS 对原版的六格 (r, ci, 原版 ΣJ < 采用版 ΣJ)。只给触发的写法和计数。"""
    T = [r for r in al if r["family"] in ("FX3", "GX")]
    assert len(T) == 32
    good = lambda r: r["tier"] in GOOD and r["sig_all"]
    ok = {rho: all(good(r) for r in T if r["rho"] == rho) for rho in RHOS}
    L = [f"ρ={rho}:{'成立' if ok[rho] else '不成立'},8 项(补充 F 6 项、GX 2 项){FS.tier_counts([r for r in T if r['rho'] == rho])},合并 128 项 Holm 下显著 {sum(r['sig_all'] for r in T if r['rho'] == rho)}/8" for rho in RHOS]
    if any(ok[rho] for rho in (0.9, 1.0, 1.1)):
        L.append("ρ<1.2 也有成立的,和补充 F 的结果矛盾(§7 第 2 条),先查错,停下待处理")
    L.append("结论句 → " + ("“对四个对照只在 ρ=1.2 时更好”" if ok[1.2] else "不写按 ρ 概括的“更好”,给出计数并逐格列"))
    lose = [r for r in T if r["rho"] >= 1.0 and r["tier"] in ("小输", "输")]
    if lose:
        L.append("ρ≥1.0 有小输或输 → 摘要必须点出:" + ";".join(f"{name(r)} {r['tier']}({'补充 F' if r['family'] == 'FX3' else 'GX'})" for r in lose))
    r, (lo, hi) = main["r"], main["ci"]
    L.append(f"主要数字:P-DWS 对四者中最强({NAME[main['which']]})六格 r = {pc(r)} [{pc(lo)}, {pc(hi)}];摘要、引言、结论一律用它。")
    L.append("主要数字的写法 → " + ("r 为负:摘要不写“更低”,照实写更高" + ("(区间含 0,测不出)" if hi >= 0 else "") if r < 0 else "区间含 0:摘要不写“更低”,照实写测不出" if lo <= 0 else "区间不含 0 且 r 为正:可以写“更低”"))
    L.append(f"正文同一处写补充 F 的数:对三者中最强({NAME[F_main['which']]}){pc(F_main['r'])} [{pc(F_main['ci'][0])}, {pc(F_main['ci'][1])}],写明是前一批种子、三个对照")
    if orig["lower"]:
        L.append(f"原版 Fluid-RS 六格平均 J 之和低于采用版 → 正文写明,并给 P-DWS 对原版的六格 r = {pc(orig['r'])} [{pc(orig['ci'][0])}, {pc(orig['ci'][1])}];检验族不变")
    L += [f"点名(不成立的格):{name(r)} {r['tier']}" + ("" if r["sig_all"] or r["tier"] not in GOOD else ",合并 Holm 下不显著") for r in T if not good(r)]
    return L


# ── 报告 ─────────────────────────────────────────────────────────────────────
def report(D, seeds, same, E, F, DF):
    """E:补充 E 的 96 项;F:补充 F 的 F.json 内容;DF:补充 F 正式段的 J。"""
    ad = {"soc02": "soc02_F", "greedy": "greedy_F", "gpred": "gpred_F", "fluid": same.get("fluid_adopt", "fluid_adopt")}
    G = gx(D, seeds, ad["fluid"])
    al, es, ds = combine(E, F["tests"], G), estimates(D, seeds, ad), describe(D, seeds, ad)
    tb, (ou, lam) = two_batches(DF, D, ad), outage(D, seeds, ad)
    main = es[0]
    r, ci, _ = FS.reduction(D, seeds, "pdws", "fluid_def", OVER)
    a, b = six(D, seeds, "fluid_def", ad["fluid"])
    vd = verdict(al, main, dict(r=r, ci=ci, lower=bool(a.sum() < b.sum())), next(x for x in F["estimates"] if x["cells"] == GROUPS[0][0] and x["o"] == "三者中最强"))
    f3 = lambda x: f"[{x[0]:+.5f},{x[1]:+.5f}]" if x[0] is not None else "[—]"
    p3 = lambda x: f"[{pc(x[0])},{pc(x[1])}]"
    L = ["# 补充 G 正式比较(预注册补充,看过前面的结果后设计,使用新种子)", "", "Fluid-RS 采用版就是原版" if ad["fluid"] == "fluid_def" else "Fluid-RS 采用版不是原版", "",
         "## 主要数字", f"P-DWS 对“四者中最强”({NAME[main['which']]})在 ρ≥1.0 六格的相对降幅 r = {pc(main['r'])},95% 区间 {p3(main['ci'])},种子 {main['n']} 个,剔除 {main['dropped']} 个。",
         "“四者中最强”按这批种子全样本选定,重抽时固定;区间不含这一步挑选的不确定性。", "", "## 判定(§7)"] + ["- " + x for x in vd]
    L += ["", "## GX(8 个检验,族内 Holm;合并列是和补充 E 96 个、补充 F 24 个合起来的 128 项 Holm)", "```",
          "格         单元 剔除 胜/平/负    mean(d)   HL        95%区间              r_rb    p         p_Holm    合并Holm  判读"]
    L += [f"N{x['N']:<2d} ρ={x['rho']:<4g} {x['n']:4d} {x['excluded']:3d}  {'/'.join(map(str, x['wtl'])):10s} {x['mean']:+.5f} {x['hl']:+.5f} {f3(x['ci'])} {x['rrb']:+.3f} {x['p']:.3e} {x['p_holm']:.3e} {y['p_holm_all']:.3e} {x['tier']}" for x, y in zip(G, al[120:])]
    L += ["```", "", "## 相对降幅 r = 1 − ΣJ_P-DWS/ΣJ_对照(不检验)", "```", "范围          对照         r        95%区间               种子  剔除"]
    L += [f"{x['cells']:12s} {x['o'] + ('=' + NAME[x['which']] if x['o'] == '四者中最强' else ''):18s} {pc(x['r'])} {p3(x['ci'])} {x['n']:4d} {x['dropped']:3d}" for x in es]
    L += ["```", "", "## 只描述(d = J_后者 − J_前者,正数 = 前者好;不检验)", "```"]
    for x in ds:
        L.append(x["kind"] + (":两者是同一个臂" if x["same"] else ""))
        if not x["same"]:
            L += [f"  N{q['N']:<2d} ρ={q['rho']:<4g} n {q['n']:3d} d {q['mean']:+.5f}{f3(q['ci'])} HL {q['hl']:+.5f} 胜/平/负 {'/'.join(map(str, q['wtl']))}" for q in x["cells"]]
            L += ["  " + ";".join(f"{g['cells']} r {pc(g['r'])}{p3(g['ci'])}" for g in x["groups"])]
    L += ["```", "", "## 两次“P-DWS 对同一采用版”的六格 r(补充 G 减补充 F)", "```"] + [f"{x['o']:9s} F {pc(x['r_F'])}  G {pc(x['r_G'])}  差 {pc(x['diff'])} {p3(x['ci'])}" for x in tb]
    L += ["```", "", "## 平均断电 / 最大断电(各格对种子平均)", "```"]
    for c in CELLS:
        L.append(f"N{c[0]:<2d} ρ={c[1]:<4g} " + "  ".join(f"{x['arm']} {x['U_mean']:.4f}/{x['U_max']:.4f}" for x in ou if (x["N"], x["rho"]) == c))
    L += ["```", "", "## 换 λ 时 P-DWS 对四个采用版的六格 r(λ 是最大断电的权重,论文用 0.5)", "```"]
    L += [f"{NAME[m]:9s} " + "  ".join(f"λ={x['lam']:g} {pc(x['r'])}{p3(x['ci'])}" for x in lam if x["o"] == NAME[m]) for m in NAME]
    return "\n".join(L + ["```", ""]), dict(adopt=ad, tests=G, combined=al, estimates=es, describe=ds, two_batches=tb, outage=ou, lam=lam, verdict=vd)


def read_EF():
    """补充 E 的 96 项、补充 F 的 F.json 和正式段输出,只读。F.json 里记的 E1、E2 哈希须与现在的文件相同。"""
    import G_run as GR
    p = {"E1": os.path.join(E_DIR, "report", "E1.json"), "E2": os.path.join(E_DIR, "report", "E2.json"), "F": os.path.join(F_DIR, "report", "F.json"), "F_formal": os.path.join(F_DIR, "out", "F_formal.jsonl")}
    sha = {k: GR.sha256_file(v) for k, v in p.items()}
    E, F = rd(p["E1"])["tests"] + rd(p["E2"])["tests"], rd(p["F"])
    assert F["E_report_sha256"] == {k: sha[k] for k in ("E1", "E2")}, "补充 E 的报告和补充 F 用的不是同一份"
    DF = {}
    for d in GR.read_rows(p["F_formal"]):
        DF[d["N"], d["rho_net"], d["seed"]] = {a: dict(J=j) for a, j in d["J"].items()}
    assert len(DF) == 640 and {k[2] for k in DF} == set(FSEEDS)
    return E, F, DF, sha


def cmd_formal(strict=True):
    import G_run as GR
    D, ver = load("G_formal")
    if strict:                                                 # 正式汇总时,代码、附录必须还是跑的时候那一版
        want = (GR.FROZEN_CODE, GR.add_manifest()[0], GR.PREREG_SHA, GR._with_sha(GR.APPENDIX))
        assert ver == want, f"输出的版本 {ver} 与当前 {want} 不同"
    E, F, DF, sha = read_EF()
    md, js = report(D["A"], GSEEDS, rd_spec("G_formal")["adopt_same"], E, F, DF)
    js["read_only_sha256"] = sha
    save("report", "G.md", md); save("report", "G.json", js)


if __name__ == "__main__":
    C = dict(select1=cmd_select1, select2=cmd_select2, adopt=cmd_adopt, formal=cmd_formal)
    if len(sys.argv) != 2 or sys.argv[1] not in [*C, "selftest"]:
        raise SystemExit(__doc__)
    if sys.argv[1] == "selftest":
        import G_selftest
        sys.exit(0 if G_selftest.main() else 1)
    C[sys.argv[1]]()
