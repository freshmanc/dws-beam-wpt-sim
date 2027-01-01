"""addendum_F/F_summ.py —— 预注册补充 F 的选参、确认与采用、正式段检验和汇总。

用法(输出固定在 out/<spec 名>.jsonl,spec 固定在 specs/):
  python F_summ.py selftest     合成数据自检(§8 第 5 项);不生成任何实例
  python F_summ.py select       由 F_tune_* 选参,填 F_confirm(§5.1)
  python F_summ.py nscheck      三个丙版在确认段上对补充 E 的 E2_confirm.jsonl 逐位核对(§8 第 4 项),不同返回 1
  python F_summ.py adopt        先过 nscheck,再按 §5.3 定采用版,填 F_formal
  python F_summ.py formal       正式段全部完成且核查通过才计算(§6、§7)
定参结果写 params/*.json;汇总写 report/F.md 和 F.json。
统计函数(Wilcoxon、Holm、HL、r_rb、bootstrap 下标表、五档)直接用冻结的 sim_v2/summ_s6.py;下标表 = default_rng(0).integers(0, n, (10000, n))。
补充 E 的东西(out/E2_confirm.jsonl、report/E1.json、E2.json)只读。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
E_DIR = os.path.join(os.path.dirname(HERE), "addendum")
SIM_DIR = os.path.join(os.path.dirname(HERE), "sim_v2")
sys.path[:0] = [HERE, SIM_DIR]
import summ_s6 as S6  # noqa: E402

CELLS = [(N, r) for N in (9, 16) for r in (0.9, 1.0, 1.1, 1.2)]
OVER = [c for c in CELLS if c[1] >= 1.0]
FSEEDS = list(range(83000, 83080))
M3 = [("soc02", "SoC-0.2"), ("greedy", "Greedy"), ("gpred", "Greedy-P")]
NAME = dict(M3)
TUNE = {"soc02": "F_tune_soc", "greedy": "F_tune_greedy", "gpred": "F_tune_gpred"}
DEFS = {"soc02": ["soc02_def"], "greedy": ["greedy_def"], "gpred": ["gpred_defD", "gpred_defB"]}
DEF_ID = {"soc02": ["S19"], "greedy": ["G02"], "gpred": ["Q27", "Q60"]}
GOOD = ("胜", "小胜")


# ── 读写 ───────────────────────────────────────────────────────────────────────
def spec_path(n):
    return os.path.join(HERE, "specs", n + ".json")


def out_path(n):
    return os.path.join(HERE, "out", n + ".jsonl")


def rd_spec(n):
    with open(spec_path(n)) as f:
        return json.load(f)


def load(n):
    """读一个 spec 的输出,核完整性与版本,返回 {label: {(N,ρ,seed): {臂: dict(J,m,E)}}} 和行里的版本。"""
    import F_run as FR
    spec, out = rd_spec(n), out_path(n)
    c = FR.check(spec, out)
    if not c["done"]:
        raise SystemExit(f"{n} 没有全部完成或核查不过,不汇总:{c}")
    D, ver = defaultdict(dict), set()
    want = {FR.cfg_hash(spec["arms"])}
    for d in FR.read_rows(out):
        assert d["arms_hash"] in want, f"{n} 的输出和现在的 spec 参数不同"
        ver.add((d["code_sha"], d["add_sha"], d["prereg_sha256"], d["appendix_sha256"]))
        k = (d["N"], d["rho_net"], d["seed"])
        assert k not in D[d["label"]], k
        D[d["label"]][k] = {m: dict(J=d["J"][m], m=d["m"][m], E=d["E"][m]) for m in d["J"]}
    if len(ver) != 1:
        raise SystemExit(f"{n} 的输出混有不同的代码/规则版本:{ver}")
    return D, ver.pop()


def fill(name, fn):
    """把 null 参数填进 spec;已填过且值不同就报错。"""
    s = rd_spec(name); old = json.dumps(s)
    fn(s)
    if json.dumps(s) != old:
        with open(spec_path(name), "w") as f:
            json.dump(s, f, ensure_ascii=False, indent=1); f.write("\n")
        print("已填", name)


def put(d, k, v):
    assert d[k] is None or d[k] == v, f"参数 {k} 已填成 {d[k]},与 {v} 不同"
    d[k] = v


def save(kind, name, obj):
    os.makedirs(os.path.join(HERE, kind), exist_ok=True)
    f = os.path.join(HERE, kind, name)
    with open(f, "w") as g:
        g.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, indent=1))
    print("写出", f)


# ── 选参(§5.1)──────────────────────────────────────────────────────────────
def select(S):
    """S:{编号: 六格平均 J 之和}(只含没有出错的组)。S_i ≤ 1.001·S_min 的算平局,取编号小的。返回 (选中, 平局名单)。"""
    lo = min(S.values())
    tie = sorted(i for i, s in S.items() if s <= 1.001 * lo)
    return tie[0], tie


def endpoints(kw, grid):
    """其余参数都相同的那几组里,某个数值参数至少有两个取值、而选中值是最小或最大,就算网格端点。"""
    r = []
    for k, v in kw.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vs = sorted({g[k] for g in grid if g.keys() == kw.keys() and all(g[x] == kw[x] for x in kw if x != k)})
            if len(vs) > 1 and v in (vs[0], vs[-1]):
                r.append(f"{k}={v:g}({'最小' if v == vs[0] else '最大'})")
    return r


def sum_cells(D, arm, cells):
    """各格先对种子平均 J,再求和。"""
    return float(sum(np.mean([v[arm]["J"] for k, v in D.items() if k[:2] == c]) for c in cells))


def cmd_select():
    P, tab = {}, {}
    for m, n in TUNE.items():
        arms = {a[0]: a[2] for a in rd_spec(n)["arms"]}
        D = load(n)[0]["lin"]
        assert len(D) == 60 and {k[:2] for k in D} == set(OVER)
        bad = {i: sum(i not in v for v in D.values()) for i in arms}
        S = {i: sum_cells(D, i, OVER) for i in arms if not bad[i]}
        sel, tie = select(S)
        P[m] = dict(sel=sel, kw=arms[sel], S=S[sel], S_min=min(S.values()), tie=tie, endpoints=endpoints(arms[sel], list(arms.values())), errors={i: b for i, b in bad.items() if b},
                    same_as_def=next((al for al, i in zip(DEFS[m], DEF_ID[m]) if i == sel), None), S_def={i: S.get(i) for i in DEF_ID[m]})
        tab[m] = dict(sorted(S.items(), key=lambda x: x[1]))
    save("params", "F_select.json", dict(P, S_table=tab))
    hm = max(60, P["gpred"]["kw"]["H"])
    def f(s):
        keep = []
        for a in s["arms"]:
            if a[0].endswith("_sel"):
                p = P[a[0][:-4]]
                if p["same_as_def"]:                          # 选中的就是缺省:只跑一次
                    continue
                put(a, 2, p["kw"])
            keep.append(a)
        s["arms"] = keep; put(s, "cache_hmax", hm)
    fill("F_confirm", f)
    for m, p in P.items():
        vs = ", ".join(f"{i} {p['S'] / s - 1:+.2%}" if s else f"{i} 出错" for i, s in p["S_def"].items())
        print(f"{NAME[m]}:选中 {p['sel']} {p['kw']},平局 {p['tie']},端点 {p['endpoints'] or '无'},对缺省 {vs}")


# ── 确认段:丙版核对(§8 第 4 项)、采用(§5.3)──────────────────────────────
def nscheck():
    """三个丙版对补充 E 确认段的同一配置:每个实例的 J、U、排程 sha1 都要逐位相同。"""
    import F_run as FR
    def rd(p, arms_of):
        R = {}
        for d in FR.read_rows(p):
            kw = {a[0]: a[2] for a in d["arms"]}
            for m, _ in M3:
                al = arms_of(m)
                if al in d["J"]:
                    R[m, d["label"], d["cfg_hash"], d["N"], d["K"], float(d["sc"]), d["rho_net"], d["seed"]] = (d["J"][al], d["U"][al], d["sha"][al], kw[al])
        return R
    pe = os.path.join(E_DIR, "out", "E2_confirm.jsonl")
    a, b = rd(out_path("F_confirm"), lambda m: m + "_ns"), rd(pe, lambda m: m + "_sel")
    res, ok = {}, True
    for m, nm in M3:
        ka, kb = {k for k in a if k[0] == m}, {k for k in b if k[0] == m}
        c = dict(F=len(ka), E=len(kb), 参数同=sum(a[k][3] == b[k][3] for k in ka & kb), J=sum(a[k][0] == b[k][0] for k in ka & kb),
                 U=sum(a[k][1] == b[k][1] for k in ka & kb), 排程=sum(a[k][2] == b[k][2] for k in ka & kb))
        good = ka == kb and all(v == 160 for v in c.values())
        res[m] = dict(c, 过=good); ok &= good
        print(f"丙版核对 {nm:8s} " + " ".join(f"{k} {v}" for k, v in c.items()) + ("  过" if good else "  不过"))
    save("params", "F_nscheck.json", dict(res, 过=ok))
    print("丙版对补充 E:", "全部一致" if ok else "有不一致,停下待处理")
    return ok


def adopt_rule(T):
    """T:[(版本, S)],已按 乙、甲(D、B)、丙 排好;取 S 最小的,完全相等取排在前面的。"""
    return min(T, key=lambda x: x[1])[0]                       # min 取第一个最小值


def cmd_adopt():
    if not nscheck():
        raise SystemExit(1)
    with open(os.path.join(HERE, "params", "F_select.json")) as f:
        P = json.load(f)
    s = rd_spec("F_confirm")
    D = load("F_confirm")[0]
    arms = {a[0]: a for a in s["arms"]}
    miss = {a: n for a in arms if (n := sum(a not in v for lab in D for v in D[lab].values()))}
    if miss:
        raise SystemExit(f"确认段有出错的臂 {miss},按 §5.3 停下待处理")
    assert set(D) == {"lin", "A"} and all(len(D[lab]) == 80 for lab in D)
    Q = {}
    for m, nm in M3:
        T = []
        for ver, al in ([("乙", m + "_sel")] if m + "_sel" in arms else []) + [("甲", x) for x in DEFS[m]] + [("丙", m + "_ns")]:
            if ver == "甲" and P[m]["same_as_def"] == al:
                ver = "乙=甲"; T.insert(0, (ver, al)); continue
            T.append((ver, al))
        S = {al: {lab: sum_cells(D[lab], al, OVER) for lab in ("lin", "A")} for _, al in T}
        tot = {al: S[al]["lin"] + S[al]["A"] for al in S}
        al = adopt_rule([(al, tot[al]) for _, al in T])
        ver = dict((b, a) for a, b in T)[al]
        Q[m] = dict(version=ver, arm=al, method=arms[al][1], kw=arms[al][2], is_ns=ver == "丙", S=S, S_total=tot, config={"乙": P[m]["sel"], "乙=甲": P[m]["sel"]}.get(ver) or ver,
                    endpoints=P[m]["endpoints"] if ver.startswith("乙") else [])
    save("params", "F_adopt.json", Q)
    hs = [60] + ([] if Q["gpred"]["is_ns"] else [Q["gpred"]["kw"]["H"]])
    same = {m + "_adopt": m + "_ns" for m, _ in M3 if Q[m]["is_ns"]}
    def f(s):
        keep = []
        for a in s["arms"]:
            if a[0].endswith("_adopt"):
                q = Q[a[0][:-6]]
                if q["is_ns"]:
                    continue
                assert a[1] == q["method"]
                put(a, 2, q["kw"])
            keep.append(a)
        s["arms"] = keep
        assert s.setdefault("adopt_same", same) == same, "adopt_same 已填成别的值"
        put(s, "cache_hmax", max(hs))
    fill("F_formal", f)
    for m, nm in M3:
        q = Q[m]
        print(f"{nm}:采用 {q['version']} {q['arm']} {q['kw']};六格两种整流相加 " + ",".join(f"{a} {v:.5f}" for a, v in q["S_total"].items()) + (f";网格端点 {q['endpoints']}" if q["endpoints"] else ""))


# ── 正式段(§6)──────────────────────────────────────────────────────────────
def pair_vals(D, seeds, c, m, o):
    """P 对 o 的配对差 d = J_o − J_m(正数 = m 好)。"""
    z = [(D[(*c, s)][m]["J"], D[(*c, s)][o]["J"]) for s in seeds if m in D.get((*c, s), {}) and o in D[(*c, s)]]
    return np.array([b - a for a, b in z]), [b for a, b in z], [a for a, b in z]


def too_many(excl, n):
    return excl > math.floor(S6.EXCL_MAX * n + 1e-9)


def fx3(D, seeds, ad):
    rows = []
    for m, nm in M3:
        for c in CELLS:
            d, so, sm = pair_vals(D, seeds, c, "pdws", ad[m])
            st = S6.stats_units(d, so, sm)
            excl = len(seeds) - len(d)
            st.update(family="FX3", id=f"P-DWS 对 {nm} 采用版", o=m, N=c[0], rho=c[1], units_expected=len(seeds), excluded=excl, incomplete=too_many(excl, len(seeds)))
            if st["incomplete"]:
                st["p"] = 1.0
            rows.append(st)
    assert len(rows) == 24
    for r, a in zip(rows, S6.holm([r["p"] for r in rows])):
        r["p_holm"] = float(a); r["sig"] = bool(a <= S6.ALPHA) and not r["incomplete"]
        r["tier"] = "未完成" if r["incomplete"] else "测不出差别(全平)" if r["all_tie"] else S6.tier(r["sig"], r["hl"], r["mean"])
    return rows


def combine(rows, prevE):
    """和补充 E 的 96 个检验合起来做一次 Holm(120 项)。p 值不变,只多出 p_holm_all、sig_all。"""
    al = prevE + rows
    assert len(prevE) == 96 and len(al) == 120
    return [dict(family=r["family"], id=r["id"], N=r["N"], rho=r["rho"], p=r["p"], p_holm=r["p_holm"], p_holm_all=float(a), sig_all=bool(a <= S6.ALPHA) and not r["incomplete"])
            for r, a in zip(al, S6.holm([r["p"] for r in al]))]


def reduction(D, seeds, m, o, cells, need=()):
    """r = 1 − ΣJ_m/ΣJ_o。按种子整簇重抽:一个种子带上它在 cells 里所有格(N9、N16 共用同一组下标)的结果;缺任一相关格的种子整个不用。
    need:另外还要求这些臂都在(“三者中最强”要求三个采用版都在)。返回 (r, 区间, 用上的种子数)。"""
    use = [s for s in seeds if all(x in D.get((*c, s), {}) for c in cells for x in (m, o, *need))]
    a, b = (np.array([sum(D[(*c, s)][x]["J"] for c in cells) for s in use]) for x in (m, o))
    if not use or b.sum() <= 0:
        return None, [None, None], len(use)
    ix = S6.boot_table(len(use))
    with np.errstate(divide="ignore", invalid="ignore"):
        bt = 1 - a[ix].sum(axis=1) / b[ix].sum(axis=1)
    return float(1 - a.sum() / b.sum()), [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))], len(use)


GROUPS = [("ρ≥1.0 六格", OVER), ("ρ≥1.1 四格", [c for c in CELLS if c[1] >= 1.1]), ("ρ=1.0 两格", [c for c in CELLS if c[1] == 1.0]), ("ρ=0.9 两格", [c for c in CELLS if c[1] == 0.9])] \
    + [(f"N{c[0]} ρ={c[1]}", [c]) for c in CELLS]


def strongest(D, seeds, cells, ad):
    """三个采用版里在这组格上平均 J 之和最小的(全样本;只用三个采用版和 pdws 在这组格上都有的种子);相等取表里排前的。"""
    use = [s for s in seeds if all(x in D.get((*c, s), {}) for c in cells for x in ("pdws", *ad.values()))]
    if not use:
        return None
    return min(ad, key=lambda m: sum(D[(*c, s)][ad[m]]["J"] for c in cells for s in use))


def estimates(D, seeds, ad):
    out = []
    for lab, cs in GROUPS:
        b = strongest(D, seeds, cs, ad)
        if b:
            r, ci, n = reduction(D, seeds, "pdws", ad[b], cs, need=tuple(ad.values()))
            out.append(dict(cells=lab, o="三者中最强", which=b, r=r, ci=ci, n=n, dropped=len(seeds) - n))
        for m, nm in M3:
            r, ci, n = reduction(D, seeds, "pdws", ad[m], cs)
            out.append(dict(cells=lab, o=nm, which=m, r=r, ci=ci, n=n, dropped=len(seeds) - n))
    return out


def describe(D, seeds, ad):
    """只描述:逐格的 d = J_后 − J_前、区间、HL,和各组格的 r;不做检验、不判档。"""
    cmp = [("dws0 对采用版", "dws0", ad[m], nm) for m, nm in M3] + [("P-DWS 去溢出对丙版", "pdws_ns", m + "_ns", nm) for m, nm in M3] \
        + [("采用版对丙版", ad[m], m + "_ns", nm) for m, nm in M3] + [("P-DWS 对 dws0", "pdws", "dws0", "backlog")]
    out = []
    for kind, a, b, nm in cmp:
        row = dict(kind=kind, a=a, b=b, o=nm, same=a == b, cells=[], groups=[])
        for c in CELLS:
            st = S6.stats_units(*pair_vals(D, seeds, c, a, b))
            row["cells"].append(dict(N=c[0], rho=c[1], n=st["n"], mean=st["mean"], ci=st["ci"], hl=st["hl"], wtl=st["wtl"]))
        for lab, cs in GROUPS[:4]:
            r, ci, n = reduction(D, seeds, a, b, cs)
            row["groups"].append(dict(cells=lab, r=r, ci=ci, n=n))
        out.append(row)
    return out


def tier_counts(rows):
    c = defaultdict(int)
    for r in rows:
        c[r["tier"]] += 1
    return dict(c)


def verdict(rows, ad):
    """§7 的写法判定,只给触发的写法和计数。"""
    ok = {rho: all(r["tier"] in GOOD for r in rows if r["rho"] == rho) for rho in (0.9, 1.0, 1.1, 1.2)}
    L = [f"ρ={rho}:{'成立' if ok[rho] else '不成立'},6 项 {tier_counts([r for r in rows if r['rho'] == rho])}" for rho in ok]
    S = tuple(rho for rho in (1.0, 1.1, 1.2) if ok[rho])
    L.append("结论句 → " + {(1.0, 1.1, 1.2): "“供给刚好够或不足(ρ≥1.0)时更好”", (1.1, 1.2): "“只在供给不足(ρ≥1.1)时更好”,并写明 ρ=1.0 时对谁没有优势",
                          (1.2,): "“只在 ρ=1.2 时更好”,其余逐格写明"}.get(S, "不写按 ρ 概括的“更好”,给出计数并逐格列"))
    lose = [r for r in rows if r["rho"] >= 1.0 and r["tier"] in ("小输", "输")]
    if lose:
        L.append("ρ≥1.0 有小输或输 → 摘要必须点出:" + ";".join(f"{NAME[r['o']]} N{r['N']} ρ={r['rho']} {r['tier']}" for r in lose))
    L.append("ρ=0.9 单独写一句:" + ";".join(f"{NAME[r['o']]} N{r['N']} {r['tier']}" for r in rows if r["rho"] == 0.9))
    L += [f"点名:{NAME[r['o']]} N{r['N']} ρ={r['rho']} {r['tier']}" for r in rows if r["tier"] not in GOOD]
    L += [f"{NAME[m]} 的采用版是丙版 → 不能写它“拿到同样的溢出信息后仍然如何”,只能写加溢出没有让它变好(§5.5)" for m in ad if ad[m].endswith("_ns")]
    return L


pc = lambda x: "—" if x is None else f"{x:+.2%}"


def report(D, seeds, same, prevE):
    ad = {m: same.get(m + "_adopt", m + "_adopt") for m, _ in M3}
    rows = fx3(D, seeds, ad)
    al, es, ds = combine(rows, prevE), estimates(D, seeds, ad), describe(D, seeds, ad)
    main = es[0]
    L = ["# 补充 F 正式比较(预注册补充,看过前面的结果后设计,使用新种子)", "", f"采用版就是丙版:{[NAME[m] for m in ad if ad[m].endswith('_ns')] or '无'}", "",
         "## 主要数字", f"P-DWS 对“三者中最强”({NAME[main['which']]})在 ρ≥1.0 六格的相对降幅 r = {pc(main['r'])},95% 区间 [{pc(main['ci'][0])}, {pc(main['ci'][1])}],种子 {main['n']} 个,剔除 {main['dropped']} 个。",
         "区间不含“挑哪一个最强”这一步的不确定性。", "", "## 判定(§7)"] + ["- " + x for x in verdict(rows, ad)]
    L += ["", "## FX3(24 个检验,族内 Holm;合并列是和补充 E 的 96 个合起来的 120 项 Holm)", "```",
          "格         对照       单元 剔除 胜/平/负    mean(d)   HL        95%区间              r_rb    p         p_Holm    合并Holm  判读"]
    for r, a in zip(rows, al[96:]):
        ci = f"[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]" if r["ci"][0] is not None else "[—]"
        L.append(f"N{r['N']:<2d} ρ={r['rho']:<4g} {NAME[r['o']]:9s} {r['n']:4d} {r['excluded']:3d}  {'/'.join(map(str, r['wtl'])):10s} {r['mean']:+.5f} {r['hl']:+.5f} {ci:20s} {r['rrb']:+.3f} {r['p']:.3e} {r['p_holm']:.3e} {a['p_holm_all']:.3e} {r['tier']}")
    L += ["```", "", "## 相对降幅 r = 1 − ΣJ_P-DWS/ΣJ_对照(不检验)", "```", "范围          对照         r        95%区间               种子  剔除"]
    L += [f"{x['cells']:12s} {x['o'] + ('=' + NAME[x['which']] if x['o'] == '三者中最强' else ''):18s} {pc(x['r'])} [{pc(x['ci'][0])},{pc(x['ci'][1])}] {x['n']:4d} {x['dropped']:3d}" for x in es]
    L += ["```", "", "## 只描述(d = J_对照 − J_前者,正数 = 前者好;不检验)", "```"]
    for x in ds:
        L.append(f"{x['kind']}({x['o']})" + (":两者是同一个臂" if x["same"] else ""))
        if not x["same"]:
            L += [f"  N{q['N']:<2d} ρ={q['rho']:<4g} n {q['n']:3d} d {q['mean']:+.5f}" + (f"[{q['ci'][0]:+.5f},{q['ci'][1]:+.5f}]" if q["n"] else "") + f" HL {q['hl']:+.5f} 胜/平/负 {'/'.join(map(str, q['wtl']))}" for q in x["cells"]]
            L += ["  " + ";".join(f"{g['cells']} r {pc(g['r'])}[{pc(g['ci'][0])},{pc(g['ci'][1])}]" for g in x["groups"])]
    return "\n".join(L + ["```", ""]), dict(adopt=ad, tests=rows, combined=al, estimates=es, describe=ds, verdict=verdict(rows, ad))


def read_E():
    prev, sha = [], {}
    for n in ("E1", "E2"):
        f = os.path.join(E_DIR, "report", n + ".json")
        with open(f, "rb") as g:
            b = g.read()
        sha[n] = hashlib.sha256(b).hexdigest(); prev += json.loads(b)["tests"]
    assert len(prev) == 96
    return prev, sha


def cmd_formal(strict=True):
    import F_run as FR
    D, ver = load("F_formal")
    if strict:                                                 # 正式汇总时,代码、附录必须还是跑的时候那一版
        want = (FR.FROZEN_CODE, FR.add_manifest()[0], FR.PREREG_SHA, FR._with_sha(FR.APPENDIX))
        assert ver == want, f"输出的版本 {ver} 与当前 {want} 不同"
    prev, sha = read_E()
    md, js = report(D["A"], FSEEDS, rd_spec("F_formal")["adopt_same"], prev)
    js["E_report_sha256"] = sha
    save("report", "F.md", md); save("report", "F.json", js)


# ── 合成数据自检(已知答案;不生成任何实例)──────────────────────────────────
def selftest():
    global HERE, E_DIR
    import contextlib, io, shutil, tempfile
    import F_run as FR
    ok = [0, 0]
    def chk(name, c):
        ok[not c] += 1; print(("过  " if c else "不过 ") + name, flush=True)
    near = lambda a, b, e=1e-12: abs(a - b) <= e
    # 1. 检验、Holm、五档
    v = np.arange(1, 11) / 1000
    chk("Wilcoxon 双侧:10 个全正且互不相同 → p = 2/2^10", near(S6.wilcoxon_p(v)[0], 2 / 2 ** 10))
    chk("Wilcoxon 手算:d=[1,2,3,-4] → 0.875;全 0 → p=1 标全平", near(S6.wilcoxon_p([1, 2, 3, -4])[0], 0.875) and S6.wilcoxon_p(np.zeros(8)) == (1.0, True))
    chk("Holm 手算:[0.01,0.04,0.03,0.005] → [0.03,0.06,0.06,0.02]", np.allclose(S6.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]))
    chk("五档(含方向不一致)", [S6.tier(*x) for x in ((True, .02, .02), (True, .005, .005), (False, .02, .02), (True, -.005, -.005), (True, -.02, -.02), (True, .02, -.001))]
        == ["胜", "小胜", "测不出差别", "小输", "输", "方向不一致"])
    # 2. 选参、端点、采用规则
    chk("选参:S ≤ 1.001·S_min 算平局取编号小;刚过线不算", select({"G02": 1.0, "G10": .9, "G07": .9008, "G05": .9010}) == ("G07", ["G07", "G10"]))
    chk("选参:没有平局取最小", select({"Q01": 1.0, "Q60": .5}) == ("Q60", ["Q60"]))
    g = [a[2] for a in rd_spec("F_tune_greedy")["arms"]]; q = [a[2] for a in rd_spec("F_tune_gpred")["arms"]]
    chk("端点:G24 两边都有 → 无;G67 → h0、p 最大;Q26(a=2)→ a 最大;Q01 → H、a 最小", endpoints(g[23], g) == [] and endpoints(g[66], g) == ["h0=1000(最大)", "p=8(最大)"]
        and endpoints(q[25], q) == ["a=2(最大)"] and endpoints(q[0], q) == ["H=30(最小)", "a=0.25(最小)"])
    chk("采用:取最小;完全相等按 乙、甲D、甲B、丙", adopt_rule([("乙", .5), ("甲D", .4), ("甲B", .4), ("丙", .4)]) == "甲D" and adopt_rule([("乙", .4), ("甲", .4), ("丙", .4)]) == "乙" and adopt_rule([("乙", .4), ("甲", .5), ("丙", .3)]) == "丙")
    # 3. FX3 与 §7
    AD = {m: m + "_adopt" for m, _ in M3}
    dv = {("soc02", .9): .02, ("greedy", .9): -.005, ("gpred", .9): -.02}
    def synth(over):
        D = {}
        for c in CELLS:
            for i, s in enumerate(FSEEDS):
                e = 1e-5 * (i - 39.5)
                x = dict(pdws=.1 + 1e-4 * i, dws0=.11 + 1e-4 * i, pdws_ns=.12 + 1e-4 * i)
                for m, _ in M3:
                    x[m + "_adopt"] = x["pdws"] + {**dv, **over}.get((m, c[1]), .02) + e
                    x[m + "_ns"] = x["pdws"] + .05
                D[(*c, s)] = {k: dict(J=j) for k, j in x.items()}
        return D
    D = synth({}); R = fx3(D, FSEEDS, AD)
    T = {(r["o"], r["N"], r["rho"]): r for r in R}
    chk("FX3:24 个;植入 +0.02/−0.005/−0.02 → 胜/小输/输", len(R) == 24 and T["soc02", 9, .9]["tier"] == "胜" and T["greedy", 16, .9]["tier"] == "小输" and T["gpred", 9, .9]["tier"] == "输" and all(r["tier"] == "胜" for r in R if r["rho"] >= 1))
    V = lambda over: [x for x in verdict(fx3(synth(over), FSEEDS, AD), AD)]
    chk("§7:三档都成立 → ρ≥1.0;没有“摘要必须点出”", any("ρ≥1.0)时更好" in x for x in V({})) and not any("摘要必须" in x for x in V({})))
    chk("§7:ρ=1.0 有测不出差别 → ρ≥1.1 写法并点名", any("ρ≥1.1)时更好" in x for x in V({("greedy", 1.0): 0.})) and any("点名:Greedy N9 ρ=1.0 测不出差别" in x for x in V({("greedy", 1.0): 0.})))
    chk("§7:只有 ρ=1.2 → 只写 1.2;只有 1.0、1.1 → 不按 ρ 概括", any("只在 ρ=1.2" in x for x in V({("greedy", 1.0): 0., ("gpred", 1.1): 0.})) and any("不写按 ρ 概括" in x for x in V({("gpred", 1.2): 0.})))
    chk("§7:ρ=1.1 小输 → 摘要必须点出", any("摘要必须点出" in x and "Greedy N16 ρ=1.1 小输" in x for x in V({("greedy", 1.1): -.005})))
    D8 = synth({})
    for s in FSEEDS[:8]:
        del D8[9, 1.0, s]["greedy_adopt"]
    a8 = {(r["o"], r["N"], r["rho"]): r for r in fx3(D8, FSEEDS, AD)}["greedy", 9, 1.0]
    del D8[9, 1.0, FSEEDS[8]]["pdws"]
    a9 = {(r["o"], r["N"], r["rho"]): r for r in fx3(D8, FSEEDS, AD)}
    chk("剔除 8/80 照常检验;9/80 记未完成、p=1、族仍 24;同格别的对照只剔除 1 个", a8["excluded"] == 8 and a8["tier"] == "胜" and a9["greedy", 9, 1.0]["tier"] == "未完成" and a9["greedy", 9, 1.0]["p"] == 1.0
        and len(a9) == 24 and a9["soc02", 9, 1.0]["excluded"] == 1)
    # 4. 相对降幅与整簇重抽
    rng = np.random.default_rng(5)
    Dr = {(*c, s): {k: dict(J=float(x)) for k, x in zip(["pdws", *AD.values()], rng.uniform(.1, .3, 4))} for c in CELLS for s in FSEEDS}
    for c in OVER:                                              # Greedy 在六格最强,SoC 在 N9 ρ=1.2 单格最强
        for s in FSEEDS:
            Dr[(*c, s)]["greedy_adopt"]["J"] *= .8; Dr[(*c, s)]["gpred_adopt"]["J"] *= 1.5
    for s in FSEEDS:
        Dr[9, 1.2, s]["soc02_adopt"]["J"] *= .3
    es = {(x["cells"], x["o"]): x for x in estimates(Dr, FSEEDS, AD)}
    ix = np.random.default_rng(0).integers(0, 80, (10000, 80))
    hand = []
    for row in ix[:10000]:                                       # 手写版:一个种子带上它在 N9、N16 六格的全部结果
        hand.append(row)
    pa = np.array([[Dr[(*c, s)]["pdws"]["J"] for c in OVER] for s in FSEEDS]); tot = {m: sum(Dr[(*c, s)][a]["J"] for c in OVER for s in FSEEDS) for m, a in AD.items()}
    w = min(tot, key=tot.get)
    oa = np.array([[Dr[(*c, s)][AD[w]]["J"] for c in OVER] for s in FSEEDS])
    bt = [1 - pa[r_].sum() / oa[r_].sum() for r_ in hand]
    x = es["ρ≥1.0 六格", "三者中最强"]
    chk("整簇重抽:六格 r 和区间 = 逐次手算(同一组种子下标用于全部六格)", x["which"] == w and near(x["r"], 1 - pa.sum() / oa.sum()) and near(x["ci"][0], np.percentile(bt, 2.5), 1e-10) and near(x["ci"][1], np.percentile(bt, 97.5), 1e-10))
    chk("“三者中最强”按各自的格组选:N9 ρ=1.2 是 SoC-0.2;共 12 组 × 4 个", es["N9 ρ=1.2", "三者中最强"]["which"] == "soc02" and len(es) == 48)
    del Dr[16, 1.0, FSEEDS[3]]["greedy_adopt"]
    e2 = {(x["cells"], x["o"]): x for x in estimates(Dr, FSEEDS, AD)}
    chk("缺一格的种子整个不用:六格 Greedy、最强各剔除 1;SoC-0.2 和 ρ≥1.1 不受影响", [e2[k]["dropped"] for k in (("ρ≥1.0 六格", "Greedy"), ("ρ≥1.0 六格", "三者中最强"), ("ρ≥1.0 六格", "SoC-0.2"), ("ρ≥1.1 四格", "三者中最强"))] == [1, 1, 0, 0])
    # 5. 120 项合并 Holm
    prev = [dict(family="X", id="x", N=9, rho=1.0, p=.5, p_holm=1.0, incomplete=False) for _ in range(96)]
    al = combine(R, prev); pm = min(r["p"] for r in R)
    chk("合并 Holm:120 项,最小 p×120;补充 E 的 0.5 → 1", len(al) == 120 and near(min(a["p_holm_all"] for a in al), 120 * pm, 1e-20) and al[0]["p_holm_all"] == 1.0)
    # 6. 全流程:合成输出文件 → select → nscheck → adopt → formal(临时目录,只写假数,不生成实例)
    tmp, h0, e0 = tempfile.mkdtemp(prefix="F_selftest_"), HERE, E_DIR
    try:
        HERE, E_DIR = os.path.join(tmp, "F"), os.path.join(tmp, "E")
        shutil.copytree(os.path.join(h0, "specs"), os.path.join(HERE, "specs"))
        for d_ in (os.path.join(HERE, "out"), os.path.join(E_DIR, "out"), os.path.join(E_DIR, "report")):
            os.makedirs(d_)
        for n, f_ in (("F_confirm", "_sel"), ("F_formal", "_adopt")):           # 真 spec 已填过也能自检:恢复成没填的样子
            s = rd_spec(n)
            s.pop("adopt_same", None); s["cache_hmax"] = None
            meth = {"soc02": "soc_s", "greedy": "greedy_x", "gpred": "gpred_s"}
            keep = [a for a in s["arms"] if not a[0].endswith(f_)]
            s["arms"] = keep + [[m + f_, meth[m], None] for m, _ in M3]
            json.dump(s, open(spec_path(n), "w"))
        def fake(n, Jf, path=None, drop=()):
            """Jf(臂, N, ρ, 种子, 整流) → J。"""
            s = rd_spec(n); meta = dict(code_sha="c", add_sha="a", prereg_sha256="p", appendix_sha256=None)
            with open(path or out_path(n), "w") as f:
                for (N, K, sc), seed, rho, lab, cf in FR.expand(s):
                    J = {a[0]: Jf(a[0], N, rho, seed, lab) for a in s["arms"] if (a[0], seed) not in drop and (a[0], seed, N) not in drop}
                    f.write(json.dumps(dict(exp=s["exp"], stage=s["stage"], N=N, K=K, sc=sc, seed=seed, rho_net=rho, label=lab, cfg_hash=FR.cfg_hash(cf), arms=s["arms"], arms_hash=FR.cfg_hash(s["arms"]), **meta,
                                            J=J, U={a: [j] for a, j in J.items()}, sha={a: f"{j:.9f}" for a, j in J.items()}, E={a: {} for a in J}, m={a: dict(ebal_resid=0.0) for a in J},
                                            err={a[0]: "timeout" for a in s["arms"] if a[0] not in J}, consist={}, econsist={}, info={})) + "\n")
        base = lambda N, rho, seed, lab: .1 + .1 * (rho - .9) + 1e-4 * (seed % 1000) + (.01 if lab == "A" else 0) + N * 1e-3
        best = {"F_tune_soc": "S31", "F_tune_greedy": "G02", "F_tune_gpred": "Q42"}
        for n, b_ in best.items():
            fake(n, lambda a, N, rho, s, lab: base(N, rho, s, lab) + (0 if a == b_ else .02), drop={("S30", 91000)} if n == "F_tune_soc" else ())
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_select()
            P = json.load(open(os.path.join(HERE, "params", "F_select.json"))); cs = rd_spec("F_confirm")
        al_ = {a[0]: a[2] for a in cs["arms"]}
        chk("全流程 select:选中 S31、G02(= 缺省,确认段不重复跑)、Q42;出错的 S30 不入选;确认 spec 9 个臂、窗长 60", [P[m]["sel"] for m, _ in M3] == ["S31", "G02", "Q42"] and P["soc02"]["errors"] == {"S30": 6}
            and "S30" not in P["S_table"]["soc02"] and len(al_) == 9 and "greedy_sel" not in al_ and al_["gpred_sel"] == dict(H=60, a=.5, u="U3", R="B", norm="abs") and cs["cache_hmax"] == 60)
        adj = {"soc02_sel": .0, "soc02_def": .01, "soc02_ns": .02, "greedy_def": .03, "greedy_ns": .01, "gpred_sel": .02, "gpred_defD": .02, "gpred_defB": .01, "gpred_ns": .02}
        cf_ = lambda a, N, rho, s, lab: base(N, rho, s, lab) + adj[a]
        fake("F_confirm", cf_)
        def fakeE(bump=0.0):
            s = rd_spec("F_confirm")
            with open(os.path.join(E_DIR, "out", "E2_confirm.jsonl"), "w") as f:
                for l in open(out_path("F_confirm")):
                    d = json.loads(l); kw = {a[0]: a for a in s["arms"]}
                    J = {m + "_sel": d["J"][m + "_ns"] + (bump if (m, d["N"], d["seed"], d["rho_net"]) == ("gpred", 16, 91019, 1.2) else 0) for m, _ in M3}
                    f.write(json.dumps(dict(d, arms=[[m + "_sel", *kw[m + "_ns"][1:]] for m, _ in M3], J=J, U={a: [j] for a, j in J.items()}, sha={a: f"{j:.9f}" for a, j in J.items()})) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            fakeE(1e-15); b1 = nscheck()
            try:
                cmd_adopt(); b1 = True
            except SystemExit:
                pass
            fakeE(); b2 = nscheck()
        chk("丙版核对:差 1e-15 就不过、adopt 停下;全同才过", not b1 and b2 and rd_spec("F_formal")["cache_hmax"] is None)
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_adopt(); first = open(spec_path("F_formal")).read(); cmd_adopt()
        Q, fs = json.load(open(os.path.join(HERE, "params", "F_adopt.json"))), rd_spec("F_formal")
        chk("全流程 adopt:SoC 取乙、Greedy 取丙(正式段少跑一个臂)、Greedy-P 取甲B;再跑一次结果不变", [Q[m]["arm"] for m, _ in M3] == ["soc02_sel", "greedy_ns", "gpred_defB"] and fs["adopt_same"] == {"greedy_adopt": "greedy_ns"}
            and len(fs["arms"]) == 8 and dict((a[0], a[2]) for a in fs["arms"])["gpred_adopt"] == dict(H=60, a=1, u="U1", R="B", norm="abs") and open(spec_path("F_formal")).read() == first)
        fake("F_confirm", cf_, drop={("gpred_defD", 91010, 9)}); fakeE()
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                cmd_adopt(); st = False
            except SystemExit as e:
                st = "停下" in str(e)
        chk("确认段出错不到 1% 也停下待处理", st)
        aj = dict(pdws=0, dws0=.01, pdws_ns=.03, soc02_adopt=.05, gpred_adopt=.03, soc02_ns=.06, greedy_ns=.02, gpred_ns=.04)
        fake("F_formal", lambda a, N, rho, s, lab: base(N, rho, s, lab) + aj[a] + 1e-6 * (s - 83000) * (a != "pdws"))
        for n, k_ in (("E1", 72), ("E2", 24)):
            json.dump(dict(tests=prev[:k_]), open(os.path.join(E_DIR, "report", n + ".json"), "w"))
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_formal(strict=False)
        js, md = json.load(open(os.path.join(HERE, "report", "F.json"))), open(os.path.join(HERE, "report", "F.md")).read()
        P0 = np.mean([base(N, r, s, "A") for N, r in OVER for s in FSEEDS])
        chk("全流程 formal:最强 = Greedy(丙版),主要数字 = 手算;24 项全胜;标出采用丙版的写法限制", js["estimates"][0]["which"] == "greedy" and near(js["estimates"][0]["r"], 1 - P0 / (P0 + .02 + 1e-6 * 39.5), 1e-9)
            and all(t["tier"] == "胜" for t in js["tests"]) and len(js["combined"]) == 120 and "只能写加溢出没有让它变好" in md and len(js["describe"]) == 10)
        L_ = open(out_path("F_formal")).readlines()
        open(out_path("F_formal"), "w").writelines(L_[:-1])
        try:
            cmd_formal(strict=False); st = False
        except SystemExit:
            st = True
        chk("正式段少一行 → 不汇总", st)
    finally:
        HERE, E_DIR = h0, e0
        shutil.rmtree(tmp)
    # 7. 种子保护、冻结(只核放行逻辑,不生成实例)
    def refused(fn):
        try:
            fn(); return False
        except (SystemExit, AssertionError):
            return True
    al2 = lambda s, p, f=None: refused(lambda: FR._allowed(s, p, f))
    chk("种子:80000–82999、83080、90999、91020 对 dev/regress/formal 全拒绝", all(al2(s, p, f) for s in (80000, 80999, 81000, 81999, 82000, 82079, 82999, 83080, 90999, 91020) for p, f in (("dev", None), ("regress", None), ("formal", dict(exp="F")))))
    chk("种子:83000–83079 没有正式放行就拒绝;91000–91019 开发放行、formal 拒绝", all(al2(s, p) for s in (83000, 83079) for p in ("dev", "regress", "formal")) and not al2(91000, "dev") and not al2(91019, "regress") and al2(91000, "formal", dict(exp="F")))
    chk("没过 set_guard 就不许生成实例", refused(lambda: (FR._G.clear(), FR.guarded_prepare(9, 20, 1, 91000, 1.0, None))))
    p0, sp = FR.PREREG_SHA, rd_spec("F_tune_soc")
    FR.PREREG_SHA = ""
    a_ = refused(lambda: FR.check_spec(sp)) and not refused(lambda: FR.check_spec(rd_spec("SMOKE_F"))) and not refused(lambda: FR.check_spec(rd_spec("REG_zero")))
    FR.PREREG_SHA = p0
    chk("规则没冻结 → 选参拒绝,SMOKE、REG 放行;冻结后选参放行,种子段写错仍拒绝", a_ and not refused(lambda: FR.check_spec(sp)) and refused(lambda: FR.check_spec(dict(sp, seeds=[91000, 91020]))))
    if not os.path.exists(FR.APPENDIX):
        chk("没有附录 → 正式放行失败,且没有写锁文件", refused(lambda: FR.formal_check(rd_spec("F_formal"), spec_path("F_formal"))) and not os.path.exists(FR.LOCK))
    print(f"自检:过 {ok[0]},不过 {ok[1]}")
    return ok[1] == 0


if __name__ == "__main__":
    C = dict(select=cmd_select, adopt=cmd_adopt, formal=cmd_formal)
    if len(sys.argv) != 2 or sys.argv[1] not in [*C, "selftest", "nscheck"]:
        raise SystemExit(__doc__)
    if sys.argv[1] in ("selftest", "nscheck"):
        sys.exit(0 if globals()[sys.argv[1]]() else 1)
    C[sys.argv[1]]()
