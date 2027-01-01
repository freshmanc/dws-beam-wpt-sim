"""addendum_H/H_summ.py —— 预注册补充 H 的检验和汇总。

用法(输出固定在 out/<spec 名>.jsonl,spec 固定在 specs/):
  python H_summ.py selftest     合成数据自检;不生成任何实例
  python H_summ.py formal       正式段两个 spec 全部完成且核查通过才计算;写 report/H.md 和 H.json
统计函数用冻结的 sim_v2/summ_s6.py;整簇重抽用 F_summ.reduction(与补充 F 的原件相同)。
补充 E、F、G 的 128 个 p 值从各自报告只读取,并记 SHA-256。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(FG, "sim_v2")]
import summ_s6 as S6  # noqa: E402
import F_summ as FS  # noqa: E402
import H_specs as HS  # noqa: E402

SEEDS = list(range(*HS.FORMAL))
OPP = {"soc02": ("SoC-0.2", "soc02_F"), "greedy": ("Greedy", "greedy_F"), "gpred": ("Greedy-P", "gpred_F"), "fluid": ("Fluid-RS", "fluid_G")}      # 顺序也是并列时的先后
ARMS = [a[0] for a in HS.ARMS]
GOOD, BAD, pc = FS.GOOD, ("小输", "输"), FS.pc
LAMS = (0, 0.25, 0.5, 0.75, 1)


def cells(i, rho=None):
    """第 i 项的格 (标签, N, K, ρ);rho 是筛 ρ 的函数。"""
    _, lab, cs, rh = HS.COND[i]
    return [(lab, c[0], c[1], r) for c in cs for r in rh if rho is None or rho(r)]


def groups(i):
    """估计值要报的格组:全部格;第 0–6 项再分 ρ≥1.0 和 ρ=0.9。第 7–10 项只有 ρ=1.0、1.2,不再分。"""
    g = [("全部格", cells(i))]
    return g + [("ρ≥1.0", cells(i, lambda r: r >= 1.0)), ("ρ=0.9", cells(i, lambda r: r == 0.9))] if i <= 6 else g


# ── 读数据 ─────────────────────────────────────────────────────────────────────
def load():
    """两个正式 spec 一起读:{(标签,N,K,ρ,种子): {臂: dict(J,m)}} 和唯一的版本。"""
    import H_run as HR
    D, ver = {}, set()
    for n in ("H_cond", "H_scale"):
        with open(os.path.join(HERE, "specs", n + ".json")) as f:
            spec = json.load(f)
        out = os.path.join(HERE, "out", n + ".jsonl")
        c = HR.check(spec, out)
        if not c["done"]:
            raise SystemExit(f"{n} 没有全部完成或核查不过,不汇总:{c}")
        for d in HR.read_rows(out):
            assert d["arms_hash"] == HR.cfg_hash(spec["arms"]), f"{n} 的输出和现在的 spec 参数不同"
            ver.add((d["code_sha"], d["add_sha"], d["prereg_sha256"], d["appendix_sha256"]))
            k = (d["label"], d["N"], d["K"], d["rho_net"], d["seed"])
            assert k not in D, k
            D[k] = {m: dict(J=d["J"][m], m=d["m"][m]) for m in d["J"]}
    if len(ver) != 1:
        raise SystemExit(f"输出混有不同的代码/规则版本:{ver}")
    return D, ver.pop()


# ── 检验族 GH ────────────────────────────────────────────────────────────────
def by_seed(D, cs, m, o):
    """按种子聚合:每个种子把这些格的 d = J_o − J_m 取平均。任一格缺 m 或 o 的种子整个剔除。返回 (d, ΣJ_o, ΣJ_m)。"""
    use = [s for s in SEEDS if all(x in D.get((*c, s), {}) for c in cs for x in (m, o))]
    so, sm = ([sum(D[(*c, s)][x]["J"] for c in cs) for s in use] for x in (o, m))
    dv = [float(np.mean([D[(*c, s)][o]["J"] - D[(*c, s)][m]["J"] for c in cs])) for s in use]
    return np.array(dv), so, sm


def gh(D):
    out = []
    for i in range(1, 11):
        for m, (nm, arm) in OPP.items():
            st = S6.stats_units(*by_seed(D, cells(i), "pdws", arm))
            excl = len(SEEDS) - st["n"]
            st.update(family="GH", id=f"第 {i} 项 {HS.COND[i][0]}:P-DWS 对 {nm} 采用版", cond=i, o=m, units_expected=len(SEEDS), excluded=excl, incomplete=FS.too_many(excl, len(SEEDS)))
            if st["incomplete"]:
                st["p"] = 1.0
            out.append(st)
    assert len(out) == 40
    for r, a in zip(out, S6.holm([r["p"] for r in out])):
        r["p_holm"] = float(a); r["sig"] = bool(a <= S6.ALPHA) and not r["incomplete"]
        r["tier"] = "未完成" if r["incomplete"] else "测不出差别(全平)" if r["all_tie"] else S6.tier(r["sig"], r["hl"], r["mean"])
    return out


def combine(prev, G):
    """128+40=168 项一起做一次 Holm;p 值不变,以前的判读不重新判。"""
    al = prev + G
    assert (len(prev), len(G)) == (128, 40)
    return [dict(family=r["family"], id=r["id"], N=r.get("N"), rho=r.get("rho"), cond=r.get("cond"), o=r.get("o"), p=r["p"], p_holm=r["p_holm"], tier=r.get("tier"),
                 p_holm_all=float(a), sig_all=bool(a <= S6.ALPHA) and not r["incomplete"]) for r, a in zip(al, S6.holm([r["p"] for r in al]))]


# ── 估计值(不检验)──────────────────────────────────────────────────────────
def strongest(D, cs):
    """四个采用版里在这组格上平均 J 之和最小的;只用 P-DWS 和四个采用版在这组格上都有结果的种子;相等取 OPP 里排前的。"""
    use = [s for s in SEEDS if all(x in D.get((*c, s), {}) for c in cs for x in ("pdws", *(a for _, a in OPP.values())))]
    return min(OPP, key=lambda m: sum(D[(*c, s)][OPP[m][1]]["J"] for c in cs for s in use)) if use else None


def red(D, cs, a, b, need=()):
    r, ci, n = FS.reduction(D, SEEDS, a, b, cs, need=need)
    return dict(r=r, ci=ci, n=n, dropped=len(SEEDS) - n)


def estimates(D):
    """每项每组格:对最强对手、对四个对手、对 backlog 变体(dws0)的 r。全部格那组另给换 λ 的 r(λ=0 平均断电,λ=1 最大断电)。"""
    out = []
    for i in HS.COND:
        for g, cs in groups(i):
            b = strongest(D, cs)
            if b:
                out.append(dict(cond=i, cells=g, kind="最强", which=b, lam=0.5, **red(D, cs, "pdws", OPP[b][1], need=tuple(a for _, a in OPP.values()))))
            out += [dict(cond=i, cells=g, kind="对手", which=m, lam=0.5, **red(D, cs, "pdws", a)) for m, (_, a) in OPP.items()]
            out.append(dict(cond=i, cells=g, kind="变体", which="dws0", lam=0.5, **red(D, cs, "pdws", "dws0")))
        cs = cells(i)
        for la in LAMS:
            if la != 0.5:
                D2 = {(*c, s): {a: dict(J=(1 - la) * v["m"]["U_mean"] + la * v["m"]["U_max"]) for a, v in D.get((*c, s), {}).items()} for c in cs for s in SEEDS}
                out += [dict(cond=i, cells="全部格", kind="换λ", which=m, lam=la, **red(D2, cs, "pdws", a)) for m, a in [(m, a) for m, (_, a) in OPP.items()] + [("dws0", "dws0")]]
    return out


def levels(D):
    """每项每格每臂对种子平均的 J、平均断电、最大断电;每项 P-DWS 对 dws0 的按种子聚合 d(只描述)。"""
    tab = [dict(cond=i, label=c[0], N=c[1], K=c[2], rho=c[3], arm=a, n=len(v), J=float(np.mean([x["J"] for x in v])), U_mean=float(np.mean([x["m"]["U_mean"] for x in v])), U_max=float(np.mean([x["m"]["U_max"] for x in v])))
           for i in HS.COND for c in cells(i) for a in ARMS if (v := [D[(*c, s)][a] for s in SEEDS if a in D.get((*c, s), {})])]
    var = []
    for i in HS.COND:
        st = S6.stats_units(*by_seed(D, cells(i), "pdws", "dws0"))
        var.append(dict(cond=i, n=st["n"], mean=st["mean"], ci=st["ci"], hl=st["hl"], wtl=st["wtl"]))
    return tab, var


# ── 写法判定(规则 §7)──────────────────────────────────────────────────────
def verdict(G, es):
    """每个条件只由自己的 4 个检验决定写法。返回 [(条件号, 类别, 文字)] 和总说法。"""
    L, main = [], {x["cond"]: x for x in es if x["kind"] == "最强" and x["cells"] == "全部格"}
    for i in range(1, 11):
        T = [r for r in G if r["cond"] == i]
        bad, non = [r for r in T if r["tier"] in BAD], [r for r in T if r["tier"] not in GOOD + BAD]
        nm = lambda rs: "、".join(f"{OPP[r['o']][0]}({r['tier']})" for r in rs)
        x = main.get(i)
        q = (f"对最强对手({OPP[x['which']][0]})r = {pc(x['r'])} [{pc(x['ci'][0])}, {pc(x['ci'][1])}]" + (",区间含 0" if x["ci"][0] <= 0 <= x["ci"][1] else "")) if x else "没有种子可算最强对手"
        if bad:
            L.append((i, "输", f"点名写明输给 {nm(bad)},正文“不利结果”一段也写" + (f";另点名 {nm(non)}" if non else "") + f";{q}"))
        elif non:
            L.append((i, "测不出", f"点名 {nm(non)},不写“相当”,不写“在该条件下仍更好”;{q}"))
        else:
            L.append((i, "更好", f"写“在该条件下仍更好”;{q}"))
    ok = [i for i, k, _ in L if k == "更好"]
    al = "可以写“在全部 10 个条件下都更好”" if len(ok) == 10 else f"不写“全部条件下都更好”;写 10 个条件里 {len(ok)} 个成立,并逐个点名其余的:{[i for i, k, _ in L if k != '更好']}"
    return L, al


# ── 报告 ─────────────────────────────────────────────────────────────────────
def report(D, prev):
    G = gh(D)
    al, es, (tb, var) = combine(prev, G), estimates(D), levels(D)
    vd, whole = verdict(G, es)
    p3 = lambda x: f"[{pc(x[0])},{pc(x[1])}]" if x[0] is not None else "[—]"
    f3 = lambda x: f"[{x[0]:+.5f},{x[1]:+.5f}]" if x[0] is not None else "[—]"
    p1 = lambda x: pc(x) if x is not None else "—"
    L = ["# 补充 H:附加实验换成调好参数的对手(预注册补充,看过前面的结果后设计,使用新种子)", "", "所有方法都是在没有误差、N=9 和 N=16 的条件下调的参,这里都没有重新调。", "", "## 写法判定(规则 §7)", f"- 总说法:{whole}"]
    L += [f"- 第 {i} 项 {HS.COND[i][0]}:{t}" for i, _, t in vd]
    L += ["", "## GH(40 个检验,按种子聚合,族内 Holm;合并列 = 和以前 128 项合起来的 168 项 Holm)", "```", "项 对手       种子 剔除 胜/平/负   mean(d)   HL       95%区间              p         p_Holm    合并Holm  判读"]
    L += [f"{r['cond']:2d} {OPP[r['o']][0]:9s} {r['n']:4d} {r['excluded']:3d}  {'/'.join(map(str, r['wtl'])):8s} {r['mean']:+.5f} {r['hl']:+.5f} {f3(r['ci'])} {r['p']:.3e} {r['p_holm']:.3e} {y['p_holm_all']:.3e} {r['tier']}" for r, y in zip(G, al[128:])]
    L += ["```", "", "## 相对降幅 r = 1 − ΣJ_P-DWS/ΣJ_对照(不检验;最强对手按这批种子选定,重抽时固定,区间不含挑选的不确定性)", "```"]
    for i in HS.COND:
        L.append(f"第 {i} 项 {HS.COND[i][0]}" + ("(只描述)" if i == 0 else ""))
        for x in es:
            if x["cond"] == i:
                nm = "backlog 变体" if x["which"] == "dws0" else OPP[x["which"]][0]
                L.append(f"  {x['cells']:6s} λ={x['lam']:g} {'最强=' if x['kind'] == '最强' else ''}{nm}  {p1(x['r'])} {p3(x['ci'])} 种子 {x['n']} 剔除 {x['dropped']}")
    L += ["```", "", "## P-DWS 对 backlog 变体(d = J_变体 − J_P-DWS,按种子聚合,只描述)", "```"] + [f"{x['cond']:2d} n {x['n']} d {x['mean']:+.5f} {f3(x['ci'])} HL {x['hl']:+.5f} 胜/平/负 {'/'.join(map(str, x['wtl']))}" for x in var]
    L += ["```", "", "## 各格对种子平均:J / 平均断电 / 最大断电", "```"]
    for i in HS.COND:
        for c in cells(i):
            L.append(f"{i:2d} {c[0]:8s} N{c[1]:<2d} K{c[2]:<2d} ρ={c[3]:<4g} " + "  ".join(f"{x['arm']} {x['J']:.4f}/{x['U_mean']:.4f}/{x['U_max']:.4f}" for x in tb if (x["cond"], x["N"], x["K"], x["rho"]) == (i, *c[1:])))
    return "\n".join(L + ["```", ""]), dict(tests=G, combined=al, estimates=es, levels=tb, variant=var, verdict=[dict(cond=i, kind=k, text=t) for i, k, t in vd], whole=whole)


def read_prev():
    """补充 E 的 96 项、F 的 24 项、G 的 8 项,只读。G.json 里记的 E1、E2、F 哈希须与现在的文件相同。"""
    import H_run as HR
    p = {"E1": "addendum/report/E1.json", "E2": "addendum/report/E2.json", "F": "addendum_F/report/F.json", "G": "addendum_G/report/G.json"}
    p = {k: os.path.join(FG, v) for k, v in p.items()}
    sha, R = {k: HR.sha256_file(v) for k, v in p.items()}, {}
    for k, v in p.items():
        with open(v) as f:
            R[k] = json.load(f)
    assert {k: R["G"]["read_only_sha256"][k] for k in ("E1", "E2", "F")} == {k: sha[k] for k in ("E1", "E2", "F")}, "补充 E、F 的报告和补充 G 用的不是同一份"
    prev = R["E1"]["tests"] + R["E2"]["tests"] + R["F"]["tests"] + R["G"]["tests"]
    assert [len(R[k]["tests"]) for k in p] == [72, 24, 24, 8] and [r["p"] for r in prev] == [r["p"] for r in R["G"]["combined"]], "128 项和补充 G 合并表里的不同"
    return prev, sha


def cmd_formal(strict=True):
    import H_run as HR
    D, ver = load()
    if strict:                                                 # 正式汇总时,代码、附录必须还是跑的时候那一版
        want = (HR.FROZEN_CODE, HR.add_manifest()[0], HR.PREREG_SHA, HR._with_sha(HR.APPENDIX))
        assert ver == want, f"输出的版本 {ver} 与当前 {want} 不同"
    prev, sha = read_prev()
    md, js = report(D, prev)
    js["read_only_sha256"] = sha
    os.makedirs(os.path.join(HERE, "report"), exist_ok=True)
    for n, t in (("H.md", md), ("H.json", json.dumps(js, ensure_ascii=False, indent=1))):
        with open(os.path.join(HERE, "report", n), "w") as f:
            f.write(t)
        print("写出", n)


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        import H_selftest
        sys.exit(0 if H_selftest.main() else 1)
    if sys.argv[1:] != ["formal"]:
        raise SystemExit(__doc__)
    cmd_formal()
