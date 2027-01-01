"""addendum/add_summ.py —— 预注册补充 E(v1)的开发段定参、正式段检验和汇总。

用法(输出文件固定在 out/<spec 名>.jsonl,spec 固定在 specs/):
  python add_summ.py selftest
  开发段:calib            由 E1_calib 算换算系数 c_{m,N},填进 E1_scan、E1_formal_A、E1_formal_lin
          grid             由 E1_calib+E1_scan(+外推)定正式 γ 网格;扫描范围不够时写 specs/E1_scan_extN.json 并以返回码 3 退出
          select           由 E2_tune_* 选参,填 E2_confirm;adopt:由 E2_confirm 定采用版,填 E2_formal
          e3               E3 描述表
  正式段:e1 / e2          该实验的正式 spec 全部完成且核查通过才计算(§5.5);combine:两族都算完后做 96 个检验合起来的 Holm(§5.1)
定参结果写 params/*.json;汇总写 report/*.md 和 *.json。
统计函数(Wilcoxon、Holm、HL、r_rb、bootstrap 下标表、五档)直接用冻结的 sim_v2/summ_s6.py。"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(os.path.dirname(HERE), "sim_v2")
sys.path[:0] = [HERE, SIM_DIR]
import summ_s6 as S6  # noqa: E402

E1M = ["pdws_e", "dws0_e", "greedy_e"]
E1NAME = {"pdws_e": "P-DWS-E", "dws0_e": "backlog-E", "greedy_e": "Greedy-E"}
CELLS = [(N, r) for N in (9, 16) for r in (0.9, 1.0, 1.1, 1.2)]
OVER = [c for c in CELLS if c[1] >= 1.0]
SAVE_LO, SAVE_HI = 0.05, 0.25
XS = (0.10, 0.20)
PTX_T = 32.0 * 3600                      # P_tx·T(每台,J)
TIE_R = 0.001                            # 0.1 个百分点


# ── 读数据 ─────────────────────────────────────────────────────────────────────
def specs_dir(n):
    return os.path.join(HERE, "specs", n + ".json")


def load(names):
    """读几个 spec 的输出,核完整性与版本,返回 {label: {(N,ρ,seed): {臂: dict(J,E,m)}}}。"""
    import add_run as AR
    D = defaultdict(lambda: defaultdict(dict)); desc = {}; ver = set()
    for n in names:
        spec, out = json.load(open(specs_dir(n))), os.path.join(HERE, "out", n + ".jsonl")
        c = AR.check(spec, out)
        if not c["done"]:
            raise SystemExit(f"{n} 没有全部完成或核查不过,不汇总:{c}")
        for d in AR.read_rows(out):
            ver.add((d["code_sha"], d["add_sha"], d["prereg_sha256"], d["appendix_sha256"]))
            k = (d["N"], d["rho_net"], d["seed"])
            ds = {x: d["info"].get(x) for x in S6.INST_DESC}
            if desc.setdefault((d["label"], k), ds) != ds:
                raise SystemExit(f"配对实例描述量不等:{k}")
            for m in d["J"]:
                assert m not in D[d["label"]][k], (n, k, m)
                D[d["label"]][k][m] = dict(J=d["J"][m], E=d["E"][m], m=d["m"][m])
            D[d["label"]][k]["_lbar"] = d["info"].get("lbar_J")
    if len(ver) > 1:
        raise SystemExit(f"输出混有不同的代码/规格版本:{ver}")
    return D


def fill(name, fn):
    """把 null 参数填进 spec;已填过且值不同就报错。"""
    s = json.load(open(specs_dir(name))); old = json.dumps(s)
    fn(s)
    if json.dumps(s) != old:
        json.dump(s, open(specs_dir(name), "w"), ensure_ascii=False, indent=1); print("已填", name)


def put(d, k, v):
    assert d[k] is None or d[k] == v, f"参数 {k} 已填成 {d[k]},与 {v} 不同"
    d[k] = v


def save(kind, name, obj):
    os.makedirs(os.path.join(HERE, kind), exist_ok=True)
    f = os.path.join(HERE, kind, name)
    with open(f, "w") as g:
        g.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, indent=1))
    print("写出", f)


# ── 小工具 ────────────────────────────────────────────────────────────────────
def sig_round(x, n):
    return float(f"{x:.{n - 1}e}")


def boot_ci(v):
    """单元(种子)均值的 95% 整簇 bootstrap 区间。"""
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return [float("nan")] * 2
    b = v[S6.boot_table(len(v))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def too_many(excl, n):
    return excl > math.floor(S6.EXCL_MAX * n + 1e-9)


# ── E1 定标与网格(§2.3、§2.4)──────────────────────────────────────────────
def scale_coef(S):
    """S:{(方法,N): 首选得分÷(ℓ̄Δt) 的中位数}。返回 {方法:{N:c}},4 位有效数字,P-DWS 恒为 1。"""
    return {m: {str(N): (1 if m == "pdws_e" else sig_round(S[m, N] / S["pdws_e", N], 4)) for N in (9, 16)} for m in E1M}


def median_first(chunks):
    v = np.concatenate([c.ravel() for c in chunks])
    return float(np.median(v[np.isfinite(v) & (v > 0)]))


def cross(gs, s, target):
    """s 第一次达到 target 的 γ(在 log γ 上线性插值)。返回 (γ, None) 或 (None, "down"/"up")。"""
    s = np.asarray(s, dtype=float)
    if s[0] >= target:
        return (float(gs[0]), None) if s[0] == target else (None, "down")
    for i in range(1, len(gs)):
        if s[i] >= target:
            f = (target - s[i - 1]) / (s[i] - s[i - 1])
            return float(np.exp(np.log(gs[i - 1]) + f * (np.log(gs[i]) - np.log(gs[i - 1])))), None
    return None, "up"


def gamma_grid(sav, base=(1.0, 1000.0)):
    """sav:{γ: [8 格的平均节能比例]}。返回 dict(grid=[γ1..γ5], endpoint=[…]) 或 dict(need=[要补跑的 γ])。base:原扫描的两端。"""
    gs = sorted(sav)
    smax, smin = [max(sav[g]) for g in gs], [min(sav[g]) for g in gs]
    need, res, ends = set(), [], []
    for tgt, s, tag in ((SAVE_LO, smax, "γ1"), (SAVE_HI, smin, "γ5")):
        g, side = cross(gs, s, tgt)
        if side:
            lo, hi = gs[0], gs[-1]
            if side == "down" and lo > base[0] / 100 * 1.01:
                need.add(sig_round(lo / 10, 3)); continue
            if side == "up" and hi < base[1] * 100 * 0.99:
                need.add(sig_round(hi * 10, 3)); continue
            g = float(lo if side == "down" else hi); ends.append(f"{tag} 取扫描端点 {g:g}")
        res.append(g)
    if need:
        return dict(need=sorted(need))
    g1, g5 = res
    assert g1 < g5, f"γ1={g1} 不小于 γ5={g5},规则没有定义,待处理"
    return dict(grid=[sig_round(math.exp(math.log(g1) + (math.log(g5) - math.log(g1)) * i / 4), 3) for i in range(5)], endpoint=ends, raw=[g1, g5])


def cmd_calib():
    import add_run as AR
    out = os.path.join(HERE, "out", "E1_calib.jsonl")
    D = load(["E1_calib"])["A"]
    ch = defaultdict(list)
    for d in AR.read_rows(out):
        z = np.load(os.path.join(AR.sched_dir(out), AR.sched_name(d).replace(".npz", ".first.npz")))
        for m in E1M:
            ch[m, d["N"]].append(z[f"{m}|0"] / d["info"]["lbar_J"])
    S = {k: median_first(v) for k, v in ch.items()}
    c = scale_coef(S)
    save("params", "E1_c.json", dict(c=c, S={f"{m}|N{N}": v for (m, N), v in S.items()}, n_inst=len(D)))
    def f(s):
        for a in s["arms"]:
            if isinstance(a[2]["c"], dict):
                for N in ("9", "16"):
                    put(a[2]["c"], N, c[a[1]][N])
    for n in ("E1_scan", "E1_formal_A", "E1_formal_lin"):
        fill(n, f)
    print(c)


def savings(D, m, g):
    """方法 m、门槛 g:8 格各自的平均节能比例(先逐种子算 s = 1 − E(γ)/E(0),再对种子平均)。"""
    return [float(np.mean([1 - v[f"{m}|{g:g}"]["E"]["E"] / v[f"{m}|0"]["E"]["E"] for k, v in D.items() if k[:2] == c])) for c in CELLS]


def cmd_grid():
    names = ["E1_calib", "E1_scan"] + [f"E1_scan_ext{i}" for i in (1, 2) if os.path.exists(specs_dir(f"E1_scan_ext{i}"))]
    D = load(names)["A"]
    gam = {m: sorted({a[2]["gamma"] for n in names[1:] for a in json.load(open(specs_dir(n)))["arms"] if a[1] == m}) for m in E1M}
    sav = {m: {g: savings(D, m, g) for g in gam[m]} for m in E1M}
    R = {m: gamma_grid(sav[m]) for m in E1M}
    save("params", "E1_grid.json", dict(R, savings={m: {f"{g:g}": v for g, v in s.items()} for m, s in sav.items()}))
    print(json.dumps(R, ensure_ascii=False))
    if any("need" in r for r in R.values()):
        s = json.load(open(specs_dir("E1_scan")))
        c = {a[1]: a[2]["c"] for a in s["arms"]}
        i = len(names) - 1
        assert i <= 2
        s.update(stage=f"scan_ext{i}", arms=[[f"{m}|{g:g}", m, dict(gamma=g, c=c[m])] for m in E1M for g in R[m].get("need", [])])
        json.dump(s, open(specs_dir(f"E1_scan_ext{i}"), "w"), ensure_ascii=False, indent=1)
        print(f"扫描范围不够,已写 specs/E1_scan_ext{i}.json"); return 3
    def f(s):
        for a in s["arms"]:
            i = int(a[0].split("|g")[1])
            if i:
                put(a[2], "gamma", R[a[1]]["grid"][i - 1])
    for n in ("E1_formal_A", "E1_formal_lin"):
        fill(n, f)
    return 0


# ── E2 选参与采用(§3.3、§3.4)──────────────────────────────────────────────
VALS = dict(band=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0], q=[0, 1, 2, 4], h0=[1, 3, 10, 30, 100, 300], p=[0.5, 1, 2, 4],
            tau_u=[10, 30, 100, 300, 1000], H=[10, 30, 60, 120, 300], a=[0.5, 1, 2])
E2M = {"soc02": ("E2_tune_soc", "S19", "soc_x"), "greedy": ("E2_tune_greedy", "G02", "greedy_x"), "gpred": ("E2_tune_gpred", "P29", "gpred_x")}


def distance(kw, dfl):
    """(改动的参数个数, 离缺省值的格数之和)。类别型参数(归一、紧迫度形式)改了算 1 格;换紧迫度形式后新出现、缺省里没有的参数
    (exp 的 τ)算改 1 个、1 格;缺省里有而新形式没有的参数(h0)不计。"""
    n = dist = 0
    for k, v in kw.items():
        if k in dfl and v == dfl[k]:
            continue
        n += 1
        dist += abs(VALS[k].index(v) - VALS[k].index(dfl[k])) if (k in VALS and k in dfl) else 1
    return n, dist


def endpoints(kw):
    r = []
    for k, v in kw.items():
        if k in VALS:
            vs = [1, 2, 4] if (k == "p" and kw.get("form") == "lin") else VALS[k]
            if v in (vs[0], vs[-1]):
                r.append(f"{k}={v:g}")
    return r


def select(sumJ, arms, dfl):
    """sumJ:{编号: 六格平均 J 之和}(只含没有出错的配置);arms:{编号: 参数};dfl:缺省编号。返回 (选中编号, R 表, 平局名单)。"""
    assert dfl in sumJ, "缺省配置出错,R 没有定义,待处理"
    R = {i: s / sumJ[dfl] - 1 for i, s in sumJ.items()}
    lo = min(R.values())
    tie = [i for i in R if R[i] - lo <= TIE_R + 1e-12]
    return min(tie, key=lambda i: (*distance(arms[i], arms[dfl]), i)), R, sorted(tie)


def cmd_select():
    P, tab = {}, {}
    for m, (spec, dfl, fnm) in E2M.items():
        s = json.load(open(specs_dir(spec)))
        D = load([spec])["lin"]
        arms = {a[0]: a[2] for a in s["arms"]}
        cells = sorted({k[:2] for k in D})
        assert len(D) == 60 and len(cells) == 6
        bad = {i: sum(i not in v for v in D.values()) for i in arms}
        sj = {i: float(sum(np.mean([v[i]["J"] for k, v in D.items() if k[:2] == c]) for c in cells)) for i in arms if not bad[i]}
        sel, R, tie = select(sj, arms, dfl)
        P[m] = dict(sel=sel, kw=arms[sel], is_default=sel == dfl, R=R[sel], tie=tie, endpoints=endpoints(arms[sel]), errors={i: b for i, b in bad.items() if b})
        tab[m] = dict(sorted(R.items(), key=lambda x: x[1]))
    save("params", "E2_select.json", dict(P, R_table=tab))
    hm = max(60, P["gpred"]["kw"]["H"])
    def f(s):
        keep = []
        for a in s["arms"]:
            if a[0].endswith("_sel"):
                m = a[0][:-4]
                if P[m]["is_default"]:
                    continue
                a[2] = P[m]["kw"]
            keep.append(a)
        s["arms"] = keep; put(s, "cache_hmax", hm)
    fill("E2_confirm", f)
    print({m: (p["sel"], round(p["R"], 5)) for m, p in P.items()})


def adopt_rule(D, m):
    """确认段:ρ≥1.0 六格的 R(选中对缺省),两种整流取较差的;≤ 0 才采用。"""
    R = {}
    for lab in ("lin", "A"):
        s = [sum(np.mean([v[x]["J"] for k, v in D[lab].items() if k[:2] == c]) for c in OVER) for x in (m + "_sel", m)]
        R[lab] = float(s[0] / s[1] - 1)
    return R, max(R.values()) <= 0


def cmd_adopt():
    P = json.load(open(os.path.join(HERE, "params", "E2_select.json")))
    D = load(["E2_confirm"])
    Q = {}
    for m, (_, dfl, fnm) in E2M.items():
        if P[m]["is_default"]:
            Q[m] = dict(adopt=dfl, reason="选中的就是缺省配置", same=True); continue
        miss = sum((m not in v or m + "_sel" not in v) for lab in D for v in D[lab].values())
        assert miss == 0, f"{m} 确认段有 {miss} 个实例出错,规格没有定义怎么算,待处理"
        R, ok = adopt_rule(D, m)
        Q[m] = dict(adopt=P[m]["sel"] if ok else dfl, R=R, same=not ok, kw=P[m]["kw"] if ok else None, endpoints=P[m]["endpoints"] if ok else [],
                    reason="较差的 R ≤ 0,采用" if ok else "较差的 R > 0,沿用缺省")
    save("params", "E2_adopt.json", Q)
    hm = max(60, Q["gpred"]["kw"]["H"]) if not Q["gpred"]["same"] else 60
    def f(s):
        keep, same = [], {}
        for a in s["arms"]:
            if a[0].endswith("_adopt"):
                m = a[0][:-6]
                if Q[m]["same"]:
                    same[a[0]] = m; continue
                a[2] = Q[m]["kw"]
            keep.append(a)
        s["arms"] = keep; s["adopt_same"] = same; put(s, "cache_hmax", hm)
    fill("E2_formal", f)
    print({m: (q["adopt"], q["reason"]) for m, q in Q.items()})


# ── 检验 ─────────────────────────────────────────────────────────────────────
def finish(rows, sizes):
    """族内 Holm、判档。rows 里 p=1、incomplete 的照样占族的位置。"""
    for fam, size in sizes.items():
        idx = [i for i, r in enumerate(rows) if r["family"] == fam]
        assert len(idx) == size, (fam, len(idx), size)
        for i, a in zip(idx, S6.holm([rows[i]["p"] for i in idx])):
            r = rows[i]; r["p_holm"] = float(a); r["sig"] = bool(a <= S6.ALPHA) and not r["incomplete"]
            r["tier"] = ("未完成" if r["incomplete"] else r.get("tier") if fam == "FX1a" else "测不出差别(全平)" if r["all_tie"] else S6.tier(r["sig"], r["hl"], r["mean"]))
    return rows


def test_row(fam, cid, cell, d, so, sm, n_exp, alt="two-sided"):
    st = S6.stats_units(d, so, sm)
    if alt != "two-sided" and len(d):
        st["p"], st["all_tie"] = S6.wilcoxon_p(d, alt)
    excl = n_exp - len(d)
    inc = too_many(excl, n_exp)
    st.update(family=fam, id=cid, N=cell[0], rho=cell[1], units_expected=n_exp, excluded=excl, incomplete=inc)
    if inc:
        st["p"] = 1.0
    return st


def interp_J(E, J, e):
    """把各点按 E 排序,E 相同的先把 J 取平均,在 e 处对 J 线性插值;不外推,落在范围外返回 None。"""
    E, J = np.asarray(E, dtype=float), np.asarray(J, dtype=float)
    u = np.unique(E)
    if not u[0] <= e <= u[-1]:
        return None
    return float(np.interp(e, u, [J[E == x].mean() for x in u]))


def e1_tests(D, seeds):
    rows = []
    n = len(seeds)
    G = [f"g{i}" for i in range(6)]
    for c in CELLS:
        I = {s: D.get((*c, s), {}) for s in seeds}
        for i in range(1, 6):                                       # FX1a
            z = [(v["pdws_e|g0"], v[f"pdws_e|g{i}"]) for v in I.values() if "pdws_e|g0" in v and f"pdws_e|g{i}" in v]
            dJ = np.array([b["J"] - a["J"] for a, b in z])
            sv = np.array([1 - b["E"]["E"] / a["E"]["E"] for a, b in z])
            r = test_row("FX1a", f"γ{i} 非劣", c, S6.MIN_EFF - dJ, [b["J"] for a, b in z], [a["J"] for a, b in z], n, "greater")
            r.update(gamma_i=i, dJ=float(dJ.mean()) if len(z) else None, dJ_ci=boot_ci(dJ), save=float(sv.mean()) if len(z) else None, save_ci=boot_ci(sv))
            rows.append(r)
        for o in ("dws0_e", "greedy_e"):                            # FX1b
            for x in XS:
                d, jo, jm = [], [], []
                for v in I.values():
                    if any(f"{m}|{g}" not in v for m in ("pdws_e", o) for g in G):
                        continue                                    # 缺一个 γ 点,整条曲线不用(§5.2)
                    es = (1 - x) * v["pdws_e|g0"]["E"]["E"]
                    a, b = (interp_J([v[f"{m}|{g}"]["E"]["E"] for g in G], [v[f"{m}|{g}"]["J"] for g in G], es) for m in ("pdws_e", o))
                    if a is None or b is None:
                        continue
                    d.append(b - a); jo.append(b); jm.append(a)
                r = test_row("FX1b", f"P-DWS-E 对 {E1NAME[o]} 节能{x:.0%}", c, np.array(d), jo, jm, n)
                r.update(o=o, x=x); rows.append(r)
    finish(rows, dict(FX1a=40, FX1b=32))
    for r in rows:
        if r["family"] == "FX1a":
            r["saving_ok"] = bool(r["sig"] and r["save"] >= SAVE_LO and r["save_ci"][0] > 0)
            r["tier"] = "未完成" if r["incomplete"] else "节能成立" if r["saving_ok"] else "非劣但节能不够" if r["sig"] else "非劣不成立"
    return rows


def e1_curves(D, seeds, gammas):
    out = []
    for c in CELLS:
        for m in E1M:
            for i in range(6):
                v = [D[(*c, s)][f"{m}|g{i}"] for s in seeds if f"{m}|g{i}" in D.get((*c, s), {})]
                if not v:
                    continue
                J, e = [x["J"] for x in v], [x["E"]["E"] / x["E"]["E_av"] for x in v]
                q = dict(N=c[0], rho=c[1], m=m, i=i, gamma=gammas[m][i], n=len(v), J=float(np.mean(J)), J_ci=boot_ci(J), e=float(np.mean(e)), e_ci=boot_ci(e),
                         e_nosw=float(np.mean([x["E"]["E_nosw"] / x["E"]["E_av"] for x in v])), U_mean=float(np.mean([x["m"]["U_mean"] for x in v])),
                         U_max=float(np.mean([x["m"]["U_max"] for x in v])), eff=float(np.mean([x["m"]["e_deliv"] / x["E"]["E"] if x["E"]["E"] > 0 else np.nan for x in v])))
                if m == "pdws_e":
                    q["J_plus"] = float(np.mean([x["J"] + gammas[m][i] * x["E"]["ebar"] for x in v]))
                out.append(q)
    return out


def tier_counts(rows):
    c = defaultdict(int)
    for r in rows:
        c[r["tier"]] += 1
    return dict(c)


def e1_verdict(rows):
    """§2.8 的判定,只给事实和触发的写法。"""
    L = []
    A = [r for r in rows if r["family"] == "FX1a"]
    best = {}
    for c in CELLS:
        ok = [r for r in A if (r["N"], r["rho"]) == c and r["saving_ok"]]
        if ok:
            r = best[c] = max(ok, key=lambda r: r["save"])
            L.append(f"N{c[0]} ρ={c[1]}:可省 {r['save']:.1%}(区间 {r['save_ci'][0]:.1%}～{r['save_ci'][1]:.1%},γ{r['gamma_i']}),J 变化 {r['dJ']:+.4f}(区间 {r['dJ_ci'][0]:+.4f}～{r['dJ_ci'][1]:+.4f})")
        else:
            L.append(f"N{c[0]} ρ={c[1]}:没有一个 γ 节能成立")
    L.append("8 格都成立,可写“在全部主设置下”" if len(best) == 8 else f"节能成立 {len(best)}/8 格,逐格点名")
    if not any(c in best for c in OVER):
        L.append("过载六格都不成立 → 按 §2.8 写“在 ρ≥1.0 时,减少发射几乎按比例增加断电,调度器没有免费的节能空间”")
    for o in ("dws0_e", "greedy_e"):
        B = [r for r in rows if r["family"] == "FX1b" and r["o"] == o]
        six, two = [r for r in B if r["rho"] >= 1.0], [r for r in B if r["rho"] < 1.0]
        allwin = all(r["tier"] in ("胜", "小胜") for r in six)
        L.append(f"对 {E1NAME[o]}:ρ≥1.0 六格 {tier_counts(six)}" + (" → 可写“在相同发射能量下 J 更低”" if allwin else " → 写计数并点名") + f";ρ=0.9 两格 {tier_counts(two)}")
        for r in B:
            if r["tier"] not in ("胜", "小胜"):
                L.append(f"  点名:N{r['N']} ρ={r['rho']} 节能{r['x']:.0%} {r['tier']}")
    return L


ADOPT = [("soc02", "SoC-0.2"), ("greedy", "Greedy"), ("gpred", "Greedy-P")]


def reduction(D, seeds, o, cells):
    """r = 1 − ΣJ_P-DWS/ΣJ_o(在给定的格上),区间按种子整簇重抽;缺任一格的种子不用。"""
    use = [s for s in seeds if all("pdws" in D.get((*c, s), {}) and o in D[(*c, s)] for c in cells)]
    if not use:
        return None, [None, None], 0
    a = np.array([sum(D[(*c, s)]["pdws"]["J"] for c in cells) for s in use]); b = np.array([sum(D[(*c, s)][o]["J"] for c in cells) for s in use])
    if b.sum() <= 0:
        return None, [None, None], len(use)
    ix = S6.boot_table(len(use))
    with np.errstate(divide="ignore", invalid="ignore"):
        bt = 1 - a[ix].sum(axis=1) / b[ix].sum(axis=1)
    return float(1 - a.sum() / b.sum()), [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))], len(use)


def pair_vals(D, seeds, c, m, o):
    z = [(D[(*c, s)][m]["J"], D[(*c, s)][o]["J"]) for s in seeds if m in D.get((*c, s), {}) and o in D[(*c, s)]]
    return np.array([b - a for a, b in z]), [b for a, b in z], [a for a, b in z]


def e2_tests(D, seeds, same):
    rows = []
    for m, nm in ADOPT:
        o = same.get(m + "_adopt", m + "_adopt")
        for c in CELLS:
            r = test_row("FX2", f"P-DWS 对 {nm} 采用版", c, *pair_vals(D, seeds, c, "pdws", o), len(seeds)); r["o"] = m; rows.append(r)
    return finish(rows, dict(FX2=24))


def e2_describe(D, seeds, same):
    out = dict(reduction=[], adopt_vs_default=[], dws0=[])
    sets = [("ρ≥1.0 六格", OVER), ("ρ=0.9 两格", [c for c in CELLS if c[1] < 1]), ("8 格", CELLS)] + [(f"N{c[0]} ρ={c[1]}", [c]) for c in CELLS]
    for m, nm in ADOPT:
        ad = same.get(m + "_adopt", m + "_adopt")
        for lab, cs in sets:
            (r0, c0, n0), (r1, c1, n1) = reduction(D, seeds, m, cs), reduction(D, seeds, ad, cs)
            out["reduction"].append(dict(o=nm, cells=lab, r_default=r0, ci_default=c0, r_adopt=r1, ci_adopt=c1, diff=None if None in (r0, r1) else r0 - r1, n=[n0, n1]))
        for c in CELLS:
            d, jo, jm = pair_vals(D, seeds, c, ad, m)
            st = S6.stats_units(d, jo, jm)
            out["adopt_vs_default"].append(dict(o=nm, N=c[0], rho=c[1], same=ad == m, dJ=-st["mean"], ci=[-x if x is not None else None for x in st["ci"][::-1]],
                                                R=(float(np.sum(jm) / np.sum(jo) - 1) if np.sum(jo) > 0 else None), n=st["n"]))
    for c in CELLS:
        st = S6.stats_units(*pair_vals(D, seeds, c, "pdws", "dws0"))
        out["dws0"].append(dict(N=c[0], rho=c[1], mean=st["mean"], ci=st["ci"], hl=st["hl"], R=st["R"], n=st["n"]))
    return out


def e2_verdict(rows):
    six = [r for r in rows if r["rho"] >= 1.0]
    L = [f"ρ≥1.0 六格 18 项:{tier_counts(six)};ρ=0.9 两格 6 项:{tier_counts([r for r in rows if r['rho'] < 1.0])}"]
    if all(r["tier"] == "胜" for r in six):
        L.append("18 项全判“胜” → 按 §3.6 写“给三个对照方法同等的配置数以后,P-DWS 在新种子上仍然更好,相对降幅从 a 变成 b”")
    for m, nm in ADOPT:
        t = [r for r in six if r["o"] == m]
        if all(r["tier"] == "输" for r in t):
            L.append(f"{nm} 采用版在六格全判“输” → 摘要里写明")
    L += [f"  点名:{r['id']} N{r['N']} ρ={r['rho']} {r['tier']}" for r in rows if r["tier"] not in ("胜", "小胜")]
    return L


def combine(rows):
    """§5.1:96 个检验合起来的 Holm。"""
    assert len(rows) == 96
    for r, a in zip(rows, S6.holm([r["p"] for r in rows])):
        r["p_holm_all"] = float(a); r["sig_all"] = bool(a <= S6.ALPHA) and not r["incomplete"]
    return rows


# ── E3(§4.4、§4.5)────────────────────────────────────────────────────────
E3ARMS = ["a", "b", "b2", "c", "d", "e", "f", "g"]
E3NAME = dict(a="(a) P-DWS 原样", b="(b) 重启重置", b2="(b′) 重置+关机不扣", c="(c) 关影子电量", d="(d) 关断电驱动", e="(e) backlog", f="(f) Greedy", g="(g) SoC-0.2")
E3MET = [("J", lambda v: v["J"]), ("平均断电", lambda v: v["m"]["U_mean"]), ("最大断电", lambda v: v["m"]["U_max"]), ("重启次数", lambda v: v["m"]["restarts"]),
         ("掉电次数", lambda v: v["m"]["brownouts"]), ("关机秒均值", lambda v: v["E"]["off_s_mean"]), ("关机秒最大", lambda v: v["E"]["off_s_max"]),
         ("最长断电s", lambda v: v["m"]["longestfull_s_max"]), ("重启耗能占比", lambda v: v["E"]["rst_frac"])]


def f_ratio(ja, jx, jf):
    """f = (J_a − J_x)/(J_a − J_f);先各自平均再相除,分母 ≤ 0 返回 None。各参数是逐种子的平均 J。"""
    den = float(np.mean(ja) - np.mean(jf))
    return None if den <= 0 else float((np.mean(ja) - np.mean(jx)) / den)


def f_class(f):
    return "没有复现退化" if f is None else "基本消除" if f >= 0.8 else "部分" if f >= 0.2 else "没有作用"


def e3_f(D, seeds, cells):
    use = [s for s in seeds if all(all(a in D.get((*c, s), {}) for a in E3ARMS) for c in cells)]
    M = {a: np.array([np.mean([D[(*c, s)][a]["J"] for c in cells]) for s in use]) for a in E3ARMS}
    ix = S6.boot_table(len(use))
    out = {}
    for x in ("b", "b2", "c", "d"):
        den = M["a"][ix].mean(axis=1) - M["f"][ix].mean(axis=1)
        num = M["a"][ix].mean(axis=1) - M[x][ix].mean(axis=1)
        ok = den > 0
        f = f_ratio(M["a"], M[x], M["f"])
        out[x] = dict(f=f, cls=f_class(f), n=len(use), boot_den_le0=int((~ok).sum()),
                      ci=[float(np.percentile(num[ok] / den[ok], q)) for q in (2.5, 97.5)] if f is not None and ok.any() else [None, None])
    return out


def e3_verdict(F, D=None):
    c = {x: F[x]["cls"] for x in F}
    if "没有复现退化" in c.values():
        return ["在开发种子上没有复现退化"]
    L, full = [], [x for x in c if c[x] == "基本消除"]
    if "b" in full:
        L.append("(b) 基本消除 → 原因是重启时影子电量没有对齐")
    elif "b2" in full:
        L.append("(b′) 基本消除而 (b) 没有 → 原因是关机期间影子电量仍在扣负载")
    elif "c" in full:
        L.append("(c) 基本消除而 (b)、(b′) 都没有 → 写“影子电量的其他作用”")
    if "d" in full:
        L.append("(d) 基本消除 → 原因在断电驱动的目标")
    if not full:
        L.append("只有“部分” → 写几个因素各占多少,不写“主要原因是”" if "部分" in c.values() else "都没有作用 → 原因在“权重 × 可吸收能量”这一类规则本身")
    return L + ["各臂的改动不是互相独立的,f 不能相加"]


def cmd_e3():
    D = load(["E3_diag"])
    seeds = list(range(91000, 91020))
    L = ["# E3 重启入网退化的诊断(揭盲后、开发种子、描述性)", ""]
    js = {}
    for lab, nm in (("rejoin300", "rejoin300 档"), ("m2def", "对照档(M2 默认)")):
        for cs, cn in [(CELLS, "8 格合并")] + [([c], f"N{c[0]} ρ={c[1]}") for c in CELLS]:
            L += ["", f"## {nm},{cn}", "```", "臂                    n  " + "".join(f"{k:>24s}" for k, _ in E3MET)]
            for a in E3ARMS:
                use = [s for s in seeds if all(a in D[lab].get((*c, s), {}) for c in cs)]
                row = []
                for k, g in E3MET:
                    v = [float(np.mean([g(D[lab][(*c, s)][a]) for c in cs])) for s in use]
                    ci = boot_ci(v); row.append((float(np.mean(v)) if v else None, ci))
                js[f"{lab}|{cn}|{a}"] = dict(n=len(use), **{k: r for (k, _), r in zip(E3MET, row)})
                L.append(f"{E3NAME[a]:18s} {len(use):3d}  " + "".join(f"{r[0]:9.4g}[{r[1][0]:.3g},{r[1][1]:.3g}]".rjust(24) if r[0] is not None else "—".rjust(24) for r in row))
            L.append("```")
            if lab == "rejoin300":
                F = e3_f(D[lab], seeds, cs); js[f"f|{cn}"] = F
                L += ["差距弥补比例 f:" + ";".join(f"{E3NAME[x]} " + (f"{v['f']:.3f}[{v['ci'][0]:.3f},{v['ci'][1]:.3f}] {v['cls']}" if v["f"] is not None else v["cls"]) for x, v in F.items())]
                if cn == "8 格合并":
                    L += ["", "解读(§4.5):"] + ["- " + x for x in e3_verdict(F)]
    save("report", "E3.md", "\n".join(L) + "\n"); save("report", "E3.json", js)


# ── 正式段汇总 ─────────────────────────────────────────────────────────────────
def test_table(rows):
    L = ["```", "格          比较                              单元 剔除 胜/平/负    mean(d)   HL        95%区间              r_rb    p          p_Holm     判读"]
    for r in rows:
        ci = f"[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]" if r["ci"][0] is not None else "[—]"
        L.append(f"N{r['N']:<2d} ρ={r['rho']:<4g} {r['id']:32s} {r['n']:3d} {r['excluded']:3d} {'/'.join(map(str, r['wtl'])):10s} {r['mean']:+.5f} {r['hl']:+.5f} {ci:20s} {r['rrb']:+.3f} {r['p']:.3e} {r['p_holm']:.3e} {r['tier']}"
                 + (f"  节能 {r['save']:.1%}[{r['save_ci'][0]:.1%},{r['save_ci'][1]:.1%}] ΔJ {r['dJ']:+.4f}" if r.get("save") is not None else ""))
    return L + ["```"]


def curve_table(cv):
    L = ["```", "格         方法       γ         n   J[95%]                    E/E_av[95%]              不计切换  平均断电 最大断电 送达/发射   J+γē"]
    for q in cv:
        L.append(f"N{q['N']:<2d} ρ={q['rho']:<4g} {E1NAME[q['m']]:10s} {q['gamma']:<9g} {q['n']:3d} {q['J']:.4f}[{q['J_ci'][0]:.4f},{q['J_ci'][1]:.4f}]  {q['e']:.4f}[{q['e_ci'][0]:.4f},{q['e_ci'][1]:.4f}]  {q['e_nosw']:.4f}  {q['U_mean']:.4f}  {q['U_max']:.4f}  {q['eff']:.3e}  "
                 + (f"{q['J_plus']:.4f}" if "J_plus" in q else "—"))
    return L + ["```"]


def cmd_e1():
    D = load(["E1_formal_A", "E1_formal_lin"])
    gm = {m: [a[2]["gamma"] for a in json.load(open(specs_dir("E1_formal_A")))["arms"] if a[1] == m] for m in E1M}
    seeds = list(range(82000, 82040))
    rows = e1_tests(D["A"], seeds)
    cv, cl = e1_curves(D["A"], seeds, gm), e1_curves(D["lin"], seeds[:20], gm)
    L = ["# E1 断电与发射能耗(预注册补充,揭盲后设计,使用新种子)", "", "## 判定(§2.8)"] + ["- " + x for x in e1_verdict(rows)]
    for fam in ("FX1a", "FX1b"):
        L += ["", f"## {fam}"] + test_table([r for r in rows if r["family"] == fam])
    L += ["", "## 曲线,曲线A"] + curve_table(cv) + ["", "## 曲线,线性(只描述,种子 82000–82019)"] + curve_table(cl)
    save("report", "E1.md", "\n".join(L) + "\n"); save("report", "E1.json", dict(tests=rows, curves_A=cv, curves_lin=cl))


def cmd_e2():
    same = json.load(open(specs_dir("E2_formal")))["adopt_same"]
    D = load(["E2_formal"])["A"]
    seeds = list(range(82040, 82080))
    rows, ds = e2_tests(D, seeds, same), e2_describe(D, seeds, same)
    pc = lambda x: "—" if x is None else f"{x:+.2%}"
    L = ["# E2 对照方法同等预算调参(预注册补充,揭盲后设计,使用新种子)", "", f"采用版等于缺省版:{same or '无'}", "", "## 判定(§3.6)"] + ["- " + x for x in e2_verdict(rows)]
    L += ["", "## FX2"] + test_table(rows) + ["", "## P-DWS 的相对降幅 r = 1 − ΣJ_P-DWS/ΣJ_o(只描述)", "```", "对照      范围          对缺省版              对采用版              两者之差"]
    L += [f"{x['o']:9s} {x['cells']:12s} {pc(x['r_default'])}[{pc(x['ci_default'][0])},{pc(x['ci_default'][1])}]  {pc(x['r_adopt'])}[{pc(x['ci_adopt'][0])},{pc(x['ci_adopt'][1])}]  {pc(x['diff'])}" for x in ds["reduction"]]
    L += ["```", "", "## 采用版对缺省版(只描述;ΔJ = 采用 − 缺省)", "```"]
    L += [f"{x['o']:9s} N{x['N']:<2d} ρ={x['rho']:<4g} " + ("同缺省" if x["same"] else f"ΔJ {x['dJ']:+.5f}[{x['ci'][0]:+.5f},{x['ci'][1]:+.5f}] R {pc(x['R'])}") for x in ds["adopt_vs_default"]]
    L += ["```", "", "## P-DWS 对 dws0(只描述)", "```"] + [f"N{x['N']:<2d} ρ={x['rho']:<4g} d {x['mean']:+.5f}[{x['ci'][0]:+.5f},{x['ci'][1]:+.5f}] HL {x['hl']:+.5f} R {pc(x['R'])}" for x in ds["dws0"]] + ["```"]
    save("report", "E2.md", "\n".join(L) + "\n"); save("report", "E2.json", dict(tests=rows, describe=ds))


def cmd_combine():
    rows = [r for f in ("E1", "E2") for r in json.load(open(os.path.join(HERE, "report", f + ".json")))["tests"]]
    combine(rows)
    L = ["# 96 个检验合起来的 Holm(§5.1)", "```"] + [f"{r['family']:5s} N{r['N']:<2d} ρ={r['rho']:<4g} {r['id']:32s} p {r['p']:.3e} 族内 {r['p_holm']:.3e} 合并 {r['p_holm_all']:.3e} {'显著' if r['sig_all'] else '不显著'}" for r in rows] + ["```"]
    save("report", "合并Holm.md", "\n".join(L) + "\n"); save("report", "合并Holm.json", rows)


# ── 合成数据自检(已知答案)───────────────────────────────────────────────────
def selftest():
    ok = [0, 0]
    def chk(name, c):
        ok[not c] += 1; print(("过  " if c else "不过 ") + name, flush=True)
    near = lambda a, b, e=1e-12: abs(a - b) <= e
    # 1. 检验
    v = np.arange(1, 11) / 1000
    chk("Wilcoxon 双侧:10 个全正且互不相同 → p = 2/2^10", near(S6.wilcoxon_p(v)[0], 2 / 2 ** 10))
    chk("Wilcoxon 单侧 greater:同上 → 1/2^10;全负 → 1", near(S6.wilcoxon_p(v, "greater")[0], 1 / 2 ** 10) and near(S6.wilcoxon_p(-v, "greater")[0], 1.0))
    chk("Wilcoxon 手算:d=[1,2,3,-4],W⁻=4,双侧 p = 2·7/16 = 0.875", near(S6.wilcoxon_p([1, 2, 3, -4])[0], 0.875))
    chk("全部为 0 → p=1、标全平", S6.wilcoxon_p(np.zeros(8)) == (1.0, True))
    k1 = next(k for k in range(1, 99) if 1 / 2 ** k <= 0.05 / 40)
    chk("最少同号单元数与 §5.1 一致:FX1a 10(单侧)、FX1b 11、FX2 10、合计 12", (k1, S6.min_detectable(32, 40), S6.min_detectable(24, 40), S6.min_detectable(96, 40)) == (10, 11, 10, 12))
    # 2. Holm
    chk("Holm 手算:[0.01,0.04,0.03,0.005] → [0.03,0.06,0.06,0.02]", np.allclose(S6.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]))
    # 3. 等能耗插值
    chk("插值:(100,0.1)(80,0.3)(60,0.5) 在 90 → 0.2;乱序同值", near(interp_J([80, 100, 60], [0.3, 0.1, 0.5], 90), 0.2))
    chk("插值:E 相同先平均 (100,0.1)(80,0.2)(80,0.4) 在 80 → 0.3、在 90 → 0.2", near(interp_J([100, 80, 80], [0.1, 0.2, 0.4], 80), 0.3) and near(interp_J([100, 80, 80], [0.1, 0.2, 0.4], 90), 0.2))
    chk("插值:端点可用,范围外不外推", near(interp_J([100, 80], [0.1, 0.3], 80), 0.3) and interp_J([100, 80], [0.1, 0.3], 79.9) is None and interp_J([100, 80], [0.1, 0.3], 100.1) is None)
    # 4. 五档
    chk("五档(含方向不一致)", [S6.tier(*x) for x in ((True, .02, .02), (True, .005, .005), (False, .02, .02), (True, -.005, -.005), (True, -.02, -.02), (True, .02, -.001))]
        == ["胜", "小胜", "测不出差别", "小输", "输", "方向不一致"])
    # 5. E1 全流程:P-DWS-E 每省 10% 能量 J 加 0.004;两个对照的植入差见下
    seeds = list(range(40))
    rng = np.random.default_rng(1)
    pt = lambda J, E: dict(J=J, E=dict(E=E, E_av=1e6, E_nosw=E, ebar=E / 1e6), m=dict(U_mean=J, U_max=J, e_deliv=1.0))
    frac = [0, .05, .10, .15, .20, .30]
    def synth(slope, diff):
        """slope(c):省 100% 能量的 J 代价;diff(c, o):对照比 P-DWS-E 高多少(每个种子再加 ±1e-4 的小扰动,保证互不相同)。"""
        D = {}
        for c in CELLS:
            for s in seeds:
                b, e0 = 0.1 + rng.uniform(0, .05), 1e6 * (1 - rng.uniform(0, .02))
                D[(*c, s)] = {f"{m}|g{i}": pt(b + slope(c) * f + (diff(c, m) + 1e-4 * (s - 19.5) / 20 if m != "pdws_e" else 0) + 1e-6 * s * f, e0 * (1 - f))
                              for m in E1M for i, f in enumerate(frac)}
        return D
    dv = {9: {.9: .02, 1.0: .005, 1.1: 0.0, 1.2: -.005}, 16: {.9: -.02, 1.0: .02, 1.1: .02, 1.2: .02}}
    D = synth(lambda c: .04 if c[1] < 1.2 else .5, lambda c, m: dv[c[0]][c[1]] if m == "dws0_e" else .03)
    R = e1_tests(D, seeds)
    T = {(r["N"], r["rho"], r["id"]): r for r in R}
    g = lambda N, r, i: T[N, r, f"γ{i} 非劣"]
    chk("FX1a:代价 0.04×节能(ρ<1.2)→ 5% 到 20% 节能成立;节能 30% 时 ΔJ=0.012>0.01 → 不成立", all(g(N, r, i)["tier"] == "节能成立" for N in (9, 16) for r in (.9, 1.0, 1.1) for i in range(1, 5))
        and all(g(N, r, 5)["tier"] == "非劣不成立" for N in (9, 16) for r in (.9, 1.0, 1.1)))
    chk("FX1a:p = 1/2^40,Holm = p×40(同 p 取大)", near(g(9, 1.0, 2)["p"], 2.0 ** -40, 1e-20) and near(min(r["p_holm"] for r in R if r["family"] == "FX1a"), 40 * 2.0 ** -40, 1e-18))
    chk("FX1a:代价 0.5×节能(ρ=1.2)→ 一个都不成立", all(g(N, 1.2, i)["tier"] == "非劣不成立" for N in (9, 16) for i in range(1, 6)))
    chk("FX1a:节能值 = 植入的 10%", near(g(9, .9, 2)["save"], .10))
    b = lambda N, r, o, x: T[N, r, f"P-DWS-E 对 {E1NAME[o]} 节能{x:.0%}"]
    want = {(9, .9): "胜", (9, 1.0): "小胜", (9, 1.1): "测不出差别", (9, 1.2): "小输", (16, .9): "输", (16, 1.0): "胜"}
    chk("FX1b:植入差 +0.02/+0.005/0/−0.005/−0.02 → 胜/小胜/测不出差别/小输/输", all(b(*c, "dws0_e", x)["tier"] == t for c, t in want.items() for x in XS))
    chk("FX1b:等能耗差 = 植入差", near(b(16, 1.0, "dws0_e", .1)["mean"], .02, 1e-9) and near(b(16, 1.0, "greedy_e", .2)["mean"], .03, 1e-9))
    V = e1_verdict(R)
    chk("§2.8 判定:节能成立 6/8 格;Greedy-E 六格全胜可写“更低”,backlog-E 点名", any("6/8" in x for x in V) and any("Greedy-E" in x and "可写" in x for x in V) and any("backlog-E" in x and "点名" in x for x in V))
    cv = e1_curves(D, seeds, {m: list(range(6)) for m in E1M})
    chk("曲线:8 格×3 方法×6 点;J+γē 手算一致", len(cv) == 144 and near(cv[1]["J_plus"], cv[1]["J"] + 1 * np.mean([D[9, .9, s]["pdws_e|g1"]["E"]["ebar"] for s in seeds])))
    for s in range(4):
        del D[9, .9, s]["dws0_e|g3"]
    r = {(x["N"], x["rho"], x["id"]): x for x in e1_tests(D, seeds)}
    k = (9, .9, "P-DWS-E 对 backlog-E 节能10%")
    a4 = r[k]["excluded"] == 4 and not r[k]["incomplete"] and r[9, .9, "γ3 非劣"]["excluded"] == 0
    for s in seeds:                                                  # N16 ρ=0.9:Greedy-E 只能省到 15%,20% 点落在范围外
        for i in (4, 5):
            D[16, .9, s][f"greedy_e|g{i}"] = D[16, .9, s]["greedy_e|g3"]
    del D[9, .9, 4]["dws0_e|g5"]
    r = {(x["N"], x["rho"], x["id"]): x for x in e1_tests(D, seeds)}
    chk("缺一个 γ 点:该种子整条曲线不用于 FX1b;剔除 4/40 照常,5/40 记未完成、p=1", a4 and r[k]["excluded"] == 5 and r[k]["tier"] == "未完成" and r[k]["p"] == 1.0)
    chk("E* 落在对照范围外 → 全部剔除、未完成;10% 点不受影响", r[16, .9, "P-DWS-E 对 Greedy-E 节能20%"]["tier"] == "未完成" and r[16, .9, "P-DWS-E 对 Greedy-E 节能10%"]["tier"] == "胜")
    # 6. E2
    D2 = {}
    eff = {("soc02_adopt", .9): .02, ("greedy", .9): .005, ("gpred_adopt", .9): -.02}
    for c in CELLS:
        for s in seeds:
            b0 = .1
            J = dict(pdws=b0, dws0=b0 + .01, soc02=b0 + .1, greedy=b0 + eff.get(("greedy", c[1]), .02) + 1e-5 * s, gpred=b0 + .1)
            for m in ("soc02_adopt", "gpred_adopt"):
                J[m] = b0 + eff.get((m, c[1]), .02) + 1e-5 * s
            D2[(*c, s)] = {m: dict(J=j) for m, j in J.items()}
    same = {"greedy_adopt": "greedy"}
    R2 = e2_tests(D2, seeds, same); ds = e2_describe(D2, seeds, same)
    t = {(r["o"], r["N"], r["rho"]): r["tier"] for r in R2}
    chk("FX2:24 个检验,采用版=缺省版时照样检验;植入差对应 胜/小胜/输", len(R2) == 24 and t["soc02", 9, .9] == "胜" and t["greedy", 9, .9] == "小胜" and t["gpred", 16, .9] == "输" and all(v == "胜" for k_, v in t.items() if k_[2] >= 1))
    chk("§3.6 判定:18 项全胜的写法触发", any("18 项全判" in x for x in e2_verdict(R2)))
    x = [q for q in ds["reduction"] if q["o"] == "SoC-0.2" and q["cells"] == "ρ≥1.0 六格"][0]
    chk("相对降幅:P=0.1,缺省 0.2 → 50%;采用 0.12+… → 1−0.1/0.120195;差 = 两者之差", near(x["r_default"], .5) and near(x["r_adopt"], 1 - .1 / (.12 + 1e-5 * 19.5)) and near(x["diff"], x["r_default"] - x["r_adopt"]))
    al = combine(R + R2)
    chk("96 个检验合起来的 Holm:最小 p×96", len(al) == 96 and near(min(r["p_holm_all"] for r in al), 96 * min(r["p"] for r in al), 1e-18))
    # 7. 定标、γ 网格
    chk("换算系数:中位数只算 >0;c=S_m/S_P,4 位有效数字", near(median_first([np.array([[0., 1.], [np.nan, 3.]]), np.array([[5., -1.]])]), 3.0)
        and scale_coef({("pdws_e", 9): 3., ("pdws_e", 16): 2., ("dws0_e", 9): 1., ("dws0_e", 16): 1., ("greedy_e", 9): 2., ("greedy_e", 16): 1.})
        == {"pdws_e": {"9": 1, "16": 1}, "dws0_e": {"9": .3333, "16": .5}, "greedy_e": {"9": .6667, "16": .5}})
    G = [1, 3, 10, 30, 100, 300, 1000]
    q = gamma_grid({g_: [.1 * i / 2, .1 * i] for i, g_ in enumerate(G)})        # 最大格 s = 0.1·i → 5% 在 log 中点 √3;最小格 s = 0.05·i → 25% 在 γ=300
    chk(f"γ 网格:γ1=√3=1.73、γ5=300、中间对数等分 {q.get('grid')}", q["grid"] == [1.73] + [sig_round(3 ** .5 * (300 / 3 ** .5) ** (i / 4), 3) for i in (1, 2, 3)] + [300.0] and not q["endpoint"])
    lo = {g_: [.1 + .05 * i, .3 + .01 * i] for i, g_ in enumerate(G)}
    chk("γ 外推:γ=1 已超 5% → 补 0.1;再补 0.01;仍不够取端点", gamma_grid(lo) == dict(need=[.1]) and gamma_grid({**lo, .1: [.08, .2]}) == dict(need=[.01])
        and gamma_grid({**lo, .1: [.08, .2], .01: [.07, .09]})["grid"][0] == .01)
    hi = {g_: [.0 + .01 * i, .02 * i] for i, g_ in enumerate(G)}
    chk("γ 外推:γ=1000 仍不到 25% → 补 10000、100000;仍不够取端点并记录", gamma_grid(hi) == dict(need=[10000.]) and gamma_grid({**hi, 1e4: [.1, .2]}) == dict(need=[1e5])
        and gamma_grid({**hi, 1e4: [.1, .2], 1e5: [.2, .3]})["endpoint"] == ["γ5 取扫描端点 100000"])
    # 8. 选参与采用
    dfl = dict(form="pow", h0=1.0, p=1, norm="abs")
    arms = {"G02": dfl, "G10": dict(dfl, h0=10.0), "G07": dict(dfl, h0=3.0, p=2), "G34": dict(dfl, norm="load"), "G31": dict(form="exp", tau_u=300.0, norm="abs"), "G25": dict(form="lin", p=1, norm="abs")}
    chk("格数距离:h0 1→10 = (1,2);h0 1→3 且 p 1→2 = (2,2);归一 = (1,1);exp τ = (2,2);lin p=1 = (1,1)", [distance(arms[i], dfl) for i in ("G10", "G07", "G34", "G31", "G25")] == [(1, 2), (2, 2), (1, 1), (2, 2), (1, 1)])
    s1 = select({"G02": 1.0, "G10": .9, "G07": .8995, "G34": .9004}, arms, "G02")
    chk("选参平局:相差 ≤0.1 个百分点 → 改动少者先,再比格数 → G34;差 0.2 个百分点不算平局", s1[0] == "G34" and s1[2] == ["G07", "G10", "G34"] and select({"G02": 1.0, "G07": .8995, "G34": .9015}, arms, "G02")[0] == "G07")
    chk("选参平局:个数、格数都相同 → 编号小(G25 对 G34)", select({"G02": 1.0, "G34": .9, "G25": .9}, arms, "G02")[0] == "G25")
    chk("缺省在平局内 → 选缺省", select({"G02": .9005, "G10": .9}, arms, "G02")[0] == "G02")
    mk = lambda a, b_: {"lin": {(*c, 0): {"m": dict(J=.1), "m_sel": dict(J=a)} for c in CELLS}, "A": {(*c, 0): {"m": dict(J=.1), "m_sel": dict(J=b_)} for c in CELLS}}
    chk("采用:两种整流较差的 R ≤ 0 才采用", adopt_rule(mk(.09, .1), "m")[1] and not adopt_rule(mk(.09, .101), "m")[1])
    # 9. E3
    J3 = dict(a=.5, b=.34, b2=.3, c=.42, d=.49, e=.5, f=.3, g=.35)
    D3 = {(*c, s): {a: dict(J=j + .001 * s) for a, j in J3.items()} for c in CELLS for s in range(20)}
    F = e3_f(D3, list(range(20)), CELLS)
    chk("E3:f_b=0.8 基本消除、f_b′=1、f_c=0.4 部分、f_d=0.05 没有作用", [round(F[x]["f"], 9) for x in ("b", "b2", "c", "d")] == [.8, 1., .4, .05] and [F[x]["cls"] for x in ("b2", "c", "d")] == ["基本消除", "部分", "没有作用"])
    chk("E3:分母 ≤ 0 不算 f", f_class(f_ratio([.3], [.2], [.3])) == "没有复现退化" and e3_verdict({x: dict(cls=f_class(None)) for x in "bcd"}) == ["在开发种子上没有复现退化"])
    print(f"自检:过 {ok[0]},不过 {ok[1]}")
    return ok[1] == 0


if __name__ == "__main__":
    C = dict(calib=cmd_calib, grid=cmd_grid, select=cmd_select, adopt=cmd_adopt, e1=cmd_e1, e2=cmd_e2, e3=cmd_e3, combine=cmd_combine)
    if len(sys.argv) != 2 or sys.argv[1] not in [*C, "selftest"]:
        raise SystemExit(__doc__)
    if sys.argv[1] == "selftest":
        sys.exit(0 if selftest() else 1)
    sys.exit(C[sys.argv[1]]() or 0)
