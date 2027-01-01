import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = lambda *a: os.path.join(ROOT, *a)
EN = os.environ.get("FIG_LANG", "zh") == "en"
OUTDIR = os.environ.get("FIG_OUT") or (os.path.join(ROOT, "figures", "output") if EN else HERE)
os.makedirs(OUTDIR, exist_ok=True)
O = lambda f: os.path.join(OUTDIR, f)
T = lambda zh, en: en if EN else zh

OPP = ["greedy", "greedy_pred", "soc_rule0", "soc_rule02", "haste_fn1", "xu_all",
       "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs"]
FAST9 = ["greedy", "soc_rule0", "soc_rule02", "xu_all", "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs"]
NAME = {"lyap0": "DWS", "greedy": "Greedy", "greedy_pred": "Greedy-P", "soc_rule0": "SoC-0", "soc_rule02": "SoC-0.2",
        "haste_fn1": "HASTE", "xu_all": "TUSA", "sawada_rr": "Sawada-RR", "sawada_mm": "Sawada-MM",
        "sawada_mmw": "Sawada-MMW", "fluid": "Fluid", "fluid_rs": "Fluid-RS"}
CELLS = [(9, 0.9), (9, 1.0), (9, 1.1), (9, 1.2), (16, 0.9), (16, 1.0), (16, 1.1), (16, 1.2)]
SEEDS = [80000 + s for s in range(40)]
ZERO, ALPHA, MIN_EFF = 1e-12, 0.05, 0.01
ck = lambda N, r: f"N{N}_rho{r}"

out_lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out_lines.append(s)

def rd(path):
    return [json.loads(l) for l in open(path) if l.strip()]

main = {}
for r in rd(P("v4_main_cheap.jsonl")):
    assert not r["err"]
    main[(r["N"], r["seed"], r["rho_net"])] = r["J"]
assert len(main) == 320
meanJ = {(N, rho): {m: float(np.mean([main[(N, s, rho)][m] for s in SEEDS])) for m in ["lyap0"] + OPP} for N, rho in CELLS}

def hl(d):
    i, j = np.triu_indices(len(d)); return float(np.median((d[i] + d[j]) / 2.0))

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r_, i in enumerate(o):
        run = max(run, min(1.0, (m - r_) * p[i])); adj[i] = run
    return adj

tests = []
for N, rho in CELLS:
    for o in OPP:
        d = np.array([main[(N, s, rho)][o] - main[(N, s, rho)]["lyap0"] for s in SEEDS]); d[np.abs(d) <= ZERO] = 0
        p = float(wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto").pvalue) if (d != 0).any() else 1.0
        tests.append(dict(cell=(N, rho), opp=o, p=p, mean=float(d.mean()), hl=hl(d)))
for t, pa in zip(tests, holm([t["p"] for t in tests])):
    t["p_holm"] = float(pa)
    if pa >= ALPHA: v = "测不出差别"
    elif np.sign(t["hl"]) != np.sign(t["mean"]) or t["hl"] == 0: v = "方向不一致"
    elif t["hl"] > 0: v = "胜" if t["mean"] >= MIN_EFF else "小胜"
    else: v = "输" if t["mean"] <= -MIN_EFF else "小输"
    t["v"] = v
V = {(t["cell"], t["opp"]): t for t in tests}
cnt = defaultdict(int)
for t in tests: cnt[t["v"]] += 1
assert (cnt["胜"], cnt["小胜"], cnt["测不出差别"], cnt["小输"], cnt["输"]) == (83, 4, 1, 0, 0), dict(cnt)
hi = [t for t in tests if t["cell"][1] >= 1.0]
assert sum(t["v"] == "胜" for t in hi) == 66 == len(hi)
say("88族:", dict(cnt), "ρ≥1.0 胜", sum(t["v"] == "胜" for t in hi), "/", len(hi))
for t in tests:
    if t["v"] != "胜":
        say("非胜", ck(*t["cell"]), t["opp"], t["v"], f"mean {t['mean']:+.4f} p_holm {t['p_holm']:.3g}")
for N, rho in CELLS:
    mj = meanJ[(N, rho)]
    best = min(OPP, key=lambda o: mj[o])
    assert mj["lyap0"] < mj[best]
    say(f"最强 {ck(N, rho)} {best} {mj[best]:.4f} DWS {mj['lyap0']:.4f} 差 {mj[best]-mj['lyap0']:+.4f} 相对 {100*(mj[best]-mj['lyap0'])/mj[best]:.1f}%")

MARK = {"胜": "", "小胜": r"$^{\dagger}$", "测不出差别": r"$^{\circ}$"}
L = [r"\begin{tabular}{l" + "c" * 8 + "}", r"\toprule",
     r" & \multicolumn{4}{c}{$N=9$, $K=20$} & \multicolumn{4}{c}{$N=16$, $K=40$}\\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
     T(r"方法", r"Method") + r" $\backslash$ $\rho_{\mathrm{net}}$ & 0.9 & 1.0 & 1.1 & 1.2 & 0.9 & 1.0 & 1.1 & 1.2\\", r"\midrule"]
for m in ["lyap0"] + OPP:
    row = [NAME[m] + (T("（本文）", " (ours)") if m == "lyap0" else "")]
    for N, rho in CELLS:
        x = f"{meanJ[(N, rho)][m]:.4f}"
        if m == "lyap0":
            row.append(r"\textbf{" + x + "}")
        else:
            row.append(x + MARK[V[((N, rho), m)]["v"]])
    L.append(" & ".join(row) + r"\\")
    if m == "lyap0": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(O("tab_main.tex"), "w").write("\n".join(L) + "\n")

if not EN:
    _SC = os.path.join(HERE, "_font/NotoSansCJKsc-Regular.otf")
    if not os.path.exists(_SC):
        from fontTools.ttLib import TTCollection
        os.makedirs(os.path.dirname(_SC), exist_ok=True)
        TTCollection("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").fonts[2].save(_SC)
    font_manager.fontManager.addfont(_SC)
    assert "Noto Sans CJK SC" in {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": (["Liberation Sans", "DejaVu Sans"] if EN else ["Noto Sans CJK SC", "DejaVu Sans"]), "font.size": 8, "mathtext.fontset": "dejavusans",
                     "axes.unicode_minus": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
PAL = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#CC79A7", "#D55E00", "#7f7f7f"]
LS = ["-", "--", ":", "-.", "-", "--", ":"]
SHOW = ["greedy", "greedy_pred", "soc_rule02", "fluid_rs", "xu_all", "haste_fn1", "sawada_mm"]
MK = ["o", "s", "^", "v", "D", "P", "X"]
rhos = [0.9, 1.0, 1.1, 1.2]
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.75), sharey=True)
for ax, N in zip(axs, (9, 16)):
    for i, m in enumerate(SHOW):
        ax.plot(rhos, [meanJ[(N, r)][m] for r in rhos], color=PAL[i], ls=LS[i], marker=MK[i], ms=3.4, lw=1.1, label=NAME[m])
    ax.plot(rhos, [meanJ[(N, r)]["lyap0"] for r in rhos], color="#1a1a19", marker="*", ms=6, lw=1.8, label=T("DWS(本文)", "DWS (ours)"), zorder=5)
    ax.set_title(f"$N={N}$, $K={20 if N == 9 else 40}$", fontsize=8, pad=3)
    ax.set_xticks(rhos)
    if not EN: ax.set_xlabel(r"净供需比 $\rho_{\mathrm{net}}$")
    ax.grid(axis="y", lw=0.4, color="#d9d9d9"); ax.set_ylim(0, 0.43)
if EN: fig.supxlabel(r"Net demand-to-supply ratio $\rho_{\mathrm{net}}$", fontsize=8, y=0.02)
axs[0].set_ylabel(T("平均综合缺电指标", "Average composite outage metric"))
h, l = axs[0].get_legend_handles_labels()
h = [h[-1]] + h[:-1]; l = [l[-1]] + l[:-1]
fig.legend(h, l, loc="upper center", ncol=4, fontsize=T(7.5, 7), frameon=False, bbox_to_anchor=(0.53, 1.0),
           handlelength=2.2, columnspacing=T(0.8, 0.6), handletextpad=0.4)
fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=0.6)
fig.savefig(O("fig_meanJ.pdf")); plt.close(fig)

lp = {(r["rho_net"], r["seed"]): r for r in rd(P("supp3_1019", "lp.jsonl"))}
assert len(lp) == 20
strong = {1.0: "greedy_pred", 1.2: "fluid_rs"}
L = [r"\begin{tabular}{cccccc}", r"\toprule",
     r"$\rho_{\mathrm{net}}$ & " + T(r"实例 & 下界 & DWS & Greedy & 该设定最强对照", r"Instance & Lower bound & DWS & Greedy & Strongest baseline in this setting") + r"\\", r"\midrule"]
gaps = defaultdict(list)
for rho in (1.0, 1.2):
    ranks = sorted(range(10), key=lambda i: -main[(9, 80000 + i, rho)]["lyap0"])
    for i in range(10):
        s = 80000 + i; r = lp[(rho, s)]; J = main[(9, s, rho)]
        so = NAME[strong[rho]]
        if r["status"] == 0:
            lb = r["lp_obj"]; lbs = f"{lb:.4f}"
            for m in ("lyap0", "greedy", strong[rho]):
                assert J[m] >= lb - 1e-9
                gaps[(rho, m)].append(J[m] - lb)
        else:
            lbs = T("未解出", "Unsolved") + "$^{*}$"
            say(f"LP 撞时限 ρ{rho} {s} lyap0 J {J['lyap0']:.4f} 排名 {ranks.index(i)+1} lp_secs {r['lp_secs']:.0f}")
        first = (r"\multirow{10}{*}{" + f"{rho:.1f}" + "}") if i == 0 else ""
        L.append(f"{first} & {i + 1} & {lbs} & {J['lyap0']:.4f} & {J['greedy']:.4f} & {so} {J[strong[rho]]:.4f}" + r"\\")
    if rho == 1.0: L.append(r"\midrule")
for rho in (1.0, 1.2):
    for m in ("lyap0", "greedy", strong[rho]):
        g = np.array(gaps[(rho, m)])
        say(f"LP ρ{rho} {m}: 解出 {len(g)} J−LP 均值 {g.mean():.4f} 中位 {np.median(g):.4f} 范围 {g.min():.4f}~{g.max():.4f}")
mg = {m: np.mean(gaps[(1.2, m)]) for m in ("lyap0", "greedy", "fluid_rs")}
say(f"LP ρ1.2 缩小 greedy 距离 {100*(1-mg['lyap0']/mg['greedy']):.0f}% fluid_rs {100*(1-mg['lyap0']/mg['fluid_rs']):.0f}%")
L.append(r"\midrule")
L.append(r"\multicolumn{3}{l}{$\rho_{\mathrm{net}}=1.2$ " + T("离下界均值", "average gap to lower bound") + "} & " +
         f"{mg['lyap0']:.4f} & {mg['greedy']:.4f} & Fluid-RS {mg['fluid_rs']:.4f}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(O("tab_lp.tex"), "w").write("\n".join(L) + "\n")
LPA = dict(lp)
for r in rd(P("supp5_lp_1025", "lp2.jsonl")):
    LPA[(r["rho_net"], r["seed"])] = r
    assert abs(r["res"]["lyap0"]["J"] - main[(9, r["seed"], r["rho_net"])]["lyap0"]) < 1e-12
assert len(LPA) == 40
STR4 = {0.9: "greedy", 1.0: "greedy_pred", 1.1: "fluid_rs", 1.2: "fluid_rs"}
for rho in (0.9, 1.0, 1.1, 1.2):
    rs = [LPA[(rho, 80000 + i)] for i in range(10)]; sol = [r for r in rs if r["status"] == 0]
    zero = [r for r in sol if r["lp_obj"] <= 1e-6]
    dd = {m: np.array([main[(9, r["seed"], rho)][m] - r["lp_obj"] for r in sol]) for m in ("lyap0", "greedy", STR4[rho])}
    say(f"LP图 ρ{rho} 解出 {len(sol)}/10 下界0 {len(zero)} 其中 DWS=0 {sum(main[(9, r['seed'], rho)]['lyap0'] <= 1e-12 for r in zero)} Greedy=0 {sum(main[(9, r['seed'], rho)]['greedy'] <= 1e-12 for r in zero)} "
        f"| 距离均值 DWS {dd['lyap0'].mean():.4f} Greedy {dd['greedy'].mean():.4f} {STR4[rho]} {dd[STR4[rho]].mean():.4f} "
        f"| 缩短 {100*(1-dd['lyap0'].mean()/dd['greedy'].mean()):.1f}% / {100*(1-dd['lyap0'].mean()/dd[STR4[rho]].mean()):.1f}% | 求解中位 {np.median([r['lp_secs'] for r in rs]):.0f} s")
    for r in sol:
        if r["lp_obj"] > 1e-6 and rho <= 1.0:
            J = main[(9, r["seed"], rho)]; say(f"LP图 ρ{rho} 下界为正 实例{r['seed']-79999} LB {r['lp_obj']:.4f} DWS {J['lyap0']:.4f} Greedy {J['greedy']:.4f} {STR4[rho]} {J[STR4[rho]]:.4f}")
TL = [r"\begin{tabular}{cccccc}", r"\toprule", r"$\rho_{\mathrm{net}}$ & " + T(r"实例 & 下界 & DWS & Greedy & 该设定最强对照", r"Instance & Lower bound & DWS & Greedy & Strongest baseline in this setting") + r"\\", r"\midrule"]
for rho in (0.9, 1.0, 1.1, 1.2):
    rows = []; triv = 0
    for i in range(10):
        r = LPA[(rho, 80000 + i)]; J = main[(9, 80000 + i, rho)]; m = STR4[rho]
        lbz = r["status"] == 0 and r["lp_obj"] <= 1e-6
        allz = lbz and max(J["lyap0"], J["greedy"], J[m]) <= 1e-12
        if rho <= 1.0 and allz: triv += 1; continue
        lbs = f"{r['lp_obj']:.4f}" if r["status"] == 0 else T("未解出", "Unsolved")
        so = T("同 Greedy", "Same as Greedy") if m == "greedy" else f"{NAME[m]} {J[m]:.4f}"
        rows.append(f" & {i + 1} & {lbs} & {J['lyap0']:.4f} & {J['greedy']:.4f} & {so}" + r"\\")
    if triv: rows.append(r" & \multicolumn{5}{l}{" + T("其余 " + str(triv) + " 例下界与三种方法均为 0", "Remaining " + str(triv) + " instances: lower bound and all three methods are 0") + r"}\\")
    rows[0] = r"\multirow{" + str(len(rows)) + "}{*}{" + f"{rho:.1f}" + "}" + rows[0]
    TL += rows
    if rho >= 1.1:
        sol = [i for i in range(10) if LPA[(rho, 80000 + i)]["status"] == 0]
        dm = {mm: np.mean([main[(9, 80000 + i, rho)][mm] - LPA[(rho, 80000 + i)]["lp_obj"] for i in sol]) for mm in ("lyap0", "greedy", STR4[rho])}
        TL.append(r" & \multicolumn{2}{l}{" + T("离下界均值", "Average gap to lower bound") + "} & " + f"{dm['lyap0']:.4f} & {dm['greedy']:.4f} & {NAME[STR4[rho]]} {dm[STR4[rho]]:.4f}" + r"\\")
    TL.append(r"\midrule" if rho < 1.2 else r"\bottomrule")
TL.append(r"\end{tabular}")
open(O("tab_lp.tex"), "w").write("\n".join(TL) + "\n")
fig, axl = plt.subplots(2, 2, figsize=(3.5, 3.3)); axl = axl.ravel()
SER = [(T("下界", "Lower bound"), None, "#1a1a1a", "-", 1.6), ("DWS", "lyap0", "#0072B2", "-", 1.3), ("Greedy", "greedy", "#7f7f7f", (0, (2, 1)), 1.1), (T("该设定最强对照", "Strongest baseline in this setting"), "S", "#E69F00", (0, (1, 0.8)), 1.3)]
for ax, rho in zip(axl, (0.9, 1.0, 1.1, 1.2)):
    x = np.arange(1, 11)
    for lab, m, col, ls, lw in SER:
        if m == "S" and STR4[rho] == "greedy": continue
        for i in range(10):
            r = LPA[(rho, 80000 + i)]
            if m is None:
                if r["status"] != 0: continue
                y = r["lp_obj"]
            else:
                y = main[(9, 80000 + i, rho)][STR4[rho] if m == "S" else m]
            ax.plot([x[i] - 0.34, x[i] + 0.34], [y, y], color=col, ls=ls, lw=lw, solid_capstyle="butt", label=lab if i == 0 else None, zorder=4 if m == "lyap0" else 3)
    un = [i + 1 for i in range(10) if LPA[(rho, 80000 + i)]["status"] != 0]
    ax.set_xticks(x); ax.set_xticklabels([("×" if i in un else str(i)) for i in range(1, 11)], fontsize=5.5)
    for xx in x[:-1] + 0.5: ax.axvline(xx, color="#f0f0f0", lw=0.4, zorder=0)
    ax.set_title(rf"$\rho_{{\mathrm{{net}}}}$={rho}" + T(f"（最强对照 {NAME[STR4[rho]]}）", f"\nstrongest baseline: {NAME[STR4[rho]]}"), fontsize=6.5, pad=2)
    ax.set_xlim(0.4, 10.6); ax.set_ylim(-0.01, 0.38); ax.tick_params(labelsize=5.5)
    ax.grid(axis="y", lw=0.4, color="#e6e6e6"); ax.set_axisbelow(True)
for ax in axl[2:]: ax.set_xlabel(T("实例（× 表示下界未解出）", "Instance (× = lower bound unsolved)"), fontsize=6, labelpad=1)
for ax in axl[::2]: ax.set_ylabel(T("综合缺电指标", "Composite outage metric"), fontsize=6.5)
hh, ll = [], []
for ax in axl:
    for h_, l_ in zip(*ax.get_legend_handles_labels()):
        if l_ not in ll: hh.append(h_); ll.append(l_)
fig.legend(hh, ll, loc="upper center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.53, 1.0), handletextpad=0.3, columnspacing=0.8, handlelength=2.0)
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6, w_pad=0.6)
fig.savefig(O("fig_lp.pdf")); fig.savefig(O("fig_lp.png"), dpi=220); plt.close(fig)

H = {(r["N"], r["seed"], r["rho_net"]): r["res"] for r in rd(P("supp3_1019", "h.jsonl"))}
S1 = {(r["N"], r["seed"], r["rho_net"]): r["J"] for r in rd(P("reviews_1015", "supp", "supp.jsonl"))}
S2 = {(r["N"], r["seed"], r["rho_net"]): r["J"] for r in rd(P("reviews_1015", "supp2", "supp2.jsonl"))}
assert len(H) == len(S1) == len(S2) == 320
def dmean(N, rho, f):
    return float(np.mean([f((N, s, rho)) for s in SEEDS]))
for key in main:
    assert H[key]["lyap0"]["J"] == main[key]["lyap0"] == S1[key]["lyap0"] == S2[key]["lyap0"]
L = [r"\begin{tabular}{lccccc}", r"\toprule",
     r"$N$, $\rho_{\mathrm{net}}$ & " + T(r"\makecell{去负载\\归一化} & \makecell{去累计\\缺电记忆} & \makecell{选目标时\\不计溢出} & \makecell{不计溢出且\\看不到真实电量}",
       r"\makecell{DWS $-$ load\\normalization} & \makecell{DWS $-$ cumulative\\outage} & \makecell{DWS $-$\\spillover} & \makecell{DWS $-$ spillover\\$-$ actual stored energy}") + r" & \makecell{Greedy\\$-$DWS}\\", r"\midrule"]
for N, rho in CELLS:
    g = meanJ[(N, rho)]["greedy"] - meanJ[(N, rho)]["lyap0"]
    vals = [dmean(N, rho, lambda k: H[k]["lyap0_rawnorm"]["J"] - H[k]["lyap0"]["J"]),
            dmean(N, rho, lambda k: H[k]["lyap0_forget"]["J"] - H[k]["lyap0"]["J"]),
            dmean(N, rho, lambda k: S1[k]["lyap0_nospill"] - S1[k]["lyap0"]),
            dmean(N, rho, lambda k: S2[k]["lyap0_blind"] - S2[k]["lyap0"])]
    bs = dmean(N, rho, lambda k: S2[k]["lyap0_blind_state"] - S2[k]["lyap0"])
    cells = []
    for v in vals[:3]:
        cells.append(f"{v:+.4f}" + (f" ({100*v/g:.0f}\\%)" if rho >= 1.0 else ""))
    say(f"消融 {ck(N, rho)} rawnorm {vals[0]:+.4f} forget {vals[1]:+.4f} nospill {vals[2]:+.4f} blind {vals[3]:+.4f} "
        f"blind_state {bs:+.4f} greedy_gap {g:+.4f}" + ("" if rho < 1.0 else
        f" 占比 {100*vals[0]/g:.1f}% {100*vals[1]/g:.1f}% {100*vals[2]/g:.1f}% {100*vals[3]/g:.1f}%"))
    L.append(f"{N}, {rho:.1f} & " + " & ".join(cells) + f" & {bs:+.4f} & {g:+.4f}" + r"\\")
    if (N, rho) == (9, 1.2): L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(O("tab_ablation.tex"), "w").write("\n".join(L) + "\n")
ABL = [(T("DWS − 负载归一化", "DWS − load normalization"), "#0072B2", None), (T("DWS − 累计缺电", "DWS − cumulative outage"), "#E69F00", None), (T("DWS − 溢出", "DWS − spillover"), "#009E73", None),
       (T("DWS − 溢出 − 真实电量", "DWS − spillover − actual stored energy"), "white", "////")]
AV = {}
for N, rho in CELLS:
    AV[(N, rho)] = [dmean(N, rho, lambda k: H[k]["lyap0_rawnorm"]["J"] - H[k]["lyap0"]["J"]),
                    dmean(N, rho, lambda k: H[k]["lyap0_forget"]["J"] - H[k]["lyap0"]["J"]),
                    dmean(N, rho, lambda k: S1[k]["lyap0_nospill"] - S1[k]["lyap0"]),
                    dmean(N, rho, lambda k: S2[k]["lyap0_blind_state"] - S2[k]["lyap0"])]
    say(f"消融图 {ck(N, rho)} " + " ".join(f"{v:+.4f}" for v in AV[(N, rho)]))
SA = [("DWS", "#1a1a19", None)] + ABL + [("Greedy", "#bdbdbd", None)]
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.6), sharey=True)
BW = 0.14; xs4 = np.arange(4)
for ax, N in zip(axs, (9, 16)):
    for i, (nm, col, hat) in enumerate(SA):
        if nm == "DWS": v = [meanJ[(N, r)]["lyap0"] for r in rhos]
        elif nm == "Greedy": v = [meanJ[(N, r)]["greedy"] for r in rhos]
        else: v = [meanJ[(N, r)]["lyap0"] + AV[(N, r)][i - 1] for r in rhos]
        ax.bar(xs4 + (i - 2.5) * BW, v, BW, color=col, hatch=hat,
               edgecolor="#CC79A7" if hat else "none", linewidth=0.6 if hat else 0, label=nm)
    ax.set_title(f"$N={N}$, $K={20 if N == 9 else 40}$", fontsize=8, pad=3)
    ax.set_xticks(xs4); ax.set_xticklabels([f"{r}" for r in rhos])
    if not EN: ax.set_xlabel(r"净供需比 $\rho_{\mathrm{net}}$")
    ax.grid(axis="y", lw=0.4, color="#d9d9d9"); ax.set_axisbelow(True)
if EN: fig.supxlabel(r"Net demand-to-supply ratio $\rho_{\mathrm{net}}$", fontsize=8, y=0.02)
axs[0].set_ylabel(T("平均综合缺电指标", "Average composite outage metric"))
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=T(3, 2), fontsize=T(7, 6.5), frameon=False, bbox_to_anchor=(0.52, 1.0),
           handlelength=1.4, columnspacing=T(0.6, 1.2), handletextpad=0.3)
fig.tight_layout(rect=(0, 0, 1, T(0.83, 0.80)), w_pad=0.6)
fig.savefig(O("fig_ablation.pdf")); fig.savefig(O("fig_ablation.png"), dpi=200); plt.close(fig)
cnts = {}
for nm, f in (("nospill", lambda k: S1[k]["lyap0_nospill"] - S1[k]["lyap0"]), ("blind", lambda k: S2[k]["lyap0_blind"] - S2[k]["lyap0"]),
              ("rawnorm", lambda k: H[k]["lyap0_rawnorm"]["J"] - H[k]["lyap0"]["J"]), ("forget", lambda k: H[k]["lyap0_forget"]["J"] - H[k]["lyap0"]["J"])):
    d = np.array([f(k) for k in main]); d[np.abs(d) <= ZERO] = 0
    say(f"消融 {nm} 320 例 更差/相等/更好 {(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}")
d = np.array([S2[k]["lyap0_blind_state"] - S2[k]["lyap0_blind"] for k in main]); d[np.abs(d) <= ZERO] = 0
say(f"blind_state−blind 更差/相等/更好 {(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}")
d = np.array([S2[k]["lyap0_blind"] - S1[k]["lyap0_nospill"] for k in main])
say(f"记账部分 blind−nospill 非零 {(np.abs(d)>ZERO).sum()} 各格均值绝对值最大 "
    f"{max(abs(dmean(N, r, lambda k: S2[k]['lyap0_blind'] - S1[k]['lyap0_nospill'])) for N, r in CELLS):.1e}")

B1 = json.load(open(P("supp3_1019", "summary_b1.json")))["cells"]
D = json.load(open(P("supp3_1019", "summary_d.json")))
lams = ["0.0", "0.25", "0.5", "0.75", "1.0"]
gapL = {}
vb = defaultdict(int)
for N, rho in CELLS:
    c = B1[ck(N, rho)]
    gapL[(N, rho)] = []
    for la in lams:
        jm = c["J_lambda_mean"][la]
        best = min(FAST9, key=lambda o: jm[o])
        gapL[(N, rho)].append(jm[best] - jm["lyap0"])
    for k, v in c["verdicts"].items():
        vb[v["verdict"]] += 1
say("B1 288 族:", dict(vb))
say(f"λ 图 40 点最小差 {min(min(v) for v in gapL.values()):+.4f},为正的点 {sum(x > 0 for v in gapL.values() for x in v)}/40")
rates = ["30min", "60min", "120min"]
gapD = {}
vd = defaultdict(int)
for N, rho in CELLS:
    c0 = D["rates"]["30min"]["cells"][ck(N, rho)]["main_900_mean_J"]
    b0 = min(FAST9, key=lambda o: c0[o]); gapD[(N, rho)] = [c0[b0] - c0["lyap0"]]
    for rt in rates:
        c = D["rates"][rt]["cells"][ck(N, rho)]
        jm = c["mean_J"]; best = min(FAST9, key=lambda o: jm[o])
        gapD[(N, rho)].append(jm[best] - jm["lyap0"])
        for o, v in c["verdicts"].items():
            vd[(rt, v["verdict"])] += 1
say("D 216 族:", {k: v for k, v in sorted(vd.items())})
for N, rho in CELLS:
    say(f"稳健 {ck(N, rho)} λ差 " + " ".join(f"{x:+.4f}" for x in gapL[(N, rho)]) + " | 进入率差 15/30/60/120 " + " ".join(f"{x:+.4f}" for x in gapD[(N, rho)]))

def _J(v): return v["J"] if isinstance(v, dict) else v
SR = {}
for r in rd(P("supp4_1020", "s.jsonl")):
    assert not r["err"], r["err"]
    SR[(r["N"], r["seed"], r["rho_net"], float(r["autonomy"]))] = {m: _J(v) for m, v in r["res"].items()}
AUT = [75.0, 150.0, 300.0, 600.0, 1200.0]
gapS = {}
for N, rho in CELLS:
    gapS[(N, rho)] = []
    for a in AUT:
        if a == 300.0:
            jm = {m: meanJ[(N, rho)][m] for m in ["lyap0"] + FAST9}
        else:
            ks = [(N, s, rho, a) for s in SEEDS]; assert all(k in SR for k in ks)
            jm = {m: float(np.mean([SR[k][m] for k in ks])) for m in ["lyap0"] + FAST9}
        best = min(FAST9, key=lambda o: jm[o]); gapS[(N, rho)].append(jm[best] - jm["lyap0"])
IT1 = {(r["N"], r["seed"], r["rho_net"]): {m: _J(v) for m, v in r["res"].items()} for r in rd(P("supp3_1019", "itest.jsonl"))}
IT2 = {(r["N"], r["seed"], r["rho_net"]): {m: _J(v) for m, v in r["res"].items()} for r in rd(P("supp4_1020", "itest2.jsonl"))}
HS = {(r["N"], r["seed"], r["rho_net"]): r["J"] for r in rd(P("reviews_1015", "supp", "supp.jsonl"))}
gapP = {}
for N, rho in CELLS:
    def mj(src, m): return float(np.mean([src[(N, s, rho)][m] for s in SEEDS]))
    for k in [(N, s, rho) for s in SEEDS]:
        assert abs(IT1[k]["lyap0"] - main[k]["lyap0"]) < 1e-12 and abs(IT2[k]["lyap0"] - main[k]["lyap0"]) < 1e-12 and abs(HS[k]["lyap0"] - main[k]["lyap0"]) < 1e-12
    tuned = {m: meanJ[(N, rho)][m] for m in FAST9}
    for m in ("soc_rule02", "sawada_rr", "sawada_mmw", "fluid"): tuned[m] = mj(IT1, m)
    for m in ("xu_all", "sawada_mm"): tuned[m] = mj(IT2, m)
    d0 = min(meanJ[(N, rho)][m] for m in FAST9) - meanJ[(N, rho)]["lyap0"]
    d1 = min(tuned.values()) - meanJ[(N, rho)]["lyap0"]
    dh = mj(HS, "haste_fn1_H1") - meanJ[(N, rho)]["lyap0"]
    gapP[(N, rho)] = (d0, d1, dh)
TUNED6 = ["xu_all", "soc_rule02", "sawada_rr", "sawada_mm", "sawada_mmw", "fluid"]
TIGHT = [c for c in CELLS if c[1] >= 1.0]
gapM = {}
for m in TUNED6:
    src = IT2 if m in ("xu_all", "sawada_mm") else IT1
    d0 = np.mean([meanJ[c][m] - meanJ[c]["lyap0"] for c in TIGHT])
    d1 = np.mean([float(np.mean([src[(c[0], s, c[1])][m] for s in SEEDS])) - meanJ[c]["lyap0"] for c in TIGHT])
    gapM[m] = (float(d0), float(d1))
HM = np.zeros((len(TUNED6), len(CELLS))); HI = np.zeros_like(HM)
for i, m in enumerate(TUNED6):
    src = IT2 if m in ("xu_all", "sawada_mm") else IT1
    for j, c in enumerate(CELLS):
        tj = float(np.mean([src[(c[0], s, c[1])][m] for s in SEEDS]))
        HM[i, j] = tj - meanJ[c]["lyap0"]; HI[i, j] = meanJ[c][m] - tj
say(f"稳健图(d)热力 调参后对照−DWS 最小 {HM.min():+.4f} 最大 {HM.max():+.4f} 全正 {bool((HM > 0).all())} | 调参改善 最小 {HI.min():+.4f} 最大 {HI.max():+.4f}")
for i, m in enumerate(TUNED6):
    say(f"稳健图(d)热力 {m} 调参后−DWS " + " ".join(f"{x:+.4f}" for x in HM[i]) + " | 改善 " + " ".join(f"{x:+.4f}" for x in HI[i]))
    say(f"稳健图(d) {m} 紧负载6格平均 对照−DWS 调参前 {gapM[m][0]:+.4f} 调参后 {gapM[m][1]:+.4f}")
for N, rho in CELLS:
    say(f"稳健图 {ck(N, rho)} 储能差 75/150/300/600/1200 " + " ".join(f"{x:+.4f}" for x in gapS[(N, rho)])
        + " | 参数 默认/调参/HASTE1s " + " ".join(f"{x:+.4f}" for x in gapP[(N, rho)]))
RC = {0.9: "#2a78d6", 1.0: "#eb6834", 1.1: "#1baf7a", 1.2: "#6250d6"}
fig = plt.figure(figsize=(3.5, 4.9)); GS = fig.add_gridspec(2, 2)
axs = [fig.add_subplot(GS[0, 0]), fig.add_subplot(GS[0, 1]), fig.add_subplot(GS[1, 0])]
_sd = GS[1, 1].subgridspec(2, 1, hspace=0.42); AD = [fig.add_subplot(_sd[0]), fig.add_subplot(_sd[1])]
lamx = [float(x) for x in lams]
for N, rho in CELLS:
    ls = "-" if N == 9 else "--"; mk = "o" if N == 9 else "s"
    kw = dict(ls=ls, marker=mk, ms=2.8, lw=1.0, color=RC[rho], mfc=RC[rho] if N == 9 else "white", mew=0.8)
    axs[0].plot(lamx, gapL[(N, rho)], **kw)
    axs[2].plot(range(len(AUT)), gapS[(N, rho)], **kw)
xs = np.arange(4)
for j, (N, rho) in enumerate(CELLS):
    off = (-0.27 + 0.077 * j)
    mk = "o" if N == 9 else "s"
    axs[1].scatter(xs + off, gapD[(N, rho)], s=9, marker=mk, color=RC[rho] if N == 9 else "white",
                   edgecolors=RC[rho], linewidths=0.8, zorder=3)
PRE = HM + HI
for k, (ax, M_, lab) in enumerate(((AD[0], PRE, T("调参前", "Before tuning")), (AD[1], HM, T("调参后", "After tuning")))):
    ax.imshow(M_, cmap="Blues", vmin=0, vmax=0.32, aspect="auto")
    for i in range(M_.shape[0]):
        for j in range(M_.shape[1]):
            ax.text(j, i, f"{M_[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=4.4, color="white" if M_[i, j] > 0.17 else "black")
    ax.set_yticks(range(len(TUNED6))); ax.set_yticklabels([NAME[m] for m in TUNED6], fontsize=4.8)
    ax.set_xticks(range(len(CELLS))); ax.set_xticklabels([f"{r}" for _, r in CELLS] if k == 1 else [], fontsize=4.8)
    ax.axvline(3.5, color="white", lw=1.2); ax.tick_params(length=0, pad=1)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(lab, fontsize=6.5, pad=1.5)
AD[1].set_xlabel(r"$N$=9      $\rho_{\mathrm{net}}$      $N$=16", fontsize=5.5, labelpad=1)
AD[0].text(0.5, 1.32, T("(d) 对照参数", "(d) Baseline tuning"), transform=AD[0].transAxes, ha="center", fontsize=8)
for ax in axs[:3]:
    ax.axhline(0, color="#8a8a8a", lw=0.6); ax.grid(axis="y", lw=0.4, color="#d9d9d9")
for ax in axs[:3]: ax.set_ylim(-0.005, 0.13)
axs[0].set_xticks(lamx); axs[0].set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=6.5)
axs[0].set_xlabel(T(r"最大项权重 $\lambda$", r"Weight of the maximum term $\lambda$"), labelpad=1); axs[0].set_title(T("(a) 最大项权重", "(a) Weight of the maximum term"), fontsize=8, pad=3)
axs[1].set_xticks(xs); axs[1].set_xticklabels(["15", "30", "60", "120"])
axs[1].set_xlabel(T("平均进入间隔 / min", "Mean entry interval (min)"), labelpad=1); axs[1].set_title(T("(b) 人员进入率", "(b) Worker entry rate"), fontsize=8, pad=3)
axs[1].set_xlim(-0.5, 3.5)
axs[2].set_xticks(range(len(AUT))); axs[2].set_xticklabels([f"{int(a)}" for a in AUT], fontsize=6.5)
axs[2].set_xlabel(T("满电续航 / s", "Operating time on a full charge (s)"), labelpad=1); axs[2].set_title(T("(c) 储能容量", "(c) Storage capacity"), fontsize=8, pad=3)
for ax in (axs[0], axs[2]): ax.set_ylabel(T("平均综合缺电指标之差\n（最强快对照 $-$ DWS）", "Average composite outage\nmetric difference\n(strongest fast baseline $-$ DWS)"), linespacing=1.2)

from matplotlib.lines import Line2D
hd = [Line2D([], [], color=RC[r], lw=1.2, label=rf"$\rho_{{\mathrm{{net}}}}$={r}") for r in (0.9, 1.0, 1.1, 1.2)]
hd += [Line2D([], [], color="#444", ls="-", marker="o", ms=3, lw=1, label="$N$=9"),
       Line2D([], [], color="#444", ls="--", marker="s", ms=3, mfc="white", lw=1, label="$N$=16")]
fig.legend(handles=hd, loc="upper center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.53, 1.0),
           handlelength=1.8, columnspacing=0.9, handletextpad=0.4)
fig.tight_layout(rect=(0, 0, 1, 0.915), w_pad=0.6, h_pad=0.8)
fig.savefig(O("fig_robust.pdf")); fig.savefig(O("fig_robust.png"), dpi=200); plt.close(fig)

TT = []
for N in (9, 16):
    rs = [r for r in rd(P("v4_time_lyap0.jsonl")) if r["N"] == N]
    pd = np.array([r["per_decision_ms"] for r in rs]); w = np.array([r["wall_s"] for r in rs])
    say(f"计时 N{N} n={len(rs)} 每仿真秒 ms 中位 {np.median(pd):.3f}({pd.min():.3f}~{pd.max():.3f}) 单例墙钟中位 {np.median(w):.2f} s 核 {set(r['cpus'] for r in rs)}")
    TT.append(f"{N}, {20 if N == 9 else 40} & {np.median(pd):.2f}" + T(f"（{pd.min():.2f}～{pd.max():.2f}）", f" ({pd.min():.2f}--{pd.max():.2f})") + f" & {np.median(w):.2f} & {np.median(pd) / 10:.2f}\\%" + r"\\")
open(O("tab_time.tex"), "w").write("\n".join([r"\begin{tabular}{lccc}", r"\toprule",
    r"$N$, $K$ & " + T(r"\makecell{单次决策耗时 / ms\\中位数（范围）} & \makecell{整段仿真用时\\中位数 / s} & \makecell{占 1~s\\时隙比例}",
                      r"\makecell{Per-decision time / ms\\median (range)} & \makecell{Simulation run time\\median / s} & \makecell{Fraction of\\1~s slot}") + r"\\", r"\midrule"]
    + TT + [r"\bottomrule", r"\end{tabular}"]) + "\n")

open(O("eval_numbers.txt"), "w").write("\n".join(out_lines) + "\n")
