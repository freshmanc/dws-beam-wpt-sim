"""Supplement: tables of the fourth supplementary experiment (non-ideal conditions and scales with the four tuned
methods, seeds 85000--85039), and the main-text table figs/tab_tuned_cond.tex. Everything is recomputed from the raw
per-node outage rates in results/addendum_H/out/*.jsonl and asserted equal to the frozen summary
results/addendum_H/report/H.json. Independent check: ../../audit/a13_addendum_H.py (does not use this script)."""
from scipy.stats import wilcoxon
from supp_common import *
import numpy as np

AH = os.path.join(ROOT, "results", "addendum_H")
HJ = json.load(open(os.path.join(AH, "report", "H.json")))
M8 = [(n, k, r) for n, k in ((9, 20), (16, 40)) for r in (.9, 1., 1.1, 1.2)]
COND = {0: ("A", M8, "Nominal model (not tested)"),
        1: ("pos0.2", M8, "Position error, 0.2~m"), 2: ("ph20", M8, "Phase error, $20^\\circ$"),
        3: ("fail10", M8, "Element failure, 10\\%"), 4: ("gerr3", M8, "Gain mismatch, 3~dB"),
        5: ("rice-4.3", M8, "Rician fading, $-4.3$~dB"), 6: ("thr_obs", M8, "Restart, reporting errors")}
for i, (n, k) in enumerate(((4, 9), (25, 55), (16, 24), (16, 64))):
    COND[7 + i] = ("A", [(n, k, 1.), (n, k, 1.2)], "$N=%d$, $K=%d$" % (n, k))
ON = [("soc02", "soc02_F", "SoC-0.2"), ("greedy", "greedy_F", "Greedy"), ("gpred", "gpred_F", "Greedy-P"), ("fluid", "fluid_G", "Fluid-RS")]
ARM = ["pdws", "dws0"] + [a for _, a, _ in ON]
LAM = (0, .25, .5, .75, 1)
NM = {o: nm for o, _, nm in ON}
AR = {o: a for o, a, _ in ON}

U = {}
for f in ("H_cond", "H_scale"):
    for l in open(os.path.join(AH, "out", f + ".jsonl")):
        r = json.loads(l)
        assert not r["err"]
        for a in ARM:
            k = (r["label"], r["N"], r["K"], r["rho_net"], a)
            U.setdefault(k, np.full((40, 2), np.nan))[r["seed"] - 85000] = np.mean(r["U"][a]), max(r["U"][a])
assert len(U) == 64 * 6 and not any(np.isnan(v).any() for v in U.values())


def J(i, c, a, l=.5):
    u = U[(COND[i][0], *c, a)]
    return (1 - l) * u[:, 0] + l * u[:, 1]


IX = np.random.default_rng(0).integers(0, 40, (10000, 40))


def red(i, cs, o, l=.5):
    x, y = (sum(J(i, c, a, l) for c in cs) for a in ("pdws", o))
    return 1 - x.sum() / y.sum(), np.percentile(1 - x[IX].sum(1) / y[IX].sum(1), [2.5, 97.5])


EST = {(x["cond"], x["cells"], x["kind"], x["which"], x["lam"]): x for x in HJ["estimates"]}
BEST = {(x["cond"], x["cells"]): x["which"] for x in HJ["estimates"] if x["kind"] == "最强"}


def est(i, g, kind, o, l=.5):
    """Point estimate and interval of H.json, asserted against the raw data."""
    cs = [c for c in COND[i][1] if g == "全部格" or (c[2] < 1) == (g == "ρ=0.9")]
    x = EST[i, g, kind, o, l]
    r, ci_ = red(i, cs, AR.get(o, o), l)
    assert x["n"] == 40 and x["dropped"] == 0 and abs(x["r"] - r) < 1e-12 and np.allclose(x["ci"], ci_, atol=1e-10), (i, g, o, l)
    return x["r"], x["ci"]


def groups(i):
    return [("全部格", "all")] + ([("ρ≥1.0", "$\\rhonet\\ge1.0$"), ("ρ=0.9", "$\\rhonet=0.9$")] if i < 7 else [])


def e(x):
    m, ex = ("%.1e" % x).split("e")
    return "%se%s" % (m, ("%d" % int(ex)).replace("-", "$-$"))


def ci(c, nd=4):
    return "[%s, %s]" % (sgn(c[0], nd), sgn(c[1], nd))


def pc(x, nd=1):
    return ("%%.%df" % nd % (100 * x)).replace("-", "$-$")


def rr(xc, nd=1):
    return "%s [%s, %s]" % (pc(xc[0], nd), pc(xc[1][0], nd), pc(xc[1][1], nd))


def table(name, caption, label, body, size="\\scriptsize", sep="3pt"):
    write_tex(name, ["\\begin{table}[!htbp]", "\\centering", "\\caption{%s}" % caption, "\\label{%s}" % label, size,
                     "\\setlength{\\tabcolsep}{%s}" % sep] + body + ["\\end{table}"])


def longtab(name, caption, label, spec, head, body, size="\\scriptsize", sep="3pt"):
    n = head.count("&") + 1
    write_tex(name, ["{%s" % size, "\\setlength{\\tabcolsep}{%s}" % sep, "\\begin{longtable}{%s}" % spec,
                     "\\caption{%s}\\label{%s}\\\\" % (caption, label), "\\toprule", head + " \\\\", "\\midrule\\endfirsthead",
                     "\\toprule", head + " \\\\", "\\midrule\\endhead",
                     "\\midrule\\multicolumn{%d}{r}{\\emph{continued on next page}}\\\\\\endfoot" % n,
                     "\\bottomrule\\endlastfoot"] + body + ["\\end{longtable}", "}"])


SEED = "Seeds 85000--85039"

# ---------------------------------------------------------------- 40 tests
T = HJ["tests"]
C168 = HJ["combined"]
assert len(T) == 40 and len(C168) == 168
b = []
for q, t in enumerate(T):
    i, o = t["cond"], t["o"]
    d = np.mean([J(i, c, AR[o]) - J(i, c, "pdws") for c in COND[i][1]], axis=0)
    assert (i, o) == (q // 4 + 1, ON[q % 4][0]) and t["excluded"] == 0
    assert abs(d.mean() - t["mean"]) < 1e-12 and abs(wilcoxon(d).pvalue / t["p"] - 1) < 1e-9
    assert C168[128 + q]["cond"] == i and C168[128 + q]["o"] == o and abs(C168[128 + q]["p"] - t["p"]) < 1e-18
    if q % 4 == 0 and q:
        b.append("\\addlinespace[2pt]")
    b.append("%s & %s & %d/%d/%d & %s & %s & %s & %s & %s & %s & %s\\,%s \\\\%s" % (
        COND[i][2] if q % 4 == 0 else "", NM[o], *t["wtl"], sgn(t["mean"], 5), sgn(t["hl"], 5), ci(t["ci"]), e(t["p"]), e(t["p_holm"]),
        e(C168[128 + q]["p_holm_all"]), TSYM[t["tier"]], TIER_WORD[t["tier"]], "*" if q % 4 < 3 else ""))
longtab("tab_s_cond_tests.tex", "P-DWS Against the Four Tuned Methods Under Ten Conditions (40 Tests; " + SEED + "; Unit: Seed, Averaged Over the Eight (Scales: Two) Settings of a Condition; $\\bar d=\\bar J_{\\mathrm{method}}-\\bar J_{\\mathrm{P\\text{-}DWS}}$; $p_{\\mathrm H}$: Holm Within the Family of 40; $p_{168}$: Holm Over All 168 Supplementary Tests; $\\bullet$ Win, $\\circ$ Marginal Win)",
        "tab:s-cond-tests", "@{}llcrrcrrrl@{}", "Condition & Method & W/T/L & $\\bar d$ & HL & 95\\% CI & $p$ & $p_{\\mathrm H}$ & $p_{168}$ & Tier", b)

# ---------------------------------------------------------------- relative reductions
b = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", "Condition & Settings & " + " & ".join(nm for *_, nm in ON) + "\\\\", "\\midrule"]
for i in COND:
    if i == 7:
        b.append("\\midrule")
    for j, (g, lab) in enumerate(groups(i)):
        L = []
        for o, a, nm in ON:
            s = rr(est(i, g, "对手", o), 2)
            L.append("\\textbf{%s} %s" % tuple(s.split(" ", 1)) if BEST[i, g] == o else s)
        cs = [c for c in COND[i][1] if g == "全部格" or (c[2] < 1) == (g == "ρ=0.9")]
        assert min(ON, key=lambda z: sum(J(i, c, z[1]).sum() for c in cs))[0] == BEST[i, g]
        assert est(i, g, "最强", BEST[i, g])[0] == est(i, g, "对手", BEST[i, g])[0]
        b.append("%s & %s & %s \\\\" % (COND[i][2].replace("Nominal model", "Nominal") if j == 0 else "", lab, " & ".join(L)))
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_cond_reduction.tex", "Relative Reduction $r$ of P-DWS Against the Four Tuned Methods (\\%, 95\\% Seed Bootstrap; " + SEED + "; Not Tested). Bold: Strongest of the Four in the Row (Chosen on All Seeds and Kept in the Resampling). Scales: $\\rhonet\\in\\{1.0,1.2\\}$",
      "tab:s-cond-reduction", b, sep="2.6pt")

# ---------------------------------------------------------------- variant
V = {x["cond"]: x for x in HJ["variant"]}
b = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Condition & W/T/L & $\\bar d$ & HL & 95\\% CI of $\\bar d$\\\\", "\\midrule"]
b2 = ["\\bottomrule", "\\end{tabular}", "", "\\vspace{6pt}", "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
      "Condition & $r$, all settings & $r$, $\\rhonet\\ge1.0$ & $r$, $\\rhonet=0.9$\\\\", "\\midrule"]
for i in COND:
    d = np.mean([J(i, c, "dws0") - J(i, c, "pdws") for c in COND[i][1]], axis=0)
    assert abs(d.mean() - V[i]["mean"]) < 1e-12
    L = [rr(est(i, g, "变体", "dws0"), 2) for g, _ in groups(i)]
    b.append("%s & %d/%d/%d & %s & %s & %s \\\\" % (COND[i][2], *V[i]["wtl"], sgn(d.mean(), 5), sgn(V[i]["hl"], 5), ci(V[i]["ci"])))
    b2.append("%s & %s \\\\" % (COND[i][2], " & ".join(L + ["--"] * (3 - len(L)))))
b += b2
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_cond_variant.tex", "P-DWS Against the Backlog Variant Under the Same Conditions ($\\bar d=\\bar J_{\\mathrm{variant}}-\\bar J_{\\mathrm{P\\text{-}DWS}}$ per Seed, Averaged Over the Settings; $r$ in \\%; 95\\% Seed Bootstrap; " + SEED + "; Descriptive, Not Tested)",
      "tab:s-cond-variant", b)

# ---------------------------------------------------------------- settings in which P-DWS is above the strongest method
WORSE, b = {i: [] for i in COND}, ["\\begin{tabular}{@{}lclccc@{}}", "\\toprule",
                                   "Condition & $N/K/\\rhonet$ & Strongest & its mean $J$ & P-DWS & P-DWS higher by (\\%)\\\\", "\\midrule"]
for i in COND:
    if i == 0:
        continue
    for c in COND[i][1]:
        o = min(ON, key=lambda z: J(i, c, z[1]).mean())
        x, y = J(i, c, "pdws").mean(), J(i, c, o[1]).mean()
        if x > y:
            WORSE[i].append(c)
            b.append("%s & %d/%d/%.1f & %s & %.4f & %.4f & %.1f \\\\" % (COND[i][2] if len(WORSE[i]) == 1 else "", *c, o[2], y, x, 100 * (x / y - 1)))
b += ["\\bottomrule", "\\end{tabular}"]
nw = sum(map(len, WORSE.values()))
table("tab_s_cond_worse.tex", "The %d of 56 Settings of the Ten Conditions in Which the Mean $J$ of P-DWS Is Above That of the Strongest of the Four Tuned Methods in That Setting (%s; Descriptive, Not Tested)" % (nw, SEED),
      "tab:s-cond-worse", b, "\\footnotesize", "5pt")

# ---------------------------------------------------------------- J, mean and maximum outage per setting
LV = {(x["cond"], x["N"], x["K"], x["rho"], x["arm"]): x for x in HJ["levels"]}
HA = "P-DWS & Backlog & " + " & ".join(nm for *_, nm in ON)
bj, bu = [], []
for i in COND:
    for bb in (bj, bu):
        if i:
            bb.append("\\addlinespace[2pt]")
    for j, c in enumerate(COND[i][1]):
        v = {a: [float(J(i, c, a, l).mean()) for l in (.5, 0, 1)] for a in ARM}
        for a in ARM:
            assert np.allclose(v[a], [LV[(i, *c, a)][k] for k in ("J", "U_mean", "U_max")], atol=1e-12)
        s = min((a for _, a, _ in ON), key=lambda a: v[a][0])
        lab = "%s & %d/%d/%.1f & " % (COND[i][2] if j == 0 else "", *c)
        end = " \\\\*" if j < len(COND[i][1]) - 1 else " \\\\"
        bj.append(lab + " & ".join(("\\textbf{%.4f}" if a == s else "%.4f") % v[a][0] for a in ARM) + " & " + pc(1 - v["pdws"][0] / v[s][0]) + end)
        bu.append(lab + " & ".join("%.2f/%.2f" % (100 * v[a][1], 100 * v[a][2]) for a in ARM) + end)
longtab("tab_s_cond_J.tex", "Mean $J$ in Every Setting (" + SEED + "; $\\lambda=0.5$). Bold: Strongest of the Four Tuned Methods in the Setting; Last Column: $r$ of P-DWS Against It (\\%; Negative: P-DWS Higher; Not Tested)",
        "tab:s-cond-J", "@{}lc*{6}{c}r@{}", "Condition & $N/K/\\rhonet$ & " + HA + " & $r$", bj)
longtab("tab_s_cond_outage.tex", "Mean Outage/Maximum Outage in Every Setting (\\%; Averages Over " + SEED + ")",
        "tab:s-cond-outage", "@{}lc*{6}{c}@{}", "Condition & $N/K/\\rhonet$ & " + HA, bu)

# ---------------------------------------------------------------- lambda
b = []
for i in COND:
    if i:
        b.append("\\addlinespace[2pt]")
    for j, l in enumerate(LAM):
        L = [rr(est(i, "全部格", "对手" if l == .5 else "换λ", o, l)) for o, *_ in ON] + [rr(est(i, "全部格", "变体" if l == .5 else "换λ", "dws0", l))]
        if j == 0:
            b.append("\\multicolumn{6}{@{}l}{%s}\\\\*" % COND[i][2])
        b.append("%g & %s \\\\%s" % (l, " & ".join(L), "*" if j < 4 else ""))
longtab("tab_s_cond_lambda.tex", "Relative Reduction $r$ of P-DWS in $J_\\lambda$ Over All Settings of a Condition (\\%, 95\\% Seed Bootstrap) When the Same Runs Are Scored With Other Weights $\\lambda$ ($\\lambda=0$: Mean Outage Only; $\\lambda=1$: Maximum Outage Only; " + SEED + "; Not Tested). All Methods Were Set and Tuned for $\\lambda=0.5$",
        "tab:s-cond-lambda", "@{}lccccc@{}", "$\\lambda$ & " + " & ".join(nm for *_, nm in ON) + " & Backlog variant", b)

# ---------------------------------------------------------------- main-text table
SUP = {"greedy": "", "soc02": "$^{\\mathrm s}$", "gpred": "$^{\\mathrm p}$"}
b = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{$r$ vs strongest of the four} & $r$, mean outage & $r$ vs backlog & Settings\\\\",
     "Condition & all settings & $\\rhonet\\ge1.0$ & $\\rhonet=0.9$ & vs Greedy & variant & worse\\\\", "\\midrule"]
for i in range(1, 11):
    if i == 7:
        b.append("\\midrule")
    L = [rr(est(i, g, "最强", BEST[i, g])) + SUP[BEST[i, g]] for g, _ in groups(i)]
    L += ["--"] * (3 - len(L)) + [pc(est(i, "全部格", "换λ", "greedy", 0)[0]), rr(est(i, "全部格", "变体", "dws0")), "%d/%d" % (len(WORSE[i]), len(COND[i][1]))]
    b.append(COND[i][2] + " & " + " & ".join(L) + " \\\\")
b[0] = "\\begin{tabular}{@{}lcccccc@{}}"
b += ["\\bottomrule", "\\end{tabular}"]
pm = os.path.join(OUT, "..", "..", "figs", "tab_tuned_cond.tex")
with open(pm, "w") as f:
    f.write("\n".join(b) + "\n")
check_clean(pm)
print("worse:", nw, {i: len(v) for i, v in WORSE.items()})
from collections import Counter
print("tiers:", Counter(t["tier"] for t in T), [(t["cond"], t["o"]) for t in T if t["tier"] != "胜"])
