"""Supplement: tables and trade-off figure of the three post-unblinding supplementary experiments
(transmit-energy penalty, tuning of three comparison methods, restart-with-rejoin diagnosis).
Everything is read from the output of the frozen addendum summary script (results/addendum_E/report/*.json) and the
frozen selection files (results/addendum_E/params/*.json); no test is recomputed here (audit/a10_addendum.py does that
from the raw jsonl)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from supp_common import *

ADD = os.path.join(ROOT, "results", "addendum_E")


def js(*p):
    with open(os.path.join(ADD, *p)) as f:
        return json.load(f)


E1, E2, E3 = js("report", "E1.json"), js("report", "E2.json"), js("report", "E3.json")
JOINT = {(t["family"], t["id"], t["N"], t["rho"]): t for t in js("report", "合并Holm.json")}
SEL, ADOPT = js("params", "E2_select.json"), js("params", "E2_adopt.json")
assert len(JOINT) == 96
HEAD = " & ".join("%d/%.1f" % c for c in CELLS)


def joint(t):
    j = JOINT[(t["family"], t["id"], t["N"], t["rho"])]
    assert abs(j["p"] - t["p"]) < 1e-15
    return "yes" if j["sig_all"] else "no"


def e(x):
    if x >= 0.9995:
        return "1"
    m, ex = ("%.1e" % x).split("e")
    return "%se%s" % (m, ("%d" % int(ex)).replace("-", "$-$"))


def ci(c, nd=4):
    return "[%s, %s]" % (sgn(c[0], nd), sgn(c[1], nd))


def pc(x, nd=1):
    return ("%%.%df" % nd % (100 * x)).replace("-", "$-$")


def table(name, caption, label, body, size="\\footnotesize", sep="3pt"):
    write_tex(name, ["\\begin{table}[!htbp]", "\\centering", "\\caption{%s}" % caption, "\\label{%s}" % label, size,
                     "\\setlength{\\tabcolsep}{%s}" % sep] + body + ["\\end{table}"])


def longtab(name, caption, label, spec, head, body, size="\\scriptsize", sep="3pt"):
    n = head.split("\\\\")[-1].count("&") + 1
    write_tex(name, ["{%s" % size, "\\setlength{\\tabcolsep}{%s}" % sep, "\\begin{longtable}{%s}" % spec,
                     "\\caption{%s}\\label{%s}\\\\" % (caption, label), "\\toprule", head + " \\\\", "\\midrule\\endfirsthead",
                     "\\toprule", head + " \\\\", "\\midrule\\endhead",
                     "\\midrule\\multicolumn{%d}{r}{\\emph{continued on next page}}\\\\\\endfoot" % n,
                     "\\bottomrule\\endlastfoot"] + body + ["\\end{longtable}", "}"])


# ---------------------------------------------------------------- tuning grids (selection stage)
RT = {m: SEL["R_table"][m] for m in ("soc02", "greedy", "gpred")}
assert [len(RT[m]) for m in ("soc02", "greedy", "gpred")] == [58, 64, 60]


def rc(m, i, default):
    s = sgn(100 * RT[m][i], 1)
    if i == ADOPT[m]["adopt"]:
        return "\\textbf{%s}" % s
    return s + "$^\\ast$" if i == default else s


b = ["\\begin{tabular}{lcccccccc}", "\\toprule",
     " & \\multicolumn{4}{c}{absorbed energy in J} & \\multicolumn{4}{c}{in seconds of own load}\\\\",
     "Band & $q{=}0$ & $q{=}1$ & $q{=}2$ & $q{=}4$ & $q{=}0$ & $q{=}1$ & $q{=}2$ & $q{=}4$\\\\", "\\midrule"]
b.append("0 & %s & & & & %s & & & \\\\" % (rc("soc02", "S01", "S19"), rc("soc02", "S02", "S19")))
i = 3
for band in ("0.05", "0.1", "0.2", "0.3", "0.5", "0.7", "1.0"):
    ids = ["S%02d" % (i + 2 * q + n) for n in (0, 1) for q in range(4)]
    b.append(band + " & " + " & ".join(rc("soc02", x, "S19") for x in ids) + " \\\\")
    i += 8
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tune_soc.tex", "Tuning Grid of SoC-0.2: Relative Change $R$ of the Summed Mean $J$ Against the Default (\\%; Development Seeds 91000--91009, Linear Rectifier, Six Settings With $\\rhonet\\ge1.0$, 60 Instances per Configuration). Bold: Selected; $^\\ast$: Default",
      "tab:s-tune-soc", b)

b = ["\\begin{tabular}{llcccccccc}", "\\toprule",
     " & & \\multicolumn{4}{c}{absorbed energy in J} & \\multicolumn{4}{c}{in seconds of own load}\\\\",
     "Urgency & & $p{=}0.5$ & $p{=}1$ & $p{=}2$ & $p{=}4$ & $p{=}0.5$ & $p{=}1$ & $p{=}2$ & $p{=}4$\\\\", "\\midrule"]
for k, h0 in enumerate((1, 3, 10, 30, 100, 300)):
    ids = ["G%02d" % (1 + 32 * n + 4 * k + q) for n in (0, 1) for q in range(4)]
    b.append(("$(1+h/h_0)^{-p}$" if k == 0 else "") + " & $h_0{=}%d$~s & " % h0 + " & ".join(rc("greedy", x, "G02") for x in ids) + " \\\\")
b.append("$(1-\\mathrm{SoC})^p$ & & & " + " & ".join(rc("greedy", "G%02d" % x, "G02") for x in (25, 26, 27)) + " & & "
         + " & ".join(rc("greedy", "G%02d" % x, "G02") for x in (57, 58, 59)) + " \\\\")
b.append("\\midrule")
b.append(" & & \\multicolumn{4}{c}{absorbed energy in J} & \\multicolumn{4}{c}{in seconds of own load}\\\\")
for k, tau in enumerate((10, 30, 100, 300, 1000)):
    b.append(("$\\exp(-h/\\tau_h)$" if k == 0 else "") + " & $\\tau_h{=}%d$~s & \\multicolumn{4}{c}{%s} & \\multicolumn{4}{c}{%s} \\\\"
             % (tau, rc("greedy", "G%02d" % (28 + k), "G02"), rc("greedy", "G%02d" % (60 + k), "G02")))
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tune_greedy.tex", "Tuning Grid of Greedy: $R$ in \\% as in Table~\\ref{tab:s-tune-soc} ($h$: Seconds of Load the Node's Storage Still Covers). Bold: Selected, at the End of the Grid in Both $h_0$ and $p$; $^\\ast$: Default",
      "tab:s-tune-greedy", b)

b = ["\\begin{tabular}{llccccc}", "\\toprule",
     "$a$ & Urgency & " + " & ".join("%d~s" % h for h in (10, 30, 60, 120, 300)) + "\\\\", "\\midrule"]
UN = ["$(1+h)^{-1}$", "$(1+h/30)^{-1}$", "$(1+h/100)^{-2}$", "$1-\\mathrm{SoC}$"]
for ia, a in enumerate(("0.5", "1", "2")):
    for u in range(4):
        b.append((a if u == 0 else "") + " & " + UN[u] + " & " + " & ".join(rc("gpred", "P%02d" % (1 + 12 * ih + 4 * ia + u), "P29") for ih in range(5)) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tune_gpred.tex", "Tuning Grid of Greedy-P: $R$ in \\% as in Table~\\ref{tab:s-tune-soc} (Columns: Prediction Window; $a$: Exponent of the Ratio of Current to Predicted Power). Bold: Selected, at the End of the Grid in $a$; $^\\ast$: Default",
      "tab:s-tune-gpred", b)

# ---------------------------------------------------------------- tests against the tuned methods
ON = [("soc02", "SoC-0.2"), ("greedy", "Greedy"), ("gpred", "Greedy-P")]
T2 = {(t["o"], t["N"], t["rho"]): t for t in E2["tests"]}
assert len(T2) == 24
b = ["\\begin{tabular}{@{}llcrrcrrcl@{}}", "\\toprule",
     "Tuned method & $N/\\rhonet$ & W/T/L & $\\bar d$ & HL & 95\\% CI & $p$ & $p_{\\mathrm H}$ & Joint & Tier\\\\", "\\midrule"]
for k, (o, nm) in enumerate(ON):
    if k:
        b.append("\\midrule")
    for q, c in enumerate(CELLS):
        t = T2[(o,) + c]
        assert t["n"] == 40
        b.append("%s & %d/%.1f & %d/%d/%d & %s & %s & %s & %s & %s & %s & %s\\,%s \\\\" % (
            nm if q == 0 else "", c[0], c[1], *t["wtl"], sgn(t["mean"]), sgn(t["hl"]), ci(t["ci"]), e(t["p"]), e(t["p_holm"]), joint(t),
            TSYM[t["tier"]], TIER_WORD[t["tier"]]))
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuned_tests.tex", "P-DWS Against the Three Tuned Comparison Methods (24 Tests; Seeds 82040--82079, 40 per Setting; $\\bar d=\\bar J_{\\mathrm{method}}-\\bar J_{\\mathrm{P\\text{-}DWS}}$; $p_{\\mathrm H}$: Holm Within the Family; Joint: Significant Under Holm Over the 96 Supplementary Tests)",
      "tab:s-tuned-tests", b, "\\scriptsize")

RED = {(r["o"], r["cells"]): r for r in E2["describe"]["reduction"]}
SC = [("Six settings, $\\rhonet\\ge1.0$", "ρ≥1.0 六格"), ("Two settings, $\\rhonet=0.9$", "ρ=0.9 两格"), ("All eight settings", "8 格")] + \
     [("%d/%.1f" % c, "N%d ρ=%.1f" % c) for c in CELLS]


def rr(x, c):
    return "%s [%s, %s]" % (pc(x), pc(c[0]), pc(c[1]))


b = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
     " & \\multicolumn{2}{c}{SoC-0.2} & \\multicolumn{2}{c}{Greedy} & \\multicolumn{2}{c}{Greedy-P}\\\\",
     "Settings & default & tuned & default & tuned & default & tuned\\\\", "\\midrule"]
for k, (lab, key) in enumerate(SC):
    if k == 3:
        b.append("\\midrule")
    b.append(lab + " & " + " & ".join("%s & %s" % (rr(RED[(nm, key)]["r_default"], RED[(nm, key)]["ci_default"]),
                                                 rr(RED[(nm, key)]["r_adopt"], RED[(nm, key)]["ci_adopt"])) for _, nm in ON) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuned_reduction.tex", "Relative Reduction $r$ of P-DWS Against the Default and the Tuned Version of Each Method on the Same New Seeds (\\%, 95\\% Cluster-Bootstrap Interval; Seeds 82040--82079; Descriptive)",
      "tab:s-tuned-reduction", b, "\\scriptsize", "2.5pt")

D0 = {(r["N"], r["rho"]): r for r in E2["describe"]["dws0"]}
AV = {(r["o"], r["N"], r["rho"]): r for r in E2["describe"]["adopt_vs_default"]}
b = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", "Quantity & " + HEAD + "\\\\", "\\midrule"]
for _, nm in ON:
    b.append("$\\Delta J$ of tuning, %s & " % nm + " & ".join(sgn(AV[(nm,) + c]["dJ"]) for c in CELLS) + " \\\\")
b.append("$\\bar d$, backlog variant vs P-DWS & " + " & ".join(sgn(D0[c]["mean"]) for c in CELLS) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuned_desc.tex", "Change of Mean $J$ by Tuning (Tuned Minus Default) and Difference Backlog Variant Minus P-DWS on Seeds 82040--82079 (Columns: $N/\\rhonet$; Descriptive, Not Tested)",
      "tab:s-tuned-desc", b, "\\scriptsize")

# ---------------------------------------------------------------- energy penalty: tests
FA = {(t["N"], t["rho"], t["gamma_i"]): t for t in E1["tests"] if t["family"] == "FX1a"}
FB = [t for t in E1["tests"] if t["family"] == "FX1b"]
assert len(FA) == 40 and len(FB) == 32
GAM = {(c["m"], c["i"]): c["gamma"] for c in E1["curves_A"]}
VER = {"节能成立": "saving established", "非劣但节能不够": "cost bounded, saving too small", "非劣不成立": "cost not bounded"}
b = []
for k, c in enumerate(CELLS):
    if k:
        b.append("\\midrule")
    for i in range(1, 6):
        t = FA[c + (i,)]
        assert t["n"] == 40
        b.append("%s & %g & %s [%s, %s] & %s & %s & %s & %s & %s & %s \\\\" % (
            "%d/%.1f" % c if i == 1 else "", GAM[("pdws_e", i)], pc(t["save"]), pc(t["save_ci"][0]), pc(t["save_ci"][1]),
            sgn(t["dJ"]), ci(t["dJ_ci"]), e(t["p"]), e(t["p_holm"]), joint(t), VER[t["tier"]]))
longtab("tab_s_energy_cost.tex", "Cost of the Transmit-Energy Penalty in P-DWS-E (40 One-Sided Tests That $J$ Rises by Less Than 0.01 Against $\\gamma=0$; Seeds 82000--82039, 40 per Setting; Measured Rectifier). A Saving Is Established if the Test Is Significant Within the Family, the Mean Saving Is at Least 5\\%, and Its 95\\% Interval Lies Above Zero",
        "tab:s-energy-cost", "@{}lrlrlrrll@{}", "$N/\\rhonet$ & $\\gamma$ & Saved energy (\\%) & $\\Delta J$ & 95\\% CI & $p$ & $p_{\\mathrm H}$ & Joint & Outcome", b)

b = []
last = None
for t in FB:
    o, lev = ("Backlog-E" if "backlog-E" in t["id"] else "Greedy-E"), ("10\\%" if "10%" in t["id"] else "20\\%")
    t["_k"] = (o, lev)
for o in ("Backlog-E", "Greedy-E"):
    for lev in ("10\\%", "20\\%"):
        if b:
            b.append("\\midrule")
        for q, c in enumerate(CELLS):
            t = [x for x in FB if x["_k"] == (o, lev) and (x["N"], x["rho"]) == c][0]
            inc = t["incomplete"]
            has = t["n"] > 0
            b.append("%s & %s & %d/%.1f & %d & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
                o if q == 0 else "", lev if q == 0 else "", c[0], c[1], t["n"], "%d/%d/%d" % tuple(t["wtl"]) if has else "---",
                sgn(t["mean"]) if has else "---", sgn(t["hl"]) if has else "---", ci(t["ci"]) if t["n"] > 1 else "---",
                e(t["p"]), e(t["p_holm"]), joint(t),
                "not completed" if inc else "%s\\,%s" % (TSYM[t["tier"]], TIER_WORD[t["tier"]])))
longtab("tab_s_energy_equal.tex", "P-DWS-E Against the Penalized Backlog Variant (Backlog-E) and Penalized Default Greedy (Greedy-E) at Equal Radiated Energy (32 Tests; Seeds 82000--82039; Saving Relative to P-DWS With $\\gamma=0$; $J$ Interpolated Linearly Between Neighboring Values of $\\gamma$; $n$: Seeds on Which Both Curves Reach the Point). A Comparison With More Than Four Seeds Excluded Is Not Completed and Enters With $p=1$",
        "tab:s-energy-equal", "@{}lllrcrrlrrll@{}", "Method & Saving & $N/\\rhonet$ & $n$ & W/T/L & $\\bar d$ & HL & 95\\% CI & $p$ & $p_{\\mathrm H}$ & Joint & Tier", b, sep="2.5pt")

# ---------------------------------------------------------------- energy penalty: curves
MN = [("pdws_e", "P-DWS-E"), ("dws0_e", "Backlog-E"), ("greedy_e", "Greedy-E")]
CA = {(c["N"], c["rho"], c["m"], c["i"]): c for c in E1["curves_A"]}
CL = {(c["N"], c["rho"], c["m"], c["i"]): c for c in E1["curves_lin"]}
assert len(CA) == len(CL) == 144
b = []
for k, c in enumerate(CELLS):
    b.append(("\\midrule " if k else "") + "\\multicolumn{12}{@{}l}{$N=%d$, $\\rhonet=%.1f$}\\\\" % c)
    for m, nm in MN:
        for i in range(6):
            a, l = CA[c + (m, i)], CL[c + (m, i)]
            assert a["n"] == 40 and l["n"] == 20
            b.append("%s & %g & %.4f & %.4f & %.4f & %.4f & %.4f & %s & %s & %.4f & %.4f & %s \\\\" % (
                nm if i == 0 else "", a["gamma"], a["J"], a["U_mean"], a["U_max"], a["e"], a["e_nosw"],
                "%.4f" % (100 * a["eff"]) if a["eff"] == a["eff"] else "---",
                "%.4f" % a["J_plus"] if m == "pdws_e" else "---", l["J"], l["e"],
                "%.4f" % l["J_plus"] if m == "pdws_e" else "---"))
longtab("tab_s_energy_curves.tex", "Trade-Off Curves Behind Fig.~\\ref{fig:s-energy}: Means Over Seeds 82000--82039 (Measured Rectifier) and 82000--82019 (Linear Rectifier, Descriptive). $\\mathcal E$: Radiated Energy Over Available Energy; $\\mathcal E'$: Same Without Counting the 1/12-Slot Switching Intervals; Del.: Delivered Over Radiated Energy (\\%; --- if a Run Radiates Nothing); $\\bar r$: Radiated Energy Over $NP_{\\mathrm{tx}}T_{\\mathrm s}$",
        "tab:s-energy-curves", "@{}lrrrrrrrrrrr@{}",
        " & & \\multicolumn{7}{c}{Measured rectifier} & \\multicolumn{3}{c}{Linear rectifier}\\\\ Method & $\\gamma$ & $J$ & mean out. & max out. & $\\mathcal E$ & $\\mathcal E'$ & Del. & $J{+}\\gamma\\bar r$ & $J$ & $\\mathcal E$ & $J{+}\\gamma\\bar r$",
        b)

COL = {"pdws_e": "#1f4e9c", "dws0_e": "#d9822b", "greedy_e": "#6d6d6d"}
MK = {"pdws_e": "o", "dws0_e": "s", "greedy_e": "v"}
fig, axes = plt.subplots(4, 4, figsize=(7.2, 8.0), sharex=True)
for row, (N, C, ttl) in enumerate([(9, CA, "measured"), (16, CA, "measured"), (9, CL, "linear"), (16, CL, "linear")]):
    for col, rho in enumerate((0.9, 1.0, 1.1, 1.2)):
        ax = axes[row, col]
        for m, nm in MN:
            P = [C[(N, rho, m, i)] for i in range(6)]
            x, y = np.array([p["e"] for p in P]), np.array([p["J"] for p in P])
            err = np.array([[p["J"] - p["J_ci"][0], p["J_ci"][1] - p["J"]] for p in P]).T
            far = m == "pdws_e" and N == 9
            n = 5 if far else 6
            ax.errorbar(x[:n], y[:n], yerr=err[:, :n], marker=MK[m], color=COL[m], lw=1.0, ms=3, elinewidth=0.5, label=nm)
            if far:  # the last point (nearly all transmitters off) lies outside the axes
                ax.plot(x[4:], y[4:], color=COL[m], lw=1.0, ls=":")
        e0 = C[(N, rho, "pdws_e", 0)]["e"]
        for s in (0.1, 0.2):
            ax.axvline((1 - s) * e0, color="k", lw=0.5, ls="--", alpha=0.5)
        ax.set_xlim(1.02, 0.64)
        ax.set_ylim(0, 0.46)
        ax.set_title("$N=%d$, $\\rho_{\\mathrm{net}}=%.1f$, %s" % (N, rho, ttl), fontsize=6.5)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.3, lw=0.4)
        if col == 0:
            ax.set_ylabel("mean $J$", fontsize=7)
        if row == 3:
            ax.set_xlabel("radiated / available energy", fontsize=6.5)
axes[0, 0].legend(fontsize=6, loc="upper left", frameon=False)
fig.tight_layout(pad=0.5)
fig.savefig(os.path.join(OUT, "fig_s_energy.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_s_energy.png"), dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------- rejoin diagnosis
ARM = [("a", "P-DWS"), ("b", "Reset at restart"), ("b2", "Reset, no drain while off"), ("c", "No shadow storage"),
       ("d", "No outage-driven target"), ("e", "Backlog variant"), ("f", "Greedy"), ("g", "SoC-0.2")]
KE = [("平均断电", "%.4f"), ("最大断电", "%.4f"), ("重启次数", "%.1f"), ("掉电次数", "%.1f"), ("关机秒均值", "%.0f"), ("关机秒最大", "%.0f"),
      ("最长断电s", "%.0f"), ("重启耗能占比", None)]
SC3 = ["8 格合并"] + ["N%d ρ=%.1f" % c for c in CELLS]
SN = ["All eight settings"] + ["$N=%d$, $\\rhonet=%.1f$" % c for c in CELLS]
b = ["\\begin{tabular}{@{}lccccccccc@{}}", "\\toprule",
     "Change to P-DWS & all & " + HEAD + "\\\\", "\\midrule", "\\multicolumn{10}{@{}l}{Mean $J$, restart with network rejoin}\\\\"]
for a, nm in ARM:
    b.append(nm + " & " + " & ".join("%.4f" % E3["rejoin300|%s|%s" % (s, a)]["J"][0] for s in SC3) + " \\\\")
b.append("\\midrule \\multicolumn{10}{@{}l}{Share $f$ of the gap to Greedy closed, restart with network rejoin}\\\\")
for a, nm in ARM[1:5]:
    b.append(nm + " & " + " & ".join(sgn(E3["f|%s" % s][a]["f"], 2) for s in SC3) + " \\\\")
b.append("\\midrule \\multicolumn{10}{@{}l}{Mean $J$, default threshold nodes (reference)}\\\\")
for a, nm in ARM:
    b.append(nm + " & " + " & ".join("%.4f" % E3["m2def|%s|%s" % (s, a)]["J"][0] for s in SC3) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_rejoin.tex", "Diagnosis of Restart With Network Rejoin: Mean $J$ and Share of the Gap Closed (Columns: All Eight Settings, Then $N/\\rhonet$; Development Seeds 91000--91019, 20 per Setting; Post-Unblinding, Descriptive)",
      "tab:s-rejoin", b, "\\scriptsize")

b = []
for lab, ln in (("rejoin300", "restart with network rejoin"), ("m2def", "default threshold nodes")):
    for s, sn in zip(SC3, SN):
        b.append(("\\midrule " if b else "") + "\\multicolumn{11}{@{}l}{%s, %s}\\\\*" % (sn, ln))
        for a, nm in ARM:
            r = E3["%s|%s|%s" % (lab, s, a)]
            assert r["n"] == 20
            b.append("%s & %.4f & [%.3f, %.3f] & " % (nm, r["J"][0], *r["J"][1])
                     + " & ".join((f % r[k][0]) if f else "%.2f" % (100 * r[k][0]) for k, f in KE) + " \\\\")
longtab("tab_s_rejoin_full.tex", "Diagnosis of Restart With Network Rejoin: All Metrics (Means Over 20 Development Seeds; CI: 95\\% Seed Bootstrap of $J$; Restarts and Brownouts per Run, Summed Over Nodes; Off: Seconds a Node Is Off, Mean and Maximum Over Nodes; Longest: Longest Full Outage; Restart En.: Restart Energy Over Delivered Energy)",
        "tab:s-rejoin-full", "@{}lrlrrrrrrrr@{}", "Method & $J$ & 95\\% CI & mean out. & max out. & restarts & brownouts & off (s) & max off (s) & longest (s) & rest.\\ en.\\ (\\%)",
        b, "\\tiny", "2.5pt")
print("ok")
