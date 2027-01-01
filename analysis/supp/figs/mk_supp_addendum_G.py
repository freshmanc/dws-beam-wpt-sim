"""Supplement: tables of the third supplementary comparison (Fluid-RS retuned; four adopted versions on seeds
84000--84079), and the main-text table of the tuned methods (figs/tab_spill.tex). Everything is recomputed from the raw
jsonl in results/addendum_G/out and asserted equal to the frozen summary results/addendum_G/report/G.json; the 24 tests of the
second comparison come from mk_supp_addendum_F.py."""
import mk_supp_addendum_F as FF
from mk_supp_addendum_F import *

AG = os.path.join(ROOT, "results", "addendum_G")
GJ = json.load(open(os.path.join(AG, "report", "G.json")))
O4 = [("soc02_F", "SoC-0.2"), ("greedy_F", "Greedy"), ("gpred_F", "Greedy-P"), ("fluid_adopt", "Fluid-RS")]
SEED = "Seeds 84000--84079"

# ---------------------------------------------------------------- selection
S, KW = {}, {}
for f, n in (("G_tune1", 72), ("G_tune2", 8)):
    R = load(os.path.join(AG, "out", f + ".jsonl"))
    assert len(R) == 60 and all(not r["err"] for r in R) and len(R[0]["arms"]) == n
    for a, _, kw in R[0]["arms"]:
        KW[a] = kw
        S[a] = sum(np.mean([Jof(r["U"][a]) for r in R if (r["N"], r["rho_net"]) == c]) for c in SIX)
rec = json.load(open(os.path.join(AG, "params", "G_select.json")))
assert max(abs(S[a] - v) for a, v in rec["S_table"].items()) < 1e-12 and min(S, key=S.get) == rec["sel"] == "R80"
IDX = {key(v): k for k, v in KW.items()}
used = []


def g(**kw):
    d = dict(c=.5, M=4, m=1, L=0, D=0, B="B0", Q=1e6)
    d.update(kw)
    i = IDX.get(key(d))
    if i is None:
        return ""
    used.append(i)
    t = sgn(100 * (S[i] / S["R02"] - 1), 1)
    return "\\textbf{%s}" % t if i == "R80" else "\\underline{%s}" % t if i == "R06" else t + "$^\\ast$" if i == "R02" else t


LD = [(0, 0), (1, 0), (0, 1), (1, 1)]
b = ["\\begin{tabular}{@{}l*{12}{c}@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{no spillover} & \\multicolumn{3}{c}{in the program} & \\multicolumn{3}{c}{in the debt} & \\multicolumn{3}{c}{in both}\\\\",
     "Storage feedback & " + " & ".join(["$m{=}0$", "$m{=}1$", "$m{=}4$"] * 4) + "\\\\", "\\midrule"]
ROWS = [("none", dict(B="B0")), ("half beam", dict(B="B1")), ("band 0.2", dict(B="B2", b=.2)), ("band 0.5", dict(B="B2", b=.5)),
        ("$\\beta=3$", dict(B="B3", beta=3.)), ("$\\beta=30$", dict(B="B3", beta=30.)), ("$\\beta=300$", dict(B="B3", beta=300.))]
for nm, kw in ROWS:
    b.append(nm + " & " + " & ".join(g(L=L, D=D, m=m, **kw) for L, D in LD for m in (0, 1, 4)) + " \\\\")
b.append("\\midrule \\multicolumn{13}{@{}l}{No deduction for a node without planned share ($q=0$)}\\\\")
for nm, kw in (ROWS[0], ROWS[3]):
    b.append(nm + " & " + " & ".join(g(L=L, D=D, m=m, Q=0., **kw) for L, D in LD for m in (0, 1, 4)) + " \\\\")
assert len(used) == 72
b += ["\\bottomrule", "\\end{tabular}", "", "\\vspace{6pt}", "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
      "Second stage & $c=0.125$~m & $c=0.25$~m & $c=0.5$~m & $c=1$~m & $c=0.5$~m, $m=16$\\\\", "\\midrule"]
for M_ in (4, 16):
    b.append("%d occupancy samples & " % M_ + " & ".join([g(c=c, M=M_, m=4, B="B1") for c in (.125, .25, .5, 1.)] + [g(c=.5, M=M_, m=16, B="B1")]) + " \\\\")
assert len(used) == 81 and len(set(used)) == 80
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuneG_fluid.tex", "Fluid-RS, Tuning Grid in Two Stages of 72 and 8 Configurations: Relative Change of the Summed Mean $J$ Against the Original Version (\\%; Development Seeds 91000--91009, Linear Rectifier, Six Settings With $\\rhonet\\ge1.0$, 60 Instances per Configuration; $m$: Switching Margin; Blank: Not in the Grid). First Stage: $c=0.5$~m, 4 Samples; Second Stage: Half-Beam Rule, No Spillover, $m=4$ Unless Stated. $^\\ast$: Original; Underlined: Selected in the First Stage; Bold: Selected Overall, at the Largest $m$ Tested",
      "tab:s-tuneG-fluid", b)

# ---------------------------------------------------------------- confirmation
R = load(os.path.join(AG, "out", "G_confirm.jsonl"))
assert len(R) == 160 and all(not r["err"] for r in R)
FF.R = R
b = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Version & linear & measured & total\\\\", "\\midrule"]
AD = json.load(open(os.path.join(AG, "params", "G_adopt.json")))["S_total"]
for a, nm in (("fluid_def", "Original"), ("fluid_defS", "Original, with spillover in the linear program"), ("fluid_sel", "Selected here (adopted)")):
    x, y = Sc(a, "lin"), Sc(a, "A")
    assert abs(x + y - AD[a]) < 1e-12
    b.append(nm + " & " + " & ".join(("\\textbf{%.4f}" if a == "fluid_sel" else "%.4f") % v for v in (x, y, x + y)) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuneG_confirm.tex", "Fluid-RS, Confirmation (Seeds 91010--91019, Both Rectifiers): Sum of the Mean $J$ of the Six Settings With $\\rhonet\\ge1.0$. The Version With the Lowest Total Is Adopted (Bold)",
      "tab:s-tuneG-confirm", b, "\\footnotesize", "5pt")

# ---------------------------------------------------------------- formal
F = load(os.path.join(AG, "out", "G_formal.jsonl"))
assert len(F) == 640 and all(not r["err"] for r in F)
ARMS = list(F[0]["U"])
M = {(a, l): np.full((80, 8), np.nan) for a in ARMS for l in (0, .25, .5, .75, 1)}
for r in F:
    for a in ARMS:
        u = r["U"][a]
        for l in (0, .25, .5, .75, 1):
            M[a, l][r["seed"] - 84000, CP.index((r["N"], r["rho_net"]))] = (1 - l) * float(np.mean(u)) + l * float(max(u))
assert not any(np.isnan(m).any() for m in M.values())


def rG(x, o, ix, l=.5):
    return 1 - M[x, l][:, ix].sum() / M[o, l][:, ix].sum()


TG = []
for q, (c, x) in enumerate(zip(CP, GJ["tests"])):
    d = M["fluid_adopt", .5][:, q] - M["pdws", .5][:, q]
    assert (x["N"], x["rho"]) == c and abs(d.mean() - x["mean"]) < 1e-12 and abs(pv(d) / x["p"] - 1) < 1e-9
    TG.append(dict(c=c, d=d, **{k: x[k] for k in ("mean", "hl", "ci", "wtl", "p", "p_holm", "tier")}))
h128 = holm([t["p"] for t in E96] + [t["p"] for t in T] + [t["p"] for t in TG])
assert np.allclose(h128, [x["p_holm_all"] for x in GJ["combined"]], rtol=1e-9)
for t, a in zip(T, h128[96:120]):
    assert (t["ph"] <= .05) == (a <= .05)
b = ["\\begin{tabular}{@{}lcrrcrrrl@{}}", "\\toprule", "$N/\\rhonet$ & W/T/L & $\\bar d$ & HL & 95\\% CI & $p$ & $p_{\\mathrm H}$ & $p_{128}$ & Tier\\\\", "\\midrule"]
for t, a in zip(TG, h128[120:]):
    b.append("%d/%.1f & %d/%d/%d & %s & %s & %s & %s & %s & %s & %s\\,%s \\\\" % (*t["c"], *t["wtl"], sgn(t["mean"], 5), sgn(t["hl"], 5), ci(t["ci"]), e(t["p"]), e(t["p_holm"]), e(a), TSYM[t["tier"]], TIER_WORD[t["tier"]]))
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedG_tests.tex", "P-DWS Against the Adopted Fluid-RS (8 Tests; " + SEED + ", 80 per Setting; Measured Rectifier; $\\bar d=\\bar J_{\\mathrm{method}}-\\bar J_{\\mathrm{P\\text{-}DWS}}$; $p_{\\mathrm H}$: Holm Within the Family; $p_{128}$: Holm Over All 128 Supplementary Tests)",
      "tab:s-tunedG-tests", b)

EG = {(x["cells"], x["o"]): x for x in GJ["estimates"]}
b = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Settings & SoC-0.2 & Greedy & Greedy-P & Fluid-RS\\\\", "\\midrule"]
for k, (lab, kk, ix) in enumerate(SC8):
    if k == 4:
        b.append("\\midrule")
    L = []
    for a, nm in O4:
        x = EG[(kk, nm)]
        assert abs(x["r"] - rG("pdws", a, ix)) < 1e-12
        L.append(rr(x["r"], x["ci"], 2))
    assert EG[(kk, "四者中最强")]["which"] == "greedy"
    b.append(lab + " & " + " & ".join(L) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedG_reduction.tex", "Relative Reduction $r$ of P-DWS Against the Four Adopted Versions (\\%, 95\\% Seed Bootstrap; " + SEED + "; Not Tested). Greedy Is the Strongest of the Four in Every Row, So Its Column Is Also the Comparison With the Strongest",
      "tab:s-tunedG-reduction", b, "\\footnotesize", "5pt")

# ---------------------------------------------------------------- descriptive
DS = {(x["a"], x["b"]): x for x in GJ["describe"]}
ROW = [("P-DWS against the versions adopted in the second comparison", [("pdws", a, nm) for a, nm in O4[:3]]),
       ("P-DWS against the original Fluid-RS", [("pdws", "fluid_def", "Fluid-RS, original")]),
       ("Backlog variant against the adopted Fluid-RS", [("dws0", "fluid_adopt", "Fluid-RS, adopted")]),
       ("Adopted Fluid-RS against the original", [("fluid_adopt", "fluid_def", "Fluid-RS, original")]),
       ("P-DWS against the backlog variant", [("pdws", "dws0", "backlog variant")])]
b1 = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", "Compared with & " + HEAD + "\\\\"]
b2 = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Compared with & six, $\\rhonet\\ge1.0$ & four, $\\rhonet\\ge1.1$ & two, $\\rhonet=1.0$ & two, $\\rhonet=0.9$\\\\"]
for ttl, rows in ROW:
    b1.append("\\midrule \\multicolumn{9}{@{}l}{%s}\\\\" % ttl)
    b2.append("\\midrule \\multicolumn{5}{@{}l}{%s}\\\\" % ttl)
    for a, o, nm in rows:
        x = DS[(a, o)]
        D = (M[o, .5] - M[a, .5]).mean(0)
        assert np.allclose(D, [c["mean"] for c in x["cells"]], atol=1e-12)
        b1.append(nm + " & " + " & ".join(sgn(v, 5) for v in D) + " \\\\")
        assert all(abs(v["r"] - rG(a, o, ix)) < 1e-12 for v, (_, _, ix) in zip(x["groups"], SC))
        b2.append(nm + " & " + " & ".join(rr(v["r"], v["ci"], 2) for v in x["groups"]) + " \\\\")
for bb in (b1, b2):
    bb += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedG_desc_d.tex", "Descriptive Comparisons on " + SEED + ", Mean Difference in $J$ (Method Named in the Row Minus Method Named in the Block Heading First; Positive: The First Is Better; Columns: $N/\\rhonet$; Not Tested)",
      "tab:s-tunedG-desc-d", b1)
table("tab_s_tunedG_desc_r.tex", "Descriptive Comparisons on " + SEED + ", Relative Reduction $r$ of the Method Named First in the Block Heading (\\%, 95\\% Seed Bootstrap; Not Tested)",
      "tab:s-tunedG-desc-r", b2)
b = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Adopted version & Seeds 83000--83079 & Seeds 84000--84079 & Difference (points)\\\\", "\\midrule"]
for x in GJ["two_batches"]:
    b.append("%s & %s & %s & %s \\\\" % (x["o"], pc(x["r_F"], 2), pc(x["r_G"], 2), rr(x["diff"], x["ci"], 2)))
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedG_batches.tex", "The Same Comparison on Two Sets of Seeds: $r$ of P-DWS Over the Six Settings With $\\rhonet\\ge1.0$ (\\%) and Its Difference, Later Minus Earlier (95\\% Interval; Each Set Resampled Separately; Descriptive)",
      "tab:s-tunedG-batches", b, "\\footnotesize", "5pt")

OU = {(x["N"], x["rho"], x["arm"]): x for x in GJ["outage"]}
b = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", "Outage (\\%) & " + HEAD + "\\\\"]
for k, l, ttl in (("U_mean", 0, "Mean outage"), ("U_max", 1, "Maximum outage")):
    b.append("\\midrule \\multicolumn{9}{@{}l}{%s}\\\\" % ttl)
    for a, nm in [("pdws", "P-DWS"), ("dws0", "Backlog variant")] + [(a, nm + ", adopted") for a, nm in O4] + [("fluid_def", "Fluid-RS, original")]:
        v = M[a, l].mean(0)
        assert np.allclose(v, [OU[(*c, a)][k] for c in CP], atol=1e-12)
        b.append(nm + " & " + " & ".join("%.2f" % (100 * z) for z in v) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}", "", "\\vspace{6pt}", "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
      "$r$ of P-DWS against & $\\lambda=0$ (mean only) & $\\lambda=0.25$ & $\\lambda=0.5$ & $\\lambda=0.75$ & $\\lambda=1$ (maximum only)\\\\", "\\midrule"]
LM = {(x["o"], x["lam"]): x for x in GJ["lam"]}
for a, nm in O4:
    L = []
    for l in (0, .25, .5, .75, 1):
        x = LM[nm, l]
        assert abs(x["r"] - rG("pdws", a, SC[0][2], l)) < 1e-12
        L.append(rr(x["r"], x["ci"]))
    b.append(nm + ", adopted & " + " & ".join(L) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedG_lambda.tex", "Descriptive: Mean and Maximum Outage (\\%, Averages Over " + SEED + "; Columns: $N/\\rhonet$) and Relative Reduction $r$ of P-DWS in $J_\\lambda$ Over the Six Settings With $\\rhonet\\ge1.0$ (\\%, 95\\% Seed Bootstrap) When the Same Runs Are Scored With Other Weights $\\lambda$. All Methods Were Set and Tuned for $\\lambda=0.5$; None Was Retuned for Another $\\lambda$",
      "tab:s-tunedG-lambda", b)

# ---------------------------------------------------------------- main-text table: tests of both comparisons
b = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", "Method & " + HEAD + "\\\\", "\\midrule \\multicolumn{9}{@{}l}{Seeds 83000--83079, tuned and counting spillover}\\\\"]
for m, nm in ON:
    b.append("$\\bar d$, " + nm + " & " + " & ".join("%s\\,%s" % (sgn(t["mean"]), TSYM[t["tier"]]) for t in T if t["o"] == m) + " \\\\")
b.append("\\midrule \\multicolumn{9}{@{}l}{Seeds 84000--84079}\\\\")
b.append("$\\bar d$, Fluid-RS, retuned & " + " & ".join("%s\\,%s" % (sgn(t["mean"]), TSYM[t["tier"]]) for t in TG) + " \\\\")
b.append("$r$ vs strongest of the four (\\%) & " + " & ".join(pc(EG[(kk, "四者中最强")]["r"]) for _, kk, _ in SC8[4:]) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
pm = os.path.join(OUT, "..", "..", "figs", "tab_spill.tex")
with open(pm, "w") as f:
    f.write("\n".join(b) + "\n")
check_clean(pm)
Gm = M["greedy_F", .5].mean(0)
print("share of rho>=1.1 in the six-setting sum, Greedy:", Gm[[2, 3, 6, 7]].sum() / Gm[[1, 2, 3, 5, 6, 7]].sum())
print("joint 128, within-family significant but not joint:", [(x["family"], x["id"], x["N"], x["rho"], round(x["p_holm_all"], 3)) for x in GJ["combined"] if x["p_holm"] <= .05 and not x["sig_all"]])
