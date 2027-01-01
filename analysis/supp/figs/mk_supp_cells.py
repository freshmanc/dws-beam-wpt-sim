"""Supplement: per-cell and per-level tables of the supplementary experiments.
Every mean is recomputed from the raw formal outputs (results/main/*.jsonl; R25 online methods from the
post-unblinding run under the revised preregistration, results/small_instances_rerun) and cross-checked against the frozen
descriptive summary (descriptive_summary.json) or the main-paper number files wherever a matching entry exists; any mismatch
stops the script. Test tiers are read from test_summary.json as is and never recomputed."""
import statistics
import numpy as np
from supp_common import *

D = desc()
ALL = {(t["family"], t["id"]): t for t in all_tests()}
CORE = ["pdws", "dws0", "greedy", "soc02", "fluid_rs"]
EXT3 = ["greedy", "soc02", "fluid_rs"]
num = {}
MAINFIGS = os.path.abspath(os.path.join(SUPP_FIGS, "..", "..", "figs"))


def mainnum(name):
    with open(os.path.join(MAINFIGS, name)) as f:
        return json.load(f)


def T(fam, tid):
    return ALL[(fam, tid)]


def sym(fam, tid):
    return TSYM[T(fam, tid)["tier"]]


def cap(s):
    return s[0].upper() + s[1:] if s[0].isalpha() else s


def f4(x):
    return "%.4f" % x


def chead(N, rho):
    return "%d/%.1f" % (N, rho)


def mean_cell(rows_by_cell, N, rho, m, seeds):
    return float(np.mean([rows_by_cell[(N, rho)][s]["J"][m] for s in seeds]))


def table(lines, caption, label, body, size="\\footnotesize", colspec=None):
    lines += ["\\begin{table}[!htbp]", "\\centering", "\\caption{%s}" % caption, "\\label{%s}" % label, size,
              "\\setlength{\\tabcolsep}{3pt}"]
    lines += body
    lines += ["\\end{table}", ""]


fast = by_cell(raw("M1_fast"), "A")
slow = {}
for r in raw("M1_slow"):
    for m, j in r["J"].items():
        slow.setdefault((r["N"], float(r["rho_net"]), m), {})[r["seed"]] = (j, r)

# ===================== (a) main comparison with 95% intervals =====================
COMP = BASE12 + ["dws0", "dws0_nospill"]
L = ["{\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
     "\\begin{longtable}{@{}llcccc@{}}",
     "\\caption{Main Comparison (Measured Rectifier, 40 Test Seeds per Cell): Mean $J$ of Each Comparator, Mean Paired "
     "Difference $\\bar d=\\bar J_{\\mathrm{comparator}}-\\bar J_{\\mathrm{P\\text{-}DWS}}$, Its 95\\% Cluster-Bootstrap "
     "Interval, and the Preregistered Tier}\\label{tab:s-mainci}\\\\",
     "\\toprule", "Cell & Comparator & Mean $J$ & $\\bar d$ & 95\\% interval of $\\bar d$ & Tier \\\\", "\\midrule\\endfirsthead",
     "\\toprule", "Cell & Comparator & Mean $J$ & $\\bar d$ & 95\\% interval of $\\bar d$ & Tier \\\\", "\\midrule\\endhead",
     "\\midrule\\multicolumn{6}{r}{\\emph{continued on next page}}\\\\\\endfoot", "\\bottomrule\\endlastfoot"]
rec = {}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    Jp = mean_cell(fast, N, rho, "pdws", SEEDS40)
    check_close(Jp, D["M1_meanJ"][ck]["pdws"], "M1 pdws %s" % ck)
    L.append("\\multicolumn{6}{@{}l}{\\textbf{$N{=}%d$, $\\rho_{\\mathrm{net}}{=}%.1f$}: P-DWS mean $J=%s$}\\\\" % (N, rho, f4(Jp)))
    rec[ck] = {"pdws": Jp}
    for m in COMP:
        if m in ("greedy_pred", "haste_fn1"):
            vals = np.array([slow[(N, rho, m)][s][0] for s in SEEDS40])
        else:
            vals = np.array([fast[(N, rho)][s]["J"][m] for s in SEEDS40])
        check_close(float(vals.mean()), D["M1_meanJ"][ck][m], "M1 %s %s" % (ck, m))
        t = T("FM1", "pdws>%s|%s" % (m, ck))
        d = float(np.mean(vals - np.array([fast[(N, rho)][s]["J"]["pdws"] for s in SEEDS40])))
        check_close(d, t["mean"], "M1 d %s %s" % (ck, m), tol=1e-9)
        L.append(" & %s & %s & %s & [%s, %s] & %s \\\\" % (method_name(m), f4(vals.mean()), sgn(d), sgn(t["ci"][0]),
                                                          sgn(t["ci"][1]), TSYM[t["tier"]]))
        rec[ck][m] = dict(meanJ=float(vals.mean()), d=d, ci=t["ci"], tier=t["tier"])
    L.append("\\midrule")
L[-1] = "\\end{longtable}"
L.append("}")
write_tex("tab_s_mainci.tex", L)
num["main_ci"] = rec
# cross-check with the paper's Table III numbers
TM = mainnum("tab_main_numbers.json")
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    check_close(rec[ck]["pdws"], TM[ck]["J_pdws"], "TabIII pdws %s" % ck)

# ===================== (b) linear-rectifier reference =====================
lf = by_cell(raw("M1L_fast"), "lin")
lslow = {}
for r in raw("M1L_slow"):
    for m, j in r["J"].items():
        lslow.setdefault((r["N"], float(r["rho_net"]), m), {})[r["seed"]] = j
LM = ["pdws", "dws0", "dws0_nospill"] + BASE12
body = ["\\begin{tabular}{@{}l" + "c" * 8 + "@{}}", "\\toprule",
        "Method & " + " & ".join(chead(N, r) for (N, r) in CELLS) + " \\\\", "\\midrule"]
recb = {}
for m in LM:
    row = [method_name(m)]
    for (N, rho) in CELLS:
        ck = cell_key(N, rho)
        if m in ("greedy_pred", "haste_fn1"):
            if (N, rho, m) not in lslow:
                row.append("n/r")
                continue
            seeds = sorted(lslow[(N, rho, m)])
            assert seeds == SEEDS20, (m, ck)
            v = float(np.mean([lslow[(N, rho, m)][s] for s in seeds]))
        else:
            v = mean_cell(lf, N, rho, m, SEEDS40)
        check_close(v, D["M1L_meanJ"][ck][m], "M1L %s %s" % (ck, m))
        recb.setdefault(ck, {})[m] = v
        cell = f4(v)
        if m == "pdws":
            cell = "\\textbf{%s}" % cell
        else:
            cell += "\\," + sym("FM1L", "pdws>%s|%s" % (m, ck))
        row.append(cell)
    body.append(" & ".join(row) + " \\\\")
    if m == "dws0_nospill":
        body.append("\\midrule")
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Linear-Rectifier Reference: Mean $J$ per Cell (Columns: $N/\\rho_{\\mathrm{net}}$; 40 Test Seeds; Greedy-P and "
      "HASTE ($H{=}60$\\,s) Only at $\\rho_{\\mathrm{net}}\\in\\{1.0,1.2\\}$ With 20 Seeds, n/r: Not Run). Marker: Tier of "
      "P-DWS Versus That Method", "tab:s-linear", body, size="\\scriptsize")
write_tex("tab_s_linear.tex", L)
num["linear"] = recb

# ===================== (m) decomposition under the linear rectifier =====================
body = ["\\begin{tabular}{@{}l" + "c" * 8 + "@{}}", "\\toprule",
        "Quantity & " + " & ".join(chead(N, r) for (N, r) in CELLS) + " \\\\", "\\midrule"]
r1 = ["$\\overline{U^{\\max}}$: backlog $-$ P-DWS (pp)"]
r2 = ["Seeds with lower / higher $U^{\\max}$ for P-DWS"]
r3 = ["$\\overline{U^{\\mathrm{mean}}}$: backlog $-$ P-DWS (pp)"]
r4 = ["Seeds with lower $U^{\\mathrm{mean}}$ for P-DWS"]
recm = {}
maxerr = 0.0
for (N, rho) in CELLS:
    dmax, dmean = [], []
    for s in SEEDS40:
        row = lf[(N, rho)][s]
        for m in ("pdws", "dws0"):
            U = np.array(row["U"][m])
            maxerr = max(maxerr, abs(0.5 * U.mean() + 0.5 * U.max() - row["J"][m]))
        Up, U0 = np.array(row["U"]["pdws"]), np.array(row["U"]["dws0"])
        dmax.append(U0.max() - Up.max())
        dmean.append(U0.mean() - Up.mean())
    dmax, dmean = np.array(dmax), np.array(dmean)
    lo, hi = int((dmax > 1e-12).sum()), int((dmax < -1e-12).sum())
    mlo = int((dmean > 1e-12).sum())
    recm[cell_key(N, rho)] = dict(dUmax=float(dmax.mean()), lower=lo, higher=hi, dUmean=float(dmean.mean()), lower_mean=mlo)
    r1.append(sgn(100 * dmax.mean(), 2))
    r2.append("%d / %d" % (lo, hi))
    r3.append(sgn(100 * dmean.mean(), 2))
    r4.append("%d" % mlo)
assert maxerr < 1e-12, maxerr
for rr in (r1, r2, r3, r4):
    body.append(" & ".join(rr) + " \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Linear-Rectifier Reference: Post-Unblinding Descriptive Decomposition of the Backlog Variant Minus P-DWS Into "
      "Maximum and Mean Outage (pp: Percentage Points; Positive: P-DWS Lower; 40 Seeds per Cell)", "tab:s-lindecomp", body,
      size="\\scriptsize")
write_tex("tab_s_lindecomp.tex", L)
num["linear_decomp"] = recm

# ===================== (c) same-information and ablation arms =====================
abl = by_cell(raw("M1_abl"), "A")
ARMS = [("greedy_s", "FF1"), ("soc02_s", "FF1"), ("xu_all_s", "FF1"), ("fluid_rs_s", "FF1"),
        ("pdws_nospill", None), ("pdws_nomem", "FF2"), ("pdws_sq", "FF2"), ("pdws_eLin", "FF2"),
        ("rec_clip", None), ("rec_fix", None), ("s1_untuned", None)]
body = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{1.75in}" + "c" * 8 + "@{}}", "\\toprule",
        "Arm & " + " & ".join(chead(N, r) for (N, r) in CELLS) + " \\\\", "\\midrule"]
row = ["P-DWS"] + ["\\textbf{%s}" % f4(D["M1_meanJ"][cell_key(N, r)]["pdws"]) for (N, r) in CELLS]
body.append(" & ".join(row) + " \\\\")
body.append("\\midrule")
recc = {}
for m, fam in ARMS:
    row = [method_name(m) + ("" if fam or m == "pdws_nospill" else "$^{\\dagger}$")]
    for (N, rho) in CELLS:
        ck = cell_key(N, rho)
        v = mean_cell(abl, N, rho, m, SEEDS40)
        check_close(v, D["M1abl_meanJ"][ck][m], "abl %s %s" % (ck, m))
        recc.setdefault(ck, {})[m] = v
        cell = f4(v)
        if fam:
            cell += "\\," + sym(fam, "pdws>%s|%s" % (m, ck))
        row.append(cell)
    body.append(" & ".join(row) + " \\\\")
    if m in ("fluid_rs_s", "pdws_eLin"):
        body.append("\\midrule")
row = [method_name("fluid_default") + "$^{\\dagger}$"]
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    v = mean_cell(fast, N, rho, "fluid_default", SEEDS40)
    check_close(v, D["M1_meanJ"][ck]["fluid_default"], "fluid_default %s" % ck)
    recc[ck]["fluid_default"] = v
    row.append(f4(v))
body.append(" & ".join(row) + " \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Same-Information Arms, Structural Ablations, and Descriptive Arms: Mean $J$ per Cell (Columns: "
      "$N/\\rho_{\\mathrm{net}}$; Measured Rectifier; 40 Test Seeds). Marker: Tier of P-DWS Versus That Arm; "
      "P-DWS w/o Spillover Is Tested Only Against the 12 Comparison Methods (Table~\\ref{tab:s-alltests}); "
      "$^{\\dagger}$Descriptive Arm, Not Tested", "tab:s-ablation", body, size="\\scriptsize")
write_tex("tab_s_ablation.tex", L)
num["ablation"] = recc

# ===================== (d)+(f) rectifier, sensing and hardware conditions =====================
def level_means(spec, lab, base=None):
    c = by_cell(raw(spec) if base is None else base, lab)
    return {m: float(np.mean([c[(N, r)][s]["J"][m] for (N, r) in CELLS for s in SEEDS20])) for m in CORE}


zero1 = level_means("M1_fast", "A")
for m in CORE:
    check_close(zero1[m], D["R21"]["zero"]["meanJ"][m], "zero1 %s" % m)
GROUPS = [
    ("Rectifier sensitivity", "M1B", "FM1B", ["yuB", "stress"]),
    ("Position error", "R21", "FR21", ["pos0.02", "pos0.05", "pos0.2"]),
    ("Spillover threshold", "R22", "FR22", ["es0.001_st0", "es0.01_st0", "es0.03_st0", "es0.1_st0",
                                           "es0.001_same", "es0.03_same", "es0.1_same"]),
    ("Array hardware errors", "R23", "FR23", ["ph5", "ph10", "ph20", "fail5", "fail10"]),
    ("Slot length", "R26", "FR26", ["dt0.5", "dt2", "dt5"]),
    ("Receiver gain mismatch", "R27", "FR27", ["gerr1", "gerr3"]),
    ("Time-varying Rician fading", "R28", "FR28", ["rice5.5", "rice3.2", "rice-4.3"]),
]


def level_table(groups, zero, zero_label, caption, label, fname):
    body = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{1.9in}" + "c" * 5 + "@{}}", "\\toprule",
            "Level & " + " & ".join(method_name(m) if m != "dws0" else "Backlog variant" for m in CORE) + " \\\\",
            "\\midrule",
            zero_label + " & " + " & ".join(f4(zero[m]) for m in CORE) + " \\\\"]
    rec = {}
    for gname, spec, fam, levels in groups:
        rows = raw(spec)
        body.append("\\midrule")
        body.append("\\multicolumn{6}{@{}l}{\\emph{%s}}\\\\" % gname)
        for lab in levels:
            mm = level_means(spec, lab, base=rows)
            for m in CORE:
                check_close(mm[m], D[spec][lab][m]["meanJ"], "%s %s %s" % (spec, lab, m))
                check_close(mm[m] - zero[m], D[spec][lab][m]["dJ"], "%s %s %s dJ" % (spec, lab, m), tol=1e-9)
            cells = []
            for m in CORE:
                c = f4(mm[m])
                if m != "pdws":
                    c += "\\," + sym(fam, "%s|pdws>%s" % (lab, m))
                cells.append("\\makecell{%s\\\\(%s)}" % (c, sgn(mm[m] - zero[m])))
            body.append(cap(level_name(lab)) + " & " + " & ".join(cells) + " \\\\")
            rec["%s|%s" % (spec, lab)] = dict(meanJ=mm, dJ={m: mm[m] - zero[m] for m in CORE},
                                              tiers={m: T(fam, "%s|pdws>%s" % (lab, m))["tier"] for m in CORE if m != "pdws"})
    body += ["\\bottomrule", "\\end{tabular}"]
    L = []
    table(L, caption, label, body, size="\\scriptsize")
    write_tex(fname, L)
    return rec


num["conditions"] = level_table(
    GROUPS, zero1, "Nominal",
    "Rectifier, Sensing, and Hardware Conditions: Mean $J$ of the Five Core Methods (160 Runs per Level: 20 Test Seeds "
    "$\\times$ Eight Cells) and, in Parentheses, the Change From the Nominal Main Model of the Same Seeds. Marker: Tier of "
    "P-DWS Versus That Method (Seed-Level Units)", "tab:s-conditions", "tab_s_conditions.tex")

# ===================== (e) threshold nodes and observation layer scan =====================
zero2 = level_means("M2", "thr_obs")
for m in CORE:
    check_close(zero2[m], D["M2s"]["zero"]["meanJ"][m], "zero2 %s" % m)
M2LEV = ["trueobs", "per1", "per10", "delay5", "loss20", "erep05", "hold", "rejoin300", "rst0", "rst10",
         "thr5", "thr15", "thr33"]
num["thr_scan"] = level_table(
    [("One-factor variations", "M2s", "FM2s", M2LEV)], zero2, "Nominal",
    "Threshold Nodes With the Observation Layer, 13 One-Factor Variations: Mean $J$ of the Five Core Methods (160 Runs per "
    "Level) and, in Parentheses, the Change From the Nominal Threshold-Node Setting of the Same Seeds. Marker: Tier of "
    "P-DWS Versus That Method", "tab:s-thrscan", "tab_s_thrscan.tex")

# ===================== (g) scale =====================
FR = mainnum("fig_scale_numbers.json")
grid = {}
for r in raw("R24"):
    grid.setdefault((r["N"], r["K"]), {})[(r["seed"], float(r["rho_net"]))] = r["J"]
for rho in (1.0, 1.2):
    for s in SEEDS20:
        grid.setdefault((9, 20), {})[(s, rho)] = fast[(9, rho)][s]["J"]
Ks = {4: [6, 9, 12, 16], 9: [14, 20, 27, 36], 16: [24, 35, 48, 64], 25: [38, 55, 75, 100]}
body = ["\\begin{tabular}{@{}c" + "c" * 5 + "cc@{}}", "\\toprule",
        "$(N,K)$ & " + " & ".join(method_name(m) if m != "dws0" else "Backlog variant" for m in CORE) +
        " & Best external & $r$ vs best \\\\", "\\midrule"]
recg = {}
for N in (4, 9, 16, 25):
    for K in Ks[N]:
        g = grid[(N, K)]
        keys = [(s, rho) for rho in (1.0, 1.2) for s in SEEDS20]
        mean = {m: float(np.mean([g[k][m] for k in keys])) for m in CORE}
        for m in CORE:
            check_close(mean[m], D["R24"]["N%dK%d" % (N, K)][m], "R24 %d %d %s" % (N, K, m))
        ext = min(EXT3, key=lambda m: mean[m])
        rr = rel_reduction([g[k]["pdws"] for k in keys], [g[k][ext] for k in keys])
        check_close(rr, FR["R24"]["N%dK%d" % (N, K)]["r_vs_best_ext"], "R24 r %d %d" % (N, K))
        assert ext == FR["R24"]["N%dK%d" % (N, K)]["best_ext"]
        cells = []
        for m in CORE:
            c = f4(mean[m])
            if m != "pdws":
                c += "\\," + sym("FR24", "N%dK%d|pdws>%s" % (N, K, m))
            cells.append(c)
        body.append("(%d, %d)%s & " % (N, K, "$^{*}$" if N == 9 else "") + " & ".join(cells) +
                    " & %s & %.1f\\%% \\\\" % (method_name(ext), 100 * rr))
        recg["N%dK%d" % (N, K)] = dict(meanJ=mean, best_ext=ext, r=rr)
    if N != 25:
        body.append("\\midrule")
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Scale: Mean $J$ of the Five Core Methods for 16 $(N,K)$ Combinations (Pooled Over $\\rho_{\\mathrm{net}}\\in\\{1.0,1.2\\}$, "
      "20 Test Seeds Each), Best External Core Comparison Method, and Relative Reduction $r$ of P-DWS Against It. Marker: Tier of P-DWS "
      "Versus That Method ($^{*}$Different Transmitter Spacing; $(9,20)$ Uses the Instances of the Main Comparison)",
      "tab:s-scale", body, size="\\scriptsize")
write_tex("tab_s_scale.tex", L)
num["scale"] = recg

# ===================== (h) objective weight =====================
L1rows = raw("L1")
labs = {0.0: "lam0", 0.25: "lam0.25", 0.75: "lam0.75", 1.0: "lam1"}
toks = {0.0: "λ0", 0.25: "λ0.25", 0.75: "λ0.75", 1.0: "λ1"}
LCOL = ["pdws_lam", "pdws05", "dws0", "greedy", "soc02", "fluid_rs"]
body = ["\\begin{tabular}{@{}c" + "c" * 6 + "@{}}", "\\toprule",
        "$\\lambda$ & P-DWS($\\lambda$) & P-DWS(0.5) & Backlog variant & Greedy & SoC-0.2 & Fluid-RS \\\\", "\\midrule"]
rech = {}
for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
    vals = {}
    for m in ["pdws05", "dws0", "greedy", "soc02", "fluid_rs"]:
        mm = "pdws" if m == "pdws05" else m
        v = []
        for (N, rho) in CELLS:
            for s in SEEDS40:
                U = np.array(fast[(N, rho)][s]["U"][mm])
                v.append((1 - lam) * U.mean() + lam * U.max())
        vals[m] = float(np.mean(v))
    if lam == 0.5:
        vals["pdws_lam"] = vals["pdws05"]
        for m in vals:
            check_close(vals[m], FR["L1"]["0.5"][m], "L1 0.5 %s" % m)
    else:
        c = by_cell(L1rows, labs[lam])
        vals["pdws_lam"] = float(np.mean([c[(N, rho)][s]["J"]["pdws"] for (N, rho) in CELLS for s in SEEDS40]))
        for m in vals:
            check_close(vals[m], D["L1"]["%s" % lam][m], "L1 %s %s" % (lam, m))
    cells = []
    for m in LCOL:
        c = f4(vals[m])
        if lam != 0.5 and m in ("dws0", "greedy", "soc02", "fluid_rs"):
            c += "\\," + sym("FL1", "%s|pdws>%s" % (toks[lam], m))
        if lam != 0.5 and m == "pdws05":
            c += "\\," + sym("FL1b", "%s|pdws(λ)>pdws(0.5)" % toks[lam])
        cells.append(c)
    body.append("%g & " % lam + " & ".join(cells) + " \\\\")
    rech[str(lam)] = vals
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Objective Weight: Mean $J_\\lambda$ Over the Eight Cells (40 Test Seeds). P-DWS($\\lambda$) Uses the Evaluation "
      "$\\lambda$ in the Rule; P-DWS(0.5) and the Comparison Methods Are Rescored From the Outage Vectors of the Main Comparison. "
      "Marker: Tier of P-DWS($\\lambda$) Versus That Method ($\\lambda=0.5$: Same Runs, Not Tested)", "tab:s-lambda", body,
      size="\\scriptsize")
write_tex("tab_s_lambda.tex", L)
num["lambda"] = rech

# ===================== (i) storage scan =====================
Cs = [150, 300, 600, 1200, 2400]
CM = ["pdws", "pdws_Vc", "dws0", "greedy"]
LB = {}
lpst = []
for r in raw("C1_LP"):
    c = int(r["label"].split("_")[0][1:])
    for k, v in r["res"].items():
        lpst.append((c, r["seed"], k, v["status"], v["obj"] is not None))
    LB[(c, r["seed"])] = r["res"]["exact:lp"]["obj"]
assert len(LB) == 50 and all(st == 0 and ok for (_, _, _, st, ok) in lpst), lpst
n_lp = len(lpst)
seedsLP = list(range(81000, 81010))
body = ["\\begin{tabular}{@{}cc" + "c" * 4 + "c" * 4 + "@{}}", "\\toprule",
        " & & \\multicolumn{4}{c}{Mean $J$ (160 runs)} & \\multicolumn{4}{c}{Mean $J-\\mathrm{LB}$ (10 LP instances)} \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
        "Rectifier & $C/\\ell$ (s) & P-DWS & P-DWS, $V\\propto C$ & Backlog & Greedy & P-DWS & P-DWS, $V\\propto C$ & Backlog & Greedy \\\\",
        "\\midrule"]
reci = {}
for rect, rname in (("lin", "Linear"), ("A", "Measured")):
    for c in Cs:
        rows = raw("C1_c%d" % c)
        cc = by_cell(rows, "c%d_%s" % (c, rect))
        mean = {m: float(np.mean([cc[(N, r)][s]["J"][m] for (N, r) in CELLS for s in SEEDS20])) for m in CM}
        for m in CM:
            check_close(mean[m], D["C1_meanJ"]["%s|c%d" % (rect, c)][m], "C1 %s %d %s" % (rect, c, m))
        cells = []
        for m in CM:
            v = f4(mean[m])
            if m in ("pdws", "pdws_Vc"):
                key = "%s|c%d|%s>dws0" % (rect, c, m)
                if ("FC1", key) in ALL:
                    v += "\\," + sym("FC1", key)
            cells.append(v)
        gl = {}
        if rect == "lin":
            for m in CM:
                g = [cc[(9, 1.2)][s]["J"][m] - LB[(c, s)] for s in seedsLP]
                check_close(float(np.mean(g)), D["C1_LP"]["by_C"][str(c)][m]["mean"], "C1 J-LB %d %s" % (c, m))
                gl[m] = float(np.mean(g))
            cells += [f4(gl[m]) for m in CM]
        else:
            cells += ["--"] * 4
        body.append("%s & %d & " % (rname, c) + " & ".join(cells) + " \\\\")
        reci["%s|%d" % (rect, c)] = dict(meanJ=mean, J_LB=gl)
    if rect == "lin":
        body.append("\\midrule")
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Storage Scan: Mean $J$ Over Eight Cells $\\times$ 20 Test Seeds, and Mean $J-\\mathrm{LB}$ on the Ten Linear-Rectifier "
      "LP Instances ($N=9$, $\\rho_{\\mathrm{net}}=1.2$; All %d LP Solves Terminated Optimally). The Two Arms Coincide at "
      "$C/\\ell=300$\\,s. Marker: Tier of the P-DWS Arm Versus the Backlog Variant" % n_lp, "tab:s-storage", body,
      size="\\scriptsize")
write_tex("tab_s_storage.tex", L)
num["storage"] = reci
num["storage_lp_solves"] = n_lp

# ===================== (j) small instances =====================
meth = {(r["seed"], float(r["rho_net"])): r for r in load_jsonl(os.path.join(REV, "R25_methods.jsonl"))}
with open(os.path.join(REV, "R25_rev1_1_results.json")) as f:
    R25 = json.load(f)
mil = {(r["seed"], float(r["rho_net"])): r for r in raw("R25")}
rowsR = {(r["seed"], float(r["rho"])): r for r in R25["rows"]}
assert set(mil) == set(rowsR) == set(meth) and len(meth) == 20
body = ["\\begin{tabular}{@{}cc" + "cccc" + "c" * 5 + "@{}}", "\\toprule",
        " & & & & & & \\multicolumn{5}{c}{$J-\\mathrm{LB}$} \\\\", "\\cmidrule(lr){7-11}",
        "$\\rho_{\\mathrm{net}}$ & Seed & UB & LB & Gap (\\%) & MILP status & P-DWS & Backlog & Greedy & SoC-0.2 & Fluid-RS \\\\",
        "\\midrule"]
recj = []
for k in sorted(meth, key=lambda x: (x[1], x[0])):
    m, rr, r = mil[k]["res"], rowsR[k], meth[k]
    ub = m["exact:milp"]["obj"]
    lb = max(m["exact:milp"]["bound"], m["exact:lp"]["obj"])
    check_close(ub, rr["UB"], "R25 UB %s" % (k,))
    check_close(lb, rr["LB"], "R25 LB %s" % (k,))
    gap = None if ub == 0 else (ub - lb) / ub
    if gap is None:
        assert rr["gap"] is None
    else:
        check_close(gap, rr["gap"], "R25 gap %s" % (k,), tol=1e-9)
    st = "optimal" if m["exact:milp"]["status"] == 0 else "time limit"
    assert (st == "optimal") == bool(rr["proven"])
    jl = {mm: r["J"][mm] - lb for mm in CORE}
    for mm in CORE:
        check_close(jl[mm], rr["J_LB"][mm], "R25 J-LB %s %s" % (k, mm), tol=1e-9)
    body.append("%.1f & %d & %s & %s & %s & %s & " % (k[1], k[0], f4(ub), f4(lb), "--" if gap is None else "%.3f" % (100 * gap), st)
                + " & ".join(f4(jl[mm]) for mm in CORE) + " \\\\")
    recj.append(dict(seed=k[0], rho=k[1], UB=ub, LB=lb, gap=gap, status=st, J_LB=jl))
med = {mm: statistics.median([x["J_LB"][mm] for x in recj]) for mm in CORE}
for mm in CORE:
    check_close(med[mm], R25["summary"][mm]["J_LB"]["median"], "R25 median %s" % mm, tol=1e-9)
body.append("\\midrule")
body.append("\\multicolumn{6}{@{}l}{Median over the 20 instances} & " + " & ".join(f4(med[mm]) for mm in CORE) + " \\\\")
body.append("\\multicolumn{6}{@{}l}{Instances with $J-\\mathrm{LB}\\le0.01$} & " +
            " & ".join("%d/20" % sum(x["J_LB"][mm] <= 0.01 for x in recj) for mm in CORE) + " \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Small Instances ($N=4$, $K=8$, $T=T_{\\mathrm s}=600$\\,s, Linear Rectifier): Clairvoyant MILP Upper Bound UB, "
      "Lower Bound LB (Larger of the MILP Dual Bound and the LP Value), Relative Gap, and $J-\\mathrm{LB}$ of the Five Online "
      "Methods. The Online Methods Were Run After Unblinding Under the Revised Preregistration; Gap Undefined (--) Where the "
      "Optimum Is $J=0$", "tab:s-small", body, size="\\scriptsize")
write_tex("tab_s_small.tex", L)
num["small"] = recj

# ===================== (k) pathwise checks of Proposition 1 =====================
with open(os.path.join(UNB, "prop2_diagnostics.json")) as f:
    P2 = json.load(f)
EXPN = {"M1_fast": "Main comparison", "M1L_fast": "Linear-rectifier reference", "M1_abl": "Ablation arms",
        "M1B": "Rectifier sensitivity", "M2": "Threshold nodes, observation layer",
        "M2s": "Threshold and observation scan", "R21": "Position error", "R22": "Spillover threshold",
        "R23": "Array hardware errors", "R24": "Scale", "R26": "Slot length", "R27": "Receiver gain mismatch",
        "R28": "Rician fading", "L1": "Objective weight"}
ORDER = ["M1_fast", "M1L_fast", "M1_abl", "M1B", "M2", "M2s", "R21", "R22", "R23", "R24", "R26", "R27", "R28", "L1",
         "C1_c150", "C1_c300", "C1_c600", "C1_c1200", "C1_c2400"]
body = ["\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.5in}rrrrc@{}}", "\\toprule",
        "Experiment: arm & Runs & \\makecell{Shadow no-\\\\truncation\\\\violations} & \\makecell{Physical\\\\storage above\\\\threshold\\\\(node-s)} & "
        "\\makecell{Runs over\\\\step bound\\\\of $\\vartheta$} & \\makecell{Max.\\ step /\\\\bound} \\\\", "\\midrule"]
keys = sorted(P2, key=lambda k: (ORDER.index(k.split("|")[0]), k))
assert len(keys) == len(P2) == 30
tot = dict(runs=0, viol=0, vp=0, dth=0)
reck = {}
for k in keys:
    e, arm = k.split("|")
    v = P2[k]
    ename = EXPN[e] if e in EXPN else "Storage scan, $C/\\ell=%s$\\,s" % e.split("_c")[1]
    assert len(v["kap"]) == 1
    body.append("%s: %s & %d & %d & %s & %d & %.4f / %.4f \\\\" % (
        ename, method_name(arm), v["runs"], v["viol"], "{:,}".format(v["vp"]).replace(",", "{,}"), v["dth_over_kappa_runs"],
        v["dth"], v["kap"][0]))
    tot["runs"] += v["runs"]; tot["viol"] += v["viol"]; tot["vp"] += v["vp"]; tot["dth"] += v["dth_over_kappa_runs"]
    reck[k] = dict(runs=v["runs"], viol=v["viol"], vp=v["vp"], dth_over=v["dth_over_kappa_runs"], dth=v["dth"], kap=v["kap"][0])
assert tot == dict(runs=14360, viol=0, vp=10808835, dth=279), tot
assert P2["M2s|pdws"]["runs"] == 2080 and P2["M2s|pdws"]["dth_over_kappa_runs"] == 279
body.append("\\midrule")
body.append("Total & %s & %d & %s & %d & \\\\" % ("{:,}".format(tot["runs"]).replace(",", "{,}"), tot["viol"], "{:,}".format(tot["vp"]).replace(",", "{,}"), tot["dth"]))
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Pathwise Checks of Proposition~1 in All Runs of P-DWS and Its Arms. Shadow No-Truncation: Item (iv); Physical "
      "Storage Above $C_k+d_k-\\bar e_k$ at Positive-Weight Nodes Is Allowed by the Proposition; Step Bound of $\\vartheta$: "
      "Item (iii), Checked After Unblinding (Its Premise Fails for Threshold Nodes With the Observation Layer)",
      "tab:s-propcheck", body, size="\\scriptsize")
write_tex("tab_s_propcheck.tex", L)
num["propcheck"] = dict(rows=reck, total=tot)

# ===================== (l) compute time =====================
TN = mainnum("text_numbers.json")["run_time"]
TM_METH = ["pdws", "dws0", "dws0_nospill"] + BASE12
body = ["\\begin{tabular}{@{}lrr@{}}", "\\toprule", "Method & $N=9$, $K=20$ & $N=16$, $K=40$ \\\\", "\\midrule"]
recl = {}
for m in TM_METH:
    cells = []
    for N in (9, 16):
        if m in ("greedy_pred", "haste_fn1"):
            v = [r["sec"][m] for r in raw("M1_slow") if r["N"] == N and m in r["sec"]]
            assert len(v) == 160
        else:
            v = [fast[(N, rho)][s]["sec"][m] for rho in (0.9, 1.0, 1.1, 1.2) for s in SEEDS40]
        ms = float(np.median(v)) / 3910 * 1000
        if "N%d|%s" % (N, m) in TN:
            check_close(ms, TN["N%d|%s" % (N, m)]["median_ms_per_slot"], "time %d %s" % (N, m))
        recl["N%d|%s" % (N, m)] = ms
        cells.append("%.1f" % ms)
    body.append(method_name(m) + " & " + " & ".join(cells) + " \\\\")
    if m == "dws0_nospill":
        body.append("\\midrule")
body += ["\\bottomrule", "\\end{tabular}"]
L = []
table(L, "Median Wall-Clock Time per Simulated Slot (ms), Including Simulator Overhead, Over the 160 Runs of the Main "
      "Comparison per Network Size (Single Thread)", "tab:s-time", body, size="\\footnotesize")
write_tex("tab_s_time.tex", L)
num["time_ms_per_slot"] = recl
assert "%.1f" % recl["N9|pdws"] == "1.9" and "%.1f" % recl["N16|pdws"] == "9.9"
assert "%.1f" % recl["N9|dws0"] == "1.8" and "%.1f" % recl["N16|dws0"] == "9.8"

dump("supp_cells_numbers.json", num)
print("ok", len(num), "tables")
