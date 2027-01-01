"""Supplement: tables of the second supplementary comparison (three comparison methods that count spillover and are
retuned). Everything is recomputed from the raw jsonl (results/addendum_F/out, results/probe_spillover); the p-values of the 96
earlier supplementary tests enter the joint Holm correction from results/addendum_E/report. The results are asserted equal to
the frozen summary results/addendum_F/report/F.json."""
from scipy.stats import wilcoxon
from supp_common import *
import numpy as np

AF = os.path.join(ROOT, "results", "addendum_F")
ON = [("soc02", "SoC-0.2"), ("greedy", "Greedy"), ("gpred", "Greedy-P")]
SIX = [c for c in CELLS if c[1] >= 1.0]
FJ = json.load(open(os.path.join(AF, "report", "F.json")))
HEAD = " & ".join("%d/%.1f" % c for c in CELLS)
CP = [tuple(c) for c in CELLS]


def load(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def Jof(u):
    return .5 * float(np.mean(u)) + .5 * float(max(u))


def e(x):
    if x >= 0.9995:
        return "1"
    m, ex = ("%.1e" % x).split("e")
    return "%se%s" % (m, ("%d" % int(ex)).replace("-", "$-$"))


def ci(c, nd=4):
    return "[%s, %s]" % (sgn(c[0], nd), sgn(c[1], nd))


def pc(x, nd=1):
    return ("%%.%df" % nd % (100 * x)).replace("-", "$-$")


def rr(x, c, nd=1):
    return "%s [%s, %s]" % (pc(x, nd), pc(c[0], nd), pc(c[1], nd))


def table(name, caption, label, body, size="\\scriptsize", sep="3pt"):
    write_tex(name, ["\\begin{table}[!htbp]", "\\centering", "\\caption{%s}" % caption, "\\label{%s}" % label, size,
                     "\\setlength{\\tabcolsep}{%s}" % sep] + body + ["\\end{table}"])


# ---------------------------------------------------------------- selection
def sel(name, n):
    R = load(os.path.join(AF, "out", name + ".jsonl"))
    assert len(R) == 60 and all(not r["err"] for r in R)
    kw = {a[0]: a[2] for a in R[0]["arms"]}
    assert len(kw) == n
    S = {i: sum(np.mean([Jof(r["U"][i]) for r in R if (r["N"], r["rho_net"]) == c]) for c in SIX) for i in kw}
    lo = min(S.values())
    return kw, S, sorted(i for i in S if S[i] <= 1.001 * lo)[0]


def key(d):
    return tuple(sorted(d.items()))


KS, SS, s1 = sel("F_tune_soc", 58)
KG, SG, s2 = sel("F_tune_greedy", 70)
KQ, SQ, s3 = sel("F_tune_gpred", 66)
assert (s1, s2, s3) == ("S37", "G18", "Q02")
for m, S in (("soc02", SS), ("greedy", SG), ("gpred", SQ)):
    assert max(abs(S[i] - v) for i, v in json.load(open(os.path.join(AF, "params", "F_select.json")))["S_table"][m].items()) < 1e-12
CAP0 = "Relative Change $R$ of the Summed Mean $J$ Against the Default With Spillover (\\%; Development Seeds 91000--91009, Linear Rectifier, Six Settings With $\\rhonet\\ge1.0$, 60 Instances per Configuration)"


def cell(K, S, d0, s, **kw):
    i = {key(v): k for k, v in K.items()}.get(key(kw))
    if i is None:
        return ""
    t = sgn(100 * (S[i] / S[d0] - 1), 1)
    return "\\textbf{%s}" % t if i == s else t + "$^\\ast$" if i == d0 else t


cnt = 0
b = ["\\begin{tabular}{lcccccccc}", "\\toprule",
     " & \\multicolumn{4}{c}{absorbed energy in J} & \\multicolumn{4}{c}{in seconds of own load}\\\\",
     "Band & $q{=}0$ & $q{=}1$ & $q{=}2$ & $q{=}4$ & $q{=}0$ & $q{=}1$ & $q{=}2$ & $q{=}4$\\\\", "\\midrule"]
for band in (0, .05, .1, .2, .3, .5, .7, 1.0):
    L = [cell(KS, SS, "S19", s1, band=band, q=q, norm=n) for n in ("abs", "load") for q in (0, 1, 2, 4)]
    cnt += sum(x != "" for x in L)
    b.append("%g & " % band + " & ".join(L) + " \\\\")
assert cnt == 58
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuneF_soc.tex", "SoC-0.2 With Spillover, Tuning Grid: " + CAP0 + ". Bold: Selected; $^\\ast$: Default", "tab:s-tuneF-soc", b, "\\footnotesize")

cnt = 0
b = ["\\begin{tabular}{llcccccccccc}", "\\toprule",
     " & & \\multicolumn{5}{c}{absorbed energy in J} & \\multicolumn{5}{c}{in seconds of own load}\\\\",
     "Urgency & & $p{=}0.5$ & $p{=}1$ & $p{=}2$ & $p{=}4$ & $p{=}8$ & $p{=}0.5$ & $p{=}1$ & $p{=}2$ & $p{=}4$ & $p{=}8$\\\\", "\\midrule"]
PP = (.5, 1, 2, 4, 8)
for k, h0 in enumerate((1, 3, 10, 30, 100, 300, 1000)):
    L = [cell(KG, SG, "G02", s2, form="pow", h0=float(h0), p=p, norm=n, spill_aware=True) for n in ("abs", "load") for p in PP]
    cnt += sum(x != "" for x in L)
    b.append(("$(1+h/h_0)^{-p}$" if k == 0 else "") + " & $h_0{=}%d$~s & " % h0 + " & ".join(L) + " \\\\")

SP = dict(spill_aware=True)
L = [x for n in ("abs", "load") for x in ([""] + [cell(KG, SG, "G02", s2, form="lin", p=p, norm=n, **SP) for p in (1, 2, 4)] + [""])]
cnt += sum(x != "" for x in L)
b.append("$(1-\\mathrm{SoC})^p$ & & " + " & ".join(L) + " \\\\")
b.append("\\midrule")
b.append(" & & \\multicolumn{5}{c}{absorbed energy in J} & \\multicolumn{5}{c}{in seconds of own load}\\\\")
for k, tau in enumerate((10, 30, 100, 300, 1000)):
    L = [cell(KG, SG, "G02", s2, form="exp", tau_u=float(tau), norm=n, **SP) for n in ("abs", "load")]
    cnt += sum(x != "" for x in L)
    b.append(("$\\exp(-h/\\tau_h)$" if k == 0 else "") + " & $\\tau_h{=}%d$~s & \\multicolumn{5}{c}{%s} & \\multicolumn{5}{c}{%s} \\\\" % (tau, *L))
assert cnt == 70
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuneF_greedy.tex", "Greedy With Spillover, Tuning Grid: $R$ in \\% as in Table~\\ref{tab:s-tuneF-soc} ($h$: Seconds of Load the Node's Storage Still Covers; Blank: Not in the Grid). Bold: Selected, Not at a Grid End; $^\\ast$: Default",
      "tab:s-tuneF-greedy", b)

cnt = 0
US = ("U1", "U2", "U3", "U4", "U5")
b = ["\\begin{tabular}{@{}llrcccccccccc@{}}", "\\toprule",
     " & & & \\multicolumn{5}{c}{form D (direct power)} & \\multicolumn{5}{c}{form B (power of the beam)}\\\\",
     "Energy & $H$ & $a$ & " + " & ".join(["$u_1$", "$u_2$", "$u_3$", "$u_4$", "$u_5$"] * 2) + "\\\\", "\\midrule"]
last = None
for n, H, A in (("abs", 30, (.25, .5, 1)), ("abs", 60, (.25, .5, 1, 2)), ("abs", 300, (.25, .5, 1)), ("load", 60, (.25, .5, 1))):
    for q, a in enumerate(A):
        L = [cell(KQ, SQ, "Q27", s3, H=H, a=a, u=u, R=R, norm=n) for R in "DB" for u in US]
        L = [x + "$^\\ast$" if k == 5 and x else x for k, x in enumerate(L)]
        cnt += sum(x != "" for x in L)
        b.append("%s & %s & %g & " % ({"abs": "J", "load": "s"}[n] if n != last else "", "%d~s" % H if q == 0 else "", a) + " & ".join(L) + " \\\\")
        last = n
assert cnt == 66
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuneF_gpred.tex", "Greedy-P With Spillover, Tuning Grid: $R$ in \\% as in Table~\\ref{tab:s-tuneF-soc}, Against the Default of Form D ($H$: Prediction Window; $a$: Exponent of the Ratio of Current to Predicted Power; $u_1$--$u_5$: $(1+h)^{-1}$, $(1+h/30)^{-1}$, $(1+h/100)^{-2}$, $1-\\mathrm{SoC}$, $(1+h/300)^{-4}$; Energy in J or in Seconds of Own Load; Blank: Not in the Grid). Bold: Selected, at the Grid Ends $H=30$~s and $a=0.25$; $^\\ast$: Defaults of the Two Forms",
      "tab:s-tuneF-gpred", b, sep="2.5pt")

# ---------------------------------------------------------------- confirmation
R = load(os.path.join(AF, "out", "F_confirm.jsonl"))
assert len(R) == 160


def Sc(arm, lab):
    return sum(np.mean([Jof(r["U"][arm]) for r in R if (r["N"], r["rho_net"], r["label"]) == (*c, lab)]) for c in SIX)


b = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule", "Method & Version & linear & measured & total\\\\", "\\midrule"]
for k, (m, nm) in enumerate(ON):
    if k:
        b.append("\\midrule")
    V = [("Default, with spillover", m + "_def")] if m != "gpred" else [("Default, form D", "gpred_defD"), ("Default, form B", "gpred_defB")]
    V += [("Tuned earlier, without spillover", m + "_ns"), ("Selected here, with spillover (adopted)", m + "_sel")]
    tot = {a: Sc(a, "lin") + Sc(a, "A") for _, a in V}
    assert min(tot, key=tot.get) == m + "_sel"
    for q, (lab, a) in enumerate(V):
        t = "%.4f & %.4f & %.4f" % (Sc(a, "lin"), Sc(a, "A"), tot[a])
        b.append((nm if q == 0 else "") + " & " + lab + " & " + (" & ".join("\\textbf{%s}" % x for x in t.split(" & ")) if a.endswith("_sel") else t) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tuneF_confirm.tex", "Confirmation (Seeds 91010--91019, Both Rectifiers): Sum of the Mean $J$ of the Six Settings With $\\rhonet\\ge1.0$ for Each Version. The Version With the Lowest Total Is Adopted (Bold)",
      "tab:s-tuneF-confirm", b, "\\footnotesize", "5pt")

# ---------------------------------------------------------------- formal
F = load(os.path.join(AF, "out", "F_formal.jsonl"))
assert len(F) == 640 and all(not r["err"] for r in F)
SEEDS = list(range(83000, 83080))
ARMS = list(F[0]["U"])
M = {a: np.full((80, 8), np.nan) for a in ARMS}
for r in F:
    for a in ARMS:
        M[a][SEEDS.index(r["seed"]), CP.index((r["N"], r["rho_net"]))] = Jof(r["U"][a])
assert not any(np.isnan(m).any() for m in M.values())
IX = np.random.default_rng(0).integers(0, 80, (10000, 80))


def q95(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def pv(d):
    d = np.where(np.abs(d) < 1e-12, 0, d)
    return float(wilcoxon(d, zero_method="wilcox", method="auto").pvalue) if d.any() else 1.


def hl(d):
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def holm(p):
    o = np.argsort(p, kind="stable")
    out, c = np.empty(len(p)), 0.
    for i, k in enumerate(o):
        c = max(c, min(1., (len(p) - i) * p[k]))
        out[k] = c
    return out


def tier(ph, m, h):
    if ph > .05:
        return "测不出差别"
    assert m * h > 0
    return ("胜" if m >= .01 else "小胜") if m > 0 else ("输" if m <= -.01 else "小输")


def red(x, o, ix):
    A, B = M[x][:, ix].sum(1), M[o][:, ix].sum(1)
    return 1 - A.sum() / B.sum(), q95(1 - A[IX].sum(1) / B[IX].sum(1))


T = []
for m, nm in ON:
    for q, c in enumerate(CP):
        d = M[m + "_adopt"][:, q] - M["pdws"][:, q]
        T.append(dict(o=m, nm=nm, c=c, q=q, mean=d.mean(), hl=hl(d), ci=q95(d[IX].mean(1)), p=pv(d),
                      wtl=(int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum()))))
E96 = json.load(open(os.path.join(ROOT, "results", "addendum_E", "report", "合并Holm.json")))
assert len(E96) == 96
h24, h120 = holm([t["p"] for t in T]), holm([t["p"] for t in E96] + [t["p"] for t in T])
FT = {(t["o"], t["N"], t["rho"]): t for t in FJ["tests"]}
for t, a, j in zip(T, h24, h120[96:]):
    t.update(ph=a, pj=j, tier=tier(a, t["mean"], t["hl"]))
    x = FT[(t["o"],) + t["c"]]
    assert abs(x["p"] - t["p"]) <= 1e-9 * t["p"] and abs(x["mean"] - t["mean"]) < 1e-12 and tuple(x["wtl"]) == t["wtl"]
    assert np.allclose(x["ci"], t["ci"], atol=1e-12) and x["tier"] == t["tier"] and abs(x["p_holm"] - a) <= 1e-9 * a
    assert (a <= .05) == (j <= .05)
b = ["\\begin{tabular}{@{}llcrrcrrrl@{}}", "\\toprule",
     "Adopted version & $N/\\rhonet$ & W/T/L & $\\bar d$ & HL & 95\\% CI & $p$ & $p_{\\mathrm H}$ & $p_{120}$ & Tier\\\\", "\\midrule"]
for t in T:
    if t["q"] == 0 and t["o"] != "soc02":
        b.append("\\midrule")
    b.append("%s & %d/%.1f & %d/%d/%d & %s & %s & %s & %s & %s & %s & %s\\,%s \\\\" % (
        t["nm"] if t["q"] == 0 else "", *t["c"], *t["wtl"], sgn(t["mean"], 5), sgn(t["hl"], 5), ci(t["ci"]), e(t["p"]), e(t["ph"]), e(t["pj"]),
        TSYM[t["tier"]], TIER_WORD[t["tier"]]))
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedF_tests.tex", "P-DWS Against the Adopted Versions, Which Count Spillover and Are Retuned (24 Tests; Seeds 83000--83079, 80 per Setting; Measured Rectifier; $\\bar d=\\bar J_{\\mathrm{method}}-\\bar J_{\\mathrm{P\\text{-}DWS}}$; $p_{\\mathrm H}$: Holm Within the Family; $p_{120}$: Holm Over the 24 and the 96 Earlier Supplementary Tests, Which Leaves Every Tier Unchanged)",
      "tab:s-tunedF-tests", b)

# ---------------------------------------------------------------- reductions
SC = [("Six settings, $\\rhonet\\ge1.0$", "ρ≥1.0 六格", [1, 2, 3, 5, 6, 7]), ("Four settings, $\\rhonet\\ge1.1$", "ρ≥1.1 四格", [2, 3, 6, 7]),
      ("Two settings, $\\rhonet=1.0$", "ρ=1.0 两格", [1, 5]), ("Two settings, $\\rhonet=0.9$", "ρ=0.9 两格", [0, 4])]
SC8 = SC + [("%d/%.1f" % c, "N%d ρ=%.1f" % c, [q]) for q, c in enumerate(CP)]
EST = {(x["cells"], x["o"]): x for x in FJ["estimates"]}
b = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Settings & SoC-0.2 & Greedy & Greedy-P\\\\", "\\midrule"]
for k, (lab, kk, ix) in enumerate(SC8):
    if k == 4:
        b.append("\\midrule")
    L = []
    for m, nm in ON:
        r, c = red("pdws", m + "_adopt", ix)
        x = EST[(kk, nm)]
        assert abs(x["r"] - r) < 1e-12 and np.allclose(x["ci"], c, atol=1e-12)
        L.append(rr(r, c, 2))
    b.append(lab + " & " + " & ".join(L) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedF_reduction.tex", "Relative Reduction $r$ of P-DWS Against the Adopted Versions (\\%, 95\\% Seed Bootstrap; Seeds 83000--83079; Not Tested). Greedy Is the Strongest of the Three Over the Six Settings, So Its Column Is Also the Comparison With the Strongest",
      "tab:s-tunedF-reduction", b, "\\footnotesize", "6pt")

# three versions side by side
OLD = {(r["o"], r["cells"]): r for r in json.load(open(os.path.join(ROOT, "results", "addendum_E", "report", "E2.json")))["describe"]["reduction"]}
b = ["\\begin{tabular}{@{}l*{9}{c}@{}}", "\\toprule", " & \\multicolumn{3}{c}{SoC-0.2} & \\multicolumn{3}{c}{Greedy} & \\multicolumn{3}{c}{Greedy-P}\\\\",
     "Settings & (a) & (b) & (c) & (a) & (b) & (c) & (a) & (b) & (c)\\\\", "\\midrule"]
for k, (lab, kk, ix) in enumerate([SC8[0], SC8[3]] + SC8[4:]):
    if k == 2:
        b.append("\\midrule")
    L = []
    for m, nm in ON:
        o = OLD[(nm, kk)]
        L += [pc(o["r_default"]), pc(o["r_adopt"]), pc(red("pdws", m + "_adopt", ix)[0])]
    b.append(lab + " & " + " & ".join(L) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedF_three.tex", "Relative Reduction $r$ of P-DWS (\\%) Against Three Versions of Each Method: (a)~Default Without Spillover and (b)~Tuned Without Spillover (Both on Seeds 82040--82079), (c)~Tuned With Spillover (Seeds 83000--83079)",
      "tab:s-tunedF-three", b, "\\footnotesize")

# The main-text table of the tuned methods (figs/tab_spill.tex) is written by mk_supp_addendum_G.py.

# ---------------------------------------------------------------- mean and maximum outage, weight lambda (post hoc)
OM = {(a, k): np.full((80, 8), np.nan) for a in ARMS for k in ("mean", "max")}
for r in F:
    for a in ARMS:
        i, j = SEEDS.index(r["seed"]), CP.index((r["N"], r["rho_net"]))
        OM[a, "mean"][i, j], OM[a, "max"][i, j] = np.mean(r["U"][a]), max(r["U"][a])
b = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", "Outage (\\%) & " + HEAD + "\\\\"]
for k, ttl in (("mean", "Mean outage"), ("max", "Maximum outage")):
    b.append("\\midrule \\multicolumn{9}{@{}l}{%s}\\\\" % ttl)
    for a, nm in [("pdws", "P-DWS"), ("dws0", "Backlog variant")] + [(m + "_adopt", nm + ", adopted") for m, nm in ON]:
        b.append(nm + " & " + " & ".join("%.2f" % (100 * OM[a, k][:, q].mean()) for q in range(8)) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}", "", "\\vspace{6pt}", "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
      "$r$ of P-DWS against & $\\lambda=0$ (mean only) & $\\lambda=0.25$ & $\\lambda=0.5$ & $\\lambda=0.75$ & $\\lambda=1$ (maximum only)\\\\"]
for ttl, ix in (("Six settings, $\\rhonet\\ge1.0$", [1, 2, 3, 5, 6, 7]), ("Two settings, $\\rhonet=1.2$", [3, 7])):
    b.append("\\midrule \\multicolumn{6}{@{}l}{%s}\\\\" % ttl)
    for a, nm in [(m + "_adopt", nm + ", adopted") for m, nm in ON] + [("dws0", "Backlog variant")]:
        L = []
        for l in (0, .25, .5, .75, 1):
            x, y = [((1 - l) * OM[z, "mean"] + l * OM[z, "max"])[:, ix].sum(1) for z in ("pdws", a)]
            L.append(rr(1 - x.sum() / y.sum(), q95(1 - x[IX].sum(1) / y[IX].sum(1))))
        b.append(nm + " & " + " & ".join(L) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedF_lambda.tex", "Post Hoc, Descriptive: Mean and Maximum Outage (\\%, Averages Over Seeds 83000--83079; Columns: $N/\\rhonet$) and Relative Reduction $r$ of P-DWS in $J_\\lambda$ (\\%, 95\\% Seed Bootstrap) When the Same Runs Are Scored With Other Weights $\\lambda$. All Methods Were Set and Tuned for $\\lambda=0.5$; None Was Retuned for Another $\\lambda$",
      "tab:s-tunedF-lambda", b)
G = M["greedy_adopt"].mean(0)
print("share of the six-setting sum of J, Greedy:", {"rho>=1.1": G[[2, 3, 6, 7]].sum() / G[[1, 2, 3, 5, 6, 7]].sum(), "rho=1.2": G[[3, 7]].sum() / G[[1, 2, 3, 5, 6, 7]].sum()})

# ---------------------------------------------------------------- descriptive
DS = {(x["a"], x["b"]): x for x in FJ["describe"]}
ROW = [("Backlog variant against the adopted versions", [("dws0", m + "_adopt", nm) for m, nm in ON]),
       ("P-DWS without spillover against the versions tuned without spillover", [("pdws_ns", m + "_ns", nm) for m, nm in ON]),
       ("Adopted versions against the versions tuned without spillover", [(m + "_adopt", m + "_ns", nm) for m, nm in ON]),
       ("P-DWS against the backlog variant", [("pdws", "dws0", "backlog variant")])]
b1 = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", "Compared with & " + HEAD + "\\\\"]
b2 = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "Compared with & six, $\\rhonet\\ge1.0$ & four, $\\rhonet\\ge1.1$ & two, $\\rhonet=1.0$ & two, $\\rhonet=0.9$\\\\"]
for ttl, rows in ROW:
    b1.append("\\midrule \\multicolumn{9}{@{}l}{%s}\\\\" % ttl)
    b2.append("\\midrule \\multicolumn{5}{@{}l}{%s}\\\\" % ttl)
    for a, o, nm in rows:
        x = DS[(a, o)]
        D = (M[o] - M[a]).mean(0)
        assert np.allclose(D, [c["mean"] for c in x["cells"]], atol=1e-12)
        b1.append(nm + " & " + " & ".join(sgn(v, 5) for v in D) + " \\\\")
        G = [red(a, o, ix) for _, _, ix in SC]
        assert all(abs(g["r"] - v[0]) < 1e-12 for g, v in zip(x["groups"], G))
        b2.append(nm + " & " + " & ".join(rr(*v, 2) for v in G) + " \\\\")
for bb in (b1, b2):
    bb += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedF_desc_d.tex", "Descriptive Comparisons on Seeds 83000--83079, Mean Difference in $J$ (Method Named in the Row Minus Method Named in the Block Heading First; Positive: The First Is Better; Columns: $N/\\rhonet$; Not Tested)",
      "tab:s-tunedF-desc-d", b1)
table("tab_s_tunedF_desc_r.tex", "Descriptive Comparisons on Seeds 83000--83079, Relative Reduction $r$ of the Method Named First in the Block Heading (\\%, 95\\% Seed Bootstrap; Not Tested)",
      "tab:s-tunedF-desc-r", b2)

# ---------------------------------------------------------------- pilot
P = load(os.path.join(ROOT, "results", "probe_spillover", "PROBE_spill.jsonl"))
assert len(P) == 160
AP = [("pdws", "P-DWS"), ("pdws_ns", "P-DWS without spillover"), ("dws0", "Backlog variant"), ("greedy", "Greedy, default"), ("greedy_S", "Greedy, default, with spillover"),
      ("greedy_T", "Greedy, tuned earlier"), ("greedy_TS", "Greedy, tuned earlier, with spillover")]
V = {a: np.full((20, 8), np.nan) for a, _ in AP}
for r in P:
    for a in V:
        V[a][r["seed"] - 91000, CP.index((r["N"], r["rho_net"]))] = Jof(r["U"][a])
b = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", "Method & " + HEAD + "\\\\", "\\midrule"]
for a, nm in AP:
    b.append(nm + " & " + " & ".join("%.4f" % v for v in V[a].mean(0)) + " \\\\")
D = V["greedy_TS"] - V["pdws"]
b.append("\\midrule Last row minus P-DWS & " + " & ".join(sgn(v, 4) for v in D.mean(0)) + " \\\\")
b.append("Seeds with P-DWS lower & " + " & ".join("%d/20" % v for v in (D > 1e-12).sum(0)) + " \\\\")
b += ["\\bottomrule", "\\end{tabular}"]
table("tab_s_tunedF_pilot.tex", "Pilot That Prompted This Experiment: Mean $J$ on Development Seeds 91000--91019 (Measured Rectifier; Columns: $N/\\rhonet$; Descriptive). Spillover Was Switched on Without Retuning",
      "tab:s-tunedF-pilot", b)
six = [1, 2, 3, 5, 6, 7]
for lab, sl in (("all 20", slice(0, 20)), ("last 10", slice(10, 20))):
    print("pilot", lab, {o: round(100 * (1 - V["pdws"][sl][:, six].sum() / V[o][sl][:, six].sum()), 2) for o in V if o != "pdws"})
print("joint 120, earlier tests no longer significant:", [(t["family"], t["id"], t["N"], t["rho"], round(float(h), 4), t["sig"] if "sig" in t else None, t.get("sig_all")) for t, h in zip(E96, h120) if h > .05 and t.get("sig")])
print("ok")
