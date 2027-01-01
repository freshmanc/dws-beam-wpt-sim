"""Supplement: longtable of all 718 preregistered tests, read as is from the frozen summary output
(test_summary.json produced by the preregistered summary script). Nothing is recomputed; internal identifiers
are mapped to the public names used in the paper, and the script fails on any unmapped token."""
import re
from supp_common import *

TW = {"胜": "win", "小胜": "m.w.", "测不出差别": "n.d.", "小输": "m.l.", "输": "loss", "等价": "eq."}
allt = all_tests()
assert len(allt) == 718, len(allt)


def label(fam, tid):
    parts = tid.split("|")
    comp = [p for p in parts if (">" in p or "≈" in p)]
    assert len(comp) == 1, tid
    ctx = [p for p in parts if p not in comp]
    if "≈" in comp[0]:
        a, b = comp[0].split("≈")
        cmp = "%s vs %s" % (method_name(a), method_name(b))
    else:
        a, b = comp[0].split(">")
        cmp = "%s vs %s" % (method_name(a), method_name(b))
    ctxs = ", ".join(level_name(c) for c in ctx)
    return "%s: %s" % (ctxs, cmp)


def e(x):
    s = "%.1e" % x
    m, ex = s.split("e")
    return "%se%s" % (m, ("%d" % int(ex)).replace("-", "$-$"))


lines = [
    "{\\scriptsize",
    "\\setlength{\\tabcolsep}{2.0pt}",
    "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{1.56in}rcrrcrrrcl@{}}",
    "\\caption{All 718 Preregistered Tests (W/T/L: Units Where P-DWS or the Named Arm Is Lower/Tied/Higher; "
    "$\\bar d=\\bar J_{\\mathrm{comparator}}-\\bar J_{\\mathrm{arm}}$; CI: 95\\% Cluster-Bootstrap Interval of $\\bar d$; "
    "$R=\\sum\\bar J_{\\mathrm{comparator}}/\\sum\\bar J_{\\mathrm{arm}}-1$; $p_{\\mathrm H}$: Holm Within Family; "
    "Joint: Significant Under Holm Over All 718 Tests; Tier: win, m.w.\\ Marginal Win, n.d.\\ No Detectable Difference, m.l.\\ Marginal Loss, loss, eq.\\ Equivalent)}\\label{tab:s-alltests}\\\\",
    "\\toprule",
    "Comparison & $n$ & W/T/L & $\\bar d$ & HL & 95\\% CI & $R$ (\\%) & $p$ & $p_{\\mathrm H}$ & Joint & Tier \\\\",
    "\\midrule\\endfirsthead",
    "\\toprule",
    "Comparison & $n$ & W/T/L & $\\bar d$ & HL & 95\\% CI & $R$ (\\%) & $p$ & $p_{\\mathrm H}$ & Joint & Tier \\\\",
    "\\midrule\\endhead",
    "\\midrule\\multicolumn{11}{r}{\\emph{continued on next page}}\\\\\\endfoot",
    "\\bottomrule\\endlastfoot",
]
num = {"families": {}, "tiers": {}}
total = 0
for code, pub, title, size in FAMILIES:
    rows = [t for t in allt if t["family"] == code]
    assert len(rows) == size, (code, len(rows), size)
    unit = {"cell": "cell level", "seed": "seed level, pooling the eight cells"}[rows[0]["agg"]]
    ns = sorted(set(t["n"] for t in rows))
    lines.append("\\midrule")
    lines.append("\\multicolumn{11}{@{}l}{\\textbf{%s: %s} (%d tests; units: %s, $n{=}%s$)}\\\\" %
                 (pub, title, size, unit, "/".join(str(x) for x in ns)))
    lines.append("\\midrule")
    fc = {}
    for t in rows:
        assert not t["incomplete"] and t["excluded"] == 0, t["id"]
        lab = label(code, t["id"])
        w, ti, l = t["wtl"]
        R = "--" if t["R"] is None else sgn(100 * t["R"], 1)
        lines.append("%s & %d & %d/%d/%d & %s & %s & [%s, %s] & %s & %s & %s & %s & %s\\,%s \\\\" % (
            lab, t["n"], w, ti, l, sgn(t["mean"]), sgn(t["hl"]), sgn(t["ci"][0]), sgn(t["ci"][1]), R,
            e(t["p"]), e(t["p_holm"]), "yes" if t["sig_all"] else "no", TSYM[t["tier"]], TW[t["tier"]]))
        fc[t["tier"]] = fc.get(t["tier"], 0) + 1
        num["tiers"][t["tier"]] = num["tiers"].get(t["tier"], 0) + 1
    num["families"][pub] = dict(code_size=size, tiers=fc, sig_all=int(sum(t["sig_all"] for t in rows)))
    total += len(rows)
assert total == 718
lines.append("\\end{longtable}")
lines.append("}")
D = desc()
for k, v in D["tier_counts_all"].items():
    assert num["tiers"].get(k, 0) == v, (k, v)
assert sum(f["sig_all"] for f in num["families"].values()) == D["sig_all_count"]
num["tiers"] = {TIER_WORD[k].replace("\\ ", " "): v for k, v in num["tiers"].items()}
for f in num["families"].values():
    f["tiers"] = {TIER_WORD[k].replace("\\ ", " "): v for k, v in f["tiers"].items()}
num["sig_all_total"] = D["sig_all_count"]
write_tex("tab_all_tests.tex", lines)
dump("tab_all_tests_numbers.json", num)
print("ok", total, num["tiers"], num["sig_all_total"])
