"""Table V: same-information comparisons and structural ablations (families FF1, FF2, FM1 rows for the
simplified rule). Entries: mean paired difference d = J(comparator) - J(P-DWS) and tier marker from
test_summary.json; count rows summarise the tiers. Means of the ablation arms are recomputed from
M1_abl.jsonl and checked against descriptive_summary.json (M1abl_meanJ)."""
import numpy as np
from common import *

D = desc()
FM1 = tests("FM1")
FF1 = tests("FF1")
FF2 = tests("FF2")
abl = by_cell(raw("M1_abl"), "A")
fast = by_cell(raw("M1_fast"), "A")

num = {}
# recompute ablation means and paired d for FF2 arms
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    for m in ["pdws_nospill", "pdws_sq", "pdws_nomem", "pdws_eLin", "greedy_s", "soc02_s", "xu_all_s",
              "fluid_rs_s", "rec_clip", "rec_fix", "s1_untuned"]:
        v = float(np.mean([abl[(N, rho)][s]["J"][m] for s in SEEDS40]))
        check_close(v, D["M1abl_meanJ"][ck][m], "abl mean %s %s" % (ck, m))
    for m in ["pdws_sq", "pdws_nomem", "pdws_eLin"]:
        d = float(np.mean([abl[(N, rho)][s]["J"][m] - fast[(N, rho)][s]["J"]["pdws"] for s in SEEDS40]))
        check_close(d, FF2["pdws>%s|%s" % (m, ck)]["mean"], "FF2 d %s %s" % (m, ck), tol=1e-9)


def counts(ids, fam):
    c = {}
    for i in ids:
        t = fam[i]["tier"]
        c[t] = c.get(t, 0) + 1
    return c


def cstr(c):
    order = ["胜", "小胜", "测不出差别", "小输", "输"]
    return " ".join("%d%s" % (c[k], TIER_SYM[k]) for k in order if k in c)


rows = []
# FF1(a)
S4 = ["greedy_s", "soc02_s", "xu_all_s", "fluid_rs_s"]
r = ["P-DWS vs 4 methods with spillover (+S)"]
ca6 = {}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    c = counts(["pdws>%s|%s" % (m, ck) for m in S4], FF1)
    r.append(cstr(c))
    if rho >= 1.0:
        for k, v in c.items():
            ca6[k] = ca6.get(k, 0) + v
rows.append(r)
num["FF1a_rho>=1"] = ca6
num["FF1a_all"] = counts([i for i in FF1 if any(i.startswith("pdws>%s|" % m) for m in S4)], FF1)
# FF1(b)
r = ["P-DWS w/o spillover vs 12 methods"]
cb6 = {}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    c = counts(["pdws_nospill>%s|%s" % (m, ck) for m in BASE12], FF1)
    r.append(cstr(c))
    if rho >= 1.0:
        for k, v in c.items():
            cb6[k] = cb6.get(k, 0) + v
rows.append(r)
num["FF1b_rho>=1"] = cb6
num["FF1b_all"] = counts([i for i in FF1 if i.startswith("pdws_nospill>")], FF1)

def sd(x):
    s = "%+.4f" % x
    if s in ("+0.0000", "-0.0000"):
        return "0.0000"
    return s.replace("-", "$-$")


def drow(label, fam, prefix):
    rr = [label]
    rec = {}
    for (N, rho) in CELLS:
        ck = cell_key(N, rho)
        t = fam["%s|%s" % (prefix, ck)]
        rr.append("%s\\,%s" % (sd(t["mean"]), TIER_SYM[t["tier"]]))
        rec[ck] = dict(d=t["mean"], tier=t["tier"], wtl=t["wtl"], R=t["R"], r=r_from_R(t["R"]) if t["R"] is not None else None,
                       sig_all=t["sig_all"])
    return rr, rec

for lab, fam, pre, key in [
        ("P-DWS w/o outage memory", FF2, "pdws>pdws_nomem", "nomem"),
        ("P-DWS with uniform weights", FF2, "pdws>pdws_sq", "sq"),
        ("P-DWS with linear energy bound", FF2, "pdws>pdws_eLin", "eLin"),
        ("Backlog variant", FM1, "pdws>dws0", "sdw"),
        ("Backlog variant w/o spillover", FM1, "pdws>dws0_nospill", "sdw_nospill")]:
    rr, rec = drow(lab, fam, pre)
    rows.append(rr)
    num[key] = rec

num["spill_decomp"] = D["M1abl_decomp"]
# descriptive two-sided arms (not tested)
num["rec_clip_minus_pdws_meanJ"] = {cell_key(N, r): D["M1abl_meanJ"][cell_key(N, r)]["rec_clip"] - D["M1_meanJ"][cell_key(N, r)]["pdws"] for (N, r) in CELLS}
num["rec_fix_minus_pdws_meanJ"] = {cell_key(N, r): D["M1abl_meanJ"][cell_key(N, r)]["rec_fix"] - D["M1_meanJ"][cell_key(N, r)]["pdws"] for (N, r) in CELLS}

# W5: descriptive (untested) arms shown in the main table: d = mean J(arm) - mean J(P-DWS), no tier
num["s1_untuned_minus_pdws_meanJ"] = {cell_key(N, r): D["M1abl_meanJ"][cell_key(N, r)]["s1_untuned"] - D["M1_meanJ"][cell_key(N, r)]["pdws"] for (N, r) in CELLS}
desc_rows = [["Two-sided, physical storage, no bonus$^{\\dagger}$"] + [sd(num["rec_clip_minus_pdws_meanJ"][cell_key(N, r)]) for (N, r) in CELLS],
             ["One-sided, zero target, no bonus$^{\\dagger}$"] + [sd(num["s1_untuned_minus_pdws_meanJ"][cell_key(N, r)]) for (N, r) in CELLS]]
n_tested = len(rows)
rows += desc_rows

lines = ["\\begin{tabular}{l" + "c" * 8 + "}", "\\toprule",
         "Comparison & " + " & ".join(["%d/%.1f" % (N, rho) for (N, rho) in CELLS]) + " \\\\", "\\midrule"]
for i, rr in enumerate(rows):
    lines.append(" & ".join(rr) + " \\\\")
    if i == 1 or i == n_tested - 1:
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}"]
with open(os.path.join(OUT, "tab_ablation.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")
dump("tab_ablation_numbers.json", num)
print(num["FF1a_rho>=1"], num["FF1b_rho>=1"], num["FF1a_all"], num["FF1b_all"])
print({k: (round(v['d'], 5), v['tier']) for k, v in num["nomem"].items()})
print({k: (round(v['d'], 5), v['tier']) for k, v in num["sq"].items()})
print({k: round(v, 5) for k, v in num["rec_clip_minus_pdws_meanJ"].items()})
print({k: round(v, 5) for k, v in num["rec_fix_minus_pdws_meanJ"].items()})
print({k: round(v, 5) for k, v in num["s1_untuned_minus_pdws_meanJ"].items()})
