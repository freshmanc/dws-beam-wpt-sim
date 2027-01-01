"""Table IV (transposed main table): mean J per method and cell, tier markers of P-DWS vs each
baseline (from test_summary.json, family FM1), and the relative reduction r vs the strongest baseline.
Means are recomputed from M1_fast.jsonl / M1_slow.jsonl (label A) and checked against descriptive_summary.json."""
import numpy as np
from common import *

T = tests()
D = desc()
fast = by_cell(raw("M1_fast"), "A")
slow_rows = raw("M1_slow")
slow = {}
for r in slow_rows:
    for m, j in r["J"].items():
        slow.setdefault((r["N"], float(r["rho_net"]), m), {})[r["seed"]] = j

methods = ["pdws"] + BASE12
J = {}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    for m in methods + ["dws0", "dws0_nospill", "fluid_default"]:
        if m in ("greedy_pred", "haste_fn1"):
            vals = [slow[(N, rho, m)][s] for s in SEEDS40]
        else:
            vals = [fast[(N, rho)][s]["J"][m] for s in SEEDS40]
        J[(ck, m)] = np.array(vals)
        check_close(float(np.mean(vals)), D["M1_meanJ"][ck][m], "meanJ %s %s" % (ck, m))

numbers = {}
best = {}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    bm = min(BASE12, key=lambda m: J[(ck, m)].mean())
    assert bm == D["M1_best_baseline"][ck][0], (ck, bm)
    t = T["pdws>%s|%s" % (bm, ck)]
    r1 = rel_reduction(J[(ck, "pdws")], J[(ck, bm)])
    r2 = r_from_R(t["R"])
    check_close(r1, r2, "r vs R %s" % ck, tol=1e-9)
    d = float(np.mean(J[(ck, bm)] - J[(ck, "pdws")]))
    check_close(d, t["mean"], "d %s" % ck, tol=1e-9)
    best[ck] = (bm, r1, d, t["R"], t["tier"])
    numbers[ck] = dict(strongest=bm, J_pdws=float(J[(ck, "pdws")].mean()), J_best=float(J[(ck, bm)].mean()),
                       d=d, R=t["R"], r=r1, tier=t["tier"], sig_all=t["sig_all"])

# tier counts
cnt = {"rho>=1.0": {}, "rho0.9": {}}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    grp = "rho>=1.0" if rho >= 1.0 else "rho0.9"
    for m in BASE12:
        t = T["pdws>%s|%s" % (m, ck)]
        cnt[grp][t["tier"]] = cnt[grp].get(t["tier"], 0) + 1
        if grp == "rho>=1.0":
            cnt.setdefault("sig_all_rho>=1.0", 0)
            cnt["sig_all_rho>=1.0"] += int(t["sig_all"])
numbers["tier_counts"] = cnt
r6 = [best[cell_key(N, rho)][1] for (N, rho) in CELLS if rho >= 1.0]
d6 = [best[cell_key(N, rho)][2] for (N, rho) in CELLS if rho >= 1.0]
numbers["r_range_rho>=1"] = [min(r6), max(r6)]
numbers["d_range_rho>=1"] = [min(d6), max(d6)]
# variant max |d| over 8 cells
vd = [T["pdws>dws0|%s" % cell_key(N, rho)]["mean"] for (N, rho) in CELLS]
numbers["variant_max_abs_d"] = max(abs(x) for x in vd)
numbers["variant_d"] = {cell_key(N, rho): T["pdws>dws0|%s" % cell_key(N, rho)]["mean"] for (N, rho) in CELLS}
numbers["variant_r"] = {cell_key(N, rho): r_from_R(T["pdws>dws0|%s" % cell_key(N, rho)]["R"]) for (N, rho) in CELLS}
numbers["variant_tier"] = {cell_key(N, rho): T["pdws>dws0|%s" % cell_key(N, rho)]["tier"] for (N, rho) in CELLS}
numbers["variant_sig_all"] = {cell_key(N, rho): T["pdws>dws0|%s" % cell_key(N, rho)]["sig_all"] for (N, rho) in CELLS}
numbers["variant_wtl"] = {cell_key(N, rho): T["pdws>dws0|%s" % cell_key(N, rho)]["wtl"] for (N, rho) in CELLS}
numbers["variant_meanJ"] = {cell_key(N, rho): float(J[(cell_key(N, rho), "dws0")].mean()) for (N, rho) in CELLS}
numbers["fluid_default_meanJ"] = {cell_key(N, rho): float(J[(cell_key(N, rho), "fluid_default")].mean()) for (N, rho) in CELLS}

# LaTeX
hdr = " & ".join(["$N{=}%d$, $\\rho{=}%.1f$" % (N, rho) for (N, rho) in CELLS])
lines = []
lines.append("\\begin{tabular}{l" + "c" * 8 + "}")
lines.append("\\toprule")
lines.append("Method & " + " & ".join(["%d/%.1f" % (N, rho) for (N, rho) in CELLS]) + " \\\\")
lines.append("\\midrule")
# W5: origin of each comparison method (L: from the literature, adapted only for motion/shutdown/multiple arrays;
# I: our construction inspired by the cited work; C: constructed by the authors)
ORIGIN = {"greedy": "C", "greedy_pred": "C", "soc0": "C", "soc02": "C", "xu_all": "L", "haste_h1": "L",
          "haste_fn1": "L", "sawada_rr": "I", "sawada_mm": "I", "sawada_mmw": "I", "fluid": "C", "fluid_rs": "C"}
for m in methods:
    row = [NAME[m] + ("$^{\\mathrm{%s}}$" % ORIGIN[m] if m in ORIGIN else "")]
    for (N, rho) in CELLS:
        ck = cell_key(N, rho)
        v = "%.4f" % J[(ck, m)].mean()
        if m != "pdws":
            t = T["pdws>%s|%s" % (m, ck)]["tier"]
            v = v + "\\," + TIER_SYM[t]
        else:
            v = "\\textbf{%s}" % v
        row.append(v)
    lines.append(" & ".join(row) + " \\\\")
    if m == "pdws":
        lines.append("\\midrule")
lines.append("\\midrule")
lines.append("\\makecell[l]{Strongest\\\\comparison method} & " + " & ".join([NAME[best[cell_key(N, r)][0]].replace(" ($H{=}1$\\,s)", "") for (N, r) in CELLS]) + " \\\\")
lines.append("$\\bar d$ vs strongest & " + " & ".join(["%.4f" % best[cell_key(N, r)][2] for (N, r) in CELLS]) + " \\\\")
lines.append("$r$ vs strongest & " + " & ".join(["%.1f\\%%" % (100 * best[cell_key(N, r)][1]) for (N, r) in CELLS]) + " \\\\")
lines.append("\\bottomrule")
lines.append("\\end{tabular}")
with open(os.path.join(OUT, "tab_main.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")
dump("tab_main_numbers.json", numbers)
print("ok", numbers["r_range_rho>=1"], numbers["d_range_rho>=1"], numbers["tier_counts"])
