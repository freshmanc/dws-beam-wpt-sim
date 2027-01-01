"""Table VI: threshold nodes with the observation layer (family FM2) and the descriptive outage
metrics (preregistered, not tested): outage episodes per node, longest continuous outage, lost data
samples per node and restarts per run, averaged over the 320 instances (8 cells x 40 seeds) of M2.jsonl.
Main convention: a second counts as an outage second if more than 50% of its demand is unmet."""
import numpy as np
from common import *

D = desc()
FM2 = tests("FM2")
rows = raw("M2")
cells = by_cell(rows, "thr_obs")
M = ["pdws", "dws0", "greedy", "soc02", "fluid_rs", "fluid", "xu_all", "haste_h1", "soc0",
     "sawada_rr", "sawada_mm", "sawada_mmw"]
num = {"methods": {}}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    for m in M:
        v = float(np.mean([cells[(N, rho)][s]["J"][m] for s in SEEDS40]))
        check_close(v, D["M2_meanJ"][ck][m], "M2 mean %s %s" % (ck, m))

for m in M:
    J, ep, lng, lost, rst = [], [], [], [], []
    for (N, rho) in CELLS:
        for s in SEEDS40:
            r = cells[(N, rho)][s]
            mm = r["m"][m]
            J.append(r["J"][m]); ep.append(mm["ep50_mean"]); lng.append(mm["longest50_s_max"])
            lost.append(mm["lost50_mean"]); rst.append(mm["restarts"])
    num["methods"][m] = dict(J=float(np.mean(J)), ep50_mean=float(np.mean(ep)), longest50_s_max=float(np.mean(lng)),
                             lost50_mean=float(np.mean(lost)), restarts=float(np.mean(rst)), n=len(J))

# tier counts vs 10 fast baselines and vs SDW
B10 = [m for m in M if m not in ("pdws", "dws0")]
cnt = {"rho>=1.0": {}, "rho0.9": {}}
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    g = "rho>=1.0" if rho >= 1.0 else "rho0.9"
    for m in B10:
        t = FM2["pdws>%s|%s" % (m, ck)]["tier"]
        cnt[g][t] = cnt[g].get(t, 0) + 1
num["tiers_vs_10"] = cnt
num["vs_sdw"] = {cell_key(N, r): dict(tier=FM2["pdws>dws0|%s" % cell_key(N, r)]["tier"], d=FM2["pdws>dws0|%s" % cell_key(N, r)]["mean"])
                 for (N, r) in CELLS}

lines = ["\\begin{tabular}{lccccc}", "\\toprule",
         "Method & Mean $J$ & Outage episodes & Longest outage & Lost samples & Restarts \\\\",
         " & & per node & (s, worst node) & per node & per run \\\\", "\\midrule"]
for m in M:
    x = num["methods"][m]
    nm = NAME[m] if m != "pdws" else "\\textbf{P-DWS}"
    lines.append("%s & %.4f & %.1f & %.0f & %.0f & %.0f \\\\" % (nm, x["J"], x["ep50_mean"], x["longest50_s_max"], x["lost50_mean"], x["restarts"]))
    if m == "dws0":
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}"]
with open(os.path.join(OUT, "tab_threshold.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")
dump("tab_threshold_numbers.json", num)
print(cnt); print(num["vs_sdw"])
for m in M:
    print(m, {k: round(v, 3) for k, v in num["methods"][m].items()})
