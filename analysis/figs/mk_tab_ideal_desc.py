"""W5: descriptive outage metrics for the IDEAL node model (main comparison, measured rectifier), to complement
Table S-threshold (threshold nodes). Read-only from results/main/M1_fast.jsonl and M1_slow.jsonl (label A).
Metrics are the frozen per-run fields of world.py result(): ep50_mean (outage episodes per node, an outage second
having more than half of the demand unmet), longest50_s_max (longest episode of the worst node, s), lost50_mean
(lost 1 Hz samples per node). Writes ../supp/figs/tab_s_ideal_desc.tex and tab_s_ideal_desc_numbers.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, OUT, NAME

ROWS = {}
for fn in ("M1_fast", "M1_slow"):
    for l in open(os.path.join(RAW, fn + ".jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["label"] != "A":
            continue
        for m, mm in r["m"].items():
            if mm is None or m not in r["J"]:
                continue
            key = (r["N"], r["rho_net"], r["seed"])
            ROWS.setdefault(m, {})
            assert key not in ROWS[m], (m, key)
            ROWS[m][key] = (r["J"][m], mm["ep50_mean"], mm["longest50_s_max"], mm["lost50_mean"])
order = ["pdws", "dws0", "greedy", "greedy_pred", "soc0", "soc02", "xu_all", "haste_h1", "haste_fn1",
         "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs"]
num = {}
lines = ["\\begin{table}[!htbp]", "\\centering",
         "\\caption{Ideal Nodes (Main Comparison, Measured Rectifier): Mean $J$ and Descriptive Outage Metrics (Averages Over "
         "the 320 Runs of the Eight Cells; an Outage Second Has More Than Half of the Demand Unmet; Post-Unblinding, Descriptive)}",
         "\\label{tab:s-ideal-desc}", "\\footnotesize",
         "\\begin{tabular}{lcccc}", "\\toprule",
         "Method & Mean $J$ & Outage episodes & Longest outage & Lost samples \\\\",
         " & & per node & (s, worst node) & per node \\\\", "\\midrule"]
for m in order:
    v = np.array(list(ROWS[m].values()))
    assert len(v) == 320, (m, len(v))
    mean = v.mean(axis=0)
    num[m] = dict(n=int(len(v)), J=float(mean[0]), ep=float(mean[1]), longest=float(mean[2]), lost=float(mean[3]))
    nm = NAME.get(m, m)
    if m == "pdws":
        nm = "\\textbf{P-DWS}"
    lines.append("%s & %.4f & %.1f & %.0f & %.0f \\\\" % (nm, mean[0], mean[1], mean[2], mean[3]))
    if m == "dws0":
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "..", "supp", "figs", "tab_s_ideal_desc.tex"), "w").write("\n".join(lines) + "\n")
json.dump(num, open(os.path.join(OUT, "..", "supp", "figs", "tab_s_ideal_desc_numbers.json"), "w"), indent=1)
for m in order:
    print(m, {k: round(x, 4) for k, x in num[m].items()})
