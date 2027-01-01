"""Fig. 3: non-ideal conditions. Mean J (160 instances per level: 8 cells x seeds 81000-81019) of the five
core methods under each perturbation, with the unperturbed reference (M1 rows of the same seeds for
R21-R28; M2 rows for the threshold/observation sweep). Markers above each level give the tier of P-DWS
vs the backlog variant from test_summary.json. Means recomputed from jsonl and checked against descriptive_summary.json."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from common import *

D = desc()
CORE = ["pdws", "dws0", "greedy", "soc02", "fluid_rs"]
COL = {"pdws": "#1f4e9c", "dws0": "#d9822b", "greedy": "#6d6d6d", "soc02": "#3a923a", "fluid_rs": "#a33ea1"}
MK = {"pdws": "o", "dws0": "s", "greedy": "v", "soc02": "^", "fluid_rs": "D"}
SYM = {"胜": "●", "小胜": "○", "测不出差别": "–", "小输": "△", "输": "▲"}


def means(rows, label, base_rows=None, base_label=None):
    c = by_cell(rows, label)
    out = {}
    for m in CORE:
        out[m] = float(np.mean([c[(N, r)][s]["J"][m] for (N, r) in CELLS for s in SEEDS20]))
    return out


m1 = raw("M1_fast")
zero_M1 = means(m1, "A")
m2 = raw("M2")
zero_M2 = means(m2, "thr_obs")
for m in CORE:
    check_close(zero_M1[m], D["R21"]["zero"]["meanJ"][m], "zero M1 %s" % m)
    check_close(zero_M2[m], D["M2s"]["zero"]["meanJ"][m], "zero M2 %s" % m)

PANELS = [
    ("R21", "FR21", "(a) Position error $\\sigma_{\\mathrm{pos}}$", [("pos0.02", "0.02 m"), ("pos0.05", "0.05 m"), ("pos0.2", "0.2 m")], zero_M1),
    ("R22", "FR22", "(b) Spillover threshold (sched./truth)",
     [("es0.001_st0", "1e-3/0"), ("es0.01_st0", "1e-2/0"), ("es0.03_st0", "3e-2/0"), ("es0.1_st0", "0.1/0"),
      ("es0.001_same", "1e-3/="), ("es0.03_same", "3e-2/="), ("es0.1_same", "0.1/=")], zero_M1),
    ("R23", "FR23", "(c) Array errors", [("ph5", "5°"), ("ph10", "10°"), ("ph20", "20°"), ("fail5", "5% fail"), ("fail10", "10% fail")], zero_M1),
    ("R26", "FR26", "(d) Slot length", [("dt0.5", "0.5 s"), ("dt2", "2 s"), ("dt5", "5 s")], zero_M1),
    ("R27", "FR27", "(e) Receiver gain mismatch", [("gerr1", "1 dB"), ("gerr3", "3 dB")], zero_M1),
    ("R28", "FR28", "(f) Time-varying Rician fading, $K_{\\mathrm{R}}$", [("rice5.5", "5.5 dB"), ("rice3.2", "3.2 dB"), ("rice-4.3", "−4.3 dB")], zero_M1),
    ("M2s", "FM2s", "(g) Threshold nodes and observation layer",
     [("thr5", "on 5%"), ("thr15", "on 15%"), ("thr33", "on 33%"), ("rst0", "rst 0"), ("rst10", "rst 10"),
      ("rejoin300", "rejoin"), ("per1", "rep 1 s"), ("per10", "rep 10 s"), ("loss20", "loss 20%"),
      ("erep05", "0.5 mJ"), ("delay5", "delay 5"), ("trueobs", "true obs"), ("hold", "hold")], zero_M2),
]

num = {}
fig = plt.figure(figsize=(7.2, 7.0))
gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.15], hspace=0.75, wspace=0.25)
axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(6)] + [fig.add_subplot(gs[3, :])]
for ax, (spec, fam, title, levels, zero) in zip(axes, PANELS):
    rows = raw(spec)
    F = tests(fam)
    xs = list(range(len(levels) + 1))
    labels = ["nominal"] + [l[1] for l in levels]
    vals = {m: [zero[m]] for m in CORE}
    rec = {}
    for (lab, short) in levels:
        mm = means(rows, lab)
        for m in CORE:
            ref = D[spec][lab][m]["meanJ"]
            check_close(mm[m], ref, "%s %s %s" % (spec, lab, m))
            vals[m].append(mm[m])
        t = F["%s|pdws>dws0" % lab]
        rec[lab] = dict(meanJ=mm, tier_vs_sdw=t["tier"], d_vs_sdw=t["mean"], R_vs_sdw=t["R"],
                        r_vs_sdw=r_from_R(t["R"]), wtl_vs_sdw=t["wtl"], sig_all_vs_sdw=t["sig_all"],
                        tiers_ext={o: F["%s|pdws>%s" % (lab, o)]["tier"] for o in ("greedy", "soc02", "fluid_rs")},
                        sig_all_ext={o: F["%s|pdws>%s" % (lab, o)]["sig_all"] for o in ("greedy", "soc02", "fluid_rs")},
                        dJ={m: mm[m] - zero[m] for m in CORE})
    num[spec] = rec
    for m in CORE:
        ax.plot(xs, vals[m], marker=MK[m], color=COL[m], lw=1.0, ms=3.5, label=NAME[m])
    ymax = max(max(v) for v in vals.values())
    for i, (lab, short) in enumerate(levels):
        ax.text(i + 1, ymax * 1.05, SYM[rec[lab]["tier_vs_sdw"]], ha="center", va="bottom", fontsize=11, fontweight="bold", color="#8a3b00",
                path_effects=[pe.withStroke(linewidth=0.7, foreground="#8a3b00")])
    ax.set_ylim(0, ymax * 1.36)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=35 if len(xs) > 4 else 0, ha="right" if len(xs) > 4 else "center", fontsize=6.5)
    ax.set_title(title, fontsize=8)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylabel("mean $J$", fontsize=7)
    ax.grid(alpha=0.3, lw=0.4)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.905), frameon=False)
fig.savefig(os.path.join(OUT, "fig_robust.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_robust.png"), dpi=150, bbox_inches="tight")
num["zero_M1"] = zero_M1
num["zero_M2"] = zero_M2
num["R28_dJ_ci"] = D["R28_dJ"]
dump("fig_robust_numbers.json", num)
for spec in num:
    if spec.startswith("zero") or spec == "R28_dJ_ci":
        continue
    for lab, r in num[spec].items():
        print(spec, lab, r["tier_vs_sdw"], round(r["d_vs_sdw"], 5), "r=%.3f" % r["r_vs_sdw"], r["tiers_ext"],
              {m: round(v, 4) for m, v in r["dJ"].items()})
