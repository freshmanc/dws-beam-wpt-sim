"""Fig. 4: (a) scale and transmitter ratio (R24): relative reduction r of P-DWS vs the strongest external core
comparator per (N,K), pooled over rho in {1.0,1.2} and seeds 81000-81019; text marks the tier vs the backlog variant (FR24).
(b) objective weight lambda (L1): J_lambda of P-DWS(lambda), P-DWS(0.5), backlog variant and three external core
comparators; baselines and P-DWS(0.5) are re-scored from the stored M1 outage vectors.
(c) storage scan (C1, linear rectifier): mean J - LB over the 10 LP instances (N=9, rho=1.2, seeds
81000-81009) for P-DWS (V=10), P-DWS with V proportional to C, and the backlog variant. Tiers from FC1."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

D = desc()
num = {}
SYM = {"胜": "●", "小胜": "○", "测不出差别": "–", "小输": "△", "输": "▲"}

# ---------- (a) R24 ----------
FR24 = tests("FR24")
rows = raw("R24")
grid = {}
for r in rows:
    grid.setdefault((r["N"], r["K"]), {})[(r["seed"], float(r["rho_net"]))] = r["J"]
Ns = [4, 9, 16, 25]
Ks = {4: [6, 9, 12, 16], 9: [14, 20, 27, 36], 16: [24, 35, 48, 64], 25: [38, 55, 75, 100]}
# N9K20 rows come from M1 (same instances)
fast = by_cell(raw("M1_fast"), "A")
for rho in (1.0, 1.2):
    for s in SEEDS20:
        grid.setdefault((9, 20), {})[(s, rho)] = fast[(9, rho)][s]["J"]
R24n = {}
H = np.zeros((4, 4)); TXT = [["" for _ in range(4)] for _ in range(4)]
for i, N in enumerate(Ns):
    for j, K in enumerate(Ks[N]):
        g = grid[(N, K)]
        keys = [(s, rho) for rho in (1.0, 1.2) for s in SEEDS20]
        assert all(k in g for k in keys), (N, K)
        mean = {m: float(np.mean([g[k][m] for k in keys])) for m in ["pdws", "dws0", "greedy", "soc02", "fluid_rs"]}
        ref = D["R24"]["N%dK%d" % (N, K)]
        for m in mean:
            check_close(mean[m], ref[m], "R24 %d %d %s" % (N, K, m))
        ext = min(["greedy", "soc02", "fluid_rs"], key=lambda m: mean[m])
        rr = rel_reduction([g[k]["pdws"] for k in keys], [g[k][ext] for k in keys])
        t = FR24["N%dK%d|pdws>dws0" % (N, K)]
        tex = {o: FR24["N%dK%d|pdws>%s" % (N, K, o)]["tier"] for o in ("greedy", "soc02", "fluid_rs")}
        R24n["N%dK%d" % (N, K)] = dict(mean=mean, best_ext=ext, r_vs_best_ext=rr, tier_vs_sdw=t["tier"], d_vs_sdw=t["mean"],
                                       tiers_ext=tex)
        H[i, j] = 100 * rr
        TXT[i][j] = "%.0f%%\n%s" % (100 * rr, SYM[t["tier"]])
num["R24"] = R24n

# ---------- (b) L1 ----------
FL1 = tests("FL1"); FL1b = tests("FL1b")
L1rows = raw("L1")
lams = [0.0, 0.25, 0.5, 0.75, 1.0]
labs = {0.0: "lam0", 0.25: "lam0.25", 0.75: "lam0.75", 1.0: "lam1"}
Lc = {}
for lam in lams:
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
    else:
        c = by_cell(L1rows, labs[lam])
        vals["pdws_lam"] = float(np.mean([c[(N, rho)][s]["J"]["pdws"] for (N, rho) in CELLS for s in SEEDS40]))
        for m in vals:
            check_close(vals[m], D["L1"]["%s" % lam][m], "L1 %s %s" % (lam, m))
    Lc[lam] = vals
num["L1"] = {str(k): v for k, v in Lc.items()}
num["FL1"] = {k: dict(tier=v["tier"], d=v["mean"], wtl=v["wtl"], sig_all=v["sig_all"], R=v["R"]) for k, v in FL1.items()}
num["FL1b"] = {k: dict(tier=v["tier"], d=v["mean"], wtl=v["wtl"], sig_all=v["sig_all"], R=v["R"]) for k, v in FL1b.items()}

# ---------- (c) C1 ----------
FC1 = tests("FC1")
Cs = [150, 300, 600, 1200, 2400]
LProws = raw("C1_LP")
LB = {}
for r in LProws:
    if r["label"].endswith("_lin"):
        c = int(r["label"].split("_")[0][1:])
        LB[(c, r["seed"])] = r["res"]["exact:lp"]["obj"]
seedsLP = list(range(81000, 81010))
C1n = {}
for c in Cs:
    rows = raw("C1_c%d" % c)
    cc = by_cell(rows, "c%d_lin" % c)
    rec = {}
    for m in ["pdws", "pdws_Vc", "dws0", "greedy"]:
        g = [cc[(9, 1.2)][s]["J"][m] - LB[(c, s)] for s in seedsLP]
        check_close(float(np.mean(g)), D["C1_LP"]["by_C"][str(c)][m]["mean"], "C1 J-LB %d %s" % (c, m))
        rec[m] = float(np.mean(g))
    # tiers vs the backlog variant (FC1), both rectifiers
    for rect in ("lin", "A"):
        for arm in ("pdws", "pdws_Vc"):
            key = "%s|c%d|%s>dws0" % (rect, c, arm)
            if key in FC1:
                t = FC1[key]
                rec["tier_%s_%s" % (rect, arm)] = t["tier"]
                rec["d_%s_%s" % (rect, arm)] = t["mean"]
                rec["r_%s_%s" % (rect, arm)] = r_from_R(t["R"])
                rec["wtl_%s_%s" % (rect, arm)] = t["wtl"]
    C1n[str(c)] = rec
num["C1"] = C1n
num["C1_prediction"] = D["C1_prediction"]
num["C1_meanJ"] = D["C1_meanJ"]

# ---------- plot ----------
fig = plt.figure(figsize=(7.2, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1], wspace=0.42)
ax = fig.add_subplot(gs[0])
im = ax.imshow(H, cmap="Blues", vmin=0, vmax=max(45, H.max()))
for i in range(4):
    for j in range(4):
        ax.text(j, i, TXT[i][j], ha="center", va="center", fontsize=5.8, color="k" if H[i, j] < 30 else "w")
ax.set_yticks(range(4)); ax.set_yticklabels(["N=4", "N=9*", "N=16", "N=25"], fontsize=6.5)
ax.set_xticks(range(4)); ax.set_xticklabels(["1.5", "2.2", "3", "4"], fontsize=6.5)
ax.set_xlabel("$K/N$", fontsize=7)
ax.set_title("(a) $r$ vs strongest of 3 baselines", fontsize=7.5)

ax = fig.add_subplot(gs[1])
st = {"pdws_lam": ("P-DWS($\\lambda$)", "#1f4e9c", "o", "-"), "pdws05": ("P-DWS(0.5)", "#1f4e9c", "o", ":"),
      "dws0": ("Backlog variant", "#d9822b", "s", "-"), "greedy": ("Greedy", "#6d6d6d", "v", "-"),
      "soc02": ("SoC-0.2", "#3a923a", "^", "-"), "fluid_rs": ("Fluid-RS", "#a33ea1", "D", "-")}
for m, (lab, col, mk, ls) in st.items():
    ax.plot(lams, [Lc[l][m] for l in lams], marker=mk, color=col, ls=ls, lw=1, ms=3, label=lab, mfc="none" if m == "pdws05" else col)
ax.set_xlabel("$\\lambda$", fontsize=7); ax.set_ylabel("mean $J_\\lambda$", fontsize=7)
ax.tick_params(labelsize=6.5); ax.grid(alpha=0.3, lw=0.4)
ax.legend(fontsize=5.2, frameon=False, loc="upper left")
ax.set_title("(b) Objective weight $\\lambda$", fontsize=7.5)

ax = fig.add_subplot(gs[2])
for m, lab, col, mk in [("pdws", "P-DWS ($V{=}10$)", "#1f4e9c", "o"), ("pdws_Vc", "P-DWS ($V\\propto C$)", "#6a9fd8", "x"),
                        ("dws0", "Backlog variant", "#d9822b", "s")]:
    ax.plot(Cs, [C1n[str(c)][m] for c in Cs], marker=mk, color=col, lw=1, ms=3.5, label=lab)
for c in Cs:
    t = C1n[str(c)].get("tier_lin_pdws_Vc")
    if t is not None:
        ax.text(c, C1n[str(c)]["pdws_Vc"] + 0.004, SYM[t], ha="center", fontsize=7, color="#6a9fd8")
ax.set_ylim(top=max(C1n[str(c)]["pdws_Vc"] for c in Cs) * 1.15)
ax.set_xscale("log"); ax.set_xticks(Cs); ax.set_xticklabels([str(c) for c in Cs], fontsize=6)
ax.minorticks_off()
ax.set_xlabel("$C/\\ell$ (s)", fontsize=7); ax.set_ylabel("mean $J-\\mathrm{LB}$", fontsize=7)
ax.tick_params(labelsize=6.5); ax.grid(alpha=0.3, lw=0.4); ax.legend(fontsize=5.5, frameon=False, loc="upper left")
ax.set_title("(c) Storage (linear rectifier)", fontsize=7.5)
fig.savefig(os.path.join(OUT, "fig_scale.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_scale.png"), dpi=150, bbox_inches="tight")
dump("fig_scale_numbers.json", num)
print({k: (round(v["r_vs_best_ext"], 3), v["best_ext"], v["tier_vs_sdw"], v["tiers_ext"]) for k, v in R24n.items()})
print({k: {m: round(x, 5) for m, x in v.items()} for k, v in Lc.items()})
for c in Cs:
    print(c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in C1n[str(c)].items()})
