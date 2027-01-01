"""Post-unblinding descriptive decomposition (Section VII-C): maximum and mean outage of P-DWS and the
simplified rule (SDW) in the eight main cells, from the per-node outage vectors U in M1_fast.jsonl (label A).
First checks the identity J = 0.5*mean(U) + 0.5*max(U) row by row. No test is performed."""
import numpy as np
from common import *

fast = by_cell(raw("M1_fast"), "A")
num = {}
maxerr = 0.0
lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
         "Quantity & " + " & ".join(["%d/%.1f" % (N, rho) for (N, rho) in CELLS]) + " \\\\", "\\midrule"]
r1 = ["$\\overline{U^{\\max}}$: backlog $-$ P-DWS (pp)"]
r2 = ["Seeds with lower / higher $U^{\\max}$ for P-DWS"]
r3 = ["$\\overline{U^{\\mathrm{mean}}}$: backlog $-$ P-DWS (pp)"]
r4 = ["Seeds with lower $U^{\\mathrm{mean}}$ for P-DWS"]
for (N, rho) in CELLS:
    ck = cell_key(N, rho)
    dmax, dmean = [], []
    for s in SEEDS40:
        row = fast[(N, rho)][s]
        for m in ("pdws", "dws0"):
            U = np.array(row["U"][m])
            maxerr = max(maxerr, abs(0.5 * U.mean() + 0.5 * U.max() - row["J"][m]))
        Up, U0 = np.array(row["U"]["pdws"]), np.array(row["U"]["dws0"])
        dmax.append(U0.max() - Up.max())
        dmean.append(U0.mean() - Up.mean())
    dmax, dmean = np.array(dmax), np.array(dmean)
    lo, hi = int((dmax > 1e-12).sum()), int((dmax < -1e-12).sum())
    mlo = int((dmean > 1e-12).sum())
    num[ck] = dict(dUmax=float(dmax.mean()), pdws_lower_Umax=lo, pdws_higher_Umax=hi,
                   dUmean=float(dmean.mean()), pdws_lower_Umean=mlo, pdws_higher_Umean=int((dmean < -1e-12).sum()))
    r1.append("%+.2f" % (100 * dmax.mean()))
    r2.append("%d / %d" % (lo, hi))
    r3.append("%+.2f" % (100 * dmean.mean()))
    r4.append("%d" % mlo)
assert maxerr < 1e-12, maxerr
num["identity_max_abs_err"] = maxerr
for rr in (r1, r2, r3, r4):
    lines.append(" & ".join(x.replace("-", "$-$") if x[0] in "+-" else x for x in rr) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
with open(os.path.join(OUT, "tab_decomp.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")
dump("tab_decomp_numbers.json", num)
for k in num:
    print(k, num[k])
