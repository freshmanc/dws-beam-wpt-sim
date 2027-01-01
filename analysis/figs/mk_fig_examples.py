"""Fig. 2: the constructed examples (Section V-F). Uses the example framework of the post-unblinding
study (analysis/constructed_examples/toy.py: the simplified rule and P-DWS written with the same formulas as the simulator,
plus the static LP optimum and the per-slot LP optimum).

Step 1 re-runs S8_toy_all.py and S8_toy_lam0.py and requires their stdout to equal the archived .out files
byte for byte. Step 2 computes the series plotted in the figure:
 (a) Example 1 (lambda = 1): maximum outage fraction over [0, T) vs T for both rules (prefixes of one run;
     both rules are causal and do not depend on T), with the static LP optimum.
 (b) Example 2: outage seconds of nodes 1 and 2 in the 6000 s after the blocked period, vs the blocked length D.
 (c) Trend in V inside the scope of Theorem 1 (static instances, family chi = 4, mu = 5/V, C/l = 30V):
     Example B of the supplement (pre-unblinding) and Example 1 with lambda = 0 (post-unblinding)."""
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
S8 = os.path.abspath(os.path.join(HERE, "..", "constructed_examples"))
sys.path.insert(0, S8)
from toy import run, lp_static, lp_opt  # noqa: E402

num = {}
# ---------- step 1: reproduction check ----------
for scr, out in [("S8_toy_lam0.py", "S8_toy_lam0.out"), ("S8_toy_all.py", "S8_toy_all.out")]:
    res = subprocess.run([sys.executable, scr], cwd=S8, capture_output=True, text=True, check=True)
    with open(os.path.join(S8, out)) as f:
        ref = f.read()
    if res.stdout != ref:
        raise SystemExit("reproduction mismatch for %s" % scr)
    num["reproduced_" + scr] = True

# ---------- (a) Example 1, lambda = 1 ----------
e = np.array([2, 2, 2, 2, 0.9]); K = 5; E = np.diag(e)
Uo, Jo = lp_static(E, K, 1.0)
Tmax = 360000
_, _, o0 = run(lambda t: E, Tmax, K, 1.0, "dws0", b0=[0.6] * K)
_, _, op = run(lambda t: E, Tmax, K, 1.0, "pdws", b0=[0.6] * K, em=e)
Ts = [3600, 7200, 18000, 36000, 72000, 180000, 360000]
c0, cp = np.cumsum(o0, axis=0), np.cumsum(op, axis=0)
ex1 = dict(T=Ts, sdw_Umax=[float((c0[T - 1] / T).max()) for T in Ts], pdws_Umax=[float((cp[T - 1] / T).max()) for T in Ts],
           lp_opt=float(Jo), sdw_far_outage_s=[float(c0[T - 1, 4]) for T in Ts])
num["ex1_lam1"] = ex1

# ---------- (b) Example 2 ----------
K2 = 3; ev = 3.3


def mk(D):
    def Ef(t):
        Em = np.diag([ev] * K2)
        if t < D:
            Em = Em.copy(); Em[0, 0] = 0.0
        return Em
    return Ef


Ds = [300, 1000, 3000, 10000, 30000]
ex2 = dict(D=Ds, sdw=[], pdws=[], lp=[])
for D in Ds:
    Ef = mk(D)
    _, _, a = run(Ef, D + 6000, K2, 0.5, "dws0", b0=[0.6] * K2)
    _, _, b = run(Ef, D + 6000, K2, 0.5, "pdws", b0=[0.6] * K2, em=np.full(K2, ev))
    ex2["sdw"].append(float(a[D:, 1:].sum())); ex2["pdws"].append(float(b[D:, 1:].sum()))
    if D <= 3000:
        El = [Ef(t) for t in range(D + 6000)]
        Ul, _ = lp_opt(El, K2, 0.5, b0=[0.6] * K2)
        ex2["lp"].append(float(Ul[1:].sum() * (D + 6000)))
num["ex2"] = ex2

# ---------- (c) V trend ----------
Vs = [10, 100, 1000]
EB = np.array([[2.0, 0], [0, 0.5]])
exB = dict(V=Vs, pdws=[], sdw=[], opt=float(lp_static(EB, 2, 0.5)[1]))
for V in Vs:
    aC = 30 * V; T = max(300000, 40 * aC)
    _, jp, _ = run(lambda t: EB, T, 2, 0.5, "pdws", aC=aC, b0=[0, 0], em=EB.max(axis=0), V=V, ct=40 / V, kappa=5 / V, Ts=T // 2)
    _, j0, _ = run(lambda t: EB, T, 2, 0.5, "dws0", aC=aC, b0=[0, 0], Ts=T // 2)
    exB["pdws"].append(float(jp)); exB["sdw"].append(float(j0))
num["exB"] = exB
ex1l0 = dict(V=Vs, pdws=[], sdw=None, opt=float(lp_static(E, K, 0.0)[1]))
for V in Vs:
    aC = 30 * V; T = max(360000, 40 * aC)
    _, jp, _ = run(lambda t: E, T, K, 0.0, "pdws", b0=[0.6] * K, em=e, V=V, aC=aC, ct=40 / V, kappa=5 / V, Ts=T // 2)
    ex1l0["pdws"].append(float(jp))
_, j0, _ = run(lambda t: E, 360000, K, 0.0, "dws0", b0=[0.6] * K)
ex1l0["sdw"] = float(j0)
num["ex1_lam0"] = ex1l0

with open(os.path.join(HERE, "fig_examples_numbers.json"), "w") as f:
    json.dump(num, f, indent=1, sort_keys=True)

# ---------- plot ----------
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
plt.subplots_adjust(wspace=0.42)
ax = axs[0]
ax.plot(Ts, ex1["sdw_Umax"], "s-", color="#d9822b", ms=3, lw=1, label="Backlog variant")
ax.plot(Ts, ex1["pdws_Umax"], "o-", color="#1f4e9c", ms=3, lw=1, label="P-DWS")
ax.axhline(ex1["lp_opt"], color="k", ls="--", lw=0.8, label="LP optimum")
ax.set_xscale("log"); ax.set_ylim(0.5, 1.05)
ax.set_xlabel("horizon $T$ (s)", fontsize=7); ax.set_ylabel("max outage fraction", fontsize=7)
ax.set_title("(a) Example 1, $\\lambda=1$", fontsize=7.5)
ax.legend(fontsize=5.5, frameon=False, loc="center right"); ax.tick_params(labelsize=6.5); ax.grid(alpha=0.3, lw=0.4)

ax = axs[1]
ax.plot(Ds, ex2["sdw"], "s-", color="#d9822b", ms=3, lw=1, label="Backlog variant")
ax.plot(Ds, ex2["pdws"], "o-", color="#1f4e9c", ms=3, lw=1, label="P-DWS")
ax.plot(Ds[:len(ex2["lp"])], ex2["lp"], "k^--", ms=3, lw=0.8, label="Clairvoyant LP")
ax.set_xscale("log")
ax.set_xlabel("blocked period $D$ (s)", fontsize=7); ax.set_ylabel("total outage of nodes 1, 2 (s)", fontsize=7)
ax.set_title("(b) Example 2", fontsize=7.5)
ax.legend(fontsize=5.5, frameon=False, loc="upper left"); ax.tick_params(labelsize=6.5); ax.grid(alpha=0.3, lw=0.4)

ax = axs[2]
ax.plot(Vs, exB["pdws"], "o-", color="#1f4e9c", ms=3, lw=1, label="Ex. B: P-DWS")
ax.plot(Vs, exB["sdw"], "s:", color="#d9822b", ms=3, lw=1, label="Ex. B: backlog")
ax.axhline(exB["opt"], color="#1f4e9c", ls="--", lw=0.6)
ax.plot(Vs, ex1l0["pdws"], "o-", color="#3a923a", ms=3, lw=1, mfc="none", label="Ex. 1 ($\\lambda=0$): P-DWS")
ax.axhline(ex1l0["sdw"], color="#d9822b", ls="-.", lw=0.8, label="Ex. 1 ($\\lambda=0$): backlog")
ax.axhline(ex1l0["opt"], color="#3a923a", ls="--", lw=0.6)
ax.set_xscale("log"); ax.set_xticks(Vs); ax.set_xticklabels(["10", "100", "1000"], fontsize=6.5); ax.minorticks_off()
ax.set_xlabel("$V$ (storage $C/\\ell=30V$)", fontsize=7); ax.set_ylabel("$J$", fontsize=7)
ax.set_title("(c) Trend in $V$", fontsize=7.5)
ax.set_ylim(0.54, 0.76); ax.legend(fontsize=5, frameon=False, loc="upper right"); ax.tick_params(labelsize=6.5); ax.grid(alpha=0.3, lw=0.4)
fig.savefig(os.path.join(HERE, "fig_examples.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "fig_examples.png"), dpi=150, bbox_inches="tight")
print(json.dumps(num, indent=0)[:3000])
