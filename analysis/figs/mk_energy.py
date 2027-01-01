"""Post-unblinding descriptive energy metrics of the main comparison .

Inputs (read only):
  results/main/M1_fast.jsonl, M1_slow.jsonl, M1_abl.jsonl   (label A = measured rectifier)
  code/sim_v2/frozen/sim.py                                       (P_TX, parsed as text, not imported)
Definitions (checked against code/sim_v2/world.py and instance.py):
  e_deliv  = sum over nodes and scored slots (t < T_score) of the rectified DC energy entering the
             node before the storage update (world.py step(): self.e_deliv += sum(e_in)); joules.
             It includes energy that is lost because storage is full.
  off_frac = 1 - mean(avail[:, :T_score])  (instance.py), realized shutdown fraction of transmitters.
  E_tx     = P_TX * N * T_score * dt * (1 - off_frac): RF energy if every available transmitter radiates
             in every scored slot.  Idle slots of a method are not logged, so E_tx is an upper bound on the
             radiated energy and is common to all methods on the same seed.
  eta      = e_deliv / E_tx  (lower bound on the RF-to-DC end-to-end efficiency)
  out_per_kJ = sum_k U_k * T_score (outage node-seconds) / (E_tx / 1000)
Also computed here (W5): untuned one-sided arm versus the 12 baselines, realized-ratio range.
Writes energy_numbers.json.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, RAW, ROOT, OUT, cell_key  # noqa: E402

SIM = os.path.join(ROOT, "code", "sim_v2", "frozen", "sim.py")
P_TX = float(re.search(r"^P_TX\s*=\s*([0-9.]+)", open(SIM, encoding="utf-8").read(), re.M).group(1))
assert P_TX == 32.0, P_TX

BASE12 = ["greedy", "greedy_pred", "soc0", "soc02", "xu_all", "haste_h1", "haste_fn1",
          "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs"]


def rows(fn):
    return [json.loads(l) for l in open(os.path.join(RAW, fn + ".jsonl"), encoding="utf-8")]


fast = [r for r in rows("M1_fast") if r["label"] == "A"]
slow = [r for r in rows("M1_slow") if r["label"] == "A"]
abl = [r for r in rows("M1_abl") if r["label"] == "A"]

# per (N, rho, seed): instance quantities must agree across files
inst = {}
for r in fast + slow + abl:
    key = (r["N"], r["rho_net"], r["seed"])
    q = (r["info"]["off_frac"], r["T_score"], r["cfg"]["dt"])
    if key in inst:
        assert abs(inst[key][0] - q[0]) < 1e-12 and inst[key][1:] == q[1:], key
    inst[key] = q

per = {}  # (N, rho, method) -> list of (seed, eta, out_per_kJ, e_deliv, E_tx)
for r in fast + slow + abl:
    N, rho, seed = r["N"], r["rho_net"], r["seed"]
    off, Ts, dt = inst[(N, rho, seed)]
    Etx = P_TX * N * Ts * dt * (1.0 - off)
    for m, mm in r["m"].items():
        if mm is None or "e_deliv" not in mm:
            continue
        U = np.asarray(r["U"][m], dtype=float)
        # consistency: U in m equals U vector, J recomputed
        assert abs(r["J"][m] - (0.5 * U.mean() + 0.5 * U.max())) < 1e-12, (m, seed)
        per.setdefault((N, rho, m), []).append((seed, mm["e_deliv"] / Etx, U.sum() * Ts / (Etx / 1e3),
                                                mm["e_deliv"], Etx))

out = {"P_TX_W": P_TX, "definition": __doc__.split("Definitions")[1].split("Also computed")[0].strip(),
       "cells": {}}
methods_main = ["pdws", "dws0"] + BASE12
for N, rho in CELLS:
    ck = cell_key(N, rho)
    c = {}
    for m in methods_main + ["s1_untuned"]:
        v = per.get((N, rho, m))
        if not v:
            continue
        seeds = [x[0] for x in v]
        assert len(seeds) == len(set(seeds)), (ck, m)
        c[m] = dict(n=len(v), eta=float(np.mean([x[1] for x in v])),
                    out_per_kJ=float(np.mean([x[2] for x in v])),
                    e_deliv_J=float(np.mean([x[3] for x in v])), E_tx_kJ=float(np.mean([x[4] for x in v]) / 1e3))
    out["cells"][ck] = c

# summary ranges
def rng(vals):
    return [float(min(vals)), float(max(vals))]


eta_all = [out["cells"][cell_key(N, r)][m]["eta"] for N, r in CELLS for m in methods_main]
out["eta_range_all_methods"] = rng(eta_all)
out["eta_range_pdws"] = rng([out["cells"][cell_key(N, r)]["pdws"]["eta"] for N, r in CELLS])
out["Etx_kJ_range_cellmeans"] = rng([out["cells"][cell_key(N, r)]["pdws"]["E_tx_kJ"] for N, r in CELLS])
out["Etx_kJ_range_per_run"] = rng([x[4] / 1e3 for v in per.values() for x in v])
out["e_deliv_J_range_pdws"] = rng([out["cells"][cell_key(N, r)]["pdws"]["e_deliv_J"] for N, r in CELLS])

# rank of P-DWS in eta and in outage per kJ among P-DWS + 12 baselines, per cell
rank = {}
for N, r in CELLS:
    c = out["cells"][cell_key(N, r)]
    ms = ["pdws"] + BASE12
    eta_sorted = sorted(ms, key=lambda m: -c[m]["eta"])
    opk_sorted = sorted(ms, key=lambda m: c[m]["out_per_kJ"])
    rank[cell_key(N, r)] = dict(eta_rank=eta_sorted.index("pdws") + 1, eta_best=eta_sorted[0],
                                opk_rank=opk_sorted.index("pdws") + 1,
                                eta_pdws_over_best_baseline=c["pdws"]["eta"] / max(c[m]["eta"] for m in BASE12),
                                opk_pdws_over_best_baseline=c["pdws"]["out_per_kJ"] / min(c[m]["out_per_kJ"] for m in BASE12))
out["rank"] = rank
out["opk_rank_pdws_all1"] = all(v["opk_rank"] == 1 for v in rank.values())
out["opk_rank1_cells"] = sum(v["opk_rank"] == 1 for v in rank.values())
out["opk_not_rank1"] = {k: v["opk_rank"] for k, v in rank.items() if v["opk_rank"] != 1}
out["opk_ratio_range_rho>=1"] = rng([rank[cell_key(N, r)]["opk_pdws_over_best_baseline"] for N, r in CELLS if r >= 1.0])
out["eta_ratio_range"] = rng([rank[cell_key(N, r)]["eta_pdws_over_best_baseline"] for N, r in CELLS])
out["eta_pdws_rank_range"] = rng([rank[cell_key(N, r)]["eta_rank"] for N, r in CELLS])
# P-DWS vs backlog variant eta
out["eta_pdws_minus_backlog_rel"] = rng([out["cells"][cell_key(N, r)]["pdws"]["eta"] /
                                         out["cells"][cell_key(N, r)]["dws0"]["eta"] - 1 for N, r in CELLS])

# --- untuned one-sided arm versus the 12 baselines (cell means of J) ---
def meanJ(rs, m, N, rho):
    v = [x["J"][m] for x in rs if x["N"] == N and x["rho_net"] == rho and m in x["J"]]
    return float(np.mean(v)), len(v)


unt = {}
for N, rho in CELLS:
    ju, nu = meanJ(abl, "s1_untuned", N, rho)
    jp, _ = meanJ(fast, "pdws", N, rho)
    better = []
    for m in BASE12:
        src = slow if m in ("greedy_pred", "haste_fn1") else fast
        jb, nb = meanJ(src, m, N, rho)
        if jb < ju:
            better.append(m)
    unt[cell_key(N, rho)] = dict(J_untuned=ju, n=nu, J_pdws=jp, n_baselines_better=len(better), better=better)
out["untuned"] = unt
out["untuned_J_range"] = rng([v["J_untuned"] for v in unt.values()])
out["untuned_min_baselines_better"] = int(min(v["n_baselines_better"] for v in unt.values()))
out["untuned_cells_worse_than_all12"] = [k for k, v in unt.items() if v["n_baselines_better"] == 12]

# --- realized demand-to-supply ratio relative to nominal ---
rr = {}
for N, rho in CELLS:
    v = [x["info"]["agg"]["D_over_Sav"] for x in fast if x["N"] == N and x["rho_net"] == rho]
    rr[cell_key(N, rho)] = float(np.mean(v))
out["realized_ratio"] = rr
out["realized_excess_pct_raw"] = rng([100 * (rr[cell_key(N, r)] / r - 1) for N, r in CELLS])
out["realized_excess_pct_from_3dp"] = rng([100 * (round(rr[cell_key(N, r)], 3) / r - 1) for N, r in CELLS])

# --- rectifier fit: extrapolated efficiencies and the target-link RF power range (W5, Sec. III-C) ---
src = open(SIM, encoding="utf-8").read()
def const(name):
    return float(eval(re.search(r"^%s\s*=\s*([^#\n]+)" % name, src, re.M).group(1), {}))
G_TX, G_RX, FREQ, H_TX, H_RX = const("G_TX"), const("G_RX"), const("FREQ"), const("H_TX"), const("H_RX")
isrc = open(os.path.join(ROOT, "code", "sim_v2", "instance.py"), encoding="utf-8").read()
Q, SCAN = [float(x) for x in re.search(r"^Q, SCAN, SPEED, ST_MULT, TAKT, JIT = ([0-9.]+), ([0-9.]+),", isrc, re.M).groups()]
csrc = open(os.path.join(ROOT, "code", "sim_v2", "config.py"), encoding="utf-8").read()
xa = re.search(r'"xiaoA": dict\(eta_max=([0-9.]+), p_half_dbm=([-0-9.]+), s=([0-9.]+)', csrc).groups()
eta_max, p_half, slope = [float(x) for x in xa]
eta = lambda dbm: eta_max / (1 + np.exp(-slope * (dbm - p_half)))
lam_c = 3e8 / FREQ
def p_rf(theta_deg):
    d = (H_TX - H_RX) / np.cos(np.radians(theta_deg))
    return P_TX * G_TX * G_RX * (lam_c / (4 * np.pi * d)) ** 2 * np.cos(np.radians(theta_deg)) ** Q
dbm = lambda w: 10 * np.log10(w * 1e3)
out["rect_fit"] = dict(eta_max=eta_max, p_half_dbm=p_half, s=slope, Q=Q, SCAN=SCAN,
                       eta_at_m10dBm=float(eta(-10)), eta_at_m20dBm=float(eta(-20)),
                       target_rf_dBm_boresight=float(dbm(p_rf(0.0))), target_rf_dBm_at_scan_limit=float(dbm(p_rf(SCAN))))
print("rect fit", out["rect_fit"])

json.dump(out, open(os.path.join(OUT, "energy_numbers.json"), "w"), ensure_ascii=False, indent=1)
print("P_TX", P_TX)
print("eta range all methods", out["eta_range_all_methods"], "pdws", out["eta_range_pdws"])
print("E_tx kJ cell means", out["Etx_kJ_range_cellmeans"], "per run", out["Etx_kJ_range_per_run"], "e_deliv pdws J", out["e_deliv_J_range_pdws"])
for k, v in rank.items():
    c = out["cells"][k]
    print(k, "eta rank", v["eta_rank"], "best", v["eta_best"], "eta P %.3e" % c["pdws"]["eta"],
          "opk rank", v["opk_rank"], "opk P %.3f best-base ratio %.3f" % (c["pdws"]["out_per_kJ"], v["opk_pdws_over_best_baseline"]))
print("opk rank1 cells", out["opk_rank1_cells"], out["opk_not_rank1"])
print("opk ratio rho>=1", out["opk_ratio_range_rho>=1"], "eta ratio", out["eta_ratio_range"])
print("eta pdws/backlog-1", out["eta_pdws_minus_backlog_rel"])
print("untuned J", out["untuned_J_range"], "min #baselines better", out["untuned_min_baselines_better"],
      "cells worse than all 12", out["untuned_cells_worse_than_all12"])
for k, v in unt.items():
    print(" ", k, round(v["J_untuned"], 4), v["n_baselines_better"], sorted(set(BASE12) - set(v["better"])))
print("realized excess % raw", out["realized_excess_pct_raw"], "from 3dp", out["realized_excess_pct_from_3dp"])
