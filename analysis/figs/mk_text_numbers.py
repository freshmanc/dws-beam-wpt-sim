"""Numbers quoted in the text that are not in a table or figure: R25 (small instances vs the clairvoyant
MILP), realised demand-to-supply ratio, run times, checks of Proposition 2, linear-rectifier and
rectifier-sensitivity tiers, overall tier counts, scenario statistics, and the heavy-overload probe summary.
Inputs: raw jsonl in results/main, R25_methods.jsonl and R25_rev1_1_results.json in results/small_instances_rerun,
summary json files in results/main_summary, results/probe_overload/overload_probe_summary.txt."""
import re
import statistics
import numpy as np
from common import *

D = desc()
num = {}

# ---------- R25 ----------
meth = {(r["seed"], float(r["rho_net"])): r for r in load_jsonl(os.path.join(REV, "R25_methods.jsonl"))}
with open(os.path.join(REV, "R25_rev1_1_results.json")) as f:
    R25 = json.load(f)
mil = {(r["seed"], float(r["rho_net"])): r for r in raw("R25")}
rowsR = {(r["seed"], float(r["rho"])): r for r in R25["rows"]}
assert set(mil) == set(rowsR) == set(meth)
M5 = ["pdws", "dws0", "greedy", "soc02", "fluid_rs"]
JLB = {m: [] for m in M5}
dec = {1.6: [], 2.0: []}
for k, r in sorted(meth.items()):
    rr = rowsR[k]
    for m in M5:
        v = r["J"][m] - rr["LB"]
        check_close(v, rr["J_LB"][m], "R25 J-LB %s %s" % (k, m), tol=1e-9)
        JLB[m].append(v)
    Up, U0 = np.array(r["U"]["pdws"]), np.array(r["U"]["dws0"])
    dec[k[1]].append((Up.max() - U0.max(), Up.mean() - U0.mean(), r["J"]["pdws"] - r["J"]["dws0"]))
r25 = {}
for m in M5:
    a = JLB[m]
    r25[m] = dict(near_opt=int(sum(x <= 0.01 for x in a)), min=min(a), median=statistics.median(a), max=max(a), mean=float(np.mean(a)))
    check_close(r25[m]["median"], R25["summary"][m]["J_LB"]["median"], "R25 median %s" % m, tol=1e-9)
num["R25_JLB"] = r25
num["R25_gap"] = R25["gap_dist"]
num["R25_proven"] = R25["proven_count"]
num["R25_proven_J_Jopt"] = {m: R25["summary"][m]["proven_J_Jopt"] for m in M5}
num["R25_best_method_count"] = R25["best_method_count"]
pd = [x[2] for v in dec.values() for x in v]
num["R25_pdws_minus_backlog"] = dict(min=min(pd), max=max(pd), mean=float(np.mean(pd)), n_pos=int(sum(x > 0 for x in pd)), n=len(pd))
num["R25_meanJ"] = {m: R25["summary"][m]["meanJ"] for m in M5}
num["R25_pdws_vs_backlog_meanJ_rel"] = R25["summary"]["pdws"]["meanJ"] / R25["summary"]["dws0"]["meanJ"] - 1
num["R25_decomp"] = {str(rho): dict(dUmax_pdws_minus_backlog=float(np.mean([x[0] for x in v])),
                                    n_pdws_higher_Umax=int(sum(x[0] > 1e-12 for x in v)),
                                    dUmean_pdws_minus_backlog=float(np.mean([x[1] for x in v])), n=len(v))
                     for rho, v in dec.items()}

# ---------- realised demand-to-supply ratio and scenario statistics (M1, curve A) ----------
fast = by_cell(raw("M1_fast"), "A")
sr = {}
for (N, rho) in CELLS:
    v = [fast[(N, rho)][s]["info"]["agg"]["D_over_Sav"] for s in SEEDS40]
    ld = [fast[(N, rho)][s]["info"]["load_mW_scaled"] for s in SEEDS40]
    sr[cell_key(N, rho)] = dict(D_over_Sav_mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)),
                                load_mW_curveA_mean=float(np.mean(ld)))
num["realised_ratio"] = sr
for N in (9, 16):
    off = [fast[(N, 0.9)][s]["info"]["off_frac"] for s in SEEDS40]
    ev = [fast[(N, 0.9)][s]["info"]["n_events"] for s in SEEDS40]
    num["shutdown_N%d" % N] = dict(off_frac_mean=float(np.mean(off)), entries_mean=float(np.mean(ev)))

# ---------- run times (seconds per 3910-slot run -> ms per slot) ----------
slow = raw("M1_slow")
tm = {}
for N in (9, 16):
    for m in ["pdws", "dws0", "greedy", "soc02", "fluid_rs", "haste_h1"]:
        v = [fast[(N, rho)][s]["sec"][m] for rho in (0.9, 1.0, 1.1, 1.2) for s in SEEDS40]
        tm["N%d|%s" % (N, m)] = dict(median_run_s=float(np.median(v)), median_ms_per_slot=float(np.median(v)) / 3910 * 1000)
    for m in ["greedy_pred", "haste_fn1"]:
        v = [r["sec"][m] for r in slow if r["N"] == N and m in r["sec"]]
        tm["N%d|%s" % (N, m)] = dict(median_run_s=float(np.median(v)), median_ms_per_slot=float(np.median(v)) / 3910 * 1000, n=len(v))
num["run_time"] = tm

# ---------- Proposition 2 checks ----------
with open(os.path.join(UNB, "prop2_diagnostics.json")) as f:
    P2 = json.load(f)
num["prop2"] = dict(runs=int(sum(v["runs"] for v in P2.values())), viol=int(sum(v["viol"] for v in P2.values())),
                    viol_phys=int(sum(v["vp"] for v in P2.values())), entries=len(P2),
                    theta_step_over_runs=int(sum(v["dth_over_kappa_runs"] for v in P2.values())),
                    theta_step_over_detail={k: v["dth_over_kappa_runs"] for k, v in P2.items() if v["dth_over_kappa_runs"]})

# ---------- linear reference, rectifier sensitivity ----------
FM1L = tests("FM1L")
c = {}
for t in FM1L.values():
    cell = t["id"].split("|")[1]
    rho = float(cell.split("ρ")[1])
    comp = t["id"].split(">")[1].split("|")[0]
    if comp in BASE12 and rho >= 1.0:
        c[t["tier"]] = c.get(t["tier"], 0) + 1
num["M1L_vs12_rho>=1"] = c
num["M1L_vs_backlog"] = {t["id"]: t["tier"] for t in FM1L.values() if t["id"].startswith("pdws>dws0|")}
FM1B = tests("FM1B")
num["M1B"] = {k: dict(tier=v["tier"], d=v["mean"]) for k, v in FM1B.items()}
num["M1B_kendall"] = D["M1B_kendall"]
num["M1B_spill_gain"] = D["M1B_spill_gain"]

# ---------- overall ----------
num["tier_counts_all"] = D["tier_counts_all"]
num["sig_all_count"] = D["sig_all_count"]
allt = all_tests()
num["n_tests"] = len(allt)
num["losses"] = [t["family"] + ":" + t["id"] for t in allt if t["tier"] == "输"]
FR22 = tests("FR22")
num["R22_settle0"] = {k: v["tier"] for k, v in FR22.items() if "_st0" in k}

# ---------- heavy-overload probe (development seeds, post-unblinding; descriptive) ----------
pr = []
with open(os.path.join(ROOT, "results", "probe_overload", "overload_probe_summary.txt")) as f:
    for line in f:
        mm = re.match(r"\('(\w+)', (\d+), (\d+), ([\d.]+)\) (\d+) \| ([\d.]+) ([\d.]+) \+([\d.]+) (\d+)/(\d+) \| ([\d.]+) ([\d.]+) \+([\d.]+) (\d+)", line)
        if mm:
            g = mm.groups()
            pr.append(dict(cfg=g[0], N=int(g[1]), K=int(g[2]), rho=float(g[3]), n=int(g[4]), J_p=float(g[5]), J_0=float(g[6]),
                           dJ=float(g[7]), better_J=int(g[8]), Umax_p=float(g[10]), Umax_0=float(g[11]), dUmax=float(g[12]),
                           better_Umax=int(g[13])))
assert len(pr) == 16
hi = [p for p in pr if p["rho"] >= 1.6]
num["probe"] = dict(cells=len(pr), cells_rho_ge_1_6=len(hi), seeds_better_Umax_rho_ge_1_6=sum(p["better_Umax"] for p in hi),
                    seeds_rho_ge_1_6=sum(p["n"] for p in hi), dUmax_range_rho_ge_1_6=[min(p["dUmax"] for p in hi), max(p["dUmax"] for p in hi)],
                    rows=pr)
dump("text_numbers.json", num)
for k in ["R25_JLB", "R25_gap", "R25_proven_J_Jopt", "R25_best_method_count", "R25_pdws_minus_backlog", "R25_pdws_vs_backlog_meanJ_rel",
          "R25_decomp", "realised_ratio", "shutdown_N9", "shutdown_N16", "run_time", "prop2", "M1L_vs12_rho>=1", "M1B",
          "tier_counts_all", "sig_all_count", "losses", "R22_settle0"]:
    print(k, json.dumps(num[k], ensure_ascii=False)[:900])
p = dict(num["probe"]); p.pop("rows"); print("probe", p)
