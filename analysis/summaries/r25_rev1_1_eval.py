"""R25 补跑(PREREG_REV1_1 偏离 5)按第 4.11 节原判据计算。只读两份输出,不做检验。
用法:python3 r25_rev1_1_eval.py <正式 R25.jsonl> <补跑 R25_methods.jsonl> <输出 json>"""
import json, sys, statistics as st
F, M, OUT = sys.argv[1:4]
METH = ["pdws", "dws0", "greedy", "soc02", "fluid_rs"]
ex = {(d["seed"], d["rho_net"]): d for d in map(json.loads, open(F))}
me = {(d["seed"], d["rho_net"]): d for d in map(json.loads, open(M))}
assert len(ex) == 20 and len(me) == 20 and set(ex) == set(me), (len(ex), len(me))
KEYS = ("exp", "N", "K", "sc", "seed", "rho_net", "T", "T_score", "label", "cfg", "cfg_hash", "code_sha")
INFO = ("load_mW", "supply_ratio", "supply_ratio_open", "supply_ratio_spill", "n_events", "off_frac")
rows, chk = [], dict(inst_mismatch=[], err=[], consist_bad=[], settle_bad=[], J_below_LB=[], milp_noUB=[])
for k in sorted(ex, key=lambda x: (x[1], x[0])):
    a, b = ex[k], me[k]
    for f in KEYS:
        if a[f] != b[f]: chk["inst_mismatch"].append((k, f))
    for f in INFO:
        if a["info"][f] != b["info"][f]: chk["inst_mismatch"].append((k, "info." + f, a["info"][f], b["info"][f]))
    if b["err"]: chk["err"].append((k, list(b["err"])))
    for mm, v in b["consist"].items():
        if v != "ok": chk["consist_bad"].append((k, mm, v))
    mi, lp = a["res"]["exact:milp"], a["res"]["exact:lp"]
    has = bool(mi.get("has_x")) and mi.get("J_settle") is not None
    if has and not (mi["settle_diff"] <= 1e-6): chk["settle_bad"].append((k, mi["settle_diff"]))
    UB = mi["J_settle"] if has else None
    if not has: chk["milp_noUB"].append(k)
    LB = max(mi["bound"], lp["obj"])
    gap = None if (UB is None or UB == 0) else (UB - LB) / UB
    proven = UB is not None and ((UB == 0 and LB == 0) or (gap is not None and gap <= 1e-4))
    r = dict(seed=k[0], rho=k[1], UB=UB, LB=LB, milp_bound=mi["bound"], lp=lp["obj"], gap=gap, proven=proven,
             milp_status=mi["status"], milp_msg=mi["msg"], milp_sec=mi["solve_sec"], settle_diff=mi.get("settle_diff"),
             J={m: b["J"][m] for m in METH}, J_LB={m: b["J"][m] - LB for m in METH},
             J_UB={m: (b["J"][m] - UB if UB is not None else None) for m in METH})
    for m in METH:
        if b["J"][m] < LB - 1e-9: chk["J_below_LB"].append((k, m, b["J"][m], LB))
    rows.append(r)
def dist(x):
    x = sorted(x); n = len(x)
    q = lambda p: x[min(n - 1, int(round(p * (n - 1))))]
    return dict(n=n, min=x[0], q25=st.quantiles(x, n=4)[0], median=st.median(x), q75=st.quantiles(x, n=4)[2], max=x[-1], mean=st.mean(x))
summ = {}
for m in METH:
    jl = [r["J_LB"][m] for r in rows]
    summ[m] = dict(near_opt_count=sum(v <= 0.01 for v in jl), n=len(jl), J_LB=dist(jl),
                   J_UB=dist([r["J_UB"][m] for r in rows if r["J_UB"][m] is not None]),
                   meanJ=st.mean(r["J"][m] for r in rows),
                   proven_J_Jopt=[(r["seed"], r["rho"], r["J_UB"][m]) for r in rows if r["proven"]])
    for rho in (1.6, 2.0):
        summ[m][f"near_opt_rho{rho}"] = sum(r["J_LB"][m] <= 0.01 for r in rows if r["rho"] == rho)
        summ[m][f"meanJ_LB_rho{rho}"] = st.mean(r["J_LB"][m] for r in rows if r["rho"] == rho)
gaps = [r["gap"] for r in rows if r["gap"] is not None]
best = {}
for r in rows:
    bm = min(METH, key=lambda m: r["J"][m]); best[bm] = best.get(bm, 0) + 1
out = dict(rows=rows, summary=summ, gap_dist=dist(gaps), gap_undefined=[(r["seed"], r["rho"]) for r in rows if r["gap"] is None],
           proven_count=sum(r["proven"] for r in rows), checks=chk, best_method_count=best,
           pdws_all_near=all(r["J_LB"]["pdws"] <= 0.01 for r in rows))
json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(dict(checks={k: len(v) for k, v in chk.items()}, proven=out["proven_count"], gap=out["gap_dist"], best=best,
                      near={m: summ[m]["near_opt_count"] for m in METH}, pdws_all_near=out["pdws_all_near"]), ensure_ascii=False, indent=1))
print("seed rho | UB LB gap proven | " + " ".join(METH))
for r in rows:
    print(r["seed"], r["rho"], "|", None if r["UB"] is None else round(r["UB"], 5), round(r["LB"], 5),
          "—" if r["gap"] is None else f"{r['gap']*100:.3f}%", r["proven"], "|", " ".join(f"{r['J_LB'][m]:.4f}" for m in METH))
for m in METH:
    s = summ[m]; print(m, "near", s["near_opt_count"], "rho1.6", s["near_opt_rho1.6"], "rho2", s["near_opt_rho2.0"],
                       "J-LB", {k: round(v, 4) for k, v in s["J_LB"].items()}, "meanJ", round(s["meanJ"], 4))
