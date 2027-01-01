"""S7 揭盲后描述性汇总(非冻结代码;只做预注册第 4 节规定的描述量,不做新检验)。
用法:python3 desc_s7.py OUT_DIR SUMM_JSON 输出前缀
"""
import json, math, os, sys
from collections import defaultdict
import numpy as np

OUT, SUMM, PRE = sys.argv[1], sys.argv[2], sys.argv[3]
CORE4 = ["dws0", "greedy", "soc02", "fluid_rs"]
FAST10 = ["greedy", "soc0", "soc02", "xu_all", "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs", "haste_h1"]
SLOW = ["greedy_pred", "haste_fn1"]
BASE12 = FAST10 + SLOW
CELLS = [(9, 0.9), (9, 1.0), (9, 1.1), (9, 1.2), (16, 0.9), (16, 1.0), (16, 1.1), (16, 1.2)]
J = {}      # (spec,label,N,K,seed,rho) -> {m: J}
Uv = {}
INFO = {}
RAW = defaultdict(list)
for fn in sorted(os.listdir(OUT)):
    if not fn.endswith(".jsonl"): continue
    spec = fn[:-6]
    for l in open(os.path.join(OUT, fn)):
        d = json.loads(l)
        k = (spec, d["label"], d["N"], d["K"], d["seed"], d["rho_net"])
        if "J" in d:
            J.setdefault(k, {}).update(d["J"]); Uv.setdefault(k, {}).update(d.get("U", {}))
            INFO[k] = d.get("info", {})
        else:
            RAW[spec].append(d)
R = {}
def mean_cell(spec, lab, m, N, rho, seeds):
    K = {9: 20, 16: 40}[N]
    v = [J.get((spec, lab, N, K, s, rho), {}).get(m) for s in seeds]
    v = [x for x in v if x is not None]
    return (float(np.mean(v)), len(v)) if v else (None, 0)
S40 = range(81000, 81040); S20 = range(81000, 81020); S10 = range(81000, 81010)

# 1 主表逐格平均 J
def table(spec_fast, lab, spec_slow, lab_slow, methods, slow, seeds_fast, seeds_slow, slow_cells=None):
    t = {}
    for (N, rho) in CELLS:
        row = {}
        for m in methods:
            row[m] = mean_cell(spec_fast, lab, m, N, rho, seeds_fast)[0]
        for m in slow:
            if slow_cells is None or (N, rho) in slow_cells:
                row[m] = mean_cell(spec_slow, lab_slow, m, N, rho, seeds_slow)[0]
        t[f"N{N}ρ{rho:g}"] = row
    return t
M1M = ["pdws", "dws0", "dws0_nospill"] + FAST10 + ["fluid_default"]
R["M1_meanJ"] = table("M1_fast", "A", "M1_slow", "A", M1M, SLOW, S40, S40)
R["M1L_meanJ"] = table("M1L_fast", "lin", "M1L_slow", "lin", ["pdws", "dws0", "dws0_nospill"] + FAST10, SLOW, S40, S20,
                       slow_cells=[(9, 1.0), (9, 1.2), (16, 1.0), (16, 1.2)])
R["M2_meanJ"] = table("M2", "thr_obs", None, None, ["pdws", "dws0"] + FAST10, [], S40, S40)
# 最强基线规则(第 4 节开头):M1 的 12 个基线里,ρ≥1.0 任一格平均 J 最低的基线若不在核心 5 法
best = {}
for c, row in R["M1_meanJ"].items():
    b = min(BASE12, key=lambda m: row[m]); best[c] = (b, row[b])
R["M1_best_baseline"] = best
R["strongest_rule_noncore"] = {c: v[0] for c, v in best.items() if not c.endswith("0.9") and v[0] not in ("greedy", "soc02", "fluid_rs")}
# M1 描述:D/S_av、agg_lb
ag = defaultdict(list)
for (spec, lab, N, K, s, rho), inf in INFO.items():
    if spec == "M1_fast" and "agg" in inf:
        ag[f"N{N}ρ{rho:g}"].append(inf["agg"])
R["M1_agg_example"] = {c: v[0] for c, v in ag.items()}

# 2 扫描:每档每方法的平均 J(8 格 × 20 种子)与相对零点的退化
def pooled(spec, lab, m, seeds=S20, cells=CELLS, lam=None):
    v = []
    for (N, rho) in cells:
        K = {9: 20, 16: 40}[N]
        for s in seeds:
            k = (spec, lab, N, K, s, rho)
            if lam is None:
                x = J.get(k, {}).get(m)
            else:
                u = Uv.get(k, {}).get(m); x = None if u is None else float((1 - lam) * np.mean(u) + lam * np.max(u))
            if x is not None: v.append(x)
    return float(np.mean(v)) if v else None, len(v)
CORE5 = ["pdws"] + CORE4
def scan(spec, labels, base_spec, base_lab):
    out = {}
    base = {m: pooled(base_spec, base_lab, m)[0] for m in CORE5}
    out["zero"] = dict(spec=base_spec, label=base_lab, meanJ=base)
    for lab in labels:
        row = {}
        for m in CORE5:
            mj, n = pooled(spec, lab, m)
            dJ = mj - base[m]; rel = dJ / base[m] if base[m] else None
            row[m] = dict(meanJ=mj, n=n, dJ=dJ, rel=rel, big=bool(dJ >= 0.05 or (rel is not None and rel >= 0.5)))
        out[lab] = row
    return out
R["M2s"] = scan("M2s", ["thr5", "thr15", "thr33", "rst0", "rst10", "rejoin300", "per1", "per10", "loss20", "erep05", "delay5", "trueobs", "hold"], "M2", "thr_obs")
R["R21"] = scan("R21", ["pos0.02", "pos0.05", "pos0.2"], "M1_fast", "A")
R["R22"] = scan("R22", ["es0.001_st0", "es0.01_st0", "es0.03_st0", "es0.1_st0", "es0.001_same", "es0.03_same", "es0.1_same"], "M1_fast", "A")
R["R23"] = scan("R23", ["ph5", "ph10", "ph20", "fail5", "fail10"], "M1_fast", "A")
R["R26"] = scan("R26", ["dt0.5", "dt2", "dt5"], "M1_fast", "A")
R["R27"] = scan("R27", ["gerr1", "gerr3"], "M1_fast", "A")
R["R28"] = scan("R28", ["rice5.5", "rice3.2", "rice-4.3"], "M1_fast", "A")
R["M1B"] = scan("M1B", ["yuB", "stress"], "M1_fast", "A")
# R21 P-DWS 退化 ΔJ(σ) 的整簇区间(按种子聚合,n=20)
tb20 = np.random.default_rng(0).integers(0, 20, (10000, 20))
tb10 = np.random.default_rng(0).integers(0, 10, (10000, 10))
def seed_delta(spec, lab, base_spec, base_lab, m):
    v = []
    for s in S20:
        ds = []
        for (N, rho) in CELLS:
            K = {9: 20, 16: 40}[N]
            ds.append(J[(spec, lab, N, K, s, rho)][m] - J[(base_spec, base_lab, N, K, s, rho)][m])
        v.append(np.mean(ds))
    v = np.array(v); bm = v[tb20].mean(axis=1)
    return dict(mean=float(v.mean()), ci=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))])
R["R21_pdws_dJ"] = {lab: seed_delta("R21", lab, "M1_fast", "A", "pdws") for lab in ["pos0.02", "pos0.05", "pos0.2"]}
R["R28_dJ"] = {lab: {m: seed_delta("R28", lab, "M1_fast", "A", m) for m in CORE5} for lab in ["rice5.5", "rice3.2", "rice-4.3"]}
# M1B 排名一致性(Kendall τ,快方法,ρ 全部 8 格平均)和溢出增益
from scipy.stats import kendalltau
M1Bm = ["pdws", "dws0", "dws0_nospill"] + FAST10
rk = {}
for lab, (spec, l2) in {"A": ("M1_fast", "A"), "yuB": ("M1B", "yuB"), "stress": ("M1B", "stress")}.items():
    rk[lab] = {m: pooled(spec, l2, m)[0] for m in M1Bm}
R["M1B_kendall"] = {lab: float(kendalltau([rk["A"][m] for m in M1Bm], [rk[lab][m] for m in M1Bm]).statistic) for lab in ("yuB", "stress")}
R["M1B_spill_gain"] = {lab: rk[lab]["dws0_nospill"] - rk[lab]["dws0"] for lab in ("A", "yuB", "stress")}
R["M1B_meanJ"] = rk
# R24 每个 (N,K) 的平均 J 与相对最强核心对照
R24 = {}
for N, (sc, Ks) in {4: (1.0, [6, 9, 12, 16]), 9: (1.0, [14, 20, 27, 36]), 16: (2.0, [24, 35, 48, 64]), 25: (2.5, [38, 55, 75, 100])}.items():
    for K in Ks:
        spec = "M1_fast" if (N, K) == (9, 20) else "R24"; lab = "A"
        row = {}
        for m in CORE5:
            v = [J.get((spec, lab, N, K, s, rho), {}).get(m) for s in S20 for rho in (1.0, 1.2)]
            v = [x for x in v if x is not None]
            row[m] = float(np.mean(v)) if v else None
        bo = min(CORE4, key=lambda m: row[m])
        row["best_core"] = bo; row["pdws_minus_best"] = row["pdws"] - row[bo]
        R24[f"N{N}K{K}"] = row
R["R24"] = R24
# L1:各 λ 下 P-DWS(λ) 与 P-DWS(0.5) 的平均 J_λ
R["L1"] = {lam: dict(pdws_lam=pooled("L1", f"lam{lam:g}", "pdws", S40)[0], pdws05=pooled("M1_fast", "A", "pdws", S40, lam=lam)[0],
                     **{o: pooled("M1_fast", "A", o, S40, lam=lam)[0] for o in CORE4}) for lam in (0.0, 0.25, 0.75, 1.0)}
# M1-abl 分解(ρ≥1.0 六格,按种子聚合 n=40):溢出信息价值 = J(pdws_nospill) − J(pdws)
tb40 = np.random.default_rng(0).integers(0, 40, (10000, 40))
def dec(mA, specA, mB, specB, cells):
    v = []
    for s in S40:
        ds = []
        for (N, rho) in cells:
            K = {9: 20, 16: 40}[N]
            ds.append(J[(specA, "A", N, K, s, rho)][mA] - J[(specB, "A", N, K, s, rho)][mB])
        v.append(np.mean(ds))
    v = np.array(v); bm = v[tb40].mean(axis=1)
    return dict(mean=float(v.mean()), ci=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))])
C6 = [c for c in CELLS if c[1] >= 1.0]
R["M1abl_decomp"] = dict(spill_value_pdws=dec("pdws_nospill", "M1_abl", "pdws", "M1_fast", C6),
                         spill_value_dws0=dec("dws0_nospill", "M1_fast", "dws0", "M1_fast", C6))
R["M1abl_meanJ"] = table("M1_abl", "A", None, None, ["greedy_s", "soc02_s", "xu_all_s", "fluid_rs_s", "pdws_nospill", "pdws_sq", "pdws_nomem", "pdws_eLin", "rec_clip", "rec_fix", "s1_untuned"], [], S40, S40)
# C1 平均 J(线性、曲线A,各 C、两臂与对照)
C1 = {}
for v in ("lin", "A"):
    for C in (150, 300, 600, 1200, 2400):
        C1[f"{v}|c{C}"] = {m: pooled(f"C1_c{C}", f"c{C}_{v}", m)[0] for m in ("pdws", "pdws_Vc", "dws0", "greedy")}
R["C1_meanJ"] = C1
# C1 LP 下界:N9 ρ1.2 seeds 81000~81009 线性
lp = {}
for d in RAW["C1_LP"]:
    for tag, r in d["res"].items():
        lp[(d["label"], d["seed"], tag)] = r
R["C1_LP_status"] = sorted({(k[2], str(v.get("status")), v.get("obj") is not None) for k, v in lp.items()})
gapC = {}
for C in (150, 300, 600, 1200, 2400):
    lab = f"c{C}_lin"; rows = {}
    for m in ("pdws_Vc", "pdws", "dws0", "greedy"):
        d_ = []
        for s in S10:
            r_ = lp.get((lab, s, "exact:lp"))
            lb = r_.get("obj") if r_ else None
            j = J.get((f"C1_c{C}", lab, 9, 20, s, 1.2), {}).get(m)
            d_.append(None if (lb is None or j is None) else j - lb)
        ok = [x for x in d_ if x is not None]
        rows[m] = dict(mean=float(np.mean(ok)) if ok else None, n=len(ok), per_seed=d_)
    rows["LB_mean"] = float(np.mean([lp[(lab, s, "exact:lp")]["obj"] for s in S10 if lp.get((lab, s, "exact:lp"), {}).get("obj") is not None]))
    gapC[C] = rows
capinf = [lp.get(("c300_lin", s, "exact:lp_capinf"), {}).get("obj") for s in S10]
R["C1_LP"] = dict(by_C={str(k): v for k, v in gapC.items()}, capinf_c300=capinf, capinf_mean=float(np.mean([x for x in capinf if x is not None])))
seq = [gapC[C]["pdws_Vc"]["mean"] for C in (300, 600, 1200, 2400)]
mono = all(seq[i + 1] <= seq[i] + 1e-15 for i in range(3))
pd = []
for i, s in enumerate(S10):
    a, b = gapC[2400]["pdws_Vc"]["per_seed"][i], gapC[300]["pdws_Vc"]["per_seed"][i]
    if a is not None and b is not None: pd.append(a - b)
pd = np.array(pd)
if len(pd) == 10:
    bm = pd[tb10].mean(axis=1); ci = [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]
else:
    ci = [None, None]
R["C1_prediction"] = dict(pdws_Vc_meanJminusLB_300_600_1200_2400=seq, monotone_nonincreasing=mono, diff_2400_minus_300_mean=float(pd.mean()) if len(pd) else None,
                          ci95=ci, n=len(pd), holds=bool(mono and ci[1] is not None and ci[1] <= 0))
# R25
r25 = []
for d in sorted(RAW["R25"], key=lambda x: (x["rho_net"], x["seed"])):
    mi = d["res"].get("exact:milp", {}); lpp = d["res"].get("exact:lp", {})
    ub = mi.get("obj") if mi.get("has_x") else None
    lbs = [x for x in (mi.get("bound"), lpp.get("obj")) if x is not None]
    lb = max(lbs) if lbs else None
    r25.append(dict(seed=d["seed"], rho=d["rho_net"], UB=ub, milp_bound=mi.get("bound"), LP=lpp.get("obj"), LB=lb,
                    gap=(ub - lb) / ub if (ub and lb is not None) else None, status=mi.get("status"), msg=(mi.get("msg") or "")[:80],
                    mip_gap=mi.get("mip_gap"), solve_sec=mi.get("solve_sec"), settle_diff=mi.get("settle_diff"), J_settle=mi.get("J_settle"),
                    lp_status=lpp.get("status"), err=list(d.get("err", {}))))
R["R25"] = r25
R["R25_methods_present"] = sorted({m for d in RAW["R25"] for m in d.get("res", {})})
# 规则判定(读 summ 结果)
rows = json.load(open(SUMM))
T = {(r["family"], r["id"]): r for r in rows}
def tiers(fam, pref=None, cells=None):
    out = []
    for (f, i), r in T.items():
        if f != fam: continue
        if pref and not i.startswith(pref): continue
        if cells and not any(i.endswith(c) for c in cells): continue
        out.append((i, r["tier"]))
    return sorted(out)
C6s = ["N9ρ1", "N9ρ1.1", "N9ρ1.2", "N16ρ1", "N16ρ1.1", "N16ρ1.2"]
def isC6(i): return any(i.endswith("|" + c) for c in C6s)
cnt = lambda L: dict(sorted(__import__("collections").Counter(t for _, t in L).items()))
rules = {}
fm1_base = [(i, r["tier"]) for (f, i), r in T.items() if f == "FM1" and isC6(i) and not i.startswith("pdws>dws0")]
rules["M1 对 12 基线 ρ≥1.0 六格全胜"] = dict(count=cnt(fm1_base), holds=all(t == "胜" for _, t in fm1_base))
fm1_d0 = [(i, r["tier"]) for (f, i), r in T.items() if f == "FM1" and i.startswith("pdws>dws0|")]
fe1 = [(i, r["tier"]) for (f, i), r in T.items() if f == "FE1"]
rules["M1 对 DWS-0"] = dict(FM1=sorted(fm1_d0), FE1=sorted(fe1))
ff1a = [(i, r["tier"]) for (f, i), r in T.items() if f == "FF1" and i.startswith("pdws>") and isC6(i)]
ff1b = [(i, r["tier"]) for (f, i), r in T.items() if f == "FF1" and i.startswith("pdws_nospill>") and isC6(i)]
rules["FF1(a) 六格对 4 个 _s 全胜/小胜"] = dict(count=cnt(ff1a), holds=all(t in ("胜", "小胜") for _, t in ff1a))
rules["FF1(b) 六格对 12 基线全胜/小胜"] = dict(count=cnt(ff1b), holds=all(t in ("胜", "小胜") for _, t in ff1b),
                                       fails=sorted(i for i, t in ff1b if t not in ("胜", "小胜")))
for o, need in (("pdws_nomem", 4), ("pdws_sq", 4)):
    L = [(i, r["tier"]) for (f, i), r in T.items() if f == "FF2" and i.startswith(f"pdws>{o}|") and isC6(i)]
    rules[f"FF2 {o} 六格≥4 格胜/小胜"] = dict(count=cnt(L), holds=sum(t in ("胜", "小胜") for _, t in L) >= need)
L = [(i, r["tier"]) for (f, i), r in T.items() if f == "FF2" and i.startswith("pdws>pdws_eLin|")]
rules["FF2 pdws_eLin 八格"] = dict(tiers=sorted(L))
fm1l = [(i, r["tier"]) for (f, i), r in T.items() if f == "FM1L" and isC6(i) and not i.startswith("pdws>dws0")]
rules["M1L 对 12 基线 ρ≥1.0 全胜"] = dict(count=cnt(fm1l), holds=all(t == "胜" for _, t in fm1l))
fm2 = [(i, r["tier"]) for (f, i), r in T.items() if f == "FM2" and isC6(i) and not i.startswith("pdws>dws0")]
rules["M2 对 10 基线 ρ≥1.0 全胜"] = dict(count=cnt(fm2), holds=all(t == "胜" for _, t in fm2))
rules["M2 对 DWS-0"] = sorted((i, r["tier"]) for (f, i), r in T.items() if f == "FM2" and i.startswith("pdws>dws0|"))
for fam in ("FM1B", "FM2s", "FR21", "FR22", "FR23", "FR24", "FR26", "FR27", "FR28", "FL1", "FC1"):
    by = defaultdict(list)
    for (f, i), r in T.items():
        if f == fam:
            by[i.split("|")[0]].append((i.split("|")[-1], r["tier"]))
    rules[f"{fam} 每档"] = {k: dict(all_win=all(t in ("胜", "小胜") for _, t in v), tiers=sorted(v)) for k, v in sorted(by.items())}
L = [(i, r["tier"]) for (f, i), r in T.items() if f == "FL1b"]
rules["FL1b ≥3 个 λ 胜/小胜"] = dict(tiers=sorted(L), holds=sum(t in ("胜", "小胜") for _, t in L) >= 3)
st0 = [(i, r["tier"]) for (f, i), r in T.items() if f == "FR22" and "_st0|" in i]
rules["R22 结算 ε=0 四组全胜/小胜"] = dict(count=cnt(st0), holds=all(t in ("胜", "小胜") for _, t in st0))
pd_ok = [x for x in r25 if x["LB"] is not None]
rules["R25 接近最优"] = "无法判定:正式输出里没有核心 5 法在 R25 实例上的 J(只跑了 MILP 与 LP)"
R["rules"] = rules
R["tier_counts_all"] = cnt([(r["id"], r["tier"]) for r in rows])
R["sig_all_count"] = sum(r["sig_all"] for r in rows)
json.dump(R, open(PRE + ".json", "w"), ensure_ascii=False, indent=1, default=str)
print("ok", PRE + ".json")
