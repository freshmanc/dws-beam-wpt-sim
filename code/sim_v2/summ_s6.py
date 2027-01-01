"""sim_v2/summ_s6.py —— 正式实验汇总:按预注册第 5 节的 18 个检验族(718 个检验)一次算完。

用法:python summ_s6.py OUT_DIR --code CODE_SHA [--s40 81000 81040] [--s20 81000 81020] [--r24_drop 25:100 …] [--report 前缀]
      python summ_s6.py --selftest            (合成数据自检:植入已知效应,核对检验、TOST、Holm、聚合、剔除、五档、去重与校验)
OUT_DIR 里每个 spec 一个文件 <spec 名>.jsonl(run.py 的输出)。

做法(预注册第 5 节):
- 配对差 d = J_o − J_m(正数 = 被评价方法 m 好),|d| ≤ 1e-12 记 0(平)。
- 单元:“按格”= 一格内每个种子一个单元;“按种子聚合”= 每个种子把它在本档位全部格(N9、N16 都算)的配对差取平均,
  一个种子一个单元(同一种子跨 ρ、跨 N 共用停机与轨迹随机流,所以跨格合并时以种子为独立单元)。
- 差异检验:scipy.stats.wilcoxon(单元值, alternative="two-sided", zero_method="wilcox", method="auto");全部为 0 时 p=1(全平)。
- 等价检验(FE1):两个单侧 Wilcoxon,对 d+δ 检验 "greater"、对 d−δ 检验 "less",δ=0.005,p = 两者较大值。
- 族内 Holm(α=0.05);另把全部 718 个检验合成一族做一次 Holm(跨族汇总句子要用它)。
- 效应量:mean(d)(零差按 0 计)、HL(全部单元值含零差的 Walsh 平均的中位数)、95% 整簇 bootstrap 区间(10000 次,百分位法)、
  匹配对秩双列相关 r_rb = (W⁺−W⁻)/(W⁺+W⁻)、胜/平/负、非零单元数;R = Σ平均J(o)/Σ平均J(m) − 1 及其区间。
- bootstrap 下标表:每个单元数 n 一张,numpy default_rng(0).integers(0, n, (10000, n)),所有比较共用;按单元(种子)整簇重抽。
- 单元剔除:单元里任一配对缺值、出错、超时或非有限 → 剔除该单元;剔除数 ≤ 单元数的 10% 照常检验并报剔除数,超过记“未完成”、p=1。族大小不变。
- 五档:胜 / 小胜 / 测不出差别 / 小输 / 输 / 方向不一致(最小有效差 0.01),另给论文写法列。
- 校验(不过就报错停下):同一去重键多行;code_sha 不等于 --code;配对两行的实例描述量(load_mW、off_frac、n_events、load_mW_scaled)不等。
  consist 既不是 ok 也不是“记录(dt≥2)”的行列出来(按偏离规则查 bug),不自动剔除。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

B_BOOT = 10000
ALPHA = 0.05
MIN_EFF = 0.01
DELTA_EQ = 0.005
ZERO = 1e-12
EXCL_MAX = 0.10
CORE4 = ["dws0", "greedy", "soc02", "fluid_rs"]
FAST10 = ["greedy", "soc0", "soc02", "xu_all", "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs", "haste_h1"]
SLOW = ["greedy_pred", "haste_fn1"]
RHOS = [0.9, 1.0, 1.1, 1.2]
MAIN_CASES = [(9, 20, 1.0), (16, 40, 2.0)]
M2S_LEVELS = ["thr5", "thr15", "thr33", "rst0", "rst10", "rejoin300", "per1", "per10", "loss20", "erep05", "delay5", "trueobs", "hold"]
R22_LEVELS = ["es0.001_st0", "es0.01_st0", "es0.03_st0", "es0.1_st0", "es0.001_same", "es0.03_same", "es0.1_same"]
R24_GRID = {4: (1.0, [6, 9, 12, 16]), 9: (1.0, [14, 20, 27, 36]), 16: (2.0, [24, 35, 48, 64]), 25: (2.5, [38, 55, 75, 100])}
R24_DROP = []          # 冻结前按预注册第 4.10 节删去的 (N, K),冻结时写死
INST_DESC = ("load_mW", "off_frac", "n_events", "load_mW_scaled")
WRITE = {"胜": "显著更低,差 ≥1 个百分点", "小胜": "统计上更低,但差不到 1 个百分点", "测不出差别": "测不出差别",
         "小输": "统计上更高,差不到 1 个百分点", "输": "显著更高,差 ≥1 个百分点", "方向不一致": "单列,照写",
         "未完成": "未完成(剔除过多)", "测不出差别(全平)": "测不出差别(全平)", "等价": "在 ±0.005 内等价", "不能判等价": "不能判等价"}


# ── 读数据 ─────────────────────────────────────────────────────────────────────
class Store:
    def __init__(self, out_dir, code=None):
        self.J, self.U, self.desc = {}, {}, {}
        self.bad_consist, self.errors, self.files = [], [], {}
        seen = set()
        for fn in sorted(os.listdir(out_dir)):
            if not fn.endswith(".jsonl"):
                continue
            spec = fn[:-6]
            n = 0
            for ln, l in enumerate(open(os.path.join(out_dir, fn))):
                if not l.strip():
                    continue
                d = json.loads(l)
                n += 1
                key = (d.get("exp"), d["N"], d.get("K"), float(d.get("sc")), d["seed"], d["rho_net"], d["label"], d.get("cfg_hash"),
                       d.get("T"), d.get("T_score"), tuple(d["methods"]), d.get("code_sha"))
                if key in seen:
                    raise SystemExit(f"去重键重复:{fn} 第 {ln + 1} 行 {key}")
                seen.add(key)
                if code is not None and d.get("code_sha") != code:
                    raise SystemExit(f"code_sha 不符:{fn} 第 {ln + 1} 行 {d.get('code_sha')} ≠ {code}")
                ik = (spec, d["label"], d["N"], d["K"], float(d["sc"]), d["seed"], d["rho_net"])
                info = d.get("info", {})
                ds = {k: info.get(k) for k in INST_DESC if k in info}
                if ik in self.desc and self.desc[ik] != ds:
                    raise SystemExit(f"同一实例描述量不一致:{ik}")
                self.desc[ik] = ds
                for m, j in d.get("J", {}).items():
                    if m in self.J.get(ik, {}):
                        raise SystemExit(f"同一实例同一方法出现两次:{ik} {m}")
                    self.J.setdefault(ik, {})[m] = j
                    self.U.setdefault(ik, {})[m] = d.get("U", {}).get(m)
                for m, v in d.get("consist", {}).items():
                    if v != "ok" and not str(v).startswith("记录(dt≥2)"):
                        self.bad_consist.append((ik, m, v))
                for m, v in d.get("err", {}).items():
                    self.errors.append((ik, m, v[-200:] if isinstance(v, str) else v))
            self.files[spec] = n

    def get(self, src, unit):
        spec, label, method, lam = src
        N, K, sc, seed, rho = unit
        ik = (spec, label, N, K, float(sc), seed, rho)
        if lam is None:
            return self.J.get(ik, {}).get(method)
        U = self.U.get(ik, {}).get(method)
        if U is None:
            return None
        U = np.asarray(U, dtype=float)
        return float((1 - lam) * U.mean() + lam * U.max())

    def desc_of(self, src, unit):
        N, K, sc, seed, rho = unit
        return self.desc.get((src[0], src[1], N, K, float(sc), seed, rho))


# ── 统计 ───────────────────────────────────────────────────────────────────────
_TAB = {}


def boot_table(n):
    if n not in _TAB:
        _TAB[n] = np.random.default_rng(0).integers(0, n, (B_BOOT, n))
    return _TAB[n]


def hodges_lehmann(d):
    d = np.asarray(d, dtype=float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2.0))


def _clean(d):
    d = np.asarray(d, dtype=float)
    return np.where(np.abs(d) <= ZERO, 0.0, d)


def wilcoxon_p(d, alternative="two-sided"):
    from scipy.stats import wilcoxon
    d = _clean(d)
    if not np.any(d != 0):
        return 1.0, True
    return float(wilcoxon(d, alternative=alternative, zero_method="wilcox", method="auto").pvalue), False


def tost_p(d, delta=DELTA_EQ):
    d = np.asarray(d, dtype=float)
    p1, _ = wilcoxon_p(d + delta, "greater")
    p2, _ = wilcoxon_p(d - delta, "less")
    return max(p1, p2)


def rank_biserial(d):
    from scipy.stats import rankdata
    d = _clean(d)
    nz = d[d != 0]
    if len(nz) == 0:
        return 0.0
    r = rankdata(np.abs(nz))
    wp, wm = r[nz > 0].sum(), r[nz < 0].sum()
    return float((wp - wm) / (wp + wm))


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    m = len(ps)
    order = np.argsort(ps, kind="mergesort")
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[idx]))
        adj[idx] = run
    return adj


def tier(sig, hl, mean):
    if not sig:
        return "测不出差别"
    if hl > 0 and mean > 0:
        return "胜" if mean >= MIN_EFF else "小胜"
    if hl < 0 and mean < 0:
        return "输" if mean <= -MIN_EFF else "小输"
    return "方向不一致"


def stats_units(dv, so, sm, tost=False):
    """dv:每个单元的值(按格=该种子的 d;按种子聚合=该种子各格 d 的平均);so/sm:每个单元的 Σ_格 J_o、Σ_格 J_m(算 R)。"""
    dv = _clean(dv)
    n = len(dv)
    if n == 0:
        return dict(n=0, p=1.0, all_tie=True, mean=float("nan"), hl=float("nan"), ci=[None, None], rrb=0.0, wtl=[0, 0, 0], nnz=0, R=None, R_ci=[None, None])
    p, allt = wilcoxon_p(dv)
    if tost:
        p = tost_p(dv)
    idx = boot_table(n)
    bm = dv[idx].mean(axis=1)
    SO, SM = np.asarray(so), np.asarray(sm)
    R = float(SO.sum() / SM.sum() - 1.0) if SM.sum() > 0 else None
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = SM[idx].sum(axis=1)
        Rb = np.where(bs > 0, SO[idx].sum(axis=1) / bs - 1.0, np.nan)
    return dict(n=n, p=float(p), all_tie=bool(allt and not tost), mean=float(dv.mean()), hl=hodges_lehmann(dv),
                ci=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))], rrb=rank_biserial(dv),
                wtl=[int((dv > 0).sum()), int((dv == 0).sum()), int((dv < 0).sum())], nnz=int((dv != 0).sum()),
                R=R, R_ci=([float(np.nanpercentile(Rb, 2.5)), float(np.nanpercentile(Rb, 97.5))] if np.isfinite(Rb).any() else [None, None]))


# ── 检验族(预注册第 5.2 节)────────────────────────────────────────────────
def U(cases, rhos, seeds):
    return [(N, K, sc, s, r) for (N, K, sc) in cases for r in rhos for s in seeds]


def families(S40, S20):
    """[(族名, [比较])],比较 = dict(id, m=(spec,label,method,λ), o=(…), units=[实例], agg="cell"|"seed", tost=bool)。"""
    F = []
    def bycell(L, cid, m, o, cases, rhos, seeds, tost=False):
        for (N, K, sc) in cases:
            for r in rhos:
                L.append(dict(id=f"{cid}|N{N}ρ{r:g}", m=m, o=o, units=U([(N, K, sc)], [r], seeds), agg="cell", tost=tost))
    def byseed(L, cid, m, o, us):
        L.append(dict(id=cid, m=m, o=o, units=us, agg="seed", tost=False))
    P1 = ("M1_fast", "A", "pdws", None)
    L = []
    for o in ["dws0", "dws0_nospill"] + FAST10:
        bycell(L, f"pdws>{o}", P1, ("M1_fast", "A", o, None), MAIN_CASES, RHOS, S40)
    for o in SLOW:
        bycell(L, f"pdws>{o}", P1, ("M1_slow", "A", o, None), MAIN_CASES, RHOS, S40)
    F.append(("FM1", L))
    L = []
    bycell(L, "pdws≈dws0", P1, ("M1_fast", "A", "dws0", None), MAIN_CASES, RHOS, S40, tost=True)
    F.append(("FE1", L))
    L = []
    for o in ["greedy_s", "soc02_s", "xu_all_s", "fluid_rs_s"]:
        bycell(L, f"pdws>{o}", P1, ("M1_abl", "A", o, None), MAIN_CASES, RHOS, S40)
    for o in FAST10:
        bycell(L, f"pdws_nospill>{o}", ("M1_abl", "A", "pdws_nospill", None), ("M1_fast", "A", o, None), MAIN_CASES, RHOS, S40)
    for o in SLOW:
        bycell(L, f"pdws_nospill>{o}", ("M1_abl", "A", "pdws_nospill", None), ("M1_slow", "A", o, None), MAIN_CASES, RHOS, S40)
    F.append(("FF1", L))
    L = []
    for o in ["pdws_sq", "pdws_nomem", "pdws_eLin"]:
        bycell(L, f"pdws>{o}", P1, ("M1_abl", "A", o, None), MAIN_CASES, RHOS, S40)
    F.append(("FF2", L))
    L = []
    PL = ("M1L_fast", "lin", "pdws", None)
    for o in ["dws0", "dws0_nospill"] + FAST10:
        bycell(L, f"pdws>{o}", PL, ("M1L_fast", "lin", o, None), MAIN_CASES, RHOS, S40)
    for o in SLOW:
        bycell(L, f"pdws>{o}", PL, ("M1L_slow", "lin", o, None), MAIN_CASES, [1.0, 1.2], S20)
    F.append(("FM1L", L))
    L = []
    for o in ["dws0"] + FAST10:
        bycell(L, f"pdws>{o}", ("M2", "thr_obs", "pdws", None), ("M2", "thr_obs", o, None), MAIN_CASES, RHOS, S40)
    F.append(("FM2", L))
    def scan(name, spec, labels):
        L = []
        for lab in labels:
            for o in CORE4:
                byseed(L, f"{lab}|pdws>{o}", (spec, lab, "pdws", None), (spec, lab, o, None), U(MAIN_CASES, RHOS, S20))
        F.append((name, L))
    scan("FM1B", "M1B", ["yuB", "stress"])
    scan("FM2s", "M2s", M2S_LEVELS)
    scan("FR21", "R21", ["pos0.02", "pos0.05", "pos0.2"])
    scan("FR22", "R22", R22_LEVELS)
    scan("FR23", "R23", ["ph5", "ph10", "ph20", "fail5", "fail10"])
    L = []
    for N, (sc, Ks) in R24_GRID.items():
        for K in Ks:
            if (N, K) in R24_DROP:
                continue
            spec = "M1_fast" if (N, K) == (9, 20) else "R24"
            for o in CORE4:
                byseed(L, f"N{N}K{K}|pdws>{o}", (spec, "A", "pdws", None), (spec, "A", o, None), U([(N, K, sc)], [1.0, 1.2], S20))
    F.append(("FR24", L))
    scan("FR26", "R26", ["dt0.5", "dt2", "dt5"])
    scan("FR27", "R27", ["gerr1", "gerr3"])
    scan("FR28", "R28", ["rice5.5", "rice3.2", "rice-4.3"])
    L = []
    for lam in (0.0, 0.25, 0.75, 1.0):
        for o in CORE4:
            byseed(L, f"λ{lam:g}|pdws>{o}", ("L1", f"lam{lam:g}", "pdws", None), ("M1_fast", "A", o, lam), U(MAIN_CASES, RHOS, S40))
    F.append(("FL1", L))
    L = []
    for lam in (0.0, 0.25, 0.75, 1.0):
        byseed(L, f"λ{lam:g}|pdws(λ)>pdws(0.5)", ("L1", f"lam{lam:g}", "pdws", None), ("M1_fast", "A", "pdws", lam), U(MAIN_CASES, RHOS, S40))
    F.append(("FL1b", L))
    L = []
    for v in ("lin", "A"):
        byseed(L, f"{v}|c300|pdws>dws0", ("C1_c300", f"c300_{v}", "pdws", None), ("C1_c300", f"c300_{v}", "dws0", None), U(MAIN_CASES, RHOS, S20))
        for C in (150, 600, 1200, 2400):
            for arm in ("pdws", "pdws_Vc"):
                byseed(L, f"{v}|c{C}|{arm}>dws0", (f"C1_c{C}", f"c{C}_{v}", arm, None), (f"C1_c{C}", f"c{C}_{v}", "dws0", None), U(MAIN_CASES, RHOS, S20))
    F.append(("FC1", L))
    return F


def _groups(c):
    return {((u[0], u[2], u[3], u[4]) if c["agg"] == "cell" else u[3]) for u in c["units"]}


def _units_values(store, c):
    """按单元聚合:返回 (单元值, ΣJo, ΣJm, 应有单元数, 剔除数)。"""
    groups = defaultdict(list)
    for u in c["units"]:
        key = (u[0], u[2], u[3], u[4]) if c["agg"] == "cell" else u[3]
        groups[key].append(u)
    dv, so, sm = [], [], []
    excl = 0
    for key in sorted(groups):
        ds, jo_, jm_ = [], [], []
        ok = True
        for u in groups[key]:
            jm, jo = store.get(c["m"], u), store.get(c["o"], u)
            if jm is None or jo is None or not (math.isfinite(jm) and math.isfinite(jo)):
                ok = False; break
            a, b = store.desc_of(c["m"], u), store.desc_of(c["o"], u)
            common = set(a or {}) & set(b or {})
            if any(a[k] != b[k] for k in common):
                raise SystemExit(f"配对实例描述量不等:{c['id']} {u} {a} {b}")
            ds.append(jo - jm); jo_.append(jo); jm_.append(jm)
        if not ok:
            excl += 1; continue
        dv.append(float(np.mean(ds))); so.append(float(np.sum(jo_))); sm.append(float(np.sum(jm_)))
    return np.asarray(dv), so, sm, len(groups), excl


def evaluate(store, F):
    rows = []
    for fam, comps in F:
        for c in comps:
            dv, so, sm, n_exp, excl = _units_values(store, c)
            st = stats_units(dv, so, sm, tost=c["tost"])
            inc = excl > math.floor(EXCL_MAX * n_exp + 1e-9)
            st.update(family=fam, id=c["id"], agg=c["agg"], units_expected=n_exp, excluded=excl, incomplete=inc, tost=c["tost"])
            if inc:
                st["p"] = 1.0
            rows.append(st)
    for fam, _ in F:
        idx = [i for i, r in enumerate(rows) if r["family"] == fam]
        adj = holm([rows[i]["p"] for i in idx])
        for i, a in zip(idx, adj):
            r = rows[i]
            r["p_holm"] = float(a)
            if r["incomplete"]:
                r["tier"] = "未完成"
            elif r["tost"]:
                r["tier"] = "等价" if a <= ALPHA else "不能判等价"
            elif r["all_tie"]:
                r["tier"] = "测不出差别(全平)"
            else:
                r["tier"] = tier(a <= ALPHA, r["hl"], r["mean"])
            r["write"] = WRITE[r["tier"]]
    adjg = holm([r["p"] for r in rows])
    for r, a in zip(rows, adjg):
        r["p_holm_all"] = float(a)
        r["sig_all"] = bool(a <= ALPHA) and not r["incomplete"]
    return rows


def min_detectable(m, n):
    """n 个单元全部非零同号时精确双侧 p = 2/2^k(k 个非零),要过阈值 0.05/m 的最少 k;超过 n 返回 None。"""
    k = 1
    while 2.0 / 2 ** k > ALPHA / m:
        k += 1
    return k if k <= n else None


def report(rows, F, store, prefix):
    total = len(rows)
    lines = ["# 检验汇总(summ_s6.py)", ""]
    lines.append("读入文件:" + "、".join(f"{k}({v} 行)" for k, v in sorted(store.files.items())))
    lines.append(f"consist 异常行:{len(store.bad_consist)};出错/超时记录:{len(store.errors)}")
    lines += ["", "## 可检出门槛(全部非零同号时的最少单元数;None = 单元数不够)", "```", "族     检验数  单元数  族内最严阈值  族内门槛  全体门槛"]
    for fam, comps in F:
        m = len(comps)
        nu = max(len(_groups(c)) for c in comps)
        lines.append(f"{fam:6s} {m:5d}   {nu:5d}   {ALPHA / m:.3g}       {min_detectable(m, nu)}        {min_detectable(total, nu)}")
    lines += [f"全体   {total:5d}", "```"]
    for fam, comps in F:
        lines += ["", f"## {fam}({len(comps)} 个检验,族内 Holm)", "```",
                  "比较                               单元 剔除 胜/平/负    mean(d)   HL        95%区间              r_rb    R        p          p_Holm     全体显著 档 / 写法"]
        for r in rows:
            if r["family"] != fam:
                continue
            ci = r["ci"]
            cis = f"[{ci[0]:+.4f},{ci[1]:+.4f}]" if ci[0] is not None else "[—]"
            Rs = f"{r['R'] * 100:+6.1f}%" if r["R"] is not None else "   —  "
            lines.append(f"{r['id'][:34]:34s} {r['n']:4d} {r['excluded']:3d} {'/'.join(map(str, r['wtl'])):11s} {r['mean']:+.5f} {r['hl']:+.5f} {cis:21s} "
                         f"{r['rrb']:+.3f} {Rs} {r['p']:.3e} {r['p_holm']:.3e} {'是' if r['sig_all'] else '否'}       {r['tier']} / {r['write']}")
        lines.append("```")
    cnt = defaultdict(int)
    for r in rows:
        cnt[r["tier"]] += 1
    lines += ["", "## 档位计数(族内 Holm)", "```"] + [f"{k}:{v}" for k, v in sorted(cnt.items())] + ["```"]
    open(prefix + ".md", "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(prefix + ".json", "w"), ensure_ascii=False, indent=0)
    return lines


# ── 合成数据自检 ─────────────────────────────────────────────────────────────
def selftest():
    import tempfile
    from scipy.stats import wilcoxon
    ok = True
    def chk(name, c):
        nonlocal ok
        ok &= bool(c); print(("过  " if c else "不过") + " " + name, flush=True)
    chk("Holm 与手算一致", np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]))
    chk("HL 含零差:[0,0,3] 的 Walsh 平均 {0,0,0,1.5,1.5,3} 中位数 0.75;[1,2,3] → 2", hodges_lehmann([0, 0, 3]) == 0.75 and hodges_lehmann([1, 2, 3]) == 2.0)
    chk("r_rb 全正=1", rank_biserial([0.1, 0.2, 0.3]) == 1.0)
    chk("五档", tier(True, 0.1, 0.02) == "胜" and tier(True, 0.1, 0.005) == "小胜" and tier(False, 1, 1) == "测不出差别"
        and tier(True, -0.1, -0.005) == "小输" and tier(True, -0.1, -0.02) == "输" and tier(True, 0.1, -0.001) == "方向不一致")
    chk("门槛:m=718、n=20 → 15;m=112、n=40 → 13", min_detectable(718, 20) == 15 and min_detectable(112, 40) == 13)
    rng0 = np.random.default_rng(5)
    deq = rng0.normal(0.0, 0.001, 40)
    chk("TOST:差 ~N(0,0.001²) 时 p 很小;差 ~0.02 时 p≈1", tost_p(deq) < 1e-6 and tost_p(deq + 0.02) > 0.9)
    tb = boot_table(20)
    chk("bootstrap 下标表 = default_rng(0).integers(0,20,(10000,20))", np.array_equal(tb, np.random.default_rng(0).integers(0, 20, (B_BOOT, 20))))
    S40 = list(range(93400, 93440)); S20 = S40[:20]
    F = families(S40, S20)
    sizes = {f: len(c) for f, c in F}
    want = dict(FM1=112, FE1=8, FF1=128, FF2=24, FM1L=104, FM2=88, FM1B=8, FM2s=52, FR21=12, FR22=28, FR23=20, FR24=64,
                FR26=12, FR27=8, FR28=12, FL1=16, FL1b=4, FC1=18)
    chk(f"18 个族、大小与预注册一致(合计 {sum(sizes.values())})", sizes == want and sum(sizes.values()) == 718)
    rng = np.random.default_rng(123)
    tmp = tempfile.mkdtemp()
    need = defaultdict(lambda: defaultdict(set))
    for fam, comps in F:
        for c in comps:
            for side in ("m", "o"):
                spec, lab, meth, lam = c[side]
                for u in c["units"]:
                    need[spec][(lab, u)].add(meth)
    seed_eff = {s: rng.uniform(0.05, 0.2) for s in S40}
    for spec, d in need.items():
        with open(os.path.join(tmp, spec + ".jsonl"), "w") as f:
            for (lab, u), ms in d.items():
                N, K, sc, seed, rho = u
                J, Uv_ = {}, {}
                for m in sorted(ms):
                    Uv = np.clip(seed_eff[seed] + rng.normal(0, 0.02, K), 0, 1)
                    if m == "pdws" and spec == "M1_fast":
                        Uv = np.clip(Uv - 0.02, 0, 1)
                    Uv_[m] = Uv.tolist(); J[m] = float(0.5 * Uv.mean() + 0.5 * Uv.max())
                row = dict(exp=spec, N=N, K=K, sc=sc, seed=seed, rho_net=rho, label=lab, cfg_hash="x", T=3910, T_score=3600,
                           methods=sorted(ms), code_sha="testcode", J=J, U=Uv_, consist={}, err={},
                           info=dict(load_mW=round(1 + N * 0.1 + seed * 1e-5 + rho, 6), off_frac=0.05, n_events=3))
                f.write(json.dumps(row) + "\n")
    st = Store(tmp, code="testcode")
    rows = evaluate(st, F)
    r = [x for x in rows if x["family"] == "FM1" and x["id"].startswith("pdws>dws0|")]
    chk("植入效应:FM1 P-DWS 对 DWS-0 8 格全“胜”", all(x["tier"] == "胜" for x in r))
    c0 = F[0][1][0]
    d = np.array([st.get(c0["o"], u) - st.get(c0["m"], u) for u in c0["units"]])
    chk("按格:p 与直接调 scipy 一致", abs(wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto").pvalue - r[0]["p"]) < 1e-15)
    cs = [c for fam, cc in F if fam == "FR21" for c in cc][0]
    by = defaultdict(list)
    for u in cs["units"]:
        by[u[3]].append(st.get(cs["o"], u) - st.get(cs["m"], u))
    dv = np.array([np.mean(by[s]) for s in sorted(by)])
    x = [y for y in rows if y["id"] == cs["id"]][0]
    chk("按种子聚合:20 个单元、单元值 = 各格 d 的平均、p 与 scipy 一致", x["n"] == 20 and abs(x["mean"] - dv.mean()) < 1e-15
        and abs(wilcoxon(dv, alternative="two-sided", zero_method="wilcox", method="auto").pvalue - x["p"]) < 1e-15)
    nul = [y for y in rows if y["family"] == "FR21"]
    chk("无效应的族大多“测不出差别”", sum(y["tier"] == "测不出差别" for y in nul) >= len(nul) - 1)
    u0 = c0["units"][0]
    Uv = np.asarray(st.U[("M1_fast", "A", u0[0], u0[1], float(u0[2]), u0[3], u0[4])]["dws0"])
    chk("L1:按 U 向量重算 J_λ(λ=1 → max U,λ=0 → mean U)", st.get(("M1_fast", "A", "dws0", 1.0), u0) == float(Uv.max())
        and abs(st.get(("M1_fast", "A", "dws0", 0.0), u0) - float(Uv.mean())) < 1e-15)
    chk("FE1 给出“等价/不能判等价”", all(y["tier"] in ("等价", "不能判等价") for y in rows if y["family"] == "FE1"))
    lines = open(os.path.join(tmp, "M2.jsonl")).read().splitlines()
    def drop(nd):
        out = []; cnt = 0
        for l in lines:
            dd = json.loads(l)
            if cnt < nd and dd["N"] == 9 and dd["rho_net"] == 0.9 and "pdws" in dd["J"]:
                dd["J"].pop("pdws"); cnt += 1
            out.append(json.dumps(dd))
        open(os.path.join(tmp, "M2.jsonl"), "w").write("\n".join(out) + "\n")
    drop(4)
    r4 = [y for y in evaluate(Store(tmp, code="testcode"), F) if y["family"] == "FM2" and y["id"].endswith("N9ρ0.9")]
    drop(5)
    r5 = [y for y in evaluate(Store(tmp, code="testcode"), F) if y["family"] == "FM2" and y["id"].endswith("N9ρ0.9")]
    chk("剔除 4/40 照常检验;剔除 5/40 记“未完成”、p=1、族大小不变", all(y["excluded"] == 4 and not y["incomplete"] for y in r4)
        and all(y["excluded"] == 5 and y["tier"] == "未完成" and y["p"] == 1.0 for y in r5) and len(r5) == 11)
    open(os.path.join(tmp, "M2.jsonl"), "a").write(lines[1] + "\n")
    try:
        Store(tmp, code="testcode"); chk("重复键报错", False)
    except SystemExit:
        chk("重复键报错", True)
    open(os.path.join(tmp, "M2.jsonl"), "w").write("\n".join(lines) + "\n")
    try:
        Store(tmp, code="other"); chk("code_sha 不符报错", False)
    except SystemExit:
        chk("code_sha 不符报错", True)
    report(rows, F, st, os.path.join(tmp, "selftest_report"))
    chk("报告写出", os.path.exists(os.path.join(tmp, "selftest_report.md")))
    print("自检:" + ("全部通过" if ok else "有不过项"), "临时目录", tmp)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--code", default=None)
    ap.add_argument("--s40", type=int, nargs=2, default=(81000, 81040))
    ap.add_argument("--s20", type=int, nargs=2, default=(81000, 81020))
    ap.add_argument("--r24_drop", nargs="*", default=None, help="开发测试用:如 25:100 16:64")
    ap.add_argument("--report", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.r24_drop:
        R24_DROP[:] = [tuple(int(x) for x in s.split(":")) for s in a.r24_drop]
    store = Store(a.out_dir, code=a.code)
    F = families(list(range(*a.s40)), list(range(*a.s20)))
    rows = evaluate(store, F)
    pre = a.report or os.path.join(a.out_dir, "检验汇总")
    lines = report(rows, F, store, pre)
    print("\n".join(lines[:30]))
    print("写出", pre + ".md")


if __name__ == "__main__":
    main()
