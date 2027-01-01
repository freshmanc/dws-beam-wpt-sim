import os, sys, json
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from summarize_v4_main import CELLS, ZERO, ALPHA, MIN_EFF, B, hl, holm

TEST = [80_000 + s for s in range(40)]
FAST = ("lyap0", "greedy", "soc_rule0", "soc_rule02", "xu_all", "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs")
OPP9 = FAST[1:]
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)
RATES_D = (1 / 1800, 1 / 3600, 1 / 7200)


def rows(name):
    return [json.loads(l) for l in open(os.path.join(HERE, f"{name}.jsonl"))]


def main_rows(f):
    return {(d["N"], d["seed"], d["rho_net"]): d for d in map(json.loads, open(os.path.join(ROOT, f)))}


MC = main_rows("v4_main_cheap.jsonl")


def idx(n):
    return np.random.default_rng(0).integers(0, n, (B, n))


def desc(d):
    d = np.asarray(d, float).copy(); d[np.abs(d) <= ZERO] = 0.0
    bs = d[idx(len(d))].mean(axis=1)
    return dict(n=len(d), mean=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                worse=int((d > 0).sum()), tie=int((d == 0).sum()), better=int((d < 0).sum()))


def test(d):
    d = np.asarray(d, float).copy(); d[np.abs(d) <= ZERO] = 0.0
    p = float(wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto").pvalue) if (d != 0).any() else 1.0
    return dict(n=len(d), p=p, mean=float(d.mean()), hl=hl(d), n_pos=int((d > 0).sum()), n_zero=int((d == 0).sum()), n_neg=int((d < 0).sum()))


UNF = lambda **kw: dict(status="未完成", p=1.0, **kw)
LP0 = 1e-6


def classify(tests):
    adj = holm([t["p"] for t in tests])
    for t, pa in zip(tests, adj):
        t["p_holm"] = float(pa)
        if t.get("status") == "未完成":
            t["verdict"] = "未完成"
        elif pa >= ALPHA:
            t["verdict"] = "测不出差别"
        elif np.sign(t["hl"]) != np.sign(t["mean"]) or t["hl"] == 0:
            t["verdict"] = "方向不一致"
        elif t["hl"] > 0:
            t["verdict"] = "胜" if t["mean"] >= MIN_EFF else "小胜"
        else:
            t["verdict"] = "输" if t["mean"] <= -MIN_EFF else "小输"


def by_key(rs, keyf):
    D = {}
    for r in rs:
        k = keyf(r)
        assert k not in D, ("同键多行", k)
        D[k] = r
    return D


def check_lyap(D, keys):
    assert not [k for k in keys if "lyap0" in D[k]["err"] or "lyap0" not in D[k]["res"]], "前置核对不通过:lyap0 出错"
    bad = [k for k in keys if D[k]["res"]["lyap0"]["J"] != MC[k[:3]]["J"]["lyap0"]]
    assert not bad, ("lyap0 与主表不一致,先查原因不报结果", bad[:3])


def s_lp():
    D = by_key(rows("lp"), lambda r: (r["N"], r["seed"], r["rho_net"]))
    keys = [(9, s, rho) for rho in (1.0, 1.2) for s in TEST[:10]]
    assert set(D) == set(keys), "lp 不全"
    check_lyap(D, keys)
    out = {"cells": {}}
    for rho in (1.0, 1.2):
        ks = [(9, s, rho) for s in TEST[:10]]
        solved = [k for k in ks if D[k]["status"] == 0 and D[k]["lp_obj"] is not None]
        per = []
        for k in ks:
            e = dict(seed=k[1], status=D[k]["status"], lp_obj=D[k]["lp_obj"], lp_secs=D[k]["lp_secs"])
            if k in solved:
                e["J_minus_lp"] = {m: MC[k]["J"][m] - D[k]["lp_obj"] for m in ("lyap0", "greedy")}
            per.append(e)
        c = out["cells"][f"N9_rho{rho}"] = dict(n=len(ks), solved=len(solved),
                                                not_solved=[dict(seed=k[1], status=D[k]["status"], msg=D[k]["msg"]) for k in ks if k not in solved],
                                                lp_obj_zero=sum(D[k]["lp_obj"] <= LP0 for k in solved), per_instance=per,
                                                lp_secs_median=float(np.median([D[k]["lp_secs"] for k in ks])), methods={})
        for m in ("lyap0", "greedy"):
            J = lambda k: MC[k]["J"][m]
            diff = [J(k) - D[k]["lp_obj"] for k in solved]
            pos = [k for k in solved if D[k]["lp_obj"] > LP0]
            ratio = [J(k) / D[k]["lp_obj"] for k in pos]
            zero_J = [J(k) for k in solved if D[k]["lp_obj"] <= LP0]
            c["methods"][m] = dict(diff_median=float(np.median(diff)) if diff else None, diff_range=[float(min(diff)), float(max(diff))] if diff else None,
                                   diff_mean=float(np.mean(diff)) if diff else None,
                                   ratio_median=float(np.median(ratio)) if ratio else None, ratio_range=[float(min(ratio)), float(max(ratio))] if ratio else None,
                                   n_ratio=len(ratio), J_when_lp0=zero_J)
        c["note"] = "未解出例单列,不插补;差值/比值只在解出例上算" if len(solved) < len(ks) else ""
        c["lp_obj_mean_solved"] = float(np.mean([D[k]["lp_obj"] for k in solved])) if solved else None
    return out


def s_h():
    D = by_key(rows("h"), lambda r: (r["N"], r["seed"], r["rho_net"]))
    keys = [(N, s, rho) for N, rho in CELLS for s in TEST]
    assert set(D) == set(keys) and not any("lyap0" in D[k]["err"] or "inst" in D[k]["err"] for k in keys), "h 不全或 lyap0 出错"
    check_lyap(D, keys)
    out = {"cells": {}}
    for N, rho in CELLS:
        ks = [(N, s, rho) for s in TEST]
        g = np.mean([MC[k]["J"]["greedy"] - MC[k]["J"]["lyap0"] for k in ks])
        c = out["cells"][f"N{N}_rho{rho}"] = {"greedy_gap_mean": float(g)}
        for v in ("lyap0_rawnorm", "lyap0_forget"):
            if any(v in D[k]["err"] for k in ks):
                c[v] = dict(status="未完成", n_err=sum(v in D[k]["err"] for k in ks)); continue
            e = desc([D[k]["res"][v]["J"] - D[k]["res"]["lyap0"]["J"] for k in ks])
            e["share_of_greedy_gap"] = float(e["mean"] / g) if rho >= 1.0 else None
            c[v] = e
    return out


def s_b1():
    D = by_key(rows("b1"), lambda r: (r["N"], r["seed"], r["rho_net"]))
    keys = [(N, s, rho) for N, rho in CELLS for s in TEST]
    assert set(D) == set(keys) and not any(D[k]["err"] for k in keys), "b1 不全或有错"
    bad = [(k, m) for k in keys for m, v in D[k]["res"].items() if v["J"] != MC[k]["J"][m]]
    assert not bad, ("B1 J 与主表不一致,先查原因不报结果", bad[:3])
    Jl = lambda r, m, lam: (1 - lam) * r["res"][m]["U_mean"] + lam * r["res"][m]["U_max"]
    out = {"cells": {}}
    tests = []
    for N, rho in CELLS:
        ks = [(N, s, rho) for s in TEST]
        c = out["cells"][f"N{N}_rho{rho}"] = {"U": {}, "J_lambda_mean": {}, "verdicts": {}}
        for m in FAST:
            c["U"][m] = dict(U_mean=float(np.mean([D[k]["res"][m]["U_mean"] for k in ks])), U_max=float(np.mean([D[k]["res"][m]["U_max"] for k in ks])))
        for m in ("greedy_pred", "haste_fn1"):
            k10 = [k for k in ks if k[1] < 80_010]
            c["U"][m + "(n10)"] = dict(U_mean=float(np.mean([D[k]["res"][m]["U_mean"] for k in k10])), U_max=float(np.mean([D[k]["res"][m]["U_max"] for k in k10])),
                                       lyap0_U_mean_n10=float(np.mean([D[k]["res"]["lyap0"]["U_mean"] for k in k10])),
                                       lyap0_U_max_n10=float(np.mean([D[k]["res"]["lyap0"]["U_max"] for k in k10])))
        for lam in LAMS:
            c["J_lambda_mean"][str(lam)] = {m: float(np.mean([Jl(D[k], m, lam) for k in ks])) for m in FAST}
            if lam == 0.5:
                continue
            for o in OPP9:
                t = test([Jl(D[k], o, lam) - Jl(D[k], "lyap0", lam) for k in ks]); t.update(lam=lam, opp=o)
                c["verdicts"][f"{o}@{lam}"] = t; tests.append(t)
    assert len(tests) == 288
    classify(tests)
    return out


def s_i():
    ch = json.load(open(os.path.join(HERE, "i_chosen.json")))
    out = {"chosen": ch, "test": None}
    cfg = {m: v["chosen"] for m, v in ch.items() if v["chosen"] != {"xu_all": 10.0, "soc_rule02": 0.2, "sawada_rr": 10, "sawada_mm": 10,
                                                                   "sawada_mmw": 10, "fluid": 0.5, "fluid_rs": 0.5}[m]}
    if not cfg:
        return out
    D = by_key(rows("itest"), lambda r: (r["N"], r["seed"], r["rho_net"]))
    keys = [(N, s, rho) for N, rho in CELLS for s in TEST]
    assert set(D) == set(keys), "itest 不全"
    check_lyap(D, keys)
    tests, res = [], {}
    for m in cfg:
        for N, rho in CELLS:
            ks = [k for k in keys if k[0] == N and k[2] == rho]
            assert all(D[k]["cfg"] == cfg for k in ks), "itest 行的 cfg 与 i_chosen 不符"
            if any(m in D[k]["err"] or "lyap0" in D[k]["err"] for k in ks):
                t = UNF(); res[f"{m}|N{N}_rho{rho}"] = t; tests.append(t); continue
            t = test([D[k]["res"][m]["J"] - D[k]["res"]["lyap0"]["J"] for k in ks])
            t.update(mean_J_tuned=float(np.mean([D[k]["res"][m]["J"] for k in ks])), mean_J_default=float(np.mean([MC[k]["J"][m] for k in ks])))
            res[f"{m}|N{N}_rho{rho}"] = t; tests.append(t)
    assert len(tests) == len(cfg) * 8
    classify(tests)
    out["test"] = dict(cfg=cfg, family=len(tests), pairs=res)
    return out


def s_d():
    D = by_key(rows("dcheap"), lambda r: (r["N"], r["seed"], r["rho_net"], r["rate"]))
    seeds = TEST[:20]
    keys = [(N, s, rho, rate) for rate in RATES_D for N, rho in CELLS for s in seeds]
    assert set(D) == set(keys) and not any("inst" in D[k]["err"] for k in keys), "dcheap 不全或实例出错"
    out = {"rates": {}}
    tests = []
    for rate in RATES_D:
        R_ = out["rates"][f"{round(1 / rate / 60)}min"] = {"cells": {}}
        for N, rho in CELLS:
            ks = [(N, s, rho, rate) for s in seeds]
            c = R_["cells"][f"N{N}_rho{rho}"] = dict(off_frac_mean=float(np.mean([D[k]["off_frac"] for k in ks])),
                                                     mean_J={m: (float(np.mean([D[k]["res"][m]["J"] for k in ks])) if all(m in D[k]["res"] for k in ks) else None) for m in FAST},
                                                     main_900_mean_J={m: float(np.mean([MC[(N, s, rho)]["J"][m] for s in seeds])) for m in FAST}, verdicts={})
            for o in OPP9:
                if any(o in D[k]["err"] or "lyap0" in D[k]["err"] for k in ks):
                    t = UNF(); c["verdicts"][o] = t; tests.append(t); continue
                t = test([D[k]["res"][o]["J"] - D[k]["res"]["lyap0"]["J"] for k in ks]); c["verdicts"][o] = t; tests.append(t)
    assert len(tests) == 216
    classify(tests)
    out["family"] = len(tests)
    return out


ST = {"lp": s_lp, "h": s_h, "b1": s_b1, "i": s_i, "d": s_d}
if __name__ == "__main__":
    for st in (sys.argv[1:] or ST):
        o = ST[st]()
        json.dump(o, open(os.path.join(HERE, f"summary_{st}.json"), "w"), ensure_ascii=False, indent=1)
        print(f"== {st} 写出 summary_{st}.json", flush=True)
