import json, os, sys, argparse
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from summarize_v4_main import CELLS, SEEDS, ZERO, ALPHA, MIN_EFF, B, hl, holm


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        k = (r["N"], r["seed"], r["rho_net"])
        if k in rows:
            raise SystemExit(f"{path} 同键多行 {k}")
        rows[k] = r
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "summary_supp.json"))
    a = ap.parse_args()
    S = load(os.path.join(HERE, "supp.jsonl"))
    M = load(os.path.join(ROOT, "v4_main_cheap.jsonl"))
    want = {(N, s, r) for N, r in CELLS for s in SEEDS}
    assert set(S) == want, ("supp 键不全或多出", len(set(S) & want), len(set(S) - want))
    bad = [k for k in want if S[k]["err"] or not all(np.isfinite(v) for v in S[k]["J"].values())]
    assert not bad, ("supp 有出错行", bad[:3])
    mism = [k for k in want if S[k]["J"]["lyap0"] != M[k]["J"]["lyap0"]]
    print(f"lyap0 复核:{len(want) - len(mism)}/{len(want)} 与主表逐位一致")
    if mism:
        raise SystemExit(f"lyap0 与主表不一致 {len(mism)} 例(例 {mism[:3]}),先查原因,不报结果")

    idx = np.random.default_rng(0).integers(0, len(SEEDS), (B, len(SEEDS)))
    out, tests = {"lyap0_check": "320/320 逐位一致", "cells": {}}, []
    for N, rho in CELLS:
        c = out["cells"][f"N{N}_rho{rho}"] = {}
        d = np.array([S[(N, s, rho)]["J"]["haste_fn1_H1"] - S[(N, s, rho)]["J"]["lyap0"] for s in SEEDS])
        d[np.abs(d) <= ZERO] = 0.0
        p = float(wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto").pvalue) if (d != 0).any() else 1.0
        bs = d[idx].mean(axis=1)
        rec = dict(p=p, mean=float(d.mean()), hl=hl(d), n_pos=int((d > 0).sum()), n_zero=int((d == 0).sum()),
                   n_neg=int((d < 0).sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   mean_J_H1=float(np.mean([S[(N, s, rho)]["J"]["haste_fn1_H1"] for s in SEEDS])),
                   mean_J_H60_main=float(np.mean([M[(N, s, rho)]["J"]["haste_fn1"] for s in SEEDS])))
        c["lyap0|haste_fn1_H1"] = rec; tests.append(rec)
        e = np.array([S[(N, s, rho)]["J"]["lyap0_nospill"] - S[(N, s, rho)]["J"]["lyap0"] for s in SEEDS])
        e[np.abs(e) <= ZERO] = 0.0
        g = np.array([M[(N, s, rho)]["J"]["greedy"] - M[(N, s, rho)]["J"]["lyap0"] for s in SEEDS])
        bs = e[idx].mean(axis=1)
        c["nospill_minus_lyap0"] = dict(mean=float(e.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                        nospill_worse=int((e > 0).sum()), tie=int((e == 0).sum()), nospill_better=int((e < 0).sum()),
                                        greedy_gap_mean=float(g.mean()),
                                        share_of_greedy_gap=float(e.mean() / g.mean()) if g.mean() != 0 else None)
    adj = holm([t["p"] for t in tests])
    for t, pa in zip(tests, adj):
        t["p_holm"] = float(pa)
        if pa >= ALPHA:
            t["verdict"] = "测不出差别"
        elif np.sign(t["hl"]) != np.sign(t["mean"]) or t["hl"] == 0:
            t["verdict"] = "方向不一致"
        elif t["hl"] > 0:
            t["verdict"] = "胜" if t["mean"] >= MIN_EFF else "小胜"
        else:
            t["verdict"] = "输" if t["mean"] <= -MIN_EFF else "小输"
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("格 | lyap0 对 H1:判定 均值差 [CI] 正/平/负 p_holm | H1 均J / 主表H60 均J | nospill−lyap0 均值 [CI] 差/平/好 占greedy差距")
    for k, c in out["cells"].items():
        h, n = c["lyap0|haste_fn1_H1"], c["nospill_minus_lyap0"]
        print(f"{k} | {h['verdict']} {h['mean']:+.4f} [{h['ci95'][0]:+.4f},{h['ci95'][1]:+.4f}] {h['n_pos']}/{h['n_zero']}/{h['n_neg']} {h['p_holm']:.2e}"
              f" | {h['mean_J_H1']:.4f}/{h['mean_J_H60_main']:.4f}"
              f" | {n['mean']:+.4f} [{n['ci95'][0]:+.4f},{n['ci95'][1]:+.4f}] {n['nospill_worse']}/{n['tie']}/{n['nospill_better']}"
              f" {n['share_of_greedy_gap']:.0%}")


if __name__ == "__main__":
    main()
