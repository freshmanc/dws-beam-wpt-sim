import json, os, sys, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from summarize_v4_main import CELLS, SEEDS, ZERO, B


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        k = (r["N"], r["seed"], r["rho_net"])
        if k in rows:
            raise SystemExit(f"{path} 同键多行 {k}")
        rows[k] = r
    return rows


def desc(d, idx):
    d = d.copy(); d[np.abs(d) <= ZERO] = 0.0
    bs = d[idx].mean(axis=1)
    return dict(mean=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                worse=int((d > 0).sum()), tie=int((d == 0).sum()), better=int((d < 0).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "summary_supp2.json"))
    a = ap.parse_args()
    S2 = load(os.path.join(HERE, "supp2.jsonl"))
    S1 = load(os.path.join(HERE, "..", "supp", "supp.jsonl"))
    M = load(os.path.join(ROOT, "v4_main_cheap.jsonl"))
    want = {(N, s, r) for N, r in CELLS for s in SEEDS}
    assert set(S2) == want, ("supp2 键不全或多出", len(set(S2) & want), len(set(S2) - want))
    bad = [k for k in want if S2[k]["err"] or not all(np.isfinite(v) for v in S2[k]["J"].values())]
    assert not bad, ("supp2 有出错行", bad[:3])
    for m in ("lyap0", "lyap0_nospill"):
        mism = [k for k in want if S2[k]["J"][m] != S1[k]["J"][m]]
        print(f"{m} 复核:{len(want) - len(mism)}/{len(want)} 与 supp 逐位一致")
        if mism:
            raise SystemExit(f"{m} 与 supp 不一致 {len(mism)} 例(例 {mism[:3]}),先查原因,不报结果")

    idx = np.random.default_rng(0).integers(0, len(SEEDS), (B, len(SEEDS)))
    out = {"check": "lyap0/lyap0_nospill 320/320 与 supp 逐位一致", "cells": {}}
    print("格 | blind−lyap0 均值 [CI] 差/平/好 | 打分部分 nospill−lyap0 | 记账部分 blind−nospill 差/平/好 | 占greedy差距 | blind_state−lyap0 均值 差/平/好")
    for N, rho in CELLS:
        J = lambda m: np.array([S2[(N, s, rho)]["J"][m] for s in SEEDS])
        l0, ns, bl, bst = J("lyap0"), J("lyap0_nospill"), J("lyap0_blind"), J("lyap0_blind_state")
        g = np.array([M[(N, s, rho)]["J"]["greedy"] - M[(N, s, rho)]["J"]["lyap0"] for s in SEEDS])
        c = out["cells"][f"N{N}_rho{rho}"] = dict(
            blind_minus_lyap0=desc(bl - l0, idx), blind_state_minus_lyap0=desc(bst - l0, idx),
            score_part=desc(ns - l0, idx), room_part=desc(bl - ns, idx), greedy_gap_mean=float(g.mean()))
        c["share_of_greedy_gap"] = float(c["blind_minus_lyap0"]["mean"] / g.mean()) if rho >= 1.0 else None
        b, s_, r_, t_ = c["blind_minus_lyap0"], c["score_part"], c["room_part"], c["blind_state_minus_lyap0"]
        sh = f"{c['share_of_greedy_gap']:.0%}" if c["share_of_greedy_gap"] is not None else "不报"
        print(f"N{N}_rho{rho} | {b['mean']:+.4f} [{b['ci95'][0]:+.4f},{b['ci95'][1]:+.4f}] {b['worse']}/{b['tie']}/{b['better']}"
              f" | {s_['mean']:+.4f} | {r_['mean']:+.4f} {r_['worse']}/{r_['tie']}/{r_['better']} | {sh}"
              f" | {t_['mean']:+.4f} {t_['worse']}/{t_['tie']}/{t_['better']}")
    tot = {k: sum(out["cells"][c]["blind_minus_lyap0"][k] for c in out["cells"]) for k in ("worse", "tie", "better")}
    out["blind_total_counts"] = tot
    print("blind 对 lyap0 全部 320 例:", tot)
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
