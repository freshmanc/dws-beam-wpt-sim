"""沿原贪心轨迹(xiaoA):分支定界 vs 分段整数规划(1%),以及贪心/最优的真实比值。"""
import json, os, numpy as np
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
tot = [0, 0, 0, 0]; G = []
for s in (91000, 91001, 91002, 91003):
    a = json.load(open(f"{O}/milpchk/xiaoA_{s}_chk.json")); f = json.load(open(f"{O}/main/xiaoA_{s}_frozen.json"))
    q = [x for x in a["rec"] if x["opt"] > 0]; o, v, u, g, gt = (np.array([x[k] for x in q]) for k in ("opt", "val", "ub", "g", "gt")); tm = np.array([x["s_milp"] for x in a["rec"]])
    better = int((v > o * (1 + 1e-9)).sum()); badub = int((u < o * (1 - 1e-7)).sum()); low = int((v < o * .9999 / 1.01 * (1 - 1e-9)).sum())
    print(s, "轨迹同冻结", a["sched_sha"] == f["sched_sha"], "n", len(q), "| 整数规划值>分支定界 %d | 上界<最优(求解器出错) %d | 值<先验 β·最优 %d | 值=最优 %d | 值/最优 最小 %.5f 中位 %.6f | 上界/最优 最小 %.5f 最大 %.5f | 未解完 %d | 用时 s 均%.3f 中%.3f 最大%.2f"
          % (better, badub, low, (abs(v - o) < 1e-9 * o).sum(), (v / o).min(), np.median(v / o), (u / o).min(), (u / o).max(), sum(x["st"] != 0 for x in q), tm.mean(), np.median(tm), tm.max()))
    r = g / o; r2 = gt / o; G.append(r); print("   原贪心轨迹上 贪心/最优 最小 %.4f 1%% %.4f 中位 %.4f 均值 %.4f;真曲线贪心 最小 %.4f" % (r.min(), np.percentile(r, 1), np.median(r), r.mean(), r2.min()))
    for i, x in enumerate((len(q), better, badub, low)): tot[i] += x
print("合计 时隙 %d,整数规划更好 %d,错误上界 %d,低于先验 β %d" % tuple(tot)); G = np.concatenate(G); print("合并 贪心/最优 最小 %.4f 中位 %.4f 均值 %.4f" % (G.min(), np.median(G), G.mean()))
