"""汇总 out/main(回归、线性核对、闭环对照)。"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "..", "out", "main")
L = lambda r, s, m: json.load(open(f"{O}/{r}_{s}_{m}.json")); S = lambda r, s, m: np.load(f"{O}/sched_{r}_{s}_{m}.npy")
SE = {91000: .9, 91001: 1.0, 91002: 1.1, 91003: 1.2}
print("== 回归:新驱动+原贪心 vs 冻结 pdws(排程/J/U/全部结算指标/diag 全等)")
for r in ("xiaoA", "lin"):
    for s in SE:
        a, b = L(r, s, "frozen"), L(r, s, "greedy")
        print(r, s, [bool(np.array_equal(S(r, s, "frozen"), S(r, s, "greedy"))), a["J"] == b["J"], a["U"] == b["U"], a["m"] == b["m"], a["diag"] == b["diag"], a["live_eq_replay"] and b["live_eq_replay"]], a["sched_sha"][:12], a["code_sha"])
print("== 线性:逐时隙 精确最优 vs 贪心")
for s in SE:
    q = [x for x in L("lin", s, "chk")["rec"]]; d = [abs(x["opt"] - x["g"]) / x["opt"] for x in q if x["opt"] > 0]
    print(s, "时隙", len(q), "最优>0", len(d), "最大相对差 %.2e" % max(d), "指派相同", sum(x["same"] for x in q))
print("== 闭环 xiaoA")
for s, rho in SE.items():
    for m in ("greedy", "gtrue", "bnb"):
        a = L("xiaoA", s, m); t = np.array([x["s"] for x in a["rec"]]) * 1e3
        print(s, rho, f"{m:6s} J {a['J']:.5f} 平均断电 {a['U_mean']:.5f} 最大断电 {a['U_max']:.5f} 存入前能量J {a['e_deliv']:.3f} 切换 {a['n_switch']} 空闲 {a['n_idle']} 指派与贪心不同的台·秒比 {np.mean(S('xiaoA',s,m)[:3600]!=S('xiaoA',s,'greedy')[:3600]):.3f} 用时ms 均{t.mean():.3f} 中{np.median(t):.3f} 最大{t.max():.2f} viol {a['diag']['viol']}")
def dist(x): return "最小 %.4f 1%% %.4f 5%% %.4f 中位 %.4f 均值 %.4f | =1 占 %.3f  <0.95 占 %.3f <0.9 占 %.4f" % (x.min(), *np.percentile(x, [1, 5, 50]), x.mean(), np.mean(x > 1 - 1e-9), np.mean(x < .95), np.mean(x < .9))
print("== 沿精确版轨迹:F_t(贪心)/最优")
al = {"g": [], "gt": []}
for s in SE:
    q = [x for x in L("xiaoA", s, "bnb")["rec"] if x["opt"] > 0]
    for k, nm in (("g", "原贪心(线性估值)"), ("gt", "真曲线贪心")):
        x = np.array([z[k] / z["opt"] for z in q]); al[k].append(x); print(s, nm, "n", len(x), dist(x))
    print("   指派完全相同的时隙占", round(np.mean([z["same"] for z in q]), 3), "搜索节点 中位/最大", np.median([z["nodes"] for z in q]), max(z["nodes"] for z in q), "正权重节点余量−ē 最小(mJ)", 1e3 * min(z["margin"] for z in q if z["margin"] is not None))
for k in al: print("合并", k, dist(np.concatenate(al[k])))
