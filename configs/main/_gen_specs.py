"""S6 v2 spec 生成器。字段与 sim_v2/run.py 一致;标 [NEW] 的键/方法要等代码需求清单落实后才能运行。"""
import json, os, sys
OUT = sys.argv[1]
CASES = [[9, 20, 1], [16, 40, 2]]
RHOS = [0.9, 1.0, 1.1, 1.2]
S40 = [81000, 81040]; S20 = [81000, 81020]
# 强基线调参结果(开发种子 91000~91019 上按预注册规则选出后填入;空 = 沿用缺省参数)
TUNED = {"xu_all": {}, "fluid": {"cell": 0.125, "n_occ": 8}, "fluid_rs": {}}   # 12-23 开发种子调参与确认结果(代码方填)
CODE_SHA = "a2a4f352f7ba"   # 冻结代码版本;run.py / exact_run.py 会核 spec 里的 code_sha
def bl(name):
    kw = TUNED.get(name) or {}
    return [name, name, kw] if kw else name
FAST9 = ["greedy", "soc0", "soc02", bl("xu_all"), "sawada_rr", "sawada_mm", "sawada_mmw", bl("fluid"), bl("fluid_rs")]
HASTE1 = ["haste_h1", "haste_fn1", {"H": 1}]
FASTB = FAST9 + [HASTE1]                       # 10 个快基线
DEF_ARMS = [[f"{n}_default", n, {}] for n, kw in TUNED.items() if kw]   # 调参后另附缺省参数臂(只描述)
SLOW = ["greedy_pred", "haste_fn1"]
CORE = ["pdws", "dws0", "greedy", "soc02", bl("fluid_rs")]
A = {"rect": "xiaoA"}
STRESS = {"eta_max": 0.70, "p_half_dbm": 5.0, "s": 0.187, "m_w": 0.025}   # 压力档整流曲线(比已发表实测都悲观)
M2BASE = {"rect": "xiaoA", "node": {"h_on": 0.08, "e_rst_s": 2.0},
          "obs": {"period": 5, "delay": 1, "loss": 0.05, "noise": 0.01, "mode": "dr", "e_rep": 0.0001, "dr_node": True}}
ABL = ["greedy_s", "soc02_s", "xu_all_s", "fluid_rs_s",                       # [NEW] fluid_rs_s
       "pdws_nospill", "pdws_sq", ["pdws_nomem", "pdws", {"kappa": 0.0}],
       ["pdws_eLin", "pdws", {"emax_rect": False}],                          # [NEW] emax_rect
       "rec_clip", "rec_fix", "s1_untuned"]
TIMEOUT = {"fast_s": 7200, "slow_s": 21600}                                   # [NEW] 单例墙钟上限

def cart(exp, cfgs, methods, seeds=S40, rhos=RHOS, cases=CASES, split=False, note=""):
    d = {"exp": exp, "purpose": "formal", "_note": note, "timeout": TIMEOUT, "cases": cases, "seeds": seeds, "rhos": rhos,
         "cfgs": cfgs, "methods": methods}
    if split:
        d["split_methods"] = True
    return d

def m2(**chg):
    c = json.loads(json.dumps(M2BASE))
    for k, v in chg.items():
        if k in ("h_on", "e_rst_s"):
            c["node"][k] = v
        elif k == "obs_none":
            c["obs"] = None
        else:
            c["obs"][k] = v
    return c

S = {}
MAIN = ["pdws", "dws0", "dws0_nospill"] + FASTB
S["M1_fast"] = cart("S6_M1", {"A": dict(A, agg_lb=True)}, MAIN + DEF_ARMS, note="主表,曲线A,8格x40种子")
S["M1_slow"] = cart("S6_M1", {"A": dict(A, agg_lb=True)}, SLOW, split=True, note="主表慢基线,每方法单独进程")
S["M1_abl"] = cart("S6_M1", {"A": dict(A, agg_lb=True)}, ABL, note="同信息对照与结构消融,与主表同实例")
S["M1L_fast"] = cart("S6_M1L", {"lin": {"agg_lb": True}}, MAIN, note="线性参照列")
S["M1L_slow"] = cart("S6_M1L", {"lin": {"agg_lb": True}}, SLOW, seeds=S20, rhos=[1.0, 1.2], split=True, note="线性参照列慢基线,80 例")
S["M1B"] = cart("S6_M1B", {"yuB": {"rect": "yuB"}, "stress": {"rect": STRESS}}, MAIN, seeds=S20, note="整流敏感性")
S["M2"] = cart("S6_M2", {"thr_obs": M2BASE}, ["pdws", "dws0"] + FASTB, note="门槛节点+观测层")
lv = {"thr5": m2(h_on=0.05), "thr15": m2(h_on=0.15), "thr33": m2(h_on=0.33), "rst0": m2(e_rst_s=0.0), "rst10": m2(e_rst_s=10.0),
      "rejoin300": m2(e_rst_s=300.0), "per1": m2(period=1), "per10": m2(period=10), "loss20": m2(loss=0.2), "erep05": m2(e_rep=0.0005),
      "delay5": m2(delay=5), "trueobs": m2(obs_none=True), "hold": m2(mode="hold")}
S["M2s"] = cart("S6_M2s", lv, CORE, seeds=S20, note="门槛+观测单因素扫描 13 档")
S["R21"] = cart("S6_R21", {f"pos{s}": dict(A, pos_sigma=s) for s in (0.02, 0.05, 0.2)}, CORE, seeds=S20, note="位置误差")
r22 = {f"es{e:g}_st0": dict(A, eps_sched=e, eps_settle=0.0) for e in (0.001, 0.01, 0.03, 0.1)}
r22.update({f"es{e:g}_same": dict(A, eps_sched=e) for e in (0.001, 0.03, 0.1)})
S["R22"] = cart("S6_R22", r22, CORE, seeds=S20, note="溢出阈值")
S["R23"] = cart("S6_R23", {"ph5": dict(A, arr={"phase_deg": 5.0}), "ph10": dict(A, arr={"phase_deg": 10.0}), "ph20": dict(A, arr={"phase_deg": 20.0}),
                           "fail5": dict(A, arr={"fail": 0.05}), "fail10": dict(A, arr={"fail": 0.10})}, CORE, seeds=S20, note="阵列硬件误差")
S["R27"] = cart("S6_R27", {"gerr1": dict(A, gerr_db=1.0), "gerr3": dict(A, gerr_db=3.0)}, CORE, seeds=S20, note="收端静态增益失配")
S["R28"] = cart("S6_R28", {f"rice{k:g}": dict(A, fade={"K_db": k}) for k in (5.5, 3.2, -4.3)}, CORE, seeds=S20,
                note="[NEW] 结算层时变莱斯衰落(空间相关,K 取工厂实测)")
k_grid = {4: [6, 9, 12, 16], 9: [14, 20, 27, 36], 16: [24, 35, 48, 64], 25: [38, 55, 75, 100]}
sc = {4: 1, 9: 1, 16: 2, 25: 2.5}
S["R24"] = cart("S6_R24", {"A": A}, CORE, seeds=S20, rhos=[1.0, 1.2],
                cases=[[N, K, sc[N]] for N in (4, 9, 16, 25) for K in k_grid[N] if (N, K) != (9, 20)], note="节点数与发射机数")
S["R26"] = cart("S6_R26", {"dt0.5": dict(A, dt=0.5), "dt2": dict(A, dt=2.0), "dt5": dict(A, dt=5.0)}, CORE, seeds=S20, note="时隙长度")
S["L1"] = cart("S6_L1", {f"lam{l:g}": dict(A, lam=l) for l in (0.0, 0.25, 0.75, 1.0)}, ["pdws"], note="lambda 扫描")
for C in (150, 300, 600, 1200, 2400):
    V = 10.0 * C / 300.0
    meth = [["pdws", "pdws", {"scale_C": True}], ["pdws_Vc", "pdws", {"V": V, "ct": 40.0 / V, "kappa0": 5.0, "scale_C": True}], "dws0", "greedy"]
    S[f"C1_c{C}"] = cart("S6_C1", {f"c{C}_lin": {"autonomy_s": float(C), "b0_ref_s": 300.0},
                                    f"c{C}_A": {"rect": "xiaoA", "autonomy_s": float(C), "b0_ref_s": 300.0}}, meth, seeds=S20,
                         note=f"储能扫描 C/l={C} s")
# R25 按预注册第 4.11 节规则选定(12-23 开发种子冒烟:T1200 ρ1.2/1.4 只 1/8 在 4 h 内证到最优,不满足 ≥3/4)→ T600、ρ{1.6, 2.0}
jobs = [{"N": 4, "K": 8, "sc": 1, "seed": s, "rho": rho, "T": 600, "T_score": 600, "label": f"r25_T600_rho{rho:g}", "cfg": {}, "methods": CORE}
        for rho in (1.6, 2.0) for s in range(81000, 81010)]
S["R25"] = {"exp": "S6_R25", "purpose": "formal", "_note": "小实例全知整数最优;exact 块由 exact_run.py 读取", "timeout": TIMEOUT,
            "exact": {"milp": True, "lp": True, "tl": 14400.0, "gap": 1e-4, "lam": 0.5, "threads": 1}, "jobs": jobs}
lj = [{"N": 9, "K": 20, "sc": 1, "seed": s, "rho": rho, "label": f"c{C}_lin", "cfg": {"autonomy_s": float(C), "b0_ref_s": 300.0}, "methods": []}
      for C in (150, 300, 600, 1200, 2400) for rho in (1.2,) for s in range(81000, 81010)]   # 12-23 计时:LP 中位数 72 min > 1 h,按预注册规则只做 ρ1.2
S["C1_LP"] = {"exp": "S6_C1LP", "purpose": "formal", "_note": "C1 的全知 LP 下界;只由 exact_run.py 读取", "timeout": TIMEOUT,
              "exact": {"milp": False, "lp": True, "cap_inf_also_at": [300], "tl": 14400.0, "lam": 0.5, "threads": 1}, "jobs": lj}
# 冻结前在开发种子上做的强基线调参(不是正式实验,不进冻结 spec 清单,但网格与规则写死)
SIX = [1.0, 1.1, 1.2]
tune = [["xu_V%g_z%g" % (V, z), "xu_all", {"V": V, "zeta": z}] for V in (10.0, 100.0, 1000.0) for z in (0.3, 0.6, 0.9)]
tune += [["fluid_c%g_o%d" % (c, o), "fluid", {"cell": c, "n_occ": o}] for c in (0.125, 0.25, 0.5) for o in (4, 8)]       # [NEW] cell/n_occ
tune += [["fluidrs_c%g_o%d" % (c, o), "fluid_rs", {"cell": c, "n_occ": o}] for c in (0.25, 0.5, 1.0) for o in (4, 8)]
S["DEV_tune_baselines"] = {"exp": "DEV_TUNE_BL", "purpose": "dev", "_note": "开发种子 91000~91009,rho>=1 六格,线性;每臂 60 实例",
                           "timeout": TIMEOUT, "cases": CASES, "seeds": [91000, 91010], "rhos": SIX, "cfgs": {"lin": {}},
                           "methods": ["dws0"] + tune, "split_methods": True}
S["DEV_confirm_baselines"] = {"exp": "DEV_CONF_BL", "purpose": "dev", "_note": "开发种子 91010~91019,8 格 x 线性/曲线A;sel 臂为 12-23 调参选中的配置",
                              "timeout": TIMEOUT, "cases": CASES, "seeds": [91010, 91020], "rhos": RHOS, "cfgs": {"lin": {}, "A": A},
                              "methods": ["xu_all", "fluid", "fluid_rs", ["xu_sel", "xu_all", {"V": 10.0, "zeta": 0.3}],
                                          ["fluid_sel", "fluid", {"cell": 0.125, "n_occ": 8}], ["fluidrs_sel", "fluid_rs", {"cell": 0.5, "n_occ": 4}]]}   # 选中配置(调参结果)
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    if f.endswith(".json"):
        os.remove(os.path.join(OUT, f))
for k, v in S.items():
    v["code_sha"] = CODE_SHA
    json.dump(v, open(os.path.join(OUT, f"{k}.json"), "w"), ensure_ascii=False, indent=1)
print(len(S), "specs")
