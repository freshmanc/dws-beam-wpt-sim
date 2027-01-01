"""生成补充 H 的全部 spec。条件、方法、参数、种子都写死在这里,没有要选的参数。
CONDS 的六个非理想条件逐字取自主实验的 R21、R23、R27、R28、M2(specs_S6/ 里是原件副本),规模取自 R24;由 H_checks.py cfg 核对。
用法:python H_specs.py"""
import json
import os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs")
MAIN, RH = [[9, 20, 1], [16, 40, 2]], [0.9, 1.0, 1.1, 1.2]
SCALE, RH_S = [[4, 9, 1], [25, 55, 2.5], [16, 24, 2], [16, 64, 2]], [1.0, 1.2]                 # 第 7–10 项,顺序照方案
A = {"rect": "xiaoA"}
BASE = {"A": A}                                                                                   # 第 0 项
CONDS = {"pos0.2": {**A, "pos_sigma": 0.2}, "ph20": {**A, "arr": {"phase_deg": 20.0}}, "fail10": {**A, "arr": {"fail": 0.1}},      # 第 1–3 项
         "gerr3": {**A, "gerr_db": 3.0}, "rice-4.3": {**A, "fade": {"K_db": -4.3}},                                               # 第 4、5 项
         "thr_obs": {**A, "node": {"h_on": 0.08, "e_rst_s": 2.0},                                                                # 第 6 项
                     "obs": {"period": 5, "delay": 1, "loss": 0.05, "noise": 0.01, "mode": "dr", "e_rep": 0.0001, "dr_node": True}}}
SRC = {"pos0.2": "R21", "ph20": "R23", "fail10": "R23", "gerr3": "R27", "rice-4.3": "R28", "thr_obs": "M2"}
ARMS = [["pdws", "pdws", {}], ["dws0", "dws0", {}],
        ["soc02_F", "soc_s", dict(band=0.5, q=1, norm="abs")],                                    # 补充 F 的采用版 S37、G18、Q02
        ["greedy_F", "greedy_x", dict(form="pow", h0=100.0, p=1, norm="abs", spill_aware=True)],
        ["gpred_F", "gpred_s", dict(H=30, a=0.25, u="U5", R="D", norm="abs")],
        ["fluid_G", "fluid_x", dict(c=0.5, M=4, m=16, L=0, D=0, B="B1", Q=1e6)]]                  # 补充 G 的采用版 R80
DEV, FORMAL = [91000, 91002], [85000, 85040]
# 条件号 → (论文里的叫法, 标签, [(N,K,sc)…], ρ 表)
COND = {0: ("基准", "A", MAIN, RH), 1: ("定位误差 0.2 m", "pos0.2", MAIN, RH), 2: ("天线相位误差 20 度", "ph20", MAIN, RH), 3: ("10% 天线单元失效", "fail10", MAIN, RH),
        4: ("接收增益偏差 3 dB", "gerr3", MAIN, RH), 5: ("莱斯衰落 K=−4.3 dB", "rice-4.3", MAIN, RH), 6: ("节点掉电重启、电量上报有误差", "thr_obs", MAIN, RH),
        **{7 + i: (f"{c[0]} 台发射机、{c[1]} 个节点", "A", [c], RH_S) for i, c in enumerate(SCALE)}}


def spec(exp, stage, purpose, seeds, cases, rhos, cfgs, **k):
    return dict(exp=exp, stage=stage, purpose=purpose, seeds=list(seeds), cases=cases, rhos=rhos, cfgs=cfgs, arms=ARMS, cache_hmax=30, timeout_s=7200, **k)


def formal(stage):
    """正式段两个 spec:cond = 基准 + 六种非理想条件;scale = 四种规模。"""
    return spec("H", "cond", "formal", FORMAL, MAIN, RH, {**BASE, **CONDS}) if stage == "cond" else spec("H", "scale", "formal", FORMAL, SCALE, RH_S, BASE) if stage == "scale" else None


def ref(cases, rhos, cfgs):
    """给冻结的 sim_v2/run.py 跑的参照。"""
    return dict(exp="H_REF", purpose="dev", code_sha="a2a4f352f7ba", seeds=DEV, cases=cases, rhos=rhos, cfgs=cfgs, methods=["pdws", "dws0"])


def all_specs():
    r = lambda stage, cases, rhos, cfgs, **k: spec("REG", stage, "regress", k.pop("seeds", DEV), cases, rhos, cfgs, **k)
    return {"H_cond": formal("cond"), "H_scale": formal("scale"),
            "REG_base": r("base", MAIN, RH, BASE), "REG_cond": r("cond", MAIN, RH, CONDS), "REG_scale": r("scale", SCALE, RH_S, BASE),
            "REG_memo40": r("memo40", [[25, 55, 2.5], [16, 64, 2]], [1.2], BASE, seeds=[91000, 91001], memo_max=40),             # 溢出矩阵不记,和记的比
            "REF_G": dict(r("ref_for_H", MAIN, RH, BASE), cache_hmax=300),                                                         # 给 addendum_G/G_run.py 跑
            "REF_cond": ref(MAIN, RH, CONDS), "REF_scale": ref(SCALE, RH_S, BASE)}


if __name__ == "__main__":
    for n, s in all_specs().items():
        with open(os.path.join(D, n + ".json"), "w") as f:
            json.dump(s, f, ensure_ascii=False, indent=1); f.write("\n")
        print("已写", n)
