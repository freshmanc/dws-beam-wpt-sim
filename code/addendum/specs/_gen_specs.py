"""生成本补充的全部 spec(E1/E2/E3 开发段、正式段、回归、冒烟)。null = 还没定的参数,add_run.py 见到就拒绝运行;
由 add_summ.py 的 calib / grid / select / adopt 按规则填。用法:python _gen_specs.py(只在开发段开始前跑一次)。"""
import json
import os

D = os.path.dirname(os.path.abspath(__file__))
CASES, RH = [[9, 20, 1], [16, 40, 2]], [0.9, 1.0, 1.1, 1.2]
LIN, A = {"lin": {}}, {"A": {"rect": "xiaoA"}}
OBS = {"period": 5, "delay": 1, "loss": 0.05, "noise": 0.01, "mode": "dr", "e_rep": 0.0001, "dr_node": True}
REJ = {"rect": "xiaoA", "node": {"h_on": 0.08, "e_rst_s": 300.0}, "obs": OBS}      # = S6_specs/M2s.json 的 rejoin300
M2D = {"rect": "xiaoA", "node": {"h_on": 0.08, "e_rst_s": 2.0}, "obs": OBS}        # = S6_specs/M2.json 的 thr_obs
SCAN = [1, 3, 10, 30, 100, 300, 1000]
E1M = ["pdws_e", "dws0_e", "greedy_e"]


def w(name, **k):
    k = dict(k, timeout_s=7200)
    k.setdefault("cases", CASES); k.setdefault("rhos", RH)
    with open(os.path.join(D, name + ".json"), "w") as f:
        json.dump(k, f, ensure_ascii=False, indent=1); f.write("\n")


def cc(m):
    return 1 if m == "pdws_e" else {"9": None, "16": None}


def soc_grid():
    g = [(0, 0, n) for n in ("abs", "load")]
    g += [(b, q, n) for b in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0) for q in (0, 1, 2, 4) for n in ("abs", "load")]
    return [[f"S{i + 1:02d}", "soc_x", dict(band=float(b), q=q, norm=n)] for i, (b, q, n) in enumerate(g)]


def greedy_grid():
    f = [dict(form="pow", h0=float(h), p=p) for h in (1, 3, 10, 30, 100, 300) for p in (0.5, 1, 2, 4)]
    f += [dict(form="lin", p=p) for p in (1, 2, 4)] + [dict(form="exp", tau_u=float(t)) for t in (10, 30, 100, 300, 1000)]
    g = [dict(x, norm=n) for n in ("abs", "load") for x in f]
    return [[f"G{i + 1:02d}", "greedy_x", x] for i, x in enumerate(g)]


def gpred_grid():
    g = [(H, a, u) for H in (10, 30, 60, 120, 300) for a in (0.5, 1, 2) for u in ("U1", "U2", "U3", "U4")]
    return [[f"P{i + 1:02d}", "gpred_x", dict(H=H, a=a, u=u)] for i, (H, a, u) in enumerate(g)]


def main():
    # E1
    w("E1_calib", exp="E1", stage="calib", purpose="dev", seeds=[91000, 91010], cfgs=A, record_first=True, arms=[[f"{m}|0", m, dict(gamma=0, c=1)] for m in E1M])
    w("E1_scan", exp="E1", stage="scan", purpose="dev", seeds=[91000, 91010], cfgs=A, arms=[[f"{m}|{g}", m, dict(gamma=g, c=cc(m))] for m in E1M for g in SCAN])
    fa = [[f"{m}|g{i}", m, dict(gamma=0 if i == 0 else None, c=1 if i == 0 else cc(m))] for m in E1M for i in range(6)]
    w("E1_formal_A", exp="E1", stage="formal_A", purpose="formal", seeds=[82000, 82040], cfgs=A, arms=fa)
    w("E1_formal_lin", exp="E1", stage="formal_lin", purpose="formal", seeds=[82000, 82020], cfgs=LIN, arms=fa)
    # E2
    for n, g in (("soc", soc_grid()), ("greedy", greedy_grid()), ("gpred", gpred_grid())):
        w(f"E2_tune_{n}", exp="E2", stage=f"tune_{n}", purpose="dev", seeds=[91000, 91010], rhos=[1.0, 1.1, 1.2], cfgs=LIN, arms=g, **(dict(cache_hmax=300) if n == "gpred" else {}))
    dfl = [["soc02", "soc02", {}], ["greedy", "greedy", {}], ["gpred", "gpred_x", dict(H=60, a=1, u="U1")]]
    w("E2_confirm", exp="E2", stage="confirm", purpose="dev", seeds=[91010, 91020], cfgs={**LIN, **A}, cache_hmax=None,
      arms=dfl + [["soc02_sel", "soc_x", None], ["greedy_sel", "greedy_x", None], ["gpred_sel", "gpred_x", None]])
    w("E2_formal", exp="E2", stage="formal", purpose="formal", seeds=[82040, 82080], cfgs=A, cache_hmax=None,
      arms=[["pdws", "pdws", {}], ["dws0", "dws0", {}]] + dfl + [["soc02_adopt", "soc_x", None], ["greedy_adopt", "greedy_x", None], ["gpred_adopt", "gpred_x", None]])
    # E3
    e3 = [["a", "pdws", {}], ["b", "pdws_r", dict(reset_on_restart=True)], ["b2", "pdws_r", dict(reset_on_restart=True, no_drain_off=True)],
          ["c", "pdws", dict(shadow=False)], ["d", "pdws", dict(kappa=0.0)], ["e", "dws0", {}], ["f", "greedy", {}], ["g", "soc02", {}]]
    w("E3_diag", exp="E3", stage="diag", purpose="dev", seeds=[91000, 91020], cfgs=dict(rejoin300=REJ, m2def=M2D), arms=e3)
    # 回归(§1.4)
    ref = [[m, m, {}] for m in ("pdws", "dws0", "greedy", "soc02")]
    new = [["pdws_e0", "pdws_e", dict(gamma=0, c=1)], ["dws0_e0", "dws0_e", dict(gamma=0, c=1)], ["greedy_e0", "greedy_e", dict(gamma=0, c=1)],
           ["G02", "greedy_x", greedy_grid()[1][2]], ["S19", "soc_x", soc_grid()[18][2]], ["pdws_r0", "pdws_r", dict(reset_on_restart=False, no_drain_off=False)]]
    w("REG_main", exp="REG", stage="main", purpose="regress", seeds=[91000, 91002], cfgs={**LIN, **A}, arms=ref + new,
      pairs=[["pdws_e0", "pdws"], ["dws0_e0", "dws0"], ["greedy_e0", "greedy"], ["G02", "greedy"], ["S19", "soc02"], ["pdws_r0", "pdws"]])
    w("REG_rejoin", exp="REG", stage="rejoin", purpose="regress", seeds=[91000, 91002],
      cfgs=dict(rej_lin={k: v for k, v in REJ.items() if k != "rect"}, rej_A=REJ), arms=[ref[0], new[-1]], pairs=[["pdws_r0", "pdws"]])
    gp = lambda H: ([f"ref{H}", "greedy_pred", dict(H=H)], [f"cache{H}", "gpred_x", dict(H=H, a=1, u="U1")])
    w("REG_gpred60", exp="REG", stage="gpred60", purpose="regress", seeds=[91000, 91001], rhos=[1.0], cfgs={**LIN, **A}, cache_hmax=300, arms=list(gp(60)), pairs=[["cache60", "ref60"]])
    for H in (10, 300):
        w(f"REG_gpred{H}", exp="REG", stage=f"gpred{H}", purpose="regress", cases=[[9, 20, 1]], seeds=[91000, 91001], rhos=[1.0], cfgs=LIN, cache_hmax=300,
          arms=list(gp(H)), pairs=[[f"cache{H}", f"ref{H}"]])
    # 冒烟:N9、ρ=1.0、种子 91000;门槛的 γ、c 只为走到分支,不是定标值
    k = dict(cases=[[9, 20, 1]], seeds=[91000, 91001], rhos=[1.0], purpose="dev", exp="SMOKE")
    w("SMOKE_E1", stage="E1", cfgs=A, record_first=True, arms=[[f"{m}|{g}", m, dict(gamma=g, c=1)] for m in E1M for g in (0, 30)], **k)
    w("SMOKE_E2", stage="E2", cfgs=A, cache_hmax=300, arms=[["pdws", "pdws", {}], ["dws0", "dws0", {}]] + dfl + [soc_grid()[23], greedy_grid()[47], greedy_grid()[57], greedy_grid()[62], gpred_grid()[34], gpred_grid()[49], gpred_grid()[55]], **k)
    w("SMOKE_E3", stage="E3", cfgs=dict(rejoin300=REJ, m2def=M2D), arms=e3, **k)


if __name__ == "__main__":
    main()
