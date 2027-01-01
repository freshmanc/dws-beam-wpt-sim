"""生成补充 F 的全部 spec。null = 还没定的参数,F_run.py 见到就拒绝运行;由 F_summ.py 的 select / adopt 按规则填。
用法:python _gen_specs.py(只在选参开始前跑;发现已有填过的 spec 就拒绝覆盖)。"""
import json
import os

D = os.path.dirname(os.path.abspath(__file__))
CASES, RH = [[9, 20, 1], [16, 40, 2]], [0.9, 1.0, 1.1, 1.2]
LIN, A = {"lin": {}}, {"A": {"rect": "xiaoA"}}
NS = {"soc02": ["soc02_ns", "soc_x", dict(band=0.3, q=2, norm="abs")],                      # 丙版:补充 E 采用的 S31、G24、P27
      "greedy": ["greedy_ns", "greedy_x", dict(form="pow", h0=300.0, p=4, norm="abs")],
      "gpred": ["gpred_ns", "gpred_x", dict(H=60, a=0.5, u="U3")]}


def w(name, **k):
    k = dict(k)
    if name != "REF_frozen":
        k["timeout_s"] = 7200
    k.setdefault("cases", CASES); k.setdefault("rhos", RH)
    with open(os.path.join(D, name + ".json"), "w") as f:
        json.dump(k, f, ensure_ascii=False, indent=1); f.write("\n")


def soc_grid():
    g = [(0, 0, n) for n in ("abs", "load")]
    g += [(b, q, n) for b in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0) for q in (0, 1, 2, 4) for n in ("abs", "load")]
    return [[f"S{i + 1:02d}", "soc_s", dict(band=float(b), q=q, norm=n)] for i, (b, q, n) in enumerate(g)]


def greedy_grid():
    f = [dict(form="pow", h0=float(h), p=p) for h in (1, 3, 10, 30, 100, 300) for p in (0.5, 1, 2, 4)]
    f += [dict(form="lin", p=p) for p in (1, 2, 4)] + [dict(form="exp", tau_u=float(t)) for t in (10, 30, 100, 300, 1000)]
    g = [dict(x, norm=n) for n in ("abs", "load") for x in f]
    g += [dict(form="pow", h0=float(h), p=p, norm=n) for n in ("abs", "load") for h, p in ((300, 8), (1000, 4), (1000, 8))]
    return [[f"G{i + 1:02d}", "greedy_x", dict(x, spill_aware=True)] for i, x in enumerate(g)]


def gpred_grid():
    one = [(H, a, u, "abs") for H in (30, 60, 300) for a in (0.25, 0.5, 1) for u in ("U3", "U5")]
    one += [(60, a, u, "abs") for a in (0.25, 0.5, 1) for u in ("U2", "U4")] + [(60, 2, u, "abs") for u in ("U3", "U5")] + [(60, 1, "U1", "abs")]
    one += [(60, a, u, "load") for a in (0.25, 0.5, 1) for u in ("U3", "U5")]
    g = [(R, *x) for R in ("D", "B") for x in one]
    return [[f"Q{i + 1:02d}", "gpred_s", dict(H=H, a=a, u=u, R=R, norm=n)] for i, (R, H, a, u, n) in enumerate(g)]


def main():
    for n in ("F_formal", "F_confirm"):
        f = os.path.join(D, n + ".json")
        if os.path.exists(f) and "null" not in open(f).read():
            raise SystemExit(f"{n} 已经填过参数,不覆盖")
    S, G, Q = soc_grid(), greedy_grid(), gpred_grid()
    assert (len(S), len(G), len(Q)) == (58, 70, 66)
    for n, g in (("soc", S), ("greedy", G), ("gpred", Q)):
        w(f"F_tune_{n}", exp="F", stage=f"tune_{n}", purpose="dev", seeds=[91000, 91010], rhos=[1.0, 1.1, 1.2], cfgs=LIN, arms=g, **(dict(cache_hmax=300) if n == "gpred" else {}))
    dfl = {"soc02": [["soc02_def", S[18]]], "greedy": [["greedy_def", G[1]]], "gpred": [["gpred_defD", Q[26]], ["gpred_defB", Q[59]]]}      # S19、G02、Q27、Q60
    fn = {"soc02": "soc_s", "greedy": "greedy_x", "gpred": "gpred_s"}
    w("F_confirm", exp="F", stage="confirm", purpose="dev", seeds=[91010, 91020], cfgs={**LIN, **A}, cache_hmax=None,
      arms=[a for m in NS for a in ([[al, *x[1:]] for al, x in dfl[m]] + [[m + "_sel", fn[m], None], NS[m]])])
    base = [["pdws", "pdws", {}], ["dws0", "dws0", {}], ["pdws_ns", "pdws", dict(spill_aware=False)]]
    w("F_formal", exp="F", stage="formal", purpose="formal", seeds=[83000, 83080], cfgs=A, cache_hmax=None,
      arms=base + [[m + "_adopt", fn[m], None] for m in NS] + list(NS.values()))
    # §8 第 1 项:本补充的跑法 对 冻结的 sim_v2/run.py(REF_frozen 是给它用的 spec)
    w("REG_spill", exp="REG", stage="spill", purpose="regress", seeds=[91000, 91002], cfgs={**LIN, **A}, arms=base + [S[18], G[1]])
    w("REF_frozen", exp="F_REF", purpose="dev", code_sha="a2a4f352f7ba", seeds=[91000, 91002], cfgs={**LIN, **A}, methods=["pdws", "dws0", "pdws_nospill", "soc02_s", "greedy_s"])
    # §8 第 2 项:打分用的张量非对准项置零,对补充 E 的不算溢出版
    sp = [S[i][2] for i in (18, 30, 33, 19, 53)]                                            # S19、S31、S34(load,q4)、S20(load,q0)、S54(load,q1)
    gg = [{k: v for k, v in G[i][2].items() if k != "spill_aware"} for i in (1, 23, 58, 60)]     # G02、G24、G59(lin,load)、G61(exp,load)
    gp = [(60, 1, "U1"), (60, 0.5, "U3"), (300, 0.25, "U2"), (30, 2, "U4")]
    arms, pairs = [], []
    for i, k in enumerate(sp):
        arms += [[f"es{i}", "soc_x", k], [f"zs{i}", "soc_s0", k]]; pairs.append([f"zs{i}", f"es{i}"])
    for i, k in enumerate(gg):
        arms += [[f"eg{i}", "greedy_x", k], [f"zg{i}", "greedy_s0", k]]; pairs.append([f"zg{i}", f"eg{i}"])
    for i, (H, a, u) in enumerate(gp):
        arms.append([f"ep{i}", "gpred_x", dict(H=H, a=a, u=u)])
        for R in "DB":
            arms.append([f"zp{i}{R}", "gpred_s0", dict(H=H, a=a, u=u, R=R)]); pairs.append([f"zp{i}{R}", f"ep{i}"])
    w("REG_zero", exp="REG", stage="zero", purpose="regress", seeds=[91000, 91001], cfgs={**LIN, **A}, cache_hmax=300, arms=arms, pairs=pairs)
    # 冒烟:1 个实例,9 个正式臂类型;采用版的参数只是占位
    w("SMOKE_F", exp="SMOKE", stage="F", purpose="dev", cases=[[9, 20, 1]], seeds=[91000, 91001], rhos=[1.0], cfgs=A, cache_hmax=300,
      arms=base + [["soc02_adopt", *S[30][1:]], ["greedy_adopt", *G[23][1:]], ["gpred_adopt", *Q[41][1:]]] + list(NS.values()))


if __name__ == "__main__":
    main()
