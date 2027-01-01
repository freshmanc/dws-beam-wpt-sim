"""生成补充 G 的全部 spec。null = 还没定的参数,G_run.py 见到就拒绝运行;由 G_summ.py 的 select2 / adopt 按规则填。
第二段选参的 G_tune2.json 由 G_summ.py select1 生成(用这里的 grid2)。
用法:python G_specs.py(只在选参开始前跑;发现已有填过的 spec 或已生成的第二段就拒绝覆盖)。"""
import json
import os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs")
CASES, RH = [[9, 20, 1], [16, 40, 2]], [0.9, 1.0, 1.1, 1.2]
LIN, A = {"lin": {}}, {"A": {"rect": "xiaoA"}}
Q0 = 1e6
F3 = [["soc02_F", "soc_s", dict(band=0.5, q=1, norm="abs")],                                    # 补充 F 的采用版 S37、G18、Q02
      ["greedy_F", "greedy_x", dict(form="pow", h0=100.0, p=1, norm="abs", spill_aware=True)],
      ["gpred_F", "gpred_s", dict(H=30, a=0.25, u="U5", R="D", norm="abs")]]


def fx(L=0, D=0, B="B0", m=1, Q=Q0, c=0.5, M=4, **k):
    """B:"B0"、"B1"、("B2", b)、("B3", β)。"""
    d = dict(c=float(c), M=M, m=m, L=L, D=D, B=B if isinstance(B, str) else B[0], Q=float(Q), **k)
    if not isinstance(B, str):
        d["b" if B[0] == "B2" else "beta"] = float(B[1])
    return d


ORIG, ORIG_S = fx(), fx(L=1)                                                                     # 主实验的 Fluid-RS、Fluid-RS+S


def grid1():
    """第一段 R01–R72(规则 §4)。"""
    g = [fx(L, D, B, m) for L, D in ((0, 0), (1, 0), (0, 1), (1, 1)) for B in ("B0", "B1", ("B2", 0.2), ("B2", 0.5)) for m in (0, 1, 4)]
    g += [fx(L, D, ("B3", be), m) for L, D in ((0, 0), (0, 1), (1, 1)) for be in (3, 30, 300) for m in (1, 4)]
    g += [fx(L, D, B, 1, Q=0) for L, D in ((0, 0), (0, 1), (1, 1)) for B in ("B0", ("B2", 0.5))]
    return [[f"R{i + 1:02d}", "fluid_x", k] for i, k in enumerate(g)]


def grid2(kw):
    """第二段 R73–R80:固定第一段选中的 L、D、B、Q、m,换 c、M;R80 只把 m 换成 16。"""
    g = [dict(kw, c=c, M=M) for c in (0.125, 0.25, 0.5, 1.0) for M in (4, 16) if (c, M) != (0.5, 4)] + [dict(kw, c=0.5, M=4, m=16)]
    return [[f"R{i + 73:02d}", "fluid_x", k] for i, k in enumerate(g)]


def tune(stage, arms):
    return dict(exp="G", stage=stage, purpose="dev", seeds=[91000, 91010], rhos=[1.0, 1.1, 1.2], cfgs=LIN, arms=arms)


def w(name, **k):
    k = dict(k)
    if not name.startswith("REF_frozen"):
        k["timeout_s"] = 7200
    k.setdefault("cases", CASES); k.setdefault("rhos", RH)
    with open(os.path.join(D, name + ".json"), "w") as f:
        json.dump(k, f, ensure_ascii=False, indent=1); f.write("\n")


def main():
    if os.path.exists(os.path.join(D, "G_tune2.json")):
        raise SystemExit("第二段的 spec 已经生成,不覆盖")
    for n in ("G_formal", "G_confirm"):
        f = os.path.join(D, n + ".json")
        if os.path.exists(f) and "null" not in open(f).read():
            raise SystemExit(f"{n} 已经填过参数,不覆盖")
    G = grid1()
    assert len(G) == 72 and G[1][2] == ORIG and G[13][2] == ORIG_S and len(grid2(ORIG)) == 8          # R02 = 原版,R14 = 原版+S
    w("G_tune1", **tune("tune1", G))
    w("G_confirm", exp="G", stage="confirm", purpose="dev", seeds=[91010, 91020], cfgs={**LIN, **A},
      arms=[["fluid_sel", "fluid_x", None], ["fluid_def", "fluid_x", ORIG], ["fluid_defS", "fluid_x", ORIG_S]])
    base = [["pdws", "pdws", {}], ["dws0", "dws0", {}]]
    w("G_formal", exp="G", stage="formal", purpose="formal", seeds=[84000, 84080], cfgs=A, cache_hmax=30,
      arms=base + [["fluid_adopt", "fluid_x", None], ["fluid_def", "fluid_x", ORIG]] + F3)
    # §8 第 1 项:本补充的跑法;REF_frozen 给冻结的 sim_v2/run.py,REF_F 给 addendum_F/F_run.py
    s2 = dict(seeds=[91000, 91002], cfgs={**LIN, **A})
    w("REG_main", exp="REG", stage="main", purpose="regress", cache_hmax=300, arms=base + [["fluid_def", "fluid_x", ORIG], ["fluid_defS", "fluid_x", ORIG_S]] + F3, **s2)
    w("REF_frozen", exp="G_REF", purpose="dev", code_sha="a2a4f352f7ba", methods=["pdws", "dws0", "fluid_rs", "fluid_rs_s"], **s2)
    w("REF_F", exp="REG", stage="ref_for_G", purpose="regress", cache_hmax=300, arms=F3, **s2)
    # §8 第 5 项:确认段对冻结代码(确认段跑完后由 start_dev.sh 跑)
    w("REF_frozen_confirm", exp="G_REF", purpose="dev", code_sha="a2a4f352f7ba", methods=["fluid_rs", "fluid_rs_s"], seeds=[91010, 91020], cfgs={**LIN, **A})
    # §8 第 2 项只用它生成占用样本(每个种子 16 份),不拿来跑
    w("REG_occ", exp="REG", stage="occ", purpose="regress", arms=[["o", "fluid_x", fx(M=16)]], **s2)
    # §8 第 3 项(溢出非对准项置零,D=1 对 D=0)和第 6 项(B2(b=1)、β=0 的 B3 对只留 >1e-12 候选的版本)
    arms, pairs = [], []
    for i, (B, L, m, Q) in enumerate((("B0", 0, 1, Q0), ("B0", 1, 4, 0), ("B1", 0, 0, Q0), ("B1", 1, 1, Q0), (("B2", 0.2), 0, 1, Q0), (("B2", 0.5), 1, 4, 0), (("B3", 30), 0, 4, Q0), (("B3", 300), 1, 1, Q0))):
        arms += [[f"z{i}D{D_}", "fluid_x0", fx(L, D_, B, m, Q)] for D_ in (0, 1)]; pairs.append([f"z{i}D1", f"z{i}D0", "3"])
        if i in (0, 3, 4, 7):                                                                  # 真实溢出:只看 D 有没有改变排程
            arms += [[f"r{i}D{D_}", "fluid_x", fx(L, D_, B, m, Q)] for D_ in (0, 1)]; pairs.append([f"r{i}D1", f"r{i}D0", "说明"])
    for i, (L, D_, m, Q) in enumerate(((0, 0, 1, Q0), (1, 1, 4, Q0), (0, 1, 0, 0))):
        pos = fx(L, D_, "Bpos", m, Q)
        arms += [[f"p{i}", "fluid_pos", pos], [f"p{i}B2b1", "fluid_x", fx(L, D_, ("B2", 1), m, Q)], [f"p{i}B3b0", "fluid_x", fx(L, D_, ("B3", 0), m, Q)]]
        pairs += [[f"p{i}B2b1", f"p{i}", "6"], [f"p{i}B3b0", f"p{i}", "6"]]
    w("REG_pairs", exp="REG", stage="pairs", purpose="regress", seeds=[91000, 91001], cfgs={**LIN, **A}, arms=arms, pairs=pairs)
    # 冒烟:N9、N16 各一格,正式段的 7 个臂;采用版的参数只是占位
    w("SMOKE_G", exp="SMOKE", stage="G", purpose="dev", seeds=[91000, 91001], rhos=[1.0], cfgs=A, cache_hmax=300,
      arms=base + [["fluid_adopt", "fluid_x", fx(1, 1, ("B2", 0.2), 1)], ["fluid_def", "fluid_x", ORIG]] + F3)
    # 计时:第一段 72 组,加第二段的 8 组(按最省和最费的两种 L、D 各来一遍);每个大小一个实例
    w("SMOKE_time", exp="SMOKE", stage="time", purpose="dev", seeds=[91000, 91001], rhos=[1.0], cfgs=LIN,
      arms=G + [["a" + a, f, k] for a, f, k in grid2(ORIG)] + [["b" + a, f, k] for a, f, k in grid2(fx(1, 1, ("B2", 0.5), 1))])


if __name__ == "__main__":
    main()
