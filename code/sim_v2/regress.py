"""sim_v2/regress.py —— 回归:新代码在“关掉新功能”或“与前期试验同开关”时,与前期结果逐位比对。

  python regress.py specs        生成 regress/spec_ref.json、spec_pdws.json、spec_small.json
  python regress.py compare      读 regress/*.jsonl 与前期结果,写 regress/REGRESS_RESULT.md(逐项列出,全过才算过)
前期结果文件的位置、前期的方法名都写在外部参照表里(环境变量 SIMV2_REFS,缺省为 sim_v2 上一级的 sim_v2_refs/regress_refs.json):
  main :前期主表(只有 J;6 个实例 × DWS-0 与 11 个基线;只许 purpose=regress_ref)
  pdws :P-DWS、rec_clip、rec_fix、未调参 S1(有 J 和排程 sha1;P-DWS 族一律用 emax_mode="traj" 旧写法比对)
  small:前期三个小试验(非线性整流、门槛节点、观测层;有 J、新指标、排程 sha1、上报计数)
只为回归用的旧写法开关:dws0_nospill_accum(剩余容量累加溢出)、gerr_mode="out_raw"、obs rng="seq"、整流曲线 prelimA/prelimB。
比对:J 用 Python float 全等(repr 相同即逐位相同);有 sha1 的再比排程 sha1;小试验的新指标(ep/longest/restarts/U)也全等。
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.dirname(HERE)
OUT = os.path.join(HERE, "regress")
REFS = os.environ.get("SIMV2_REFS", os.path.join(FG, "sim_v2_refs", "regress_refs.json"))
CASE = {9: (20, 1), 16: (40, 2)}
NODE = {"T1": dict(h_on=0.02, e_rst_s=2.0), "T2": dict(h_on=0.05, e_rst_s=5.0), "T3": dict(h_on=0.15, e_rst_s=10.0)}
OBS = dict(period=5, delay=1, loss=0.05, noise=0.01)
TRAJ = {"emax_mode": "traj"}


def refs():
    return json.load(open(REFS, encoding="utf-8"))


def _curve(R, v):
    c = R["small"]["curves"][v]
    return {} if c is None else {"rect": c}


def small_jobs(R, exp, N, seed, rho, var):
    """返回 [(label, cfg, [[别名, 方法], …])];别名经参照表映射到前期的臂名。"""
    if exp == "e1":
        ms = [["dws0", "dws0"], ["dws0_nospill", "dws0_nospill_accum"], ["greedy", "greedy"], ["soc02", "soc02"], ["fluid_rs", "fluid_rs"]]
        if var != "lin":
            ms.append(["dws0_nl", "dws0_nl"])
        if rho == 1.0 and var in ("lin", "A"):
            ms.append(["greedy_pred", "greedy_pred"])
        return [(f"e1_{var}", _curve(R, var), ms)]
    if exp == "e2":
        ms = [["dws0", "dws0"], ["dws0_thr", "dws0_thr"], ["greedy", "greedy"], ["soc02", "soc02"], ["fluid_rs", "fluid_rs"]]
        return [(f"e2_{var}", dict(node=NODE[var]), ms)]
    g = 1.0 if var == "W1" else 0.0
    base = dict(gerr_db=g, gerr_mode="out_raw")
    return [(f"e3_{var}_true", base, [["dws0_true", "dws0"], ["greedy_true", "greedy"], ["soc02", "soc02"], ["fluid_rs", "fluid_rs"]]),
            (f"e3_{var}_dr", dict(base, obs=dict(OBS, mode="dr", rng="seq")), [["dws0_obsDR", "dws0"], ["greedy_obsDR", "greedy"]]),
            (f"e3_{var}_hold", dict(base, obs=dict(OBS, mode="hold", rng="seq")), [["dws0_obsHold", "dws0"]])]


def specs():
    R = refs()
    os.makedirs(OUT, exist_ok=True)
    jobs = [{"N": N, "K": CASE[N][0], "sc": CASE[N][1], "seed": s, "rho": r, "label": "refdefault", "cfg": {}, "methods": list(R["main"]["names"])}
            for (N, s, r) in R["main"]["instances"]]
    json.dump({"exp": "REG_REF", "purpose": "regress_ref", "split_methods": True, "jobs": jobs}, open(os.path.join(OUT, "spec_ref.json"), "w"), indent=1)
    jobs = []
    for (_, N, s, r, var, arms) in R["pdws"]["cases"]:
        c = R["pdws"]["curves"][var]
        jobs.append({"N": N, "K": CASE[N][0], "sc": CASE[N][1], "seed": s, "rho": r, "label": f"pdws_{var}", "cfg": ({} if c is None else {"rect": c}),
                     "methods": [[a, m, TRAJ] for (a, m, _) in arms]})
    json.dump({"exp": "REG_PDWS", "purpose": "dev", "split_methods": True, "jobs": jobs}, open(os.path.join(OUT, "spec_pdws.json"), "w"), indent=1, ensure_ascii=False)
    jobs = []
    for (exp, N, s, r, var) in R["small"]["cases"]:
        for (lab, cfg, ms) in small_jobs(R, exp, N, s, r, var):
            jobs.append({"N": N, "K": CASE[N][0], "sc": CASE[N][1], "seed": s, "rho": r, "label": lab, "cfg": cfg, "methods": ms})
    json.dump({"exp": "REG_SMALL", "purpose": "dev", "split_methods": True, "jobs": jobs}, open(os.path.join(OUT, "spec_small.json"), "w"), indent=1, ensure_ascii=False)
    print("specs written")


def _load(path):
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return rows


def _merge(rows, key):
    d = {}
    for r in rows:
        e = d.setdefault(key(r), dict(J={}, sha={}, m={}, err={}, consist={}, obs={}))
        for f in ("J", "sha", "m", "err", "consist", "obs"):
            e[f].update(r.get(f, {}))
    return d


def compare():
    R = refs()
    lines = ["# sim_v2 回归结果", "", "比对口径:J 浮点全等(逐位);有排程 sha1 的前期结果另比 sha1;小试验新指标(断电段数/最长断电/重启次数/U)全等。",
             "“一致性”列:闭环方法边跑边结算与按排程重放结算的结果是否相同。", ""]
    allok = True
    ref = {(r["N"], r["seed"], r["rho_net"]): r for r in _load(os.path.join(FG, R["main"]["file"]))}
    mine = _merge(_load(os.path.join(OUT, "ref.jsonl")), lambda r: (r["N"], r["seed"], r["rho_net"]))
    lines += ["## 1. 前期主表(DWS-0 + 11 个基线,默认配置)", "```", "实例               方法         新 J                    前期 J                  逐位 一致性"]
    n = ok = 0
    for (N, s, rho) in R["main"]["instances"]:
        e = mine.get((N, s, rho), dict(J={}, err={}, consist={}))
        for a, b in R["main"]["names"].items():
            n += 1
            jn, jo = e["J"].get(a), ref[(N, s, rho)]["J"].get(b)
            same = jn is not None and jn == jo
            ok += same
            lines.append(f"N{N:<2} {s} ρ{rho:<4} {a:12s} {jn!r:22s} {jo!r:22s} {'是' if same else '否'}   {e['consist'].get(a, '-')}{'  ERR' if a in e['err'] else ''}")
    lines += ["```", f"前期主表:{ok}/{n} 逐位相同", ""]
    allok &= (ok == n)
    lines += ["## 2. P-DWS 族(emax_mode=traj;J + 排程 sha1)", "```"]
    mine = _merge(_load(os.path.join(OUT, "pdws.jsonl")), lambda r: (r["N"], r["seed"], r["rho_net"], r["label"]))
    n = ok = 0
    for (f, N, s, rho, var, arms) in R["pdws"]["cases"]:
        rJ, rS = {}, {}
        for r in _load(os.path.join(FG, f)):
            if (r["N"], r["seed"], r["rho_net"], r["var"]) == (N, s, rho, var):
                rJ.update(r["J"]); rS.update(r["sha"])
        e = mine.get((N, s, rho, f"pdws_{var}"), dict(J={}, sha={}, err={}, consist={}))
        for (a, m, ra) in arms:
            n += 1
            same = e["J"].get(a) is not None and e["J"].get(a) == rJ.get(ra) and e["sha"].get(a) == rS.get(ra)
            ok += same
            lines.append(f"N{N:<2} {s} ρ{rho:<4} {var:3s} {a:10s} J {e['J'].get(a)!r} / {rJ.get(ra)!r}  sha {str(e['sha'].get(a))[:10]} / {str(rS.get(ra))[:10]}  {'是' if same else '否'}  {e['consist'].get(a, '-')}")
    lines += ["```", f"P-DWS 族:{ok}/{n} 逐位相同(J 与排程 sha1 都相同)", ""]
    allok &= (ok == n)
    lines += ["## 3. 前期小试验(J + 排程 sha1 + 新指标 + 上报计数)", "```"]
    mine = _merge(_load(os.path.join(OUT, "small.jsonl")), lambda r: (r["N"], r["seed"], r["rho_net"], r["label"]))
    n = ok = 0
    MK = ("ep_mean", "ep_max", "longest_mean", "longest_max", "restarts", "U_mean", "U_max")
    for (exp, N, s, rho, var) in R["small"]["cases"]:
        refs_ = [r for r in _load(os.path.join(FG, R["small"]["files"][exp])) if (r["N"], r["seed"], r["rho_net"], r["var"]) == (N, s, rho, var)]
        assert len(refs_) == 1, (exp, N, s, rho, var, len(refs_))
        ref1 = refs_[0]
        amap = R["small"]["arms"][exp]
        for (lab, cfg, ms) in small_jobs(R, exp, N, s, rho, var):
            e = mine.get((N, s, rho, lab), dict(J={}, sha={}, m={}, err={}, consist={}, obs={}))
            for (a, m) in ms:
                n += 1
                ra = amap[a]
                jn, jo = e["J"].get(a), ref1["J"].get(ra)
                sh = e["sha"].get(a) == ref1["sha"].get(ra)
                bad = [k for k in MK if e["m"].get(a, {}).get(k) != ref1["m"].get(ra, {}).get(k)]
                ob = True
                if ra in ref1.get("info", {}).get("obs", {}):
                    ob = e["obs"].get(a) == ref1["info"]["obs"][ra]
                same = jn is not None and jn == jo and sh and not bad and ob
                ok += same
                lines.append(f"{exp} N{N:<2} {s} ρ{rho:<4} {var:3s} {a:14s} J {jn!r} / {jo!r}  sha {'同' if sh else '异'}  指标 {'同' if not bad else '异' + str(bad)}  上报计数 {'同' if ob else '异'}  {'是' if same else '否'}  {e['consist'].get(a, '-')}")
    lines += ["```", f"小试验:{ok}/{n} 逐位相同", ""]
    allok &= (ok == n)
    lines += [f"**总判定:{'全过' if allok else '有不过项'}**"]
    open(os.path.join(OUT, "REGRESS_RESULT.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"specs": specs, "compare": compare}[sys.argv[1]]()
