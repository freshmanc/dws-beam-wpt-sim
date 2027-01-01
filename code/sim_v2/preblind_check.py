"""sim_v2/preblind_check.py —— 揭盲前的固定核查(所有方法一视同仁;只核一致性与守恒,不比较方法成绩)。

用法:python preblind_check.py OUT_DIR --code CODE_SHA [--units] [--out 报告前缀]
核:
 1 能量守恒:每行每个方法的 ebal_resid(相对 C 的最大残差)≤ 1e-9;
 2 consist:闭环方法“边跑边结算 = 重放结算”(dt≥2 的“记录”单列,不算异常);
 3 重放结算:J 一律来自重放结算(settle),这里核 J 有限、U 向量长度 = K、J = (1−λ)mean U + λ max U;
 4 命题 2 逐路径检查的违例计数(按实验汇总,判读见预注册第 7 节);
 5 单元自检(--units 时调 tests_unit.py);
 6 实例描述量跨文件一致:同一 (N,K,sc,seed,ρ) 在所有文件里的 load_mW、off_frac、n_events 相同;
 7 C1 的 C/ℓ=300 档与 M1(曲线A)、M1L(线性)同种子的 pdws、dws0、greedy 的 J 逐位相同;
 8 code_sha 全部等于 --code,去重键无重复。
结果写 <前缀>.json 与 .md 存档;任何一项不过,退出码 1。"""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

from policies import guarantee_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("--code", required=True)
    ap.add_argument("--units", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = dict(code=a.code, files={}, problems=[])
    desc = {}
    J = defaultdict(dict)
    keys = set()
    p2 = defaultdict(lambda: [0, 0])
    for fn in sorted(os.listdir(a.out_dir)):
        if not fn.endswith(".jsonl"):
            continue
        spec = fn[:-6]
        nrow = 0
        for ln, l in enumerate(open(os.path.join(a.out_dir, fn))):
            if not l.strip():
                continue
            d = json.loads(l)
            nrow += 1
            k = (d.get("exp"), d["N"], d.get("K"), d.get("sc"), d["seed"], d["rho_net"], d["label"], d.get("cfg_hash"), d.get("T"), d.get("T_score"), tuple(d["methods"]))
            if k in keys:
                res["problems"].append(f"去重键重复 {fn}:{ln + 1}")
            keys.add(k)
            if d.get("code_sha") != a.code:
                res["problems"].append(f"code_sha 不符 {fn}:{ln + 1}")
            ik = (d["N"], d["K"], float(d["sc"]), d["seed"], d["rho_net"])
            info = d.get("info", {})
            dd = {x: info.get(x) for x in ("load_mW", "off_frac", "n_events") if x in info}
            if dd:
                if ik in desc and desc[ik][0] != dd:
                    res["problems"].append(f"实例描述量跨文件不一致 {ik}:{desc[ik][1]} 与 {fn}")
                desc.setdefault(ik, (dd, fn))
            lam = float(d.get("cfg", {}).get("lam", 0.5))
            for m, j in d.get("J", {}).items():
                mm = d.get("m", {}).get(m, {})
                if not np.isfinite(j):
                    res["problems"].append(f"J 非有限 {fn}:{ln + 1} {m}")
                U = d.get("U", {}).get(m)
                if U is None or len(U) != d["K"] or abs((1 - lam) * np.mean(U) + lam * np.max(U) - j) > 1e-12:
                    res["problems"].append(f"J 与 U 向量不符 {fn}:{ln + 1} {m}")
                if float(mm.get("ebal_resid", 0.0) or 0.0) > 1e-9:
                    res["problems"].append(f"能量守恒残差 {mm.get('ebal_resid')} {fn}:{ln + 1} {m}")
                J[(spec, d["label"]) + ik][m] = j
            for m, v in d.get("consist", {}).items():
                if v != "ok" and not str(v).startswith("记录(dt≥2)"):
                    res["problems"].append(f"consist 异常 {fn}:{ln + 1} {m} {v}")
            for m, z in d.get("diag", {}).items():
                if z:
                    p2[(spec, m)][0] += 1
                    p2[(spec, m)][1] += int(guarantee_bad(z, mono=(z.get("theta") == "mono")))
        res["files"][fn] = nrow
    res["prop2"] = {f"{s}|{m}": dict(runs=v[0], bad=v[1]) for (s, m), v in sorted(p2.items())}
    n7 = bad7 = 0
    for (spec, lab, N, K, sc, seed, rho), js in J.items():
        if spec != "C1_c300":
            continue
        ref = ("M1L_fast", "lin") if lab.endswith("_lin") else ("M1_fast", "A")
        r = J.get(ref + (N, K, sc, seed, rho))
        if r is None:
            continue
        for m in ("pdws", "dws0", "greedy"):
            if m in js and m in r:
                n7 += 1
                if js[m] != r[m]:
                    bad7 += 1; res["problems"].append(f"C1 300 档与 {ref[0]} 不同 {N},{seed},{rho} {m}")
    res["c1_300_checked"] = n7
    if a.units:
        here = os.path.dirname(os.path.abspath(__file__))
        p = subprocess.run([sys.executable, os.path.join(here, "tests_unit.py")], capture_output=True, text=True)
        res["unit_tests"] = p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-500:]
        if "全部通过" not in res["unit_tests"]:
            res["problems"].append("单元自检不过")
    pre = a.out or os.path.join(a.out_dir, "揭盲前核查")
    json.dump(res, open(pre + ".json", "w"), ensure_ascii=False, indent=1)
    lines = ["# 揭盲前固定核查", "", f"code_sha {a.code};文件 {len(res['files'])} 个;行 {sum(res['files'].values())}",
             f"C1 300 档逐位核对 {n7} 项,不同 {bad7};问题 {len(res['problems'])} 条", "", "## 命题 2 违例(运行数/违例数)", "```"]
    lines += [f"{k}: {v['runs']}/{v['bad']}" for k, v in res["prop2"].items()] + ["```", "", "## 问题", "```"] + res["problems"][:500] + ["```"]
    open(pre + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))
    sys.exit(1 if res["problems"] else 0)


if __name__ == "__main__":
    main()
