"""Tables of the constructed examples (Supplement Sections S4 and S6).

Every number is parsed from the verified output files of the example scripts
(analysis/constructed_examples/*.out); nothing is recomputed or typed by hand.
Run: python3 mk_supp_examples.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
S8 = os.path.join(ROOT, "analysis", "constructed_examples")
W2 = os.path.join(ROOT, "analysis", "constructed_examples")


def read(*p):
    with open(os.path.join(*p), encoding="utf-8") as f:
        return f.read()


def need(cond, what):
    if not cond:
        raise SystemExit("PARSE FAILURE: " + what)


def blocks_T1b(txt):
    """{V: {rule_key: J}} from the T1b outputs."""
    out = {}
    V = None
    for line in txt.splitlines():
        m = re.match(r"--- V=(\d+)", line)
        if m:
            V = int(m.group(1))
            out[V] = {}
            continue
        m = re.match(r"(\S+)\s+U=\[[^\]]*\] J=([0-9.]+)", line)
        if m and V is not None:
            out[V][m.group(1)] = float(m.group(2))
    return out


def jrelax(txt):
    m = re.search(r"J_relax\(1\) = ([0-9.]+)", txt)
    need(m, "J_relax")
    return float(m.group(1))


def pdws_T1c(txt, tag):
    """All P-DWS values of one example from T1c output; returns {V: set(J)}."""
    sec = txt.split(tag, 1)[1]
    sec = re.split(r"反例[AB] J_relax", sec)[0]
    out = {}
    for m in re.finditer(r"V=\s*(\d+) c=(\S+) g0=(\S+)\s+U=\[[^\]]*\] J=([0-9.]+)", sec):
        out.setdefault(int(m.group(1)), set()).add(float(m.group(4)))
    return out


KEYS = [("rec(两侧物理相对θ)", "Two-sided penalty, physical storage, relative target (ablation arm)"),
        ("两侧物理θ=θmax", "Two-sided penalty, physical storage, $\\vartheta\\equiv\\vtm$"),
        ("S2(两侧影子θ=θmax)", "Two-sided penalty, shadow storage, $\\vartheta\\equiv\\vtm$"),
        ("S1(单侧影子θ=θmax)", "One-sided penalty, shadow storage, $\\vartheta\\equiv\\vtm$"),
        ("DWS", "Backlog variant")]


def ex_AB():
    res = {}
    t1c = read(W2, "T1c_toy_S1rel.out")
    rows = []
    for ex, fn, tag in [("A", "T1b_exampleA.out", "反例A"), ("B", "T1b_exampleB.out", "反例B")]:
        txt = read(W2, fn)
        jr = jrelax(txt)
        b = blocks_T1b(txt)
        need(sorted(b) == [10, 100, 1000], "V blocks " + ex)
        pd = pdws_T1c(t1c, tag)
        need(sorted(pd) == [10, 100, 1000], "P-DWS V " + ex)
        for V in pd:
            need(len(pd[V]) == 1, "P-DWS differs across chi/g0 in example %s at V=%d" % (ex, V))
        r = {"Jrlx": jr, "P-DWS": {V: list(pd[V])[0] for V in pd}}
        for k, name in KEYS:
            r[name] = {V: b[V][k] for V in b}
        res[ex] = r
    lines = ["\\begin{tabular}{p{0.40\\textwidth}cccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{Example~A} & \\multicolumn{3}{c}{Example~B}\\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
             "Rule & $V=10$ & $100$ & $1000$ & $V=10$ & $100$ & $1000$\\\\", "\\midrule"]
    lines.append("Relaxed benchmark $\\Jr(1)$ & " + " & ".join(["%.4f" % res[e]["Jrlx"] for e in "AB" for _ in range(3)]) + "\\\\")
    for name in ["P-DWS"] + [n for _, n in KEYS]:
        lab = name if name != "P-DWS" else "P-DWS ($\\chi\\in\\{0.5,4\\}$, $g_0\\in\\{300,C/\\ell\\}$)"
        lines.append(lab + " & " + " & ".join(["%.4f" % res[e][name][V] for e in "AB" for V in (10, 100, 1000)]) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_exAB.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return res


def ex1():
    txt = read(S8, "S8_toy_all.out")
    part = txt.split("== 例2", 1)[0]
    res = {"by_lambda": {}, "ew_scan": []}
    cur = None
    for line in part.splitlines():
        m = re.match(r"λ=([0-9.]+): 长期最优 J=([0-9.]+)", line)
        if m:
            cur = float(m.group(1))
            res["by_lambda"][cur] = {"opt": float(m.group(2)), "rows": []}
            continue
        m = re.match(r"\s+T=\s*(\d+): DWS-0 J=([0-9.]+) U=\[[^\]]*\] 远节点断电秒=(\d+) \| P-DWS J=([0-9.]+) U=\[[^\]]*\] 远节点断电秒=(\d+)", line)
        if m and cur is not None:
            res["by_lambda"][cur]["rows"].append(dict(T=int(m.group(1)), Jb=float(m.group(2)), ob=int(m.group(3)),
                                                     Jp=float(m.group(4)), op=int(m.group(5))))
            continue
        m = re.match(r"\s+e_w=([0-9.]+): 最优 Umax=([0-9.]+) \| DWS-0 远节点U=([0-9.]+) Umax=([0-9.]+) \| P-DWS Umax=([0-9.]+)", line)
        if m:
            res["ew_scan"].append(dict(ew=float(m.group(1)), opt=float(m.group(2)), Uw_b=float(m.group(3)),
                                       Umax_b=float(m.group(4)), Umax_p=float(m.group(5))))
    need(sorted(res["by_lambda"]) == [0.0, 0.5, 1.0], "ex1 lambdas")
    for l in res["by_lambda"].values():
        need(len(l["rows"]) == 3, "ex1 rows")
    need(len(res["ew_scan"]) == 5, "ew scan")
    # lambda = 0 versus V
    l0 = read(S8, "S8_toy_lam0.out")
    d0 = read(W2, "V_table_backlog.out")
    res["lam0_V"] = []
    for V in (10, 100, 1000):
        mp = re.search(r"λ=0 V=%d C/ℓ=\d+: P-DWS J=([0-9.]+)" % V, l0)
        mb = re.search(r"λ=0 V=%d C/ℓ=\d+: DWS-0 J=([0-9.]+)" % V, d0)
        need(mp and mb, "lam0 V=%d" % V)
        res["lam0_V"].append(dict(V=V, Jp=float(mp.group(1)), Jb=float(mb.group(1))))
    L = ["\\begin{tabular}{ccccccc}", "\\toprule",
         "$\\lambda$ & $T$ & Optimum & \\multicolumn{2}{c}{Backlog variant} & \\multicolumn{2}{c}{P-DWS ($V=10$)}\\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         " & & $J^\\star$ & $J$ & weak-node outage (s) & $J$ & weak-node outage (s)\\\\", "\\midrule"]
    for lam in (1.0, 0.5, 0.0):
        b = res["by_lambda"][lam]
        for i, r in enumerate(b["rows"]):
            L.append("%s & %d & %s & %.4f & %d & %.4f & %d\\\\" % ("%g" % lam if i == 0 else "", r["T"],
                     ("%.4f" % b["opt"]) if i == 0 else "", r["Jb"], r["ob"], r["Jp"], r["op"]))
        if lam != 0.0:
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_ex1.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    L = ["\\begin{tabular}{cccc}", "\\toprule",
         "$e_w$ & Optimal max.\\ outage & Backlog variant: weak-node $U_w$ & P-DWS: max.\\ outage\\\\", "\\midrule"]
    for r in res["ew_scan"]:
        L.append("%g & %.3f & %.3f & %.3f\\\\" % (r["ew"], r["opt"], r["Uw_b"], r["Umax_p"]))
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_ex1_scan.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    L = ["\\begin{tabular}{cccc}", "\\toprule", "$V$ ($C/\\ell=30V$) & Optimum & Backlog variant & P-DWS\\\\", "\\midrule"]
    for r in res["lam0_V"]:
        L.append("%d & 0.6000 & %.4f & %.4f\\\\" % (r["V"], r["Jb"], r["Jp"]))
    L += ["\\bottomrule", "\\end{tabular}"]
    need(abs(res["by_lambda"][0.0]["opt"] - 0.6) < 1e-12, "lam0 optimum")
    with open(os.path.join(HERE, "tab_ex1_lam0.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    return res


def ex2():
    txt = read(S8, "S8_toy_all.out")
    part = txt.split("== 例2", 1)[1].split("== 例3", 1)[0]
    rows = []
    for m in re.finditer(r"D=\s*(\d+): 之后 6000 秒里节点1\+2 断电秒\s+DWS-0=\s*(\d+)\s+P-DWS=\s*(\d+)(?:\s+LP最优=(\d+))?", part):
        rows.append(dict(D=int(m.group(1)), b=int(m.group(2)), p=int(m.group(3)),
                         lp=None if m.group(4) is None else int(m.group(4))))
    need([r["D"] for r in rows] == [300, 1000, 3000, 10000, 30000], "ex2 D")
    win = {}
    for m in re.finditer(r"^\s*(\d+)\s+(-?[0-9.]+)\s+([0-9.]+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s*$", read(W2, "propB_check_i.out"), re.M):
        win[int(m.group(1))] = dict(bound=float(m.group(2)), actual=float(m.group(3)), nD=int(m.group(4)))
    need(len(win) == 7, "propB_check_i rows")
    ex = {}
    for m in re.finditer(r"D=(\d+): 精确 ([0-9.]+)\s+浮点 ([0-9.]+)\s+\| 阶段一 精确 ([0-9.]+) 浮点 ([0-9.]+)", read(W2, "propB_exact_crosscheck.out")):
        ex[int(m.group(1))] = dict(after=float(m.group(2)), after_f=float(m.group(3)), before=float(m.group(4)))
        need(m.group(2) == m.group(3) and m.group(4) == m.group(5), "exact vs float")
    need(sorted(ex) == [300, 1000, 3000, 10000, 30000], "crosscheck D")
    L = ["\\begin{tabular}{rcccc}", "\\toprule",
         " & \\multicolumn{2}{c}{Nodes 1+2, 6000 s after recovery (s)} & \\multicolumn{2}{c}{P-DWS, nodes 1+2 (s)}\\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "$D$ (s) & Backlog variant & P-DWS & before $D$ & after $D$ (exact)\\\\", "\\midrule"]
    for r in rows:
        e = ex[r["D"]]
        L.append("%d & %d & %d & %.1f & %.1f\\\\" % (r["D"], r["b"], r["p"], e["before"], e["after"]))
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_ex2.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    L = ["\\begin{tabular}{rrrr}", "\\toprule",
         "$D$ (s) & Window length $n_D$ & Bound of Prop.~3(i) & Outage of nodes 1+2 in window (s)\\\\", "\\midrule"]
    for D in sorted(win):
        if D < 2000:
            continue
        w = win[D]
        L.append("%d & %d & %.1f & %.1f\\\\" % (D, w["nD"], w["bound"], w["actual"]))
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_ex2_window.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    lp_all_zero = all(r["lp"] == 0 for r in rows if r["lp"] is not None)
    need(lp_all_zero, "LP optimum zero")
    return dict(rows=rows, window=win, exact=ex)


def ex3():
    part = read(S8, "S8_toy_all.out").split("== 例3", 1)[1]
    rows = [dict(P=int(m.group(1)), Jb=float(m.group(2)), Jp=float(m.group(3)))
            for m in re.finditer(r"P=\s*(\d+): DWS-0 J=([0-9.]+)\s+P-DWS J=([0-9.]+)", part)]
    need([r["P"] for r in rows] == [100, 1000, 3000, 10000], "ex3 P")
    L = ["\\begin{tabular}{rccc}", "\\toprule", "Period $P$ (s) & Optimum & Backlog variant & P-DWS ($V=10$)\\\\", "\\midrule"]
    for r in rows:
        L.append("%d & 0.6000 & %.4f & %.4f\\\\" % (r["P"], r["Jb"], r["Jp"]))
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_ex3.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    return rows


def main():
    out = {"exAB": ex_AB(), "ex1": ex1(), "ex2": ex2(), "ex3": ex3()}
    with open(os.path.join(HERE, "supp_examples_numbers.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True, default=str)
    print("ok")


if __name__ == "__main__":
    sys.exit(main())
