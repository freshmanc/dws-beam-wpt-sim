"""Tables of the two post-unblinding exploratory probes (Supplement Section S10). Descriptive only.

(1) Heavy-overload probe (development seeds 93100-93109): the raw output is not included; the
    verified per-cell summary file results/probe_overload/overload_probe_summary.txt (160 rows, output SHA-1 printed in
    that file) is parsed as is.
(2) Horizon probe (development seeds 94000-94019): recomputed from results/probe_horizon/out.jsonl and checked
    against analysis/figs/probe_r25_numbers.json; the 40 instances that also ran on the frozen code
    (out_run1_frozen.jsonl) are checked to have identical J and schedule hashes.
(3) Reference rows of the small-instance experiment (test seeds, run under the revised preregistration)
    recomputed from results/small_instances_rerun/R25_methods.jsonl and checked against analysis/figs/text_numbers.json.
Run: python3 mk_supp_probes.py
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.abspath(os.path.join(PAPER, ".."))


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def close(a, b, what, tol=1e-9):
    if abs(a - b) > tol * max(1.0, abs(b)):
        raise SystemExit("MISMATCH %s: %r vs %r" % (what, a, b))


def stats(rows):
    dJ = [r["J"]["pdws"] - r["J"]["dws0"] for r in rows]
    dmax = [max(r["U"]["pdws"]) - max(r["U"]["dws0"]) for r in rows]
    dmean = [float(np.mean(r["U"]["pdws"]) - np.mean(r["U"]["dws0"])) for r in rows]
    return dict(n=len(rows), Jp=float(np.mean([r["J"]["pdws"] for r in rows])),
                Jb=float(np.mean([r["J"]["dws0"] for r in rows])),
                dJ_pp=100 * float(np.mean(dJ)), nJ=int(sum(x < -1e-12 for x in dJ)),
                dUmax_pp=100 * float(np.mean(dmax)), nmax=int(sum(x < -1e-12 for x in dmax)),
                dUmean_pp=100 * float(np.mean(dmean)), nmean=int(sum(x < -1e-12 for x in dmean)))


def horizon():
    rows = jl(os.path.join(ROOT, "results", "probe_horizon", "out.jsonl"))
    assert len(rows) == 200 and all(not r["err"] for r in rows)
    assert {r["code_sha"] for r in rows} == {"e5c4236f8f7d"}
    assert {r["N"] for r in rows} == {4} and {r["seed"] for r in rows} == set(range(94000, 94020))
    frozen = [r for r in jl(os.path.join(ROOT, "results", "probe_horizon", "out_run1_frozen.jsonl")) if not r.get("err")]
    assert len(frozen) == 40 and {r["code_sha"] for r in frozen} == {"a2a4f352f7ba"}
    idx = {(r["label"], r["seed"]): r for r in rows}
    for f in frozen:
        c = idx[(f["label"], f["seed"])]
        assert c["J"] == f["J"] and c["sha"] == f["sha"], "frozen/copy mismatch"
    g = {}
    for r in rows:
        g.setdefault((r["K"], r["T"], r["T_score"], float(r["rho_net"])), []).append(r)
    ref = json.load(open(os.path.join(PAPER, "figs", "probe_r25_numbers.json")))
    out = {}
    for k in sorted(g):
        s = stats(g[k])
        key = "K%d_T%d_Ts%d_rho%g" % k
        close(s["dUmax_pp"], ref[key]["dUmax_pp"], key)
        close(s["dUmean_pp"], ref[key]["dUmean_pp"], key)
        close(s["dJ_pp"], ref[key]["dJ_pp"], key)
        assert s["nmax"] == ref[key]["n_pdws_lower_Umax"]
        out[key] = s
    return out, len(frozen)


def small_instances():
    rows = jl(os.path.join(ROOT, "results", "small_instances_rerun", "R25_methods.jsonl"))
    assert len(rows) == 20
    ref = json.load(open(os.path.join(PAPER, "figs", "text_numbers.json")))["R25_decomp"]
    out = {}
    for rho in (1.6, 2.0):
        s = stats([r for r in rows if abs(float(r["rho_net"]) - rho) < 1e-9])
        close(s["dUmax_pp"] / 100, ref[str(rho)]["dUmax_pdws_minus_backlog"], "R25 Umax %g" % rho)
        close(s["dUmean_pp"] / 100, ref[str(rho)]["dUmean_pdws_minus_backlog"], "R25 Umean %g" % rho)
        out[rho] = s
    return out


def overload():
    txt = open(os.path.join(ROOT, "results", "probe_overload", "overload_probe_summary.txt"), encoding="utf-8").read()
    pat = re.compile(r"\('lin_lam(05|1)', (\d+), (\d+), ([0-9.]+)\) (\d+) \| ([0-9.]+) ([0-9.]+) ([+-][0-9.]+) (\d+)/(\d+) \| "
                     r"([0-9.]+) ([0-9.]+) ([+-][0-9.]+) (\d+)")
    cells = []
    for m in pat.finditer(txt):
        cells.append(dict(lam=0.5 if m.group(1) == "05" else 1.0, N=int(m.group(2)), K=int(m.group(3)),
                          rho=float(m.group(4)), n=int(m.group(5)), Jp=m.group(6), Jb=m.group(7), dJ=m.group(8),
                          nJ=int(m.group(9)), Up=m.group(11), Ub=m.group(12), dU=m.group(13), nU=int(m.group(14))))
    assert len(cells) == 16 and "160" in txt.split()[-1:]
    sha = re.search(r"([0-9a-f]{40})\s+out\.jsonl", txt).group(1)
    hi = [c for c in cells if c["rho"] >= 1.6]
    assert sum(c["nU"] for c in hi) == 120 and sum(c["n"] for c in hi) == 120
    return cells, sha


def fmt_s(x):
    return ("%+.2f" % x).replace("-", "$-$")


def main():
    hz, nfro = horizon()
    sm = small_instances()
    ov, sha = overload()
    L = ["\\begin{tabular}{rrrccccccc}", "\\toprule",
         "$K$ & $T$ & $T_{\\mathrm s}$ & $\\rhonet$ & $J$: P-DWS & $J$: backlog & $\\Delta J$ (pp) & "
         "$\\Delta U_{\\max}$ (pp) [lower] & $\\Delta U_{\\mathrm{mean}}$ (pp) [lower]\\\\", "\\midrule"]
    order = sorted(hz, key=lambda k: (int(k.split("_")[0][1:]), int(k.split("_")[1][1:]), int(k.split("_")[2][2:]), k))
    for key in order:
        s = hz[key]
        K, T, Ts, rho = re.match(r"K(\d+)_T(\d+)_Ts(\d+)_rho([0-9.]+)", key).groups()
        L.append("%s & %s & %s & %.1f & %.4f & %.4f & %s & %s [%d/20] & %s [%d/20]\\\\" % (
            K, T, Ts, float(rho), s["Jp"], s["Jb"], fmt_s(s["dJ_pp"]), fmt_s(s["dUmax_pp"]), s["nmax"],
            fmt_s(s["dUmean_pp"]), s["nmean"]))
    L.append("\\midrule")
    L.append("\\multicolumn{9}{l}{\\emph{Reference: small-instance experiment ($N=4$, $K=8$, test seeds 81000--81009)}}\\\\")
    for rho, s in sm.items():
        L.append("8 & 600 & 600 & %.1f & %.4f & %.4f & %s & %s [%d/10] & %s [%d/10]\\\\" % (
            rho, s["Jp"], s["Jb"], fmt_s(s["dJ_pp"]), fmt_s(s["dUmax_pp"]), s["nmax"], fmt_s(s["dUmean_pp"]), s["nmean"]))
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_probe_horizon.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    L = ["\\begin{tabular}{cccccccc}", "\\toprule",
         "$\\lambda$ & $(N,K)$ & $\\rhonet$ & $J$: P-DWS & $J$: backlog & $\\Delta J$ [P-DWS lower] & "
         "$U_{\\max}$: P-DWS / backlog & $\\Delta U_{\\max}$ [P-DWS lower]\\\\", "\\midrule"]
    for lam in (1.0, 0.5):
        for c in sorted([c for c in ov if c["lam"] == lam], key=lambda c: (-c["N"], c["rho"])):
            L.append("%g & (%d,%d) & %.1f & %s & %s & %s [%d/%d] & %s / %s & %s [%d/%d]\\\\" % (
                lam, c["N"], c["K"], c["rho"], c["Jp"], c["Jb"], c["dJ"].replace("+", "$+$"), c["nJ"], c["n"],
                c["Up"], c["Ub"], c["dU"].replace("+", "$+$"), c["nU"], c["n"]))
        if lam == 1.0:
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(HERE, "tab_probe_overload.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(HERE, "supp_probes_numbers.json"), "w") as f:
        json.dump(dict(horizon=hz, frozen_overlap_identical=nfro, small_instances={str(k): v for k, v in sm.items()},
                       overload=ov, overload_output_sha1=sha), f, indent=1, sort_keys=True)
    print("ok", sha)


if __name__ == "__main__":
    main()
