"""Shared helpers for the supplementary-material scripts. Reuses ../../figs/common.py (read-only import)."""
import os
import re
import sys

SUPP_FIGS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(SUPP_FIGS, "..", "..", "figs")))
from common import *  # noqa: F401,F403,E402
import common  # noqa: E402

HERE = SUPP_FIGS
OUT = SUPP_FIGS
common.OUT = SUPP_FIGS  # dump() writes into supp/figs

NAME2 = dict(common.NAME)
NAME2.update({
    "dws0": "backlog variant",
    "dws0_nospill": "backlog variant w/o spillover",
    "pdws(λ)": "P-DWS($\\lambda$)",
    "pdws(0.5)": "P-DWS(0.5)",
    "pdws_Vc": "P-DWS, $V\\propto C$",
    "rec_clip": "Two-sided penalty, physical storage, no bonus",
    "rec_fix": "Two-sided penalty, fixed target",
    "s1_untuned": "One-sided penalty, zero target, no bonus",
    "fluid_default": "Fluid (default parameters)",
})

FAMILIES = [
    ("FM1", "F1", "Main comparison, measured rectifier", 112),
    ("FE1", "F2", "Equivalence with the backlog variant (TOST, margin 0.005)", 8),
    ("FF1", "F3", "Same-information comparisons", 128),
    ("FF2", "F4", "Structural ablations", 24),
    ("FM1L", "F5", "Linear-rectifier reference", 104),
    ("FM2", "F6", "Threshold nodes with observation layer", 88),
    ("FM1B", "F7", "Rectifier sensitivity", 8),
    ("FM2s", "F8", "Threshold and observation scan", 52),
    ("FR21", "F9", "Position error", 12),
    ("FR22", "F10", "Spillover threshold", 28),
    ("FR23", "F11", "Array hardware errors", 20),
    ("FR24", "F12", "Scale", 64),
    ("FR26", "F13", "Slot length", 12),
    ("FR27", "F14", "Receiver gain mismatch", 8),
    ("FR28", "F15", "Time-varying Rician fading", 12),
    ("FL1", "F16", "Objective weight", 16),
    ("FL1b", "F17", "Matched $\\lambda$ in the rule", 4),
    ("FC1", "F18", "Storage scan", 18),
]

LEVEL = {
    "trueobs": "exact observation",
    "per1": "report period 1\\,s", "per10": "report period 10\\,s",
    "delay5": "report delay 5\\,s", "loss20": "report loss 20\\%",
    "erep05": "report energy 0.5\\,mJ",
    "hold": "load extrapolation w/o dead reckoning",
    "rejoin300": "restart with network rejoin",
    "rst0": "restart energy 0\\,s of load", "rst10": "restart energy 10\\,s of load",
    "thr5": "start-up threshold $0.05C$", "thr15": "start-up threshold $0.15C$", "thr33": "start-up threshold $0.33C$",
    "pos0.02": "position error $\\sigma_{\\mathrm{pos}}{=}0.02$\\,m", "pos0.05": "position error $\\sigma_{\\mathrm{pos}}{=}0.05$\\,m",
    "pos0.2": "position error $\\sigma_{\\mathrm{pos}}{=}0.2$\\,m",
    "ph5": "phase error $5^\\circ$", "ph10": "phase error $10^\\circ$", "ph20": "phase error $20^\\circ$",
    "fail5": "element failure 5\\%", "fail10": "element failure 10\\%",
    "dt0.5": "slot 0.5\\,s", "dt2": "slot 2\\,s", "dt5": "slot 5\\,s",
    "gerr1": "gain mismatch 1\\,dB", "gerr3": "gain mismatch 3\\,dB",
    "rice5.5": "Rician $K{=}5.5$\\,dB", "rice3.2": "Rician $K{=}3.2$\\,dB", "rice-4.3": "Rician $K{=}{-}4.3$\\,dB",
    "yuB": "second measured curve", "stress": "stress curve",
    "A": "measured rectifier", "lin": "linear rectifier",
}


def level_name(tok):
    if tok in LEVEL:
        return LEVEL[tok]
    m = re.fullmatch(r"es([\d.]+)_(same|st0)", tok)
    if m:
        return "sched.\\ $\\epsilon{=}%s$, %s" % (m.group(1), "scored with same $\\epsilon$" if m.group(2) == "same"
                                                   else "scored w/o threshold")
    m = re.fullmatch(r"N(\d+)K(\d+)", tok)
    if m:
        return "$(N,K){=}(%s,%s)$" % m.groups()
    m = re.fullmatch(r"N(\d+)ρ([\d.]+)", tok)
    if m:
        return "$N{=}%s$, $\\rho_{\\mathrm{net}}{=}%.1f$" % (m.group(1), float(m.group(2)))
    m = re.fullmatch(r"λ([\d.]+)", tok)
    if m:
        return "$\\lambda{=}%s$" % m.group(1)
    m = re.fullmatch(r"c(\d+)", tok)
    if m:
        return "$C/\\ell{=}%s$\\,s" % m.group(1)
    raise SystemExit("UNMAPPED level token %r" % tok)


def method_name(tok):
    if tok in NAME2:
        return NAME2[tok]
    raise SystemExit("UNMAPPED method token %r" % tok)


FORBID = re.compile(r"pdws|dws0|soc02|greedy_|sawada|xu_all|haste_|fluid_rs|FM1|FR2|FL1|FC1|FF1|FE1|FF2|FM2|M1|M2s|"
                    r"R2[1-8]|rejoin300|trueobs|yuB|xiaoA|rec_clip|rec_fix|s1_untuned|code_sha|sim_v2|"
                    r"arXiv|[一-鿿]")


def check_clean(path):
    with open(path) as f:
        s = f.read()
    bad = [(m.group(0), s[max(0, m.start() - 40):m.end() + 40]) for m in FORBID.finditer(s)]
    if bad:
        raise SystemExit("FORBIDDEN tokens in %s: %r" % (path, bad[:5]))


def write_tex(name, lines):
    p = os.path.join(OUT, name)
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    check_clean(p)
    return p


TIER_WORD = {"胜": "win", "小胜": "m.\\ win", "测不出差别": "n.d.d.", "小输": "m.\\ loss", "输": "loss", "等价": "equiv."}
TSYM = {"胜": "$\\bullet$", "小胜": "$\\circ$", "测不出差别": "--", "小输": "$\\triangle$", "输": "$\\blacktriangle$",
        "等价": "$\\approx$"}


def sgn(x, nd=4):
    s = ("%+." + str(nd) + "f") % x
    if float(s) == 0:
        s = ("%." + str(nd) + "f") % 0.0
    return s.replace("-", "$-$")
