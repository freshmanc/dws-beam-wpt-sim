"""Shared helpers for the figure/table scripts of the W3 manuscript.

All numbers are read from the frozen formal outputs (raw jsonl) or from the frozen
summary files produced by the preregistered summary script (test tiers, R, intervals).
No statistical test is recomputed here: test tiers come from test_summary.json as is.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))          # repository root
RAW = os.path.join(ROOT, "results", "main")
UNB = os.path.join(ROOT, "results", "main_summary")
REV = os.path.join(ROOT, "results", "small_instances_rerun")
S8 = os.path.join(ROOT, "analysis", "constructed_examples")
OUT = HERE

CELLS = [(9, 0.9), (9, 1.0), (9, 1.1), (9, 1.2), (16, 0.9), (16, 1.0), (16, 1.1), (16, 1.2)]
SEEDS40 = list(range(81000, 81040))
SEEDS20 = list(range(81000, 81020))


def cell_key(N, rho):
    r = ("%g" % rho)
    return "N%dρ%s" % (N, r)


NAME = {
    "pdws": "P-DWS",
    "dws0": "Backlog variant",
    "dws0_nospill": "Backlog variant w/o spillover",
    "greedy": "Greedy",
    "greedy_pred": "Greedy-P",
    "soc0": "SoC-0",
    "soc02": "SoC-0.2",
    "xu_all": "TUSA",
    "sawada_rr": "Group-RR",
    "sawada_mm": "Group-MM",
    "sawada_mmw": "Group-MMW",
    "fluid": "Fluid",
    "fluid_rs": "Fluid-RS",
    "haste_h1": "HASTE ($H{=}1$\\,s)",
    "haste_fn1": "HASTE ($H{=}60$\\,s)",
    "greedy_s": "Greedy+S",
    "soc02_s": "SoC-0.2+S",
    "xu_all_s": "TUSA+S",
    "fluid_rs_s": "Fluid-RS+S",
    "pdws_nospill": "P-DWS w/o spillover",
    "pdws_nomem": "P-DWS w/o outage memory",
    "pdws_sq": "P-DWS, uniform weights",
    "pdws_eLin": "P-DWS, linear energy bound",
    "pdws_Vc": "P-DWS, $V\\propto C$",
}

BASE12 = ["greedy", "greedy_pred", "soc0", "soc02", "xu_all", "haste_h1", "haste_fn1",
          "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs"]

TIER_EN = {"胜": "win", "小胜": "marginal win", "测不出差别": "no detectable difference",
           "小输": "marginal loss", "输": "loss", "等价": "equivalent"}
TIER_SYM = {"胜": "$\\bullet$", "小胜": "$\\circ$", "测不出差别": "--",
            "小输": "$\\triangle$", "输": "$\\blacktriangle$"}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def raw(name):
    return load_jsonl(os.path.join(RAW, name + ".jsonl"))


def tests(family="FM1"):
    """Tests of one family keyed by id (ids repeat across families, e.g. FM1 and FM1L)."""
    with open(os.path.join(UNB, "test_summary.json")) as f:
        allt = json.load(f)
    out = {}
    for t in allt:
        if t["family"] == family:
            assert t["id"] not in out
            out[t["id"]] = t
    return out


def all_tests():
    with open(os.path.join(UNB, "test_summary.json")) as f:
        return json.load(f)


def desc():
    with open(os.path.join(UNB, "descriptive_summary.json")) as f:
        return json.load(f)


def by_cell(rows, label=None):
    """Return {(N, rho): {seed: row}} filtered by label."""
    out = defaultdict(dict)
    for r in rows:
        if label is not None and r["label"] != label:
            continue
        out[(r["N"], float(r["rho_net"]))][r["seed"]] = r
    return out


def check_close(a, b, what, tol=1e-12):
    if a is None or b is None or abs(a - b) > tol * max(1.0, abs(b)):
        raise SystemExit("MISMATCH %s: %r vs %r" % (what, a, b))


def r_from_R(R):
    return R / (1.0 + R)


def rel_reduction(JP, JC):
    """r = 1 - sum J_P / sum J_c over paired seeds."""
    return 1.0 - float(np.sum(JP)) / float(np.sum(JC))


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)


def fmt(x, nd=4):
    return ("%%.%df" % nd) % x
