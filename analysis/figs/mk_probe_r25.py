"""Post-unblinding single-factor probe (development seeds 94000-94019, descriptive only) of why the short
small instances favour the backlog variant in maximum outage: vary only the horizon T (N4K8) or only the
number of nodes K (T600). Reads results/probe_horizon/out.jsonl (run on a copy of the frozen code whose .py files
are byte-identical; four extra expected-shutdown archives; code_sha e5c4236f8f7d)."""
import numpy as np
from common import *
rows = load_jsonl(os.path.join(ROOT, "results", "probe_horizon", "out.jsonl"))
g = {}
for r in rows:
    g.setdefault((r["K"], r["T"], r["T_score"], float(r["rho_net"])), []).append(r)
num = {}
for k in sorted(g):
    rs = g[k]
    dmax = [max(r["U"]["pdws"]) - max(r["U"]["dws0"]) for r in rs]
    dmean = [np.mean(r["U"]["pdws"]) - np.mean(r["U"]["dws0"]) for r in rs]
    dJ = [r["J"]["pdws"] - r["J"]["dws0"] for r in rs]
    num["K%d_T%d_Ts%d_rho%g" % k] = dict(n=len(rs), dJ_pp=100 * float(np.mean(dJ)), dUmax_pp=100 * float(np.mean(dmax)),
        n_pdws_lower_Umax=int(sum(x < -1e-12 for x in dmax)), dUmean_pp=100 * float(np.mean(dmean)),
        code_sha=sorted(set(r["code_sha"] for r in rs)))
dump("probe_r25_numbers.json", num)
for k, v in num.items():
    print(k, v)
