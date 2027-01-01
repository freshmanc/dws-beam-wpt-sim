"""A posteriori B/V recorded in the raw outputs of the main comparison (measured rectifier, label A),
for the remark at the end of Supplement Section S3.12. Run: python3 mk_supp_bconst.py"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "main", "M1_fast.jsonl"))
rows = [json.loads(l) for l in open(RAW) if l.strip()]
out = {}
for N in (9, 16):
    v = [r["diag"]["pdws"]["B"] / r["diag"]["pdws"]["V"] for r in rows if r["N"] == N and r["label"] == "A"]
    assert len(v) == 160
    out[N] = dict(n=len(v), mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)))
json.dump(out, open(os.path.join(HERE, "supp_bconst_numbers.json"), "w"), indent=1, sort_keys=True)
txt = ("The raw outputs also record, for every run, an a posteriori value of $B/V$ that uses the lowest target reached on that "
       "trajectory instead of $\\vtl_k$ and only the per-slot form of $B_G$. On the 320 main-comparison runs of P-DWS with the measured "
       "rectifier it averages %.0f ($N=9$; range %.0f--%.0f) and %.0f ($N=16$; range %.0f--%.0f). It is computed differently and on "
       "different instances, so it should not be compared with the a priori values above; it is also far above the observed $J$.\n"
       % (out[9]["mean"], out[9]["min"], out[9]["max"], out[16]["mean"], out[16]["min"], out[16]["max"]))
open(os.path.join(HERE, "txt_bconst.tex"), "w").write(txt)
print(txt)
