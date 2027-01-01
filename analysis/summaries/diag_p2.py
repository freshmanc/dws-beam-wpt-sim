"""命题 2 诊断量逐 (spec, 方法) 汇总(只读诊断字段,不读 J)。"""
import json, os, sys
from collections import defaultdict
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "main")
agg = defaultdict(lambda: dict(runs=0, viol=0, vp=0, vp_runs=0, npos=0, dth=0.0, kap=set(), em_min=9e9, em_max=0, thmin=9e9, zr=0.0, zkr=0.0, thover=-9e9, thmax_nonneg_false=0, th_in_range_false=0, dth_over_kappa_runs=0, labels=set()))
for fn in sorted(os.listdir(OUT)):
    if not fn.endswith(".jsonl"): continue
    for l in open(os.path.join(OUT, fn)):
        d = json.loads(l)
        for m, z in d.get("diag", {}).items():
            if not z: continue
            a = agg[(fn[:-6], m)]
            a["runs"] += 1; a["viol"] += z["viol"]; a["vp"] += z["viol_phys"]; a["vp_runs"] += int(z["viol_phys"] > 0)
            a["npos"] += z["npos"]; a["dth"] = max(a["dth"], z["dth_max"])
            V = z.get("V"); 
            kap = None
            # κ:pdws_Vc 用 kappa0=5 → κ=5/V;其余 κ=0.5
            kap = 5.0 / V if m == "pdws_Vc" else 0.5
            a["kap"].add(round(kap, 4))
            if z["dth_max"] > kap + 1e-9: a["dth_over_kappa_runs"] += 1
            a["em_min"] = min(a["em_min"], z["emax_over_L"]); a["em_max"] = max(a["em_max"], z["emax_over_L"])
            a["zr"] = max(a["zr"], z["maxZ"] / z["boundZ"]); a["zkr"] = max(a["zkr"], z["maxZk"] / z["boundZk"])
            a["thover"] = max(a["thover"], z["th_over"])
            a["thmax_nonneg_false"] += int(not z["thmax_nonneg"]); a["th_in_range_false"] += int(not z["th_in_range"])
            a["labels"].add(d["label"])
res = {}
print("spec|方法 runs viol viol_phys 有viol_phys的运行 viol_phys/npos dth_max κ dth>κ运行 ē/L范围 maxZ/bound maxZk/bound th_over θmax<0 θ越界")
for (s, m), a in sorted(agg.items()):
    a["kap"] = sorted(a["kap"]); a["labels"] = sorted(a["labels"])
    res[f"{s}|{m}"] = a
    print(f"{s}|{m} {a['runs']} {a['viol']} {a['vp']} {a['vp_runs']} {a['vp']/max(a['npos'],1):.2e} {a['dth']:.4f} {a['kap']} {a['dth_over_kappa_runs']} [{a['em_min']:.2f},{a['em_max']:.2f}] {a['zr']:.4f} {a['zkr']:.4f} {a['thover']:.2e} {a['thmax_nonneg_false']} {a['th_in_range_false']}")
json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
