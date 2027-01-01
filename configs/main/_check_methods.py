import sys, json, glob, inspect, os
sys.path.insert(0, os.environ.get("SIM_V2_DIR", "sim_v2"))
import run as R
from config import make_cfg
tab = R.method_table()
bad = 0
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.json"))):
    d = json.load(open(f))
    jobs = R.expand(d)
    aliases = set(); n = 0
    for (key, lab, cf, ms) in jobs:
        n += 1
        for m in ms:
            alias, name, extra = (m, m, {}) if isinstance(m, str) else (m[0], m[1], m[2] if len(m) > 2 else {})
            if name not in tab:
                print("未知方法", f, name); bad += 1; continue
            kind, fn, kw = tab[name]
            sig = inspect.signature(fn).parameters
            for k in list(kw) + list(extra):
                if k not in sig:
                    print("未知参数", f, name, k); bad += 1
            aliases.add(alias)
    labs = sorted({j[1] for j in jobs})
    print(os.path.basename(f), "任务", n, "实例(不分方法)", len({(j[0], j[1]) for j in jobs}), "标签", labs[:14], "方法", sorted(aliases))
print("bad", bad)
