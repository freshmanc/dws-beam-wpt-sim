import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
import run_v4_main as R
inst, _ = R.make(9, 20, 1, 80000, 1.1)
num = json.load(open(os.path.join(HERE, "fig_numbers.json")))
snaps = num["snaps"]
out = dict(snaps=snaps, persons={}, zones=[])
for t in snaps:
    out["persons"][str(t)] = [[float(v) for v in e["xy"][t - e["a"]]] for e in inst.person_events if e["a"] <= t < e["a"] + len(e["xy"])]
for zn in inst.comp["zones"]:
    out["zones"].append(dict(zone=int(zn["zone"]), n_off=int(zn["n_off"]), off_1based=[int(i) + 1 for i in zn["off"]]))
out["zone_w"] = float(inst.comp["zone_w"])
out["events_in_episode"] = [dict(t_in=float(e["t_in"]), t_out=float(e["t_out"]), stay_xy=[float(v) for v in e["xy"][len(e["xy"]) // 2]])
                            for e in inst.person_events if e["t_out"] > 540 and e["t_in"] < 760]
json.dump(out, open(os.path.join(HERE, "persons_snap.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
