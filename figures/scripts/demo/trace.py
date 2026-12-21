import os, sys, json
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
import run_v4_main as R, sim, methods, baselines2 as B
HERE = os.path.dirname(os.path.abspath(__file__))
inst, _ = R.make(9, 20, 1, 80000, 1.1)
ev = next(e for e in inst.person_events if e["t_arrive"] >= 600 and e["t_out"] <= 3600 - 240)
t0, t1 = ev["t_in"] - 60, ev["t_out"] + 240
out = {}
for name, fn in (("dws", lambda: B.lyapunov(inst, 0.0)), ("greedy", lambda: methods.greedy(inst))):
    sched = fn(); sched = sched[0] if isinstance(sched, tuple) else sched
    Jref = sim.simulate(inst, sched, T_score=R.T_SCORE)["J"]
    b = inst.b0.copy(); prev = np.full(inst.N, -2, dtype=int); unmet = np.zeros(inst.K)
    B_, ROW, SHORT, EIN = [], [], [], []
    for t in range(R.T_SCORE):
        e_in = np.zeros(inst.K); row = np.full(inst.N, -1)
        if inst.on[t]:
            row = sim.effective_row(inst, sched[t], t); e_in = sim.energy_in(inst, t, row, prev); prev = row.copy()
        else:
            prev[prev != -2] = -1
        nb = b + e_in - inst.load * sim.DT; short = np.maximum(0.0, -nb); unmet += short
        b = np.clip(nb, 0.0, inst.cap)
        B_.append(b / inst.cap); ROW.append(row); SHORT.append(short / (inst.load * sim.DT)); EIN.append(e_in)
    U = unmet / (inst.load * sim.DT * R.T_SCORE); J = 0.5 * U.mean() + 0.5 * U.max()
    assert abs(J - Jref) < 1e-12, (name, J, Jref)
    out[name] = dict(soc=np.array(B_), row=np.array(ROW), short=np.array(SHORT), ein=np.array(EIN), J=J)
np.savez(os.path.join(HERE, "trace.npz"), **{f"{m}_{k}": v for m, d in out.items() for k, v in d.items() if k != "J"},
         pos=inst.pos[:, :R.T_SCORE], avail=inst.avail[:, :R.T_SCORE], on=inst.on[:R.T_SCORE], tx=inst.tx,
         person=(inst.person_pos[:R.T_SCORE] if inst.person_pos is not None else np.zeros(0)))
json.dump(dict(event=ev, t0=int(t0), t1=int(t1), J={m: d["J"] for m, d in out.items()}, K=int(inst.K), N=int(inst.N)),
          open(os.path.join(HERE, "trace_meta.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
print("event", ev, "window", t0, t1, {m: round(d["J"], 4) for m, d in out.items()})
