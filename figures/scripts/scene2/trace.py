import os, sys, json
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
import run_v4_main as R, sim, baselines2 as B
HERE = os.path.dirname(os.path.abspath(__file__))
inst, _ = R.make(16, 40, 2, 80000, 1.0)
assert inst.N == 16 and inst.K == 40 and abs(sim.FIELD - 20.0) < 1e-9
sched = B.lyapunov(inst, 0.0); sched = sched[0] if isinstance(sched, tuple) else sched
Jref = sim.simulate(inst, sched, T_score=R.T_SCORE)["J"]
TS = R.T_SCORE
b = inst.b0.copy(); prev = np.full(inst.N, -2, dtype=int); unmet = np.zeros(inst.K)
SOC, ROW, FRAC = [], [], []
for t in range(TS):
    e_in = np.zeros(inst.K); row = np.full(inst.N, -1); frac = np.ones(inst.N)
    SOC.append(b / inst.cap)
    if inst.on[t]:
        row = sim.effective_row(inst, sched[t], t)
        for n in range(inst.N):
            if row[n] >= 0 and not (prev[n] == row[n] or prev[n] == -2): frac[n] = 1.0 - sim.RHO_SW
        e_in = sim.energy_in(inst, t, row, prev); prev = row.copy()
    else:
        prev[prev != -2] = -1
    nb = b + e_in - inst.load * sim.DT; unmet += np.maximum(0.0, -nb); b = np.clip(nb, 0.0, inst.cap)
    ROW.append(row); FRAC.append(frac)
U = unmet / (inst.load * sim.DT * TS); J = 0.5 * U.mean() + 0.5 * U.max()
assert abs(J - Jref) < 1e-12, (J, Jref)
SOC, ROW, FRAC = np.array(SOC), np.array(ROW), np.array(FRAC)
avail = inst.avail[:, :TS] & inst.on[None, :TS]

THR = 0.05e-3
tstar = None
for t in range(300, TS):
    if not inst.present[t]: continue
    na = int(avail[:, t].sum())
    if not (3 <= na <= 6): continue
    Ps = sim.spill_at(inst, t)
    best = None
    for n in range(inst.N):
        k = ROW[t, n]
        if k < 0: continue
        sp = Ps[n, k].copy(); sp[k] = 0.0
        if (sp > THR).any():
            tstar = t
            tot = sp.sum()
            if best is None or tot > best[0] + 0.0: best = (tot, n, k) if best is None or tot > best[0] else best
    if tstar is not None: break
assert tstar is not None
Ps = sim.spill_at(inst, tstar)
cand = []
for n in range(inst.N):
    k = ROW[tstar, n]
    if k < 0: continue
    sp = Ps[n, k].copy(); sp[k] = 0.0
    cand.append((float(sp.sum()), n, int(k)))
cand.sort(key=lambda x: (-x[0], x[1]))
_, nstar, kstar = cand[0]
evs = [e for e in inst.person_events if e["a"] <= tstar < e["a"] + len(e["xy"])]
sel = dict(tstar=int(tstar), nstar=int(nstar), kstar=int(kstar), J=float(J), Jref=float(Jref),
           n_avail=int(avail[:, tstar].sum()), n_active=int((ROW[tstar] >= 0).sum()),
           cand=[dict(spill_sum_mW=c[0] * 1e3, n=c[1], k=c[2]) for c in cand],
           events=[{k: v for k, v in e.items() if k != "xy"} for e in evs])
np.savez(os.path.join(HERE, "trace.npz"), soc=SOC, row=ROW, frac=FRAC, avail=avail, present=inst.present[:TS],
         pos=inst.pos[:, :TS], arc=inst.arc[:, :TS], tx=inst.tx, person=inst.person_pos[:TS], cap=inst.cap, load=inst.load)
json.dump(sel, open(os.path.join(HERE, "select.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
print(json.dumps(sel, indent=1, default=float))
