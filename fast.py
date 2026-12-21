import time
import numpy as np
import methods
import predictors as M
import sim
from sim import DT, RHO_SW, Instance, arc_to_xy, rx_power, effective_row


def greedy_pred(inst: Instance, H: int = 60, legacy: bool = False, v2: bool = False) -> np.ndarray:
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    b = inst.b0.copy()
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        if inst.on[t]:
            h = min(H, T - t)
            if getattr(inst, "stop_mode", "legacy") != "legacy":
                assert v2, "v3 实例只支持 v2 预测器"
                av, pres = M._v3_events_mean(inst, t, h)
                Pf = rx_power(inst.tx, arc_to_xy(M._predict_arcs_accum_pres(inst, t, h, pres))) * av[:, None, :]
            else:
                Pf = rx_power(inst.tx, arc_to_xy(M._predict_arcs(inst, t, h, fix_arrival=v2)))
                if v2 and inst.zone is not None:
                    Pf = Pf * M._zone_avail_mean(inst, t, h)[:, None, :]
            fut = Pf.max(axis=0).mean(axis=1)
            w = 1.0 / (b / inst.load / DT + 1.0)
            room = inst.cap - b + inst.load * DT
            frac = np.where((prev[:, None] == np.arange(K)[None, :]) | (prev[:, None] == -2), 1.0, 1.0 - RHO_SW)
            Pnow = inst.P[:, :, t]
            e = Pnow * DT * frac
            gain = w[None, :] * Pnow / np.maximum(fut[None, :], 1e-15)
            free = np.ones(N, dtype=bool)
            while free.any():
                val = gain * np.minimum(e, np.maximum(room - e_in, 0.0)[None, :])
                val[~free] = -1.0
                n, k = np.unravel_index(np.argmax(val), val.shape)
                if val[n, k] <= 0:
                    break
                sched[t, n] = k
                e_in[k] += e[n, k]
                free[n] = False
            if getattr(inst, "spill", False):
                e_in = sim.energy_in(inst, t, effective_row(inst, sched[t], t), prev)
            prev = sched[t].copy()
        elif not legacy:
            prev[prev != -2] = -1
        b = np.clip(b + e_in - inst.load * DT, 0.0, inst.cap)
    return sched
