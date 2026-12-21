import numpy as np
import sim
from sim import DT, RHO_SW


def lyapunov_var(inst, V=0.0, forget=False):
    assert bool(getattr(inst, "spill", False))
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    b = inst.b0.copy()
    Q = inst.cap - inst.b0
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        if inst.on[t]:
            room = inst.cap - b + inst.load * DT
            frac = np.where((prev[:, None] == np.arange(K)[None, :]) | (prev[:, None] == -2), 1.0, 1.0 - RHO_SW)
            L = inst.load * DT
            Qw = Q / L + V
            e3 = sim.spill_at(inst, t) * DT * frac[:, :, None]
            free = np.ones(N, dtype=bool)
            while free.any():
                val = (np.minimum(e3, np.maximum(room - e_in, 0.0)[None, None, :]) * Qw[None, None, :]).sum(axis=2)
                val[~free] = -1.0
                n, k = np.unravel_index(np.argmax(val), val.shape)
                if val[n, k] <= 0:
                    break
                sched[t, n] = k
                e_in += e3[n, k]
                free[n] = False
            e_in = sim.energy_in(inst, t, sim.effective_row(inst, sched[t], t), prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        e_hat = np.minimum(e_in, inst.cap - b + inst.load * DT)
        Q = np.maximum(Q + inst.load * DT - e_hat, 0.0)
        b = np.clip(b + e_in - inst.load * DT, 0.0, inst.cap)
        if forget:
            Q = inst.cap - b
    return sched
