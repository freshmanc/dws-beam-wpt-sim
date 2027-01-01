import sim
import numpy as np
from sim import Instance, DT, RHO_SW, rx_power, arc_to_xy
import predictors as M


def _predicted_power(inst, t, H):
    h = min(H, inst.T - t)
    P = rx_power(inst.tx, arc_to_xy(M._predict_arcs(inst, t, h, fix_arrival=True)))
    if getattr(inst, "stop_mode", "legacy") != "legacy":
        P = P * M._v3_events_mean(inst, t, h)[0][:, None, :]
    elif inst.zone is not None:
        P = P * M._zone_avail_mean(inst, t, h)[:, None, :]
    P = P.copy()
    P[:, :, 0] = inst.P[:, :, t]
    return P


def _tabular_greedy_window(P, E, w, prev, rho_aware):
    N, K, h = P.shape
    Einv = np.where(E > 0, 1.0 / np.maximum(E, 1e-12), 0.0)
    acc = np.zeros(K)
    plan = -np.ones((h, N), dtype=int)
    for n in range(N):
        last = prev[n]
        for i in range(h):
            e = P[n, :, i] * DT
            if rho_aware:
                e = e * np.where((last == np.arange(K)) | (last == -2), 1.0, 1.0 - RHO_SW)
            u0 = np.minimum(acc * Einv, 1.0); u1 = np.minimum((acc + e) * Einv, 1.0)
            gain = w * (u1 - u0); gain[e <= 0] = -1.0
            k = int(np.argmax(gain))
            if gain[k] <= 0:
                plan[i, n] = -1; last = -1 if last != -2 else -2
            else:
                plan[i, n] = k; acc[k] += e[k]; last = k
    return plan


def haste_rolling(inst: Instance, H: int = 60, rho_aware: bool = False, weight: str = "unit", task: str = "consume") -> np.ndarray:
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    b = inst.b0.copy()
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        if inst.on[t]:
            P = _predicted_power(inst, t, H)
            if task == "fill":
                E = inst.cap - b + inst.load * P.shape[2] * DT
            else:
                E = inst.load * P.shape[2] * DT
            w = np.ones(K) if weight == "unit" else E.copy()
            plan = _tabular_greedy_window(P, E, w, prev, rho_aware)
            row = plan[0]
            for n in range(N):
                k = row[n]
                if k < 0 or inst.P[n, k, t] <= 0:
                    sched[t, n] = -1; continue
                sched[t, n] = k
                frac = 1.0 if (prev[n] == k or prev[n] == -2) else 1.0 - RHO_SW
                e_in[k] += inst.P[n, k, t] * DT * frac
            if getattr(inst, "spill", False):
                e_in = sim.energy_in(inst, t, sim.effective_row(inst, sched[t], t), prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        b = np.clip(b + e_in - inst.load * DT, 0.0, inst.cap)
    return sched


def xu_tusa(inst: Instance, V: float = 10.0, zeta: float = 0.6, delta: float = 0.3, request: str = "thr") -> np.ndarray:
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    b = inst.b0.copy(); prev = np.full(N, -2, dtype=int); Z = 0.0
    lam = np.full(K, 1.0 / (inst.load.mean() * DT))
    for t in range(T):
        e_in = np.zeros(K)
        if inst.on[t]:
            soc = b / inst.cap
            R = (soc < delta) if request == "thr" else np.ones(K, dtype=bool)
            nR = int(R.sum())
            if nR > 0:
                room = inst.cap - b + inst.load * DT
                E = inst.P[:, :, t] * DT
                E[:, ~R] = 0.0
                free = np.ones(N, dtype=bool); served = np.zeros(K, dtype=bool)
                while free.any():
                    gain_e = np.minimum(E, np.maximum(room - e_in, 0.0)[None, :]) * (V * lam)[None, :]
                    gain_z = (Z / nR) * (~served)[None, :] * (E > 0)
                    val = gain_e + gain_z
                    val[~free] = -np.inf; val[:, ~R] = -np.inf
                    n, k = np.unravel_index(np.argmax(val), val.shape)
                    if not np.isfinite(val[n, k]) or val[n, k] <= 0:
                        break
                    sched[t, n] = k; served[k] = True; free[n] = False
                    e_in[k] += E[n, k] * (1.0 if (prev[n] == k or prev[n] == -2) else 1.0 - RHO_SW)
                psi = int(served.sum())
                Z = max(Z + (nR - psi) / nR - (1.0 - zeta), 0.0)
            if getattr(inst, "spill", False):
                e_in = sim.energy_in(inst, t, sim.effective_row(inst, sched[t], t), prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        b = np.clip(b + e_in - inst.load * DT, 0.0, inst.cap)
    return sched
