import time
import numpy as np
import sim
from sim import Instance, DT, RHO_SW, rx_power, arc_to_xy
import predictors as M
import methods


def soc_rule(inst: Instance, band: float = 0.0) -> np.ndarray:
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    b = inst.b0.copy()
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        if inst.on[t]:
            soc = b / inst.cap
            room = inst.cap - b + inst.load * DT
            Pt = inst.P[:, :, t]
            for n in range(N):
                frac_n = np.where((prev[n] == np.arange(K)) | (prev[n] == -2), 1.0, 1.0 - RHO_SW)
                eff = np.minimum(Pt[n] * DT * frac_n, np.maximum(room - e_in, 0.0))
                cand = eff > 1e-12
                if not cand.any():
                    continue
                tier = cand & (soc <= soc[cand].min() + band)
                k = int(np.argmax(np.where(tier, eff, -1.0)))
                sched[t, n] = k
                e_in[k] += eff[k]
            if getattr(inst, "spill", False):
                e_in = sim.energy_in(inst, t, sim.effective_row(inst, sched[t], t), prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        b = np.clip(b + e_in - inst.load * DT, 0.0, inst.cap)
    return sched


def _slot_exact(w, E, R, prev=None):
    import scipy.sparse as sp
    from scipy.optimize import Bounds, LinearConstraint, milp
    N, K = E.shape
    pairs = np.argwhere(E > 0)
    if len(pairs) == 0:
        return -np.ones(N, dtype=int)
    ks = np.unique(pairs[:, 1]); kidx = {k: i for i, k in enumerate(ks)}
    nx, ny = len(pairs), len(ks)
    c = np.concatenate([np.zeros(nx), -w[ks]])
    rows, cols, vals = [], [], []
    for i, (n, k) in enumerate(pairs):
        rows.append(kidx[k]); cols.append(i); vals.append(-E[n, k])
    for k in ks:
        rows.append(kidx[k]); cols.append(nx + kidx[k]); vals.append(1.0)
    for i, (n, k) in enumerate(pairs):
        rows.append(ny + n); cols.append(i); vals.append(1.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(ny + N, nx + ny))
    lo = np.full(ny + N, -np.inf); hi = np.concatenate([np.zeros(ny), np.ones(N)])
    bounds = Bounds(np.zeros(nx + ny), np.concatenate([np.ones(nx), np.maximum(R[ks], 0.0)]))
    integ = np.concatenate([np.ones(nx), np.zeros(ny)])
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=bounds, options=dict(time_limit=2.0))
    if res.x is None:
        return None
    x = res.x[:nx] > 0.5
    row = -np.ones(N, dtype=int)
    for i, (n, k) in enumerate(pairs):
        if x[i]:
            row[n] = k
    e_in = np.zeros(K)
    for n in range(N):
        if row[n] >= 0:
            e_in[row[n]] += E[n, row[n]]
    for n in range(N):
        k = row[n]
        if k < 0:
            continue
        with_n = min(e_in[k], R[k]); without_n = min(e_in[k] - E[n, k], R[k])
        if w[k] * (with_n - without_n) <= 1e-12:
            row[n] = -1; e_in[k] -= E[n, k]
    return row


def lyapunov(inst: Instance, V: float = 0.0, norm=True, exact: bool = False, spill_aware: bool = True) -> np.ndarray:
    use_spill = bool(getattr(inst, "spill", False))
    assert not (use_spill and exact), "v3 溢出下未实现精确子问题"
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
            e = inst.P[:, :, t] * DT * frac
            L = inst.load * DT
            if norm == "sq":
                Qw = Q / L ** 2 + V
            elif norm:
                Qw = Q / L + V
            else:
                Qw = Q + V
            gain = np.repeat(Qw[None, :], N, axis=0)
            e3 = None
            if use_spill:
                e3 = sim.spill_at(inst, t) * DT * frac[:, :, None]
            if exact:
                row = _slot_exact(Qw, e, room - e_in, prev=prev)
                if row is not None:
                    sched[t] = row
                    for n in range(N):
                        if row[n] >= 0:
                            e_in[row[n]] += e[n, row[n]]
                    prev = sched[t].copy()
                    e_hat = np.minimum(e_in, room)
                    Q = np.maximum(Q + inst.load * DT - e_hat, 0.0)
                    b = np.clip(b + e_in - inst.load * DT, 0.0, inst.cap)
                    continue
            free = np.ones(N, dtype=bool)
            while free.any():
                if e3 is not None and spill_aware:
                    val = (np.minimum(e3, np.maximum(room - e_in, 0.0)[None, None, :]) * Qw[None, None, :]).sum(axis=2)
                else:
                    val = gain * np.minimum(e, np.maximum(room - e_in, 0.0)[None, :])
                val[~free] = -1.0
                n, k = np.unravel_index(np.argmax(val), val.shape)
                if val[n, k] <= 0:
                    break
                sched[t, n] = k
                if e3 is not None:
                    e_in += e3[n, k]
                else:
                    e_in[k] += e[n, k]
                free[n] = False
            if e3 is not None:
                e_in = sim.energy_in(inst, t, sim.effective_row(inst, sched[t], t), prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        e_hat = np.minimum(e_in, inst.cap - b + inst.load * DT)
        Q = np.maximum(Q + inst.load * DT - e_hat, 0.0)
        b = np.clip(b + e_in - inst.load * DT, 0.0, inst.cap)
    return sched


def offline_once(inst: Instance, tl: float = 600.0, gap: float = 1e-2, int_head: int = 10,
                 coarse: tuple = (10, 10), repair: bool = True) -> tuple[np.ndarray, dict]:
    T, N, K = inst.T, inst.N, inst.K
    t_start = time.time()
    P = rx_power(inst.tx, arc_to_xy(M._predict_arcs(inst, 0, T, fix_arrival=True)))
    if inst.zone is not None:
        av = M._zone_avail_mean(inst, 0, T)
        P = P * av[:, None, :]
        on = np.ones(T, dtype=bool)
    else:
        on = M._predict_on(inst, 0, T, use_inst=True)
    Pc, on_c, dts, P_sw = M._aggregate(P, on, coarse[0], coarse[1])
    sub = Instance(N, K, Pc.shape[2], inst.tx, None, Pc, inst.load, inst.cap, inst.b0.copy(), on_c, inst.rho)
    demand_full = inst.load * DT * T
    plan, info = methods.optimal(sub, time_limit=tl, relax=True, return_frac=repair, gap=gap, int_head=int_head,
                                 init_prev=np.full(N, -2, dtype=int),
                                 window=dict(demand_full=demand_full, prior=np.zeros(K), term=False,
                                             term_scale=1.0, dt=dts, P_sw=P_sw))
    lp_fallback = 0
    if not info.get("has_x"):
        lp_fallback = 1
        plan, info = methods.optimal(sub, time_limit=tl, relax=True, return_frac=repair, gap=gap, int_head=0,
                                     init_prev=np.full(N, -2, dtype=int),
                                     window=dict(demand_full=demand_full, prior=np.zeros(K), term=False,
                                                 term_scale=1.0, dt=dts, P_sw=P_sw))
    xf = info.pop("xf", None)
    if repair and xf is not None:
        plan = np.where(xf.sum(axis=2) >= 0.5, xf.argmax(axis=2), -1)
    assert info.get("has_x"), "offline_once: LP 也无解"
    steps = np.repeat(np.arange(len(dts)), np.round(dts / DT).astype(int))
    assert len(steps) == T, (len(steps), T)
    sched = plan[steps]
    return sched, dict(status=info.get("status"), has_x=info.get("has_x"), mip_gap=info.get("mip_gap"),
                       obj=info.get("obj"), wall=time.time() - t_start, n_steps=len(dts), lp_fallback=lp_fallback)
