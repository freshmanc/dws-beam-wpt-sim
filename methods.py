from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from sim import DT, LAMBDA_FAIR, RHO_SW, Instance, energy_in, effective_row


def _greedy(inst: Instance, lookahead: int = 0, stick: float = 1.0, legacy: bool = False) -> np.ndarray:
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    b = inst.b0.copy()
    prev = np.full(N, -2, dtype=int)
    best = inst.P.max(axis=0)
    if lookahead > 0:
        c = np.concatenate([np.zeros((K, 1)), np.cumsum(best, axis=1)], axis=1)
        idx_hi = np.minimum(np.arange(T) + lookahead, T)
        fut = (c[:, idx_hi] - c[:, :T]) / (idx_hi - np.arange(T))[None, :]
    for t in range(T):
        e_in = np.zeros(K)
        if inst.on[t]:
            w = 1.0 / (b / inst.load / DT + 1.0)
            room = inst.cap - b + inst.load * DT
            frac = np.where((prev[:, None] == np.arange(K)[None, :]) | (prev[:, None] == -2),
                            1.0, 1.0 - RHO_SW)
            e = inst.P[:, :, t] * DT * frac
            gain = w[None, :] * np.ones_like(e)
            if lookahead > 0:
                gain = gain * inst.P[:, :, t] / np.maximum(fut[None, :, t], 1e-15)
            if stick != 1.0:
                keep = prev[:, None] == np.arange(K)[None, :]
                gain = gain * np.where(keep, stick, 1.0)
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
                e_in = energy_in(inst, t, effective_row(inst, sched[t], t), prev)
            prev = sched[t].copy()
        elif not legacy:
            prev[prev != -2] = -1
        nb = b + e_in - inst.load * DT
        b = np.clip(nb, 0.0, inst.cap)
    return sched


def greedy(inst: Instance, legacy: bool = False) -> np.ndarray:
    return _greedy(inst, 0, legacy=legacy)


def greedy_look(inst: Instance, H: int = 60, legacy: bool = False) -> np.ndarray:
    return _greedy(inst, H, legacy=legacy)


def greedy_stick(inst: Instance, legacy: bool = False) -> np.ndarray:
    return _greedy(inst, 0, stick=1.5, legacy=legacy)


def round_robin(inst: Instance) -> np.ndarray:
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    ptr = np.zeros(N, dtype=int)
    for t in range(T):
        if not inst.on[t]:
            continue
        for n in range(N):
            reach = np.flatnonzero(inst.P[n, :, t] > 0)
            if len(reach):
                sched[t, n] = reach[ptr[n] % len(reach)]
                ptr[n] += 1
    return sched


def _f(v):
    return float(v) if v is not None else None


class _Res:
    def __init__(self, x, fun, status, message):
        self.x, self.fun, self.status, self.message = x, fun, status, message


def _two_stage(c, A, lo, hi, lb, ub, integ, trip, nx, int_head, time_limit, gap):
    t0 = time.time()
    eq = lo == hi
    ubr = (~eq) & np.isfinite(hi)
    lbr = (~eq) & np.isfinite(lo)
    A_ub = sp.vstack([A[ubr], -A[lbr]]).tocsr()
    b_ub = np.concatenate([hi[ubr], -lo[lbr]])
    r1 = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A[eq], b_eq=hi[eq], bounds=np.column_stack([lb, ub]),
                 method="highs-ipm", options=dict(time_limit=time_limit, disp=False))
    st = dict(ts_lp_secs=time.time() - t0, ts_lp_status=int(r1.status), ts_lp_fail=False, ts_stage2_fail=False)
    if r1.x is None or r1.status != 0:
        st["ts_lp_fail"] = True
        return _Res(None, None, int(r1.status), "two_stage: LP " + str(r1.message)), st
    tr = np.array([t for (_, _, t) in trip], dtype=int)
    tail = np.flatnonzero(tr >= int_head)
    lb2, ub2 = lb.copy(), ub.copy()
    xt = np.clip(r1.x[tail], 0.0, 1.0)
    lb2[tail] = ub2[tail] = xt
    t1 = time.time()
    r2 = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb2, ub2),
              options=dict(time_limit=max(time_limit - (t1 - t0), 0.5), mip_rel_gap=max(gap, 1e-3), disp=False))
    st.update(ts_mip_secs=time.time() - t1, ts_mip_status=int(r2.status), ts_lp_obj=float(r1.fun),
              ts_rel_loss=(float((r2.fun - r1.fun) / max(abs(r1.fun), 1e-12)) if r2.x is not None else None))
    if r2.x is None:
        st["ts_stage2_fail"] = True
        return _Res(r1.x, float(r1.fun), 1, "two_stage: stage-2 MIP no x, LP solution returned"), st
    return r2, st


def optimal(inst: Instance, time_limit: float = 900.0, gap: float = 1e-3,
            relax: bool = False, term_soc: float | None = None, return_frac: bool = False,
            legacy: bool = False, int_head: int = 0,
            init_prev: np.ndarray | None = None,
            window: dict | None = None, two_stage: bool = False, deadline_abs: float | None = None, reserve: float = 0.0) -> tuple[np.ndarray, dict]:
    T, N, K = inst.T, inst.N, inst.K
    on_t = np.flatnonzero(inst.on)
    prev_on = {t: (on_t[i - 1] if i > 0 else None) for i, t in enumerate(on_t)}
    after_off = {t: (not legacy and i > 0 and not inst.on[t - 1]) for i, t in enumerate(on_t)}
    trip = [(n, k, t) for t in on_t for n in range(N) for k in range(K) if inst.P[n, k, t] > 0]
    nx = len(trip)
    xi = {key: i for i, key in enumerate(trip)}
    off_y = nx
    off_b = 2 * nx
    off_u = off_b + K * T
    off_v = off_u + K * T
    off_z = off_v + K * T
    off_s = off_z + 1
    nv = off_s + 2 * K
    B = lambda k, t: off_b + k * T + t
    U = lambda k, t: off_u + k * T + t
    V = lambda k, t: off_v + k * T + t

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(entries, l, h):
        nonlocal r
        for c, v in entries:
            rows.append(r); cols.append(c); vals.append(v)
        lo.append(l); hi.append(h); r += 1

    by_nt = {}
    for i, (n, k, t) in enumerate(trip):
        by_nt.setdefault((n, t), []).append(i)
    for ids in by_nt.values():
        add([(i, 1.0) for i in ids], -np.inf, 1.0)
    for i, (n, k, t) in enumerate(trip):
        tp = prev_on[t]
        if after_off[t]:
            add([(off_y + i, 1.0), (i, -1.0)], 0.0, np.inf)
            continue
        if tp is None:
            if init_prev is None or init_prev[n] == -2:
                add([(off_y + i, 1.0)], 0.0, 0.0)
            else:
                add([(off_y + i, 1.0), (i, -1.0)], -1.0 if init_prev[n] == k else 0.0, np.inf)
            continue
        ent = [(off_y + i, 1.0), (i, -1.0)]
        j = xi.get((n, k, tp))
        if j is not None:
            ent.append((j, 1.0))
        add(ent, 0.0, np.inf)
    dts = np.full(T, DT) if (window is None or window.get("dt") is None) else np.asarray(window["dt"], dtype=float)
    P_sw = inst.P if (window is None or window.get("P_sw") is None) else window["P_sw"]
    P_spill = None if window is None else window.get("P_spill")
    P_spill_sw = P_spill if (window is None or window.get("P_spill_sw") is None) else window.get("P_spill_sw")
    by_kt = {}
    if P_spill is None:
        for i, (n, k, t) in enumerate(trip):
            by_kt.setdefault((k, t), []).append((i, n, k))
    else:
        for i, (n, k, t) in enumerate(trip):
            for j in np.flatnonzero(P_spill[n, k, :, t] > 0):
                by_kt.setdefault((int(j), t), []).append((i, n, k))
    for k in range(K):
        for t in range(T):
            ent = [(B(k, t), 1.0), (U(k, t), -1.0), (V(k, t), 1.0)]
            rhs = -inst.load[k] * dts[t]
            if t > 0:
                ent.append((B(k, t - 1), -1.0))
            else:
                rhs += inst.b0[k]
            for i, n, kk in by_kt.get((k, t), []):
                if P_spill is None:
                    pw, psw = inst.P[n, k, t], P_sw[n, k, t]
                else:
                    pw, psw = P_spill[n, kk, k, t], P_spill_sw[n, kk, k, t]
                ent.append((i, -pw * dts[t]))
                ent.append((off_y + i, psw * DT * RHO_SW))
            add(ent, rhs, rhs)
    demand = inst.load * DT * T if window is None else window["demand_full"]
    prior = np.zeros(K) if window is None else window["prior"]
    for k in range(K):
        add([(off_z, 1.0)] + [(U(k, t), -1.0 / demand[k]) for t in range(T)], prior[k], np.inf)
    term = window is not None and window.get("term", False)
    if term:
        for k in range(K):
            add([(off_s + k, 1.0), (off_s + K + k, 1.0), (B(k, T - 1), -1.0)], -np.inf, 0.0)

    if term_soc is not None:
        add([(B(k, T - 1), 1.0 / K / inst.cap[k]) for k in range(K)], term_soc, np.inf)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    c = np.zeros(nv)
    for k in range(K):
        for t in range(T):
            c[U(k, t)] = (1 - LAMBDA_FAIR) / K / demand[k]
    c[off_z] = LAMBDA_FAIR
    lb = np.zeros(nv)
    ub = np.full(nv, np.inf)
    ub[off_s:] = 0.0
    if term:
        ts = float(window.get("term_scale", 1.0))
        for k in range(K):
            base = (1 - LAMBDA_FAIR) / K / float(np.max(demand))
            c[off_s + k], c[off_s + K + k] = -0.9 * base * ts, -0.3 * base * ts
            ub[off_s + k] = ub[off_s + K + k] = 0.5 * inst.cap[k]
    ub[:nx] = 1.0
    for k in range(K):
        for t in range(T):
            ub[B(k, t)] = inst.cap[k]
    integ = np.zeros(nv)
    integ[:nx] = 0 if relax else 1
    if relax and int_head > 0:
        tr = np.array([t for (_, _, t) in trip], dtype=int)
        integ[:nx][tr < int_head] = 1
    if window is not None and window.get("return_lp"):
        n_assign = len(by_nt)
        b0_rows = [n_assign + nx + k * T for k in range(K)]
        return None, dict(c=c, A=A, lo=np.array(lo, dtype=float), hi=np.array(hi, dtype=float), lb=lb, ub=ub, b0_rows=b0_rows, nx=nx, trip=trip)
    t0 = time.time()
    assert not two_stage or (relax and int_head > 0), "two_stage 需 relax=True 且 int_head>0"
    if deadline_abs is not None:
        time_limit = min(time_limit, deadline_abs - t0 - reserve)
        if time_limit < 0.05:
            return None, dict(status=-9, msg="deadline", secs=0.0, obj=None, bound=None, mip_gap=None, nx=nx, has_x=False, deadline_skip=True)
    if two_stage:
        res, st = _two_stage(c, A, np.asarray(lo, dtype=float), np.asarray(hi, dtype=float), lb, ub, integ, trip, nx, int_head, time_limit, gap)
    else:
        res, st = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ,
                       bounds=Bounds(lb, ub),
                       options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=False)), None
    info = dict(status=int(res.status), msg=str(res.message), secs=time.time() - t0,
                obj=(float(res.fun) if res.x is not None else None),
                bound=_f(getattr(res, "mip_dual_bound", None)),
                mip_gap=_f(getattr(res, "mip_gap", None)), nx=nx,
                has_x=res.x is not None)
    if st is not None:
        info.update(st)
    if return_frac and res.x is not None:
        xf = np.zeros((T, N, K))
        tr = np.array(trip, dtype=int).reshape(-1, 3)
        if len(tr):
            xf[tr[:, 2], tr[:, 0], tr[:, 1]] = res.x[:nx]
        info["xf"] = xf
    sched = -np.ones((T, N), dtype=int)
    if res.x is not None:
        for i, (n, k, t) in enumerate(trip):
            if res.x[i] > 0.5:
                sched[t, n] = k
    return sched, info
