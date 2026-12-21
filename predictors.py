import time

import numpy as np
import sim
from sim import DT, RHO_SW, SPEED, Instance, arc_to_xy, effective_row, rx_power
from methods import optimal

OUT_LO, OUT_HI = 10, 60


def _crossed_station(s0: float, s1: float) -> bool:
    LOOP_LEN = sim.LOOP_LEN
    lap = np.floor(s0 / LOOP_LEN)
    for sa in sim.STATION_ARCS:
        for base in (lap * LOOP_LEN + sa, (lap + 1) * LOOP_LEN + sa):
            if s0 < base <= s1:
                return True
    return False


def _predict_arcs(inst, t0, h, fix_arrival: bool = False, line_pred: bool = True):
    if inst.conveyor == "accum" and getattr(inst, "stop_mode", "legacy") != "legacy":
        assert fix_arrival, "v3 实例只支持 fix_arrival=True 的单点预测器"
        av, pres = _v3_events_mean(inst, t0, h)
        if not line_pred:
            pres = np.zeros(h, dtype=bool)
        return _predict_arcs_accum_pres(inst, t0, h, pres)
    if inst.conveyor == "accum":
        return _predict_arcs_accum(inst, t0, h, line_pred=line_pred)
    K = inst.K
    DWELL_MAX, LOOP_LEN, STATION_ARCS = inst.dwell_max, sim.LOOP_LEN, sim.STATION_ARCS
    out = np.zeros((K, h))
    for k in range(K):
        s = inst.arc[k, t0]
        tau = 0
        while t0 - tau - 1 >= 0 and inst.arc[k, t0 - tau] == inst.arc[k, t0 - tau - 1]:
            tau += 1
        wait = max(0.0, (DWELL_MAX - tau) / 2.0) if tau > 0 else 0.0
        if fix_arrival and tau == 0 and t0 >= 1 and _crossed_station(inst.arc[k, t0 - 1], s):
            wait = DWELL_MAX / 2.0
        for i in range(h):
            out[k, i] = s
            if wait >= 1.0:
                wait -= 1.0
                continue
            step = sim.SPEED * DT * (1.0 - wait)
            wait = 0.0
            s_new = s + step
            lap = np.floor(s / LOOP_LEN)
            for sa in STATION_ARCS:
                for base in (lap * LOOP_LEN + sa, (lap + 1) * LOOP_LEN + sa):
                    if s < base <= s_new:
                        wait += DWELL_MAX / 2.0
            s = s_new
    return out


def _predict_on(inst, t0, h, use_inst: bool = False):
    spec = inst.outage_len if use_inst else (OUT_LO, OUT_HI)
    on = np.ones(h, dtype=bool)
    if not inst.on[t0]:
        tau = 0
        while t0 - tau - 1 >= 0 and not inst.on[t0 - tau - 1]:
            tau += 1
        if spec[0] == "geom":
            resid = float(spec[1])
        else:
            out_lo, out_hi = spec
            lo = max(out_lo, tau + 1)
            resid = (lo + out_hi) / 2.0 - tau
        on[:int(round(max(1.0, resid)))] = False
    return on


def _moving_hist(inst, t):
    return not (inst.line_stop and inst.present[t])


def _infer_state(inst, t0):
    K = inst.K
    tau = np.zeros(K, dtype=int); dwelling = np.zeros(K, dtype=bool); arrived = np.zeros(K, dtype=bool)
    for k in range(K):
        t = t0
        while t - 1 >= 0 and inst.arc[k, t] == inst.arc[k, t - 1]:
            if _moving_hist(inst, t - 1):
                tau[k] += 1
            t -= 1
        if t - 1 >= 0 and inst.arc[k, t] != inst.arc[k, t - 1] and _crossed_station(inst.arc[k, t - 1], inst.arc[k, t]):
            dwelling[k] = True
            arrived[k] = (t == t0)
    return tau, dwelling, arrived


def _present_mean(inst, t0, h):
    pres = np.zeros(h, dtype=bool)
    spec = inst.outage_len
    for a, _off in _active_events(inst, t0):
        if spec[0] == "geom":
            rem = int(round(spec[1]))
        else:
            el = t0 - int(a); lo = max(spec[0], el + 1)
            rem = int(round(max(1.0, (lo + spec[1]) / 2.0 - el)))
        pres[:min(max(rem, 1), h)] = True
    return pres


def _run_kernel(inst, t0, h, wait0, present_pred, draw_dwell):
    K = inst.K; M = wait0.shape[1]
    s = np.repeat(inst.arc[:, t0][:, None], M, axis=1).astype(float)
    wait = wait0.astype(int).copy()
    out = np.empty((K, M, h))
    for i in range(h):
        out[:, :, i] = s
        moving = ~present_pred[:, i] if inst.line_stop else np.ones(M, dtype=bool)
        s = sim.conveyor_step(s, wait, moving, inst.gap, draw_dwell)
    return out


def _predict_arcs_accum(inst, t0, h, line_pred: bool = True):
    tau, dwelling, arrived = _infer_state(inst, t0)
    wait0 = sim.dwell_wait0_mean(inst, tau, dwelling, arrived)
    pres = _present_mean(inst, t0, h)[None, :] if line_pred else np.zeros((1, h), dtype=bool)
    draw = lambda n: np.full(n, int(round(inst.p_stop * sim.dwell_mean(inst))), dtype=int)
    return _run_kernel(inst, t0, h, wait0, pres, draw)[:, 0, :]


def _active_events(inst, t0):
    assert getattr(inst, "stop_mode", "legacy") == "legacy", "v3 停机方式(人员走动)请用 v3 预测函数"
    out = []
    for (a, b, x, y) in inst.events:
        if int(a) <= t0 < int(b):
            out.append((a, None if inst.zone is None else sim.zone_off(inst.tx, (x, y), inst.zone, inst.person_h)))
    return out


def _zone_avail_mean(inst, t0, h):
    assert getattr(inst, "stop_mode", "legacy") == "legacy", "v3 停机方式(人员走动)请用 v3 预测函数"
    av = np.ones((inst.N, h), dtype=bool)
    spec = inst.outage_len
    for a, off in _active_events(inst, t0):
        if spec[0] == "geom":
            rem = int(round(spec[1]))
        else:
            el = t0 - int(a)
            lo = max(spec[0], el + 1)
            rem = int(round(max(1.0, (lo + spec[1]) / 2.0 - el)))
        av[off, :rem] = False
    return av


def _v3_observe(inst, t0):
    out = []
    exy = np.asarray(inst.entrance, dtype=float)
    for ev in inst.person_events:
        if not (int(ev["t_in"]) <= t0 < int(ev["t_out"])):
            continue
        sxy = np.array([ev["sx"], ev["sy"]])
        if t0 < ev["t_arrive"]:
            out.append(dict(sx=ev["sx"], sy=ev["sy"], t_in=ev["t_in"], t_arrive=ev["t_arrive"], phase="in", pos=None)); continue
        pxy = ev["xy"][t0 - ev["a"]] if "xy" in ev and 0 <= t0 - ev["a"] < len(ev["xy"]) else inst.person_pos[t0]
        if inst.stop_mode == "follow":
            if np.linalg.norm(pxy - sxy) < 1e-6:
                out.append(dict(sx=ev["sx"], sy=ev["sy"], t_in=ev["t_in"], t_arrive=ev["t_arrive"], phase="at", pos=None))
            else:
                out.append(dict(sx=ev["sx"], sy=ev["sy"], t_in=ev["t_in"], t_arrive=ev["t_arrive"], phase="out", pos=pxy.copy()))
        elif inst.stop_mode == "zone":
            z_now = sim.zone_index(float(pxy[0]), inst.zone_w)
            if z_now == sim.zone_index(float(sxy[0]), inst.zone_w):
                out.append(dict(sx=ev["sx"], sy=ev["sy"], t_in=ev["t_in"], t_arrive=ev["t_arrive"], phase="at", pos=None))
            else:
                d = exy - sxy; L = np.linalg.norm(d)
                f = 0.0
                for q in np.linspace(0, 1, 201):
                    if sim.zone_index(float((sxy + q * d)[0]), inst.zone_w) == z_now:
                        f = q; break
                out.append(dict(sx=ev["sx"], sy=ev["sy"], t_in=ev["t_in"], t_arrive=ev["t_arrive"], phase="out", pos=sxy + f * d))
        else:
            out.append(dict(sx=ev["sx"], sy=ev["sy"], t_in=ev["t_in"], t_arrive=ev["t_arrive"], phase="at", pos=None))
    return out


def _v3_timeline(inst, t0, h, obs, rem_dwell, new_events):
    N = inst.N; exy = np.asarray(inst.entrance, dtype=float); W = sim.WALK_SPEED
    av = np.ones((N, h), dtype=bool); pres = np.zeros(h, dtype=bool)
    segs = []
    for o, R in zip(obs, rem_dwell):
        sxy = np.array([o["sx"], o["sy"]])
        if o["phase"] == "in":
            segs.append((o["t_in"], o["t_arrive"], exy, sxy))
            t_lv = o["t_arrive"] + R
            segs.append((o["t_arrive"], t_lv, sxy, sxy))
            segs.append((t_lv, t_lv + np.linalg.norm(sxy - exy) / W, sxy, exy))
        elif o["phase"] == "at":
            t_lv = t0 + R
            segs.append((t0, t_lv, sxy, sxy))
            segs.append((t_lv, t_lv + np.linalg.norm(sxy - exy) / W, sxy, exy))
        else:
            p = np.asarray(o["pos"], dtype=float)
            segs.append((t0, t0 + np.linalg.norm(exy - p) / W, p, exy))
    for (t_in, sxy, L) in new_events:
        t_arr, t_lv, t_out = sim.person_path(t_in, L, sxy, exy)
        segs += [(t_in, t_arr, exy, sxy), (t_arr, t_lv, sxy, sxy), (t_lv, t_out, sxy, exy)]
    for (ta, tb, pa, pb) in segs:
        a, b = max(int(ta), t0), min(int(np.ceil(tb)), t0 + h)
        if b <= a:
            continue
        for s in range(a, b):
            f0 = 0.0 if tb <= ta else min(max((s - ta) / (tb - ta), 0.0), 1.0)
            f1 = 0.0 if tb <= ta else min(max((s + 1 - ta) / (tb - ta), 0.0), 1.0)
            off = sim.stop_off(inst.tx, pa + f0 * (pb - pa), inst.stop_mode, inst.r_off, inst.zone_w, inst.person_h, inst.comp) | sim.stop_off(inst.tx, pa + f1 * (pb - pa), inst.stop_mode, inst.r_off, inst.zone_w, inst.person_h, inst.comp)
            av[off, s - t0] = False
            pres[s - t0] = True
    return av, pres


def _v3_events_mean(inst, t0, h):
    obs = _v3_observe(inst, t0)
    spec = inst.outage_len
    R = [float(spec[1]) if spec[0] == "geom" else (float(spec[0]) + float(spec[1])) / 2.0 for _ in obs]
    return _v3_timeline(inst, t0, h, obs, R, [])


_SPILL_TABLES = {}


def _predict_arcs_accum_pres(inst, t0, h, pres):
    tau, dwelling, arrived = _infer_state(inst, t0)
    wait0 = sim.dwell_wait0_mean(inst, tau, dwelling, arrived)
    draw = lambda n: np.full(n, int(round(inst.p_stop * sim.dwell_mean(inst))), dtype=int)
    return _run_kernel(inst, t0, h, wait0, pres[None, :], draw)[:, 0, :]


def _aggregate(P, on, F, B):
    h = P.shape[2]
    edges = list(range(min(F, h))) + list(range(min(F, h), h, B)) + [h]
    Ps, ons, dts, Psw = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        blk = P[:, :, a:b] * on[None, None, a:b]
        Ps.append(blk.mean(axis=2))
        n_on = int(on[a:b].sum())
        Psw.append(blk.sum(axis=2) / n_on if n_on else blk.mean(axis=2))
        ons.append(bool(on[a:b].any()))
        dts.append(float(b - a) * DT)
    return np.stack(Ps, axis=2), np.array(ons), np.array(dts), np.stack(Psw, axis=2)

