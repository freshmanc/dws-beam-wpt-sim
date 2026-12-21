from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FIELD = 10.0
H_TX = 4.6
H_RX = 1.0
P_TX = 32.0
G_TX = 10 ** (25 / 10)
G_RX = 10 ** (2 / 10)
FREQ = 5.75e9
LAM = 3e8 / FREQ
ETA = 0.5
SCAN_MAX_DEG = 60.0
Q_SCAN = 1.0
SPEED = 0.33
RHO_SW = 1.0 / 12.0
DT = 1.0
LAMBDA_FAIR = 0.5
CARRIER_GAP = 0.6
WALK_SPEED = 1.2
ZONE_W = 4.0
R_OFF = 8.0
STOP_MODES = ("legacy", "full", "zone", "follow")
Q_COMP = 1.0
_COMPLIANCE = {}


def load_compliance(N: int, q: float = Q_COMP) -> dict:
    import json, os
    key = (N, float(q))
    if key not in _COMPLIANCE:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"compliance_q{q:g}.json")
        assert os.path.exists(f), f"缺 {f}:先跑 python compliance.py {q:g}"
        d = json.load(open(f))
        assert f"N{N}" in d, f"compliance_q{q:g}.json 里没有 N{N}"
        _COMPLIANCE[key] = d[f"N{N}"]
    return _COMPLIANCE[key]


def conveyor_step(s: np.ndarray, wait: np.ndarray, moving: np.ndarray, gap: float, draw_dwell) -> np.ndarray:
    K, M = s.shape
    s_new = s.copy()
    for k in range(K - 1, -1, -1):
        ahead = s_new[k + 1] if k < K - 1 else s[0] + LOOP_LEN
        mv = moving & (wait[k] == 0)
        wait[k] = np.where(moving & (wait[k] > 0), wait[k] - 1, wait[k])
        target = np.maximum(np.minimum(s[k] + SPEED * DT, ahead - gap), s[k])
        sn = np.where(mv, target, s[k])
        lap = np.floor(s[k] / LOOP_LEN)
        cross = np.zeros(M, dtype=bool)
        for sa in STATION_ARCS:
            for base in (lap * LOOP_LEN + sa, (lap + 1) * LOOP_LEN + sa):
                cross |= (s[k] < base) & (base <= sn)
        cross &= mv & (sn > s[k])
        if cross.any():
            wait[k][cross] = draw_dwell(int(cross.sum()))
        s_new[k] = sn
    return s_new

LOOP = np.array([(1, 1), (9, 1), (9, 3.7), (2, 3.7), (2, 6.3), (9, 6.3),
                 (9, 9), (1, 9), (1, 1)], dtype=float)
STATIONS = [(9.0, 2.35), (2.0, 5.0), (9.0, 7.65)]


def tx_layout(n: int) -> np.ndarray:
    g = int(round(math.sqrt(n)))
    assert g * g == n, "N 取完全平方数(4 或 9)"
    c = (np.arange(g) + 0.5) * FIELD / g
    return np.array([(x, y) for y in c for x in c])


def rx_power(tx_xy: np.ndarray, rx_xy: np.ndarray) -> np.ndarray:
    dz = H_TX - H_RX
    dxy = rx_xy[None, ...] - tx_xy.reshape((-1,) + (1,) * (rx_xy.ndim - 1) + (2,))
    dh = np.linalg.norm(dxy, axis=-1)
    d = np.sqrt(dh ** 2 + dz ** 2)
    cos_t = dz / d
    p = P_TX * G_TX * G_RX * (LAM / (4 * math.pi * d)) ** 2 * (cos_t if Q_SCAN == 1.0 else cos_t ** Q_SCAN) * ETA
    p[np.degrees(np.arccos(cos_t)) > SCAN_MAX_DEG] = 0.0
    return p


_SEG = np.diff(LOOP, axis=0)
_SEG_LEN = np.linalg.norm(_SEG, axis=1)
_CUM = np.concatenate([[0.0], np.cumsum(_SEG_LEN)])
LOOP_LEN = float(_CUM[-1])


def arc_to_xy(s: np.ndarray) -> np.ndarray:
    s = np.mod(s, LOOP_LEN)
    i = np.clip(np.searchsorted(_CUM, s, side="right") - 1, 0, len(_SEG) - 1)
    frac = (s - _CUM[i]) / _SEG_LEN[i]
    return LOOP[i] + frac[..., None] * _SEG[i]


def _station_arcs() -> np.ndarray:
    pts = np.linspace(0, LOOP_LEN, 4000, endpoint=False)
    xy = arc_to_xy(pts)
    return np.array([pts[np.argmin(np.linalg.norm(xy - np.array(st), axis=1))]
                     for st in STATIONS])


STATION_ARCS = _station_arcs()
_BASE_LOOP, _BASE_STATIONS = LOOP.copy(), list(STATIONS)


def set_phys(q: float = 1.0, scan_max_deg: float = 60.0) -> None:
    global Q_SCAN, SCAN_MAX_DEG
    Q_SCAN = float(q); SCAN_MAX_DEG = float(scan_max_deg)


def set_line(speed: float = 0.33) -> None:
    global SPEED
    SPEED = float(speed)


def dwell_raw(mode, dwell_max, takt, jit, rng, n):
    if mode == "uniform":
        return rng.integers(0, int(dwell_max) + 1, n)
    return np.maximum(0, np.round(takt * (1.0 + rng.uniform(-jit, jit, n)))).astype(int)


def dwell_mean(inst) -> float:
    return inst.dwell_max / 2.0 if getattr(inst, "dwell_mode", "uniform") == "uniform" else float(inst.takt_s)


def dwell_wait0_mean(inst, tau, dwelling, arrived):
    p = inst.p_stop
    if getattr(inst, "dwell_mode", "uniform") == "uniform":
        DW = inst.dwell_max
        return np.where(arrived, np.round(p * DW / 2.0), np.where(dwelling, np.maximum(0, np.round((DW - tau) / 2.0)), 0)).astype(int)[:, None]
    tk, j = float(inst.takt_s), float(inst.takt_jit)
    lo = np.maximum(-j, (tau - 0.5) / tk - 1.0)
    rem = np.where(lo < j, np.round(tk * (1.0 + (lo + j) / 2.0)) - tau, 0)
    return np.where(arrived, np.round(p * tk), np.where(dwelling, np.maximum(0, rem), 0)).astype(int)[:, None]


def dwell_rem_draw(inst, rng, tau_k, M):
    if getattr(inst, "dwell_mode", "uniform") == "uniform":
        return rng.integers(0, max(int(inst.dwell_max) - tau_k, 0) + 1, M)
    tk, j = float(inst.takt_s), float(inst.takt_jit)
    lo = max(-j, (tau_k - 0.5) / tk - 1.0)
    if lo >= j:
        return np.zeros(M, dtype=int)
    d = np.round(tk * (1.0 + rng.uniform(lo, j, M))).astype(int)
    return np.maximum(0, d - tau_k)


def dwell_draw_inst(inst, rng, n):
    return dwell_raw(getattr(inst, "dwell_mode", "uniform"), inst.dwell_max, getattr(inst, "takt_s", None), getattr(inst, "takt_jit", None), rng, n)


def set_scale(c: float, station_density: bool = False, station_mult: int = 1) -> None:
    global FIELD, LOOP, STATIONS, _SEG, _SEG_LEN, _CUM, LOOP_LEN, STATION_ARCS
    FIELD = 10.0 * c
    LOOP = _BASE_LOOP * c
    STATIONS = [(x * c, y * c) for x, y in _BASE_STATIONS]
    _SEG = np.diff(LOOP, axis=0)
    _SEG_LEN = np.linalg.norm(_SEG, axis=1)
    _CUM = np.concatenate([[0.0], np.cumsum(_SEG_LEN)])
    LOOP_LEN = float(_CUM[-1])
    STATION_ARCS = _station_arcs()
    if station_density and c != 1:
        n_rep = int(np.floor(c + 0.5))
        frac = STATION_ARCS / LOOP_LEN
        STATION_ARCS = np.sort(np.concatenate([(frac + i) / n_rep for i in range(n_rep)])) * LOOP_LEN
        STATIONS = [tuple(xy) for xy in arc_to_xy(STATION_ARCS)]
    if station_mult != 1:
        assert station_mult >= 1
        a = np.sort(STATION_ARCS); nxt = np.append(a[1:], a[0] + LOOP_LEN)
        extra = [a + (nxt - a) * i / station_mult for i in range(1, station_mult)]
        STATION_ARCS = np.sort(np.mod(np.concatenate([a] + extra), LOOP_LEN))
        STATIONS = [tuple(xy) for xy in arc_to_xy(STATION_ARCS)]


OUTAGE_RATE_DEFAULT = 1 / 1800
OUTAGE_LEN_DEFAULT = ("geom", 110.0)
T_DEFAULT = 3600


def draw_outage_len(rng, spec) -> float:
    if spec[0] == "geom":
        return float(rng.geometric(1.0 / spec[1]))
    return rng.uniform(spec[0], spec[1])


def outage_mean(spec) -> float:
    return float(spec[1]) if spec[0] == "geom" else (spec[0] + spec[1]) / 2.0


def zone_off(tx: np.ndarray, xy, zone: float, person_h: float = 1.7) -> np.ndarray:
    dh = np.linalg.norm(tx - np.asarray(xy)[None, :], axis=1)
    return np.sqrt(dh ** 2 + (H_TX - person_h) ** 2) < zone


@dataclass
class Instance:
    N: int
    K: int
    T: int
    tx: np.ndarray
    pos: np.ndarray
    P: np.ndarray
    load: np.ndarray
    cap: np.ndarray
    b0: np.ndarray
    on: np.ndarray
    rho: float
    arc: np.ndarray = None
    dwell_max: float = 30.0
    outage_rate: float = 1 / 300
    outage_len: tuple = (10, 60)
    supply_ratio: float = None
    calib: str = "legacy"
    zone: float = None
    avail: np.ndarray = None
    events: list = None
    person_xy: np.ndarray = None
    person_h: float = 1.7
    conveyor: str = "legacy"
    line_stop: bool = False
    present: np.ndarray = None
    gap: float = 0.0
    supply_ratio_open: float = None
    p_stop: float = 1.0
    spill: bool = False
    nel: int = 10
    spill_eps: float = 0.01
    stop_mode: str = "legacy"
    r_off: float = R_OFF
    comp: dict = None
    zone_w: float = ZONE_W
    entrance: tuple = None
    person_pos: np.ndarray = None
    person_events: list = None
    supply_ratio_spill: float = None
    dwell_mode: str = "uniform"
    takt_s: float = None
    takt_jit: float = None
    q_scan: float = 1.0
    scan_max: float = 60.0
    speed: float = 0.33
    person_dest: str = "station"


def make_instance(N: int, K: int, T: int, rho: float, seed: int,
                  autonomy_s: float = 300.0, dwell_max_s: float = 30.0,
                  outage_rate_per_s: float = 1 / 300, outage_len=(10, 60),
                  calib: str = "legacy", zone: float = None, person_h: float = 1.7,
                  conveyor: str = "legacy", line_stop: bool = False, gap_m: float = CARRIER_GAP,
                  p_stop: float = 1.0, stop_mode: str = "legacy", r_off: float = R_OFF, zone_w: float = ZONE_W,
                  spill: bool = False, nel: int = 10, spill_eps: float = 0.01, comp_table=None,
                  dwell_mode: str = "uniform", takt_s: float = None, takt_jit: float = 0.25, person_dest: str = "station", off_expect=None) -> Instance:
    rng = np.random.default_rng(seed)
    tx = tx_layout(N)
    if conveyor == "accum":
        return _make_instance_accum(N, K, T, rho, seed, autonomy_s, dwell_max_s, outage_rate_per_s, outage_len,
                                    calib, zone, person_h, line_stop, gap_m, rng, tx, p_stop,
                                    stop_mode=stop_mode, r_off=r_off, zone_w=zone_w, spill=spill, nel=nel, spill_eps=spill_eps, comp_table=comp_table,
                                    dwell_mode=dwell_mode, takt_s=takt_s, takt_jit=takt_jit, person_dest=person_dest, off_expect=off_expect)
    assert conveyor == "legacy", conveyor
    assert dwell_mode == "uniform", "节拍停留只在 conveyor='accum' 下实现"
    assert person_dest == "station", "沿线目的地只在 conveyor='accum' 下实现"
    assert off_expect is None, "phys_open_spill_net 只在 conveyor='accum' 下实现"
    assert stop_mode == "legacy" and not spill, "模型 v3(stop_mode/spill)只在 conveyor='accum' 下实现"
    assert not line_stop, "line_stop 只在 conveyor='accum' 下实现"

    arc = np.sort(rng.uniform(0, LOOP_LEN, K))
    pos = np.zeros((K, T, 2))
    arcs = np.zeros((K, T))
    for k in range(K):
        s, wait, passed = arc[k], 0, set()
        for t in range(T):
            pos[k, t] = arc_to_xy(np.array([s]))[0]
            arcs[k, t] = s
            if wait > 0:
                wait -= 1
                continue
            s_new = s + SPEED * DT
            for j, sa in enumerate(STATION_ARCS):
                lap = math.floor(s / LOOP_LEN)
                for base in (lap * LOOP_LEN + sa, (lap + 1) * LOOP_LEN + sa):
                    if s < base <= s_new and (j, round(base, 3)) not in passed:
                        passed.add((j, round(base, 3)))
                        wait = int(rng.integers(0, int(dwell_max_s) + 1))
            s = s_new
    P = rx_power(tx, pos)

    ring = arc_to_xy(np.linspace(0, LOOP_LEN, 2000, endpoint=False))
    p_bar = rx_power(tx, ring).mean()
    w = rng.uniform(0.5, 1.5, K)
    load = rho * N * p_bar * w / w.sum()
    cap = load * autonomy_s
    b0_frac = rng.uniform(0.3, 0.9, K)

    on = np.ones(T, dtype=bool)
    avail, events, person_xy = None, None, None
    if zone is not None:
        avail = np.ones((N, T), dtype=bool)
        events = []
        person_xy = arc_to_xy(np.asarray(STATION_ARCS, dtype=float))
        rng_st = np.random.default_rng((seed, 1))
    t = 0.0
    while True:
        t += rng.exponential(1 / outage_rate_per_s)
        if t >= T:
            break
        L = draw_outage_len(rng, outage_len)
        if zone is None:
            on[int(t):int(min(T, t + L))] = False
        else:
            xy = person_xy[int(rng_st.integers(0, len(person_xy)))]
            off = zone_off(tx, xy, zone, person_h)
            avail[off, int(t):int(min(T, t + L))] = False
            events.append((float(t), float(t + L), float(xy[0]), float(xy[1])))
    supply_open = float(P.max(axis=1).sum() * DT)
    if zone is not None:
        P = P * avail[:, None, :]

    supply_ub = float((P.max(axis=1) * on[None, :]).sum() * DT)
    if calib == "phys_open":
        load = rho * supply_open / (DT * T) * w / w.sum()
        cap = load * autonomy_s
    elif calib == "phys":
        load = rho * supply_ub / (DT * T) * w / w.sum()
        cap = load * autonomy_s
    elif calib != "legacy":
        raise ValueError(calib)
    b0 = b0_frac * cap
    return Instance(N, K, T, tx, pos, P, load, cap, b0, on, rho, arcs, dwell_max_s,
                    outage_rate_per_s, tuple(outage_len),
                    float(load.sum() * DT * T / supply_ub), calib, zone, avail, events, person_xy, person_h,
                    supply_ratio_open=float(load.sum() * DT * T / supply_open))


def _make_instance_accum(N, K, T, rho, seed, autonomy_s, dwell_max_s, outage_rate_per_s, outage_len,
                         calib, zone, person_h, line_stop, gap_m, rng, tx, p_stop=1.0,
                         stop_mode="legacy", r_off=R_OFF, zone_w=ZONE_W, spill=False, nel=10, spill_eps=0.01, comp_table=None,
                         dwell_mode="uniform", takt_s=None, takt_jit=0.25, person_dest="station", off_expect=None) -> Instance:
    assert person_dest in ("station", "line") and (person_dest == "station" or stop_mode != "legacy"), (person_dest, stop_mode)
    assert dwell_mode in ("uniform", "takt") and (dwell_mode == "uniform" or takt_s is not None), (dwell_mode, takt_s)
    assert calib in ("phys", "phys_open", "phys_open_spill", "phys_open_spill_net"), "accum 模型只支持物理标定"
    assert calib not in ("phys_open_spill", "phys_open_spill_net") or spill, "phys_open_spill(_net) 须 spill=True"
    assert (calib == "phys_open_spill_net") == (off_expect is not None), "phys_open_spill_net 须且只须给 off_expect(off_expect.load 读取)"
    assert K * gap_m < LOOP_LEN, (K, gap_m, LOOP_LEN)
    assert stop_mode in STOP_MODES, stop_mode
    rng_out = np.random.default_rng((seed, 2))
    rng_st = np.random.default_rng((seed, 1))
    on = np.ones(T, dtype=bool)
    present = np.zeros(T, dtype=bool)
    avail, events, person_xy = None, [], None
    person_pos, person_events, exy = None, None, None
    comp = None
    if stop_mode != "legacy":
        assert zone is None or zone == r_off, "v3 停机方式用 r_off,不再用 zone 参数"
        zone = None
        if comp_table != "geom":
            comp = load_compliance(N, Q_COMP if comp_table is None else float(comp_table))
            assert abs(comp["zone_w"] - zone_w) < 1e-9, (comp["zone_w"], zone_w)
            r_off = float(comp["follow_R"])
        person_xy = arc_to_xy(np.asarray(STATION_ARCS, dtype=float))
        exy = entrance_xy()
        avail = np.ones((N, T), dtype=bool)
        person_pos = np.full((T, 2), np.nan)
        person_events = []
    elif zone is not None:
        avail = np.ones((N, T), dtype=bool)
        person_xy = arc_to_xy(np.asarray(STATION_ARCS, dtype=float))
    t = 0.0
    while True:
        t += rng_out.exponential(1 / outage_rate_per_s)
        if t >= T:
            break
        L = draw_outage_len(rng_out, outage_len)
        if stop_mode != "legacy":
            xy = draw_person_dest(person_dest, person_xy, rng_st)
            t_arr, t_lv, t_out = person_path(float(t), float(L), xy, exy)
            ev = dict(t_in=float(t), t_arrive=t_arr, t_leave=t_lv, t_out=t_out, sx=float(xy[0]), sy=float(xy[1]))
            a, b = int(t), int(min(T, np.ceil(t_out)))
            present[a:b] = True
            events.append((float(t), float(t_out), float(xy[0]), float(xy[1])))
            ev["a"] = a; ev["xy"] = np.zeros((b - a, 2))
            for s in range(a, b):
                p0 = person_xy_at(ev, float(s), exy); p1 = person_xy_at(ev, min(float(s + 1), t_out), exy)
                ev["xy"][s - a] = p0
                person_pos[s] = p0
                avail[stop_off(tx, p0, stop_mode, r_off, zone_w, person_h, comp) | stop_off(tx, p1, stop_mode, r_off, zone_w, person_h, comp), s] = False
            person_events.append(ev)
            continue
        a, b = int(t), int(min(T, t + L))
        present[a:b] = True
        if zone is None:
            on[a:b] = False
            events.append((float(t), float(t + L), float("nan"), float("nan")))
        else:
            xy = person_xy[int(rng_st.integers(0, len(person_xy)))]
            avail[zone_off(tx, xy, zone, person_h), a:b] = False
            events.append((float(t), float(t + L), float(xy[0]), float(xy[1])))
    if stop_mode == "full":
        on = on & ~present
    moving = ~present if line_stop else np.ones(T, dtype=bool)
    base = np.sort(rng.uniform(0, LOOP_LEN - K * gap_m, K))
    s_cur = (base + np.arange(K) * gap_m)[:, None]
    wait = np.zeros((K, 1), dtype=int)
    pos = np.zeros((K, T, 2))
    arcs = np.zeros((K, T))
    def draw(n):
        d = dwell_raw(dwell_mode, dwell_max_s, takt_s, takt_jit, rng, n)
        return d if p_stop >= 1.0 else np.where(rng.random(n) < p_stop, d, 0)
    for t in range(T):
        arcs[:, t] = s_cur[:, 0]
        pos[:, t] = arc_to_xy(s_cur[:, 0])
        s_cur = conveyor_step(s_cur, wait, np.array([moving[t]]), gap_m, draw)
    P = rx_power(tx, pos)
    rng_ld = np.random.default_rng((seed, 3))
    w = rng_ld.uniform(0.5, 1.5, K)
    b0_frac = rng_ld.uniform(0.3, 0.9, K)
    supply_open = float(P.max(axis=1).sum() * DT)
    supply_open_spill = None
    if spill:
        import beam
        mx = np.stack([beam.spill_matrix(tx, pos[:, t], nel, spill_eps).sum(axis=2).max(axis=1) for t in range(T)], axis=1)
        supply_open_spill = float(mx.sum() * DT)
        if calib == "phys_open_spill_net":
            oe = np.asarray(off_expect, dtype=float); assert oe.shape == (N,) and ((oe >= 0) & (oe < 1)).all(), oe
            supply_open_spill_net = float((mx.sum(axis=1) * (1.0 - oe)).sum() * DT)
    if avail is not None:
        P = P * avail[:, None, :]
    supply_ub = float((P.max(axis=1) * on[None, :]).sum() * DT)
    load = rho * (supply_open if calib == "phys_open" else supply_open_spill if calib == "phys_open_spill" else supply_open_spill_net if calib == "phys_open_spill_net" else supply_ub) / (DT * T) * w / w.sum()
    cap = load * autonomy_s
    b0 = b0_frac * cap
    return Instance(N, K, T, tx, pos, P, load, cap, b0, on, rho, arcs, dwell_max_s,
                    outage_rate_per_s, tuple(outage_len),
                    float(load.sum() * DT * T / supply_ub), calib, zone if stop_mode == "legacy" else r_off, avail, events, person_xy, person_h,
                    conveyor="accum", line_stop=line_stop, present=present, gap=gap_m,
                    supply_ratio_open=float(load.sum() * DT * T / supply_open), p_stop=p_stop,
                    spill=spill, nel=nel, spill_eps=spill_eps, stop_mode=stop_mode, r_off=r_off, zone_w=zone_w,
                    entrance=(None if exy is None else (float(exy[0]), float(exy[1]))), person_pos=person_pos, person_events=person_events,
                    supply_ratio_spill=(None if supply_open_spill is None else float(load.sum() * DT * T / supply_open_spill)), comp=comp,
                    dwell_mode=dwell_mode, takt_s=takt_s, takt_jit=(takt_jit if dwell_mode == "takt" else None),
                    q_scan=Q_SCAN, scan_max=SCAN_MAX_DEG, speed=SPEED, person_dest=person_dest)


def draw_person_dest(person_dest, person_xy, rng) -> np.ndarray:
    if person_dest == "station":
        return person_xy[int(rng.integers(0, len(person_xy)))]
    assert person_dest == "line", person_dest
    return arc_to_xy(np.asarray(rng.uniform(0.0, LOOP_LEN)))


def entrance_xy() -> np.ndarray:
    return np.array([0.0, FIELD / 2.0])


def person_path(t_in: float, L: float, sxy: np.ndarray, exy: np.ndarray, walk: float = WALK_SPEED):
    d = float(np.linalg.norm(sxy - exy))
    t_arrive = t_in + d / walk
    t_leave = t_arrive + L
    return t_arrive, t_leave, t_leave + d / walk


def person_xy_at(ev: dict, t: float, exy: np.ndarray) -> np.ndarray:
    s = np.array([ev["sx"], ev["sy"]])
    if t < ev["t_arrive"]:
        f = min(max((t - ev["t_in"]) / max(ev["t_arrive"] - ev["t_in"], 1e-9), 0.0), 1.0); return exy + f * (s - exy)
    if t < ev["t_leave"]:
        return s
    f = min(max((t - ev["t_leave"]) / max(ev["t_out"] - ev["t_leave"], 1e-9), 0.0), 1.0); return s + f * (exy - s)


def zone_index(x: float, zone_w: float = ZONE_W) -> int:
    return int(min(max(np.floor(x / zone_w), 0), int(np.ceil(FIELD / zone_w)) - 1))


def stop_off(tx: np.ndarray, xy, stop_mode: str, r_off: float = R_OFF, zone_w: float = ZONE_W, person_h: float = 1.7, comp: dict = None) -> np.ndarray:
    if stop_mode == "full":
        return np.ones(len(tx), dtype=bool)
    if stop_mode == "follow":
        return zone_off(tx, xy, (comp["follow_R"] if comp is not None else r_off), person_h)
    assert stop_mode == "zone", stop_mode
    z = zone_index(float(xy[0]), zone_w)
    if comp is not None:
        off = np.zeros(len(tx), dtype=bool); off[comp["zones"][z]["off"]] = True
        return off
    x0, x1 = z * zone_w, min((z + 1) * zone_w, FIELD)
    dx = np.maximum(np.maximum(x0 - tx[:, 0], tx[:, 0] - x1), 0.0)
    return np.sqrt(dx ** 2 + (H_TX - person_h) ** 2) < r_off


def spill_at(inst: "Instance", t: int) -> np.ndarray:
    import beam
    P = beam.spill_matrix(inst.tx, inst.pos[:, t], inst.nel, inst.spill_eps)
    if inst.avail is not None:
        P = P * inst.avail[:, t][:, None, None]
    return P


def energy_in(inst: "Instance", t: int, row: np.ndarray, prev: np.ndarray) -> np.ndarray:
    e_in = np.zeros(inst.K)
    Ps = spill_at(inst, t) if inst.spill else None
    for n in range(inst.N):
        k = row[n]
        if k < 0:
            continue
        frac = 1.0 if (prev[n] == k or prev[n] == -2) else 1.0 - RHO_SW
        if Ps is None:
            e_in[k] += inst.P[n, k, t] * DT * frac
        else:
            e_in += Ps[n, k] * DT * frac
    return e_in


def effective_row(inst: Instance, row: np.ndarray, t: int) -> np.ndarray:
    row = row.copy()
    k = np.clip(row, 0, inst.K - 1)
    row[(row >= 0) & (inst.P[np.arange(inst.N), k, t] <= 0)] = -1
    return row


def simulate(inst: Instance, sched: np.ndarray, legacy: bool = False, T_score: int | None = None) -> dict:
    T, N, K = inst.T, inst.N, inst.K
    assert (inst.q_scan, inst.scan_max, inst.speed) == (Q_SCAN, SCAN_MAX_DEG, SPEED), "实例物理口径与当前全局不一致(set_phys/set_line 漏设?)"
    Ts = T if T_score is None else min(int(T_score), T)
    b = inst.b0.copy()
    prev = np.full(N, -2, dtype=int)
    unmet = np.zeros(K)
    dead_slots = np.zeros(K)
    for t in range(Ts):
        e_in = np.zeros(K)
        if inst.on[t]:
            row = sched[t] if legacy else effective_row(inst, sched[t], t)
            e_in = energy_in(inst, t, row, prev)
            prev = row.copy()
        elif not legacy:
            prev[prev != -2] = -1
        nb = b + e_in - inst.load * DT
        short = np.maximum(0.0, -nb)
        unmet += short
        dead_slots += short > 1e-12
        b = np.clip(nb, 0.0, inst.cap)
    demand = inst.load * DT * Ts
    U = unmet / demand
    J = (1 - LAMBDA_FAIR) * U.mean() + LAMBDA_FAIR * U.max()
    return dict(J=float(J), S=float(1 - J), U_mean=float(U.mean()), U_max=float(U.max()),
                dead_frac=float(dead_slots.mean() / Ts),
                end_soc=float((b / inst.cap).mean()))
