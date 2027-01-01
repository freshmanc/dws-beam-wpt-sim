"""compliance.py(10-09,射频设计评审后):按 SM.2505 附录 A1 口径 + 本文补充(多台非相干叠加、阵列方向图、扫描损失 cos^q)算人员处最坏功率密度,
并由此离线推出各停机方式所需的停机集合/半径(不再手设 R_OFF)。
密度 S(p) = Σ_{n 开} EIRP·K·cos^q(θ_pn)·s_n(p)/(4π R_pn²),s_n(p)=对 n 的全部可达扫描方向(|u0|≤sin60°)取方向图最大值(人在主瓣内为 1),
身体点取离地 0~1.7 m,K=4(SM.2505 表 A1-1 "计地面以外反射"档),限值 50 W/m²(总务省管理环境,6 min 平均,本文按瞬时最坏判,保守)。"""
from __future__ import annotations
import math, numpy as np
import sim, beam
EIRP = sim.P_TX * sim.G_TX; KREF = 4.0; LIM = 50.0; SCAN = math.radians(sim.SCAN_MAX_DEG)
_r = np.linspace(0, math.sin(SCAN), 25); _a = np.linspace(0, 2 * math.pi, 73)
U0 = np.array([[ri * math.cos(ai), ri * math.sin(ai)] for ri in _r for ai in _a])
ZS = np.round(np.arange(0.0, 1.71, 0.1), 2)


def tx_factor(tx: np.ndarray, p: np.ndarray, q: float) -> np.ndarray:
    """(N,) 每台发射器对点 p(xy)在最坏身体高度上的 EIRP·K·cos^q·s/(4πR²)。"""
    best = np.zeros(len(tx))
    for z in ZS:
        dz = sim.H_TX - z; dxy = p[None, :] - tx
        R = np.sqrt((dxy ** 2).sum(1) + dz ** 2); c = dz / R; u = dxy / R[:, None]
        s = np.ones(len(tx))
        for i in range(len(tx)):
            if math.hypot(*u[i]) > math.sin(SCAN):
                s[i] = beam.pattern(u[i][None, :], U0).max()
        best = np.maximum(best, EIRP * KREF * c ** q * s / (4 * math.pi * R ** 2))
    return best


def grid_points(step: float, x0=0.0, x1=None, y0=0.0, y1=None):
    F = sim.FIELD; x1 = F if x1 is None else x1; y1 = F if y1 is None else y1
    xs = np.arange(x0, x1 + 1e-9, step); ys = np.arange(y0, y1 + 1e-9, step)
    return np.array([(x, y) for x in xs for y in ys])


def worst_ratio(tx, on_mask, pts, q, cache=None):
    """on_mask (N,) 开着的发射器;返回 (最坏 S/LIM, 最坏点, 该点各台贡献)。cache: 点 → tx_factor。"""
    w, wp, wc = 0.0, None, None
    for p in pts:
        key = (round(float(p[0]), 4), round(float(p[1]), 4))
        if cache is not None and key in cache: f = cache[key]
        else:
            f = tx_factor(tx, p, q)
            if cache is not None: cache[key] = f
        v = f[on_mask].sum() / LIM
        if v > w: w, wp, wc = v, p, f
    return w, wp, wc


def zone_off_set(tx, x0, x1, q, step=0.5, lag=1.2, cache=None):
    """条带 [x0,x1]×[0,F](外扩 lag 米作 1 s 更新滞后余量)内任意点都合规所需的最小停机集合:贪心关掉最坏点处贡献最大的发射器直到合规。"""
    pts = grid_points(step, max(0, x0 - lag), min(sim.FIELD, x1 + lag), 0, sim.FIELD)
    on = np.ones(len(tx), dtype=bool)
    while True:
        w, wp, wc = worst_ratio(tx, on, pts, q, cache)
        if w <= 1.0 or not on.any():
            return ~on, w
        contrib = np.where(on, wc, -1.0)
        on[int(np.argmax(contrib))] = False


def follow_radius(tx, q, step=0.5, lag=1.2, radii=np.arange(6.0, 16.01, 0.5), cache=None):
    """跟人停:人站场内任一点、半径 R(到天线 3D)内关机(含 1 s 滞后余量 lag:人可能已移动 lag 米),求全场合规的最小 R。"""
    pts = grid_points(step)
    for R in radii:
        ok = True
        for p in pts:
            offs = [sim.zone_off(tx, p + lag * np.array([math.cos(t), math.sin(t)]), R, 1.7) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)] if lag > 0 else [sim.zone_off(tx, p, R, 1.7)]
            for off in offs:
                w, _, _ = worst_ratio(tx, ~off, [p], q, cache)
                if w > 1.0: ok = False; break
            if not ok: break
        if ok: return float(R)
    return float("nan")


if __name__ == "__main__":
    import sys, time, json
    q = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    out = {}
    for N, c in ((9, 1.0), (16, 2.0)):
        sim.set_scale(c, station_density=True); tx = sim.tx_layout(N); F = sim.FIELD; cache = {}
        t0 = time.time()
        zones = []
        nz = int(math.ceil(F / sim.ZONE_W))
        for z in range(nz):
            off, w = zone_off_set(tx, z * sim.ZONE_W, min((z + 1) * sim.ZONE_W, F), q, cache=cache)
            zones.append(dict(zone=z, n_off=int(off.sum()), off=[int(i) for i in np.flatnonzero(off)], worst=round(float(w), 3)))
            print(f"N{N} q={q} 条带 {z} [{z*sim.ZONE_W},{min((z+1)*sim.ZONE_W,F)}] 停 {int(off.sum())}/{N} 台 最坏 {w:.3f}", flush=True)
        R = follow_radius(tx, q, cache=cache)
        print(f"N{N} q={q} 跟人停所需半径(含 1.2 m 滞后) {R} m  ({time.time()-t0:.0f}s)", flush=True)
        out[f"N{N}"] = dict(q=q, zone_w=sim.ZONE_W, zones=zones, follow_R=R)
        sim.set_scale(1.0)
    json.dump(out, open(f"compliance_q{q:g}.json", "w"), indent=1)
