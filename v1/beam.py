from __future__ import annotations
import math
import numpy as np
import sim

NEL = 10
SPILL_EPS = 0.01


def _dirichlet(dpsi: np.ndarray, nel: int) -> np.ndarray:
    half = 0.5 * dpsi
    den = nel * np.sin(half)
    num = np.sin(nel * half)
    out = np.ones_like(dpsi)
    nz = np.abs(den) > 1e-12
    out[nz] = (num[nz] / den[nz]) ** 2
    return out


def pattern(u: np.ndarray, u0: np.ndarray, nel: int = NEL) -> np.ndarray:
    du = u - u0
    return _dirichlet(math.pi * du[..., 0], nel) * _dirichlet(math.pi * du[..., 1], nel)


def directions(tx_xy: np.ndarray, rx_xy: np.ndarray):
    dz = sim.H_TX - sim.H_RX
    dxy = rx_xy[None, ...] - tx_xy.reshape((-1,) + (1,) * (rx_xy.ndim - 1) + (2,))
    dh = np.linalg.norm(dxy, axis=-1)
    d = np.sqrt(dh ** 2 + dz ** 2)
    u = dxy / d[..., None]
    return u, d, dz / d


def spill_matrix(tx_xy: np.ndarray, rx_xy: np.ndarray, nel: int = NEL, eps: float = SPILL_EPS) -> np.ndarray:
    u, d, cos_t = directions(tx_xy, rx_xy)
    friis = sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * math.pi * d)) ** 2 * (cos_t if sim.Q_SCAN == 1.0 else cos_t ** sim.Q_SCAN) * sim.ETA
    s = pattern(u[:, None, :, :], u[:, :, None, :], nel)
    s[s < eps] = 0.0
    N, K = d.shape
    s[:, np.arange(K), np.arange(K)] = 1.0
    P = friis[:, None, :] * s
    reach = np.degrees(np.arccos(cos_t)) <= sim.SCAN_MAX_DEG
    P[~reach] = 0.0
    return P


def spill_tensor(tx_xy: np.ndarray, pos: np.ndarray, nel: int = NEL, eps: float = SPILL_EPS) -> np.ndarray:
    T = pos.shape[1]
    return np.stack([spill_matrix(tx_xy, pos[:, t], nel, eps) for t in range(T)], axis=3)


class SpillTable:
    def __init__(self, tx_xy: np.ndarray, nel: int = NEL, eps: float = SPILL_EPS, res: float = 0.1):
        self.res = res
        self.G = int(math.ceil(sim.LOOP_LEN / res))
        xy = sim.arc_to_xy(np.arange(self.G) * res)
        self.S = spill_matrix(tx_xy, xy, nel, eps).astype(np.float32)

    def idx(self, arcs: np.ndarray) -> np.ndarray:
        return (np.floor(np.mod(arcs, sim.LOOP_LEN) / self.res + 0.5).astype(int)) % self.G

    def tensor(self, arcs: np.ndarray) -> np.ndarray:
        a = self.idx(arcs)
        out = self.S[:, a[:, None, :], a[None, :, :]]
        return out.astype(np.float64)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    lam = sim.LAM; k0 = 2 * math.pi / lam; d = lam / 2
    idx = (np.arange(NEL) - (NEL - 1) / 2) * d
    ex, ey = np.meshgrid(idx, idx); ex = ex.ravel(); ey = ey.ravel()
    def af_explicit(u0, u):
        ph = k0 * (ex * (u[0] - u0[0]) + ey * (u[1] - u0[1]))
        return abs(np.exp(1j * ph).sum()) ** 2 / NEL ** 4
    err = 0.0
    for _ in range(2000):
        th0, ph0 = rng.uniform(0, math.radians(60)), rng.uniform(0, 2 * math.pi)
        th, ph = rng.uniform(0, math.radians(89)), rng.uniform(0, 2 * math.pi)
        u0 = np.array([math.sin(th0) * math.cos(ph0), math.sin(th0) * math.sin(ph0)])
        u = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph)])
        err = max(err, abs(pattern(u, u0) - af_explicit(u0, u)))
    print("闭式 vs 显式求和 最大绝对误差", err)
    sim.set_scale(1, station_density=True)
    tx = sim.tx_layout(9); xy = sim.arc_to_xy(rng.uniform(0, sim.LOOP_LEN, 20))
    P = spill_matrix(tx, xy); Pd = sim.rx_power(tx, xy)
    diag = P[:, np.arange(20), np.arange(20)]
    print("对角线 vs rx_power 逐位相同", np.array_equal(diag, Pd), "最大相对差", np.max(np.abs(diag - Pd) / np.maximum(Pd, 1e-30)))
    off = P.copy(); off[:, np.arange(20), np.arange(20)] = 0
    print("每个 (n,k) 的溢出接收方数(s≥eps)均值", (off > 0).sum(axis=2).mean(), "溢出/对准 功率比 中位", np.median(off[off > 0] / np.repeat(diag[:, :, None], 20, 2)[off > 0]))
    th = np.degrees(np.arccos(directions(tx, xy)[2]))
    print("半功率波束宽(正下方) 近似", 2 * math.degrees(math.asin(0.886 / NEL)), "deg")
    import time
    arcs = rng.uniform(0, sim.LOOP_LEN, (20, 50)); pos = sim.arc_to_xy(arcs)
    t0 = time.time(); D = spill_tensor(tx, pos); t1 = time.time() - t0
    tab = SpillTable(tx); t0 = time.time(); Tb = tab.tensor(arcs); t2 = time.time() - t0
    m = D > 0
    print(f"查表 vs 直接算: 相对误差中位 {np.median(np.abs(Tb[m]-D[m])/D[m]):.3f} p95 {np.percentile(np.abs(Tb[m]-D[m])/D[m],95):.3f}, 直接 {t1:.2f}s 查表 {t2:.3f}s (K20 T50), 表大小 {tab.S.nbytes/1e6:.0f} MB")
