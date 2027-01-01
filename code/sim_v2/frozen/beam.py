"""beam.py — 模型 v3(10-09):相控阵方向图与波束溢出(MODEL_V3_DESIGN.md 第 1 节)。
均匀方阵 NEL×NEL、元间距 λ/2、同幅同相扫描;归一化阵因子在 u 空间可分离(Dirichlet 核闭式),s(u₀;u₀)=1。
溢出功率 P_spill[n,k,j] = Friis(d_nj)·G_TX·G_RX·cosθ_j·η·s(u_nj; u_nk);j=k 时 s=1,与 sim.rx_power 逐位相同。
目标 k 仍受扫描角上限(SCAN_MAX_DEG)约束;接收方 j 不受限;s<SPILL_EPS 置 0(稀疏化)。"""
from __future__ import annotations
import math
import numpy as np
import sim

NEL = 10            # 由 25 dBi 反推:D≈π·NEL² → NEL=10【假设:均匀加权】
SPILL_EPS = 0.01    # 归一化方向图低于此值的溢出项置 0【假设】


def _dirichlet(dpsi: np.ndarray, nel: int) -> np.ndarray:
    """|sin(nel·ψ/2)/(nel·sin(ψ/2))|²,ψ=π·Δu(元间距 λ/2 → k·d = π);ψ→0 处取 1。"""
    half = 0.5 * dpsi
    den = nel * np.sin(half)
    num = np.sin(nel * half)
    out = np.ones_like(dpsi)
    nz = np.abs(den) > 1e-12
    out[nz] = (num[nz] / den[nz]) ** 2
    return out


def pattern(u: np.ndarray, u0: np.ndarray, nel: int = NEL) -> np.ndarray:
    """归一化功率方向图 s(u;u0)。u (...,2) 观察方向的 (u_x,u_y),u0 (...,2) 扫描方向,广播。"""
    du = u - u0
    return _dirichlet(math.pi * du[..., 0], nel) * _dirichlet(math.pi * du[..., 1], nel)


def directions(tx_xy: np.ndarray, rx_xy: np.ndarray):
    """发射器→接收点的几何。tx_xy (N,2),rx_xy (...,2) → u (N,...,2) 方向余弦 (u_x,u_y)、d (N,...) 距离、cosθ (N,...)。"""
    dz = sim.H_TX - sim.H_RX
    dxy = rx_xy[None, ...] - tx_xy.reshape((-1,) + (1,) * (rx_xy.ndim - 1) + (2,))
    dh = np.linalg.norm(dxy, axis=-1)                              # 与 sim.rx_power 同一算式,保证对角线逐位相同
    d = np.sqrt(dh ** 2 + dz ** 2)
    u = dxy / d[..., None]
    return u, d, dz / d


def spill_matrix(tx_xy: np.ndarray, rx_xy: np.ndarray, nel: int = NEL, eps: float = SPILL_EPS) -> np.ndarray:
    """某一时刻所有设备位置 rx_xy (K,2) → P_spill (N,K,K):[n,k,j] = n 对准 k 时 j 收到的功率(W,含 η)。
    对角线与 sim.rx_power(tx_xy, rx_xy) 逐位相同;目标 k 超扫描角时整行 [n,k,:]=0(不可达目标)。"""
    u, d, cos_t = directions(tx_xy, rx_xy)                       # (N,K,2),(N,K),(N,K)
    friis = sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * math.pi * d)) ** 2 * (cos_t if sim.Q_SCAN == 1.0 else cos_t ** sim.Q_SCAN) * sim.ETA   # (N,K) 对准 j 时 j 的功率(cos^q)
    s = pattern(u[:, None, :, :], u[:, :, None, :], nel)         # (N,K,K): [n,k,j] = s(u_nj; u_nk)
    s[s < eps] = 0.0
    N, K = d.shape
    s[:, np.arange(K), np.arange(K)] = 1.0                       # 对角线精确为 1(闭式在 Δu=0 处也是 1,这里只防浮点)
    P = friis[:, None, :] * s                                     # (N,K,K)
    reach = np.degrees(np.arccos(cos_t)) <= sim.SCAN_MAX_DEG      # (N,K) 目标可达
    P[~reach] = 0.0                                               # 目标不可达 → 该目标整行为 0(含对角线,与 rx_power 同)
    return P


def spill_tensor(tx_xy: np.ndarray, pos: np.ndarray, nel: int = NEL, eps: float = SPILL_EPS) -> np.ndarray:
    """pos (K,T,2) → (N,K,K,T)。只用于小窗口(规划器),全程不要调。"""
    T = pos.shape[1]
    return np.stack([spill_matrix(tx_xy, pos[:, t], nel, eps) for t in range(T)], axis=3)


class SpillTable:
    """按环线弧长预建表(运筹设计评审第 6 条:prob 档每窗稠密算溢出张量太贵):弧长离散到 res 米,表 S[n,a,b] = n 对准弧长格 a 时弧长格 b 收到的功率。
    查表误差来自位置量化(res=0.1 m 时与直接算的相对差 ≲ 波束宽 0.8 m 的 1/8,见自检)。可达性按格点算。"""
    def __init__(self, tx_xy: np.ndarray, nel: int = NEL, eps: float = SPILL_EPS, res: float = 0.1):
        self.res = res
        self.G = int(math.ceil(sim.LOOP_LEN / res))
        xy = sim.arc_to_xy(np.arange(self.G) * res)                 # (G,2)
        self.S = spill_matrix(tx_xy, xy, nel, eps).astype(np.float32)   # (N,G,G)

    def idx(self, arcs: np.ndarray) -> np.ndarray:
        return (np.floor(np.mod(arcs, sim.LOOP_LEN) / self.res + 0.5).astype(int)) % self.G

    def tensor(self, arcs: np.ndarray) -> np.ndarray:
        """arcs (K,T) → (N,K,K,T) float64。"""
        a = self.idx(arcs)                                           # (K,T)
        out = self.S[:, a[:, None, :], a[None, :, :]]                # (N,K,K,T)
        return out.astype(np.float64)


if __name__ == "__main__":        # 自检:闭式 vs 100 元显式求和;对角线 vs rx_power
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
