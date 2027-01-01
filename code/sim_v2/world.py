"""sim_v2/world.py —— 真实世界(结算)与调度器看到的世界(决策视图)。

一个实例分成两份:
- inst(真值):真实位置、真实负载/储能,结算一律用它;
- dec (决策视图):调度器看到的东西。默认就是 inst 的浅拷贝;开位置误差时 arc/pos/P 换成带误差的值(误差加在沿线弧长上),开 eps_sched 时溢出阈值换掉。
  所有调度方法只读 dec,不读 inst。

真值推进器 Truth(每个方法一次运行一份):
- 能量:线性(原式,逐位不变)/ 非线性整流/ 收端增益失配 / 阵列阵元误差 / 位置误差导致的指向偏差 / 结算溢出阈值;
- 节点:理想节点(原式)/ 启动门槛 + 重启能耗(充到 max(开机门槛, 重启能耗) 才开机并扣重启能耗,电量不会被扣成负数);
- 上报:按周期(相位随机)尝试上报,已断电、关机或电量不足一次上报(b<e_rep)的节点报不出来;每次尝试扣 e_rep 焦耳;
- 指标:J、U 向量;断电按三种口径各记一套(主口径“该秒缺电 > 需求 50%”、另报“整秒全缺”、旧口径“有缺电”只为回归):
  断电段数、最长连续断电、丢失数据量(= 采样率 × (断电秒 + 门槛模型下掉电时丢掉的未上报缓存))。
同一个 Truth 既给闭环方法逐秒用(Run),也给 settle() 按排程重放结算;两者结果在 run.py 里逐位比对(live/replay 一致性检查)。

随机数流(全部独立,开一个开关不改变别的随机数):
  实例生成   :frozen/sim.make_instance 原有各流(seed、(seed,1)、(seed,2)、(seed,3))
  观测       :(seed, 77)          先抽上报相位;rng="shared" 时再一次预抽 (K, 上报次数) 的丢包均匀数与噪声正态数(各方法共用);
                                  rng="seq" 时按实际上报依次抽(只为回归)
  收端增益   :(seed, 88, N)
  位置误差   :(seed, 101, N)      一次抽出 (K,T) 标准正态;托盘移动的秒用新值,停住的秒沿用上一读数
  阵列误差   :(seed, 102, N)      一次抽出相位、幅度、失效三组 (N,nel,nel),不论哪项为 0 都照抽
  莱斯衰落   :(seed, 103, N)      每台发射机 64 径的入射角与初相,一次抽出;各方法共用
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

import _paths  # noqa: F401  (把 frozen/ 放进 sys.path)
import sim
import beam

from config import rect_params

RNG_TAGS = dict(obs=77, gerr=88, pos=101, arr=102, fade=103)


# ── 运行上下文 ─────────────────────────────────────────────────────────────────
@dataclasses.dataclass
class Ctx:
    dt: float          # 物理时隙长度 s(1 或 0.5)
    hold: int          # 决策周期(物理时隙数):dt=2/5 时为 2/5,其余 1
    rho_sw: float      # 切换损失占一个物理时隙的比例:(1/12 s)/dt
    T_score: int       # 结算时隙数
    rect: dict | None  # 整流曲线参数
    lam: float
    seed: int
    cfg: dict


# ── 整流 ───────────────────────────────────────────────────────────────────────
def rect_out(p_rf: np.ndarray, r: dict) -> np.ndarray:
    """整流输出功率(W)。p_rf 输入射频功率(W)。与前期写法同式。"""
    p = np.maximum(p_rf, 0.0)
    out = np.zeros_like(p)
    m = p > 0
    dbm = 10.0 * np.log10(p[m] / 1e-3)
    eta = r["eta_max"] / (1.0 + np.exp(-r["s"] * (dbm - r["p_half_dbm"])))
    out[m] = np.minimum(p[m] * eta, r["m_w"])
    return out


def rect_energy(rf_all, rf_nosw, r, dt, rho_sw):
    """一个时隙内存入前的能量:dt·[ρ_sw·f(不换对象的) + (1−ρ_sw)·f(全部)]。"""
    return dt * (rho_sw * rect_out(rf_nosw, r) + (1.0 - rho_sw) * rect_out(rf_all, r))


def rescale_for_rect(inst, kw0, r):
    """非线性整流下按同一 ρ_net 重标负载(与前期写法逐行同式):
    r = 非线性含溢出净供能上界 / 线性的;load、cap、b0 同乘 r。用实例生成时的溢出阈值(0.01),与 eps_sched 无关。"""
    import off_expect as OE
    T = inst.T
    oe = np.asarray(OE.load(inst.N, inst.K, T, kw0), dtype=float)
    lin = 0.0; nl = 0.0
    for t in range(T):
        S = beam.spill_matrix(inst.tx, inst.pos[:, t], inst.nel, inst.spill_eps)
        lin += float((S.sum(axis=2).max(axis=1) * (1.0 - oe)).sum())
        E = rect_out(S / sim.ETA, r).sum(axis=2).max(axis=1)
        nl += float((E * (1.0 - oe)).sum())
    lin *= sim.DT; nl *= sim.DT
    chk = abs(inst.load.sum() * sim.DT * T / lin - inst.rho) / inst.rho
    s = nl / lin
    inst.load = inst.load * s; inst.cap = inst.cap * s; inst.b0 = inst.b0 * s
    return s, chk


# ── 实例变换 ───────────────────────────────────────────────────────────────────
def refine_half(inst):
    """dt=0.5:把 1 s 实例细化到半秒。位置/弧长取相邻两秒的中点(按弧长插值再换算 xy,拐角处也在环线上),
    可发/人员在场按所在整秒复制,P 按新位置重算并乘可发。负载、储能、初始电量不变(单位 W、J)。"""
    T = inst.T
    arc = inst.arc
    a2 = np.empty((inst.K, 2 * T))
    a2[:, 0::2] = arc
    a2[:, 1:-1:2] = 0.5 * (arc[:, :-1] + arc[:, 1:])
    a2[:, -1] = arc[:, -1]
    pos2 = sim.arc_to_xy(a2)
    avail2 = None if inst.avail is None else np.repeat(inst.avail, 2, axis=1)
    on2 = np.repeat(inst.on, 2)
    P2 = sim.rx_power(inst.tx, pos2)
    if avail2 is not None:
        P2 = P2 * avail2[:, None, :]
    pres2 = None if inst.present is None else np.repeat(inst.present, 2)
    out = dataclasses.replace(inst, T=2 * T, pos=pos2, arc=a2, P=P2, avail=avail2, on=on2, present=pres2)
    out._refined = 2
    return out


def noisy_arc(inst, sigma, seed):
    """带误差的沿线弧长 (K,T):真实弧长 + σ·z,z 在托盘移动的秒(真实弧长有变化)重抽,停住的秒沿用上一读数。
    这样“停住”在带误差的读数里仍表现为读数不变(预测器靠它判断停留),误差量级只由 σ 决定。"""
    z = np.random.default_rng((int(seed), RNG_TAGS["pos"], inst.N)).standard_normal(inst.arc.shape)
    K, T = inst.arc.shape
    moved = np.ones((K, T), dtype=bool)
    moved[:, 1:] = inst.arc[:, 1:] != inst.arc[:, :-1]
    idx = np.where(moved, np.arange(T)[None, :], 0)
    idx = np.maximum.accumulate(idx, axis=1)                   # 最近一次移动的秒
    zz = np.take_along_axis(z, idx, axis=1)
    return inst.arc + sigma * zz


def decision_view(inst, cfg, seed):
    """调度器看到的实例。默认 = inst 的浅拷贝(数组共享,逐位相同)。
    pos_sigma>0:弧长、二维位置、对准功率都换成由带误差弧长算出的值;Fluid 的格位、预测器(greedy_pred、HASTE)读的也是它。"""
    dec = dataclasses.replace(inst, spill_eps=float(cfg["eps_sched"]))
    sig = float(cfg["pos_sigma"])
    if sig > 0:
        arc = noisy_arc(inst, sig, seed)
        pos = sim.arc_to_xy(arc)
        P = sim.rx_power(inst.tx, pos)
        if inst.avail is not None:
            P = P * inst.avail[:, None, :]
        dec = dataclasses.replace(dec, arc=arc, pos=pos, P=P)
    if hasattr(inst, "_refined"):
        dec._refined = inst._refined
    return dec


def _lognorm_mean(sigma_db, power=True):
    """10^(σ_dB·z/10)(功率)的解析均值 exp((σ ln10/10)²/2),用来把增益失配/阵元幅度误差归一到均值 1。"""
    a = sigma_db * math.log(10.0) / 10.0
    return math.exp(0.5 * a * a)


def element_weights(cfg, seed, N, nel):
    """阵元复权重 (N,nel,nel):幅度 10^(N(0,amp_db)/20)/√E[·²](功率均值归一为 1)、相位 N(0,phase_deg)、以 fail 比例置 0。理想阵列返回 None。"""
    a = cfg["arr"]
    if a is None:
        return None
    rng = np.random.default_rng((int(seed), RNG_TAGS["arr"], N))
    zph = rng.standard_normal((N, nel, nel))
    zam = rng.standard_normal((N, nel, nel))
    uf = rng.random((N, nel, nel))
    ph = np.radians(float(a.get("phase_deg", 0.0))) * zph
    adb = float(a.get("amp_db", 0.0))
    amp = 10.0 ** (adb * zam / 20.0) / math.sqrt(_lognorm_mean(adb))
    alive = uf >= float(a.get("fail", 0.0))
    return amp * np.exp(1j * ph) * alive


def array_gain_bound(W):
    """阵元误差下方向图(按理想阵列 nel⁴ 归一)的上界:|Σ w_e e^{jφ}|² ≤ (Σ|w_e|)²(三角不等式),逐发射机取,返回 (N,)。"""
    nel = W.shape[1]
    return (np.abs(W).sum(axis=(1, 2)) / float(nel) ** 2) ** 2


def pattern_err(u, u0, W):
    """带阵元误差的归一化功率方向图 |Σ w_e e^{jπ(m_x Δu_x + m_y Δu_y)}|²/nel⁴(元间距 λ/2,理想阵列时等于 beam.pattern)。
    u (K,K,2)、u0 (K,K,2) 同形,W (nel,nel)。"""
    nel = W.shape[0]
    m = np.arange(nel) - (nel - 1) / 2.0
    du = u - u0
    ax = np.exp(1j * math.pi * du[..., 0:1] * m)          # (...,nel)
    ay = np.exp(1j * math.pi * du[..., 1:2] * m)
    af = np.einsum("...x,xy,...y->...", ax, W, ay)
    return (af.real ** 2 + af.imag ** 2) / float(nel) ** 4


def spill_general(tx, rx_true, aim_xy, nel, eps, W=None):
    """一般溢出矩阵 (N,K,K):[n,k,j] = n 按“调度器以为的 k 的位置”aim_xy[k] 指向时,真实位置 rx_true[j] 收到的功率(含 η)。
    aim_xy == rx_true 且 W=None 时与 beam.spill_matrix 数值相同(对角线由闭式取 1)。目标是否可达按指向方向判(超扫描角整行为 0)。"""
    u_t, d_t, cos_t = beam.directions(tx, rx_true)
    u_a, _, cos_a = beam.directions(tx, aim_xy)
    friis = sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * math.pi * d_t)) ** 2 * (cos_t if sim.Q_SCAN == 1.0 else cos_t ** sim.Q_SCAN) * sim.ETA
    N, K = d_t.shape
    if W is None:
        s = beam.pattern(u_t[:, None, :, :], u_a[:, :, None, :], nel)
    else:
        s = np.empty((N, K, K))
        UT = np.broadcast_to(u_t[:, None, :, :], (N, K, K, 2))
        UA = np.broadcast_to(u_a[:, :, None, :], (N, K, K, 2))
        for n in range(N):
            s[n] = pattern_err(UT[n], UA[n], W[n])
    s[s < eps] = 0.0
    P = friis[:, None, :] * s
    reach = np.degrees(np.arccos(cos_a)) <= sim.SCAN_MAX_DEG
    P[~reach] = 0.0
    return P


# ── 时变莱斯衰落 ───────────────────────────────────────────────────────────────
FADE_PATHS = 64
FADE_PTS = 10           # 一个时隙内沿走过的弧段取的等距点数


def fade_gain(inst, cfg, seed):
    """时变莱斯衰落的功率增益 F (N,K,T):F[n,j,t] 乘在发射机 n 到节点 j 的射频功率上(目标链路和溢出链路都乘)。
    每台发射机沿环线弧长有一张空间衰落图 h_n(s) = √(K/(K+1)) + √(1/(K+1))·g_n(s),g_n 是单位功率复高斯,
    用 64 径正弦和(Clarke 模型)生成:g_n(s) = Σ_m e^{j(2π s cos α_m/λ_c + φ_m)}/√64,空间自相关 J0(2πΔs/λ_c);
    网格步长 λ_c/10。节点在一个时隙走过的弧段上取 10 个等距点的 |h_n|² 平均;停住时取当前点。均值 E|h|² = 1。
    只依赖实例的真实弧长与 (seed,103,N) 流,各方法共用;结果缓存在实例上。"""
    key = ("_fade", float(cfg["fade"]["K_db"]))
    if key in inst.__dict__:
        return inst.__dict__[key]
    Kl = 10 ** (float(cfg["fade"]["K_db"]) / 10.0)
    lam_c = sim.LAM
    rng = np.random.default_rng((int(seed), RNG_TAGS["fade"], inst.N))
    alpha = rng.uniform(0.0, 2 * math.pi, (inst.N, FADE_PATHS))
    phi = rng.uniform(0.0, 2 * math.pi, (inst.N, FADE_PATHS))
    step = lam_c / 10.0
    G = int(math.ceil(sim.LOOP_LEN / step))
    sg = np.arange(G) * step
    los = math.sqrt(Kl / (Kl + 1.0)); sca = math.sqrt(1.0 / (Kl + 1.0))
    H2 = np.empty((inst.N, G))
    kk = 2 * math.pi / lam_c
    for n in range(inst.N):
        ph = kk * np.outer(sg, np.cos(alpha[n])) + phi[n][None, :]
        g = np.exp(1j * ph).sum(axis=1) / math.sqrt(FADE_PATHS)
        h = los + sca * g
        H2[n] = h.real ** 2 + h.imag ** 2
    arc = np.mod(inst.arc, sim.LOOP_LEN)
    K, T = arc.shape
    a1 = np.empty_like(inst.arc)
    a1[:, :-1] = inst.arc[:, 1:]
    a1[:, -1] = inst.arc[:, -1]
    fr = (np.arange(FADE_PTS) + 0.5) / FADE_PTS
    pts = inst.arc[:, :, None] + (a1 - inst.arc)[:, :, None] * fr[None, None, :]     # (K,T,P);停住时全部等于当前点
    idx = (np.floor(np.mod(pts, sim.LOOP_LEN) / step + 0.5).astype(int)) % G
    F = np.empty((inst.N, K, T))
    for n in range(inst.N):
        F[n] = H2[n][idx].mean(axis=2)
    inst.__dict__[key] = F
    return F


# ── 真值推进 ───────────────────────────────────────────────────────────────────
class _Dead:
    """一种断电口径下的计数器:断电秒、连续断电、断电段数。"""

    def __init__(self, K):
        self.slots = np.zeros(K); self.run = np.zeros(K, dtype=int); self.longest = np.zeros(K, dtype=int)
        self.episodes = np.zeros(K, dtype=int); self.was = np.zeros(K, dtype=bool)

    def add(self, dead_now):
        self.slots += dead_now
        self.run = np.where(dead_now, self.run + 1, 0)
        self.longest = np.maximum(self.longest, self.run)
        self.episodes += dead_now & ~self.was
        self.was = dead_now


def gerr_draw(cfg, seed, N, K):
    """收端增益失配(线性倍数,(K,))。rf_mean1:按解析均值归一;out_raw:不归一(只为回归)。"""
    if cfg["gerr_db"] <= 0:
        return None
    g = np.random.default_rng((int(seed), RNG_TAGS["gerr"], N)).normal(0.0, float(cfg["gerr_db"]), K)
    g = 10 ** (g / 10.0)
    if cfg["gerr_mode"] == "rf_mean1":
        g = g / _lognorm_mean(float(cfg["gerr_db"]))
    return g


def _zero_acc(K):
    return dict(e_in=np.zeros(K), used=np.zeros(K), over=np.zeros(K), rst=np.zeros(K), rep=np.zeros(K))


class Truth:
    """真实电量与节点状态。由闭环方法逐秒驱动(prev 用方法自己的),或由 settle 按排程重放(prev 用 simulate 口径)。"""

    def __init__(self, inst, dec, ctx: Ctx):
        self.inst, self.dec, self.ctx = inst, dec, ctx
        cfg = ctx.cfg
        K = inst.K
        self.b = inst.b0.copy()
        self.gerr = gerr_draw(cfg, ctx.seed, inst.N, K)
        self.g_rf = self.gerr is not None and cfg["gerr_mode"] == "rf_mean1"   # 乘在射频输入上
        self.eps_settle = float(cfg["eps_settle"] if cfg["eps_settle"] is not None else cfg["eps_sched"])
        self.W = element_weights(cfg, ctx.seed, inst.N, inst.nel)
        self.general = (cfg["pos_sigma"] > 0) or (self.W is not None)
        self.same_model = (not self.general) and self.eps_settle == float(cfg["eps_sched"])
        self.F = fade_gain(inst, cfg, ctx.seed) if cfg["fade"] is not None else None
        self.acc = _zero_acc(K)                            # 能量账:存入、负载实际用掉、溢出浪费、重启、上报(核能量守恒用)
        # 节点
        self.node = cfg["node"]
        if self.node is not None:
            self.on = np.ones(K, dtype=bool)
            self.b_on = self.node["h_on"] * inst.cap
            e_rst = self.node["e_rst_s"] * inst.load
            assert (e_rst <= inst.cap * (1 + 1e-9)).all(), "重启能耗不得超过储能"
            self.e_rst = np.minimum(e_rst, inst.cap)             # 等于储能时(如重新入网 300 s = C/ℓ)消去浮点末位差;小于储能时不变
            self.b_go = np.maximum(self.b_on, self.e_rst)        # 实际开机条件:电量够开机门槛、也够付重启能耗(e_rst ≤ b_on 时就是 b_on)
        self.n_restart = 0
        # 上报(相位与 Observer 同一流的第一次抽取)
        o = cfg["obs"]
        self.rep = o is not None
        if self.rep:
            self.period = max(1, int(round(o["period"] / ctx.dt)))
            rng = np.random.default_rng((int(ctx.seed), RNG_TAGS["obs"]))
            self.phase = rng.integers(0, self.period, K) if self.period > 1 else np.zeros(K, dtype=int)
            self.e_rep = float(o.get("e_rep", 0.0))
        self.buf = np.zeros(K)                             # 自上次上报尝试/重启以来缓存的样本(时隙数)
        # 指标:三种断电口径
        self.unmet = np.zeros(K)
        self.d_any, self.d50, self.dfull = _Dead(K), _Dead(K), _Dead(K)
        self.lost_buf = np.zeros(K); self.n_attempt = 0; self.e_rep_used = 0.0; self.n_brown = 0
        self.e_deliv = 0.0
        self.t_done = -1

    # 能量 ------------------------------------------------------------------
    def spill_true(self, t):
        inst = self.inst
        if not self.general:
            P = beam.spill_matrix(inst.tx, inst.pos[:, t], inst.nel, self.eps_settle)
        else:
            cache = inst.__dict__.setdefault("_truth_cache", {})
            key = (t, self.eps_settle, id(self.dec))
            if key in cache:
                return cache[key].astype(np.float64)
            P = spill_general(inst.tx, inst.pos[:, t], self.dec.pos[:, t], inst.nel, self.eps_settle, self.W)
        if inst.avail is not None:
            P = P * inst.avail[:, t][:, None, None]
        if self.general and self.W is not None:
            inst._truth_cache[key] = P.astype(np.float32)
            return inst._truth_cache[key].astype(np.float64)
        return P

    def _energy(self, Ps, row, prev, g=None):
        """g:乘在射频输入上的收端增益(rf_mean1 口径);线性整流时乘在哪都一样。"""
        ctx = self.ctx
        K = self.inst.K
        if ctx.rect is None:
            e_in = np.zeros(K)
            for n in range(self.inst.N):
                k = row[n]
                if k < 0:
                    continue
                frac = 1.0 if (prev[n] == k or prev[n] == -2) else 1.0 - ctx.rho_sw
                e_in += Ps[n, k] * ctx.dt * frac
            return e_in if g is None else e_in * g
        rf = Ps / sim.ETA
        rf_all = np.zeros(K); rf_nosw = np.zeros(K)
        for n in range(self.inst.N):
            k = row[n]
            if k < 0:
                continue
            rf_all += rf[n, k]
            if prev[n] == k or prev[n] == -2:
                rf_nosw += rf[n, k]
        if g is not None:
            rf_all = rf_all * g; rf_nosw = rf_nosw * g
        return rect_energy(rf_all, rf_nosw, ctx.rect, ctx.dt, ctx.rho_sw)

    def energy(self, t, row_eff, prev, want_nom=False):
        """返回 (真实存入前能量, 调度器标称模型算的能量或 None)。row_eff 已过 effective_row。
        标称模型 = 决策视图的溢出(带误差位置、调度 ε)、理想阵列、无增益失配、无衰落、已知整流曲线。"""
        Ps = self.spill_true(t)
        e0 = self._energy(Ps, row_eff, prev)
        e_nom = None
        if want_nom:
            e_nom = e0 if self.same_model else self._energy(sim.spill_at(self.dec, t), row_eff, prev)
        if self.F is not None:                                     # 衰落乘在射频功率上(目标与溢出链路都乘)
            Ps = Ps * self.F[:, None, :, t]
            if self.gerr is None:
                return self._energy(Ps, row_eff, prev), e_nom
            e0 = self._energy(Ps, row_eff, prev)
        if self.gerr is None:
            e = e0
        elif self.g_rf:
            e = self._energy(Ps, row_eff, prev, self.gerr)
        else:
            e = e0 * self.gerr                                     # out_raw 口径:乘在整流输出上
        return e, e_nom

    # 推进 ------------------------------------------------------------------
    def cons(self):
        """本时隙耗电功率(关机节点为 0)。"""
        return self.inst.load if self.node is None else self.inst.load * self.on

    def step(self, t, e_in):
        """第 t 时隙结算:更新电量、节点状态、指标,处理 t+1 时刻的上报尝试。
        返回 (short (K,), attempt (K,) bool 或 None, meas (K,) 上报时刻的测量电量)。"""
        inst, ctx = self.inst, self.ctx
        Ld = inst.load * ctx.dt
        A = self.acc
        A["e_in"] += e_in
        if self.node is None:
            nb = self.b + e_in - inst.load * ctx.dt
            short = np.maximum(0.0, -nb)
            dead_now = short > 1e-12
            self.b = np.clip(nb, 0.0, inst.cap)
            brown = restart = None
            sampled = np.ones(inst.K, dtype=bool)
            A["used"] += inst.load * ctx.dt - short
            A["over"] += np.maximum(0.0, nb - inst.cap)
        else:
            b = self.b
            nb_on = b + e_in - inst.load * ctx.dt
            short_on = np.maximum(0.0, -nb_on)
            b_off = np.minimum(b + e_in, inst.cap)
            new_b = np.where(self.on, np.clip(nb_on, 0.0, inst.cap), b_off)
            short = np.where(self.on, short_on, inst.load * ctx.dt)
            dead_now = np.where(self.on, short_on > 1e-12, True)
            brown = self.on & (nb_on < 0)
            sampled = self.on & ~brown                             # 本秒在线且整秒供上:样本进缓存
            restart = (~self.on) & (b_off >= self.b_go)
            new_b = np.where(restart, new_b - self.e_rst, new_b)
            A["used"] += np.where(self.on, inst.load * ctx.dt - short_on, 0.0)
            A["over"] += np.where(self.on, np.maximum(0.0, nb_on - inst.cap), np.maximum(0.0, b + e_in - inst.cap))
            A["rst"] += np.where(restart, self.e_rst, 0.0)
            self.n_restart += int(restart.sum()) if t < ctx.T_score else 0
            self.on = (self.on & ~brown) | restart
            self.b = new_b
        # 缓存(只在有上报时有意义):掉电丢掉缓存;重启从 0 开始
        if self.rep and self.node is not None:
            lost = np.where(brown, self.buf, 0.0)
            self.buf = np.where(sampled, self.buf + 1, self.buf)
            self.buf = np.where(brown | restart, 0.0, self.buf)
        else:
            lost = None
        if t < ctx.T_score:
            self.unmet += short
            self.d_any.add(dead_now)                               # 旧口径:有缺电即断电(只为回归)
            self.d50.add(short > 0.5 * Ld)                         # 主口径:缺电超过需求一半
            self.dfull.add(short >= Ld * (1.0 - 1e-9))             # 整秒全缺
            self.e_deliv += float(np.sum(e_in))
            if brown is not None and brown.any():
                self.n_brown += int(brown.sum())
            if lost is not None:
                self.lost_buf += lost
        attempt = meas = None
        if self.rep:
            tg = t + 1
            due = ((tg - self.phase) % self.period) == 0
            alive = np.ones(inst.K, dtype=bool) if self.node is None else self.on
            attempt = due & alive & (self.b > 0.0) & (self.b >= self.e_rep)     # 电量不够一次上报就报不出来(e_rep=0 时即 b>0)
            meas = self.b.copy()
            if attempt.any():
                self.buf = np.where(attempt, 0.0, self.buf)
                if self.e_rep > 0:
                    use = np.where(attempt, self.e_rep, 0.0)
                    self.b = self.b - use
                    A["rep"] += use
                    if t < ctx.T_score:
                        self.e_rep_used += float(use.sum())
                if t < ctx.T_score:
                    self.n_attempt += int(attempt.sum())
        self.t_done = t
        return short, attempt, meas

    def energy_residual(self):
        """能量守恒残差(相对):max_k |b_end − (b0 + 存入 − 负载用掉 − 溢出 − 重启 − 上报)| / C_k。应 ≈ 1e-12 量级。"""
        A = self.acc
        r = self.b - (self.inst.b0 + A["e_in"] - A["used"] - A["over"] - A["rst"] - A["rep"])
        return float(np.max(np.abs(r) / self.inst.cap))

    def result(self):
        inst, ctx = self.inst, self.ctx
        Ts = ctx.T_score
        assert self.t_done >= Ts - 1, (self.t_done, Ts)
        demand = inst.load * ctx.dt * Ts
        U = self.unmet / demand
        lam = ctx.lam
        J = (1 - lam) * U.mean() + lam * U.max()
        rate = float(ctx.cfg["data_rate_hz"])
        out = dict(J=float(J), S=float(1 - J), U_mean=float(U.mean()), U_max=float(U.max()),
                   dead_frac=float(self.d_any.slots.mean() / Ts), end_soc=float((self.b / inst.cap).mean()),
                   # 旧口径(有缺电即断电),只为回归
                   ep_mean=float(self.d_any.episodes.mean()), ep_max=float(self.d_any.episodes.max()),
                   longest_mean=float(self.d_any.longest.mean()), longest_max=float(self.d_any.longest.max()),
                   restarts=(None if self.node is None else int(self.n_restart)),
                   brownouts=(None if self.node is None else int(self.n_brown)),
                   lost_buf_mean=float(rate * self.lost_buf.mean() * ctx.dt),
                   rep_attempts=(None if not self.rep else int(self.n_attempt)), e_rep_used=(None if not self.rep else self.e_rep_used),
                   e_deliv=self.e_deliv, ebal_resid=self.energy_residual(), U=[float(x) for x in U])
        for tag, d in (("50", self.d50), ("full", self.dfull)):     # 主口径 50、另报 full
            lost = rate * ctx.dt * (d.slots + self.lost_buf)
            out.update({f"ep{tag}_mean": float(d.episodes.mean()), f"ep{tag}_max": float(d.episodes.max()),
                        f"longest{tag}_s_mean": float(d.longest.mean() * ctx.dt), f"longest{tag}_s_max": float(d.longest.max() * ctx.dt),
                        f"dead{tag}_s_mean": float(d.slots.mean() * ctx.dt),
                        f"lost{tag}_mean": float(lost.mean()), f"lost{tag}_max": float(lost.max())})
        return out


def j_from_U(U, lam):
    U = np.asarray(U, dtype=float)
    return float((1 - lam) * U.mean() + lam * U.max())


# ── 观测层──────────────────────────
class Observer:
    """节点 k 每 period 秒(相位随机)尝试报一次电量;报告值 = 真值 + N(0,(noise·C)²) 截到 [0,C];以 loss 概率丢;
    尝试由 Truth 决定(已断电/关机/电量不够一次上报报不出来,尝试即扣 e_rep);delay 秒后到达调度器。
    估计 mode="dr" 航位推算 b̂ ← clip(b̂ + ê_标称 − c·dt);"hold" 只按负载外推。报告到达时把 b̂ 重置为报告值减去该次上报能耗,
    再把生成之后的各秒按同一规则补推(含之后计划的上报能耗)。
    dr_node=True(门槛模型下):航位推算同时按门槛规则推算节点开关机(on 为推算的开机状态),c = 负载×推算开机状态。初始电量视为已知。
    rng="shared":丢包与噪声按 (节点, 第几次上报) 预抽,各方法拿到同一组随机数;"seq":按实际上报依次抽(只为回归)。"""

    def __init__(self, inst, cfg, ctx: Ctx):
        o = cfg["obs"]
        self.inst, self.ctx = inst, ctx
        self.mode = o["mode"]
        self.period = max(1, int(round(o["period"] / ctx.dt)))
        self.delay = int(round(o["delay"] / ctx.dt))
        self.loss, self.noise = float(o["loss"]), float(o["noise"])
        self.rng = np.random.default_rng((int(ctx.seed), RNG_TAGS["obs"]))
        self.phase = self.rng.integers(0, self.period, inst.K) if self.period > 1 else np.zeros(inst.K, dtype=int)
        self.shared = o.get("rng", "shared") == "shared"
        if self.shared:
            nr = inst.T // self.period + 2
            self.U_loss = self.rng.random((inst.K, nr))
            self.Z_noise = self.rng.standard_normal((inst.K, nr))
        self.be = inst.b0.copy()
        self.he, self.hc, self.hr = [], [], []
        self.pending = []
        self.n_rep = self.n_lost = self.n_dead = 0
        self.node = cfg["node"] if o.get("dr_node", False) else None
        self.e_rep = float(o.get("e_rep", 0.0))
        if self.node is not None:
            self.on = np.ones(inst.K, dtype=bool)
            self.b_on = self.node["h_on"] * inst.cap
            self.e_rst = np.minimum(self.node["e_rst_s"] * inst.load, inst.cap)
            self.b_go = np.maximum(self.b_on, self.e_rst)

    def cons(self):
        return self.inst.load if self.node is None else self.inst.load * self.on

    def _prop(self, be, e, c):
        dt = self.ctx.dt
        if self.mode == "dr":
            return np.clip(be + e - c * dt, 0.0, self.inst.cap)
        return np.clip(be - c * dt, 0.0, self.inst.cap)

    def after_step(self, t, attempt, meas, e_nom):
        """第 t 时隙结束后调用。返回 b̂ 因报告产生的修正量 (K,)。"""
        inst = self.inst
        dt = self.ctx.dt
        c = self.cons()
        self.he.append(e_nom.copy()); self.hc.append(np.array(c, dtype=float).copy())
        if self.node is None:
            self.be = self._prop(self.be, e_nom, c)
        else:                                                   # 推算门槛节点
            e = e_nom if self.mode == "dr" else 0.0
            nb_on = self.be + e - inst.load * dt
            b_off = np.minimum(self.be + e, inst.cap)
            new_b = np.where(self.on, np.clip(nb_on, 0.0, inst.cap), b_off)
            brown = self.on & (nb_on < 0)
            restart = (~self.on) & (b_off >= self.b_go)
            new_b = np.where(restart, new_b - self.e_rst, new_b)
            self.on = (self.on & ~brown) | restart
            self.be = new_b
        tg = t + 1
        due = ((tg - self.phase) % self.period) == 0
        rep_use = np.zeros(inst.K)
        if self.e_rep > 0:                                      # 调度器知道上报计划:按推算电量扣上报能量
            exp_att = due & (self.be > 0.0) & (self.be >= self.e_rep) & (self.on if self.node is not None else True)
            rep_use = np.where(exp_att, self.e_rep, 0.0)
            self.be = self.be - rep_use
        self.hr.append(rep_use)
        for k in np.flatnonzero(due):
            if not attempt[k]:
                self.n_dead += 1; continue
            if self.shared:
                j = (tg - int(self.phase[k])) // self.period
                lost = self.loss > 0 and self.U_loss[k, j] < self.loss
                zz = self.Z_noise[k, j]
            else:
                lost = self.loss > 0 and self.rng.random() < self.loss
                zz = None
            if lost:
                self.n_lost += 1; continue
            v = meas[k]
            if self.noise > 0:
                v = min(max(v + self.noise * inst.cap[k] * (zz if zz is not None else self.rng.standard_normal()), 0.0), inst.cap[k])
            self.n_rep += 1
            self.pending.append((tg + self.delay, k, tg, v))
        delta = np.zeros(inst.K)
        keep = []
        for (ta, k, tgen, v) in self.pending:
            if ta > tg:
                keep.append((ta, k, tgen, v)); continue
            x = v - self.hr[tgen - 1][k]                         # 该次上报本身的能耗(e_rep=0 时减 0.0,逐位不变)
            for s in range(tgen, tg):
                if self.mode == "dr":
                    x = min(max(x + self.he[s][k] - self.hc[s][k] * dt, 0.0), inst.cap[k])
                else:
                    x = min(max(x - self.hc[s][k] * dt, 0.0), inst.cap[k])
                x = x - self.hr[s][k]
            delta[k] += x - self.be[k]
            self.be[k] = x
            if self.node is not None and x > 0:
                self.on[k] = True
        self.pending = keep
        return delta


# ── 一次方法运行(闭环方法用)─────────────────────────────────────────────────
class Run:
    """闭环方法的接口:belief() 调度器眼中的电量;cons() 调度器眼中的耗电;energy() 结算本时隙能量;step() 推进。
    obs=None 时 belief 就是真值(与原代码逐位相同)。"""

    def __init__(self, inst, dec, ctx: Ctx):
        self.inst, self.dec, self.ctx = inst, dec, ctx
        self.truth = Truth(inst, dec, ctx)
        self.obs = Observer(inst, ctx.cfg, ctx) if ctx.cfg["obs"] is not None else None
        self.dt = ctx.dt
        self.rho_sw = ctx.rho_sw
        self.e_nom = None
        self.T = dec.T

    def belief(self):
        return self.truth.b if self.obs is None else self.obs.be

    def cons(self):
        return self.truth.cons() if self.obs is None else self.obs.cons()

    def decide_now(self, t):
        """dt=2/5 时只在 t 为决策周期整数倍时重新决策,其余时隙沿用上一时隙的指派。"""
        return self.ctx.hold <= 1 or t % self.ctx.hold == 0

    def energy(self, t, row_raw, prev):
        """方法本时隙的指派 row_raw(未过 effective_row)→ 真实能量;同时备好标称能量(观测层用)。"""
        row = sim.effective_row(self.dec, row_raw, t)
        e, self.e_nom = self.truth.energy(t, row, prev, want_nom=self.obs is not None)
        return e

    def step(self, t, e_in, on_slot=True):
        """推进真值;返回 (short, delta_obs)。e_nom 用本时隙 energy() 备好的(停机时隙为 e_in)。"""
        short, attempt, meas = self.truth.step(t, e_in)
        delta = None
        if self.obs is not None:
            e_nom = self.e_nom if (on_slot and self.e_nom is not None) else e_in
            delta = self.obs.after_step(t, attempt, meas, e_nom)
        self.e_nom = None
        return short, delta


def settle(inst, dec, sched, ctx: Ctx):
    """按排程重放结算(sim.simulate 口径:effective_row、prev=实际指派、停机时隙 prev 置 −1、只结算前 T_score 个时隙)。"""
    tr = Truth(inst, dec, ctx)
    N, K = inst.N, inst.K
    prev = np.full(N, -2, dtype=int)
    for t in range(ctx.T_score):
        e_in = np.zeros(K)
        if inst.on[t]:
            row = sim.effective_row(dec, sched[t], t)
            e_in, _ = tr.energy(t, row, prev)
            prev = row.copy()
        else:
            prev[prev != -2] = -1
        tr.step(t, e_in)
    return tr.result()
