"""sim.py — 工厂受控区(平时无人,偶有人员进入)相控阵时分供电的模拟器。

问题:天花板 N 台相控阵发射器(ET),每时隙每台只对准一台设备(C=1,ITU-R SM.2505
"Successive or sequential reception"),多台对准同一设备时功率相加(HASTE / Sawada 2026)。
K 台设备沿固定传送带环线移动(0.33 m/s,Cisco-Eagle),在工位随机停留。换对象的时隙
损失 ρ_sw 比例的供能(HASTE "switching delay",ρ=1/12)。有人进入时隔离距离内的发射器停机(ITU-R
SM.2505 附录 A1,按区停机;zone=None 为旧口径全场停机)。10-07 起新模型 conveyor="accum"(积放式不可超车)+line_stop(停线)。

评价指标(越小越好,∈[0,1]):
    U_k = 设备 k 的缺电量(负载需要但电池已空、供不上的能量)/ 设备 k 的总负载能量
    J   = (1−λ)·mean_k U_k + λ·max_k U_k,λ = 0.5
    S   = 1 − J(越大越好)

所有方法的调度都过同一个 simulate() 结算,保证口径一致。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ── 物理参数(出处见 README.md)───────────────────────────────────────────────
FIELD = 10.0            # m,ITU-R SM.2505 "Less than 10 m",Sawada 2026 10m×10m
H_TX = 4.6              # m,5.7 GHz 发射机离地高度(ITU-R SM.2505 表 7)
H_RX = 1.0              # m,传送带台面高度【假设】
P_TX = 32.0             # W,5.7 GHz 传导功率(ITU-R SM.2505 表 7)
G_TX = 10 ** (25 / 10)  # 25 dBi(ITU-R SM.2505 表 7)
G_RX = 10 ** (2 / 10)   # 2 dBi【假设】
FREQ = 5.75e9
LAM = 3e8 / FREQ
ETA = 0.5               # 整流效率【假设】
SCAN_MAX_DEG = 60.0     # 相控阵扫描角上限【假设】,超出则不可达;主设定 45°(用 set_phys 改,勿整体替换函数)
Q_SCAN = 1.0            # 扫描损失 cos^q θ 的指数;v3=1,主设定 2(SM.2505 图 9 + 总务省资料 12-4);rx_power 与 beam.spill_matrix 调用时读本全局
SPEED = 0.33            # m/s(Cisco-Eagle 输送机标准速度 65 FPM)
RHO_SW = 1.0 / 12.0     # 换对象损失的时隙比例(HASTE ICPP'18 的 ρ)
DT = 1.0                # s,时隙长度
LAMBDA_FAIR = 0.5
CARRIER_GAP = 0.6       # m,积放式输送线上载具最小间距(600×400 mm 周转箱长边)【假设】,10-07 评审 A 第 4 条后加
# ── 模型 v3(10-09,MODEL_V3_DESIGN.md):人员走动与停机方式、波束溢出 ──
WALK_SPEED = 1.2        # m/s,人员步行速度【典型值;ISO 13855 的 1.6 m/s 为安全距离设计用保守值,作敏感性】
ZONE_W = 4.0            # m,按固定区域停机的条带宽度(沿 x 切条)【假设:护栏门/光幕分区;10-09 运筹评审:5 m 时 N16 远列离阈值仅 0.044 m,4 m 余量约 1 m】
R_OFF = 8.0             # m,停机半径(到发射天线 3D 距离;SM.2505 表 A1-1 K=4 档;10-09 射频评审:全场最坏 0.85 倍限值)
STOP_MODES = ("legacy", "full", "zone", "follow")
Q_COMP = 1.0            # 合规计算用的扫描损失指数(射频设计评审:合规必须按 q=1 报;能量模型也用 cosθ 即 q=1)
_COMPLIANCE = {}


def load_compliance(N: int, q: float = Q_COMP) -> dict:
    """读 compliance.py 离线算出的停机集合(compliance_q{q}.json):zones[z]["off"] 为条带 z 内任意点合规所需关掉的发射器,follow_R 为跟人停半径。"""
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
    """积放式输送线前进 1 s(10-07,评审 A 第 3/4 条:人员进入时连锁停线、设备不能超车)。
    生成器、单点预测器、抽样预测器共用这一个内核,保证预测规则与真实规则一致。
    s, wait:(K,M) 未取模弧长 / 剩余停留秒数(int),M 为并行样本数;moving:(M,) 本秒输送线是否在走;
    draw_dwell(n)->(n,) int 抽停留秒数。设备按初始弧长升序编号,k 的前车是 k+1,K−1 的前车是 0(加一圈)。
    规则:线停 → 全部不动、停留不倒数;线走 → 有剩余停留的倒数不动,否则前进 SPEED·DT,但不得超过前车新位置 − gap
    (前车在工位停留时后车排队);本步越过工位且确实前进了的设备抽新停留。
    K−1 对 0 的约束用 0 的旧位置(0 本步只会向前,所以不会违约,至多保守一步)。返回新 s,wait 原地修改。"""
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

# 传送带环线(蛇形,一圈约 46 m)【假设】
LOOP = np.array([(1, 1), (9, 1), (9, 3.7), (2, 3.7), (2, 6.3), (9, 6.3),
                 (9, 9), (1, 9), (1, 1)], dtype=float)
STATIONS = [(9.0, 2.35), (2.0, 5.0), (9.0, 7.65)]   # 工位(随机停留点)【假设】


def tx_layout(n: int) -> np.ndarray:
    g = int(round(math.sqrt(n)))
    assert g * g == n, "N 取完全平方数(4 或 9)"
    c = (np.arange(g) + 0.5) * FIELD / g
    return np.array([(x, y) for y in c for x in c])


def rx_power(tx_xy: np.ndarray, rx_xy: np.ndarray) -> np.ndarray:
    """Friis + 扫描损失 cosθ,单位 W。tx_xy (N,2),rx_xy (...,2) → (N, ...)。"""
    dz = H_TX - H_RX
    dxy = rx_xy[None, ...] - tx_xy.reshape((-1,) + (1,) * (rx_xy.ndim - 1) + (2,))
    dh = np.linalg.norm(dxy, axis=-1)
    d = np.sqrt(dh ** 2 + dz ** 2)
    cos_t = dz / d
    p = P_TX * G_TX * G_RX * (LAM / (4 * math.pi * d)) ** 2 * (cos_t if Q_SCAN == 1.0 else cos_t ** Q_SCAN) * ETA
    p[np.degrees(np.arccos(cos_t)) > SCAN_MAX_DEG] = 0.0
    return p


# ── 环线几何 ─────────────────────────────────────────────────────────────────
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
    """主设定(10-11,设计评审必修 3):扫描损失指数与扫描上限改模块全局,rx_power / beam.spill_matrix 调用时读取;
    各模块 `from sim import rx_power` 拿到的是同一函数对象,因此全部方法同一物理口径(旧做法整体替换函数会漏掉按值导入者)。"""
    global Q_SCAN, SCAN_MAX_DEG
    Q_SCAN = float(q); SCAN_MAX_DEG = float(scan_max_deg)


def set_line(speed: float = 0.33) -> None:
    """主设定:输送速度(m/s)。v3=0.33(箱式输送机 65 FPM);主设定 0.2(托盘输送系统 6~18 m/min 中值)。"""
    global SPEED
    SPEED = float(speed)


def dwell_raw(mode, dwell_max, takt, jit, rng, n):
    """抽 n 个停留秒数(未乘 p_stop)。uniform:U{0..dwell_max}(v3,随机数调用与旧版逐位相同);
    takt:round(takt·(1+U(-jit,jit)))(主设定,固定节拍加抖动)。"""
    if mode == "uniform":
        return rng.integers(0, int(dwell_max) + 1, n)
    return np.maximum(0, np.round(takt * (1.0 + rng.uniform(-jit, jit, n)))).astype(int)


def dwell_mean(inst) -> float:
    return inst.dwell_max / 2.0 if getattr(inst, "dwell_mode", "uniform") == "uniform" else float(inst.takt_s)


def dwell_wait0_mean(inst, tau, dwelling, arrived):
    """单点预测器的初始剩余停留 (K,1) int:刚越过工位 → round(p·E[d]);已停 tau 步 → 条件期望剩余;其余 0。
    uniform 时与 v3 表达式逐位相同。"""
    p = inst.p_stop
    if getattr(inst, "dwell_mode", "uniform") == "uniform":
        DW = inst.dwell_max
        return np.where(arrived, np.round(p * DW / 2.0), np.where(dwelling, np.maximum(0, np.round((DW - tau) / 2.0)), 0)).astype(int)[:, None]
    tk, j = float(inst.takt_s), float(inst.takt_jit)
    lo = np.maximum(-j, (tau - 0.5) / tk - 1.0)                        # 已停 tau 秒:d ≥ tau(与 uniform 分支同口径)的条件下 u ~ U(lo, j)
    rem = np.where(lo < j, np.round(tk * (1.0 + (lo + j) / 2.0)) - tau, 0)
    return np.where(arrived, np.round(p * tk), np.where(dwelling, np.maximum(0, rem), 0)).astype(int)[:, None]


def dwell_rem_draw(inst, rng, tau_k, M):
    """抽样预测器:已停 tau_k 秒的设备剩余停留 (M,)。uniform 与 v3 同一调用。"""
    if getattr(inst, "dwell_mode", "uniform") == "uniform":
        return rng.integers(0, max(int(inst.dwell_max) - tau_k, 0) + 1, M)
    tk, j = float(inst.takt_s), float(inst.takt_jit)
    lo = max(-j, (tau_k - 0.5) / tk - 1.0)                 # d ≥ tau_k
    if lo >= j:
        return np.zeros(M, dtype=int)
    d = np.round(tk * (1.0 + rng.uniform(lo, j, M))).astype(int)
    return np.maximum(0, d - tau_k)


def dwell_draw_inst(inst, rng, n):
    return dwell_raw(getattr(inst, "dwell_mode", "uniform"), inst.dwell_max, getattr(inst, "takt_s", None), getattr(inst, "takt_jit", None), rng, n)


def set_scale(c: float, station_density: bool = False, station_mult: int = 1) -> None:
    """规模扩展测试用:场地、环线、工位等比放大 c 倍(发射器按网格铺满新场地)。c=1 为原设定。

    station_density=True(10-06 起正式实验用):把 c=1 的 3 个工位排布(按环线比例位置)沿放大后的
    环线重复 floor(c+0.5) 次,工位密度与排布形状与 c=1 基本一致(c=2.5 时密度为 c=1 的 1.2 倍)。
    False 为旧行为(始终 3 个工位)。
    """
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
        frac = STATION_ARCS / LOOP_LEN                                   # c=1 排布的比例位置
        STATION_ARCS = np.sort(np.concatenate([(frac + i) / n_rep for i in range(n_rep)])) * LOOP_LEN
        STATIONS = [tuple(xy) for xy in arc_to_xy(STATION_ARCS)]
    if station_mult != 1:                                                # 主设定(10-11 定):工位加密,相邻工位弧长中点各插 station_mult−1 个
        assert station_mult >= 1
        a = np.sort(STATION_ARCS); nxt = np.append(a[1:], a[0] + LOOP_LEN)
        extra = [a + (nxt - a) * i / station_mult for i in range(1, station_mult)]
        STATION_ARCS = np.sort(np.mod(np.concatenate([a] + extra), LOOP_LEN))
        STATIONS = [tuple(xy) for xy in arc_to_xy(STATION_ARCS)]


# ── 人员进入与停机(10-07 定)──────────────────────────────────────────
# 进入频率默认每 900 s(15 min)一次:ISO 13849-1(经 IFA Report 2/2017e 转述)以「每 15 分钟一次」为
# 频繁/不频繁进入的分界,受控区「平时无人」最多允许到这个频率,取它作对方法最不利的默认值;
# 正式实验另扫每 30/60/120 min。总务省报告:2.4/5.7 GHz beam WPT 按「無人時の送信」设计。
# 停机时长:Prombanpong 等, IJIMT 4(1) 2013 自动点焊传送线实测平均停 110 s,原文按几何分布建模
# (原文未说明是否有人进入,作代理参数)。旧代理频率「每 690 s」按 ISO 属频繁进入,不再作默认。
OUTAGE_RATE_DEFAULT = 1 / 1800      # 10-07 晚定:正式默认 30 min 一次(敏感性扫 15/60/120 min);1/900 为上午的旧默认
OUTAGE_LEN_DEFAULT = ("geom", 110.0)
T_DEFAULT = 3600          # 10-07:仿真 1 h(平均约 4 次进入,初始电量只占全程需求约 5%);600 s 太短


def draw_outage_len(rng, spec) -> float:
    """按 spec 抽一次停机时长(秒)。(lo,hi) → U(lo,hi)(旧口径,抽取方式不变);("geom",m) → 几何分布 {1,2,...},均值 m。"""
    if spec[0] == "geom":
        return float(rng.geometric(1.0 / spec[1]))
    return rng.uniform(spec[0], spec[1])


def outage_mean(spec) -> float:
    return float(spec[1]) if spec[0] == "geom" else (spec[0] + spec[1]) / 2.0


def zone_off(tx: np.ndarray, xy, zone: float, person_h: float = 1.7) -> np.ndarray:
    """人站在 xy 时,到发射天线(离地 H_TX)距离 < zone 的发射器(bool,N)。"""
    dh = np.linalg.norm(tx - np.asarray(xy)[None, :], axis=1)
    return np.sqrt(dh ** 2 + (H_TX - person_h) ** 2) < zone


@dataclass
class Instance:
    N: int
    K: int
    T: int
    tx: np.ndarray        # (N,2)
    pos: np.ndarray       # (K,T,2) 真实位置
    P: np.ndarray         # (N,K,T) W,对准时的收到功率
    load: np.ndarray      # (K,) W
    cap: np.ndarray       # (K,) J
    b0: np.ndarray        # (K,) J
    on: np.ndarray        # (T,) bool,False=有人进入停机
    rho: float
    arc: np.ndarray = None   # (K,T) 真实弧长(未取模),供「只知路线」的规划器做预测
    dwell_max: float = 30.0  # 工位停留上限(已知分布 U{0..dwell_max}),预测器用
    outage_rate: float = 1 / 300      # 有人进入的泊松到达率(已知),概率预测器用
    outage_len: tuple = (10, 60)      # 停机时长分布(已知):(lo,hi)=U(lo,hi) 秒;("geom",均值)=几何分布(10-07 新实验用 OUTAGE_LEN_DEFAULT;make_instance 默认值仍为旧值以保证旧脚本复现,新脚本须显式传参)
    supply_ratio: float = None        # 总负载 / 物理供能上界(每台每个开机时隙都打最大功率),10-06 起记录
    calib: str = "legacy"             # 负载标定方式:legacy=rho×N×环线平均功率(含够不着的点) / phys=rho×物理供能上界
    zone: float = None                # 10-07 按区停机:人周围 zone 米(到发射天线的距离)内的发射器停,None=旧口径全场停
    avail: np.ndarray = None          # (N,T) bool,发射器 n 在 t 是否可发(按区停机时;P 已按它置零)
    events: list = None               # 每次人员进入 (起 s, 止 s, 人的位置 x, y);调度器只知道 t0 前已开始的事件的起点与位置
    person_xy: np.ndarray = None      # 人员进入时可能站的位置(工位),预测器抽样用
    person_h: float = 1.7             # 人体高度(m),用于算到发射天线的距离
    conveyor: str = "legacy"          # 10-07:"legacy"=可穿越、停留独立;"accum"=积放式不可超车(conveyor_step 内核)
    line_stop: bool = False           # 10-07:人员进入时输送线连锁停线(设备不动、停留不倒数、照常耗电)
    present: np.ndarray = None        # (T,) bool,人员是否在场(有事件进行中);调度器可观测(人体检测)
    gap: float = 0.0                  # 积放式最小间距 m
    supply_ratio_open: float = None   # 总负载 / 不扣停机的物理供能上界(=论文里的供需比 ρ,评审 A 第 2 条)
    p_stop: float = 1.0               # 10-07 晚:设备经过工位时停下来加工的概率(积放式模型用,legacy 恒 1);预测器已知
    # ── 模型 v3(10-09)──
    spill: bool = False               # True:结算与规划用波束溢出矩阵(beam.spill_matrix);False:只有对准设备收到功率(v2 口径)
    nel: int = 10                     # 阵列每边元数(beam.NEL)
    spill_eps: float = 0.01           # 溢出稀疏化阈值(beam.SPILL_EPS)
    stop_mode: str = "legacy"         # legacy(人瞬现工位、半径 zone、不走动)/ full(人在场全停)/ zone(按条带停)/ follow(跟人停)
    r_off: float = R_OFF              # 几何口径的停机半径(comp=None 时用;正式口径见 comp)
    comp: dict = None                 # 合规停机表(sim.load_compliance):zones[z].off、follow_R、q
    zone_w: float = ZONE_W            # zone 模式条带宽
    entrance: tuple = None            # 入口 xy
    person_pos: np.ndarray = None     # (T,2) 人员位置(不在场为 nan;多人重叠取最后进入者,avail 已按并集算)
    person_events: list = None        # 每次进入 dict(t_in, t_arrive, t_leave, t_out, sx, sy):入口→工位→入口
    supply_ratio_spill: float = None  # 总负载 / 含溢出的物理供能上界(只作报告;负载标定仍按对准功率上界)
    # ── 模型 主设定(10-11)──
    dwell_mode: str = "uniform"        # uniform(v3:U{0..dwell_max})/ takt(固定节拍 takt_s·(1±jit))
    takt_s: float = None
    takt_jit: float = None
    q_scan: float = 1.0               # 生成实例时的物理口径(simulate 断言与全局一致)
    scan_max: float = 60.0
    speed: float = 0.33
    person_dest: str = "station"     # 人员目的地:station(v3)/ line(主设定,沿线均匀)


def make_instance(N: int, K: int, T: int, rho: float, seed: int,
                  autonomy_s: float = 300.0, dwell_max_s: float = 30.0,
                  outage_rate_per_s: float = 1 / 300, outage_len=(10, 60),
                  calib: str = "legacy", zone: float = None, person_h: float = 1.7,
                  conveyor: str = "legacy", line_stop: bool = False, gap_m: float = CARRIER_GAP,
                  p_stop: float = 1.0, stop_mode: str = "legacy", r_off: float = R_OFF, zone_w: float = ZONE_W,
                  spill: bool = False, nel: int = 10, spill_eps: float = 0.01, comp_table=None,
                  dwell_mode: str = "uniform", takt_s: float = None, takt_jit: float = 0.25, person_dest: str = "station", off_expect=None) -> Instance:
    """calib="legacy":rho = 总负载 / (N × 单台发射器对环线上随机点的平均收到功率)。10-06 评审指出这里
    把够不着的点(功率 0)也算进平均,rho=1 远非供需平衡,旧实验实际 总负载/物理供能上界 = 1.5~3.0。
    calib="phys"(10-06 起正式用):rho = 总负载 / 物理供能上界,上界 = Σ_t on_t · Σ_n max_k P[n,k,t] · DT
    (每台发射机每个开机时隙都打它能打到的最大功率,不计切换和充满)。两种方式都记录 supply_ratio。

    zone(10-07,按区停机):ITU-R SM.2505 附录 A1 表 A1.1,5.7 GHz 受控环境为满足日本电波防护指针所需的
    隔离距离:不计反射 4.00 m、计地面反射(K=2.56)6.40 m、K=4 8.00 m、再加 6 dB 12.80/16.00 m。
    人员进入时站在某个工位(随机均匀选,假设:维修、清卡料多在工位),到天线距离 < zone 的发射器停机,
    其余照常。停机在模型里表示为该发射器的 P 置零(simulate/optimal/贪心已把 P=0 当空闲且恢复后付切换)。
    全场 on 恒为 True。zone=None 为旧口径(全场同停),随机数抽取顺序与旧版完全相同。"""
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

    # 移动:匀速沿环线,经过工位时停留 U(0, dwell_max) 秒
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
                # 本步跨过工位(考虑绕圈)
                lap = math.floor(s / LOOP_LEN)
                for base in (lap * LOOP_LEN + sa, (lap + 1) * LOOP_LEN + sa):
                    if s < base <= s_new and (j, round(base, 3)) not in passed:
                        passed.add((j, round(base, 3)))
                        wait = int(rng.integers(0, int(dwell_max_s) + 1))
            s = s_new
    P = rx_power(tx, pos)                                     # (N,K,T)

    # 负载按紧张度标定(随机数抽取顺序与旧版相同,保证 legacy 逐位复现)
    ring = arc_to_xy(np.linspace(0, LOOP_LEN, 2000, endpoint=False))
    p_bar = rx_power(tx, ring).mean()                         # 单台对随机点的平均功率
    w = rng.uniform(0.5, 1.5, K)
    load = rho * N * p_bar * w / w.sum()
    cap = load * autonomy_s
    b0_frac = rng.uniform(0.3, 0.9, K)

    # 有人进入:泊松到达,停机时长按 outage_len
    on = np.ones(T, dtype=bool)
    avail, events, person_xy = None, None, None
    if zone is not None:
        avail = np.ones((N, T), dtype=bool)
        events = []
        person_xy = arc_to_xy(np.asarray(STATION_ARCS, dtype=float))
        rng_st = np.random.default_rng((seed, 1))   # 评审 10-07:选工位用独立随机流,各 zone 与全场停机共用同一组到达与时长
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
    supply_open = float(P.max(axis=1).sum() * DT)                 # 不扣任何停机的物理供能上界(J)
    if zone is not None:
        P = P * avail[:, None, :]

    supply_ub = float((P.max(axis=1) * on[None, :]).sum() * DT)   # 物理供能上界(J),扣除停机
    if calib == "phys_open":       # 评审 10-07:负载按不扣停机的上界标定,扫隔离距离/停机频率时负载不变,可比较停机本身的代价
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
    """10-07 新模型:积放式输送线(不可超车、前车停留后车排队)+ 人员进入时连锁停线(line_stop)。
    随机流:停机到达与时长用独立流 (seed,2)(先于移动生成,移动要用到停线信息),工位选择 (seed,1)(与旧版同),
    移动用主流 seed,负载权重与初始电量比例用独立流 (seed,3)(评审 10-07:移动抽数次数随停线变化,放主流会让 line_stop 真假不配对)。
    同 seed 下不同 zone 共用同一组到达/时长/工位与轨迹;line_stop 真假共用初始位置、停机事件、负载与初始电量。
    初始位置:K 台按最小间距 gap 均匀随机摆放(排序后编号,k+1 在 k 前方)。
    p_stop:经过工位时以概率 p_stop 停下加工(停留 U{0..dwell_max}),否则直接通过(评审 10-07:p_stop=1 时 K=20 对 3 个工位
    利用率 >1,设备大半时间排队;按积放线设计惯例把利用率压到 0.7 左右)。"""
    assert person_dest in ("station", "line") and (person_dest == "station" or stop_mode != "legacy"), (person_dest, stop_mode)
    assert dwell_mode in ("uniform", "takt") and (dwell_mode == "uniform" or takt_s is not None), (dwell_mode, takt_s)
    assert calib in ("phys", "phys_open", "phys_open_spill", "phys_open_spill_net"), "accum 模型只支持物理标定"
    assert calib not in ("phys_open_spill", "phys_open_spill_net") or spill, "phys_open_spill(_net) 须 spill=True"
    assert (calib == "phys_open_spill_net") == (off_expect is not None), "phys_open_spill_net 须且只须给 off_expect(off_expect.load 读取)"
    assert K * gap_m < LOOP_LEN, (K, gap_m, LOOP_LEN)
    assert stop_mode in STOP_MODES, stop_mode
    # ── 人员进入(先生成) ──
    rng_out = np.random.default_rng((seed, 2))
    rng_st = np.random.default_rng((seed, 1))
    on = np.ones(T, dtype=bool)
    present = np.zeros(T, dtype=bool)
    avail, events, person_xy = None, [], None
    person_pos, person_events, exy = None, None, None
    comp = None
    if stop_mode != "legacy":                                  # 模型 v3:人从入口走到工位、停留、走回;按 stop_mode 停机
        assert zone is None or zone == r_off, "v3 停机方式用 r_off,不再用 zone 参数"
        zone = None
        if comp_table != "geom":                                   # 正式口径:合规表;"geom" 为几何半径对照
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
            xy = draw_person_dest(person_dest, person_xy, rng_st)            # station 时与 legacy 同一随机流、同一抽法:各停机方式共用到达/时长/工位
            t_arr, t_lv, t_out = person_path(float(t), float(L), xy, exy)
            ev = dict(t_in=float(t), t_arrive=t_arr, t_leave=t_lv, t_out=t_out, sx=float(xy[0]), sy=float(xy[1]))
            a, b = int(t), int(min(T, np.ceil(t_out)))              # 10-09 代码评审第 3 条:出门前不足 1 s 也保护(ceil)
            present[a:b] = True
            events.append((float(t), float(t_out), float(xy[0]), float(xy[1])))
            ev["a"] = a; ev["xy"] = np.zeros((b - a, 2))             # 该人逐秒位置(可观测:多人时各自跟踪)
            for s in range(a, b):
                p0 = person_xy_at(ev, float(s), exy); p1 = person_xy_at(ev, min(float(s + 1), t_out), exy)   # 秒内起止位置并集(评审第 3 条)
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
    if stop_mode == "full":                                    # 全停:等价于 on=False(v2 的 zone=None 口径),avail 也同步为全 0 便于统一处理
        on = on & ~present
    moving = ~present if line_stop else np.ones(T, dtype=bool)
    # ── 移动(积放式内核,M=1) ──
    base = np.sort(rng.uniform(0, LOOP_LEN - K * gap_m, K))
    s_cur = (base + np.arange(K) * gap_m)[:, None]            # (K,1)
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
    P = rx_power(tx, pos)                                     # (N,K,T)
    rng_ld = np.random.default_rng((seed, 3))
    w = rng_ld.uniform(0.5, 1.5, K)
    b0_frac = rng_ld.uniform(0.3, 0.9, K)
    supply_open = float(P.max(axis=1).sum() * DT)              # 负载标定一律按对准功率上界(v2 定义;射频设计评审:溢出开关共用同一负载,便于比较)
    supply_open_spill = None
    if spill:                                                 # v3:另记含溢出的上界(每台发射器每秒「总送达能量」最大的目标),只作报告
        import beam
        mx = np.stack([beam.spill_matrix(tx, pos[:, t], nel, spill_eps).sum(axis=2).max(axis=1) for t in range(T)], axis=1)
        supply_open_spill = float(mx.sum() * DT)
        if calib == "phys_open_spill_net":                    # 10-12 J1:按发射器扣预期停机秒占比(已知进入过程的期望,与本实例实际停机无关)
            oe = np.asarray(off_expect, dtype=float); assert oe.shape == (N,) and ((oe >= 0) & (oe < 1)).all(), oe
            supply_open_spill_net = float((mx.sum(axis=1) * (1.0 - oe)).sum() * DT)
    if avail is not None:
        P = P * avail[:, None, :]
    supply_ub = float((P.max(axis=1) * on[None, :]).sum() * DT)
    # 10-09 下午:calib="phys_open_spill" 按含溢出的真实供能上界标定(论文主口径的 ρ);"phys_open" 按对准功率上界(v2 口径,溢出开关对照用)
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


# ── 模型 v3:人员走动与停机方式 ─────────────────────────────────────────────
def draw_person_dest(person_dest, person_xy, rng) -> np.ndarray:
    """人员进入的目的地。station(v3):在工位里均匀抽一个(与旧版同一随机调用);
    line(主设定,10-11 定 A):在整条环线弧长上均匀抽一点(补料、清卡料、维护可发生在沿线任何位置;
    避免工位加密后某工位贴近入口导致约 1/6 的进入只走 1 m)。生成器与预测器共用本函数。"""
    if person_dest == "station":
        return person_xy[int(rng.integers(0, len(person_xy)))]
    assert person_dest == "line", person_dest
    return arc_to_xy(np.asarray(rng.uniform(0.0, LOOP_LEN)))


def entrance_xy() -> np.ndarray:
    return np.array([0.0, FIELD / 2.0])


def person_path(t_in: float, L: float, sxy: np.ndarray, exy: np.ndarray, walk: float = WALK_SPEED):
    """入口 exy 直线走到工位 sxy,停留 L 秒,直线走回。返回 (t_arrive, t_leave, t_out)。"""
    d = float(np.linalg.norm(sxy - exy))
    t_arrive = t_in + d / walk
    t_leave = t_arrive + L
    return t_arrive, t_leave, t_leave + d / walk


def person_xy_at(ev: dict, t: float, exy: np.ndarray) -> np.ndarray:
    """事件 ev 在时刻 t 的人员位置(t 在 [t_in,t_out) 内)。"""
    s = np.array([ev["sx"], ev["sy"]])
    if t < ev["t_arrive"]:
        f = min(max((t - ev["t_in"]) / max(ev["t_arrive"] - ev["t_in"], 1e-9), 0.0), 1.0); return exy + f * (s - exy)
    if t < ev["t_leave"]:
        return s
    f = min(max((t - ev["t_leave"]) / max(ev["t_out"] - ev["t_leave"], 1e-9), 0.0), 1.0); return s + f * (exy - s)


def zone_index(x: float, zone_w: float = ZONE_W) -> int:
    return int(min(max(np.floor(x / zone_w), 0), int(np.ceil(FIELD / zone_w)) - 1))


def stop_off(tx: np.ndarray, xy, stop_mode: str, r_off: float = R_OFF, zone_w: float = ZONE_W, person_h: float = 1.7, comp: dict = None) -> np.ndarray:
    """人在 xy 时按 stop_mode 停掉的发射器(bool,N)。full:全停;
    comp 给出时(10-09 起正式口径,compliance.py 离线算):zone 用条带的合规停机集合,follow 用合规半径 comp["follow_R"];
    comp=None 时退回几何口径(follow:3D 距离 < r_off;zone:到条带最近点 3D 距离 < r_off),只作对照。"""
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
    dx = np.maximum(np.maximum(x0 - tx[:, 0], tx[:, 0] - x1), 0.0)       # 条带覆盖全部 y,故只有 x 向距离
    return np.sqrt(dx ** 2 + (H_TX - person_h) ** 2) < r_off


def spill_at(inst: "Instance", t: int) -> np.ndarray:
    """时刻 t 的溢出矩阵 (N,K,K)(已含按区停机:停机发射器整块为 0)。"""
    import beam
    P = beam.spill_matrix(inst.tx, inst.pos[:, t], inst.nel, inst.spill_eps)
    if inst.avail is not None:
        P = P * inst.avail[:, t][:, None, None]
    return P


def energy_in(inst: "Instance", t: int, row: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """时隙 t 按指派 row(已过 effective_row)各设备收到的能量 (K,)。切换折扣 frac_n 作用于发射器 n 送出的全部能量(含溢出)。
    spill=False 时与旧式逐项累加逐位相同(同一算式、同一累加顺序)。"""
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


# ── 统一结算 ─────────────────────────────────────────────────────────────────
def effective_row(inst: Instance, row: np.ndarray, t: int) -> np.ndarray:
    """10-06 评审修:瞄准够不着(P=0)的设备按空闲处理(物理上相控阵不能跟踪扫描范围外的设备,
    旧口径允许这样做来省下一时隙的切换损失,影响 ~1e-5)。"""
    row = row.copy()
    k = np.clip(row, 0, inst.K - 1)
    row[(row >= 0) & (inst.P[np.arange(inst.N), k, t] <= 0)] = -1
    return row


def simulate(inst: Instance, sched: np.ndarray, legacy: bool = False, T_score: int | None = None) -> dict:
    """sched (T,N) int,-1 = 不发。返回指标。停机时隙强制不发。
    T_score(10-08 评审 B):只在前 T_score 个时隙结算(实例跑 T=3910、结算 3600,消除「规划器知道终点把电池放空」的终点效应);None=全程。

    切换口径(与 methods.optimal 一致):本时隙目标 ≠ prev 就付 ρ_sw(从空闲开始也付)。
    每台发射器第一个开机时隙免付(prev=-2)。
    legacy=False(10-06 评审修,默认):停机时隙把 prev 重置为 -1(停机 10~60 s 后设备已走 3~20 m,
    须重新信道训练,见 SCENARIO G 项);瞄准 P=0 的设备按空闲处理。
    legacy=True:旧口径(停机不更新 prev,允许瞄准 P=0),用于逐位复现 10-06 前的结果。"""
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
