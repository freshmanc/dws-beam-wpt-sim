"""addendum/add_policies.py —— 预注册补充 E(v1)的调度方法。
写法:逐字复制冻结的 sim_v2/policies.py 里的原函数,再加分支;不改、不替换冻结模块里的任何东西。新加的行都带 “[E]”。
  dws0_e      = dws0      + 门槛 tau(E1)
  greedy_x    = greedy    + 门槛 tau(E1)+ 紧迫度形式/归一(E2)
  soc_rule_x  = soc_rule  + 紧迫指数 q / 归一(E2)
  gpred_x     = greedy_pred,预测量改读缓存 + 指数 a / 紧迫度(E2,§3.7)
  pdws_x      = pdws      + 门槛 tau(E1)+ reset_on_restart / no_drain_off(E3)
缺省参数走原代码分支,排程必须和冻结函数逐位相同(§1.4)。
first:传入 (T,N) 数组时,记下每个时隙开头(e_in=0)每台发射机的首选得分,即各节点得分的最大值(§2.3 定标用)。"""
from __future__ import annotations

import os
import sys

import numpy as np

SIM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim_v2")
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)
import _paths  # noqa: E402,F401
import sim  # noqa: E402
import predict as PR  # noqa: E402
from world import rect_energy  # noqa: E402
from policies import _bhat, _frac, emax_geo, emax_per_node, gain_bounds  # noqa: E402

V_E = 10.0            # §2.3:门槛公式里的 V,三个方法都取 10


def tau_of(gamma, c, inst, dt):
    """τ_m = c·γ·(V/N)·ℓ̄Δt,ℓ̄ = inst.load.mean()(整流重标之后)。γ=0 时返回 0.0。"""
    assert gamma >= 0 and c > 0
    return 0.0 if gamma == 0 else float(c) * float(gamma) * (V_E / inst.N) * float(inst.load.mean()) * dt


def dws0_e(dec, run, spill_aware=True, nl_aware=False, thr_fix=False, nospill_legacy=False, tau=0.0, first=None):
    """spill_aware=False(去溢出):打分只看对准目标,剩余容量也只累加对准目标的能量(审查 L11);
    nospill_legacy=True 时剩余容量照旧累加溢出(前期写法,只为回归)。
    thr_fix:门槛节点下关机节点按充电进度降权;开观测层时用推算的开关机状态(审查 L1),不读真值。"""
    assert tau >= 0.0                                             # [E]
    inst = dec
    assert inst.spill
    T, N, K = inst.T, inst.N, inst.K
    dt, rho, rect = run.dt, run.rho_sw, run.ctx.rect
    assert not (nl_aware and rect is None), "nl_aware 只在非线性整流下有意义"
    obs, tr = run.obs, run.truth
    sched = -np.ones((T, N), dtype=int)
    Q = inst.cap - inst.b0
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        bd = run.belief()
        b = tr.b
        cons = run.cons()
        if inst.on[t]:
            if run.decide_now(t):
                room = inst.cap - bd + cons * dt
                frac = _frac(prev, K, rho)
                e = inst.P[:, :, t] * dt * frac
                L = inst.load * dt
                Qw = Q / L + 0.0
                if thr_fix and tr.node is not None:
                    if obs is None:
                        on_, bon_ = tr.on, tr.b_on
                    elif obs.node is not None:
                        on_, bon_ = obs.on, obs.b_on
                    else:
                        on_, bon_ = np.ones(K, dtype=bool), tr.b_on      # 没有推算开关机时一律当开机(b_on 是已知配置)
                    m = np.where(on_, 1.0, 0.2 + 0.8 * np.minimum(1.0, bd / bon_))
                    Qw = Qw * m
                gain = np.repeat(Qw[None, :], N, axis=0)
                Ps = sim.spill_at(inst, t)
                e3 = Ps * dt * frac[:, :, None]
                if nl_aware:
                    rf3 = Ps / sim.ETA
                    sw = frac < 1.0
                    acc_all = np.zeros(K); acc_nosw = np.zeros(K)
                free = np.ones(N, dtype=bool)
                while free.any():
                    if nl_aware:
                        r = np.maximum(room, 0.0)
                        base = np.minimum(rect_energy(acc_all, acc_nosw, rect, dt, rho), r)
                        new_all = acc_all[None, None, :] + rf3
                        new_nosw = acc_nosw[None, None, :] + np.where(sw[:, :, None], 0.0, rf3)
                        val = ((np.minimum(rect_energy(new_all, new_nosw, rect, dt, rho), r[None, None, :]) - base[None, None, :]) * Qw[None, None, :]).sum(axis=2)
                    elif spill_aware:
                        val = (np.minimum(e3, np.maximum(room - e_in, 0.0)[None, None, :]) * Qw[None, None, :]).sum(axis=2)
                    else:
                        val = gain * np.minimum(e, np.maximum(room - e_in, 0.0)[None, :])
                    if first is not None and free.all():                 # [E] 首选得分(还没有任何指派)
                        first[t] = val.max(axis=1)
                    val[~free] = -1.0
                    n, k = np.unravel_index(np.argmax(val), val.shape)
                    if val[n, k] <= tau:                                  # [E] 原为 <= 0
                        break
                    sched[t, n] = k
                    if nl_aware:
                        acc_all += rf3[n, k]
                        if not sw[n, k]:
                            acc_nosw += rf3[n, k]
                    elif spill_aware or nospill_legacy:
                        e_in += e3[n, k]
                    else:
                        e_in[k] += e[n, k]
                    free[n] = False
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        if obs is None:
            e_hat = np.minimum(e_in, inst.cap - b + cons * dt)
        else:
            e_hat = np.minimum(_bhat(run, inst, t, e_in), inst.cap - obs.be + cons * dt)
        Q = np.maximum(Q + inst.load * dt - e_hat, 0.0)
        _, d = run.step(t, e_in, bool(inst.on[t]))
        if obs is not None:
            Q = np.maximum(Q - d, 0.0)
    return sched


def urgency(form, h, soc, h0=None, p=None, tau_u=None):
    """[E] §3.2 Greedy 的紧迫度。h = 剩余电量还能撑几秒,soc = b/C。"""
    if form == "pow":
        return (1.0 + h / h0) ** (-p)
    if form == "lin":
        return np.maximum(1.0 - soc, 0.001) ** p
    assert form == "exp", form
    return np.exp(-h / tau_u)


def greedy_x(dec, run, spill_aware=False, tau=0.0, first=None, form="pow", h0=1.0, p=1.0, tau_u=None, norm="abs"):
    """spill_aware=True:F1 的 Greedy-S(价值按含溢出的总有效送达算,新加,无旧结果)。"""
    assert tau >= 0.0 and norm in ("abs", "load")                 # [E]
    default_u = form == "pow" and h0 == 1.0 and p == 1.0          # [E] 缺省紧迫度走原式
    inst = dec
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    sched = -np.ones((T, N), dtype=int)
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        bd = run.belief(); cons = run.cons()
        if inst.on[t]:
            if run.decide_now(t):
                if default_u:                                    # [E]
                    w = 1.0 / (bd / inst.load / dt + 1.0)
                else:                                            # [E]
                    w = urgency(form, bd / inst.load / dt, bd / inst.cap, h0, p, tau_u)
                if norm == "load":                               # [E] eff_k/(ℓ_kΔt)
                    w = w / (inst.load * dt)
                room = inst.cap - bd + cons * dt
                frac = _frac(prev, K, rho)
                e = inst.P[:, :, t] * dt * frac
                gain = w[None, :] * np.ones_like(e)
                e3 = sim.spill_at(inst, t) * dt * frac[:, :, None] if spill_aware else None
                free = np.ones(N, dtype=bool)
                while free.any():
                    if spill_aware:
                        val = (np.minimum(e3, np.maximum(room - e_in, 0.0)[None, None, :]) * w[None, None, :]).sum(axis=2)
                    else:
                        val = gain * np.minimum(e, np.maximum(room - e_in, 0.0)[None, :])
                    if first is not None and free.all():                 # [E] 首选得分(还没有任何指派)
                        first[t] = val.max(axis=1)
                    val[~free] = -1.0
                    n, k = np.unravel_index(np.argmax(val), val.shape)
                    if val[n, k] <= tau:                                  # [E] 原为 <= 0
                        break
                    sched[t, n] = k
                    if spill_aware:
                        e_in += e3[n, k]
                    else:
                        e_in[k] += e[n, k]
                    free[n] = False
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched


def soc_rule_x(dec, run, band=0.0, spill_aware=False, q=0, norm="abs"):
    """spill_aware=True:F1 的 SoC-0.2-S(档内按含溢出的总有效送达选目标,新加)。"""
    assert norm in ("abs", "load") and q >= 0 and not (spill_aware and (q or norm != "abs"))   # [E]
    inst = dec
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    sched = -np.ones((T, N), dtype=int)
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        b = run.belief(); cons = run.cons()
        if inst.on[t]:
            if run.decide_now(t):
                soc = b / inst.cap
                room = inst.cap - b + cons * dt
                Pt = inst.P[:, :, t]
                e3 = None
                if spill_aware:
                    e3 = sim.spill_at(inst, t) * dt * _frac(prev, K, rho)[:, :, None]
                for n in range(N):
                    frac_n = np.where((prev[n] == np.arange(K)) | (prev[n] == -2), 1.0, 1.0 - rho)
                    eff = np.minimum(Pt[n] * dt * frac_n, np.maximum(room - e_in, 0.0))
                    cand = eff > 1e-12
                    if not cand.any():
                        continue
                    tier = cand & (soc <= soc[cand].min() + band)
                    if spill_aware:
                        tot = np.minimum(e3[n], np.maximum(room - e_in, 0.0)[None, :]).sum(axis=1)
                        k = int(np.argmax(np.where(tier, tot, -1.0)))
                        sched[t, n] = k
                        e_in += e3[n, k]
                    else:
                        if q == 0 and norm == "abs":
                            k = int(np.argmax(np.where(tier, eff, -1.0)))
                        else:                                    # [E] 档内选 归一后的 eff·max(1−soc,0.001)^q 最大
                            sc = eff if norm == "abs" else eff / (inst.load * dt)
                            if q != 0:
                                sc = sc * np.maximum(1.0 - soc, 0.001) ** q
                            k = int(np.argmax(np.where(tier, sc, -1.0)))
                        sched[t, n] = k
                        e_in[k] += eff[k]
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched


def gpred_x(dec, run, fut_tab, a=1.0, u="U1"):
    """fut_tab (T,K):预测窗 H 对应的缓存预测量 fut(build_fut 生成);停机时隙不读。
    得分 = w_k·(P_nk/fut_k)^a·eff_k。u:U1 (1+h)^−1 现行;U2 (1+h/30)^−1;U3 (1+h/100)^−2;U4 max(1−soc,0.001)。"""
    assert u in ("U1", "U2", "U3", "U4") and a > 0                # [E]
    inst = dec
    assert getattr(inst, "_refined", 1) == 1, "预测贪心不支持 dt=0.5(预测器按 1 s 步长)"
    assert getattr(inst, "stop_mode", "legacy") != "legacy"
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    sched = -np.ones((T, N), dtype=int)
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        bd = run.belief(); cons = run.cons()
        if inst.on[t]:
            if run.decide_now(t):
                fut = fut_tab[t]                                 # [E] 读缓存
                if u == "U1":
                    w = 1.0 / (bd / inst.load / dt + 1.0)
                else:                                            # [E]
                    hh = bd / inst.load / dt
                    w = (1.0 + hh / 30.0) ** (-1.0) if u == "U2" else (1.0 + hh / 100.0) ** (-2.0) if u == "U3" else np.maximum(1.0 - bd / inst.cap, 0.001)
                room = inst.cap - bd + cons * dt
                frac = _frac(prev, K, rho)
                Pnow = inst.P[:, :, t]
                e = Pnow * dt * frac
                if a == 1:
                    gain = w[None, :] * Pnow / np.maximum(fut[None, :], 1e-15)
                else:                                            # [E]
                    gain = w[None, :] * (Pnow / np.maximum(fut[None, :], 1e-15)) ** a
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
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched

# ── 预测量缓存(§3.7)─────────────────────────────────────────────────────────
FUT_HS = (10, 30, 60, 120, 300)


def build_fut(inst, hs, batch=256):
    """每个开机时隙 t、每个节点的 fut:预测窗内“最好的发射机”功率的平均,窗长 h = min(H, T−t)。返回 (len(hs), T, K),停机时隙为 NaN。
    与 greedy_pred 每个时隙单独预测同式:人员/停机预测直接调冻结的 PR._v3_events_mean;位置递推直接调冻结的 sim.conveyor_step,
    只是把多个时隙 t 当作它的 M 个并行样本一起推(逐元素运算,各样本互不影响)。只算一次最长窗,短窗取前 H 秒。"""
    assert getattr(inst, "_refined", 1) == 1 and getattr(inst, "stop_mode", "legacy") != "legacy" and inst.conveyor == "accum"
    hs = [int(h) for h in hs]
    HM = max(hs)
    T, N, K = inst.T, inst.N, inst.K
    out = np.full((len(hs), T, K), np.nan)
    n_dw = int(round(inst.p_stop * sim.dwell_mean(inst)))
    draw = lambda n: np.full(n, n_dw, dtype=int)
    ts_all = np.flatnonzero(inst.on)
    for i0 in range(0, len(ts_all), batch):
        ts = ts_all[i0:i0 + batch]
        M = len(ts)
        avs, prs, w0 = [], np.zeros((M, HM), dtype=bool), np.zeros((K, M), dtype=int)
        for m, t in enumerate(ts):
            av, pres = PR._v3_events_mean(inst, int(t), HM)
            avs.append(av); prs[m] = pres
            w0[:, m] = sim.dwell_wait0_mean(inst, *PR._infer_state(inst, int(t)))[:, 0]
        s = inst.arc[:, ts].astype(float)
        wait = w0.copy()
        arcs = np.empty((M, K, HM))
        for i in range(HM):                                      # 同 PR._run_kernel
            arcs[:, :, i] = s.T
            moving = ~prs[:, i] if inst.line_stop else np.ones(M, dtype=bool)
            s = sim.conveyor_step(s, wait, moving, inst.gap, draw)
        for m, t in enumerate(ts):
            best = (sim.rx_power(inst.tx, sim.arc_to_xy(arcs[m])) * avs[m][:, None, :]).max(axis=0)
            for j, H in enumerate(hs):
                out[j, t] = best[:, :min(H, T - int(t))].copy().mean(axis=1)
    return out


def _greedy_slot_e(inst, t, prev, Wp, room, dt, rho, spill_aware=True, tau=0.0, first=None):
    """spill_aware=False:F1 的“P-DWS 去溢出”(价值只按对准目标算,与 dws0_nospill 同口径;新加)。"""
    N, K = inst.N, inst.K
    sched = -np.ones(N, dtype=int)
    frac = _frac(prev, K, rho)
    e3 = sim.spill_at(inst, t) * dt * frac[:, :, None]
    e = None if spill_aware else inst.P[:, :, t] * dt * frac
    e_in = np.zeros(K)
    free = np.ones(N, dtype=bool)
    while free.any():
        if spill_aware:
            val = (np.minimum(e3, np.maximum(room - e_in, 0.0)[None, None, :]) * Wp[None, None, :]).sum(axis=2)
        else:
            val = Wp[None, :] * np.minimum(e, np.maximum(room - e_in, 0.0)[None, :])
        if first is not None and free.all():                     # [E] 首选得分
            first[t] = val.max(axis=1)
        val[~free] = -1.0
        n, k = np.unravel_index(np.argmax(val), val.shape)
        if val[n, k] <= tau:                                      # [E] 原为 <= 0
            break
        sched[n] = k
        if spill_aware:
            e_in += e3[n, k]
        else:
            e_in[k] += e[n, k]                                   # 去溢出:剩余容量也只算对准目标(审查 L11)
        free[n] = False
    return sched


def pdws_x(dec, run, V=10.0, ct=4.0, f0=0.0, kappa=0.5, ysrc="phys", lam=None, shadow=True, twosided=False, G=0.0, g0=100.0,
         theta="mono", H=3600, omega="lw", kappa0=None, emax_mode="geo", emax_check=False, spill_aware=True, scale_C=False, emax_rect=True,
         diag=None, tau=0.0, first=None, reset_on_restart=False, no_drain_off=False):
    """P-DWS 族。参数:V、ct(c = ct·V/10)、f0、kappa(κ)、ysrc、shadow(影子电量)、twosided(两侧罚)、G(Γ)、g0、theta、H。另有:
    omega="sq"(F2:ω≡1,权重再除以 ℓ);kappa0(给出时 κ=κ0/V,C1 的 V∝C 臂用);λ 缺省取 cfg.lam;
    H、g0 按“秒”给,dt≠1 时换算成时隙数;观测层下 b、e_in 换成调度器的估计值 b̂、ê_标称,门槛模型下剩余容量按 cons 算。
    emax_mode:"geo"(正式默认,不看轨迹的几何上界)/"traj"(旧写法,用到未来位置,只用于回归);emax_check=True 时两者都算并在 diag 报逐节点比值。
    diag:传入 dict 时写入保证检查量(maxZ、viol、θ 范围、B 等,逐运行存档)。"""
    # [E] tau:E1 的门槛。reset_on_restart(E3 (b)):调度器推算节点从关机变为开机时,影子电量改成当时的估计电量 obs.be[k],Z、Y 不动。
    #     no_drain_off(E3 (b′)):推算关机的时隙不从影子电量里扣负载,充入部分照记,Z、Y 不动。
    assert tau >= 0.0
    if reset_on_restart or no_drain_off:
        assert run.obs is not None and run.obs.node is not None and shadow, "重启重置只在“门槛节点 + 推算开关机 + 影子电量”下有定义"
        on_prev = run.obs.on.copy()
    n_reset = 0; n_nodrain = 0
    inst = dec
    ctx = run.ctx
    assert theta in ("mono", "relclip") and omega in ("lw", "sq")
    assert inst.spill and ysrc in ("phys", "shadow") and 0.0 <= f0 <= 1.0 and kappa >= 0.0 and G >= 0.0 and g0 > 0
    lam = ctx.lam if lam is None else lam
    if kappa0 is not None:
        kappa = kappa0 / V
    dt, rho = run.dt, run.rho_sw
    if scale_C:                                                  # 审查 S3 写法 (b):g0、H 按 C/ℓ 相对 300 s 等比换算
        a = float(ctx.cfg["autonomy_s"])                         # 用配置的 C/ℓ(不用 cap/load 现算,免得浮点末位差)
        if a != 300.0:                                           # 默认储能下不做任何运算,与 scale_C=False 逐位相同
            H = H * (a / 300.0); g0 = g0 * (a / 300.0)
    if dt != 1.0:
        H = H / dt; g0 = g0 / dt
    c = ct * V / 10.0
    T, N, K = inst.T, inst.N, inst.K
    L = inst.load * dt
    C = inst.cap
    assert emax_mode in ("geo", "traj")
    gb = gain_bounds(run)
    em = emax_geo(inst, ctx, gain=gb, use_rect=emax_rect) if emax_mode == "geo" else emax_per_node(inst, ctx)
    if diag is not None and emax_check:
        rr = emax_geo(inst, ctx, gain=gb, use_rect=emax_rect) / emax_per_node(inst, ctx)
        diag.update(emax_geo_over_traj_min=float(rr.min()), emax_geo_over_traj_max=float(rr.max()), emax_geo_ge_traj=bool((rr >= 1.0).all()))
    A = V * (1 - lam) / K
    wn = inst.load / inst.load.mean() if omega == "lw" else np.ones(K)
    M = (A + V * lam) / wn + 1.0
    thmax = C + L - em - L * M / c
    th0 = f0 * thmax
    sched = -np.ones((T, N), dtype=int)
    obs = run.obs
    bs = inst.b0.copy()
    Z = np.zeros(K)
    Y = np.zeros(K)
    prev = np.full(N, -2, dtype=int)
    maxZ = 0.0; maxZk = 0.0; viol = 0; viol_phys = 0; npos = 0; thmax_seen = -np.inf; dth = 0.0
    th_min = np.inf; th_lo_k = np.full(K, np.inf); th_dec = 0.0
    e_pas = 0.0; e_tot = 0.0; gap_sum = 0.0; gap_n = 0
    th_old = None
    pos_hold = np.zeros(K, dtype=bool)
    for t in range(T):
        b = run.belief()
        cons = run.cons()
        Lc = cons * dt
        if reset_on_restart or no_drain_off:                     # [E] 时隙开头的推算开关机状态
            on_now = run.obs.on.copy()
            if reset_on_restart:
                rs = on_now & ~on_prev                           # t−1 为假、t 为真(含由上报纠正的情形)
                if rs.any():
                    bs = np.where(rs, run.obs.be, bs); n_reset += int(rs.sum())
            on_prev = on_now
        if theta == "mono":
            th = np.minimum(thmax, th0 + kappa * L * Y)
        else:
            th = np.maximum(0.0, thmax - L * kappa * np.minimum(H, Y.max() - Y))
        if th_old is not None:
            dth = max(dth, float(np.max(np.abs(th - th_old) / L)))
            th_dec = max(th_dec, float(np.max((th_old - th) / L)))
        th_old = th
        thmax_seen = max(thmax_seen, float(np.max((th - thmax) / L)))
        th_min = min(th_min, float(np.min(th / L)))
        th_lo_k = np.minimum(th_lo_k, th)
        e_in = np.zeros(K)
        pos = np.zeros(K, dtype=bool)
        if inst.on[t]:
            bw = bs if shadow else b
            if run.decide_now(t):
                room = C - bw + Lc
                if twosided:
                    W = Z + A / wn + c * (th - bw) / L
                else:
                    W = Z + A / wn - c * np.maximum(bw - th, 0.0) / L
                if G > 0:
                    W = W + G * np.minimum(1.0, np.maximum(th - bw, 0.0) / (g0 * L))
                if omega == "sq":
                    W = W / inst.load
                Wp = np.maximum(W, 0.0)
                pos = W > 0
                npos += int(pos.sum())
                viol += int((pos & (bw > C + L - em + 1e-12)).sum())
                viol_phys += int((pos & (b > C + L - em + 1e-12)).sum())
                sched[t] = _greedy_slot_e(inst, t, prev, Wp, room, dt, rho, spill_aware, tau, first)   # [E]
                pos_hold = pos
            else:
                sched[t] = sched[t - 1]
                pos = pos_hold
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        ei = e_in if obs is None else _bhat(run, inst, t, e_in)    # 方法内部用的送达能量
        e_hat = np.minimum(ei, C - b + Lc)
        if inst.on[t]:
            et = float(e_hat.sum())
            e_tot += et; e_pas += float(e_hat[~pos].sum())
        if shadow:
            s = np.where(pos, np.minimum(ei, C + L - bs), 0.0)
            if no_drain_off:                                     # [E]
                nbs = bs + s - np.where(on_now, L, 0.0); n_nodrain += int((~on_now).sum())
            else:
                nbs = bs + s - L
            bs = np.clip(nbs, 0.0, C)
        else:
            s = e_hat
            nbs = b + ei - L
        z = 1.0 if float((wn * Z).sum()) > V * lam else 0.0
        Z = np.maximum(Z + 1.0 - s / L - z, 0.0)
        maxZ = max(maxZ, float((wn * Z).sum())); maxZk = max(maxZk, float(np.max(Z / (V * lam / wn + 1.0))))
        nb = b + ei - Lc
        short, _ = run.step(t, e_in, bool(inst.on[t]))
        if ysrc == "phys":
            if obs is None:
                Y = Y + short / L
            else:                                                # 推算为关机的时隙按整秒负载记缺电(审查 S1;与结算口径一致)
                Y = Y + (np.maximum(0.0, -nb) + np.where(cons > 0, 0.0, L)) / L
        else:
            Y = Y + np.maximum(0.0, -nbs) / L
        if not shadow:
            bs = run.belief()
        gap_sum += float(np.mean((run.belief() - bs) / C)); gap_n += 1
    if diag is not None:
        B1 = 0.5 * float(np.sum(wn * np.maximum(1.0, em / L) ** 2))
        B2 = 0.5 * c * float(np.sum(wn * (np.maximum(em, L) / L) ** 2))
        B3 = c * float(np.sum(wn * np.maximum(L - th_lo_k, 0.0) / L))
        BG = G * float(np.sum(wn * em / L))
        Bth = 0.0 if theta == "mono" else c * kappa * float(np.sum(wn * (C - th_lo_k) / L))
        B = B1 + B2 + B3 + BG + Bth
        diag.update(maxZ=maxZ, boundZ=V * lam + float(wn.sum()), maxZk=maxZk, boundZk=1.0, viol=viol, viol_phys=viol_phys,
                    npos=npos, th_over=thmax_seen, th_min_over_L=th_min, dth_max=dth, th_dec_max=th_dec,
                    thmax_min_frac=float(np.min(thmax / C)), thmax_nonneg=bool(np.all(thmax >= 0)),
                    th_in_range=bool(th_min >= -1e-12 and thmax_seen <= 1e-9), th_mono=bool(th_dec <= 1e-12),
                    emax_over_L=float(np.max(em / L)), C_over_L_mean=float(np.mean(C / L)),
                    e_pas=e_pas, e_tot=e_tot, pas_frac=e_pas / e_tot if e_tot > 0 else 0.0,
                    shadow_gap_frac=gap_sum / gap_n if gap_n else 0.0,
                    emax_mode=emax_mode, emax_rect=emax_rect, emax_gain=list(gb), scale_C=scale_C, H_eff=H, g0_eff=g0, V=V, c=c, B=B, B_terms=[B1, B2, B3, Bth, BG], theta=theta, G=G, g0=g0, B_over_V=B / V)
        if reset_on_restart or no_drain_off:                     # [E]
            diag.update(n_reset=n_reset, n_nodrain=n_nodrain)
    return sched
