"""sim_v2/policies.py —— 全部调度方法(新写的统一版本)。

每个方法只读决策视图 dec,电量与节点状态通过 world.Run 拿(belief/cons/energy/step)。
默认配置(调度器知道真电量、理想节点、线性整流、dt=1)下,每个方法与原代码排程逐位相同,对应关系:
  dws0          = 前期的缺电加权调度(作 DWS-0 对照),另加 spill_aware/nl_aware/thr_fix 选项
  greedy        = methods.greedy
  greedy_pred   = fast.greedy_pred(v2=True)
  soc0 / soc02  = baselines2.soc_rule(band=0 / 0.2)
  haste_fn1     = baselines3.haste_rolling(weight="need", task="fill")
  xu_all        = baselines3.xu_tusa(request="all")
  sawada_*      = 前期的 Sawada 型改编(rr/mm/mmw)
  fluid(_rs)    = 前期的流体 LP 规则(resolve=False/True)
  pdws 系列     = P-DWS 及其消融(rec_clip、rec_fix、s1_untuned、pdws_nospill、pdws_sq)
新加(没有旧结果可回归,见 S5_代码审查_v1.md):greedy_s / soc02_s / xu_all_s(F1 同信息对照:给基线加溢出感知)、pdws_nospill(F1)、pdws_sq(F2 ω=1)。
停机时隙一律 prev 置 −1(与 simulate 同)。dt≥2 时闭环方法只在决策时刻重算、其余时隙沿用上一指派;开环方法事后按块沿用。
"""
from __future__ import annotations

import numpy as np

import _paths  # noqa: F401
import sim
import predict as PR
from world import rect_energy, rect_out


def _frac(prev, K, rho):
    return np.where((prev[:, None] == np.arange(K)[None, :]) | (prev[:, None] == -2), 1.0, 1.0 - rho)


def _bhat(run, inst, t, e_in):
    """观测层下给方法内部推算用的 e_nom(停机时隙为 e_in)。"""
    return run.e_nom if (inst.on[t] and run.e_nom is not None) else e_in


# ── DWS-0 ─────────────────────────────────────────────────────────────────────
def dws0(dec, run, spill_aware=True, nl_aware=False, thr_fix=False, nospill_legacy=False):
    """spill_aware=False(去溢出):打分只看对准目标,剩余容量也只累加对准目标的能量(审查 L11);
    nospill_legacy=True 时剩余容量照旧累加溢出(前期写法,只为回归)。
    thr_fix:门槛节点下关机节点按充电进度降权;开观测层时用推算的开关机状态(审查 L1),不读真值。"""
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
                    val[~free] = -1.0
                    n, k = np.unravel_index(np.argmax(val), val.shape)
                    if val[n, k] <= 0:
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


# ── 贪心 / 预测贪心 ───────────────────────────────────────────────────────────
def greedy(dec, run, spill_aware=False):
    """spill_aware=True:F1 的 Greedy-S(价值按含溢出的总有效送达算,新加,无旧结果)。"""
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
                w = 1.0 / (bd / inst.load / dt + 1.0)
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
                    val[~free] = -1.0
                    n, k = np.unravel_index(np.argmax(val), val.shape)
                    if val[n, k] <= 0:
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


def greedy_pred(dec, run, H=60):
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
                h = min(H, T - t)
                av, pres = PR._v3_events_mean(inst, t, h)
                Pf = sim.rx_power(inst.tx, sim.arc_to_xy(PR._predict_arcs_accum_pres(inst, t, h, pres))) * av[:, None, :]
                fut = Pf.max(axis=0).mean(axis=1)
                w = 1.0 / (bd / inst.load / dt + 1.0)
                room = inst.cap - bd + cons * dt
                frac = _frac(prev, K, rho)
                Pnow = inst.P[:, :, t]
                e = Pnow * dt * frac
                gain = w[None, :] * Pnow / np.maximum(fut[None, :], 1e-15)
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


# ── 最低电量优先 ───────────────────────────────────────────────────────────────
def soc_rule(dec, run, band=0.0, spill_aware=False):
    """spill_aware=True:F1 的 SoC-0.2-S(档内按含溢出的总有效送达选目标,新加)。"""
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
                        k = int(np.argmax(np.where(tier, eff, -1.0)))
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


# ── HASTE 滚动(C=1)──────────────────────────────────────────────────────────
def _predicted_power(inst, t, H):
    h = min(H, inst.T - t)
    P = sim.rx_power(inst.tx, sim.arc_to_xy(PR._predict_arcs(inst, t, h, fix_arrival=True)))
    if getattr(inst, "stop_mode", "legacy") != "legacy":
        P = P * PR._v3_events_mean(inst, t, h)[0][:, None, :]
    elif inst.zone is not None:
        P = P * PR._zone_avail_mean(inst, t, h)[:, None, :]
    P = P.copy()
    P[:, :, 0] = inst.P[:, :, t]
    return P


def _tabular_greedy_window(P, E, w, prev, rho_aware, dt, rho):
    N, K, h = P.shape
    Einv = np.where(E > 0, 1.0 / np.maximum(E, 1e-12), 0.0)
    acc = np.zeros(K)
    plan = -np.ones((h, N), dtype=int)
    for n in range(N):
        last = prev[n]
        for i in range(h):
            e = P[n, :, i] * dt
            if rho_aware:
                e = e * np.where((last == np.arange(K)) | (last == -2), 1.0, 1.0 - rho)
            u0 = np.minimum(acc * Einv, 1.0); u1 = np.minimum((acc + e) * Einv, 1.0)
            gain = w * (u1 - u0); gain[e <= 0] = -1.0
            k = int(np.argmax(gain))
            if gain[k] <= 0:
                plan[i, n] = -1; last = -1 if last != -2 else -2
            else:
                plan[i, n] = k; acc[k] += e[k]; last = k
    return plan


def haste(dec, run, H=60, rho_aware=False, weight="need", task="fill"):
    inst = dec
    assert getattr(inst, "_refined", 1) == 1, "HASTE 滚动不支持 dt=0.5(预测器按 1 s 步长)"
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    sched = -np.ones((T, N), dtype=int)
    prev = np.full(N, -2, dtype=int)
    for t in range(T):
        e_in = np.zeros(K)
        b = run.belief()
        if inst.on[t]:
            if run.decide_now(t):
                P = _predicted_power(inst, t, H)
                if task == "fill":
                    E = inst.cap - b + inst.load * P.shape[2] * dt
                else:
                    E = inst.load * P.shape[2] * dt
                w = np.ones(K) if weight == "unit" else E.copy()
                plan = _tabular_greedy_window(P, E, w, prev, rho_aware, dt, rho)
                row = plan[0]
                for n in range(N):
                    k = row[n]
                    if k < 0 or inst.P[n, k, t] <= 0:
                        sched[t, n] = -1; continue
                    sched[t, n] = k
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched


# ── Xu 2025 TUSA/DUSA 改编 ─────────────────────────────────────────────────────
def xu_tusa(dec, run, V=10.0, zeta=0.6, delta=0.3, request="all", spill_aware=False):
    """spill_aware=True:F1 的 TUSA-S(能量项按含溢出的、落在请求设备上的总有效送达算,新加)。"""
    inst = dec
    T, N, K = inst.T, inst.N, inst.K
    dt, rho = run.dt, run.rho_sw
    sched = -np.ones((T, N), dtype=int)
    prev = np.full(N, -2, dtype=int); Z = 0.0
    lam = np.full(K, 1.0 / (inst.load.mean() * dt))
    for t in range(T):
        e_in = np.zeros(K)
        b = run.belief(); cons = run.cons()
        if inst.on[t]:
            if run.decide_now(t):
                soc = b / inst.cap
                R = (soc < delta) if request == "thr" else np.ones(K, dtype=bool)
                nR = int(R.sum())
                if nR > 0:
                    room = inst.cap - b + cons * dt
                    E = inst.P[:, :, t] * dt
                    E[:, ~R] = 0.0
                    E3 = None
                    if spill_aware:
                        E3 = sim.spill_at(inst, t) * dt
                        E3 = E3 * R[None, None, :]
                    free = np.ones(N, dtype=bool); served = np.zeros(K, dtype=bool)
                    while free.any():
                        if spill_aware:
                            gain_e = (np.minimum(E3, np.maximum(room - e_in, 0.0)[None, None, :]) * (V * lam)[None, None, :]).sum(axis=2)
                        else:
                            gain_e = np.minimum(E, np.maximum(room - e_in, 0.0)[None, :]) * (V * lam)[None, :]
                        gain_z = (Z / nR) * (~served)[None, :] * (E > 0)
                        val = gain_e + gain_z
                        val[~free] = -np.inf; val[:, ~R] = -np.inf
                        n, k = np.unravel_index(np.argmax(val), val.shape)
                        if not np.isfinite(val[n, k]) or val[n, k] <= 0:
                            break
                        sched[t, n] = k; served[k] = True; free[n] = False
                        if spill_aware:
                            e_in += E3[n, k] * (1.0 if (prev[n] == k or prev[n] == -2) else 1.0 - rho)
                        else:
                            e_in[k] += E[n, k] * (1.0 if (prev[n] == k or prev[n] == -2) else 1.0 - rho)
                    psi = int(served.sum())
                    Z = max(Z + (nR - psi) / nR - (1.0 - zeta), 0.0)
            else:
                sched[t] = sched[t - 1]
            e_in = run.energy(t, sched[t], prev)
            prev = sched[t].copy()
        else:
            prev[prev != -2] = -1
        run.step(t, e_in, bool(inst.on[t]))
    return sched


# ── Sawada 型(开环)────────────────────────────────────────────────────────────
def _clusters(inst, t, reach):
    N, K = inst.N, inst.K
    d = np.linalg.norm(inst.pos[:, t][None] - inst.tx[:, None], axis=-1)
    left = set(range(K)); cl = [[] for _ in range(N)]; n = 0; stall = 0
    while left and stall < N:
        cand = [k for k in left if reach[n, k]]
        if cand:
            k = min(cand, key=lambda k: (d[n, k], k)); cl[n].append(k); left.discard(k); stall = 0
        else:
            stall += 1
        n = (n + 1) % N
    return cl


def _lp_maxmin(S, load, pairs_ok, weighted):
    from scipy.optimize import linprog
    N, K, _ = S.shape
    idx = np.argwhere(pairs_ok); nv = len(idx)
    x = np.zeros((N, K))
    if nv == 0:
        return x
    w = load / load.mean() if weighted else np.ones(K)
    direct = pairs_ok.any(axis=0)
    A, b = [], []
    for j in range(K):
        sup = S[idx[:, 0], idx[:, 1], j]
        if not sup.any():
            continue
        sc = 1.0 / max(sup.max(), 1e-30)
        if direct[j]:
            row = np.zeros(nv + 1 + K); row[:nv] = -sup * sc; row[nv] = w[j] * sc; A.append(row); b.append(0.0)
        row = np.zeros(nv + 1 + K); row[:nv] = -sup * sc; row[nv + 1 + j] = w[j] * sc; A.append(row); b.append(0.0)
    for n in range(N):
        row = np.zeros(nv + 1 + K); row[:nv] = (idx[:, 0] == n); A.append(row); b.append(1.0)
    c = np.zeros(nv + 1 + K); c[nv] = -1.0; c[nv + 1:] = -1e-3
    r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, None)] * (nv + 1) + [(0, None)] * K, method="highs")
    if r.status == 0:
        x[idx[:, 0], idx[:, 1]] = r.x[:nv]
    return x


def sawada(dec, mode="rr", frame=10):
    import beam
    inst = dec
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    for f0 in range(0, T, frame):
        reach = inst.P[:, :, f0] > 0
        cl = _clusters(inst, f0, reach)
        if mode == "rr":
            for n in range(N):
                m = cl[n]
                if not m:
                    continue
                L = min(frame, T - f0); base, extra = divmod(L, len(m))
                rot = (f0 // frame) % len(m); order = m[rot:] + m[:rot]
                t = f0
                for i, k in enumerate(order):
                    dur = base + (i < extra)
                    sched[t:t + dur, n] = k; t += dur
        else:
            S = beam.spill_matrix(inst.tx, inst.pos[:, f0], inst.nel, inst.spill_eps) if inst.spill else None
            if S is None:
                S = np.zeros((N, K, K)); S[:, np.arange(K), np.arange(K)] = inst.P[:, :, f0]
            ok = np.zeros((N, K), bool)
            for n in range(N):
                ok[n, cl[n]] = True
            ok &= reach
            x = _lp_maxmin(S, inst.load, ok, weighted=(mode == "mmw"))
            L = min(frame, T - f0)
            for n in range(N):
                cred = np.zeros(K); cur = -1
                for t in range(f0, f0 + L):
                    cred += x[n]
                    if x[n].sum() <= 1e-9:
                        break
                    k = int(np.argmax(cred))
                    if cur >= 0 and cred[cur] >= cred[k] - 1.0:
                        k = cur
                    sched[t, n] = k; cred[k] -= 1.0; cur = k
    if inst.avail is not None:
        sched[~inst.avail.T] = -1
    return sched


# ── 流体 LP + 欠账(开环)────────────────────────────────────────────────────────
CELL = 0.5
N_OCC = 4
_OCC_FIELDS = ("dwell_mode", "takt_s", "takt_jit", "dwell_max", "p_stop", "conveyor", "line_stop", "stop_mode",
               "outage_rate", "outage_len", "q_scan", "scan_max", "speed", "person_dest")
OCC_CACHE = None        # 占用估计落盘缓存目录(run.py 设置;None 时不缓存)


def _cells(arc, cell=CELL):
    return np.floor(np.mod(arc, sim.LOOP_LEN) / cell).astype(int)


def _estimate_occ(inst, make_kw, seed, n_inst, cell):
    C = int(np.ceil(sim.LOOP_LEN / cell))
    occ = np.zeros((inst.K, C)); a = np.zeros(inst.N)
    kw = dict(make_kw); kw["spill"] = False
    if kw.get("calib") == "phys_open_spill":
        kw["calib"] = "phys_open"
    for i in range(n_inst):
        ins = sim.make_instance(inst.N, inst.K, inst.T, 1.0, 7_000_000 + 1000 * seed + i, **kw)
        for f in _OCC_FIELDS:
            assert getattr(ins, f) == getattr(inst, f), ("estimate_occ 参数与实例不一致", f, getattr(ins, f), getattr(inst, f))
        cc = _cells(ins.arc, cell)
        for k in range(inst.K):
            occ[k] += np.bincount(cc[k], minlength=C) / inst.T
        a += ins.avail.mean(axis=1) if ins.avail is not None else 1.0
    return occ / n_inst, a / n_inst


def estimate_occ(inst, make_kw, seed, n_inst=N_OCC, cell=CELL):
    """用独立随机流(种子 7_000_000+1000·seed+i,i<n_inst)生成同参数实例,估各托盘在各格的时间占比 occ[k,c] 与发射机期望可用率 a_n。
    inst 须是未细化的 1 s 实例;占用估计用 ρ=1 生成,与实例的 ρ 无关。缺省 (n_inst=4, cell=0.5) 时与原式逐行相同。
    OCC_CACHE 非空时按 (N, K, sc, T, seed, n_inst, cell, 生成参数与环线几何的 sha1) 落盘缓存,跨 job 复用;命中与否结果逐位相同。"""
    if OCC_CACHE is None:
        return _estimate_occ(inst, make_kw, seed, n_inst, cell)
    import hashlib, json, os
    sig = json.dumps(dict(kw={k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(make_kw.items())
                              if isinstance(v, (int, float, str, bool, tuple, list, type(None)))},
                          loop=round(float(sim.LOOP_LEN), 9), field=float(sim.FIELD), stations=[round(float(x), 9) for x in sim.STATION_ARCS],
                          N=inst.N, K=inst.K, T=inst.T, seed=int(seed), n=int(n_inst), cell=float(cell)), sort_keys=True)
    h = hashlib.sha1(sig.encode()).hexdigest()[:16]
    os.makedirs(OCC_CACHE, exist_ok=True)
    f = os.path.join(OCC_CACHE, f"occ_N{inst.N}_K{inst.K}_s{int(seed)}_{h}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["occ"], z["a"]
    occ, a = _estimate_occ(inst, make_kw, seed, n_inst, cell)
    tmp = f + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, occ=occ, a=a)
    os.replace(tmp, f)
    return occ, a


def _fluid_lp(Pc, load, occ, a):
    import scipy.sparse as sp
    from scipy.optimize import linprog
    N, C = Pc.shape; K = len(load)
    nn, kk, cc = np.nonzero((Pc[:, None, :] > 0) & (occ[None] > 0) & (a[:, None, None] > 0))
    nv = len(nn)
    x = np.zeros((N, K, C))
    if nv == 0:
        return x
    w = load / load.mean(); scale = 1.0 / Pc.max()
    rows = np.concatenate([kk, K + nn]); cols = np.concatenate([np.arange(nv), np.arange(nv)])
    vals = np.concatenate([-Pc[nn, cc] * scale, np.ones(nv)])
    A = sp.coo_matrix((vals, (rows, cols)), shape=(K + N, nv + 1)).tolil()
    for k in range(K):
        A[k, nv] = w[k]
    b = np.concatenate([np.zeros(K), np.ones(N)])
    ub = occ[kk, cc] * a[nn]
    c = np.zeros(nv + 1); c[nv] = -1.0; c[:nv] = -1e-6
    r = linprog(c, A_ub=A.tocsr(), b_ub=b, bounds=list(zip(np.zeros(nv), ub)) + [(0, None)], method="highs")
    assert r.status == 0, r.message
    x[nn, kk, cc] = r.x[:nv]
    return x


def _fluid_lp_spill(Pc, S, load, occ, a):
    """溢出感知版流体 LP(fluid_rs_s):节点 j 的期望有效供能 = 被对准时收到的 + 别的托盘被对准时溢出到 j 的期望值。
    x[n,k,c] 是“托盘 k 在格 c 时发射机 n 对准它”的时间占比;此时 j(≠k)按各自占用分布 occ[j,·] 收到 Σ_c' occ[j,c']·S[n,c,c'](占用独立近似)。
    max t s.t. Σ_{n,c} x[n,j,c]·Pc[n,c] + Σ_{n,k≠j,c} x[n,k,c]·E[n,c→j] ≥ t·w_j,Σ_{k,c} x[n,k,c] ≤ 1,0 ≤ x ≤ occ·a。S (N,C,C) 为格中心溢出功率表。"""
    import scipy.sparse as sp
    from scipy.optimize import linprog
    N, C = Pc.shape; K = len(load)
    nn, kk, cc = np.nonzero((Pc[:, None, :] > 0) & (occ[None] > 0) & (a[:, None, None] > 0))
    nv = len(nn)
    x = np.zeros((N, K, C))
    if nv == 0:
        return x
    w = load / load.mean(); scale = 1.0 / Pc.max()
    E = np.einsum("ncd,jd->ncj", S, occ)                          # (N,C,K):n 对准格 c 时节点 j 的期望溢出功率
    Mx = E[nn, cc, :].copy()                                       # (nv,K)
    Mx[np.arange(nv), kk] = Pc[nn, cc]                             # 被对准的托盘本身按对准功率
    Asup = sp.csr_matrix(-Mx.T * scale)                            # (K,nv)
    Aw = sp.csr_matrix(w.reshape(-1, 1))
    top = sp.hstack([Asup, Aw])
    bot = sp.hstack([sp.csr_matrix((np.ones(nv), (nn, np.arange(nv))), shape=(N, nv)), sp.csr_matrix((N, 1))])
    A = sp.vstack([top, bot]).tocsr()
    b = np.concatenate([np.zeros(K), np.ones(N)])
    ub = occ[kk, cc] * a[nn]
    c = np.zeros(nv + 1); c[nv] = -1.0; c[:nv] = -1e-6
    r = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(np.zeros(nv), ub)) + [(0, None)], method="highs")
    assert r.status == 0, r.message
    x[nn, kk, cc] = r.x[:nv]
    return x


def fluid_lp(dec, occ, a, resolve=False, cell=CELL, spill_lp=False):
    """开环流体 LP + 欠账执行。cell:格宽(须与 estimate_occ 的 cell 一致);spill_lp=True:用溢出感知版 LP 定份额(fluid_rs_s)。
    缺省 (cell=0.5, spill_lp=False) 时与原式逐行相同。"""
    inst = dec
    T, N, K = inst.T, inst.N, inst.K
    C = occ.shape[1]
    centers = sim.arc_to_xy((np.arange(C) + 0.5) * cell)
    Pc = sim.rx_power(inst.tx, centers)
    S = None
    if spill_lp:
        import beam
        S = beam.spill_matrix(inst.tx, centers, inst.nel, inst.spill_eps)     # (N,C,C)
    cache = {}

    def shares(av):
        key = av.tobytes() if resolve else b"base"
        if key not in cache:
            aa = av.astype(float) if resolve else a
            x = _fluid_lp(Pc, inst.load, occ, aa) if not spill_lp else _fluid_lp_spill(Pc * aa[:, None] if resolve else Pc, S, inst.load, occ, aa)
            cache[key] = (x.sum(axis=(0, 2)), x.sum(axis=1) > 1e-12)
        return cache[key]
    cells = _cells(inst.arc, cell)
    sched = -np.ones((T, N), dtype=int)
    debt = np.zeros(K); cur = np.full(N, -1)
    for t in range(T):
        av = inst.avail[:, t] if inst.avail is not None else np.ones(N, bool)
        sk, ok = shares(av)
        debt += sk
        if not inst.on[t]:
            continue
        ct = cells[:, t]
        for n in range(N):
            if not av[n]:
                cur[n] = -1; continue
            cand = inst.P[n, :, t] > 0
            if not cand.any():
                cur[n] = -1; continue
            score = np.where(cand, debt - np.where(ok[n, ct], 0.0, 1e6), -np.inf)
            k = int(np.argmax(score))
            if cur[n] >= 0 and cand[cur[n]] and score[cur[n]] >= score[k] - 1.0:
                k = int(cur[n])
            sched[t, n] = k; debt[k] -= 1.0; cur[n] = k
    return sched


# ── P-DWS 族──────────────────────────────────────────────────────
GEO_RES = 0.01   # m,几何上界的线路网格步长(余量按 Lipschitz 常数算,步长只影响紧不紧,不影响是否为上界)


def friis_lipschitz(N):
    """线路上 Σ_n f_n(p) 对弧长的 Lipschitz 常数(严格上界)。f_n(p) = A·dz^q / d^(q+2),d² = h² + dz²,h 为水平距离,
    A = P_TX·G_TX·G_RX·(λ/4π)²·η。|∇_p f_n| = A·dz^q·(q+2)·h / d^(q+4),对 h≥0 在 h² = dz²/(q+3) 处取最大;
    弧长参数化时 |dp/ds| ≤ 1(折线环,拐角处单侧导数也 ≤1),故 |d/ds Σ_n f_n| ≤ N·max_h|∇f_n|。"""
    q = sim.Q_SCAN
    dz = sim.H_TX - sim.H_RX
    A = sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * np.pi)) ** 2 * sim.ETA
    h = dz / np.sqrt(q + 3.0)
    d = np.sqrt(h * h + dz * dz)
    return N * A * dz ** q * (q + 2.0) * h / d ** (q + 4.0)


def _q_amp(sigma_db, n_items):
    """对数正态功率倍数 10^(σz/10)/E[·] 的分位数界 exp(σ_ln·z_q − σ_ln²/2),q = 1 − 0.001/n_items(n_items 个同时不超界的概率 ≥ 0.999)。"""
    from scipy.stats import norm
    sl = sigma_db * np.log(10.0) / 10.0
    zq = float(norm.ppf(1.0 - 0.001 / n_items))
    return float(np.exp(sl * zq - sl * sl / 2.0))


def gain_bounds(run):
    """硬件误差下真实送达相对标称的放大上界,只看配置里的误差分布参数,不读实际抽到的误差(先验界):
    - 阵元相位误差、阵元失效:阵列在任一点的功率 ≤ (Σ|w|)² ≤ 理想相干峰值 → 1;
    - 阵元幅度误差 σ_a:按每个阵元的分位数界,(max|w|)² ≤ exp(σ_ln z_q − σ_ln²/2),q = 1 − 0.001/(N·nel²);
    - 收端增益失配 σ:exp(σ_ln z_q − σ_ln²/2),q = 1 − 0.001/K(rf_mean1);out_raw 口径不归一,用 exp(σ_ln z_q);
    - 莱斯衰落:没有有限上界,不放大。无误差时返回 (1.0, 1.0),逐位不变。返回 (射频乘子, 输出乘子)。"""
    cfg = run.ctx.cfg
    inst = run.inst
    gr = go = 1.0
    if cfg["gerr_db"] > 0:
        if cfg["gerr_mode"] == "rf_mean1":
            gr *= _q_amp(float(cfg["gerr_db"]), inst.K)
        else:
            go *= _q_amp(float(cfg["gerr_db"]), inst.K) * float(np.exp((float(cfg["gerr_db"]) * np.log(10.0) / 10.0) ** 2 / 2.0))
    if cfg["arr"] is not None and float(cfg["arr"].get("amp_db", 0.0)) > 0:
        gr *= _q_amp(float(cfg["arr"]["amp_db"]), inst.N * inst.nel ** 2)
    return gr, go


def emax_geo(inst, ctx, res=GEO_RES, gain=(1.0, 1.0), use_rect=True):
    """ē_geo(正式默认):不看轨迹的几何上界。对输送线上所有可能位置取上确界;
    每台发射机都按开机、都取对该位置最大的瞄准(方向图 ≤1,瞄准该点本身时取到 1,故用 Friis×cos^q×η,不截扫描角、不做溢出稀疏化,
    只会更大);无切换损失;非线性整流对总射频输入取整流输出(整流输出对输入单调)。全部节点在同一条线上,所以各节点同值。
    上确界的求法(严格):弧长网格 res 上取最大 f_max,再加 Lipschitz 余量 L_f·res/2(任一点到最近格点 ≤ res/2;
    friis_lipschitz 给 L_f 的推导)。gain:硬件误差的先验放大上界(gain_bounds)。
    use_rect=False(pdws_eLin):非线性整流下也按线性 η 算(忽略 ctx.rect),此时 ē 不一定是真实送达的上界。
    缓存在 inst 上(键含 gain、use_rect)。"""
    key = (res, gain, use_rect)
    cache = inst.__dict__.setdefault("_emax_geo_c", {})
    if key not in cache:
        G = int(np.ceil(sim.LOOP_LEN / res))
        step = sim.LOOP_LEN / G
        xy = sim.arc_to_xy(np.arange(G) * step)
        dz = sim.H_TX - sim.H_RX
        dh = np.linalg.norm(xy[None, :, :] - inst.tx[:, None, :], axis=-1)
        d = np.sqrt(dh ** 2 + dz ** 2)
        cos_t = dz / d
        p = sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * np.pi * d)) ** 2 * (cos_t ** sim.Q_SCAN) * sim.ETA   # (N,G)
        top = float(p.sum(axis=0).max()) + friis_lipschitz(inst.N) * step / 2.0
        top *= gain[0]
        if ctx.rect is not None and use_rect:
            top = float(rect_out(np.array([top / sim.ETA]), ctx.rect)[0])
        top *= gain[1]
        cache[key] = np.full(inst.K, top * ctx.dt)
    return cache[key]


def emax_per_node(inst, ctx):
    """ē_traj(旧写法,只用于回归):沿真实轨迹取每节点每时隙可能收到的最大能量(用到未来位置)。缓存在 inst 上。"""
    if getattr(inst, "_emax", None) is None:
        em = np.zeros(inst.K)
        for t in range(inst.T):
            if not inst.on[t]:
                continue
            Ps = sim.spill_at(inst, t)
            tot = Ps.max(axis=1).sum(axis=0)
            if ctx.rect is not None:
                tot = rect_out(tot / sim.ETA, ctx.rect)
            em = np.maximum(em, tot * ctx.dt)
        inst._emax = em
    return inst._emax


def _greedy_slot(inst, t, prev, Wp, room, dt, rho, spill_aware=True):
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
        val[~free] = -1.0
        n, k = np.unravel_index(np.argmax(val), val.shape)
        if val[n, k] <= 0:
            break
        sched[n] = k
        if spill_aware:
            e_in += e3[n, k]
        else:
            e_in[k] += e[n, k]                                   # 去溢出:剩余容量也只算对准目标(审查 L11)
        free[n] = False
    return sched


PDWS_SPECS = {
    # 主方法 P-DWS;scale_C=True(g0、H 随 C/ℓ 等比),默认 C/ℓ=300 时与不写逐位相同
    "pdws": dict(V=10.0, ct=4.0, f0=1.0, kappa=0.5, ysrc="phys", G=32.0, g0=300.0, theta="relclip", H=3600, scale_C=True),
    # 消融:原推荐版(两侧罚、物理电量、θ 下截 0)
    "rec_clip": dict(V=10.0, ct=4.0, f0=0.0, kappa=0.5, ysrc="phys", shadow=False, twosided=True, theta="relclip", H=3600),
    # 消融:推荐版去掉累计缺电记忆(θ≡θmax)
    "rec_fix": dict(V=10.0, ct=4.0, f0=1.0, kappa=0.5, ysrc="phys", shadow=False, twosided=True),
    # 附注:未调参的 S1(参数照抄推荐版)
    "s1_untuned": dict(V=10.0, ct=4.0, f0=0.0, kappa=0.5, ysrc="phys"),
    # F1:P-DWS 去溢出(决策只看对准目标),新加
    "pdws_nospill": dict(V=10.0, ct=4.0, f0=1.0, kappa=0.5, ysrc="phys", G=32.0, g0=300.0, theta="relclip", H=3600, spill_aware=False, scale_C=True),
    # F2:P-DWS 的 ω=1(“sq”)版,新加
    "pdws_sq": dict(V=10.0, ct=4.0, f0=1.0, kappa=0.5, ysrc="phys", G=32.0, g0=300.0, theta="relclip", H=3600, omega="sq", scale_C=True),
}


def pdws(dec, run, V=10.0, ct=4.0, f0=0.0, kappa=0.5, ysrc="phys", lam=None, shadow=True, twosided=False, G=0.0, g0=100.0,
         theta="mono", H=3600, omega="lw", kappa0=None, emax_mode="geo", emax_check=False, spill_aware=True, scale_C=False, emax_rect=True,
         diag=None):
    """P-DWS 族。参数:V、ct(c = ct·V/10)、f0、kappa(κ)、ysrc、shadow(影子电量)、twosided(两侧罚)、G(Γ)、g0、theta、H。另有:
    omega="sq"(F2:ω≡1,权重再除以 ℓ);kappa0(给出时 κ=κ0/V,C1 的 V∝C 臂用);λ 缺省取 cfg.lam;
    H、g0 按“秒”给,dt≠1 时换算成时隙数;观测层下 b、e_in 换成调度器的估计值 b̂、ê_标称,门槛模型下剩余容量按 cons 算。
    emax_mode:"geo"(正式默认,不看轨迹的几何上界)/"traj"(旧写法,用到未来位置,只用于回归);emax_check=True 时两者都算并在 diag 报逐节点比值。
    diag:传入 dict 时写入保证检查量(maxZ、viol、θ 范围、B 等,逐运行存档)。"""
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
                sched[t] = _greedy_slot(inst, t, prev, Wp, room, dt, rho, spill_aware)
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
    return sched


def guarantee_bad(z, mono):
    """保证检查:任一不成立即“无保证”。mono=True 时另要求 θ 单调。"""
    return (z["viol"] > 0 or z["th_over"] > 1e-9 or z["maxZ"] > z["boundZ"] + 1e-9 or z["maxZk"] > z["boundZk"] + 1e-9
            or not z["thmax_nonneg"] or not z["th_in_range"] or (mono and not z["th_mono"]))
