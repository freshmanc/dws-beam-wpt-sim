"""sim_v2/instance.py —— 实例生成(与前期主表同一生成器)与按配置变换。

主设定(与前期主表的场景设置与实例生成函数逐项相同):q=2、扫描 45°、0.2 m/s、工位×2、节拍 20 s±25%、
进入 1/900 s、停机时长几何均值 110 s、目的地沿线、积放式+停线、p_stop 0.5、按区停、溢出;
负载按 calib="phys_open_spill_net"(扣预期停机 ē,frozen/off_expect_*.json 存档)。实例跑 T=3910 s,结算前 3600 s。
新增:储能 autonomy_s 与固定初始电量 b0_ref_s(C1);任意 N/K/场地倍数 sc(R24,需要先用 prep_assets.py 生成该 (N,sc) 的合规停机表和该 (N,K,T) 的 ē 存档);
种子保护在 make 里(provenance.seed_guard)。
"""
from __future__ import annotations

import json
import os

import numpy as np

import _paths  # noqa: F401
import sim
import beam
import off_expect as OE

from config import rect_params
from world import Ctx, decision_view, refine_half, rescale_for_rect, rect_out
from provenance import seed_guard

T, T_SCORE = 3910, 3600
Q, SCAN, SPEED, ST_MULT, TAKT, JIT = 2.0, 45.0, 0.2, 2, 20.0, 0.25
OUTAGE_RATE = 1 / 900
CASES = {9: (20, 1), 16: (40, 2)}
HERE = os.path.dirname(os.path.abspath(__file__))
EXT_COMP = os.path.join(HERE, "assets", "compliance_ext_q{q:g}.json")


def setup(sc):
    sim.set_phys(Q, SCAN); sim.set_line(SPEED); sim.set_scale(sc, station_density=True, station_mult=ST_MULT)


def inst_kw():
    return dict(calib="phys_open_spill", outage_rate_per_s=OUTAGE_RATE, outage_len=sim.OUTAGE_LEN_DEFAULT, conveyor="accum", line_stop=True,
                p_stop=0.5, stop_mode="zone", spill=True, dwell_mode="takt", takt_s=TAKT, takt_jit=JIT, person_dest="line")


def _compliance(N, sc):
    """合规停机表按 (N, sc) 存取(审查 L6)。frozen/compliance_q1.json 只有 N9(sc=1)、N16(sc=2);
    其它 (N,sc) 从 assets/compliance_ext_q1.json 的 “N{N}_sc{sc}” 读。每次都显式写进 sim 的缓存,同一进程换 sc 不会用到旧表。"""
    q = sim.Q_COMP
    d = json.load(open(os.path.join(HERE, "frozen", f"compliance_q{q:g}.json")))
    if f"N{N}" in d and CASES.get(N, (None, None))[1] == sc:
        sim._COMPLIANCE[(N, float(q))] = d[f"N{N}"]
        return
    f = EXT_COMP.format(q=q)
    key = f"N{N}_sc{sc:g}"
    assert os.path.exists(f), f"{key} 没有合规停机表:先跑 prep_assets.py"
    e = json.load(open(f))
    assert key in e, f"{f} 里没有 {key}"
    assert float(e[key]["sc"]) == float(sc)
    sim._COMPLIANCE[(N, float(q))] = e[key]


def make(N, K, sc, seed, rho, autonomy_s=300.0, T_run=T, b0_ref_s=None):
    """与前期主表的实例生成同式(autonomy_s=300、T_run=3910、b0_ref_s=None 时逐位相同)。返回 (inst, kw0)。
    T_run≠3910 只给 R25 小实例用(ē 存档按 T 区分,须先用 prep_assets.py 生成)。
    b0_ref_s(C1,审查 S2):初始电量固定为 “C/ℓ = b0_ref_s 时的绝对值”(= b0 × b0_ref_s/autonomy_s),超过 C 截到 C。
    所有入口都经过这里:先做种子保护(provenance.seed_guard)。"""
    seed_guard(seed)
    setup(sc)
    _compliance(N, sc)
    kw0 = inst_kw()
    e = OE.load(N, K, T_run, kw0)
    kw = dict(kw0, calib="phys_open_spill_net", off_expect=e)
    if float(autonomy_s) != 300.0:
        kw["autonomy_s"] = float(autonomy_s)
    inst = sim.make_instance(N, K, T_run, rho, seed, **kw)
    if b0_ref_s is not None and float(b0_ref_s) != float(autonomy_s):
        inst.b0 = np.minimum(inst.b0 * (float(b0_ref_s) / float(autonomy_s)), inst.cap)
    return inst, kw0


def agg_lb(inst, rect=None):
    """总能量平衡下界与事后供能(与前期主表同式,事后实际供需比用):Σ缺电 ≥ D − S_av − B0。只在 dt=1 下算。
    曲线A 等非线性整流(审查 M1):负载已按 rescale_for_rect 重标,S_av 也按同一约定算(每条链路的射频功率先过整流再加总,
    与重标时的口径一致),这样 D/S_av 两边单位一致;rect=None 时与旧式逐位相同。"""
    TS = T_SCORE; N, K = inst.N, inst.K
    av = inst.avail[:, :TS]; Praw = sim.rx_power(inst.tx, inst.pos[:, :TS])
    s_av = 0.0
    for t in range(TS):
        S = beam.spill_matrix(inst.tx, inst.pos[:, t], inst.nel, inst.spill_eps)
        if rect is not None:
            S = rect_out(S / sim.ETA, rect)
        tot = np.where(Praw[:, :, t] > 0, S.sum(axis=2), 0.0).max(axis=1)
        s_av += float((tot * av[:, t]).sum()) * sim.DT
    d = inst.load * TS * sim.DT; D = d.sum()
    su = max(D - s_av - inst.b0.sum(), 0.0)
    return dict(agg_lb_J=float(0.5 * su / (K * d.max()) + 0.5 * su / D), D=float(D), S_av=float(s_av), B0=float(inst.b0.sum()),
                D_over_Sav=float(D / s_av) if s_av > 0 else None, s_av_rect=(rect is not None))


def prepare(N, K, sc, seed, rho, cfg, T_run=T, T_score=T_SCORE):
    """按配置生成 (inst 真值, dec 决策视图, ctx, inst1 未细化的 1 s 实例, kw0, info)。顺序:生成 → 整流重标 → 细化 → 决策视图。"""
    assert T_score <= T_run
    inst, kw0 = make(N, K, sc, seed, rho, cfg["autonomy_s"], T_run, cfg["b0_ref_s"])
    info = dict(load_mW=float(inst.load.mean() * 1e3), supply_ratio=inst.supply_ratio, supply_ratio_open=inst.supply_ratio_open,
                supply_ratio_spill=inst.supply_ratio_spill, n_events=len(inst.person_events or []),
                off_frac=float(1 - inst.avail[:, :T_score].mean()))
    r = rect_params(cfg)
    if r is not None and cfg["rect_rescale"]:
        info["r_scale"], info["lin_chk"] = rescale_for_rect(inst, kw0, r)
        info["load_mW_scaled"] = float(inst.load.mean() * 1e3)
    if cfg["agg_lb"]:
        assert T_score == T_SCORE
        info["agg"] = agg_lb(inst, r if cfg["rect_rescale"] else None)
    inst1 = inst
    dt = float(cfg["dt"])
    if dt == 0.5:
        inst = refine_half(inst)
        dtp, hold = 0.5, 1
    else:
        dtp, hold = 1.0, int(dt)
    dec = decision_view(inst, cfg, seed)
    rho_sw = sim.RHO_SW if dtp == 1.0 else sim.RHO_SW / dtp           # 切换损失固定 1/12 s
    ctx = Ctx(dt=dtp, hold=hold, rho_sw=rho_sw, T_score=int(round(T_score / dtp)), rect=r, lam=float(cfg["lam"]), seed=int(seed), cfg=cfg)
    return inst, dec, ctx, inst1, kw0, info
