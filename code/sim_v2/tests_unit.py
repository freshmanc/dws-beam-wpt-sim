"""sim_v2/tests_unit.py —— 不依赖旧结果的自检(开发种子 93000,单进程,约 1～3 分钟):
 1 随机数流独立:开观测/位置误差/阵列误差/增益失配任一项,实例本身(位置、负载、可发、b0)与其余各流的抽取不变;
 2 一般溢出矩阵在“指向=真实位置、理想阵列”时与 beam.spill_matrix 数值一致;阵元误差为 0 时与闭式一致;
 3 dt=0.5 细化:负载/储能不变,半秒位置在相邻整秒连线上,T 翻倍;切换损失固定 1/12 s;
 4 几何 ē ≥ 轨迹 ē(线性与 xiaoA 两种整流);
 5 门槛节点:关机时整秒算断电、充到门槛开机并扣重启能量;上报耗能按尝试次数扣;
 6 默认配置下 settle 与冻结 sim.simulate 逐位相同(dws0 排程);
 7 门槛+完美观测(周期 1、无延迟/丢包/噪声、dr_node)下,P-DWS、DWS-0 与无观测时排程逐位相同(审查 S1:推算关机秒计入 Y);
 8 ē_geo 严格上界:比 1 mm 网格上的最大值大;开增益失配+阵元误差时仍不小于真实最大送达;
 9 位置误差加在弧长上:托盘停住时读数不变、移动时有误差;
10 掉电丢缓存:每次掉电丢的样本 ≤ 上报周期,重启时缓存清零(审查 M3);
11 provenance:一份预注册核多个 spec(按文件名一一对应),code_sha/文件名/sha1 任一不符都拒绝;只核不写锁(不生成 FORMAL_LOCK);
12 P-DWS 默认 scale_C=True 在 C/ℓ=300 时与 scale_C=False 排程逐位相同;C/ℓ=1200 时 H、g0 按 4 倍换算;
13 莱斯衰落:|h|² 均值≈1、空间自相关符合 J0、托盘停住时增益不变;fade=None 时与原式逐位相同;
14 ē 先验放大:无误差时为 1;增益失配按分位数公式;pdws_eLin(emax_rect=False)在曲线A 下按线性 η;
15 占用估计落盘缓存:命中与未命中结果逐位相同;fluid 缺省参数与显式 cell=0.5、n_occ=4 逐位相同;fluid_rs_s 能跑;
16 单例超时:极小上限时记 err="timeout",并接着跑下一个方法;
17 能量守恒残差在各种开关下都 ≤ 1e-9;
18 重启能耗大于开机门槛时(如重新入网 300 s):充到重启能耗才开机,开机后电量不为负。"""
import dataclasses
import sys

import numpy as np

import _paths  # noqa: F401
import sim
import beam
from config import make_cfg
from instance import prepare
import world as W
import policies as P

SEED = 93000
ok_all = True


def check(name, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print(("过  " if cond else "不过") + " " + name + (" " + extra if extra else ""), flush=True)


inst0, dec0, ctx0, _, kw0, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg())
for kw in (dict(obs=dict(period=5, delay=1, loss=0.05, noise=0.01, mode="dr", e_rep=1e-4)), dict(pos_sigma=0.2), dict(fade=dict(K_db=3.2)),
           dict(arr=dict(phase_deg=10.0, fail=0.05)), dict(gerr_db=1.0), dict(node=dict(h_on=0.08, e_rst_s=2.0))):
    i1, d1, c1, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(**kw))
    same = all(np.array_equal(getattr(i1, f), getattr(inst0, f)) for f in ("pos", "load", "cap", "b0", "avail", "P", "arc"))
    check(f"1 实例不随开关变:{list(kw)}", same)
c_all = make_cfg(obs=dict(period=5, delay=1, loss=0.05, noise=0.01, mode="dr"), gerr_db=1.0, pos_sigma=0.2, arr=dict(phase_deg=10.0))
c_g = make_cfg(gerr_db=1.0)
iA, dA, cA, _, _, _ = prepare(9, 20, 1, SEED, 1.1, c_all)
iG, dG, cG, _, _, _ = prepare(9, 20, 1, SEED, 1.1, c_g)
check("1 增益失配抽取不随其它开关变", np.array_equal(W.Truth(iA, dA, cA).gerr, W.Truth(iG, dG, cG).gerr))
o1 = W.Observer(iA, c_all, cA); o2 = W.Observer(iG, make_cfg(obs=c_all["obs"]), cG)
check("1 上报相位不随其它开关变", np.array_equal(o1.phase, o2.phase))
iP, dP, _, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(pos_sigma=0.2))
check("1 位置误差抽取不随其它开关变", np.array_equal(dP.pos, dA.pos))
check("1 阵元误差抽取不随其它开关变", np.array_equal(W.element_weights(make_cfg(arr=dict(phase_deg=10.0)), SEED, 9, 10), W.Truth(iA, dA, cA).W))

t = 1234
S0 = beam.spill_matrix(inst0.tx, inst0.pos[:, t], inst0.nel, 0.01)
S1 = W.spill_general(inst0.tx, inst0.pos[:, t], inst0.pos[:, t], inst0.nel, 0.01)
check("2 一般溢出(无误差)≈ spill_matrix", np.allclose(S0, S1, rtol=1e-9, atol=1e-15), f"最大相对差 {np.max(np.abs(S0-S1)/np.maximum(S0,1e-30)):.2e}")
Wi = np.ones((9, 10, 10), dtype=complex)
S2 = W.spill_general(inst0.tx, inst0.pos[:, t], inst0.pos[:, t], inst0.nel, 0.01, Wi)
check("2 阵元误差为 0 时 ≈ 闭式", np.allclose(S1, S2, rtol=1e-9, atol=1e-15), f"最大绝对差 {np.max(np.abs(S1-S2)):.2e}")
We = W.element_weights(make_cfg(arr=dict(phase_deg=10.0, fail=0.1)), SEED, 9, 10)
S3 = W.spill_general(inst0.tx, inst0.pos[:, t], inst0.pos[:, t], inst0.nel, 0.0, We)
d0 = S1[:, np.arange(20), np.arange(20)]; d3 = S3[:, np.arange(20), np.arange(20)]
m = d0 > 0
check("2 阵元误差使主瓣增益下降(均值)", float(np.mean(d3[m] / d0[m])) < 1.0, f"主瓣比均值 {np.mean(d3[m]/d0[m]):.3f}")

ih, dh, ch, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(dt=0.5))
check("3 细化后 T 翻倍、结算 7200 时隙", ih.T == 2 * inst0.T and ch.T_score == 7200)
check("3 负载/储能不变", np.array_equal(ih.load, inst0.load) and np.array_equal(ih.cap, inst0.cap))
mid = ih.arc[:, 1:-1:2]; okmid = np.allclose(mid, 0.5 * (inst0.arc[:, :-1] + inst0.arc[:, 1:]))
check("3 半秒弧长为相邻整秒中点", okmid)
check("3 切换损失固定 1/12 s", abs(ch.rho_sw * ch.dt - 1 / 12) < 1e-15 and abs(ctx0.rho_sw * ctx0.dt - 1 / 12) < 1e-15)

for r in (None, "xiaoA"):
    i_, d_, c_, _, _, _ = prepare(16, 40, 2, SEED, 1.0, make_cfg(rect=r))
    g = P.emax_geo(d_, c_); tj = P.emax_per_node(d_, c_)
    check(f"4 ē_geo ≥ ē_traj(rect={r})", bool((g >= tj).all()), f"比值 {np.min(g/tj):.3f}～{np.max(g/tj):.3f}")

cfgN = make_cfg(node=dict(h_on=0.08, e_rst_s=2.0), obs=dict(period=5, delay=1, loss=0.0, noise=0.0, mode="dr", e_rep=1e-4, dr_node=True))
iN, dN, cN, _, _, _ = prepare(9, 20, 1, SEED, 1.2, cfgN)
sch = -np.ones((iN.T, iN.N), dtype=int)                                       # 全程不发:所有节点必然耗尽关机
tr = W.Truth(iN, dN, cN); prev = np.full(9, -2)
deadcnt = 0
for tt in range(cN.T_score):
    sh, att, meas = tr.step(tt, np.zeros(iN.K))
res = tr.result()
exp_rep = res["rep_attempts"] * 1e-4
check("5 不供电时全部节点最终关机、断电段数=1", res["ep_max"] == 1 and res["ep_mean"] == 1 and res["brownouts"] == iN.K)
check("5 上报耗能 = 尝试次数 × 0.1 mJ", abs(res["e_rep_used"] - exp_rep) < 1e-12, f"{res['rep_attempts']} 次")
trc = W.Truth(iN, dN, cN); e = np.zeros(iN.K); e[0] = trc.b_on[0] + 1.0           # 给节点 0 先放空再一次充到门槛以上
trc.b = np.zeros(iN.K); trc.on[:] = False
trc.step(0, e)
x = min(e[0], iN.cap[0]) - trc.e_rst[0]
check("5 充到门槛当秒开机并扣重启能量(另可能扣一次上报)", bool(trc.on[0]) and x - 1e-4 - 1e-12 <= trc.b[0] <= x + 1e-12, f"开机后电量 {trc.b[0]:.4f} J,应 {x:.4f}")

run = W.Run(inst0, dec0, ctx0)
s = P.dws0(dec0, run)
a = W.settle(inst0, dec0, s, ctx0)
b = sim.simulate(inst0, s, T_score=3600)
check("6 默认配置 settle 与 sim.simulate 逐位相同", a["J"] == b["J"] and a["U_mean"] == b["U_mean"] and a["dead_frac"] == b["dead_frac"] and a["end_soc"] == b["end_soc"])
# 7
cfg_no = make_cfg(node=dict(h_on=0.08, e_rst_s=2.0))
cfg_po = make_cfg(node=dict(h_on=0.08, e_rst_s=2.0), obs=dict(period=1, delay=0, loss=0.0, noise=0.0, mode="dr", dr_node=True))
for N_, K_, sc_, rho_ in ((9, 20, 1, 1.2),):
    i7, d7, c7, _, _, _ = prepare(N_, K_, sc_, SEED, rho_, cfg_no)
    i8, d8, c8, _, _, _ = prepare(N_, K_, sc_, SEED, rho_, cfg_po)
    for nm, fn, kw in (("pdws", P.pdws, P.PDWS_SPECS["pdws"]), ("dws0", P.dws0, {})):
        sa = fn(d7, W.Run(i7, d7, c7), **kw); sb = fn(d8, W.Run(i8, d8, c8), **kw)
        ja = W.settle(i7, d7, sa, c7)["J"]
        check(f"7 门槛+完美观测 = 无观测({nm})", np.array_equal(sa, sb), f"J {ja:.4f}")
# 8
i9, d9, c9, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg())
g = P.emax_geo(d9, c9)[0]
import math as _m
G = int(np.ceil(sim.LOOP_LEN / 0.001)); xy = sim.arc_to_xy(np.arange(G) * sim.LOOP_LEN / G)
dz = sim.H_TX - sim.H_RX; dh = np.linalg.norm(xy[None] - d9.tx[:, None], axis=-1); dd = np.sqrt(dh ** 2 + dz ** 2)
fine = float((sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * _m.pi * dd)) ** 2 * (dz / dd) ** sim.Q_SCAN * sim.ETA).sum(axis=0).max())
check("8 ē_geo ≥ 1 mm 网格最大值", g >= fine, f"余量 {(g - fine) / fine:.2e}")
cG = make_cfg(gerr_db=1.0, arr=dict(phase_deg=10.0, amp_db=1.0, fail=0.05))
iG, dG, cG2, _, _, _ = prepare(9, 20, 1, SEED, 1.1, cG)
rG = W.Run(iG, dG, cG2)
gG = P.emax_geo(dG, cG2, gain=P.gain_bounds(rG))[0]
mx = 0.0
for t in range(0, 3600, 20):
    S = rG.truth.spill_true(t)
    mx = max(mx, float((S.max(axis=1).sum(axis=0) * rG.truth.gerr).max()))
check("8 增益失配+阵元误差下 ē_geo(放大后)≥ 真实最大送达", gG >= mx, f"比值 {mx / gG:.3f}")
# 9
iP2, dP2, _, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(pos_sigma=0.05))
mv = np.zeros_like(iP2.arc, dtype=bool); mv[:, 1:] = iP2.arc[:, 1:] != iP2.arc[:, :-1]
st = ~mv; st[:, 0] = False
check("9 停住时读数不变", bool(np.all(dP2.arc[:, 1:][st[:, 1:]] == dP2.arc[:, :-1][st[:, 1:]])))
err = (dP2.arc - iP2.arc)[mv]
check("9 移动时有误差、量级对", abs(float(err.std()) - 0.05) < 0.01, f"σ̂ {err.std():.4f}")
check("9 二维位置由带误差弧长换算", np.allclose(dP2.pos, sim.arc_to_xy(dP2.arc)))
# 10
cfgB = make_cfg(node=dict(h_on=0.08, e_rst_s=2.0), obs=dict(period=5, delay=0, loss=0.0, noise=0.0, mode="dr"))
iB, dB, cB, _, _, _ = prepare(9, 20, 1, SEED, 1.2, cfgB)
trB = W.Truth(iB, dB, cB)
per_brown = []
for tt in range(cB.T_score):
    before = trB.lost_buf.copy()
    trB.step(tt, np.zeros(iB.K))
    d_ = trB.lost_buf - before
    per_brown += list(d_[d_ > 0])
check("10 每次掉电丢的缓存 ≤ 上报周期", len(per_brown) == 0 or max(per_brown) <= 5, f"最大 {max(per_brown) if per_brown else 0}")
trC = W.Truth(iB, dB, cB); trC.b = np.zeros(iB.K); trC.on[:] = False; trC.buf[:] = 3
ee = np.zeros(iB.K); ee[0] = trC.b_on[0] + 0.01
trC.step(0, ee)
check("10 重启时缓存清零", bool(trC.on[0]) and trC.buf[0] == 0)
# 11
import os as _os, tempfile as _tf, hashlib as _hl
import provenance as PV
td = _tf.mkdtemp()
sa_ = _os.path.join(td, "A.json"); sb_ = _os.path.join(td, "B.json"); sc_ = _os.path.join(td, "C.json")
open(sa_, "w").write('{"x":1}'); open(sb_, "w").write('{"x":2}'); open(sc_, "w").write('{"x":3}')
cs = PV.code_manifest()[0]
txt = f"预注册\ncode_sha: {cs}\nspec_sha1: {PV.sha1_file(sa_)} A.json\nspec_sha1: {PV.sha1_file(sb_)} B.json\n"
pr = _os.path.join(td, "PRE.md"); open(pr, "w").write(txt); open(_os.path.join(td, "PRE.sha1"), "w").write(PV.sha1_file(pr) + "  PRE.md\n")
lock_before = _os.path.exists(_os.path.join(PV.HERE, "FORMAL_LOCK.txt"))
r1 = PV.formal_check(pr, sa_, lock_write=False); r2 = PV.formal_check(pr, sb_, lock_write=False)
check("11 一份预注册核两个 spec", r1[2] == "A.json" and r2[2] == "B.json")
def _raises(f):
    try:
        f(); return False
    except AssertionError:
        return True
check("11 不在清单的 spec 拒绝", _raises(lambda: PV.formal_check(pr, sc_, lock_write=False)))
open(sb_, "w").write('{"x":22}')
check("11 spec 内容改了拒绝", _raises(lambda: PV.formal_check(pr, sb_, lock_write=False)))
open(pr, "w").write(txt.replace(cs, "000000000000")); open(_os.path.join(td, "PRE.sha1"), "w").write(PV.sha1_file(pr) + "  PRE.md\n")
check("11 code_sha 不符拒绝", _raises(lambda: PV.formal_check(pr, sa_, lock_write=False)))
open(pr, "w").write(txt + "x"); 
check("11 预注册改了(与 .sha1 不符)拒绝", _raises(lambda: PV.formal_check(pr, sa_, lock_write=False)))
check("11 没有生成 FORMAL_LOCK", _os.path.exists(_os.path.join(PV.HERE, "FORMAL_LOCK.txt")) == lock_before == False)
# 12
iS, dS, cS, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg())
kwF = dict(P.PDWS_SPECS["pdws"]); kwF["scale_C"] = False
s1_ = P.pdws(dS, W.Run(iS, dS, cS), **P.PDWS_SPECS["pdws"]); s2_ = P.pdws(dS, W.Run(iS, dS, cS), **kwF)
check("12 默认 C 下 scale_C=True 与 False 逐位相同", P.PDWS_SPECS["pdws"]["scale_C"] is True and np.array_equal(s1_, s2_))
iS4, dS4, cS4, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(autonomy_s=1200.0, b0_ref_s=300.0))
dg = {}
P.pdws(dS4, W.Run(iS4, dS4, cS4), diag=dg, **P.PDWS_SPECS["pdws"])
check("12 C/ℓ=1200 时 H=14400、g0=1200", dg["H_eff"] == 14400.0 and dg["g0_eff"] == 1200.0, f"H {dg['H_eff']} g0 {dg['g0_eff']}")
# 13
from scipy.special import j0 as _j0
iF, dF, cF, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(fade=dict(K_db=-4.3)))
FF = W.fade_gain(iF, cF.cfg, SEED)
check("13 衰落功率增益均值≈1", abs(float(FF.mean()) - 1.0) < 0.05, f"均值 {FF.mean():.4f}")
rngF = np.random.default_rng((SEED, W.RNG_TAGS["fade"], 9)); al = rngF.uniform(0, 2 * np.pi, (9, W.FADE_PATHS)); ph = rngF.uniform(0, 2 * np.pi, (9, W.FADE_PATHS))
ss = np.arange(0, 2.0, sim.LAM / 10.0)
g = np.exp(1j * (2 * np.pi / sim.LAM * np.outer(ss, np.cos(al[0])) + ph[0][None, :])).sum(axis=1) / np.sqrt(W.FADE_PATHS)
lags = [0, 2, 5, 10]
ac = [abs(np.mean([np.mean(np.exp(1j * (2 * np.pi / sim.LAM * np.outer(ss[:len(ss) - l], np.cos(al[n])) + ph[n][None, :])).sum(axis=1)
                           * np.conj(np.exp(1j * (2 * np.pi / sim.LAM * np.outer(ss[l:], np.cos(al[n])) + ph[n][None, :])).sum(axis=1))) / W.FADE_PATHS for n in range(9)])) for l in lags]
th = [abs(_j0(2 * np.pi * l / 10.0)) for l in lags]
check("13 空间自相关接近 J0(9 台平均)", max(abs(a_ - b_) for a_, b_ in zip(ac, th)) < 0.2, f"实测 {[round(x, 2) for x in ac]} 理论 {[round(x, 2) for x in th]}")
mvF = np.zeros(iF.arc.shape, dtype=bool); mvF[:, :-1] = iF.arc[:, 1:] != iF.arc[:, :-1]
stp = ~mvF; stp[:, -1] = False; stp2 = stp.copy(); stp2[:, 1:] &= stp[:, :-1]; stp2[:, 0] = False
check("13 托盘连续停住时衰落增益不变", bool(np.all(FF[:, :, 1:][:, stp2[:, 1:]] == FF[:, :, :-1][:, stp2[:, 1:]])))
s_d = P.dws0(dec0, W.Run(inst0, dec0, ctx0)); s_n = P.dws0(dec0, W.Run(inst0, dec0, ctx0))
check("13 fade=None 与原式逐位相同(dws0 两次运行一致且 settle 同 simulate)", np.array_equal(s_d, s_n) and W.settle(inst0, dec0, s_d, ctx0)["J"] == sim.simulate(inst0, s_d, T_score=3600)["J"])
# 14
r0 = W.Run(inst0, dec0, ctx0)
check("14 无误差时放大 = (1,1)", P.gain_bounds(r0) == (1.0, 1.0))
iG3, dG3, cG3, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(gerr_db=3.0, arr=dict(phase_deg=10.0, fail=0.05)))
from scipy.stats import norm as _norm
sl = 3.0 * np.log(10) / 10; want = float(np.exp(sl * _norm.ppf(1 - 0.001 / 20) - sl * sl / 2))
gb3 = P.gain_bounds(W.Run(iG3, dG3, cG3))
check("14 增益失配 3 dB 放大按分位数公式;相位/失效不放大", abs(gb3[0] - want) < 1e-12 and gb3[1] == 1.0, f"{gb3[0]:.3f}")
iA2, dA2, cA2, _, _, _ = prepare(9, 20, 1, SEED, 1.1, make_cfg(rect="xiaoA"))
eL = P.emax_geo(dA2, cA2, use_rect=False)[0]; eR = P.emax_geo(dA2, cA2, use_rect=True)[0]; e0_ = P.emax_geo(dec0, ctx0)[0]
check("14 emax_rect=False 时按线性 η(等于线性实例的 ē)", eL == e0_ and eL != eR)
# 15
import tempfile as _tf2
P.OCC_CACHE = None
o1 = P.estimate_occ(inst0, kw0, SEED)
P.OCC_CACHE = _tf2.mkdtemp()
o2 = P.estimate_occ(inst0, kw0, SEED); o3 = P.estimate_occ(inst0, kw0, SEED)
check("15 占用缓存:未命中、命中、不缓存三者逐位相同", all(np.array_equal(o1[i], o2[i]) and np.array_equal(o1[i], o3[i]) for i in (0, 1)))
sf1 = P.fluid_lp(dec0, o1[0], o1[1], resolve=True)
sf2 = P.fluid_lp(dec0, o1[0], o1[1], resolve=True, cell=0.5)
sfs = P.fluid_lp(dec0, o1[0], o1[1], resolve=True, spill_lp=True)
check("15 fluid 显式缺省参数逐位相同;fluid_rs_s 能跑", np.array_equal(sf1, sf2) and sfs.shape == sf1.shape, f"fluid_rs_s J {W.settle(inst0, dec0, sfs, ctx0)['J']:.4f}")
P.OCC_CACHE = None
# 16
import run as RUN
rr = dict(J={}, U={}, m={}, sha={}, sec={}, err={}, diag={}, obs={}, consist={})
RUN.run_one("pdws", inst0, dec0, ctx0, inst0, kw0, SEED, {}, rr, timeout={"fast_s": 0.05, "slow_s": 0.05})
RUN.run_one("sawada_rr", inst0, dec0, ctx0, inst0, kw0, SEED, {}, rr, timeout={"fast_s": 600, "slow_s": 600})
check("16 超时记 timeout 并接着跑下一个", rr["err"].get("pdws") == "timeout" and "sawada_rr" in rr["J"])
# 17
mx = 0.0
for kw in (dict(), dict(rect="xiaoA"), dict(node=dict(h_on=0.08, e_rst_s=2.0), obs=dict(period=5, delay=1, loss=0.05, noise=0.01, mode="dr", e_rep=1e-4, dr_node=True)),
           dict(gerr_db=1.0, fade=dict(K_db=3.2))):
    iE, dE, cE, _, _, _ = prepare(9, 20, 1, SEED, 1.2, make_cfg(**kw))
    sE = P.greedy(dE, W.Run(iE, dE, cE))
    mx = max(mx, W.settle(iE, dE, sE, cE)["ebal_resid"])
check("17 能量守恒残差 ≤ 1e-9", mx <= 1e-9, f"最大 {mx:.2e}")
# 18
cR = make_cfg(rect="xiaoA", node=dict(h_on=0.08, e_rst_s=300.0), obs=dict(period=5, delay=1, loss=0.05, noise=0.01, mode="dr", e_rep=1e-4, dr_node=True))
iR, dR, cRx, _, _, _ = prepare(9, 20, 1, SEED, 1.1, cR)
trR = W.Truth(iR, dR, cRx); trR.b = np.zeros(iR.K); trR.on[:] = False
e1 = np.zeros(iR.K); e1[0] = trR.b_on[0] + 0.01
trR.step(0, e1)
ok1 = not trR.on[0]
e2 = np.zeros(iR.K); e2[0] = iR.cap[0]
trR.step(1, e2)
sR = P.greedy(dR, W.Run(iR, dR, cRx)); rR = W.settle(iR, dR, sR, cRx)
check("18 重启能耗 > 门槛:够门槛不开机,充满才开机;整段电量不为负、守恒", ok1 and bool(trR.on[0]) and trR.b[0] >= 0 and rR["ebal_resid"] <= 1e-9,
      f"重启次数 {rR['restarts']}")
print("全部通过" if ok_all else "有不过项")
sys.exit(0 if ok_all else 1)
