"""sim_v2/config.py —— 一次运行的全部开关(世界模型 + 观测 + 硬件 + 结算口径)。

约定:
- 全部开关的默认值 = 基准口径(线性整流 η=0.5、理想节点、调度器知道真电量、无定位误差、无阵列误差、无衰落、
  调度与结算同一溢出阈值 ε=0.01、时隙 1 s、λ=0.5、储能 300 s 负载)。默认配置下各方法必须与前期结果逐位相同(见 regress.py)。
- 单位:功率 W,能量 J,时间 s,角度 度(deg),增益 dB,门槛按占 C 的比例,重启能耗按“几秒本节点负载”。
- 每个开关只影响自己那一块,随机数各用独立流(world.py 文件头列出),开一个开关不改变其他任何随机数。
- cfg_hash:配置规范化 JSON 的 sha1(前 12 位),写进每一行结果。
"""
from __future__ import annotations

import copy
import hashlib
import json

# ── 整流曲线(η(P)=η_max/(1+exp(−s(P_dBm−P_half))),输出 = min(P·η(P), m_w))─────────────────────
#   xiaoA:Xiao et al., IEEE MWTL 34(1):107–110, 2024 实测拟合(主曲线,拟合 0~17 dBm,输出封顶 17 dBm×61.9% ≈ 31 mW)
#   yuB  :Yu et al., JEWA 29(8):977–991, 2015 实测拟合(敏感性,拟合 0~15 dBm,封顶 15 dBm×72.1% ≈ 23 mW)
#   prelimA / prelimB:早期占位曲线,只为与前期结果逐位回归保留;prelimB 的参数等于“比全部已发表实测都悲观的压力档”
RECT_CURVES = {
    "xiaoA": dict(eta_max=0.658, p_half_dbm=-1.9, s=0.148, m_w=round(10 ** 1.7 * 1e-3 * 0.619, 6)),   # 17 dBm × 61.9% = 0.031023 W
    "yuB": dict(eta_max=0.784, p_half_dbm=-0.9, s=0.154, m_w=round(10 ** 1.5 * 1e-3 * 0.721, 6)),     # 15 dBm × 72.1% = 0.022800 W
    "prelimA": dict(eta_max=0.75, p_half_dbm=0.0, s=0.187, m_w=0.040),
    "prelimB": dict(eta_max=0.70, p_half_dbm=5.0, s=0.187, m_w=0.025),
}

DEFAULT = dict(
    # 世界模型
    rect=None,            # None=线性(η=0.5 常数);或 RECT_CURVES 的键;或 dict(eta_max,p_half_dbm,s,m_w)
    rect_rescale=True,    # 非线性整流时按同一 ρ_net 重标负载
    node=None,            # None=理想节点;dict(h_on=开机门槛占 C 比例, e_rst_s=重启耗能折合几秒本节点负载)
    gerr_db=0.0,          # 收端静态增益失配 σ(dB,每节点一次抽取,调度器不知道)
    gerr_mode="rf_mean1", # "rf_mean1"(正式):增益乘在整流器的射频输入上(失配来自天线/匹配,物理上作用在进整流器之前),
                          #   并按对数正态的解析均值归一(E[g]=1,标称模型平均无偏);"out_raw":乘在整流输出上、不归一(只为回归)
    fade=None,            # None=无衰落;dict(K_db=莱斯 K 因子 dB):时变莱斯空间衰落(world.fade_gain),调度器不知道
    # 观测
    obs=None,             # None=调度器知道真电量;dict(period=s, delay=s, loss=丢包率, noise=噪声 σ 占 C, mode="dr"|"hold",
                          #   rng="shared"(缺省,丢包/噪声按 (节点, 第几次上报) 预抽,各方法共用)|"seq"(按实际上报依次抽,只为回归),
                          #   e_rep=每次上报耗能 J(0=不扣), dr_node=航位推算是否跟踪门槛节点开关机)
    pos_sigma=0.0,        # 沿线弧长(托盘定位)的估计误差 σ(m):托盘移动的秒重抽 N(0,σ²),停住时保持上一读数;
                          #   二维位置由带误差的弧长换算;所有方法(含 Fluid 格位、预测器)都只读带误差的弧长/位置
    # 硬件
    arr=None,             # None=理想阵列;dict(phase_deg=阵元相位误差 σ, amp_db=阵元幅度误差 σ(dB), fail=阵元失效比例),每台发射机一次抽取、全程固定
    # 结算/调度口径
    eps_sched=0.01,       # 调度器用的溢出稀疏化阈值(实例生成、负载标定始终用 0.01,不随它变)
    eps_settle=None,      # 结算用的溢出阈值;None=与 eps_sched 相同
    dt=1.0,               # 时隙长度 s:1=原模型;整数 ≥2=每 dt 秒决策一次、物理仍按 1 s 结算;0.5=实例细化到半秒;切换损失固定 1/12 s
    lam=0.5,              # J=(1−λ)·mean U + λ·max U(结算);P-DWS 的 λ 由方法参数 lam 给(默认跟这里一致)
    autonomy_s=300.0,     # 储能 C = autonomy_s × 本节点负载
    b0_ref_s=None,        # None=初始电量随 C 等比;数值(C1 用 300)= 初始电量固定为“C/ℓ=b0_ref_s 时的绝对值”,超过 C 截到 C
    data_rate_hz=1.0,     # 丢失数据量按 每秒 data_rate_hz 个样本 × 断电秒数(+门槛模型下掉电时丢掉的未上报缓存)
    agg_lb=False,         # 是否另算总能量平衡下界与事后 D/S_av(每实例约 1～6 s)
)

_ALLOWED_DT = (0.5, 1.0, 2.0, 5.0)


def make_cfg(**kw) -> dict:
    """默认值 + 覆盖项;校验键名、取值范围。返回新 dict(深拷贝)。"""
    bad = set(kw) - set(DEFAULT)
    assert not bad, f"未知开关 {bad}"
    c = copy.deepcopy(DEFAULT)
    c.update(copy.deepcopy(kw))
    validate(c)
    return c


def rect_params(c):
    r = c["rect"]
    if r is None:
        return None
    if isinstance(r, str):
        assert r in RECT_CURVES, r
        return dict(RECT_CURVES[r])
    assert set(r) == {"eta_max", "p_half_dbm", "s", "m_w"}, r
    return dict(r)


def validate(c):
    rect_params(c)
    if c["node"] is not None:
        assert set(c["node"]) == {"h_on", "e_rst_s"}, c["node"]
        assert 0.0 < c["node"]["h_on"] < 1.0 and c["node"]["e_rst_s"] >= 0.0
    if c["obs"] is not None:
        o = c["obs"]
        need = {"period", "delay", "loss", "noise", "mode"}
        assert need <= set(o) <= need | {"e_rep", "dr_node", "rng"}, o
        assert o.get("rng", "shared") in ("shared", "seq")
        assert int(o["period"]) >= 1 and int(o["delay"]) >= 0 and 0.0 <= o["loss"] < 1.0 and o["noise"] >= 0.0
        assert o["mode"] in ("dr", "hold")
        assert o.get("e_rep", 0.0) >= 0.0
    assert c["gerr_db"] >= 0.0 and c["pos_sigma"] >= 0.0 and c["gerr_mode"] in ("rf_mean1", "out_raw")
    assert c["b0_ref_s"] is None or c["b0_ref_s"] > 0
    if c["fade"] is not None:
        assert set(c["fade"]) == {"K_db"}, c["fade"]
        float(c["fade"]["K_db"])
    if c["arr"] is not None:
        assert set(c["arr"]) <= {"phase_deg", "amp_db", "fail"}, c["arr"]       # 幅度误差按功率的解析均值归一(E[|w|²]=1)
        assert 0.0 <= c["arr"].get("fail", 0.0) < 1.0
    assert c["eps_sched"] >= 0.0 and (c["eps_settle"] is None or c["eps_settle"] >= 0.0)
    assert float(c["dt"]) in _ALLOWED_DT, f"dt 只支持 {_ALLOWED_DT}"
    assert 0.0 <= c["lam"] <= 1.0 and c["autonomy_s"] > 0 and c["data_rate_hz"] >= 0


def is_default_world(c) -> bool:
    """除 λ、agg_lb 外全部为默认值(结算物理与基准口径相同)。"""
    return all(c[k] == DEFAULT[k] for k in DEFAULT if k not in ("lam", "agg_lb"))


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cfg_hash(obj) -> str:
    return hashlib.sha1(canon(obj).encode()).hexdigest()[:12]
