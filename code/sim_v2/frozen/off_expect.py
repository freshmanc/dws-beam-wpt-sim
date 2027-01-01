"""10-12 设计 J1:发射器预期停机秒占比 ē_n,供 calib="phys_open_spill_net" 标定负载。
由已知的人员进入过程用独立随机流蒙特卡洛估计:make_instance(spill=False, calib="phys_open") 种子 9_000_000+i(i<N_DRAW),取 avail 全程均值。
与任何正式实例的实际停机无关。存档写入全部设定,读取时逐项比对,不符即报错(评审 review_design_J 必修 3)。
用法:python off_expect.py N K sc NPROC [--q 2 --scan 45 --speed 0.2 --st_mult 2 ...] 由调用脚本的 setup()/inst_kw() 决定设定,见 compute()。"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import json, hashlib
import numpy as np

N_DRAW = 200
SEED0 = 9_000_000
_DIR = os.path.dirname(os.path.abspath(__file__))


def _comp_sha(N, kw):
    """合规表文件内容的 sha1(评审 J1 必修 1:重算合规表时不得悄悄读旧 ē)。"""
    import sim
    q = sim.Q_COMP if kw.get("comp_table") is None else kw["comp_table"]
    if q == "geom":
        return "geom"
    f = os.path.join(_DIR, f"compliance_q{float(q):g}.json")          # 与 sim.load_compliance 同名规则
    return hashlib.sha1(open(f, "rb").read()).hexdigest()


def _setting(N, K, T, kw):
    """决定停机分布的全部设定(含模块全局)。kw 为正式实例的 make_instance 参数(spill/calib/off_expect 除外)。"""
    import sim
    kw = {k: v for k, v in kw.items() if k not in ("spill", "calib", "off_expect")}
    return dict(N=N, K=K, T=T, kw={k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(kw.items())},
                Q_SCAN=sim.Q_SCAN, SCAN_MAX_DEG=sim.SCAN_MAX_DEG, SPEED=sim.SPEED, FIELD=float(sim.FIELD),
                STATION_ARCS=[round(float(a), 9) for a in sim.STATION_ARCS], Q_COMP=getattr(sim, "Q_COMP", None),
                COMP_SHA=_comp_sha(N, kw), WALK_SPEED=float(sim.WALK_SPEED), H_TX=float(sim.H_TX), LOOP_LEN=round(float(sim.LOOP_LEN), 9),   # 评审 J1 必修 1 + 建议
                n_draw=N_DRAW, seed0=SEED0)


def _path(setting):
    h = hashlib.sha1(json.dumps(setting, sort_keys=True).encode()).hexdigest()[:12]
    return os.path.join(_DIR, f"off_expect_N{setting['N']}_{h}.json")


def _one(args):
    N, K, T, kw, i = args
    import sim
    kw = dict(kw); kw.update(spill=False, calib="phys_open")
    ins = sim.make_instance(N, K, T, 1.0, SEED0 + i, **kw)
    return (1.0 - ins.avail.mean(axis=1)) if ins.avail is not None else np.zeros(N)


def compute(N, K, T, kw, setup, nproc=10):
    """setup:无参、可 pickle 的函数(用 functools.partial,不要 lambda),在每个子进程里设好模块全局(set_phys/set_line/set_scale),须与正式实例一致。"""
    from multiprocessing import Pool
    assert kw.get("stop_mode", "legacy") != "legacy", "legacy 停机 avail 为 None,ē 会算成 0"
    setup()
    st = _setting(N, K, T, kw)
    with Pool(nproc, initializer=setup) as p:
        offs = np.array(p.map(_one, [(N, K, T, kw, i) for i in range(N_DRAW)]))
    out = dict(setting=st, e=offs.mean(axis=0).tolist(), se=(offs.std(axis=0, ddof=1) / np.sqrt(N_DRAW)).tolist(),
               mean_all=float(offs.mean()), sd_inst=float(offs.mean(axis=1).std(ddof=1)))
    json.dump(out, open(_path(st), "w"), indent=1)
    return out


def load(N, K, T, kw):
    """在已设好模块全局的进程里调用;设定不符或缺档即报错。"""
    st = _setting(N, K, T, kw)
    p = _path(st)
    if not os.path.exists(p):
        raise FileNotFoundError(f"无此设定的 ē 存档,先跑 compute:{p}")
    d = json.load(open(p))
    if d["setting"] != json.loads(json.dumps(st)):
        raise ValueError("ē 存档设定与当前不符")
    return np.array(d["e"])
