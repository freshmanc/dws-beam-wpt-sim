"""addendum_G/G_run.py —— 预注册补充 G 的跑法和种子保护。以 addendum_F/F_run.py 为底改。

用法(核和线程数由本脚本自己绑定:核 5-9、15-17,每进程单线程,最多 8 个进程):
  python G_run.py occ    SPEC.json NPROC [--formal]            生成占用样本缓存(每个 N、种子、样本序号一份,只生成 spec 里最大的 M 份)
  python G_run.py cache  SPEC.json NPROC [--formal]            生成 Greedy-P 预测量缓存(补充 E 已有的 H=300 缓存只读复用)
  python G_run.py run    SPEC.json OUT.jsonl NPROC [--formal] [--dry]
  python G_run.py check  SPEC.json OUT.jsonl                   只报计数,不显示 J 和能量
  python G_run.py regress OUT.jsonl […]                        读回归输出,逐位比对 spec 里的 pairs(§8 第 3、6 项)
  python G_run.py manifest                                     打印附录要用的机器可读行

SPEC:{"exp":"G"|"REG"|"SMOKE","stage","purpose":"dev"|"regress"|"formal","seeds":[lo,hi),"cases","rhos","cfgs","arms":[[别名,方法,参数],…],
       "timeout_s":7200, "pairs"(回归用;[新, 对照, "3"|"6"|"说明"]), "cache_hmax"(Greedy-P 用)}
  参数里只要有一个 null(还没填)就拒绝运行。
规则文件没冻结(PREREG_SHA 为空)时,只放行 exp = SMOKE、REG;选参、确认、正式一律拒绝。

种子保护(guarded_prepare、guarded_occ_sample 是仅有的两个实例入口;跑实例、做占用样本、做预测量缓存都走它们;没过 set_guard 一律拒绝):
  84000–84079:须 purpose=formal 且带 --formal,规则文件 SHA-256、附录、spec、两个代码版本全部对得上;每生成一个实例或占用样本先往 G_formal_runs.log 写一行;
  91000–91019:dev / regress(选参只许 91000–91009,确认只许 91010–91019);其余一律拒绝,包括 80000–83999。没有备用种子。
  锁文件是本目录的 G_LOCK.txt,不碰 sim_v2/、addendum/、addendum_F/ 和 prereg_frozen/。
附录(PREREG_ADDENDUM_G_v1_附录.md,同名 .sha256)须含下列行:
  prereg_sha256: <64 位>            code_sha: <12 位>
  addendum_sha256: <64 位> <文件名>  (本目录全部 .py,每个一行)
  spec_sha256: <64 位> <文件名>

省时间的两处共用(只省重复计算,结果逐位不变,由 §8 第 1 项对冻结代码核):
  1. 每个子进程只跑一个实例;进程内把 beam.spill_matrix 的结果按输入记住(install_memo),各臂和重放不再重算同一时刻的溢出矩阵。不改冻结文件。
  2. 同一实例里 Fluid-RS-X 各组共用线性规划的解(键 = L、c、M、停机组合)。所以求解耗时记在第一个用到它的臂上。
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import fcntl
import getpass
import glob
import hashlib
import inspect
import itertools
import json
import math
import platform
import re
import resource
import signal
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

sys.dont_write_bytecode = True                              # 不往 sim_v2/__pycache__ 写东西
HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(os.path.dirname(HERE), "sim_v2")
sys.path[:0] = [HERE, SIM_DIR]
import _paths  # noqa: E402,F401
import sim  # noqa: E402
import policies as P  # noqa: E402
from config import make_cfg, cfg_hash, canon  # noqa: E402
from provenance import code_manifest  # noqa: E402
from run import sched_sha, _CMP_KEYS, _Timeout, _alarm  # noqa: E402
import add_policies as AP  # noqa: E402
import F_policies as FP  # noqa: E402
import G_policies as GP  # noqa: E402
import add_log as AL  # noqa: E402

CORES = {5, 6, 7, 8, 9, 15, 16, 17}
FROZEN_CODE = "a2a4f352f7ba"
PREREG = os.path.join(HERE, "PREREG_ADDENDUM_G_v1.md")
PREREG_SHA = "1d078f51e304a130fc78147ad10d429fbd6fbf45e76961b45e655a2ded3c7f94"      # 第一次冻结的值;空 = 没冻结
APPENDIX = os.path.join(HERE, "PREREG_ADDENDUM_G_v1_附录.md")
LOCK = os.path.join(HERE, "G_LOCK.txt")
RUNLOG = os.path.join(HERE, "G_formal_runs.log")
CACHE = os.path.join(HERE, "cache_fut")
CACHE_OCC = os.path.join(HERE, "cache_occ")
CACHE_E = os.path.join(os.path.dirname(HERE), "addendum", "cache_fut")      # 补充 E 的缓存,只读,只用 H=300 的
FORMAL_SEEDS, TUNE_SEEDS, CONFIRM_SEEDS = (84000, 84080), (91000, 91010), (91010, 91020)
COPIED = {"add_policies.py": "4592ff0568116eea128adb1659b1e37ca2720b33420c17f3e34f727dabbd2876",      # 与补充 E 附录里的值相同
          "add_log.py": "b71d5a8cf170415b15f21648463d869b076d2f498509cbb7903e249420804bab",
          "F_policies.py": "192f722e3d86d720fa53ff348efb72fbeec34c0e5bf6981972b2625e519aa169",      # 与补充 F 附录里的值相同
          "F_summ.py": "9c9f7b430c33ca1ff44e25d4cd4bf8299ca6c888e7ab82ad0d955acd28f0450f"}
T_RUN, T_SCORE = 3910, 3600
M_MAX = 16
CACHE_TIMEOUT = 6 * 3600


def sha256_file(p):
    from provenance import original_digest                     # 公开版:改过注释的副本按 ../PUBLIC_EDITS.json 还原成原件的校验码
    return original_digest(p, "sha256")


def add_manifest():
    """本目录全部 .py 的 SHA-256 清单与其总版本号(前 12 位)。"""
    man = {os.path.basename(f): sha256_file(f) for f in sorted(glob.glob(os.path.join(HERE, "*.py")))}
    return hashlib.sha256(canon(man).encode()).hexdigest()[:12], man


# ── 种子保护 ──────────────────────────────────────────────────────────────────
_G = {}


def set_guard(purpose, seeds, spec_name="", formal=None):
    """核过一次后记在进程全局量里,子进程随 fork 继承。seeds:[lo,hi)。"""
    lo, hi = seeds
    assert lo < hi
    for s in range(lo, hi):
        _allowed(s, purpose, formal)
    _G.clear()
    _G.update(purpose=purpose, seeds=(lo, hi), spec=spec_name, formal=formal)


def _allowed(seed, purpose, formal):
    if FORMAL_SEEDS[0] <= seed < FORMAL_SEEDS[1]:
        if purpose != "formal" or not formal:
            raise SystemExit(f"种子 {seed} 是补充 G 的正式段:须 purpose=formal 且带 --formal")
    elif purpose == "formal":
        raise SystemExit(f"purpose=formal 只许 84000–84079,不许 {seed}")
    elif not TUNE_SEEDS[0] <= seed < CONFIRM_SEEDS[1]:
        raise SystemExit(f"种子 {seed} 不许用:补充 G 只许开发 91000–91019、正式 84000–84079")


def _enter(N, seed, what):
    """两个实例入口共用:核种子;正式种子先写一行日志。"""
    if not _G or not _G["seeds"][0] <= seed < _G["seeds"][1]:
        raise SystemExit(f"种子 {seed} 没有经过 set_guard 放行")
    _allowed(seed, _G["purpose"], _G["formal"])
    if FORMAL_SEEDS[0] <= seed < FORMAL_SEEDS[1]:
        f = _G["formal"]
        with open(RUNLOG, "a") as g:
            g.write(f"{time.strftime('%F %T')} {getpass.getuser()}@{platform.node()} pid{os.getpid()} spec{_G['spec']} N{N} {what} seed{seed} "
                    f"code{f['code']} add{f['add']} prereg{PREREG_SHA[:12]} appendix{f['appendix'][:12]}\n")


def guarded_prepare(N, K, sc, seed, rho, cfg):
    """实例入口之一:先核种子,再调冻结的 instance.prepare。"""
    _enter(N, seed, f"rho{rho}")
    from instance import prepare
    return prepare(N, K, sc, seed, rho, cfg, T_RUN, T_SCORE)


def occ_seed(seed, i):
    return 7_000_000 + 1000 * seed + i


def guarded_occ_sample(N, K, sc, seed, i):
    """实例入口之二:第 i 个占用样本。生成参数和随机种子照冻结的 policies._estimate_occ。"""
    assert 0 <= i < M_MAX
    _enter(N, seed, f"occ{i}")
    import instance as I
    I.setup(sc); I._compliance(N, sc)
    kw = I.inst_kw(); kw["spill"] = False
    if kw.get("calib") == "phys_open_spill":
        kw["calib"] = "phys_open"
    return sim.make_instance(N, K, T_RUN, 1.0, occ_seed(seed, i), **kw)


def _with_sha(p):
    s = p.rsplit(".", 1)[0] + ".sha256"
    assert os.path.exists(p), f"缺 {p}"
    h = sha256_file(p)
    assert os.path.exists(s) and open(s).read().split()[0] == h, f"{os.path.basename(p)} 与其 .sha256 不符或缺 .sha256"
    return h


def parse_appendix(txt):
    def one(key, n):
        r = re.findall(rf"^{key}:\s*([0-9a-f]{{{n}}})\s*$", txt, flags=re.M)
        assert len(r) == 1, f"附录里须恰好一行 {key}:(找到 {len(r)} 行)"
        return r[0]
    def many(key):
        d = {}
        for h, name in re.findall(rf"^{key}:\s*([0-9a-f]{{64}})\s+(\S+)\s*$", txt, flags=re.M):
            assert name not in d, f"附录里 {name} 出现两次"
            d[name] = h
        assert d, f"附录里没有 {key} 行"
        return d
    return dict(prereg=one("prereg_sha256", 64), code=one("code_sha", 12), add=many("addendum_sha256"), specs=many("spec_sha256"))


def formal_check(spec, spec_path):
    """§9:规则文件 SHA-256、附录、spec、两个代码版本都对得上才放行;第一次放行时写本目录的锁文件。"""
    assert PREREG_SHA and _with_sha(PREREG) == PREREG_SHA, "规则文件没冻结或 SHA-256 与冻结值不符"
    ah = _with_sha(APPENDIX)
    a = parse_appendix(open(APPENDIX, encoding="utf-8").read())
    assert a["prereg"] == PREREG_SHA, "附录写的 prereg_sha256 不符"
    code = code_manifest()[0]
    assert code == FROZEN_CODE == a["code"], f"冻结代码版本不符:当前 {code},附录 {a['code']}"
    add, man = add_manifest()
    assert man == a["add"], f"addendum_G/ 的 .py 与附录清单不符:{sorted(k for k in set(man) | set(a['add']) if man.get(k) != a['add'].get(k))}"
    name = os.path.basename(spec_path)
    assert a["specs"].get(name) == sha256_file(spec_path), f"spec {name} 不在附录清单里或 SHA-256 不符"
    if os.path.exists(LOCK):
        assert open(LOCK).read().split()[0] == ah, "附录 SHA-256 与 G_LOCK.txt 不同"
    else:
        with open(LOCK, "x") as f:
            f.write(f"{ah} {os.path.basename(APPENDIX)} {time.strftime('%F %T')}\n")
    return dict(exp=spec["exp"], code=code, add=add, appendix=ah)


# ── 方法表 ───────────────────────────────────────────────────────────────────
def _chk(name):                                              # §8 第 3 项检查用的方法,用到时才导入
    def f(dec, run, **kw):
        import G_checks
        return getattr(G_checks, name)(dec, run, **kw)
    return f


METHODS = {
    "pdws": ("pdws", P.pdws, P.PDWS_SPECS["pdws"]), "dws0": ("dws0", P.dws0, {}),
    # 补充 F 的三个采用版(greedy_x 须在参数里写 spill_aware=true)
    "soc_s": ("soc", FP.soc_s, {}), "greedy_x": ("greedy", AP.greedy_x, {}), "gpred_s": ("gpred", FP.gpred_s, {}),
    "fluid_x": ("fluid", GP.fluid_x, {}),
}
REG_METHODS = {"fluid_x0": ("fluid", _chk("fluid_x0"), {}), "fluid_pos": ("fluid", GP.fluid_x, {"B": "Bpos"})}      # 只许 purpose=regress
ALL_METHODS = {**METHODS, **REG_METHODS}


def nulls(o, path="arms"):
    if o is None:
        return [path]
    if isinstance(o, dict):
        return [x for k, v in o.items() for x in nulls(v, f"{path}.{k}")]
    if isinstance(o, list):
        return [x for i, v in enumerate(o) for x in nulls(v, f"{path}[{i}]")]
    return []


def check_spec(spec):
    assert (spec["exp"], spec["purpose"]) in (("G", "dev"), ("G", "formal"), ("REG", "regress"), ("SMOKE", "dev")), "exp 与 purpose 不配"
    if spec["exp"] == "G":
        if not PREREG_SHA:
            raise SystemExit("规则文件还没冻结(PREREG_SHA 为空):选参、确认、正式一律拒绝,只放行 SMOKE、REG")
        st = spec["stage"]
        want = FORMAL_SEEDS if spec["purpose"] == "formal" else CONFIRM_SEEDS if st == "confirm" else TUNE_SEEDS
        assert (st == "formal") == (spec["purpose"] == "formal") and (st in ("formal", "confirm", "tune1", "tune2")), st
        assert tuple(spec["seeds"]) == want, f"{st} 的种子段须是 {want},spec 写的是 {spec['seeds']}"
    miss = nulls(spec["arms"])
    if "cache_hmax" in spec and spec["cache_hmax"] is None:
        miss.append("cache_hmax")
    if miss:
        raise SystemExit(f"spec {spec['exp']}/{spec['stage']} 还有 {len(miss)} 个参数没填,拒绝运行:{miss[:6]} …")
    al = [a[0] for a in spec["arms"]]
    assert len(set(al)) == len(al), "臂别名重复"
    for a, m, kw in spec["arms"]:
        assert m in (ALL_METHODS if spec["purpose"] == "regress" else METHODS), m
        if ALL_METHODS[m][0] == "fluid":
            assert {"c", "M", "m", "L", "D", "Q"} <= set(kw) and 1 <= kw["M"] <= M_MAX, f"{a}:Fluid-RS-X 的参数必须写全"
            assert kw.get("B") in ("B0", "B1", "B2", "B3") or m == "fluid_pos", f"{a}:B 不对"
            assert not {"spill", "extra", "lp", "occ"} & set(kw), a


# ── 预测量缓存 ──────────────────────────────────────────────────────────────
def traj_sha(inst):
    """预测量用到的全部输入(轨迹、停机、人员事件、几何)的 sha1;与 ρ、整流曲线、电量无关。"""
    h = hashlib.sha1()
    for a in (inst.tx, inst.arc, inst.avail, inst.on, inst.present, inst.person_pos):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(json.dumps([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in e.items()} for e in inst.person_events], sort_keys=True).encode())
    return h.hexdigest()


def fut_ver():
    return hashlib.sha1((FROZEN_CODE + inspect.getsource(AP.build_fut)).encode()).hexdigest()[:12]


def fut_path(N, seed, hmax, base=None):
    return os.path.join(base or CACHE, f"fut_N{N}_s{seed}_H{hmax}_{fut_ver()}.npz")


def fut_find(N, seed, hmax):
    """先找自己的缓存,再找补充 E 的 H=300 缓存(文件名里带版本号,版本不同就找不到);都没有返回 None。"""
    for f in (fut_path(N, seed, hmax), fut_path(N, seed, 300, CACHE_E)):
        if os.path.exists(f):
            return f
    return None


def cache_job(c):
    N, K, sc, seed, hmax = c
    t0 = time.time()
    try:
        signal.signal(signal.SIGALRM, _alarm); signal.setitimer(signal.ITIMER_REAL, CACHE_TIMEOUT)
        inst, dec, *_ = guarded_prepare(N, K, sc, seed, 1.0, make_cfg())
        t1 = time.time()
        hs = [h for h in AP.FUT_HS if h <= hmax]
        fut = AP.build_fut(dec, hs)
        f = fut_path(N, seed, hmax)
        tmp = f + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, fut=fut, hs=np.array(hs), traj=np.array(traj_sha(dec)))
        os.replace(tmp, f)
        return N, seed, round(t1 - t0, 1), round(time.time() - t1, 1), ""
    except _Timeout:
        return N, seed, 0, round(time.time() - t0, 1), "timeout"
    except Exception:
        return N, seed, 0, round(time.time() - t0, 1), traceback.format_exc()[-800:]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def load_fut(dec, seed, hmax):
    """返回 ({H: 表}, 来源文件)。轨迹哈希必须和本实例相同。"""
    f = fut_find(dec.N, seed, hmax)
    assert f, f"缺预测量缓存 N{dec.N} s{seed} H{hmax}"
    with np.load(f) as z:
        assert str(z["traj"]) == traj_sha(dec), f"缓存的轨迹与本实例不同:{f}"
        fut = z["fut"]
        return {int(h): fut[i] for i, h in enumerate(z["hs"])}, os.path.relpath(f, os.path.dirname(HERE))


# ── 占用样本 ────────────────────────────────────────────────────────────────
def occ_ver():
    return hashlib.sha1((FROZEN_CODE + inspect.getsource(guarded_occ_sample) + json.dumps([T_RUN, P._OCC_FIELDS])).encode()).hexdigest()[:12]


def occ_path(N, seed, i):
    return os.path.join(CACHE_OCC, f"occ_N{N}_s{seed}_i{i:02d}_{occ_ver()}.npz")


def occ_fields(ins):
    return json.dumps({f: getattr(ins, f) for f in P._OCC_FIELDS}, sort_keys=True, default=str)


def need_M(spec):
    """这个 spec 要用到的最多样本数(没有 Fluid-RS-X 就是 0)。"""
    return max([a[2]["M"] for a in spec["arms"] if ALL_METHODS[a[1]][0] == "fluid"], default=0)


def occ_job(c):
    N, K, sc, seed, i = c
    t0 = time.time()
    try:
        signal.signal(signal.SIGALRM, _alarm); signal.setitimer(signal.ITIMER_REAL, CACHE_TIMEOUT)
        ins = guarded_occ_sample(N, K, sc, seed, i)
        a = ins.avail.mean(axis=1) if ins.avail is not None else np.ones(N)
        f = occ_path(N, seed, i)
        tmp = f + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, arc=ins.arc, a=a, fields=np.array(occ_fields(ins)), id=np.array([N, K, sc, seed, i, occ_seed(seed, i)]))
        os.replace(tmp, f)
        return N, seed, i, round(time.time() - t0, 1), ""
    except _Timeout:
        return N, seed, i, round(time.time() - t0, 1), "timeout"
    except Exception:
        return N, seed, i, round(time.time() - t0, 1), traceback.format_exc()[-800:]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def load_occ(inst, sc, seed, want):
    """由缓存的样本算 {(M, c): (occ, a)},want 是要用的 (M, c)。逐样本累加的顺序照冻结的 _estimate_occ;M=4 用的是前 4 个样本。
    另返回实际读到的样本的随机种子(取自缓存文件)。"""
    smp, seeds = [], []
    for i in range(max(M for M, _ in want)):
        f = occ_path(inst.N, seed, i)
        assert os.path.exists(f), f"缺占用样本 N{inst.N} s{seed} i{i}"
        with np.load(f) as z:
            assert z["id"].tolist() == [inst.N, inst.K, sc, seed, i, occ_seed(seed, i)] and str(z["fields"]) == occ_fields(inst), f"占用样本的参数与实例不一致:{f}"
            smp.append((z["arc"], z["a"])); seeds.append(int(z["id"][5]))
    out = {}
    for c in sorted({c for _, c in want}):
        C = int(np.ceil(sim.LOOP_LEN / c))
        occ = np.zeros((inst.K, C)); a = np.zeros(inst.N)
        for i, (arc, ai) in enumerate(smp):
            cc = P._cells(arc, c)
            for k in range(inst.K):
                occ[k] += np.bincount(cc[k], minlength=C) / inst.T
            a += ai
            if (i + 1, c) in want:
                out[i + 1, c] = (occ / (i + 1), a / (i + 1))
    return out, seeds


def install_memo():
    """进程内记住 beam.spill_matrix 对同一组位置的结果(返回只读数组)。子进程只跑一个实例就退出,表随之释放;线性规划的大格表不记。"""
    import beam
    orig, tab = beam.spill_matrix, {}

    def memo(tx_xy, rx_xy, nel=beam.NEL, eps=beam.SPILL_EPS):
        if len(rx_xy) > 40:
            return orig(tx_xy, rx_xy, nel, eps)
        k = (tx_xy.tobytes(), rx_xy.tobytes(), nel, eps, sim.Q_SCAN, sim.SCAN_MAX_DEG)
        if k not in tab:
            tab[k] = orig(tx_xy, rx_xy, nel, eps); tab[k].flags.writeable = False
        return tab[k]
    beam.spill_matrix = memo


# ── 单个实例 ──────────────────────────────────────────────────────────────────
def sched_dir(out):
    return out.rsplit(".jsonl", 1)[0] + ".sched"


def sched_name(d):
    return f"N{d['N']}_s{d['seed']}_r{d['rho_net']:g}_{d['label']}.npz"


def run_arm(arm, inst, dec, ctx, r, tl, fut, occ, lp, scheds):
    alias, name, extra = arm
    kind, fn, base = ALL_METHODS[name]
    kw = dict(base, **extra)
    t0 = time.time()
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, tl)
        if kind == "gpred":
            kw["fut_tab"] = fut[kw.pop("H")]
        elif kind == "fluid":
            kw.update(occ=occ[kw["M"], kw["c"]][0], lp=lp)
        diag = {} if kind == "pdws" else None
        if diag is not None:
            kw["diag"] = diag
        run = AL.CountRun(inst, dec, ctx)
        sched = fn(dec, run, **kw)
        s8 = sched.astype(np.int8)
        assert np.array_equal(s8, sched)
        out, e = AL.replay(inst, dec, s8.astype(sched.dtype), ctx)            # 按存档格式的排程重放
        signal.setitimer(signal.ITIMER_REAL, 0)
        U = out.pop("U")
        if not (math.isfinite(out["J"]) and np.isfinite(U).all()):
            r["err"][alias] = "NaN/inf"; return
        lv = run.truth.result()
        bad = [k for k in _CMP_KEYS if lv.get(k) != out.get(k)]
        r["J"][alias], r["U"][alias], r["sha"][alias], r["E"][alias] = out.pop("J"), U, sched_sha(sched), e
        r["m"][alias] = out
        r["consist"][alias] = "ok" if not bad else f"不一致:{bad}"
        be = AL.compare_live(run, e, ctx)
        r["econsist"][alias] = "ok" if not be else f"不一致:{be}"
        scheds[alias] = s8
        if diag is not None:
            r["diag"][alias] = diag
    except _Timeout:
        r["err"][alias] = "timeout"
    except Exception:
        r["err"][alias] = traceback.format_exc()[-1500:]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        r["sec"][alias] = round(time.time() - t0, 2)


def job(c):
    (N, K, sc), seed, rho, label, cfg, spec, meta, out_path = c
    arms = spec["arms"]
    r = dict(exp=spec["exp"], stage=spec["stage"], purpose=spec["purpose"], N=N, K=K, sc=sc, seed=seed, rho_net=rho, T=T_RUN, T_score=T_SCORE,
             label=label, cfg=cfg, cfg_hash=cfg_hash(cfg), arms=arms, arms_hash=cfg_hash(arms), **meta,
             J={}, U={}, m={}, E={}, sha={}, sec={}, err={}, diag={}, consist={}, econsist={}, info={},
             env=dict(py=platform.python_version(), numpy=np.__version__, host=platform.node()), t_start=time.strftime("%F %T"))
    try:
        install_memo()
        t0 = time.time()
        inst, dec, ctx, _, _, info = guarded_prepare(N, K, sc, seed, rho, cfg)
        r["info"] = dict(info, prep_sec=round(time.time() - t0, 1), lbar_J=float(inst.load.mean() * ctx.dt))
        fut = None
        if any(ALL_METHODS[a[1]][0] == "gpred" for a in arms):
            fut, r["info"]["fut_file"] = load_fut(dec, seed, spec["cache_hmax"])
        want = {(a[2]["M"], a[2]["c"]) for a in arms if ALL_METHODS[a[1]][0] == "fluid"}
        t0 = time.time()
        occ, lp = None, {}
        if want:
            occ, r["info"]["occ_seeds"] = load_occ(dec, sc, seed, want)
        r["info"]["occ_sec"] = round(time.time() - t0, 2)
        scheds = {}
        for a in arms:
            run_arm(a, inst, dec, ctx, r, spec.get("timeout_s", 7200), fut, occ, lp, scheds)
        r["info"].update(lp_n=len(lp), patterns=len({k[-1] for k in lp}), maxrss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
        d = sched_dir(out_path)
        np.savez_compressed(os.path.join(d, sched_name(r)), **scheds)
    except Exception:
        r["err"]["inst"] = traceback.format_exc()[-1500:]
    return r


# ── 展开、去重、计数 ──────────────────────────────────────────────────────────
def expand(spec):
    lo, hi = spec["seeds"]
    return [((N, K, sc), seed, rho, lab, make_cfg(**cf)) for (N, K, sc), seed, rho, (lab, cf)
            in itertools.product(spec["cases"], range(lo, hi), spec["rhos"], spec["cfgs"].items())]


def row_key(d):
    return (d["exp"], d["stage"], d["N"], d["K"], float(d["sc"]), d["seed"], d["rho_net"], d["label"], d["cfg_hash"], d["arms_hash"], d["code_sha"], d["add_sha"], d["prereg_sha256"])


def job_key(j, spec, meta):
    (N, K, sc), seed, rho, lab, cf = j
    return (spec["exp"], spec["stage"], N, K, float(sc), seed, rho, lab, cfg_hash(cf), cfg_hash(spec["arms"]), meta["code_sha"], meta["add_sha"], meta["prereg_sha256"])


def read_rows(path):
    if os.path.exists(path):
        for l in open(path):
            try:
                yield json.loads(l)
            except json.JSONDecodeError:                      # 被杀时写了一半的行
                continue


def tally(rows):
    """只数条数,不碰 J 和能量数值。"""
    c = dict(rows=0, entries=0, err=0, timeout=0, inst_err=0, consist_bad=0, econsist_bad=0, ebal_bad=0)
    for d in rows:
        c["rows"] += 1; c["entries"] += len(d["arms"])
        for m, v in d["err"].items():
            if m == "inst":
                c["inst_err"] += 1; c["err"] += len(d["arms"])
            else:
                c["timeout" if v == "timeout" else "err"] += 1
        c["consist_bad"] += sum(v != "ok" for v in d["consist"].values())
        c["econsist_bad"] += sum(v != "ok" for v in d["econsist"].values())
        c["ebal_bad"] += sum(not m["ebal_resid"] <= 1e-9 for m in d["m"].values())
    return c


def must_stop(c, planned_entries):
    """补充 E §5.4:出错(含超时)超过条目的 1%,或任何 consist 不一致、守恒残差 > 1e-9、发射能量两种算法不相等。"""
    return bool(c["consist_bad"] or c["econsist_bad"] or c["ebal_bad"] or c["err"] + c["timeout"] > 0.01 * planned_entries)


def check(spec, out):
    jobs = expand(spec)
    keys, rows = [], []
    for d in read_rows(out):
        keys.append(row_key(d)); rows.append(d)
    c = tally(rows)
    pe = len(jobs) * len(spec["arms"])
    c.update(planned_rows=len(jobs), planned_entries=pe, uniq=len(set(keys)), stop=must_stop(c, pe))
    c["done"] = c["rows"] == c["uniq"] == len(jobs) and not c["stop"]
    return c


# ── 主程序 ───────────────────────────────────────────────────────────────────
def setup_guard(spec, spec_path, formal):
    check_spec(spec)
    assert code_manifest()[0] == FROZEN_CODE, "sim_v2 的 code_sha 变了"
    for f, h in COPIED.items():
        assert sha256_file(os.path.join(HERE, f)) == h, f"{f} 与补充 E、F 的原件不同"
    if PREREG_SHA:
        assert sha256_file(PREREG) == PREREG_SHA, "规则文件的 SHA-256 与冻结值不符"
    assert (spec["purpose"] == "formal") == bool(formal), "purpose=formal 与 --formal 必须同时出现"
    fc = formal_check(spec, spec_path) if formal else None
    set_guard(spec["purpose"], spec["seeds"], os.path.basename(spec_path), fc)
    return dict(code_sha=FROZEN_CODE, add_sha=add_manifest()[0], prereg_sha256=PREREG_SHA or "未冻结", appendix_sha256=(fc or {}).get("appendix"),
                spec=os.path.basename(spec_path), spec_sha256=sha256_file(spec_path))


def bind(nproc):
    assert 1 <= nproc <= 8, "最多 8 个进程"
    os.sched_setaffinity(0, CORES)


def cmd_run(a):
    spec = json.load(open(a.spec))
    out = os.path.abspath(a.out)
    halted = out + ".HALTED"
    if os.path.exists(halted):
        raise SystemExit(f"{halted} 存在,先另行处理")
    meta = setup_guard(spec, a.spec, a.formal)
    jobs = expand(spec)
    if a.dry:
        print("计划行数", len(jobs), "条目", len(jobs) * len(spec["arms"])); return
    os.makedirs(sched_dir(out), exist_ok=True)
    f = open(out, "a+b")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)            # 同一个输出只许一个进程写
    if f.tell() > 0:
        f.seek(-1, 2)
        if f.read(1) != b"\n":
            f.write(b"\n"); f.flush()
    rows = list(read_rows(out))
    done = {row_key(d) for d in rows}
    c = tally(rows)
    pe = len(jobs) * len(spec["arms"])
    todo = [(k, s, rho, lab, cf, spec, meta, out) for (k, s, rho, lab, cf) in jobs if job_key((k, s, rho, lab, cf), spec, meta) not in done]
    todo.sort(key=lambda j: -j[0][0])
    json.dump(dict(code=code_manifest()[1], addendum_G=add_manifest()[1]), open(os.path.join(sched_dir(out), "MANIFEST.json"), "w"), indent=1, ensure_ascii=False)
    print(time.strftime("%F %T"), spec["exp"], spec["stage"], "jobs", len(todo), "skipped", len(done), "add", meta["add_sha"], flush=True)
    with Pool(a.nproc, maxtasksperchild=1) as p:
        for r in p.imap_unordered(job, todo):
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode()); f.flush()
            c1 = tally([r])
            c = {k: c[k] + c1[k] for k in c}
            print(time.strftime("%F %T"), r["N"], r["rho_net"], r["seed"], r["label"], "sec", round(sum(r["sec"].values()), 1), "err", list(r["err"]),
                  "bad", c1["consist_bad"] + c1["econsist_bad"] + c1["ebal_bad"], flush=True)          # 不显示 J 和能量
            if must_stop(c, pe):
                p.terminate()
                open(halted, "w").write(time.strftime("%F %T ") + json.dumps(c) + "\n")
                raise SystemExit("触发停止条件(补充 E §5.4):" + json.dumps(c))
    print("完成", json.dumps(check(spec, out), ensure_ascii=False), flush=True)


def cmd_occ(a):
    spec = json.load(open(a.spec))
    setup_guard(spec, a.spec, a.formal)
    os.makedirs(CACHE_OCC, exist_ok=True)
    lk = open(os.path.join(CACHE_OCC, ".lock"), "w")
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    M = need_M(spec)
    todo = [(N, K, sc, s, i) for (N, K, sc) in spec["cases"] for s in range(*spec["seeds"]) for i in range(M) if not os.path.exists(occ_path(N, s, i))]
    todo.sort(key=lambda c: -c[0])
    print(time.strftime("%F %T"), "占用样本", len(todo), "份,每个种子", M, "份", flush=True)
    bad = 0
    with Pool(a.nproc, maxtasksperchild=1) as p:
        for N, s, i, sec, e in p.imap_unordered(occ_job, todo):
            print(time.strftime("%F %T"), f"N{N} s{s} i{i} {sec}s", e, flush=True); bad += bool(e)
    if bad:
        raise SystemExit(f"占用样本出错 {bad} 份")
    print(time.strftime("%F %T"), "占用样本完成", flush=True)


def cmd_cache(a):
    spec = json.load(open(a.spec))
    setup_guard(spec, a.spec, a.formal)
    os.makedirs(CACHE, exist_ok=True)
    lk = open(os.path.join(CACHE, ".lock"), "w")
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hm = spec["cache_hmax"]
    todo = [(N, K, sc, s, hm) for (N, K, sc) in spec["cases"] for s in range(*spec["seeds"]) if not fut_find(N, s, hm)]
    todo.sort(key=lambda c: -c[0])
    print(time.strftime("%F %T"), "缓存", len(todo), "份,最长窗", hm, flush=True)
    bad = 0
    with Pool(a.nproc, maxtasksperchild=1) as p:
        for N, s, t1, t2, e in p.imap_unordered(cache_job, todo):
            print(time.strftime("%F %T"), f"N{N} s{s} 实例 {t1}s 预测 {t2}s", e, flush=True); bad += bool(e)
    if bad:
        raise SystemExit(f"缓存出错 {bad} 份")


def cmd_regress(outs):
    """每个 pair:实例数、排程 sha1 / J / U 全部逐位相同的实例数。标“说明”的 pair 只报有几个实例排程不同,不算过不过。"""
    ok, tot = True, {}
    for out in outs:
        tab, seen = {}, 0
        for d in read_rows(out):
            seen += 1
            if d["add_sha"] != add_manifest()[0]:
                raise SystemExit(f"{out} 里有别的代码版本的行,先清掉再跑回归")
            spec = json.load(open(os.path.join(HERE, "specs", d["spec"])))
            for new, ref, item in spec["pairs"]:
                t = tab.setdefault((item, new, ref), [0, 0, 0, 0, 0])
                t[0] += 1
                if new in d["J"] and ref in d["J"]:
                    s, j, u = d["sha"][new] == d["sha"][ref], d["J"][new] == d["J"][ref], d["U"][new] == d["U"][ref]
                    t[1] += s; t[2] += j; t[3] += u; t[4] += s and j and u
        ok &= seen > 0
        for (item, new, ref), t in tab.items():
            if item == "说明":
                print(f"说明  {new:14s} 对 {ref:14s} 实例 {t[0]:3d}  排程不同 {t[0] - t[1]:3d}(只作说明:真实溢出下 D 确实改变排程)")
                continue
            q = tot.setdefault(item, [0, 0]); q[0] += t[0]; q[1] += t[4]
            ok &= t[0] == t[4] > 0
            print(f"第 {item} 项 {new:14s} 对 {ref:14s} 实例 {t[0]:3d}  排程 {t[1]:3d}  J {t[2]:3d}  U {t[3]:3d}  全同 {t[4]:3d}  {'过' if t[0] == t[4] else '不过'}")
    print("回归:", ";".join(f"第 {k} 项 {v[1]}/{v[0]}" for k, v in sorted(tot.items())), "全部一致" if ok else "有不一致")
    return ok


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("run"); x.add_argument("spec"); x.add_argument("out"); x.add_argument("nproc", type=int)
    x.add_argument("--formal", action="store_true"); x.add_argument("--dry", action="store_true")
    x = sp.add_parser("occ"); x.add_argument("spec"); x.add_argument("nproc", type=int); x.add_argument("--formal", action="store_true")
    x = sp.add_parser("cache"); x.add_argument("spec"); x.add_argument("nproc", type=int); x.add_argument("--formal", action="store_true")
    x = sp.add_parser("check"); x.add_argument("spec"); x.add_argument("out")
    x = sp.add_parser("regress"); x.add_argument("outs", nargs="+")
    sp.add_parser("manifest")
    a = ap.parse_args()
    if a.cmd in ("run", "cache", "occ"):
        bind(a.nproc)
        dict(run=cmd_run, cache=cmd_cache, occ=cmd_occ)[a.cmd](a)
    elif a.cmd == "check":
        c = check(json.load(open(a.spec)), a.out); print(json.dumps(c, ensure_ascii=False)); sys.exit(0 if c["done"] else 1)
    elif a.cmd == "regress":
        sys.exit(0 if cmd_regress(a.outs) else 1)
    else:
        print(f"prereg_sha256: {PREREG_SHA or '(没冻结)'}\ncode_sha: {code_manifest()[0]}")
        for k, v in add_manifest()[1].items():
            print(f"addendum_sha256: {v} {k}")
        for s in sorted(glob.glob(os.path.join(HERE, "specs", "*.json"))):
            print(f"spec_sha256: {sha256_file(s)} {os.path.basename(s)}")


if __name__ == "__main__":
    main()
