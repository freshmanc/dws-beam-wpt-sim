"""addendum/add_run.py —— 预注册补充 E(v1)的跑法和种子保护。

用法(核和线程数由本脚本自己绑定:核 5-9、15-17,每进程单线程,最多 8 个进程):
  python add_run.py run    SPEC.json OUT.jsonl NPROC [--formal] [--dry]
  python add_run.py cache  SPEC.json NPROC [--formal]            按 SPEC 的 (N, 种子) 生成 Greedy-P 预测量缓存
  python add_run.py check  SPEC.json OUT.jsonl                   只报计数,不显示 J 和能量(§5.5)
  python add_run.py regress OUT.jsonl […]                        读回归输出,逐位比对 spec 里的 pairs(§1.4)
  python add_run.py manifest                                     打印附录要用的机器可读行

SPEC:{"exp","stage","purpose":"dev"|"regress"|"formal","seeds":[lo,hi),"cases","rhos","cfgs","arms":[[别名,方法,参数],…],
       "timeout_s":7200, "pairs"(回归用), "cache_hmax"(Greedy-P 用), "record_first"(定标用)}
  参数里只要有一个 null(还没填)就拒绝运行。

种子保护(guarded_prepare 是唯一的实例入口,没过 guard 一律拒绝):
  82000–82099:须 purpose=formal 且带 --formal,本补充的 SHA-256、附录、spec、两个代码版本全部对得上;E1 只许 82000–82039,
               E2 只许 82040–82079;82080–82099 须附录里写明启用;每生成一个实例往 add_formal_runs.log 写一行;
  80000–80999:只在 purpose=regress 下放行;81000–81999:一律拒绝;91000–91019:dev / regress;其余一律拒绝。
  锁文件是本目录的 ADD_LOCK.txt,不碰 sim_v2/FORMAL_LOCK.txt 和 prereg_frozen/。
附录(PREREG_ADDENDUM_E_v1_附录.md,同名 .sha256)须含下列行:
  prereg_sha256: <64 位>            code_sha: <12 位>
  addendum_sha256: <64 位> <文件名>  (本目录全部 .py,每个一行)
  spec_sha256: <64 位> <文件名>
  enable_backup_seeds: DEVIATION_E_<序号>.md  (可选,§5.4)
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
import add_log as AL  # noqa: E402

CORES = {5, 6, 7, 8, 9, 15, 16, 17}
FROZEN_CODE = "a2a4f352f7ba"
PREREG = os.path.join(HERE, "PREREG_ADDENDUM_E_v1.md")
PREREG_SHA = "1840d26cdaf4c9161c7246b9431acb356666788abf312b22773fa37e4f59ef16"
APPENDIX = os.path.join(HERE, "PREREG_ADDENDUM_E_v1_附录.md")
LOCK = os.path.join(HERE, "ADD_LOCK.txt")
RUNLOG = os.path.join(HERE, "add_formal_runs.log")
CACHE = os.path.join(HERE, "cache_fut")
FORMAL_SEEDS = {"E1": (82000, 82040), "E2": (82040, 82080)}
T_RUN, T_SCORE = 3910, 3600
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
    if 81000 <= seed < 82000:
        raise SystemExit(f"种子 {seed}:81000–81999 一律不许用")
    if 82000 <= seed < 82100:
        if purpose != "formal" or not formal:
            raise SystemExit(f"种子 {seed} 是本补充的正式段:须 purpose=formal 且带 --formal")
        lo, hi = FORMAL_SEEDS[formal["exp"]]
        if not (lo <= seed < hi or (seed >= 82080 and formal["backup"])):
            raise SystemExit(f"种子 {seed} 不在 {formal['exp']} 的正式段 {lo}–{hi - 1} 内(82080–82099 须附录写明启用)")
    elif purpose == "formal":
        raise SystemExit(f"purpose=formal 只许 82000–82099,不许 {seed}")
    elif 80000 <= seed < 81000:
        if purpose != "regress":
            raise SystemExit(f"种子 {seed}:80000–80999 只许逐位回归")
        os.environ["DWS_REGRESS_REF"] = "1"
    elif not 91000 <= seed < 91020:
        raise SystemExit(f"种子 {seed} 不在本补充列出的种子段里")


def guarded_prepare(N, K, sc, seed, rho, cfg):
    """唯一的实例入口:先核种子,再调冻结的 instance.prepare。"""
    if not _G or not _G["seeds"][0] <= seed < _G["seeds"][1]:
        raise SystemExit(f"种子 {seed} 没有经过 set_guard 放行")
    _allowed(seed, _G["purpose"], _G["formal"])
    if 82000 <= seed < 82100:
        f = _G["formal"]
        with open(RUNLOG, "a") as g:
            g.write(f"{time.strftime('%F %T')} {getpass.getuser()}@{platform.node()} pid{os.getpid()} spec{_G['spec']} N{N} rho{rho} seed{seed} "
                    f"code{f['code']} add{f['add']} prereg{PREREG_SHA[:12]} appendix{f['appendix'][:12]}\n")
    from instance import prepare
    return prepare(N, K, sc, seed, rho, cfg, T_RUN, T_SCORE)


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
    bk = re.findall(r"^enable_backup_seeds:\s*(DEVIATION_E_\w+\.md)\s*$", txt, flags=re.M)
    return dict(prereg=one("prereg_sha256", 64), code=one("code_sha", 12), add=many("addendum_sha256"), specs=many("spec_sha256"), backup=bk)


def formal_check(spec, spec_path):
    """§1.3:本补充的 SHA-256、附录、spec、两个代码版本都对得上才放行;第一次放行时写本目录的锁文件。"""
    assert _with_sha(PREREG) == PREREG_SHA, "本补充的 SHA-256 与冻结值不符"
    ah = _with_sha(APPENDIX)
    a = parse_appendix(open(APPENDIX, encoding="utf-8").read())
    assert a["prereg"] == PREREG_SHA, "附录写的 prereg_sha256 不符"
    code = code_manifest()[0]
    assert code == FROZEN_CODE == a["code"], f"冻结代码版本不符:当前 {code},附录 {a['code']}"
    add, man = add_manifest()
    assert man == a["add"], f"addendum/ 的 .py 与附录清单不符:{sorted(k for k in set(man) | set(a['add']) if man.get(k) != a['add'].get(k))}"
    name = os.path.basename(spec_path)
    assert a["specs"].get(name) == sha256_file(spec_path), f"spec {name} 不在附录清单里或 SHA-256 不符"
    for b in a["backup"]:
        assert os.path.exists(os.path.join(HERE, b)), f"附录启用备用种子,但缺 {b}"
    if os.path.exists(LOCK):
        assert open(LOCK).read().split()[0] == ah, "附录 SHA-256 与 ADD_LOCK.txt 不同"
    else:
        with open(LOCK, "x") as f:
            f.write(f"{ah} {os.path.basename(APPENDIX)} {time.strftime('%F %T')}\n")
    return dict(exp=spec["exp"], code=code, add=add, appendix=ah, backup=bool(a["backup"]))


# ── 方法表 ───────────────────────────────────────────────────────────────────
_PD = P.PDWS_SPECS["pdws"]
METHODS = {
    # 冻结函数(对照与 E3 的 a、c、d、e、f、g 臂)
    "pdws": ("pdws", P.pdws, _PD), "dws0": ("dws0", P.dws0, {}), "greedy": ("greedy", P.greedy, {}),
    "soc02": ("soc", P.soc_rule, dict(band=0.2)), "greedy_pred": ("slow", P.greedy_pred, {}),
    # E1:加门槛,参数 gamma、c(P-DWS 的 c 恒为 1)
    "pdws_e": ("pdws", AP.pdws_x, _PD), "dws0_e": ("dws0", AP.dws0_e, {}), "greedy_e": ("greedy", AP.greedy_x, {}),
    # E2:调参
    "soc_x": ("soc", AP.soc_rule_x, dict(band=0.2)), "greedy_x": ("greedy", AP.greedy_x, {}), "gpred_x": ("gpred", AP.gpred_x, {}),
    # E3:(b)、(b′)
    "pdws_r": ("pdws", AP.pdws_x, _PD),
}
GATED = {"pdws_e", "dws0_e", "greedy_e"}


def nulls(o, path="arms"):
    if o is None:
        return [path]
    if isinstance(o, dict):
        return [x for k, v in o.items() for x in nulls(v, f"{path}.{k}")]
    if isinstance(o, list):
        return [x for i, v in enumerate(o) for x in nulls(v, f"{path}[{i}]")]
    return []


def check_spec(spec):
    assert spec["exp"] in ("E1", "E2", "E3", "REG", "SMOKE") and spec["purpose"] in ("dev", "regress", "formal")
    miss = nulls(spec["arms"])
    if "cache_hmax" in spec and spec["cache_hmax"] is None:
        miss.append("cache_hmax")
    if miss:
        raise SystemExit(f"spec {spec['exp']}/{spec['stage']} 还有 {len(miss)} 个参数没填,拒绝运行:{miss[:6]} …")
    al = [a[0] for a in spec["arms"]]
    assert len(set(al)) == len(al), "臂别名重复"
    for a, m, kw in spec["arms"]:
        assert m in METHODS, m
        assert (m in GATED) == ("gamma" in kw), f"{a}:带门槛的方法须给 gamma,其余不许给"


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


def fut_path(N, seed, hmax):
    return os.path.join(CACHE, f"fut_N{N}_s{seed}_H{hmax}_{fut_ver()}.npz")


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
    z = np.load(fut_path(dec.N, seed, hmax))
    assert str(z["traj"]) == traj_sha(dec), "缓存的轨迹与本实例不同"
    return {int(h): z["fut"][i] for i, h in enumerate(z["hs"])}


# ── 单个实例 ──────────────────────────────────────────────────────────────────
def sched_dir(out):
    return out.rsplit(".jsonl", 1)[0] + ".sched"


def sched_name(d):
    return f"N{d['N']}_s{d['seed']}_r{d['rho_net']:g}_{d['label']}.npz"


def run_arm(arm, inst, dec, ctx, r, tl, fut, scheds, first):
    alias, name, extra = arm
    kind, fn, base = METHODS[name]
    kw = dict(base, **extra)
    t0 = time.time()
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, 6 * 3600 if kind == "slow" else tl)
        if name in GATED:
            g, c = kw.pop("gamma"), kw.pop("c")
            c = c[str(dec.N)] if isinstance(c, dict) else c                    # 换算系数按 N 各一个(§2.3)
            assert name != "pdws_e" or c == 1, "P-DWS 的换算系数恒为 1"
            kw["tau"] = r["tau"][alias] = AP.tau_of(g, c, dec, ctx.dt)
            if first is not None:
                kw["first"] = first[alias] = np.full((dec.T, dec.N), np.nan)
        if kind == "gpred":
            kw["fut_tab"] = fut[kw.pop("H")]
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
             J={}, U={}, m={}, E={}, sha={}, sec={}, err={}, tau={}, diag={}, consist={}, econsist={}, info={},
             env=dict(py=platform.python_version(), numpy=np.__version__, host=platform.node()), t_start=time.strftime("%F %T"))
    try:
        t0 = time.time()
        inst, dec, ctx, _, _, info = guarded_prepare(N, K, sc, seed, rho, cfg)
        r["info"] = dict(info, prep_sec=round(time.time() - t0, 1), lbar_J=float(inst.load.mean() * ctx.dt))
        fut = None
        if any(METHODS[a[1]][0] == "gpred" for a in arms):
            fut = load_fut(dec, seed, spec["cache_hmax"])
        scheds, first = {}, ({} if spec.get("record_first") else None)
        for a in arms:
            run_arm(a, inst, dec, ctx, r, spec.get("timeout_s", 7200), fut, scheds, first)
        d = sched_dir(out_path)
        np.savez_compressed(os.path.join(d, sched_name(r)), **scheds)
        if first is not None:
            np.savez_compressed(os.path.join(d, sched_name(r).replace(".npz", ".first.npz")), **{k: v[:T_SCORE] for k, v in first.items()})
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
    """§5.4:出错(含超时)超过条目的 1%,或任何 consist 不一致、守恒残差 > 1e-9、发射能量两种算法不相等。"""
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
    assert sha256_file(PREREG) == PREREG_SHA, "本补充的 SHA-256 与冻结值不符"
    assert (spec["purpose"] == "formal") == bool(formal), "purpose=formal 与 --formal 必须同时出现"
    fc = formal_check(spec, spec_path) if formal else None
    set_guard(spec["purpose"], spec["seeds"], os.path.basename(spec_path), fc)
    return dict(code_sha=FROZEN_CODE, add_sha=add_manifest()[0], prereg_sha256=PREREG_SHA, appendix_sha256=(fc or {}).get("appendix"),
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
    json.dump(dict(code=code_manifest()[1], addendum=add_manifest()[1]), open(os.path.join(sched_dir(out), "MANIFEST.json"), "w"), indent=1, ensure_ascii=False)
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
                raise SystemExit("触发 §5.4 停止条件:" + json.dumps(c))
    print("完成", json.dumps(check(spec, out), ensure_ascii=False), flush=True)


def cmd_cache(a):
    spec = json.load(open(a.spec))
    setup_guard(spec, a.spec, a.formal)
    os.makedirs(CACHE, exist_ok=True)
    lk = open(os.path.join(CACHE, ".lock"), "w")
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hm = spec["cache_hmax"]
    todo = [(N, K, sc, s, hm) for (N, K, sc) in spec["cases"] for s in range(*spec["seeds"]) if not os.path.exists(fut_path(N, s, hm))]
    todo.sort(key=lambda c: -c[0])
    print(time.strftime("%F %T"), "缓存", len(todo), "份,最长窗", hm, flush=True)
    bad = 0
    with Pool(a.nproc, maxtasksperchild=1) as p:
        for N, s, t1, t2, e in p.imap_unordered(cache_job, todo):
            print(time.strftime("%F %T"), f"N{N} s{s} 实例 {t1}s 预测 {t2}s", e, flush=True); bad += bool(e)
    if bad:
        raise SystemExit(f"缓存出错 {bad} 份")


def cmd_regress(outs):
    """每个 pair:实例数、排程 sha1 / J / U 全部逐位相同的实例数。"""
    ok = True
    for out in outs:
        tab = {}
        for d in read_rows(out):
            spec = json.load(open(os.path.join(HERE, "specs", d["spec"])))
            for new, ref in spec["pairs"]:
                t = tab.setdefault((d["label"], new, ref), [0, 0, 0, 0, 0])
                t[0] += 1
                if new in d["J"] and ref in d["J"]:
                    s, j, u = d["sha"][new] == d["sha"][ref], d["J"][new] == d["J"][ref], d["U"][new] == d["U"][ref]
                    t[1] += s; t[2] += j; t[3] += u; t[4] += s and j and u
        for (lab, new, ref), t in tab.items():
            ok &= t[0] == t[4] > 0
            print(f"{os.path.basename(out)[:-6]:12s} {lab:10s} {new:10s} 对 {ref:12s} 实例 {t[0]:3d}  排程 {t[1]:3d}  J {t[2]:3d}  U {t[3]:3d}  全同 {t[4]:3d}  {'过' if t[0] == t[4] else '不过'}")
    print("回归:", "全部一致" if ok else "有不一致")
    return ok


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("run"); x.add_argument("spec"); x.add_argument("out"); x.add_argument("nproc", type=int)
    x.add_argument("--formal", action="store_true"); x.add_argument("--dry", action="store_true")
    x = sp.add_parser("cache"); x.add_argument("spec"); x.add_argument("nproc", type=int); x.add_argument("--formal", action="store_true")
    x = sp.add_parser("check"); x.add_argument("spec"); x.add_argument("out")
    x = sp.add_parser("regress"); x.add_argument("outs", nargs="+")
    sp.add_parser("manifest")
    a = ap.parse_args()
    if a.cmd in ("run", "cache"):
        bind(a.nproc)
        (cmd_run if a.cmd == "run" else cmd_cache)(a)
    elif a.cmd == "check":
        c = check(json.load(open(a.spec)), a.out); print(json.dumps(c, ensure_ascii=False)); sys.exit(0 if c["done"] else 1)
    elif a.cmd == "regress":
        sys.exit(0 if cmd_regress(a.outs) else 1)
    else:
        print(f"prereg_sha256: {PREREG_SHA}\ncode_sha: {code_manifest()[0]}")
        for k, v in add_manifest()[1].items():
            print(f"addendum_sha256: {v} {k}")
        for s in sorted(glob.glob(os.path.join(HERE, "specs", "*.json"))):
            print(f"spec_sha256: {sha256_file(s)} {os.path.basename(s)}")


if __name__ == "__main__":
    main()
