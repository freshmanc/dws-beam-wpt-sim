"""sim_v2/run.py —— 正式/开发实验的统一跑法。

用法:python run.py SPEC.json OUT.jsonl NPROC [--formal PREREG.md] [--dry]
SPEC.json:
  {"exp": "名字", "purpose": "dev"|"regress_ref"|"formal", "code_sha": 可选(写了就必须等于当前代码),
   "timeout": {"fast_s": 7200, "slow_s": 21600}(可选,每个方法每个实例的墙钟上限;超时记 err="timeout",接着跑下一个),
   "jobs": [ {"N":9,"K":20,"sc":1,"seed":93000,"rho":1.0,"label":"线性","cfg":{开关…},
              "methods":[ "pdws", ["别名","dws0",{"spill_aware":false}], …]}, … ],
   或用笛卡尔积写法:"cases":[[9,20,1],[16,40,2]], "seeds":[lo,hi], "rhos":[…], "cfgs":{"标签":{开关…}}, "methods":[…],
   "split_methods": true(每个方法单独一个进程任务,慢方法用)}
每行输出:实验名、实例 (N,K,sc,seed,ρ)、配置标签、完整配置与 cfg_hash、代码版本 code_sha(provenance.code_manifest)、
  各方法 J / 指标 / U 向量 / 排程 sha1 / 秒数 / 错误、P-DWS 保证检查量、闭环方法“边跑边结算”与“重放结算”的一致性检查
  (dt≥2 时以重放结算为准,不一致只记为“记录(dt≥2)”,不当错误信号)。
种子保护(provenance.seed_guard,经 instance.make 必过):81000～81999 是正式测试段,须 purpose=formal 且带 --formal 预注册;
          80000～80999 是前期结果段,只许 purpose=regress_ref、默认配置、前期已有方法;其余一律拒绝。
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import glob
import hashlib
import itertools
import json
import platform
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _paths  # noqa: F401,E402
from config import make_cfg, cfg_hash, is_default_world, canon  # noqa: E402

REF_METHODS = ("dws0", "greedy", "greedy_pred", "soc0", "soc02", "haste_fn1", "xu_all", "sawada_rr", "sawada_mm", "sawada_mmw", "fluid", "fluid_rs")
SLOW_TIMEOUT = "slow_s"
CLOSED = {"dws0", "greedy", "greedy_pred", "soc", "haste", "xu", "pdws"}


from provenance import code_manifest, sha1_file  # noqa: E402


def method_table():
    import policies as P
    return {
        "dws0": ("dws0", P.dws0, {}),
        "dws0_nospill": ("dws0", P.dws0, dict(spill_aware=False)),
        "dws0_nospill_accum": ("dws0", P.dws0, dict(spill_aware=False, nospill_legacy=True)),
        "dws0_nl": ("dws0", P.dws0, dict(nl_aware=True)),
        "dws0_thr": ("dws0", P.dws0, dict(thr_fix=True)),
        "greedy": ("greedy", P.greedy, {}),
        "greedy_s": ("greedy", P.greedy, dict(spill_aware=True)),
        "greedy_pred": ("greedy_pred", P.greedy_pred, {}),
        "soc0": ("soc", P.soc_rule, dict(band=0.0)),
        "soc02": ("soc", P.soc_rule, dict(band=0.2)),
        "soc02_s": ("soc", P.soc_rule, dict(band=0.2, spill_aware=True)),
        "haste_fn1": ("haste", P.haste, dict(weight="need", task="fill")),
        "xu_all": ("xu", P.xu_tusa, dict(request="all")),
        "xu_all_s": ("xu", P.xu_tusa, dict(request="all", spill_aware=True)),
        "sawada_rr": ("open", P.sawada, dict(mode="rr")),
        "sawada_mm": ("open", P.sawada, dict(mode="mm")),
        "sawada_mmw": ("open", P.sawada, dict(mode="mmw")),
        "fluid": ("fluid", P.fluid_lp, dict(resolve=False)),
        "fluid_rs": ("fluid", P.fluid_lp, dict(resolve=True)),
        "fluid_rs_s": ("fluid", P.fluid_lp, dict(resolve=True, spill_lp=True)),
        **{k: ("pdws", P.pdws, dict(v)) for k, v in P.PDWS_SPECS.items()},
    }


def sched_sha(s):
    return hashlib.sha1(np.ascontiguousarray(s).tobytes()).hexdigest()


_CMP_KEYS = ("J", "U_mean", "U_max", "ep_mean", "ep_max", "longest_mean", "longest_max", "restarts", "brownouts", "rep_attempts",
             "ep50_mean", "ep50_max", "longest50_s_max", "lost50_mean", "epfull_mean", "longestfull_s_max", "lostfull_mean", "lost_buf_mean")


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def is_slow(name, kw):
    """慢方法:预测贪心、预测窗 H>1 的 HASTE(haste_h1 即 H=1 算快方法)。"""
    return name == "greedy_pred" or (name == "haste_fn1" and int(kw.get("H", 60)) > 1)


def run_one(item, inst, dec, ctx, inst1, kw0, seed, occ, r, timeout=None):
    """item:方法名或 [别名, 方法名, kwargs]。结果写进 r。timeout:{"fast_s","slow_s"} 墙钟上限(秒),超时记 err="timeout"。"""
    import signal
    import policies as P
    from world import Run, settle
    if isinstance(item, str):
        alias, name, extra = item, item, {}
    else:
        alias, name, extra = item[0], item[1], (item[2] if len(item) > 2 else {})
    kind, fn, kw = method_table()[name]
    kw = dict(kw, **extra)
    lim = None
    if timeout:
        lim = float(timeout["slow_s"] if is_slow(name, kw) else timeout["fast_s"])
    t0 = time.time()
    old = None
    try:
        if lim:
            old = signal.signal(signal.SIGALRM, _alarm)
            signal.setitimer(signal.ITIMER_REAL, lim)
        live = None
        if kind == "open":
            sched = fn(dec, frame=int(round(10 / ctx.dt)), **kw) if "mode" in kw else fn(dec, **kw)
        elif kind == "fluid":
            cell = float(kw.pop("cell", P.CELL)); n_occ = int(kw.pop("n_occ", P.N_OCC))
            ok_ = ("o", n_occ, cell)
            if ok_ not in occ:
                occ[ok_] = P.estimate_occ(inst1, kw0, seed, n_inst=n_occ, cell=cell)
            sched = fn(dec, occ[ok_][0], occ[ok_][1], cell=cell, **kw)
        else:
            run = Run(inst, dec, ctx)
            diag = {} if kind == "pdws" else None
            sched = fn(dec, run, **kw, **({"diag": diag} if diag is not None else {}))
            live = run
            if diag is not None:
                r["diag"][alias] = diag
            if run.obs is not None:
                r["obs"][alias] = dict(rep=run.obs.n_rep, lost=run.obs.n_lost, dead=run.obs.n_dead)
        if kind in ("open", "fluid") and ctx.hold > 1:                # 开环方法:决策周期内沿用块首指派
            idx = (np.arange(len(sched)) // ctx.hold) * ctx.hold
            sched = sched[idx]
        out = settle(inst, dec, sched, ctx)
        if lim:
            signal.setitimer(signal.ITIMER_REAL, 0)
        r["J"][alias] = out["J"]
        r["U"][alias] = out.pop("U")
        r["m"][alias] = {k: v for k, v in out.items() if k not in ("J",)}
        r["sha"][alias] = sched_sha(sched)
        if live is not None:
            lv = live.truth.result()
            lv.pop("U")
            bad = [k for k in _CMP_KEYS if lv.get(k) != out.get(k)]
            if not bad:
                r["consist"][alias] = "ok"
            elif ctx.hold > 1:
                r["consist"][alias] = f"记录(dt≥2):{bad}"            # dt≥2 时以重放结算为准,不一致只记录
            else:
                r["consist"][alias] = f"不一致:{bad}"
    except _Timeout:
        r["err"][alias] = "timeout"
    except Exception:
        r["err"][alias] = traceback.format_exc()[-1500:]
    finally:
        if lim:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if old is not None:
                signal.signal(signal.SIGALRM, old)
    r["sec"][alias] = round(time.time() - t0, 1)


def job(c):
    from instance import prepare
    exp, inst_key, label, cfg, methods, code_sha, timeout = c
    N, K, sc, seed, rho, T_run, T_score = inst_key
    r = dict(exp=exp, N=N, K=K, sc=sc, seed=seed, rho_net=rho, T=T_run, T_score=T_score, label=label, cfg=cfg, cfg_hash=cfg_hash(cfg), code_sha=code_sha,
             methods=[m if isinstance(m, str) else m[0] for m in methods],
             J={}, U={}, m={}, sha={}, sec={}, err={}, info={}, diag={}, obs={}, consist={},
             env=dict(py=platform.python_version(), numpy=np.__version__, host=platform.node()), t_start=time.strftime("%F %T"))
    try:
        t0 = time.time()
        inst, dec, ctx, inst1, kw0, info = prepare(N, K, sc, seed, rho, cfg, T_run, T_score)
        r["info"] = info
        r["info"]["prep_sec"] = round(time.time() - t0, 1)
        r["info"]["streams"] = dict(instance=seed, obs=[seed, 77], gerr=[seed, 88, N], pos=[seed, 101, N], arr=[seed, 102, N],
                                    occ=[7_000_000 + 1000 * seed + i for i in range(4)])
        occ = {}
        import policies as P
        P.OCC_CACHE = os.path.join(HERE, "cache_occ")
        for m in methods:
            run_one(m, inst, dec, ctx, inst1, kw0, seed, occ, r, timeout)
    except Exception:
        r["err"]["inst"] = traceback.format_exc()[-1500:]
    return r


def expand(spec):
    jobs = []
    if "jobs" in spec:
        for j in spec["jobs"]:
            jobs.append(((j["N"], j["K"], j["sc"], j["seed"], j["rho"], j.get("T", 3910), j.get("T_score", 3600)), j.get("label", "default"),
                         make_cfg(**j.get("cfg", {})), j["methods"]))
    else:
        lo, hi = spec["seeds"]
        for (N, K, sc), seed, rho, (lab, cf) in itertools.product(spec["cases"], range(lo, hi), spec["rhos"], spec["cfgs"].items()):
            jobs.append(((N, K, sc, seed, rho, 3910, 3600), lab, make_cfg(**cf), spec["methods"]))
    if spec.get("split_methods"):
        jobs = [(k, lab, cf, [m]) for (k, lab, cf, ms) in jobs for m in ms]
    return jobs


def _key(exp, N, K, sc, seed, rho, label, ch, T, Ts, methods, code):
    """续跑去重键(审查 M4):实验名、实例全部参数、标签、配置哈希、T、结算长度、方法组、代码版本都相同才算已跑。"""
    return (exp, N, K, float(sc) if sc is not None else None, seed, rho, label, ch, T, Ts, tuple(methods), code)


def guard(spec, spec_path, jobs, formal):
    """run.py 一级检查(方法、配置);种子本身的保护在 instance.make → provenance.seed_guard,任何入口都要过。"""
    purpose = spec.get("purpose", "dev")
    if purpose == "formal":
        assert formal, "purpose=formal 须带 --formal 预注册文件"
        os.environ["DWS_FORMAL_PREREG"] = os.path.abspath(formal)
        os.environ["DWS_FORMAL_SPEC"] = os.path.abspath(spec_path)
        from provenance import _formal_check
        _formal_check()                                         # 启动时先核一遍(预注册 sha1、code_sha、spec 文件名与 sha1、锁文件)
    if "code_sha" in spec:                                      # spec 里写了 code_sha 就必须等于当前代码(冻结后防误用旧/新代码)
        assert spec["code_sha"] == code_manifest()[0], f"spec 写的 code_sha {spec['code_sha']} 与当前代码 {code_manifest()[0]} 不符"
    if purpose == "regress_ref":
        os.environ["DWS_REGRESS_REF"] = "1"
    for (key, lab, cf, ms) in jobs:
        seed = key[3]
        names = [m if isinstance(m, str) else m[1] for m in ms]
        if 81000 <= seed < 82000:
            assert purpose == "formal" and formal, f"种子 {seed} 属正式测试段:须 purpose=formal 且带 --formal 预注册文件"
        elif 80000 <= seed < 81000:
            assert purpose == "regress_ref", f"种子 {seed} 属前期结果段:只许 regress_ref"
            assert is_default_world(cf) and cf["lam"] == 0.5, "前期结果段只许默认配置"
            assert set(names) <= set(REF_METHODS), f"前期结果段只许跑前期已有方法:{names}"
            assert all(isinstance(m, str) for m in ms), "前期结果段不许改方法参数"
        else:
            assert purpose != "formal", "formal 只许 81000 段"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec"); ap.add_argument("out"); ap.add_argument("nproc", type=int)
    ap.add_argument("--formal", default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    jobs = expand(spec)
    guard(spec, a.spec, jobs, a.formal)
    code_sha, man = code_manifest()
    mf = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"MANIFEST_{code_sha}.json")
    if not os.path.exists(mf):
        json.dump(man, open(mf, "w"), indent=1, ensure_ascii=False)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                d = json.loads(l)
            except json.JSONDecodeError:
                continue
            done.add(_key(d.get("exp"), d["N"], d.get("K"), d.get("sc"), d["seed"], d["rho_net"], d["label"], d.get("cfg_hash"),
                          d.get("T"), d.get("T_score"), d["methods"], d.get("code_sha")))
        with open(a.out, "rb") as fb:
            if os.path.getsize(a.out) > 0:
                fb.seek(-1, 2)
                if fb.read(1) != b"\n":
                    open(a.out, "ab").write(b"\n")
    timeout = spec.get("timeout")
    if timeout is not None:
        assert set(timeout) == {"fast_s", "slow_s"}, timeout
    cfgs = [(spec.get("exp", "x"), k, lab, cf, ms, code_sha, timeout) for (k, lab, cf, ms) in jobs
            if _key(spec.get("exp", "x"), k[0], k[1], k[2], k[3], k[4], lab, cfg_hash(cf), k[5], k[6],
                    [m if isinstance(m, str) else m[0] for m in ms], code_sha) not in done]
    cfgs.sort(key=lambda c: -c[1][0])
    print(time.strftime("%F %T"), spec.get("exp"), "jobs", len(cfgs), "skipped", len(done), "code", code_sha, flush=True)
    if a.dry:
        return
    with Pool(a.nproc, maxtasksperchild=1) as p, open(a.out, "a") as f:
        for r in p.imap_unordered(job, cfgs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(time.strftime("%F %T"), r["N"], r["rho_net"], r["seed"], r["label"], {k: round(v, 5) for k, v in r["J"].items()},
                  "err:", list(r["err"]), "consist:", {k: v for k, v in r["consist"].items() if v != "ok"}, flush=True)


if __name__ == "__main__":
    main()
