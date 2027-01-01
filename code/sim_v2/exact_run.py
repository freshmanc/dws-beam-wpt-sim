"""sim_v2/exact_run.py —— R25 的全知 MILP 与 C1 的全知 LP 下界的统一跑法(与 run.py 同一套种子保护和 provenance)。

用法:python exact_run.py SPEC.json OUT.jsonl NPROC [--formal PREREG.md] [--tl 秒] [--dry]
SPEC.json:与 run.py 同格式的 jobs 写法(或笛卡尔积写法),另加 "exact" 块:
  {"milp": true|false, "lp": true|false, "cap_inf_also_at": [C/ℓ…](这些档另算一次去掉储能上限的 LP),
   "tl": 秒(每个求解的墙钟时限,--tl 可覆盖但会写进输出), "gap": MILP 相对间隙, "lam": λ, "threads": 1}
每个 job(一个实例)一行输出,含:实例键与 run.py 相同的字段(exp、N、K、sc、seed、rho_net、T、T_score、label、cfg、cfg_hash、
  code_sha)、methods=("exact:milp"…)、各求解的 obj(目标值 = J 或 J 的下界)、status、mip_gap、bound、建模秒/求解秒、
  MILP 整数解用 world.settle 重结算的 J 与 |差|;以及实例描述量(load_mW、off_frac、n_events)。
- 种子保护:实例一律经 instance.prepare → make → provenance.seed_guard;--formal 时设 DWS_FORMAL_PREREG/DWS_FORMAL_SPEC,
  启动时先核预注册 sha1、code_sha、spec 文件名与 sha1、锁文件;80000 段一律拒绝(exact 不做回归)。spec 写了 code_sha 必须等于当前代码。
- 续跑:去重键同 run._key;已完整写出的行跳过,末行半截先补换行。
- 线程:scipy 的 milp/linprog 接口不开放 HiGHS 的 threads 选项;这里把每个工作进程绑到可用核里的单独一个核上
  (os.sched_setaffinity),HiGHS 即使开多线程也只能用这一个核,等效 1 线程;OMP/OPENBLAS/MKL 线程设 1。
  NPROC 不得超过可用核数。
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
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
from config import cfg_hash  # noqa: E402
from provenance import code_manifest  # noqa: E402
import run as RUN  # noqa: E402

EX = {}


def _solve_tags(ex, cfg):
    tags = []
    if ex.get("milp"):
        tags.append("exact:milp")
    if ex.get("lp"):
        tags.append("exact:lp")
        if float(cfg["autonomy_s"]) in [float(c) for c in ex.get("cap_inf_also_at", [])]:
            tags.append("exact:lp_capinf")
    return tags


_CORE_Q = None


def _init(q):
    """工作进程初始化:从队列取一个核,把本进程绑在这个核上(等效单线程)。"""
    core = q.get()
    os.sched_setaffinity(0, {core})


def job(c):
    from instance import prepare
    import exact
    from world import settle
    exp, inst_key, label, cfg, code_sha, ex = c
    N, K, sc, seed, rho, T_run, T_score = inst_key
    tags = _solve_tags(ex, cfg)
    r = dict(exp=exp, N=N, K=K, sc=sc, seed=seed, rho_net=rho, T=T_run, T_score=T_score, label=label, cfg=cfg, cfg_hash=cfg_hash(cfg),
             code_sha=code_sha, methods=tags, exact=dict(ex), res={}, err={}, info={},
             env=dict(py=platform.python_version(), numpy=np.__version__, host=platform.node()), t_start=time.strftime("%F %T"))
    try:
        t0 = time.time()
        inst, dec, ctx, inst1, kw0, info = prepare(N, K, sc, seed, rho, cfg, T_run, T_score)
        r["info"] = info
        r["info"]["prep_sec"] = round(time.time() - t0, 1)
        lam = float(ex.get("lam", cfg["lam"]))
        tl = float(ex.get("tl", 14400.0)); gap = float(ex.get("gap", 1e-4))
        for tag in tags:
            t1 = time.time()
            try:
                if tag == "exact:milp":
                    s, inf = exact.solve(inst, ctx, ctx.T_score, relax=False, tl=tl, gap=gap, lam=lam)
                    out = {k: inf.get(k) for k in ("obj", "status", "msg", "mip_gap", "bound", "has_x", "nx", "build_sec", "solve_sec")}
                    if inf.get("has_x"):
                        js = settle(inst, dec, s, ctx)["J"]
                        out.update(J_settle=js, settle_diff=(abs(js - inf["obj"]) if inf.get("obj") is not None else None))
                else:
                    _, inf = exact.solve(inst, ctx, ctx.T_score, relax=True, tl=tl, lam=lam, cap_inf=(tag == "exact:lp_capinf"))
                    out = {k: inf.get(k) for k in ("obj", "status", "msg", "has_x", "nx", "build_sec", "solve_sec")}
                out["sec_total"] = round(time.time() - t1, 1)
                out["lam"] = lam
                r["res"][tag] = out
            except Exception:
                r["err"][tag] = traceback.format_exc()[-1500:]
    except Exception:
        r["err"]["inst"] = traceback.format_exc()[-1500:]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec"); ap.add_argument("out"); ap.add_argument("nproc", type=int)
    ap.add_argument("--formal", default=None)
    ap.add_argument("--tl", type=float, default=None, help="覆盖 spec 的时限(只许开发种子)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    assert "exact" in spec, "spec 里没有 exact 块"
    ex = dict(spec["exact"])
    jobs = RUN.expand(spec)
    for (key, lab, cf, ms) in jobs:
        assert not (80000 <= key[3] < 81000), "exact 不跑 80000 段"
    RUN.guard(spec, a.spec, [(k, l, c, []) for (k, l, c, m) in jobs], a.formal)
    if a.tl is not None:
        assert spec.get("purpose") != "formal", "正式运行不许改时限"
        ex["tl"] = a.tl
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
            done.add(RUN._key(d.get("exp"), d["N"], d.get("K"), d.get("sc"), d["seed"], d["rho_net"], d["label"], d.get("cfg_hash"),
                              d.get("T"), d.get("T_score"), d["methods"], d.get("code_sha")))
        if os.path.getsize(a.out) > 0:
            with open(a.out, "rb") as fb:
                fb.seek(-1, 2)
                if fb.read(1) != b"\n":
                    open(a.out, "ab").write(b"\n")
    exp = spec.get("exp", "x")
    cfgs = [(exp, k, lab, cf, code_sha, ex) for (k, lab, cf, ms) in jobs
            if RUN._key(exp, k[0], k[1], k[2], k[3], k[4], lab, cfg_hash(cf), k[5], k[6], _solve_tags(ex, cf), code_sha) not in done]
    print(time.strftime("%F %T"), exp, "exact jobs", len(cfgs), "skipped", len(done), "code", code_sha, "tl", ex.get("tl"), flush=True)
    if a.dry:
        return
    from multiprocessing import Manager
    cores = sorted(os.sched_getaffinity(0))
    assert a.nproc <= len(cores), f"NPROC {a.nproc} 超过可用核数 {len(cores)}"
    mgr = Manager(); q = mgr.Queue()
    for c_ in cores[:a.nproc]:
        q.put(c_)
    with Pool(a.nproc, initializer=_init, initargs=(q,)) as p, open(a.out, "a") as f:
        for r in p.imap_unordered(job, cfgs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(time.strftime("%F %T"), r["N"], r["rho_net"], r["seed"], r["label"],
                  {k: (round(v["obj"], 6) if v.get("obj") is not None else None, v.get("status"), v.get("sec_total")) for k, v in r["res"].items()},
                  "err:", list(r["err"]), flush=True)


if __name__ == "__main__":
    main()
