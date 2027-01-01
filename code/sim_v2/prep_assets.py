"""sim_v2/prep_assets.py —— 新的节点数/规模(R24、R25)需要的两样离线资料:
  1) 该 (N, sc) 的合规停机表(与 frozen/compliance.py 主程序同一算法、同一模块全局:q=1、扫描 60°、set_scale(sc, station_density=True)),
     写入 assets/compliance_ext_q1.json 的 “N{N}_sc{sc}” 项(frozen/compliance_q1.json 不改;N9 sc1、N16 sc2 仍读冻结文件);
  2) 该 (N,K,T) 的预期停机占比 ē 存档(frozen/off_expect.compute,200 次独立抽样,写进 frozen/ 下新文件,不覆盖已有文件)。
用法:python prep_assets.py N sc K1 [K2 …] [--T 3910] [--nproc 8]
注意:off_expect 存档里的 COMP_SHA 字段按 frozen/compliance_q1.json 计(新 N 的表在 assets/ 里),在 S5_代码审查_v1.md 记为已知口径。"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import functools
import json
import math
import time

import numpy as np

import _paths  # noqa: F401
HERE = os.path.dirname(os.path.abspath(__file__))


def comp_for(N, sc, q=1.0):
    import sim
    import compliance as CP
    sim.set_scale(sc, station_density=True); tx = sim.tx_layout(N); F = sim.FIELD; cache = {}
    zones = []
    for z in range(int(math.ceil(F / sim.ZONE_W))):
        off, w = CP.zone_off_set(tx, z * sim.ZONE_W, min((z + 1) * sim.ZONE_W, F), q, cache=cache)
        zones.append(dict(zone=z, n_off=int(off.sum()), off=[int(i) for i in np.flatnonzero(off)], worst=round(float(w), 3)))
    R = CP.follow_radius(tx, q, cache=cache)
    sim.set_scale(1.0)
    return dict(q=q, zone_w=sim.ZONE_W, zones=zones, follow_R=R)


def _setup(sc, N):
    import instance as I
    I.setup(sc)
    I._compliance(N, sc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int); ap.add_argument("sc", type=float); ap.add_argument("K", type=int, nargs="+")
    ap.add_argument("--T", type=int, default=3910); ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "assets"), exist_ok=True)
    f = os.path.join(HERE, "assets", "compliance_ext_q1.json")
    d = json.load(open(f)) if os.path.exists(f) else {}
    frozen = json.load(open(os.path.join(HERE, "frozen", "compliance_q1.json")))
    import instance as I0
    key = f"N{a.N}_sc{a.sc:g}"
    canon = f"N{a.N}" in frozen and I0.CASES.get(a.N, (None, None))[1] == a.sc
    if not canon and key not in d:
        t0 = time.time()
        d[key] = comp_for(a.N, a.sc)
        d[key]["sc"] = a.sc
        json.dump(d, open(f, "w"), indent=1)
        print(f"{key} 合规表 {time.time() - t0:.0f}s", d[key]["follow_R"], flush=True)
    import off_expect as OE
    import instance as I
    for K in a.K:
        _setup(a.sc, a.N)
        kw0 = I.inst_kw()
        try:
            OE.load(a.N, K, a.T, kw0); print(f"N{a.N} K{K} T{a.T} ē 已有"); continue
        except FileNotFoundError:
            pass
        t0 = time.time()
        out = OE.compute(a.N, K, a.T, kw0, functools.partial(_setup, a.sc, a.N), nproc=a.nproc)
        print(f"N{a.N} K{K} T{a.T} ē 均值 {out['mean_all']:.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
