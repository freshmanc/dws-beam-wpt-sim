"""对拍:3 台发射机、4–5 节点随机小实例:整数规划、分支定界、穷举;另做单节点数稠密(多台可合打)实例与线性整流。"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys
import numpy as np
from slot_solver import *
from config import RECT_CURVES
rng = np.random.default_rng(20270101); out = []; bad = 0
A = RECT_CURVES["xiaoA"]
for i in range(400):
    N, K = 3, int(rng.integers(4, 6)); kind = ["xiaoA", "lin", "xiaoA_cap", "xiaoA_trunc"][i % 4]
    rect = None if kind == "lin" else A
    diag = rng.uniform(3e-3, 2.2e-2 if kind != "xiaoA_cap" else 4e-2, (N, 1, K))
    pat = 10 ** rng.uniform(-3, 0, (N, K, K)); pat[pat < 0.01] = 0; pat[:, range(K), range(K)] = 1
    R = diag * pat; R[rng.random((N, K)) < 0.25] = 0
    prev = rng.integers(-2, K, N); stay = (prev[:, None] == np.arange(K)) | (prev[:, None] == -2)
    W = np.maximum(rng.normal(20, 20, K), 0); room = np.full(K, 1.0) if kind != "xiaoA_trunc" else rng.uniform(0, 2e-2, K)
    s = Slot(R, stay, W, room, 1 / 12, 1.0, rect)
    re, ve, m = solve_enum(s); rb, vb, nn, ok = solve_bnb(s); rm, ub, st, ns = solve_milp(s)
    rf, ubf, _, _ = solve_milp(s, eps=1e-3, gap=1e-7); gt = s.F(greedy_true(s))
    out.append(dict(i=i, kind=kind, K=K, m=m, enum=ve, bnb=s.F(rb), bnb_val=vb, bnb_ok=ok, milp=s.F(rm), milp_ub=ub, milp_fine=s.F(rf), ubf=ubf, greedy_true=gt, status=st))
o = out
for kind in ("xiaoA", "lin", "xiaoA_cap", "xiaoA_trunc"):
    q = [r for r in o if r["kind"] == kind]; e = np.array([r["enum"] for r in q]); d = np.maximum(e, 1e-300)
    f = lambda k: np.array([r[k] for r in q])
    print(kind, "n", len(q), "| 分支定界 最大相对差 %.2e" % np.max(abs(f("bnb") - e) / d), "| MILP(1%%) 值/最优 最小 %.6f 相同(1e-9)数 %d" % (np.min(np.where(e > 0, f("milp") / d, 1)), np.sum(abs(f("milp") - e) / d < 1e-9)),
          "| MILP(0.01%%) 最大相对差 %.2e" % np.max(abs(f("milp_fine") - e) / d), "| 上界低于最优的个数", int(np.sum(f("milp_ub") < e * (1 - 1e-7))), "上界/最优 最大 %.5f" % np.max(np.where(e > 0, f("milp_ub") / d, 1)),
          "| MILP(1%%) < 0.99·最优 的个数 %d" % int(np.sum(f("milp") < 0.9899 * e)), "| 未解完", sum(r["status"] != 0 for r in q))
json.dump(out, open(os.path.join(HERE, "..", "out", "small.json"), "w"))
