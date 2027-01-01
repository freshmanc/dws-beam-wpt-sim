"""addendum/add_log.py —— 按存下来的排程重放,算发射能量、关机秒、重启耗能(预注册补充 E §2.5、§4.4)。

两套独立的计数:
  CountRun:方法运行时逐秒计数。它是冻结 world.Run 的子类,只在 energy()/step() 里多数几个数,不改任何能量或状态;
  replay()  :按排程重放。逐行同冻结的 world.settle,另外数发射、切换、关机秒、重启耗能。
两者的发射能量必须相等;不相等即按 §5.4 停下。

口径:
  E      = P_tx·Δt·#{(n,t): t < T_score,过 effective_row 后 n 在发射};切换的那一秒按整秒计;
  E_nosw = 同上,但每次付切换损失的那一秒只计 (1 − 1/12) 秒(“切换段不发射”,只描述);
  E_av   = P_tx·Δt·Σ 可用发射机秒;
  关机秒 = 时隙开头真实节点为关机的秒数;重启耗能 = 每次开机扣掉的 e_rst 之和;都只计 t < T_score。

用法:python add_log.py OUT.jsonl     从 OUT.jsonl 旁的 <名字>.sched/ 里读排程,重新生成实例、重放,与存下的行逐项核对(只许开发种子)。"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys

import numpy as np

sys.dont_write_bytecode = True
SIM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sim_v2")
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)
import _paths  # noqa: E402,F401
import sim  # noqa: E402
from world import Run, Truth  # noqa: E402


def _count_row(row, prev):
    """(发射台数, 付切换损失的台数);row 已过 effective_row。"""
    f = row >= 0
    return int(f.sum()), int((f & (prev != row) & (prev != -2)).sum())


class CountRun(Run):
    def __init__(self, inst, dec, ctx):
        super().__init__(inst, dec, ctx)
        self.fire = 0; self.sw = 0; self.off = np.zeros(inst.K); self.rst = 0.0

    def energy(self, t, row_raw, prev):
        if t < self.ctx.T_score:
            f, s = _count_row(sim.effective_row(self.dec, row_raw, t), prev)
            self.fire += f; self.sw += s
        return super().energy(t, row_raw, prev)

    def step(self, t, e_in, on_slot=True):
        cnt = t < self.ctx.T_score and self.truth.node is not None
        if cnt:
            self.off += ~self.truth.on
            r0 = self.truth.acc["rst"].copy()
        out = super().step(t, e_in, on_slot)
        if cnt:
            self.rst += float((self.truth.acc["rst"] - r0).sum())
        return out


def replay(inst, dec, sched, ctx):
    """返回 (world.settle 同一结果, 发射与关机计数)。主循环与 world.settle 逐行相同。"""
    tr = Truth(inst, dec, ctx)
    N, K = inst.N, inst.K
    prev = np.full(N, -2, dtype=int)
    fire = sw = 0
    off = np.zeros(K)
    for t in range(ctx.T_score):
        e_in = np.zeros(K)
        if tr.node is not None:
            off += ~tr.on
        if inst.on[t]:
            row = sim.effective_row(dec, sched[t], t)
            f, s = _count_row(row, prev)
            fire += f; sw += s
            e_in, _ = tr.energy(t, row, prev)
            prev = row.copy()
        else:
            prev[prev != -2] = -1
        tr.step(t, e_in)
    out = tr.result()
    u = sim.P_TX * ctx.dt
    on = inst.on[:ctx.T_score]
    av = int((inst.avail[:, :ctx.T_score] & on[None, :]).sum()) if inst.avail is not None else int(on.sum()) * N
    rst = float(tr.acc["rst"].sum())
    e = dict(fire=fire, sw=sw, avail=av, E=u * fire, E_nosw=u * (fire - ctx.rho_sw * sw), E_av=u * av, ebar=fire / (N * ctx.T_score),
             off_s_mean=float(off.mean() * ctx.dt), off_s_max=float(off.max() * ctx.dt), rst_J=rst,
             rst_frac=(rst / out["e_deliv"] if out["e_deliv"] > 0 else 0.0))
    return out, e


def compare_live(live, e, ctx):
    """运行时逐秒计数对重放计数:不相等的项名列表(空 = 全部相等)。live 是 CountRun。"""
    bad = []
    if sim.P_TX * ctx.dt * live.fire != e["E"]:
        bad.append("E")
    if live.sw != e["sw"]:
        bad.append("sw")
    if float(live.off.mean() * ctx.dt) != e["off_s_mean"]:
        bad.append("off")
    if abs(live.rst - e["rst_J"]) > 1e-9 * max(1.0, e["rst_J"]):
        bad.append("rst")
    return bad


def main(path):
    import json
    import add_run as AR
    n = bad = 0
    for l in open(path):
        d = json.loads(l)
        AR.set_guard("dev", (d["seed"], d["seed"] + 1), spec_name=os.path.basename(path))
        inst, dec, ctx, _, _, _ = AR.guarded_prepare(d["N"], d["K"], d["sc"], d["seed"], d["rho_net"], d["cfg"])
        z = np.load(os.path.join(AR.sched_dir(path), AR.sched_name(d)))
        for m in d["J"]:
            s = z[m].astype(np.int64)
            out, e = replay(inst, dec, s, ctx)
            ok = AR.sched_sha(s) == d["sha"][m] and out["J"] == d["J"][m] and out["U"] == d["U"][m] and e == d["E"][m]
            n += 1; bad += not ok
            if not ok:
                print("不一致", d["N"], d["rho_net"], d["seed"], d["label"], m)
    print(f"从存档排程重放:{n} 个臂,不一致 {bad}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
