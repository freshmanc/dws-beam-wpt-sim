"""命题 B(ii) 的计算机辅助核验：例 2（S8_toy_all.py）在 P-DWS 下的精确整数仿真。
与 toy.py 的 method="pdws" 分支逐式相同（V=10, λ=0.5, χ=4, μ=0.5, Γ=32, H=12·aC, g0=aC, aC=300, ℓ=1, Δt=1,
e=3.3, b(0)=0.6C）。所有量都是 1/60 的整数倍，因此用整数（单位 1/60）做精确运算，没有浮点误差。
W 乘以 4500 后为整数：4500·W = 75·Z + 7500 − 300·(b̃−θ)^+ + min(144000, 8·(θ−b̃)^+)（Z,b̃,θ 以 1/60 为单位）。

输出：
 (1) 阶段一（节点 0 收不到电）的轨迹、进入固定 θ=(θmax,0,0) 后的周期；
 (2) 对每个周期状态，恢复后按固定 θ 的约化系统跑到状态重复，记录节点 1、2 的断电总量；
 (3) 对 D < D1 的每个 D 逐一跑完整系统（含 Y、θ）到全状态重复；
 (4) 汇总：sup_D 恢复后节点 1+2 断电总量。
用法： python3 propB_exact.py
"""
import sys, time

U = 60
E60 = 198            # 3.3
L60 = 60
C60 = 18000          # 300
TH = 17747           # θmax = 301 − 3.3 − (23/3)/4 = 17747/60
H60 = 216000         # 3600
ZB = 300             # Vλ = 5
B0 = 10800           # 0.6C = 180
K = 3

def theta(Y):
    ym = max(Y)
    out = []
    for k in range(K):
        d = min(H60, ym - Y[k])
        assert d % 2 == 0
        out.append(max(0, TH - d // 2))
    return out

def step(b, bs, Z, Y, node0_on, th=None):
    """一个时隙。返回新状态和 (u, ut, j)。th=None 时由 Y 计算。"""
    if th is None:
        th = theta(Y)
    w = [75 * Z[k] + 7500 - 300 * max(bs[k] - th[k], 0) + min(144000, 8 * max(th[k] - bs[k], 0)) for k in range(K)]
    Ediag = [E60 if node0_on else 0, E60, E60]
    vals = [max(w[j], 0) * min(Ediag[j], C60 - bs[j] + L60) for j in range(K)]
    j = 0
    for i in range(1, K):
        if vals[i] > vals[j]:
            j = i
    e = [0] * K
    if vals[j] > 0:
        e[j] = Ediag[j]
    x = [min(e[k], C60 + L60 - bs[k]) if w[k] > 0 else 0 for k in range(K)]
    ut = [max(0, L60 - bs[k] - x[k]) for k in range(K)]
    nbs = [min(C60, max(0, bs[k] + x[k] - L60)) for k in range(K)]
    z = 1 if sum(Z) > ZB else 0
    nZ = [max(Z[k] + L60 - x[k] - L60 * z, 0) for k in range(K)]
    nb_raw = [b[k] + e[k] - L60 for k in range(K)]
    u = [max(0, -v) for v in nb_raw]
    nb = [min(C60, max(0, v)) for v in nb_raw]
    nY = [Y[k] + u[k] for k in range(K)]
    return nb, nbs, nZ, nY, u, ut, (j if vals[j] > 0 else -1)

def main():
    t0 = time.time()
    # ---------- (1) 阶段一轨迹 ----------
    TMAX1 = 40000
    b = [B0] * K; bs = [B0] * K; Z = [0] * K; Y = [0] * K
    traj = []   # traj[t] = state before slot t
    shadow_eq = True
    for t in range(TMAX1 + 1):
        traj.append((tuple(b), tuple(bs), tuple(Z), tuple(Y)))
        if b != bs:
            shadow_eq = False
        b, bs, Z, Y, u, ut, j = step(b, bs, Z, Y, False)
    print("阶段一 b̃≡b：", shadow_eq)
    # t1: 此后 θ=(TH,0,0)
    t1 = None
    for t, (b_, bs_, Z_, Y_) in enumerate(traj):
        if Y_[0] - Y_[1] >= 2 * TH and Y_[0] - Y_[2] >= 2 * TH:
            t1 = t; break
    print("阶段一 θ 进入 (θmax,0,0) 的时刻 t1 =", t1, " 此时 Y=", [y / U for y in traj[t1][3]])
    # 单调性核对：t>=t1 时 Y0-Yk 不减
    for t in range(t1, TMAX1):
        for k in (1, 2):
            assert traj[t + 1][3][0] - traj[t + 1][3][k] >= traj[t][3][0] - traj[t][3][k]
    seen = {}
    ta = tb = None
    for t in range(t1, TMAX1 + 1):
        R = traj[t][:3]
        if R in seen:
            ta, tb = seen[R], t; break
        seen[R] = t
    P = tb - ta
    dY = [(traj[tb][3][k] - traj[ta][3][k]) / U for k in range(K)]
    print(f"阶段一约化状态 (b,b̃,Z) 周期：从 t={ta} 起周期 P={P}；每周期 Y 增量 {dY}（节点1、2 每秒断电 {[(dY[k])/P for k in (1,2)]}）")
    print("  周期起点状态：b=", [v / U for v in traj[ta][0]], " Z=", [v / U for v in traj[ta][2]])

    # ---------- (2) 恢复后，固定 θ 的约化系统 ----------
    def post_reduced(R):
        b, bs, Z = [list(v) for v in R]
        Y = [0, 0, 0]
        seen = {}
        t = 0
        maxlen = 200000
        while t < maxlen:
            key = (tuple(b), tuple(bs), tuple(Z))
            if key in seen:
                return Y, seen[key], t, b == bs
            seen[key] = t
            assert b == bs
            b, bs, Z, Y, u, ut, j = step(b, bs, Z, Y, True, th=[TH, 0, 0])
            t += 1
        raise RuntimeError("no cycle")
    worst = [0, 0, 0]; worst_sum = 0; worst_len = 0; worst_cyc = 0
    for tt in range(ta, tb):
        Yp, cs, ce, eq = post_reduced(traj[tt][:3])
        # 状态重复且 Y 只增不减：重复区间内 Y 不变才对；约化系统里 Y 不进状态，故另核周期内 Y 增量
        s = Yp[1] + Yp[2]
        worst = [max(worst[k], Yp[k]) for k in range(K)]
        worst_sum = max(worst_sum, s); worst_len = max(worst_len, cs); worst_cyc = max(worst_cyc, ce - cs)
    # 周期内无断电的核对：从每个起点再跑一遍，测周期段 Y 增量
    def cyc_outage(R):
        b, bs, Z = [list(v) for v in R]
        Y = [0, 0, 0]; seen = {}; hist = []
        t = 0
        while True:
            key = (tuple(b), tuple(bs), tuple(Z))
            if key in seen:
                c0 = seen[key]
                return [Y[k] - hist[c0][k] for k in range(K)]
            seen[key] = t; hist.append(list(Y))
            b, bs, Z, Y, u, ut, j = step(b, bs, Z, Y, True, th=[TH, 0, 0]); t += 1
    cyc_max = [0, 0, 0]
    for tt in range(ta, tb):
        co = cyc_outage(traj[tt][:3])
        cyc_max = [max(cyc_max[k], co[k]) for k in range(K)]
    print(f"恢复后约化系统（{P} 个起点）：节点 0/1/2 断电最大 {[w / U for w in worst]}；节点1+2 最大 {worst_sum / U}；"
          f"进入周期最晚 {worst_len} 秒；周期最长 {worst_cyc}；周期内断电最大 {[c / U for c in cyc_max]}")
    assert cyc_max == [0, 0, 0]
    # D1：对 D>=D1，阶段一状态在周期上，且 Y0-Yk - worst_k >= 2·TH，固定 θ 假设在恢复后全程成立
    D1 = None
    for D in range(ta, TMAX1 + 1):
        Y_ = traj[D][3]
        if all(Y_[0] - (Y_[k] + worst[k]) >= 2 * TH for k in (1, 2)) and Y_[0] >= max(Y_[1] + worst[1], Y_[2] + worst[2]):
            D1 = D; break
    print("D1 =", D1)

    # ---------- (3) D < D1 逐一完整仿真 ----------
    allmax = 0; argD = None; maxlen_all = 0; res = {}
    for D in range(0, D1):
        b, bs, Z, Y = [list(v) for v in traj[D]]
        Y0 = list(Y)
        seen = {}
        t = 0
        while True:
            key = (tuple(b), tuple(bs), tuple(Z), tuple(Y))
            if key in seen:
                break
            seen[key] = t
            b, bs, Z, Y, u, ut, j = step(b, bs, Z, Y, True)
            t += 1
            if t > 300000:
                raise RuntimeError(f"D={D} no cycle")
        s = (Y[1] - Y0[1]) + (Y[2] - Y0[2])
        res[D] = s
        maxlen_all = max(maxlen_all, seen[key])
        if s > allmax:
            allmax, argD = s, D
    print(f"D<D1（共 {D1} 个）完整仿真：恢复后节点1+2 断电最大 {allmax / U}（D={argD}）；进入周期最晚 {maxlen_all} 秒")
    for D in [0, 100, 180, 300, 500, 1000, 2000, 3000, 5000]:
        if D in res:
            print(f"   D={D}: 恢复后节点1+2 断电总量 {res[D] / U}")
    print(f"结论：sup_D 恢复后节点1+2 断电总量 = {max(allmax, worst_sum) / U} 秒（D≥D1 部分 ≤ {worst_sum / U}）")
    # 阶段一里节点1+2 的断电（随 D 线性增长，单独报告）
    for D in [1000, 3000, 10000, 30000]:
        if D <= TMAX1:
            print(f"   阶段一 [0,{D}) 节点1+2 断电 {(traj[D][3][1] + traj[D][3][2]) / U}")
    print(f"用时 {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
