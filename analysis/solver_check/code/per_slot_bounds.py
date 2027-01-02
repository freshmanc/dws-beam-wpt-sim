"""Functions of the per-slot check in the Supplementary Material (MILP for the linear rectifier, concave-envelope bound for a measured
curve, and the sample-path relaxation), copied verbatim from the script that produced those numbers. The rest of that script (driver and
logging) is not included. b4_hull.py and c4_jrt.py read the source of these functions from this file; it is not meant to be run."""
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, coo_matrix
import sim
from sim import DT

MILP_OPT = dict(disp=False, mip_rel_gap=1e-9, time_limit=60.0)


def F_of(Wp, room, e):
    return float((Wp * np.minimum(e, room)).sum())


def lin_energy(a3, row):
    """a3: (N,J,K) 每对 (n,j) 送到各节点的能量(已乘 DT、frac)。row: 每台目标,-1 空闲。"""
    e = np.zeros(a3.shape[2])
    for n, j in enumerate(row):
        if j >= 0:
            e += a3[n, j]
    return e


def milp_lin(a3, Wp, room):
    """max Σ_k Wp_k y_k,y_k ≤ room_k,y_k ≤ Σ a3[n,j,k] x_nj,Σ_j x_nj ≤ 1,x 二元。返回 (值, 对偶界, row)。"""
    N, J, K = a3.shape
    P = np.where(Wp > 0)[0]
    if len(P) == 0:
        return 0.0, 0.0, -np.ones(N, dtype=int)
    pairs = [(n, j) for n in range(N) for j in range(J) if a3[n, j, P].sum() > 0]
    if not pairs:
        return 0.0, 0.0, -np.ones(N, dtype=int)
    nx, ny = len(pairs), len(P)
    c = np.zeros(nx + ny); c[nx:] = -Wp[P]
    A = lil_matrix((N + ny, nx + ny)); lo = []; hi = []
    for i, (n, j) in enumerate(pairs):
        A[n, i] = 1.0
    lo += [-np.inf] * N; hi += [1.0] * N
    for q, k in enumerate(P):
        A[N + q, nx + q] = 1.0
        for i, (n, j) in enumerate(pairs):
            if a3[n, j, k] > 0:
                A[N + q, i] = -a3[n, j, k]
        lo.append(-np.inf); hi.append(0.0)
    integ = np.r_[np.ones(nx), np.zeros(ny)]
    bnd = Bounds(np.zeros(nx + ny), np.r_[np.ones(nx), room[P]])
    r = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=bnd, options=MILP_OPT)
    assert r.status == 0, (r.status, r.message)
    row = -np.ones(N, dtype=int)
    for i, (n, j) in enumerate(pairs):
        if r.x[i] > 0.5:
            row[n] = j
    db = getattr(r, "mip_dual_bound", None)
    return -float(r.fun), (-float(db) if db is not None and np.isfinite(db) else -float(r.fun)), row


def hull_pieces(fun, pmax, m=4000):
    """f 在 [0,pmax] 上的上凹包络,返回仿射段 (α,β) 列表:ĝ(p)=min_i α_i+β_i p ≥ f(p)。加安全余量使逐点成立。"""
    p = np.r_[0.0, np.geomspace(pmax * 1e-9, pmax, m)]
    f = fun(p)
    hull = [0]
    for i in range(1, len(p)):                       # 上凸包(Andrew monotone chain,取上侧)
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            if (f[i2] - f[i1]) * (p[i] - p[i1]) <= (f[i] - f[i1]) * (p[i2] - p[i1]):
                hull.pop()
            else:
                break
        hull.append(i)
    pcs = []
    for a, b in zip(hull[:-1], hull[1:]):
        be = (f[b] - f[a]) / (p[b] - p[a]); al = f[a] - be * p[a]
        pcs.append((al, be))
    pcs.append((float(f[hull[-1]]), 0.0))             # 超过 pmax 后不再增长(f 单调且已饱和时成立,下面核)
    pd = np.r_[0.0, np.geomspace(pmax * 1e-10, pmax, 200000)]
    g = np.min([al + be * pd for al, be in pcs], axis=0)
    gap = float(np.max(fun(pd) - g))
    eps = max(gap, 0.0) * 1.0001 + 1e-15
    return [(al + eps, be) for al, be in pcs], gap


def milp_rectA(R3, prevmask, Wp, room, pcs):
    """曲线A 上界:e_k ≤ DT[ρ ĝ(rf_nosw_k) + (1−ρ) ĝ(rf_all_k)]。R3: (N,J,K) 射频功率;prevmask[n,j]: 不换对象。"""
    N, J, K = R3.shape
    P = np.where(Wp > 0)[0]
    if len(P) == 0:
        return 0.0, -np.ones(N, dtype=int)
    pairs = [(n, j) for n in range(N) for j in range(J) if R3[n, j, P].sum() > 0]
    if not pairs:
        return 0.0, -np.ones(N, dtype=int)
    nx, ny = len(pairs), len(P)
    # 变量: x(nx) | y(ny) | u(ny)=ĝ(rf_nosw) | v(ny)=ĝ(rf_all)
    nv = nx + 3 * ny
    c = np.zeros(nv); c[nx:nx + ny] = -Wp[P]
    npc = len(pcs)
    nrow = N + ny + 2 * ny * npc
    A = lil_matrix((nrow, nv)); lo = np.full(nrow, -np.inf); hi = np.zeros(nrow)
    for i, (n, j) in enumerate(pairs):
        A[n, i] = 1.0
    hi[:N] = 1.0
    rho = sim.RHO_SW
    for q, k in enumerate(P):
        r0 = N + q                                       # y − DT(ρu + (1−ρ)v) ≤ 0
        A[r0, nx + q] = 1.0; A[r0, nx + ny + q] = -DT * rho; A[r0, nx + 2 * ny + q] = -DT * (1 - rho)
        for s, (al, be) in enumerate(pcs):
            ru = N + ny + (q * npc + s) * 2
            A[ru, nx + ny + q] = 1.0; A[ru + 1, nx + 2 * ny + q] = 1.0
            for i, (n, j) in enumerate(pairs):
                v = R3[n, j, k]
                if v > 0:
                    A[ru + 1, i] = -be * v
                    if prevmask[n, j]:
                        A[ru, i] = -be * v
            hi[ru] = al; hi[ru + 1] = al
    integ = np.r_[np.ones(nx), np.zeros(3 * ny)]
    ub = np.r_[np.ones(nx), room[P], np.full(2 * ny, np.inf)]
    r = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ, bounds=Bounds(np.zeros(nv), ub), options=MILP_OPT)
    assert r.status == 0, (r.status, r.message)
    row = -np.ones(N, dtype=int)
    for i, (n, j) in enumerate(pairs):
        if r.x[i] > 0.5:
            row[n] = j
    db = getattr(r, "mip_dual_bound", None)
    return (-float(db) if db is not None and np.isfinite(db) else -float(r.fun)), row


def relax_T(inst, dec, T_score, lam, phi):
    """样本路径松弛基准:min J((1 − φ ē/d)⁺),ē_k = (1/T)Σ_t Σ_{n,j} x_{tnj} S_{njk}(t)Δt,Σ_j x_{tnj} ≤ 1,x ≥ 0;
    无储能上限、无切换损失、不计初始电量、不分先后。LP(HiGHS)。"""
    N, K = inst.N, inst.K
    d = inst.load * DT
    cols = []; rows_k = []; vals = []; rows_nt = []
    nv = 0
    for t in range(T_score):
        if not inst.on[t]:
            continue
        S = sim.spill_at(dec, t) * DT                       # (N,J,K),含 avail
        for n in range(N):
            for j in range(K):
                v = S[n, j]
                if v.sum() <= 0:
                    continue
                for k in np.nonzero(v)[0]:
                    cols.append(nv); rows_k.append(k); vals.append(phi * v[k] / (d[k] * T_score))
                rows_nt.append((t * N + n, nv))
                nv += 1
    # 变量: x(nv) | U(K) | m
    nU = K; tot = nv + nU + 1
    c = np.zeros(tot); c[nv:nv + K] = (1 - lam) / K; c[-1] = lam
    # U_k + Σ coef x ≥ 1  →  −U_k − Σ coef x ≤ −1
    A1 = coo_matrix((-np.array(vals), (np.array(rows_k), np.array(cols))), shape=(K, tot)).tolil()
    for k in range(K):
        A1[k, nv + k] = -1.0
    b1 = -np.ones(K)
    # U_k − m ≤ 0
    A2 = lil_matrix((K, tot))
    for k in range(K):
        A2[k, nv + k] = 1.0; A2[k, -1] = -1.0
    b2 = np.zeros(K)
    # Σ_j x_{tnj} ≤ 1
    keys = sorted(set(r for r, _ in rows_nt)); idx = {r: i for i, r in enumerate(keys)}
    A3 = coo_matrix((np.ones(len(rows_nt)), ([idx[r] for r, _ in rows_nt], [v for _, v in rows_nt])), shape=(len(keys), tot))
    from scipy.sparse import vstack
    A = vstack([A1.tocsr(), A2.tocsr(), A3.tocsr()]).tocsr()
    b = np.r_[b1, b2, np.ones(len(keys))]
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * tot, method="highs")
    assert r.status == 0, r.message
    return float(r.fun), nv
