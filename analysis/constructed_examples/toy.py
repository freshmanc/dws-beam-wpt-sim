"""S8 小例子框架：1 台发射机、K 个节点、每秒从若干“对准选项”里选一个，选项 j 给各节点送 E[t][j]（向量）。
DWS-0 = sim_v2 policies.dws0 的同式（权重 Q/L，Q=C-b+累计缺电能量；值=Σ Q/L·min(e, C-b+L)）。
P-DWS = policies.pdws / T1c_toy_S1rel.py 的同式（单侧罚+影子电量+z 队列+相对 θ 截 0+封顶奖励 Γ）。
默认参数同正式：V=10, c=4(ct=4), κ=0.5, Γ=32, H=12·aC, g0=aC, ρ_sw=0。"""
import numpy as np
from scipy.optimize import linprog

def Jf(U, lam): return (1-lam)*U.mean()+lam*U.max()

def run(Efun, T, K, lam, method, aC=300.0, b0=None, V=10.0, ct=4.0, kappa=0.5, G=32.0, Hmul=12.0, Ts=None, em=None):
    L = np.ones(K); C = aC*L
    b = C.copy() if b0 is None else np.asarray(b0, float)*C
    Ts = T if Ts is None else Ts
    sh = np.zeros(K); out_t = np.zeros((T, K))
    if method == "dws0":
        Q = C - b
    else:
        c = ct*V/10; H = Hmul*aC; g0 = aC
        A = V*(1-lam)/K; wn = np.ones(K); M = (A+V*lam)/wn+1
        thmax = C+L-em-L*M/c; assert (thmax >= 0).all(), thmax
        bs = b.copy(); Z = np.zeros(K); Y = np.zeros(K)
    for t in range(T):
        E = Efun(t)
        if method == "dws0":
            room = C-b+L
            vals = [(Q/L*np.minimum(E[j], room)).sum() for j in range(len(E))]
        else:
            th = np.maximum(0, thmax-L*kappa*np.minimum(H, Y.max()-Y))
            W = Z+A/wn-c*np.maximum(bs-th, 0)/L + G*np.minimum(1, np.maximum(th-bs, 0)/(g0*L))
            room = C-bs+L
            vals = [(np.maximum(W, 0)*np.minimum(E[j], room)).sum() for j in range(len(E))]
        j = int(np.argmax(vals)); e = E[j] if vals[j] > 0 else np.zeros(K)
        if method == "dws0":
            ehat = np.minimum(e, C-b+L)
        else:
            s = np.where(W > 0, np.minimum(e, C+L-bs), 0.0); bs = np.clip(bs+s-L, 0, C)
            z = 1.0 if (wn*Z).sum() > V*lam else 0.0
            Z = np.maximum(Z+1-s/L-z, 0)
        nb = b+e-L; u = np.maximum(0, -nb)/L; b = np.clip(nb, 0, C)
        if method == "dws0":
            Q = np.maximum(Q+L-ehat, 0)
        else:
            Y += u
        out_t[t] = u
    U = out_t[T-Ts:].mean(axis=0)
    return U, Jf(U, lam), out_t

def lp_opt(Elist, K, lam, aC=300.0, b0=None, Ts=None):
    """逐秒分数指派 + 电池动态的 LP（对整数指派是松弛 ⇒ 下界；T 大时可达）。Elist[t] 是 (nopt,K)。"""
    T = len(Elist); Ts = T if Ts is None else Ts
    L = 1.0; C = aC
    bb = np.full(K, C) if b0 is None else np.asarray(b0, float)*C
    nopt = Elist[0].shape[0]
    # 变量：π[t,j] (T*nopt), b[t+1,k] (T*K), u[t,k] (T*K), m (max), 
    nP = T*nopt; nB = T*K; nU = T*K
    iP = lambda t, j: t*nopt+j
    iB = lambda t, k: nP+t*K+k      # b at t+1
    iU = lambda t, k: nP+nB+t*K+k
    im = nP+nB+nU; nv = im+1
    from scipy.sparse import lil_matrix
    Aeq = lil_matrix((T*K, nv)); beq = np.zeros(T*K)
    # b_{t+1} = b_t + Σ π E - L + u - spill ; spill>=0 处理：用 b_{t+1} <= b_t+ΣπE-L+u（允许浪费）
    Aub_rows = []; 
    Aub = lil_matrix((T*K + T + (T*K if True else 0) + K, nv)); bub = []
    r = 0
    for t in range(T):
        for k in range(K):
            # b_{t+1} - b_t - ΣπE - u <= -L
            Aub[r, iB(t, k)] = 1
            if t > 0: Aub[r, iB(t-1, k)] = -1
            for j in range(nopt):
                if Elist[t][j, k] != 0: Aub[r, iP(t, j)] = -Elist[t][j, k]
            Aub[r, iU(t, k)] = -1
            bub.append(-L + (bb[k] if t == 0 else 0)); r += 1
    for t in range(T):
        for j in range(nopt): Aub[r, iP(t, j)] = 1
        bub.append(1); r += 1
    t0 = T-Ts
    for k in range(K):
        for t in range(t0, T): Aub[r, iU(t, k)] = 1/Ts
        Aub[r, im] = -1; bub.append(0); r += 1
    Aub = Aub[:r]
    cvec = np.zeros(nv)
    for k in range(K):
        for t in range(t0, T): cvec[iU(t, k)] = (1-lam)/K/Ts
    cvec[im] = lam
    bounds = [(0, None)]*nP + [(0, C)]*nB + [(0, L)]*nU + [(0, None)]
    res = linprog(cvec, A_ub=Aub.tocsr(), b_ub=np.array(bub), bounds=bounds, method="highs")
    assert res.status == 0, res.message
    u = res.x[nP+nB:nP+nB+nU].reshape(T, K)
    U = u[t0:].mean(axis=0)
    return U, res.fun

def lp_static(E, K, lam):
    """静态 E 的长期最优（J_rlx(1)）：时间份额 f_j。"""
    nopt = E.shape[0]
    # vars f (nopt), U (K), m
    nv = nopt+K+1
    c = np.zeros(nv); c[nopt:nopt+K] = (1-lam)/K; c[-1] = lam
    Aub = []; bub = []
    for k in range(K):   # U_k >= 1 - Σ f E_jk
        row = np.zeros(nv); row[:nopt] = -E[:, k]; row[nopt+k] = -1; Aub.append(row); bub.append(-1)
        row = np.zeros(nv); row[nopt+k] = 1; row[-1] = -1; Aub.append(row); bub.append(0)
    row = np.zeros(nv); row[:nopt] = 1; Aub.append(row); bub.append(1)
    res = linprog(c, A_ub=np.array(Aub), b_ub=bub, bounds=[(0, None)]*nopt+[(0, 1)]*K+[(0, None)], method="highs")
    return res.x[nopt:nopt+K], res.fun
