import numpy as np
import sim
from sim import DT

FRAME = 10
CELL = 0.5
N_OCC = 4


def _clusters(inst, t, reach):
    N, K = inst.N, inst.K
    d = np.linalg.norm(inst.pos[:, t][None] - inst.tx[:, None], axis=-1)
    left = set(range(K)); cl = [[] for _ in range(N)]; n = 0; stall = 0
    while left and stall < N:
        cand = [k for k in left if reach[n, k]]
        if cand:
            k = min(cand, key=lambda k: (d[n, k], k)); cl[n].append(k); left.discard(k); stall = 0
        else:
            stall += 1
        n = (n + 1) % N
    return cl


def _lp_maxmin(S, load, pairs_ok, weighted):
    from scipy.optimize import linprog
    N, K, _ = S.shape
    idx = np.argwhere(pairs_ok); nv = len(idx)
    x = np.zeros((N, K))
    if nv == 0:
        return x
    w = load / load.mean() if weighted else np.ones(K)
    direct = pairs_ok.any(axis=0)
    A, b = [], []
    for j in range(K):
        sup = S[idx[:, 0], idx[:, 1], j]
        if not sup.any():
            continue
        sc = 1.0 / max(sup.max(), 1e-30)
        if direct[j]:
            row = np.zeros(nv + 1 + K); row[:nv] = -sup * sc; row[nv] = w[j] * sc; A.append(row); b.append(0.0)
        row = np.zeros(nv + 1 + K); row[:nv] = -sup * sc; row[nv + 1 + j] = w[j] * sc; A.append(row); b.append(0.0)
    for n in range(N):
        row = np.zeros(nv + 1 + K); row[:nv] = (idx[:, 0] == n); A.append(row); b.append(1.0)
    c = np.zeros(nv + 1 + K); c[nv] = -1.0; c[nv + 1:] = -1e-3
    r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=[(0, None)] * (nv + 1) + [(0, None)] * K, method="highs")
    if r.status == 0:
        x[idx[:, 0], idx[:, 1]] = r.x[:nv]
    return x


def sawada(inst, mode="rr"):
    import beam
    T, N, K = inst.T, inst.N, inst.K
    sched = -np.ones((T, N), dtype=int)
    for f0 in range(0, T, FRAME):
        reach = inst.P[:, :, f0] > 0
        cl = _clusters(inst, f0, reach)
        if mode == "rr":
            for n in range(N):
                m = cl[n]
                if not m:
                    continue
                L = min(FRAME, T - f0); base, extra = divmod(L, len(m))
                rot = (f0 // FRAME) % len(m); order = m[rot:] + m[:rot]
                t = f0
                for i, k in enumerate(order):
                    dur = base + (i < extra)
                    sched[t:t + dur, n] = k; t += dur
        else:
            S = beam.spill_matrix(inst.tx, inst.pos[:, f0], inst.nel, inst.spill_eps) if inst.spill else None
            if S is None:
                S = np.zeros((N, K, K)); S[:, np.arange(K), np.arange(K)] = inst.P[:, :, f0]
            ok = np.zeros((N, K), bool)
            for n in range(N):
                ok[n, cl[n]] = True
            ok &= reach
            x = _lp_maxmin(S, inst.load, ok, weighted=(mode == "mmw"))
            L = min(FRAME, T - f0)
            for n in range(N):
                cred = np.zeros(K); cur = -1
                for t in range(f0, f0 + L):
                    cred += x[n]
                    if x[n].sum() <= 1e-9:
                        break
                    k = int(np.argmax(cred))
                    if cur >= 0 and cred[cur] >= cred[k] - 1.0:
                        k = cur
                    sched[t, n] = k; cred[k] -= 1.0; cur = k
    if inst.avail is not None:
        sched[~inst.avail.T] = -1
    return sched


def mic_queue(inst):
    import baselines2 as B
    T, N, K = inst.T, inst.N, inst.K
    if np.allclose(inst.cap / inst.load, (inst.cap / inst.load)[0]):
        return B.soc_rule(inst, band=0.0)
    raise NotImplementedError("cap 不与 load 成比例时需单独实现")


def _cells(arc):
    return np.floor(np.mod(arc, sim.LOOP_LEN) / CELL).astype(int)


_OCC_FIELDS = ("dwell_mode", "takt_s", "takt_jit", "dwell_max", "p_stop", "conveyor", "line_stop", "stop_mode",
               "outage_rate", "outage_len", "q_scan", "scan_max", "speed", "person_dest")


def estimate_occ(inst, make_kw, seed, n_inst=N_OCC):
    C = int(np.ceil(sim.LOOP_LEN / CELL))
    occ = np.zeros((inst.K, C)); a = np.zeros(inst.N)
    kw = dict(make_kw); kw["spill"] = False
    if kw.get("calib") == "phys_open_spill":
        kw["calib"] = "phys_open"
    for i in range(n_inst):
        ins = sim.make_instance(inst.N, inst.K, inst.T, 1.0, 7_000_000 + 1000 * seed + i, **kw)
        for f in _OCC_FIELDS:
            assert getattr(ins, f) == getattr(inst, f), ("estimate_occ 参数与实例不一致", f, getattr(ins, f), getattr(inst, f))
        cc = _cells(ins.arc)
        for k in range(inst.K):
            occ[k] += np.bincount(cc[k], minlength=C) / inst.T
        a += ins.avail.mean(axis=1) if ins.avail is not None else 1.0
    return occ / n_inst, a / n_inst


def _fluid_lp(Pc, load, occ, a):
    import scipy.sparse as sp
    from scipy.optimize import linprog
    N, C = Pc.shape; K = len(load)
    nn, kk, cc = np.nonzero((Pc[:, None, :] > 0) & (occ[None] > 0) & (a[:, None, None] > 0))
    nv = len(nn)
    x = np.zeros((N, K, C))
    if nv == 0:
        return x
    w = load / load.mean(); scale = 1.0 / Pc.max()
    rows = np.concatenate([kk, K + nn]); cols = np.concatenate([np.arange(nv), np.arange(nv)])
    vals = np.concatenate([-Pc[nn, cc] * scale, np.ones(nv)])
    A = sp.coo_matrix((vals, (rows, cols)), shape=(K + N, nv + 1)).tolil()
    for k in range(K):
        A[k, nv] = w[k]
    b = np.concatenate([np.zeros(K), np.ones(N)])
    ub = occ[kk, cc] * a[nn]
    c = np.zeros(nv + 1); c[nv] = -1.0; c[:nv] = -1e-6
    r = linprog(c, A_ub=A.tocsr(), b_ub=b, bounds=list(zip(np.zeros(nv), ub)) + [(0, None)], method="highs")
    assert r.status == 0, r.message
    x[nn, kk, cc] = r.x[:nv]
    return x


def fluid_lp(inst, occ, a, resolve=False):
    T, N, K = inst.T, inst.N, inst.K
    C = occ.shape[1]
    centers = sim.arc_to_xy((np.arange(C) + 0.5) * CELL)
    Pc = sim.rx_power(inst.tx, centers)
    cache = {}
    def shares(av):
        key = av.tobytes() if resolve else b"base"
        if key not in cache:
            aa = av.astype(float) if resolve else a
            x = _fluid_lp(Pc, inst.load, occ, aa)
            cache[key] = (x.sum(axis=(0, 2)), x.sum(axis=1) > 1e-12)
        return cache[key]
    cells = _cells(inst.arc)
    sched = -np.ones((T, N), dtype=int)
    debt = np.zeros(K); cur = np.full(N, -1)
    for t in range(T):
        av = inst.avail[:, t] if inst.avail is not None else np.ones(N, bool)
        sk, ok = shares(av)
        debt += sk
        if not inst.on[t]:
            continue
        ct = cells[:, t]
        for n in range(N):
            if not av[n]:
                cur[n] = -1; continue
            cand = inst.P[n, :, t] > 0
            if not cand.any():
                cur[n] = -1; continue
            score = np.where(cand, debt - np.where(ok[n, ct], 0.0, 1e6), -np.inf)
            k = int(np.argmax(score))
            if cur[n] >= 0 and cand[cur[n]] and score[cur[n]] >= score[k] - 1.0:
                k = int(cur[n])
            sched[t, n] = k; debt[k] -= 1.0; cur[n] = k
    return sched
