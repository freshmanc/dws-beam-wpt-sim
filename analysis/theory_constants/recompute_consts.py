"""Recomputes the constants quoted in Section S19 of the Supplementary Material from s3v2_consts.json
(80 development instances, linear rectifier) and from the published rectifier fits.
No simulation is run.  Usage: python recompute_consts.py > recompute_consts.out
Per instance the file gives g = ebar/(mean load*dt) through BG_slot = 32*K*g and
nu_min = g/emax_over_d_max; C_k/d_k = a (equal for all nodes), slot length 1 s."""
import json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "s3v2_consts.json")))
LAM, GBAR, MU0 = 0.5, 32.0, 5.0
TARGET = 0.1

def unpack(r):
    K = r["K"]; g = r["BG_slot"] / (GBAR * K); numin = g / r["emax_over_d_max"]
    return K, g, numin, LAM + (1 - LAM) / K, r["B1"]

def tight(K, g, chi, r=1.0):                       # B1', B2' (ebar >= 2d checked below)
    return 0.5 * K * (1 + r * g), 0.5 * chi * K * (1 + r * (g - 2))

def vmax(a, g, numin, c, chi):                      # exact form of the V range (theta_k >= d_k)
    return (numin * (chi * a - 1) - chi * g) / c

def storage(S, K, g, numin, c, chi, gap=TARGET):    # smallest a with S/vmax(a) <= gap
    V = S / gap
    return V, ((V * c + chi * g) / numin + 1) / chi

def default_family(K, g, numin, c, B1, chi=4.0):    # C/d=30V, mu=5/V, Ycap=12 a, Theorem 1 constants
    def S(V):
        a = 30 * V; mu = MU0 / V; dep = mu * 12 * a
        # all lower targets positive at the solution (asserted), so the sum is linear in 1/nu
        Bth = chi * mu * (K * g - K + (V * c * K + K) / chi + dep * K)
        return B1 * (1 + chi) + Bth + GBAR * K      # B3 = 0 when theta^min >= d (asserted)
    lo, hi = 1e3, 1e7
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if S(mid) / mid > TARGET: lo = mid
        else: hi = mid
    a = 30 * hi
    th = a + 1 - g / numin - (hi * c / numin + 1) / chi - 60 * MU0 * 6
    assert abs(MU0 / hi * 12 * a - 1800) < 1e-6 and th >= 1
    return hi, a

def fmt(x, s=1.0, n=1):
    x = np.asarray(x) / s
    return f"{x.mean():.{n}f} ({x.min():.{n}f}-{x.max():.{n}f})"

print("== instance summary")
for K in (20, 40):
    q = [r for r in R if r["K"] == K]
    u = [unpack(r) for r in q]
    print(K, len(q), "g", fmt([x[1] for x in u], n=2), "nu_min", fmt([x[2] for x in u], n=3),
          "ebar/d over instances: min", round(min(r["emax_over_d_min"] for r in q), 3), "max", round(max(r["emax_over_d_max"] for r in q), 2))
    assert min(r["emax_over_d_min"] for r in q) >= 2
    print("   B1", fmt([x[4] for x in u]), "| B1'", fmt([tight(x[0], x[1], 1)[0] for x in u]), "| B2'/chi", fmt([tight(x[0], x[1], 1)[1] for x in u]))

print("== table: V and storage for a long-run gap of 0.1 to Jrlx(phib); mean (range)")
for K in (20, 40):
    u = [unpack(r) for r in R if r["K"] == K]
    z = [default_family(*x) for x in u]
    print(f"K={K} Thm1, default family      V {fmt([a for a,_ in z],n=0)}  hours {fmt([b for _,b in z],3600)}")
    for chi in (4.0, 20.0):
        z = [storage(x[4] * (1 + chi) + GBAR * K, *x[:4], chi) for x in u]
        print(f"K={K} Thm1, mu=0 V=Vmax chi={chi:.0f}   V {fmt([a for a,_ in z],n=0)}  min {fmt([b for _,b in z],60)}  hours {fmt([b for _,b in z],3600,2)}")
    for G in (32.0, 0.0):
        for chi in (4.0, 20.0):
            z = []
            for x in u:
                S = sum(tight(x[0], x[1], chi)) + G * K
                V, a = storage(S, *x[:4], chi); assert abs(vmax(a, x[1], x[2], x[3], chi) / V - 1) < 1e-9; z.append((V, a))
            print(f"K={K} tight, Gbar={G:.0f} chi={chi:.0f}      V {fmt([a for a,_ in z],n=0)}  min {fmt([b for _,b in z],60)}")

print("== default storage 300 s with tightened constants (chi grid up to 1e5: the long-run value is the limit chi->infinity, not attained)")
CH = np.logspace(-1, 5, 241)
for K in (20, 40):
    u = [unpack(r) for r in R if r["K"] == K]
    for G in (32.0, 0.0):
        lr, ft = [], []
        for k, g, nm, c, _ in u:
            lr.append(min(((sum(tight(k, g, x)) + G * k) / vmax(300, g, nm, c, x)) for x in CH if vmax(300, g, nm, c, x) > 0))
            best = 9e9; T = 3600; rr = 1 + 300 / T
            for x in CH:
                vm = vmax(300, g, nm, c, x)
                if vm <= 0: continue
                S = sum(tight(k, g, x, rr)) + G * min(k * g, k * rr)
                V = min(vm, math.sqrt(S * T * nm) / LAM)          # minimizer of S/V + lam^2 V/(nu_min T)
                best = min(best, S / V + LAM * (V * LAM / nm + 1) / T + 300 / T)
            ft.append(best)
        print(f"K={K} Gbar={G:.0f}: long-run bound minus Jrlx(phib), chi=1e5: {fmt(lr,n=3)}; T=3600, best chi and V: {fmt(ft,n=2)}")

print("== Markov: D_tau/(tau*(B1'+B2')) with mu=0, and storage at chi=20 for D_tau alone added (E_tau omitted)")
for K in (20, 40):
    u = [unpack(r) for r in R if r["K"] == K]
    for chi in (4.0, 20.0):
        m = [2 * (1 + chi) * x[0] * x[1] / sum(tight(x[0], x[1], chi)) for x in u]
        print(f"K={K} chi={chi:.0f} multiple {fmt(m,n=2)}")
    for tau in (1, 10, 100, 300):
        z = [storage(sum(tight(x[0], x[1], 20.)) + GBAR * K + 2 * tau * 21 * x[0] * x[1], *x[:4], 20.)[1] for x in u]
        print(f"   tau={tau}: hours {fmt(z,3600)}")

print("== rectifier curves")
CUR = {"main": (0.658, -1.9, 0.148, 10 ** 1.7 * 0.619), "second": (0.784, -0.9, 0.154, 10 ** 1.5 * 0.721)}   # mW
for nm, (em, ph, s, m) in CUR.items():
    a = 10 * s / math.log(10); c = 10 ** (ph / 10)
    un = lambda p: em * p ** (1 + a) / (p ** a + c ** a)
    f = lambda p: 0.0 if p <= 0 else min(un(p), m)
    lo, hi = 1., 1000.
    for _ in range(200):
        mid = .5 * (lo + hi); lo, hi = (mid, hi) if un(mid) < m else (lo, mid)
    pc = hi
    x = np.linspace(1e-4, pc, 200001); y = np.array([un(v) for v in x]); assert (np.diff(y, 2) > -1e-12).all()
    print(nm, "a=%.4f c=%.4f mW cap m=%.3f mW at p_c=%.2f mW" % (a, c, m, pc))
    for eps in (0.05, 0.01):
        p0 = 5e-4
        geo = math.ceil(math.log(f(pc) / f(p0)) / math.log(1 + eps))
        # geometric breakpoints, measured chord error <= eps
        def err(q0, q1):
            t = np.linspace(q0, q1, 400); return max((f(q0) + (f(q1) - f(q0)) * (v - q0) / (q1 - q0)) / f(v) - 1 for v in t[1:-1])
        M = 1
        while True:
            q = np.geomspace(p0, pc, M + 1)
            if max(err(q[i], q[i + 1]) for i in range(M)) <= eps: break
            M += 1
        q0, n = p0, 0
        while q0 < pc * (1 - 1e-9):
            if err(q0, pc) <= eps: q1 = pc
            else:
                l, h = q0 * (1 + 1e-6), pc
                for _ in range(50):
                    mid = .5 * (l + h); l, h = (mid, h) if err(q0, mid) <= eps else (l, mid)
                q1 = l
            q0 = q1; n += 1
        print(f"   eps={eps}: segments on [0.5 uW, p_c]: output rule {geo}, geometric {M}, longest {n}")
    if nm == "main":
        print("   f(5.37)=%.3f f(10.74)=%.3f second gain %.3f mJ" % (f(5.37), f(10.74), f(10.74) - f(5.37)))
        for N in (9, 16): print(f"   N f(p)/f(Np), N={N}, p=0.1 mW: {N*f(.1)/f(N*.1):.3f}; limit N^-a={N**-a:.3f}")

print("== long-run term of (B1'+B2'+B_G)/Vmax at 300 s for fixed chi, and its limit chi->infinity")
for K in (20, 40):
    u = [unpack(r) for r in R if r["K"] == K]
    for G in (32.0, 0.0):
        for chi in (4.0, 20.0, 100.0):
            vm = [vmax(300, x[1], x[2], x[3], chi) for x in u]; assert min(vm) > 0
            print(f"K={K} Gbar={G:.0f} chi={chi:.0f}: {fmt([(sum(tight(x[0], x[1], chi)) + G * K) / v for x, v in zip(u, vm)], n=3)}")
    print(f"K={K} limit: {fmt([K * (x[1] - 1) * x[3] / (2 * (300 * x[2] - x[1])) for x in u], n=3)}")

print("== last two terms of the finite-horizon bound (1/T terms) at each table row: value at T=3600 s, and hours T for a value of 0.1")
print("   Theorem 1 rows: Theta(0)/(VT) is omitted (it depends on b(0) and is nonnegative), so those values are lower limits")
for K in (20, 40):
    u = [unpack(r) for r in R if r["K"] == K]
    rows = [("Thm1 default", [default_family(*x) for x in u])]
    for chi in (4.0, 20.0): rows.append((f"Thm1 mu=0 chi={chi:.0f}", [storage(x[4] * (1 + chi) + GBAR * K, *x[:4], chi) for x in u]))
    for G in (32.0, 0.0):
        for chi in (4.0, 20.0): rows.append((f"tight Gbar={G:.0f} chi={chi:.0f}", [storage(sum(tight(x[0], x[1], chi)) + G * K, *x[:4], chi) for x in u]))
    for nm, z in rows:
        X = [LAM * (V * LAM / x[2] + 1) + a for (V, a), x in zip(z, u)]
        print(f"K={K} {nm}: at 1 h {fmt(X,3600,2)}; hours for 0.1 {fmt(X,360)}")
