import numpy as np, sys
# 1 发射机, K=2, L=1, 确定性: 对准1 -> e=(1.0,0), 对准2 -> e=(0,0.9); rho_sw=0
E = np.array([[2.0,0.0],[0.0,0.5]])
lam=0.5; K=2; L=np.ones(2); w=np.ones(2)
def J(U): return (1-lam)*U.mean()+lam*U.max()
def run(kind, V, c, kappa, H, CL, T, th_mode="rel", th0=0.0, b0=0.0):
    C=CL*L; em=E.max(axis=0)
    A=V*(1-lam)/K; M=(A+V*lam)/w+1; thmax=C+L-em-L*M/c
    b=np.full(2,b0)*C; bs=b.copy(); Z=np.zeros(2); Y=np.zeros(2); sh=np.zeros(2); n=0
    for t in range(T):
        if kind=="dws":
            W=(C-b)/L+Y
        else:
            if th_mode=="rel": th=thmax-kappa*L*np.minimum(H,Y.max()-Y)
            elif th_mode=="mono": th=np.minimum(thmax, th0+kappa*L*Y)
            else: th=thmax.copy()
            bw = bs if kind=="S1" or kind=="S2" else b
            if kind in ("S1",): W=Z+A/w-c*np.maximum(bw-th,0)/L
            else: W=Z+A/w+c*(th-bw)/L
        room=C-(bs if kind in("S1","S2") else b)+L
        vals=[(np.maximum(W,0)*np.minimum(E[j],room)).sum() for j in range(2)]
        j=int(np.argmax(vals)); e=E[j] if vals[j]>0 else np.zeros(2)
        if kind in ("S1","S2"):
            s=np.where(W>0,np.minimum(e,C+L-bs),0.0); bs=np.clip(bs+s-L,0,C)
        else:
            s=np.minimum(e,C-b+L)
        if kind!="dws":
            z=1.0 if (w*Z).sum()>V*lam else 0.0
            Z=np.maximum(Z+1-s/L-z,0)
        nb=b+e-L; u=np.maximum(0,-nb)/L; Y+=u; b=np.clip(nb,0,C)
        if t>=T//2: sh+=u; n+=1
    U=sh/n; return U, J(U)
# relaxed: p to node1: U=(1-p, 1-0.9(1-p)), grid
ps=np.linspace(0,1,100001); best=min(J(np.array([max(0,1-2*p),max(0,1-0.5*(1-p))])) for p in ps)
print("J_relax(1) =",round(best,4))
for (V,CL,kap,H,T) in [(10,300,0.5,3600,400000),(100,3000,0.05,3600,400000),(1000,30000,0.005,3600,400000)]:
    print(f"--- V={V} C/L={CL} kappa={kap} H={H}")
    for name,kw in [("rec(两侧物理相对θ)",dict(kind="rec",th_mode="rel")),
                    ("两侧物理θ=θmax",dict(kind="rec",th_mode="const")),
                    ("S1(单侧影子θ0=0单调)",dict(kind="S1",th_mode="mono")),
                    ("S1(单侧影子θ=θmax)",dict(kind="S1",th_mode="const")),
                    ("S2(两侧影子θ=θmax)",dict(kind="S2",th_mode="const")),
                    ("DWS",dict(kind="dws"))]:
        U,j=run(V=V,c=4,kappa=kap,H=H,CL=CL,T=T,**kw)
        print(f"{name:24s} U={np.round(U,4)} J={j:.4f}")
