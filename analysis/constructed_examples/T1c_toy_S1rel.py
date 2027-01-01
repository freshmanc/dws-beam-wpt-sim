import numpy as np
lam=0.5; K=2; L=np.ones(2); w=np.ones(2)
def J(U): return (1-lam)*U.mean()+lam*U.max()
def run(E,V,c,kappa,H,CL,T,G,g0,clip=True):
    C=CL*L; em=E.max(axis=0); A=V*(1-lam)/K; M=(A+V*lam)/w+1; thmax=C+L-em-L*M/c
    assert (thmax>=0).all()
    b=0*C; bs=b.copy(); Z=np.zeros(2); Y=np.zeros(2); sh=np.zeros(2); n=0
    for t in range(T):
        th=thmax-kappa*L*np.minimum(H,Y.max()-Y)
        if clip: th=np.maximum(0,th)
        W=Z+A/w-c*np.maximum(bs-th,0)/L+G*np.minimum(1,np.maximum(th-bs,0)/(g0*L))
        room=C-bs+L
        vals=[(np.maximum(W,0)*np.minimum(E[j],room)).sum() for j in range(2)]
        j=int(np.argmax(vals)); e=E[j] if vals[j]>0 else np.zeros(2)
        s=np.where(W>0,np.minimum(e,C+L-bs),0.0); bs=np.clip(bs+s-L,0,C)
        z=1.0 if (w*Z).sum()>V*lam else 0.0
        Z=np.maximum(Z+1-s/L-z,0)
        nb=b+e-L; u=np.maximum(0,-nb)/L; Y+=u; b=np.clip(nb,0,C)
        if t>=T//2: sh+=u; n+=1
    U=sh/n; return U,J(U)
for name,E,jr in [("反例A",np.array([[1.0,0.0],[0.0,0.9]]),0.5263),("反例B",np.array([[2.0,0.0],[0.0,0.5]]),0.5625)]:
    print(name,"J_relax=",jr)
    for V in [10,100,1000]:
        for c in [0.5,4]:
            for g0lab,g0 in [("g0=30V",30*V),("g0=300",300)]:
                U,j=run(E,V,c,5/V,3600,30*V,300000,32,g0)
                print(f"  V={V:5d} c={c} {g0lab:7s} U={np.round(U,4)} J={j:.4f}")
