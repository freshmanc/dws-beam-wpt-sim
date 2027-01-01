"""全部小例子数字（几分钟）。依赖 toy.py（DWS-0、P-DWS 与正式代码同式；已用证明附录例 B 核对：0.5735 / 0.6000）。
例1 弱节点被永久饿死（静态、增益不同、过载）；例2 历史欠账（一段时间收不到电，之后供给够用）；例3 反例：远近轮换（对 P-DWS 不利）。"""
import numpy as np; from toy import *
np.set_printoptions(suppress=True)
print("== 例1：1 台发射机，4 个“近”节点（对准时每秒送 2 倍负载）+1 个“远”节点（0.9 倍负载）；初始电量 0.6C ==")
e=np.array([2,2,2,2,0.9]); K=5; E=np.diag(e)
for lam in [1.0,0.5,0.0]:
    Uo,Jo=lp_static(E,K,lam)
    print(f"λ={lam}: 长期最优 J={Jo:.4f} U={np.round(Uo,3)}")
    for T in [3600,36000,360000]:
        U0,J0,o0=run(lambda t:E,T,K,lam,"dws0",b0=[0.6]*K)
        Up,Jp,op=run(lambda t:E,T,K,lam,"pdws",b0=[0.6]*K,em=e)
        print(f"   T={T:6d}: DWS-0 J={J0:.4f} U={np.round(U0,3)} 远节点断电秒={o0[:,4].sum():.0f} | P-DWS J={Jp:.4f} U={np.round(Up,3)} 远节点断电秒={op[:,4].sum():.0f}")
    if lam==1.0:
        for V in [10,100]:
            aC=300 if V==10 else 3000
            Up,Jp,_=run(lambda t:E,360000,K,lam,"pdws",b0=[0.6]*K,em=e,V=V,aC=aC,ct=4*10/V,kappa=5/V)
            U0,J0,_=run(lambda t:E,360000,K,lam,"dws0",b0=[0.6]*K,aC=aC)
            print(f"   V={V} C/ℓ={aC}（χ=4、μ=5/V 固定族）: P-DWS J={Jp:.4f}；DWS-0 同储能 J={J0:.4f}")
print("   饿死条件核对：远节点增益 e_w 扫描（λ=1，T=36000）")
for ew in [0.5,0.9,1.0,1.1,1.5]:
    e2=np.array([2,2,2,2,ew]); E2=np.diag(e2)
    U0,J0,_=run(lambda t:E2,36000,5,1.0,"dws0",b0=[0.6]*5,Ts=18000)
    Up,Jp,_=run(lambda t:E2,36000,5,1.0,"pdws",b0=[0.6]*5,em=e2,Ts=18000)
    print(f"   e_w={ew}: 最优 Umax={lp_static(E2,5,1.0)[1]:.3f} | DWS-0 远节点U={U0[4]:.3f} Umax={U0.max():.3f} | P-DWS Umax={Up.max():.3f}")

print("\n== 例2：3 个节点，每秒对准一个送 3.3 倍负载（总需求只占 91% 时间，够用）；前 D 秒节点 0 收不到电 ==")
K=3; ev=3.3
def mk(D):
    def Ef(t):
        E=np.diag([ev]*K)
        if t<D: E=E.copy(); E[0,0]=0.0
        return E
    return Ef
for D in [300,1000,3000,10000,30000]:
    T2=6000; Ef=mk(D)
    _,J0,o0=run(Ef,D+T2,K,0.5,"dws0",b0=[0.6]*K)
    _,Jp,op=run(Ef,D+T2,K,0.5,"pdws",b0=[0.6]*K,em=np.full(K,ev))
    s=f"D={D:5d}: 之后 6000 秒里节点1+2 断电秒  DWS-0={o0[D:,1:].sum():7.0f}  P-DWS={op[D:,1:].sum():5.0f}"
    if D<=3000:
        El=[Ef(t) for t in range(D+T2)]; Uo,Jo=lp_opt(El,K,0.5,b0=[0.6]*K)
        s+=f"  LP最优={Uo[1:].sum()*(D+T2):.0f}  | 整段J: 最优 {Jo:.4f} DWS-0 {J0:.4f} P-DWS {Jp:.4f}"
    print(s,flush=True)
D=30000; Ef=mk(D)
for m in ["dws0","pdws"]:
    _,_,ot=run(Ef,D+60000,K,0.5,m,b0=[0.6]*K,em=np.full(K,ev))
    print(f"   D=30000 再跑 60000 秒，{m} 节点1+2 每 5000 秒断电秒:",np.round(ot[D:,1:].sum(axis=1).reshape(12,5000).sum(axis=1)).astype(int))

print("\n== 例3（反例，对 P-DWS 不利）：5 个节点轮流到“远处”（2→0.5），每 P 秒换一个；长期看各节点对称，最优 J=0.600 ==")
K=5
for P in [100,1000,3000,10000]:
    def Ef(t,P=P):
        e=np.full(K,2.0); e[(t//P)%K]=0.5; return np.diag(e)
    T=max(30000,P*K*6); Ts=T//2
    for lam in [0.5]:
        _,J0,_=run(Ef,T,K,lam,"dws0",b0=[0.6]*K,Ts=Ts)
        _,Jp,_=run(Ef,T,K,lam,"pdws",b0=[0.6]*K,em=np.full(K,2.0),Ts=Ts)
        print(f"   P={P:5d}: DWS-0 J={J0:.4f}  P-DWS J={Jp:.4f}",flush=True)
