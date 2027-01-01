"""交叉核对：propB_exact.py 的精确整数仿真 vs toy.py 浮点仿真（例 2，P-DWS，恢复后 6000 秒节点1+2 断电）。"""
import numpy as np
from propB_exact import step, B0, K, U
from toy import run
def mk(D):
    def Ef(t):
        E=np.diag([3.3]*K)
        if t<D: E=E.copy(); E[0,0]=0.0
        return E
    return Ef
for D in [300,1000,3000,10000,30000]:
    b=[B0]*K; bs=[B0]*K; Z=[0]*K; Y=[0]*K
    for t in range(D): b,bs,Z,Y,*_=step(b,bs,Z,Y,False)
    YD=list(Y)
    for t in range(6000): b,bs,Z,Y,*_=step(b,bs,Z,Y,True)
    ex=(Y[1]-YD[1]+Y[2]-YD[2])/U
    _,_,o=run(mk(D),D+6000,K,0.5,"pdws",b0=[0.6]*K,em=np.full(K,3.3))
    print(f"D={D}: 精确 {ex:.1f}  浮点 {o[D:,1:].sum():.1f}  | 阶段一 精确 {(YD[1]+YD[2])/U:.1f} 浮点 {o[:D,1:].sum():.1f}")
