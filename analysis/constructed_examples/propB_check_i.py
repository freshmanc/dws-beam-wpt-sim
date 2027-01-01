"""命题 B(i) 数值核对：例 2 在 DWS-0（toy.py method="dws0"）下，恢复后节点 1、2 的断电总量 vs 下界 2((D-b0)/ε - C)。
同时核对：阶段一节点 1、2 无断电；断电集中在 [D, D+(D-b0)/ε+1] 内。"""
import numpy as np; from toy import run
K=3; ev=3.3; C=300.; b0=180.
def mk(D):
    def Ef(t):
        E=np.diag([ev]*K)
        if t<D: E=E.copy(); E[0,0]=0.0
        return E
    return Ef
print(f"{'D':>6} {'下界':>9} {'窗口内实际':>10} {'窗口长':>7} {'恢复后6000s':>11} {'阶段一节点1+2':>12}")
for D in [1000,2000,3000,5000,10000,30000,100000]:
    lb=2*((D-b0)/ev-C); win=int(np.floor((D-b0)/ev))+1
    T=D+max(6000,win+10)
    _,_,o=run(mk(D),T,K,0.5,"dws0",b0=[0.6]*K)
    print(f"{D:6d} {lb:9.1f} {o[D:D+win,1:].sum():10.1f} {win:7d} {o[D:D+6000,1:].sum():11.1f} {o[:D,1:].sum():12.1f}")
