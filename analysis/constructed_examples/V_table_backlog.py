"""V 表补充：例 1 在 λ=0 下 DWS-0 在与 P-DWS 相同储能 C/ℓ=30V、相同评估窗（后一半）下的 J（DWS-0 本身没有 V 参数）。"""
import numpy as np; from toy import *
e=np.array([2,2,2,2,0.9]); K=5; E=np.diag(e)
for V in [10,100,1000]:
    aC=30*V; T=max(360000,40*aC)
    U0,J0,_=run(lambda t:E,T,K,0.0,"dws0",b0=[0.6]*K,aC=aC,Ts=T//2)
    print(f"λ=0 V={V} C/ℓ={aC}: DWS-0 J={J0:.4f} U={np.round(U0,3)}（最优 0.6000）",flush=True)
