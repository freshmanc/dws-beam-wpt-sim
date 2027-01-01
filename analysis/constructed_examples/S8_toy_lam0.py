# 例1 在 λ=0 下 P-DWS 随 V 的变化（固定族 χ=4、μ=5/V、C/ℓ=30V）
import numpy as np; from toy import *
e=np.array([2,2,2,2,0.9]); K=5; E=np.diag(e)
for V in [10,100,1000]:
    aC=30*V; T=max(360000,40*aC)
    Up,Jp,_=run(lambda t:E,T,K,0.0,"pdws",b0=[0.6]*K,em=e,V=V,aC=aC,ct=40/V,kappa=5/V,Ts=T//2)
    print(f"λ=0 V={V} C/ℓ={aC}: P-DWS J={Jp:.4f} U={np.round(Up,3)}（最优 0.6000）",flush=True)
