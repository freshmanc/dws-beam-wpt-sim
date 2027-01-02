"""B1:重建 t_small.py 的 400 个实例(同一随机流),取出 solve_milp 的矩阵,在不同设置下求解,找错误解。
用法: python b1_repro.py ES_DIR OUT.pkl"""
import os, sys, pickle
os.environ.setdefault("OMP_NUM_THREADS","1")
ES=sys.argv[1]; sys.path.insert(0, ES+"/code")
import numpy as np, slot_solver as SS
from slot_solver import *
from config import RECT_CURVES
import scipy; from scipy.optimize._highspy import _core
print("scipy", scipy.__version__, "HiGHS", _core._Highs().version(), _core._Highs().githash())
def insts():
    rng=np.random.default_rng(20270101); A=RECT_CURVES["xiaoA"]
    for i in range(400):
        N,K=3,int(rng.integers(4,6)); kind=["xiaoA","lin","xiaoA_cap","xiaoA_trunc"][i%4]; rect=None if kind=="lin" else A
        diag=rng.uniform(3e-3,2.2e-2 if kind!="xiaoA_cap" else 4e-2,(N,1,K)); pat=10**rng.uniform(-3,0,(N,K,K)); pat[pat<0.01]=0; pat[:,range(K),range(K)]=1
        R=diag*pat; R[rng.random((N,K))<0.25]=0
        prev=rng.integers(-2,K,N); stay=(prev[:,None]==np.arange(K))|(prev[:,None]==-2)
        W=np.maximum(rng.normal(20,20,K),0); room=np.full(K,1.0) if kind!="xiaoA_trunc" else rng.uniform(0,2e-2,K)
        yield i,kind,Slot(R,stay,W,room,1/12,1.0,rect)
cap=[]; real=SS.milp
def spy(c,constraints,integrality,bounds,options):
    r=real(c,constraints=constraints,integrality=integrality,bounds=bounds,options=options)
    cap.append(dict(c=c,A=constraints.A,lo=constraints.lb,hi=constraints.ub,integ=integrality,lb=bounds.lb,ub=bounds.ub,x=r.x,fun=r.fun,db=r.mip_dual_bound,status=r.status)); return r
SS.milp=spy
out=[]
for i,kind,s in insts():
    if kind=="lin": continue
    re,ve,_=solve_enum(s)
    if ve<=0: continue
    for eps,gap in ((1e-2,1e-4),(1e-3,1e-7)):
        for ps in (True,False):
            SS.PRESOLVE=ps; cap.clear(); rm,ub,st,_=solve_milp(s,eps=eps,gap=gap)
            v=s.F(rm)
            # 凡 ub<ve 或 v 低于先验 β 即错
            bad=(ub<ve*(1-1e-6)) or (v<ve*(1-gap)/(1+eps)*(1-1e-6))
            out.append((i,kind,eps,ps,bad,v/ve,ub/ve))
            if bad: out[-1]+=(dict(cap[0],slot=(s.R,s.stay,s.Wp,s.room),enum=re,ve=ve,got=rm),)
for eps in (1e-2,1e-3):
    for ps in (True,False):
        q=[o for o in out if o[2]==eps and o[3]==ps]; b=[o for o in q if o[4]]
        print("eps",eps,"presolve",ps,"n",len(q),"错",len(b),[(o[0],round(o[5],4),round(o[6],4)) for o in b])
pickle.dump([o for o in out if o[4]],open(sys.argv[2],"wb"))
