"""A1/A2:自写穷举核分支定界。用法 python a1_check.py ES_DIR ENUM.so small|real|full [seed rho]
small:新种子(rng 92027)随机小实例 2000 个,N=2..5,K=3..8,含截断、封顶、窄储能、不可达、两条整流曲线和线性;
real :开发种子 91000–91003,每隔 37 秒(偏移 11)一个时隙,随机取 5 台、20 节点;两条曲线;同时核 F_t 与 world.Truth 能量;
full :完整 N=9,K=20,每 500 秒(偏移 233)一个时隙。"""
import os,sys,ctypes
os.environ.setdefault("OMP_NUM_THREADS","1")
ES,SO,MODE=sys.argv[1:4]; sys.path.insert(0,ES+"/code")
import numpy as np, slot_solver as SS
from slot_solver import Slot,solve_bnb,make_slot
from config import RECT_CURVES,make_cfg
import policies as P, sim
from instance import prepare
from world import Run,rect_energy
L=ctypes.CDLL(SO); L.enum_.restype=ctypes.c_longlong; D=ctypes.c_double; pt=lambda x,t:x.ctypes.data_as(ctypes.POINTER(t))
def enum(R,prev,W,room,r,rho=1/12,dt=1.0):
    R=np.ascontiguousarray(R,float);W=np.ascontiguousarray(W,float);room=np.ascontiguousarray(room,float);pv=np.ascontiguousarray(prev,np.int32);b=D();row=np.zeros(R.shape[0],np.int32)
    q=(1,.5,0,0,0) if r is None else (0,r["eta_max"],r["p_half_dbm"],r["s"],r["m_w"])
    n=L.enum_(*R.shape,pt(R,D),pt(W,D),pt(room,D),pt(pv,ctypes.c_int),q[0],*[D(x) for x in q[1:]],D(rho),D(dt),ctypes.byref(b),pt(row,ctypes.c_int)); return b.value,row,n
def myF(R,prev,row,W,room,r,rho=1/12):   # 由定义直接写
    all_=np.zeros(R.shape[2]);st=np.zeros(R.shape[2])
    for n,j in enumerate(row):
        if j>=0:
            all_+=R[n,j]
            if prev[n]==j or prev[n]==-2: st+=R[n,j]
    def f(p):
        if r is None: return .5*p
        o=np.zeros_like(p);m=p>0;o[m]=np.minimum(p[m]*r["eta_max"]/(1+np.exp(-r["s"]*(10*np.log10(p[m]/1e-3)-r["p_half_dbm"]))),r["m_w"]);return o
    return float((np.maximum(W,0)*np.minimum(rho*f(st)+(1-rho)*f(all_),room)).sum())
worst=0;cnt=0;comb=0;wF=0
def test(R,prev,W,room,r,tag):
    global worst,cnt,comb,wF
    stay=(prev[:,None]==np.arange(R.shape[1])[None,:])|(prev[:,None]==-2)
    s=Slot(R,stay,np.maximum(W,0),room,1/12,1.0,r); v,row,n=enum(R,prev,W,room,r); rb,vb,_,ok=solve_bnb(s); assert ok
    fb=myF(R,prev,rb,W,room,r); d=abs(fb-v)/v if v>0 else abs(fb-v); wF=max(wF,abs(s.F(rb)-fb)/max(fb,1e-300)); worst=max(worst,d);cnt+=1;comb+=n
    if d>1e-10: print("不一致",tag,v,fb,row,rb)
if MODE=="small":
    rng=np.random.default_rng(92027)
    for i in range(2000):
        N=int(rng.integers(2,6));K=int(rng.integers(3,9 if N<5 else 7)); r=[None,RECT_CURVES["xiaoA"],RECT_CURVES["yuB"],RECT_CURVES["xiaoA"]][i%4]
        R=10**rng.uniform(-6,-1.3,(N,K,K)); R[rng.random((N,K,K))<.4]=0; R[:,range(K),range(K)]=10**rng.uniform(-3,-1.3,(N,K)); R[rng.random((N,K))<.2]=0
        prev=rng.integers(-2,K,N); W=rng.normal(10,20,K); room=10**rng.uniform(-3,0,K)
        test(R,prev,W,room,r,i)
else:
    orig=P._greedy_slot; rng=np.random.default_rng(777); eE=[0.,0]; 
    cases=[(91000,.9),(91001,1.0),(91002,1.1),(91003,1.2)] if MODE=="real" else [(int(sys.argv[4]),float(sys.argv[5]))]
    for seed,rho in cases:
        assert seed in range(91000,91004)
        for cv in (("xiaoA","yuB") if MODE=="real" else ("xiaoA",)):
            inst,dec,ctx,*_=prepare(9,20,1,seed,rho,make_cfg(rect=cv)); run=Run(inst,dec,ctx)
            def w(i,t,prev,Wp,room,dt,rs,sa=True):
                row=orig(i,t,prev,Wp,room,dt,rs,sa)
                R=sim.spill_at(i,t)/sim.ETA
                assert np.array_equal((R>0).any(axis=2),i.P[:,:,t]>0) or not ((R>0).any(axis=2)&~(i.P[:,:,t]>0)).any()
                if MODE=="real" and t%37==11 and (Wp>0).any():
                    ix=np.sort(rng.choice(9,5,replace=False)); test(R[ix],prev[ix],Wp,room,ctx.rect,(seed,cv,t))
                    # 结算侧能量 vs Slot.eps_k(随机指派 + 贪心)
                    s=make_slot(i,t,prev,Wp,room,dt,rs,ctx.rect)
                    for rw in (row,rng.integers(-1,20,9)):
                        ew=run.energy(t,rw,prev); es=s.eps_k(rw); eE[0]=max(eE[0],float(np.max(np.abs(ew-es)/np.maximum(ew,1e-9))));eE[1]+=1
                if MODE=="full" and t%500==233 and (Wp>0).any(): test(R,prev,Wp,room,ctx.rect,(seed,t)); print(seed,t,cnt,comb,"%.1e"%worst,flush=True)
                return row
            P._greedy_slot=w
            try: P.pdws(dec,run,**P.PDWS_SPECS["pdws"])
            finally: P._greedy_slot=orig
    if MODE=="real": print("结算能量 run.energy 对 Slot.eps_k 最大相对差 %.1e (%d 次)"%tuple(eE))
print(MODE,sys.argv[4:],"实例",cnt,"组合",comb,"分支定界对穷举最大相对差 %.2e;Slot.F 对直接定义 %.1e"%(worst,wF))
