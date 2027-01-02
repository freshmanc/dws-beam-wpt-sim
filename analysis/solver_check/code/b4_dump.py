"""沿冻结 pdws 的原贪心轨迹,把每个决策时隙的 (R, prev, W⁺, 余量, 贪心指派) 存下;并核对排程与冻结输出逐位相同。
用法 python b4_dump.py ES_DIR SEED RHO VAR(lin|xiaoA) OUTDIR FROZEN_SCHED.npy"""
import os,sys
os.environ.setdefault("OMP_NUM_THREADS","1")
ES,seed,rho,var,OUT,REF=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5],sys.argv[6]
assert 91000<=seed<=91003; sys.path.insert(0,ES+"/../../code/sim_v2")
import numpy as np,_paths,sim,policies as P
from config import make_cfg
from instance import prepare
from world import Run,settle
inst,dec,ctx,*_=prepare(9,20,1,seed,rho,make_cfg() if var=="lin" else make_cfg(rect=var))
orig=P._greedy_slot; Q=[]
def w(i,t,prev,Wp,room,dt,rs,sa=True):
    r=orig(i,t,prev,Wp,room,dt,rs,sa); Q.append((t,sim.spill_at(i,t)/sim.ETA,prev.copy(),Wp.copy(),room.copy(),r.copy())); return r
P._greedy_slot=w; d={}; s=P.pdws(dec,Run(inst,dec,ctx),diag=d,**P.PDWS_SPECS["pdws"]); P._greedy_slot=orig
s2=P.pdws(dec,Run(inst,dec,ctx),**P.PDWS_SPECS["pdws"]); ref=np.load(REF)
step=sim.LOOP_LEN/int(np.ceil(sim.LOOP_LEN/P.GEO_RES)); xy=sim.arc_to_xy(np.arange(int(np.ceil(sim.LOOP_LEN/P.GEO_RES)))*step); dz=sim.H_TX-sim.H_RX
dd=np.sqrt(np.linalg.norm(xy[None]-inst.tx[:,None],axis=-1)**2+dz**2); p=sim.P_TX*sim.G_TX*sim.G_RX*(sim.LAM/(4*np.pi*dd))**2*((dz/dd)**sim.Q_SCAN)*sim.ETA
rf=(float(p.sum(axis=0).max())+P.friis_lipschitz(inst.N)*step/2)/sim.ETA
o=settle(inst,dec,s,ctx)
print(seed,var,"n",len(Q),"包装=未包装",np.array_equal(s,s2),"=已存冻结排程",np.array_equal(s,ref),"J",o["J"],o["U_mean"],o["U_max"],"viol",d["viol"],"W+>0 且余量<ē 之外另核",flush=True)
np.savez(f"{OUT}/slots_{var}_{seed}.npz",t=np.array([q[0] for q in Q]),R=np.array([q[1] for q in Q]),prev=np.array([q[2] for q in Q]),W=np.array([q[3] for q in Q]),room=np.array([q[4] for q in Q]),row=np.array([q[5] for q in Q]),em=P.emax_geo(inst,ctx),rf_max=rf)
