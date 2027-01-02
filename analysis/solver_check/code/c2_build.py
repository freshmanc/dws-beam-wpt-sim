"""B2c:开发种子上按 exact.py 同一路径生成全知整数规划/线性规划矩阵。用法 python c2_build.py ES_DIR OUTDIR
A 组:N4K8 T=600(与 R25 同格,ρ=1.6/2.0),种子 93000–93003;B 组:同一实例取前 T=10/15/20/30 秒、初始电量乘 0.02(短到能证到最优,又有断电);
C 组:N9K20 ρ=1.2(与储能扫描同格)T 取前 600 秒、b0×0.3。D 组:91000–91003 的样本路径基准另在 c4。"""
import os,sys; os.environ.setdefault("OMP_NUM_THREADS","1")
ES,OUT=sys.argv[1:3]; sys.path.insert(0,ES+"/../../code/sim_v2")
import numpy as np,dataclasses,pickle,_paths,sim,milp_core
from config import make_cfg
from instance import prepare
def mat(inst,T,lam=.5):
    tr=dataclasses.replace(inst,T=T,pos=inst.pos[:,:T],P=inst.P[:,:,:T],on=inst.on[:T],avail=inst.avail[:,:T],arc=inst.arc[:,:T],present=inst.present[:T])
    Ps=np.zeros((tr.N,tr.K,tr.K,T))
    for t in range(T): Ps[...,t]=sim.spill_at(tr,t)
    milp_core.LAMBDA_FAIR=lam
    _,M=milp_core.optimal(tr,relax=True,window=dict(demand_full=tr.load*sim.DT*T,prior=np.zeros(tr.K),term=False,P_spill=Ps,return_lp=True)); M.pop("trip"); return M
for s in range(93000,93004):
    for rho in (1.6,2.0):
        inst,dec,ctx,*_=prepare(4,8,1,s,rho,make_cfg(),600,600)
        pickle.dump(mat(inst,600),open(f"{OUT}/A_{s}_{rho}.pkl","wb"))
        i2=dataclasses.replace(inst,b0=inst.b0*.02)
        for T in (10,15,20,30): pickle.dump(mat(i2,T),open(f"{OUT}/B{T}_{s}_{rho}.pkl","wb"))
for s in (93000,93001):
    inst,dec,ctx,*_=prepare(9,20,1,s,1.2,make_cfg()); pickle.dump(mat(dataclasses.replace(inst,b0=inst.b0*.3),600),open(f"{OUT}/C_{s}_1.2.pkl","wb"))
