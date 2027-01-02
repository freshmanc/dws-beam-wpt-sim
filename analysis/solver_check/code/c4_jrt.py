"""B2a 附:sec:numeric 的样本路径基准 J_T^rlx(1)(线性规划),用 per_slot_bounds.py 里 relax_T 的源码,分别以 highs(原)/highs-ds/highs-ipm、关预处理求。用法 python c4_jrt.py ES_DIR per_slot_bounds.py"""
import os,sys,ast,time; os.environ.setdefault("OMP_NUM_THREADS","1")
ES,SRC=sys.argv[1:3]; sys.path.insert(0,ES+"/../../code/sim_v2")
import numpy as np,_paths,sim,scipy.optimize as so
from scipy.sparse import lil_matrix,coo_matrix
from sim import DT
from config import make_cfg
from instance import prepare
cap={}
def linprog(c,A_ub,b_ub,bounds,method): 
    cap.update(c=c,A=A_ub,b=b_ub,bd=bounds); return so.linprog(c,A_ub=A_ub,b_ub=b_ub,bounds=bounds,method=method)
t=ast.parse(open(SRC).read()); exec(compile(ast.Module([n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=="relax_T"],[]),SRC,"exec"))
for s,r in ((91000,.9),(91001,1.),(91002,1.1),(91003,1.2)):
    inst,dec,ctx,*_=prepare(9,20,1,s,r,make_cfg()); v,nv=relax_T(inst,dec,ctx.T_score,ctx.lam,1.0); out=[v]
    for m,o in (("highs-ipm",{}),("highs-ds",{"presolve":False}),("highs-ipm",{"presolve":False})):
        q=so.linprog(cap["c"],A_ub=cap["A"],b_ub=cap["b"],bounds=cap["bd"],method=m,options=dict(time_limit=900,**o)); out.append(q.fun if q.status==0 else f"状态{q.status}")
        if q.status==0: # 对偶严格下界:y≤0;x 的上界:指派≤1,U≤1,m≤1
            y=np.minimum(q.ineqlin.marginals,0); z=cap["c"]-cap["A"].T@y; safe=float(y@cap["b"]+np.minimum(z,0).sum())
            out[-1]=(out[-1],"严格下界差 %.1e"%(q.fun-safe))
    print(s,r,nv,out,flush=True)
