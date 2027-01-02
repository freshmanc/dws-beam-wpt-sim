"""最小复现:只需 numpy、scipy。python b3_reproduce.py"""
import json,os,numpy as np,scipy
from scipy.optimize import milp,LinearConstraint,Bounds
d=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"b3_minimal_example.json")))
f=lambda v,s:np.array([s*np.inf if a is None else a for a in v]); c,A,x=map(np.array,(d["c"],d["A"],d["xstar"])); lo,hi,lb,ub=f(d["lo"],-1),f(d["hi"],1),f(d["lb"],-1),f(d["ub"],1); g=np.array(d["integ"])
y=A@x; print("scipy",scipy.__version__,"变量",len(c),"整数",int(g.sum()),"约束",len(lo)); print("已知可行解 目标 %.6f 最大违反 %.1e 整数偏差 %.1e"%(c@x,max((lo-y).max(),(y-hi).max(),(lb-x).max(),(x-ub).max()),abs(x-np.round(x))[g>0].max()))
for o in ({},{"presolve":False}):
    r=milp(c,constraints=LinearConstraint(A,lo,hi),integrality=g,bounds=Bounds(lb,ub),options=dict(mip_rel_gap=1e-6,**o)); print(o or "默认","状态",r.status,"目标 %.6f 对偶界 %.6f"%(r.fun,r.mip_dual_bound),"← 比已知可行解差,错误" if r.fun>c@x+1e-3 else "")
