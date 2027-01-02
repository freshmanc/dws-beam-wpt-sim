"""B1:错例矩阵在不同 HiGHS 版本/设置下的结果。用法: VENV/python b2_settings.py bad.pkl
参照值:把 x 固定为穷举最优后求同一模型(合法可行解的目标值),任何“最优”低于它即错。"""
import sys,pickle,numpy as np,highspy
from scipy.sparse import csc_matrix
bad=pickle.load(open(sys.argv[1],"rb"))
def run(m,opts,fix=None,scale=None,mst=None):
    h=highspy.Highs(); h.setOptionValue("output_flag",False); h.setOptionValue("threads",1)
    for k,v in opts.items():
        s=h.setOptionValue(k,v)
        if str(s).endswith("kError"): return None
    A=csc_matrix(m["A"]); lp=highspy.HighsLp(); n=A.shape[1]; lb=np.array(m["lb"],float); ub=np.array(m["ub"],float)
    if fix is not None: lb=lb.copy();ub=ub.copy();lb[:len(fix)]=fix;ub[:len(fix)]=fix
    lp.num_col_=n; lp.num_row_=A.shape[0]; lp.col_cost_=np.array(m["c"],float); lp.col_lower_=lb; lp.col_upper_=ub
    lp.row_lower_=np.array(m["lo"],float); lp.row_upper_=np.array(m["hi"],float)
    lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data
    lp.integrality_=[highspy.HighsVarType.kInteger if z else highspy.HighsVarType.kContinuous for z in m["integ"]]
    h.passModel(lp); h.run(); i=h.getInfo(); return i.objective_function_value,i.mip_dual_bound,str(h.getModelStatus()).split(".")[-1]
def xfix(m):
    R,st,W,room=m["slot"]; P=np.flatnonzero(W>0); pairs=np.argwhere((R[:,:,P]>0).any(axis=2)); f=np.zeros(len(pairs))
    for q,(n,j) in enumerate(pairs):
        if m["enum"][n]==j: f[q]=1
    return f
B={"默认":{},"关预处理":{"presolve":"off"}}
S=dict(B)
for k,o in {"关启发式":{"mip_heuristic_effort":0.0},"可行性1e-9":{"mip_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9},
  "间隙0":{"mip_rel_gap":0.0,"mip_abs_gap":0.0},"关对称":{"mip_detect_symmetry":False},"关重启":{"mip_allow_restart":False},
  "关预处理+关启发式":{"presolve":"off","mip_heuristic_effort":0.0},"关预处理+关重启":{"presolve":"off","mip_allow_restart":False},"关预处理+容差1e-9":{"presolve":"off","mip_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9}}.items(): S[k]=o
ms=[dict(o[7],i=o[0],eps=o[2],ps=o[3]) for o in bad]
u={(m["i"],m["eps"]):m for m in ms}
print("HiGHS",highspy.Highs().version(),"不同错例模型",len(u))
for m in u.values(): m["ref"]=run(m,{"presolve":"off"},fix=xfix(m))[0]
for nm,o in S.items():
    o=dict({"mip_rel_gap":1e-7},**o); w=[]
    for k,m in u.items():
        r=run(m,o)
        if r is None: w.append("选项无"); break
        if r[0]>m["ref"]+1e-5*abs(m["ref"]) or r[1]>m["ref"]+1e-5*abs(m["ref"]): w.append((k[0],k[1],round(r[0]/m["ref"],3),r[2]))
    print("  %-14s 错 %d"%(nm,len(w)),w)
