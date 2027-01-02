"""用法 VENV/python b5_solve.py b5.pkl;逐版本统计错解数。参照=把 x 固定为穷举最优后同一模型的目标值(关预处理、可行性容差 1e-9);报“最优”却比它差,或对偶界劣于它(相对>1e-4)记错。间隙 1e-6。"""
import sys,pickle,collections,time
L=pickle.load(open(sys.argv[1],"rb"))
try: import pyscipopt as ps
except ImportError: ps=None
if ps is None:
    import highspy; exec(open(sys.argv[0].replace("b5_solve","b2_settings")).read().split("def xfix")[0].split("def run")[1].join(["def run",""]) if 0 else "def run"+open(sys.argv[0].replace("b5_solve","b2_settings")).read().split("def run")[1].split("def xfix")[0],dict(globals(),np=__import__("numpy"),csc_matrix=__import__("scipy.sparse",fromlist=["x"]).csc_matrix),ns:={}); run=ns["run"]; ver=highspy.Highs().version()
    S={"默认":{},"关预处理":{"presolve":"off"}}
else:
    import numpy as np; ver="SCIP%s"%ps.Model().version(); S={"默认":{}}
    def run(m,o,fix=None):
        M=ps.Model();M.hideOutput();M.setParam("limits/gap",1e-6);A=m["A"].tocsr();lb=m["lb"].copy();ub=m["ub"].copy()
        if fix is not None: lb[:len(fix)]=ub[:len(fix)]=fix
        x=[M.addVar(lb=float(a),ub=(float(b) if np.isfinite(b) else None),vtype="I" if g else "C",obj=float(c)) for a,b,g,c in zip(lb,ub,m["integ"],m["c"])]
        for i in range(A.shape[0]):
            s,e=A.indptr[i],A.indptr[i+1];ex=ps.quicksum(float(v)*x[j] for j,v in zip(A.indices[s:e],A.data[s:e]))
            if np.isfinite(m["lo"][i]): M.addCons(ex>=float(m["lo"][i]))
            if np.isfinite(m["hi"][i]): M.addCons(ex<=float(m["hi"][i]))
        M.optimize(); return M.getObjVal(),M.getDualbound(),M.getStatus()
bad=collections.defaultdict(list);n=collections.Counter();t=time.time()
for m in L:
    ref=run(m,{"presolve":"off","mip_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9},fix=m["fix"])
    if ref[2] not in("kOptimal","optimal"): n["参照失败"]+=1; continue
    ref=ref[0]
    for k,o in S.items():
        q=(m["w"],m["eps"],k); n[q]+=1; r=run(m,dict({"mip_rel_gap":1e-6},**o)); tol=1e-4*abs(ref)
        if r[0]>ref+tol or r[1]>ref+tol: bad[q].append((m["i"],round(r[0]/ref,3)))
print("==",ver,"参照失败",n["参照失败"],"秒",round(time.time()-t))
for q in n:
    if q!="参照失败": print("  ",*q,"n",n[q],"错",len(bad[q]),"最差",min([b[1] for b in bad[q]],default=None),[b[0] for b in bad[q]][:14])
