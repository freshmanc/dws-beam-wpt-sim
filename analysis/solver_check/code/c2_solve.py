"""用法 VENV/python c2_solve.py MODE(lp|mip) TL FILES... 用 highspy(任意版本)或 pyscipopt(装了就用)求解,逐行输出 json。
lp:内点/单纯形 × 预处理开/关,并由对偶解在 numpy 里直接算严格下界(不信求解器自报)。mip:默认/关预处理,间隙 1e-4(同论文)。"""
import sys,json,pickle,time,os,numpy as np
mode,tl=sys.argv[1],float(sys.argv[2])
def hs(M,o,mip):
    import highspy; h=highspy.Highs(); h.setOptionValue("output_flag",False); h.setOptionValue("threads",1); h.setOptionValue("time_limit",tl)
    for k,v in o.items(): h.setOptionValue(k,v)
    A=M["A"].tocsc(); lp=highspy.HighsLp(); lp.num_col_=A.shape[1]; lp.num_row_=A.shape[0]; lp.col_cost_=M["c"]; lp.col_lower_=M["lb"]; lp.col_upper_=M["ub"]; lp.row_lower_=M["lo"]; lp.row_upper_=M["hi"]
    lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data
    if mip: lp.integrality_=[highspy.HighsVarType.kInteger]*M["nx"]+[highspy.HighsVarType.kContinuous]*(A.shape[1]-M["nx"])
    h.passModel(lp); t=time.time(); h.run(); i=h.getInfo(); st=str(h.getModelStatus()).split(".k")[-1]; sol=h.getSolution()
    r=dict(st=st,obj=i.objective_function_value,sec=round(time.time()-t,1))
    if mip: r["bound"]=i.mip_dual_bound
    else:
        y=np.array(sol.row_dual); y[(~np.isfinite(M["lo"]))&(y>0)]=0; y[(~np.isfinite(M["hi"]))&(y<0)]=0
        z=M["c"]-A.T@y; ub=M["ub"].copy(); K=8 if M["nx"]<20000 else 20
        # 变量有限上界:断电量 u、溢出量 v、最大断电 z 的合法大界(u≤负载=需求/T 以下用 1,v≤1 J/s 量级用 10,z≤1)
        ub=np.where(np.isfinite(ub),ub,10.0)
        r["safe"]=float(np.where(y>0,y*np.where(np.isfinite(M["lo"]),M["lo"],0),y*np.where(np.isfinite(M["hi"]),M["hi"],0)).sum()+np.where(z>0,z*M["lb"],z*ub).sum())
    return r,highspy.Highs().version()
def sc(M):
    import pyscipopt as ps; m=ps.Model(); m.hideOutput(); m.setParam("limits/time",tl); m.setParam("limits/gap",1e-4); A=M["A"].tocsr()
    x=[m.addVar(lb=float(a),ub=(float(b) if np.isfinite(b) else None),vtype="B" if j<M["nx"] else "C",obj=float(c)) for j,(a,b,c) in enumerate(zip(M["lb"],M["ub"],M["c"]))]
    for i in range(A.shape[0]):
        s,e=A.indptr[i],A.indptr[i+1]; ex=ps.quicksum(float(v)*x[j] for j,v in zip(A.indices[s:e],A.data[s:e])); l,h=M["lo"][i],M["hi"][i]
        if l==h: m.addCons(ex==float(l))
        elif np.isfinite(l): m.addCons(ex>=float(l))
        else: m.addCons(ex<=float(h))
    t=time.time(); m.optimize(); return dict(st=m.getStatus(),obj=m.getObjVal(),bound=m.getDualbound(),sec=round(time.time()-t,1)),"SCIP%s"%m.version()
for f in sys.argv[3:]:
    M=pickle.load(open(f,"rb")); n=os.path.basename(f)[:-4]
    try: import pyscipopt; S=None
    except ImportError: S=[(a+"/"+p,dict(solver=a,presolve=p)) for a in ("ipm","simplex") for p in ("on","off")] if mode=="lp" else [("默认",{}),("关预处理",{"presolve":"off"})]
    if S is None: r,v=sc(M); print(json.dumps(dict(f=n,v=v,o="默认",**r),ensure_ascii=False),flush=True); continue
    for nm,o in S:
        r,v=hs(M,dict(o,**({"mip_rel_gap":1e-4} if mode=="mip" else {})),mode=="mip"); print(json.dumps(dict(f=n,v=v,o=nm,**r),ensure_ascii=False),flush=True)
