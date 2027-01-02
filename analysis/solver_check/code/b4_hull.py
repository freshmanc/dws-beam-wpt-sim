"""B2a/b:在同四条轨迹上重算 sec:numeric 的数(函数取自 per_slot_bounds.py 的源码,不改),并与自写分支定界(bnb.so,已独立核对)比较。
用法 VENV/python b4_hull.py per_slot_bounds.py BNB.so SLOTS.npz BACKEND(scipy|highspy) OUT.json [STRIDE]"""
import sys,ast,json,ctypes,math,time,types,numpy as np
from scipy.sparse import lil_matrix,csc_matrix
SRC,SO,NPZ,BK,OUT=sys.argv[1:6]; STR=int(sys.argv[6]) if len(sys.argv)>6 else 1
DT=1.0; RHO=1/12; ETA=.5
if BK=="scipy":
    from scipy.optimize import milp,LinearConstraint,Bounds
    from scipy.optimize._highspy import _core; ver=_core._Highs().version()
else:
    import highspy; ver=highspy.Highs().version()
    LinearConstraint=lambda A,lo,hi:types.SimpleNamespace(A=A,lb=lo,ub=hi); Bounds=lambda a,b:types.SimpleNamespace(lb=a,ub=b)
    def milp(c,constraints,integrality,bounds,options):
        h=highspy.Highs(); h.setOptionValue("output_flag",False); h.setOptionValue("threads",1); h.setOptionValue("mip_rel_gap",options["mip_rel_gap"]); h.setOptionValue("time_limit",options["time_limit"])
        A=csc_matrix(constraints.A); lp=highspy.HighsLp(); lp.num_col_=A.shape[1]; lp.num_row_=A.shape[0]; lp.col_cost_=c; lp.col_lower_=bounds.lb; lp.col_upper_=bounds.ub
        lp.row_lower_=np.array(constraints.lb,float); lp.row_upper_=np.array(constraints.ub,float); lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data
        lp.integrality_=[highspy.HighsVarType.kInteger if z else highspy.HighsVarType.kContinuous for z in integrality]; h.passModel(lp); h.run(); i=h.getInfo()
        ok=h.getModelStatus()==highspy.HighsModelStatus.kOptimal
        return types.SimpleNamespace(status=0 if ok else 1,message=str(h.getModelStatus()),x=np.array(h.getSolution().col_value),fun=i.objective_function_value,mip_dual_bound=i.mip_dual_bound)
MILP_OPT=dict(disp=False,mip_rel_gap=1e-9,time_limit=60.0); sim=types.SimpleNamespace(RHO_SW=RHO)
t=ast.parse(open(SRC).read()); want={"F_of","lin_energy","milp_lin","hull_pieces","milp_rectA"}
exec(compile(ast.Module([n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in want],[]),SRC,"exec"))
lin="_lin_" in NPZ; r=dict(eta_max=.658,p_half_dbm=-1.9,s=.148,m_w=round(10**1.7*1e-3*.619,6))
def f(p):
    p=np.asarray(p,float)
    if lin: return ETA*p
    o=np.zeros_like(p);m=p>0;o[m]=np.minimum(p[m]*r["eta_max"]/(1+np.exp(-r["s"]*(10*np.log10(p[m]/1e-3)-r["p_half_dbm"]))),r["m_w"]);return o
a=10*r["s"]/math.log(10);c0=1e-3*10**(r["p_half_dbm"]/10);lo,hi=1e-6,10.
for _ in range(200):
    mid=.5*(lo+hi)
    if mid*r["eta_max"]/(1+(c0/mid)**a)>=r["m_w"]: hi=mid
    else: lo=mid
L=ctypes.CDLL(SO);L.solve.restype=ctypes.c_longlong;D=ctypes.c_double;pt=lambda x,ty:x.ctypes.data_as(ctypes.POINTER(ty))
def bnb(R,st,W,room):
    P=np.flatnonzero(W>0)
    if len(P)==0: return 0.,-np.ones(len(R),int)
    R=np.ascontiguousarray(R[:,:,P]);st=np.ascontiguousarray(st,np.int32);W=np.ascontiguousarray(W[P]);rm=np.ascontiguousarray(room[P]);row=-np.ones(len(R),np.int32);v=D()
    n=L.solve(R.shape[0],R.shape[1],len(P),pt(R,D),pt(st,ctypes.c_int),pt(W,D),pt(rm,D),int(lin),D(ETA),D(r["eta_max"]),D(c0),D(a),D(r["m_w"]),D(hi),D(RHO),D(1.),D(1e-12),ctypes.c_longlong(2*10**9),pt(row,ctypes.c_int),ctypes.byref(v)); assert n>=0; return v.value,row.astype(int)
def F(R,st,W,room,row):
    A=np.zeros(R.shape[2]);B=A.copy()
    for n,j in enumerate(row):
        if j>=0:
            A+=R[n,j]
            if st[n,j]: B+=R[n,j]
    return float((W*np.minimum(RHO*f(B)+(1-RHO)*f(A),room)).sum())
Z=np.load(NPZ); K=20; rec=[]; t0=time.time(); em=Z["em"]; Rall,prv,Wa,rma,rows,tt=(Z[k] for k in ("R","prev","W","room","row","t"))
if not lin: pcs,_=hull_pieces(f,float(Z["rf_max"])*1.05)
for i in range(0,len(tt),STR):
    R,prev,W,room,row=Rall[i],prv[i],Wa[i],rma[i],rows[i]; st=(prev[:,None]==np.arange(K)[None])|(prev[:,None]==-2); pos=W>0
    d=dict(t=int(tt[i]),g=F(R,st,W,room,row),opt=bnb(R,st,W,room)[0]); d["trunc"]=bool(pos.any() and (room[pos]<em[pos]).any())
    if lin:
        fr=np.where(st,1.,1-RHO); a3=R*ETA*fr[:,:,None]; v,db,_=milp_lin(a3,W,room); v2,db2,_=milp_lin(R*ETA,W,room)
        d.update(milp=v,ub=max(v,db),ns=v2,ubns=max(v2,db2),optns=bnb(R,np.ones_like(st),W,room)[0])
    else: d["ub"],_=milp_rectA(R,st,W,room,pcs)
    rec.append(d)
x=lambda k:np.array([q[k] for q in rec]); m=x("opt")>1e-12; g,o,u=x("g")[m],x("opt")[m],x("ub")[m]
print(NPZ.split("/")[-1],BK,ver,"n",len(rec),"opt>0",m.sum(),"贪心/真最优 最小%.4f 中%.4f 均%.4f | 贪心/上界 最小%.4f 1%%%.4f 5%%%.4f 中%.4f | 上界/真最优 最小%.9f 最大%.4f | 上界<真最优(1e-7) %d | 余量<ē %d"%((g/o).min(),np.median(g/o),(g/o).mean(),(g/u).min(),*np.percentile(g/u,[1,5,50]),(u/o).min(),(u/o).max(),(u<o*(1-1e-7)).sum(),x("trunc").sum()),"秒",round(time.time()-t0),flush=True)
if lin: print("   线性: |milp−贪心|/ 最大 %.1e |真最优−贪心| 最大 %.1e;无切换 milp 对真值最大差 %.1e;贪心/无切换真最优 最小 %.6f 中 %.4f"%((abs(x("milp")[m]-g)/o).max(),(abs(o-g)/o).max(),(abs(x("ns")[m]-x("optns")[m])/o).max(),(g/x("optns")[m]).min(),np.median(g/x("optns")[m])))
json.dump(rec,open(OUT,"w"))
