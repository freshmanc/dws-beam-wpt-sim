"""B1:缩出最小复现例。带着一个已知更好的可行解 x* 缩:删约束(x* 仍可行)、把某变量固定在 x* 的值代入(x* 仍可行、目标不变),
只要 milp(默认设置)仍报“最优”而目标比 x* 差 ≥2%,就保留。最后再试系数取整(重新求 x*)。用法 python b3_min.py bad.pkl OUT.json"""
import sys,pickle,numpy as np,json
from scipy.optimize import milp,LinearConstraint,Bounds
bad=pickle.load(open(sys.argv[1],"rb"))
def go(M,**o):
    c,A,lo,hi,g,lb,ub=M; return milp(c,constraints=LinearConstraint(A,lo,hi),integrality=g,bounds=Bounds(lb,ub),options=dict(mip_rel_gap=1e-6,**o))
def feas(M,x):
    c,A,lo,hi,g,lb,ub=M; y=A@x; return max(0,(lo-y).max(),(y-hi).max(),(lb-x).max(),(x-ub).max(),np.abs(x-np.round(x))[g>0].max(initial=0))
def wrong(M,x):
    r=go(M); return r.status==0 and r.x is not None and r.fun-M[0]@x>0.02*abs(M[0]@x) and feas(M,x)<=1e-9
def witness(M,x):   # 固定整数变量后求连续部分
    l,u=M[5].copy(),M[6].copy(); I=M[4]>0; l[I]=u[I]=np.round(x[I]); r=go(M[:5]+(l,u),presolve=False); return r.x if r.status==0 else None
res=[]
for o in bad:
    if o[3] is not True or o[2]!=0.01: continue
    m=o[7]; f=lambda a:np.array(a,float); M=(f(m["c"]),m["A"].toarray(),f(m["lo"]),f(m["hi"]),f(m["integ"]),f(m["lb"]),f(m["ub"]))
    R,st,W,room=m["slot"]; P=np.flatnonzero(W>0); pairs=np.argwhere((R[:,:,P]>0).any(axis=2)); x0=np.zeros(len(M[0]))
    l,u=M[5].copy(),M[6].copy()
    for q,(n,j) in enumerate(pairs): l[q]=u[q]=float(m["enum"][n]==j)
    r=go(M[:5]+(l,u),presolve=False); x=r.x; x[M[4]>0]=np.round(x[M[4]>0])
    x=witness(M,x); x[M[4]>0]=np.round(x[M[4]>0])
    if feas(M,x)>1e-9:
        x=np.clip(x,M[5],M[6])
    if not wrong(M,x): print(o[0],o[2],"跳过,可行误差",feas(M,x)); continue
    ch=True
    while ch:
        ch=False
        for i in range(len(M[2])-1,-1,-1):
            N=(M[0],np.delete(M[1],i,0),np.delete(M[2],i),np.delete(M[3],i))+M[4:]
            if wrong(N,x): M=N;ch=True
        for j in range(len(x)-1,-1,-1):
            d=M[1][:,j]*x[j]; dl=lambda a:np.delete(a,j); N=(dl(M[0]),np.delete(M[1],j,1),M[2]-d,M[3]-d,dl(M[4]),dl(M[5]),dl(M[6]))
            # 目标少了常数项 c_j x_j
            if len(x)>1 and wrong(N,dl(x)): M=N;x=dl(x);ch=True
    for dg in (1,2,3,4,5,6):
        rd=lambda a:np.array([float(f"%.{dg-1}e"%v) if np.isfinite(v) else v for v in np.ravel(a)]).reshape(np.shape(a))
        N=(rd(M[0]),rd(M[1]),rd(M[2]),rd(M[3]),M[4],rd(M[5]),rd(M[6])); y=witness(N,x)
        if y is not None:
            y[N[4]>0]=np.round(y[N[4]>0])
            if wrong(N,y): M=N;x=y;print("  取",dg,"位有效数后仍错");break
    r=go(M); r2=go(M,presolve=False); print(o[0],o[2],"变量",len(x),"整数",int(M[4].sum()),"行",len(M[2]),"milp",r.fun,"更好的可行解",M[0]@x,"关预处理",r2.fun,"x*可行误差",feas(M,x),flush=True)
    res.append((len(x)+len(M[2]),o[0],o[2],M,x))
k,i,e,M,x=min(res,key=lambda z:z[0])
json.dump(dict(src=[int(i),e],c=M[0].tolist(),A=M[1].tolist(),lo=[None if not np.isfinite(v) else v for v in M[2]],hi=[None if not np.isfinite(v) else v for v in M[3]],integ=M[4].tolist(),lb=[None if not np.isfinite(v) else v for v in M[5]],ub=[None if not np.isfinite(v) else v for v in M[6]],xstar=x.tolist()),open(sys.argv[2],"w"),indent=1)
