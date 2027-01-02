"""B1:把 300 个非线性小实例 ×(1%、0.1%)× 三种写法的整数规划矩阵全部存下,供不同求解器版本公平比较。用法 python b5_dump.py ES_DIR OUT.pkl
写法 原:slot_solver.solve_milp;让开:首个分段点取当秒最小正输入的 0.999 倍(段边界不再与某一台的功率恰好相等);等式:Σq=p(补充材料 ext:eq:mip 的写法)。"""
import sys,pickle,io,contextlib
sys.argv,av=["x",sys.argv[1],"/dev/null"],sys.argv
src=open(av[0].replace("b5_dump","b1_repro")).read().split("cap=[]; real")[0]; exec(src)
import types
class Stop(Exception): pass
box={}
def spy(c,constraints,integrality,bounds,options):
    box.update(c=np.array(c,float),A=constraints.A,lo=np.array(constraints.lb,float),hi=np.array(constraints.ub,float),integ=np.array(integrality),lb=np.array(bounds.lb,float),ub=np.array(bounds.ub,float)); raise Stop
SS.milp=spy; bp=SS.breakpoints; out=[]
def get(s,eps):
    try: SS.solve_milp(s,eps=eps)
    except Stop: return dict(box)
for i,kind,s in insts():
    if kind=="lin": continue
    re,ve,_=solve_enum(s)
    if ve<=0: continue
    P=np.flatnonzero(s.Wp>0); pairs=np.argwhere((s.R[:,:,P]>0).any(axis=2)); fix=np.array([float(re[n]==j) for n,j in pairs])
    for eps in (1e-2,1e-3):
        M=get(s,eps); out.append(dict(M,i=i,eps=eps,w="原",fix=fix))
        SS.breakpoints=lambda f,r,lo,hi,e: bp(f,r,lo*.999,hi,e); N=get(s,eps); SS.breakpoints=bp; out.append(dict(N,i=i,eps=eps,w="让开",fix=fix))
        A=M["A"]; lo=M["lo"].copy(); nx=len(fix)
        for r in range(A.shape[0]):
            j=A.indices[A.indptr[r]:A.indptr[r+1]]; v=A.data[A.indptr[r]:A.indptr[r+1]]
            if M["hi"][r]==0 and (j<nx).any() and (v[j<nx]<0).all(): lo[r]=0
        out.append(dict(M,lo=lo,i=i,eps=eps,w="等式",fix=fix))
pickle.dump(out,open(av[2],"wb")); print(len(out))
