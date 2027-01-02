"""B1:真实时隙上,把 out/milpchk 里 48 个“上界错误”时隙(及另抽 300 个)用“让开”写法重解(scipy 默认求解器版本)。用法 python b6_real.py ES_DIR EXACT_SLOT_DIR SLOTDIR"""
import os,sys,json; os.environ.setdefault("OMP_NUM_THREADS","1")
ES,X,SD=sys.argv[1:4]; sys.path.insert(0,ES+"/code")
import numpy as np,slot_solver as SS
from config import RECT_CURVES
bp=SS.breakpoints; away=lambda f,r,lo,hi,e: bp(f,r,lo*.999,hi,e); rng=np.random.default_rng(3); A=RECT_CURVES["xiaoA"]; T=dict()
for s in range(91000,91004):
    Z=np.load(f"{SD}/slots_xiaoA_{s}.npz"); q=json.load(open(f"{X}/out/milpchk/xiaoA_{s}_chk.json"))["rec"]; R=Z["R"];P=Z["prev"];W=Z["W"];rm=Z["room"]
    b=[i for i,x in enumerate(q) if x["opt"]>0 and x["ub"]<x["opt"]*(1-1e-7)]; g=[i for i,x in enumerate(q) if x["opt"]>0 and i not in b]; g=[int(v) for v in rng.choice(g,75,replace=False)]
    for grp,ix in (("48错例",b),("抽样",g)):
        for i in ix:
            st=(P[i][:,None]==np.arange(20))|(P[i][:,None]==-2); sl=SS.Slot(R[i],st,W[i],rm[i],1/12,1.,A); o=q[i]["opt"]; rb,_,_,_=SS.solve_bnb(sl); assert abs(sl.F(rb)-o)<1e-12*o
            for nm,f,ps in (("原写法/关预处理",bp,False),("原写法/默认",bp,True),("让开/默认",away,True),("让开/关预处理",away,False)):
                SS.breakpoints=f; SS.PRESOLVE=ps; row,ub,_,_=SS.solve_milp(sl); k=(grp,nm); d=T.setdefault(k,[0,0,0,1.]); d[0]+=1; d[1]+=ub<o*(1-1e-6); v=sl.F(row)/o; d[2]+=v<.9999/1.01*(1-1e-9); d[3]=min(d[3],v)
for k,d in T.items(): print(*k,"n %d 上界错 %d 低于β %d 最差值/最优 %.4f"%tuple(d))
