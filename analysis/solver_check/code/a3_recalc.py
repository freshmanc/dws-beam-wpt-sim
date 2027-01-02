"""A3:由原始输出重算对照表(不用 ana*.py)。用法 python a3_recalc.py EXACT_SLOT_DIR ES_DIR"""
import json,sys,numpy as np
O=sys.argv[1]+"/out/"; sys.path.insert(0,sys.argv[2]+"/../../code/sim_v2")
import _paths; from config import make_cfg; from instance import prepare; from world import settle
SE={91000:.9,91001:1.,91002:1.1,91003:1.2}; J={}
for s,rho in SE.items():
    inst,dec,ctx,*_=prepare(9,20,1,s,rho,make_cfg(rect="xiaoA"))
    for m in ("frozen","greedy","gtrue","bnb"):
        d=json.load(open(f"{O}main/xiaoA_{s}_{m}.json")); o=settle(inst,dec,np.load(f"{O}main/sched_xiaoA_{s}_{m}.npy"),ctx); U=np.array(o["U"])
        J[s,m]=.5*U.mean()+.5*U.max(); assert abs(J[s,m]-d["J"])<1e-14 and abs(U.mean()-d["U_mean"])<1e-14 and U.max()==d["U_max"]
        t=np.array([x["s"] for x in d["rec"]] or [0])*1e3
        print(s,m,"J %.5f 平均 %.5f 最大 %.5f | ms 均%.3f 中%.3f 最大%.2f"%(J[s,m],U.mean(),U.max(),t.mean(),np.median(t),t.max()))
    for v in ("xiaoA","lin"):
        a,b=(json.load(open(f"{O}main/{v}_{s}_{m}.json")) for m in ("frozen","greedy")); x,y=(np.load(f"{O}main/sched_{v}_{s}_{m}.npy") for m in ("frozen","greedy"))
        print("  回归",v,np.array_equal(x,y),a["m"]==b["m"],a["diag"]==b["diag"],a["sched_sha"]==b["sched_sha"])
    if J[s,"greedy"]>0: print("  ΔJ%% 精确/现有 %.2f 真曲线/现有 %.2f 精确/真曲线 %.2f 绝对差 %.5f"%tuple(100*(J[s,a]/J[s,b]-1) for a,b in (("bnb","greedy"),("gtrue","greedy"),("bnb","gtrue")))if 0 else "  ΔJ%% %.2f %.2f %.2f"%tuple(100*(J[s,a]/J[s,b]-1) for a,b in (("bnb","greedy"),("gtrue","greedy"),("bnb","gtrue"))),"绝对 %.5f"%(J[s,"greedy"]-J[s,"bnb"]))
al=[]
for dr,f in (("main","bnb"),("milpchk","chk")):
    A=[]
    for s in SE:
        q=[x for x in json.load(open(f"{O}{dr}/xiaoA_{s}_{f}.json"))["rec"] if x["opt"]>0]; g=np.array([x["g"]/x["opt"] for x in q]); gt=np.array([x["gt"]/x["opt"] for x in q]); A.append(g)
        print(f,s,len(q),"贪心/最优 最小%.4f 1%%%.4f 5%%%.4f 中%.4f | 真曲线最小%.4f"%(g.min(),*np.percentile(g,[1,5,50]),gt.min()))
        if f=="chk":
            o,v,u=(np.array([x[k] for x in q]) for k in ("opt","val","ub")); print("   MILP 错上界",int((u<o*(1-1e-7)).sum()),"其中错超1e-4",int((u<o*(1-1e-4)).sum()),"低于β",int((v<o*.9999/1.01*(1-1e-9)).sum()),"最差值/最优 %.4f"%(v/o).min(),"v>o",int((v>o*(1+1e-9)).sum()))
    A=np.concatenate(A); print(f,"合并 n",len(A),"最小%.4f 均%.4f =1占%.3f"%(A.min(),A.mean(),(A>1-1e-9).mean()))
