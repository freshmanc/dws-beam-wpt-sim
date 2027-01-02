"""B2c:只读已存输出,检查 R25(整数规划/线性规划/各方法 J)与 C1(线性规划下界、各储能档方法 J)的内在一致性。用法 python c1_stored.py 仓库根目录"""
import json,sys,glob,collections,numpy as np
R=sys.argv[1]; rd=lambda p:[json.loads(l) for l in open(p)]
E={(d["seed"],d["rho_net"]):d for d in rd(R+"/results/main/R25.jsonl")}; M={(d["seed"],d["rho_net"]):d for d in rd(R+"/results/small_instances_rerun/R25_methods.jsonl")}
print("R25",len(E),len(M)); bad=collections.Counter(); g1=[];g2=[];P=[];P2=[];PB=[];D=[]
for k in sorted(E,key=lambda z:(z[1],z[0])):
    a=E[k]["res"]; mi,lp=a["exact:milp"],a["exact:lp"]; J=M[k]["J"]; UB,LBm,LP=mi["J_settle"],mi["bound"],lp["obj"]
    bad["LP>整数规划可行值"]+=LP>UB+1e-9; bad["对偶界<LP(比松弛还松)"]+=LBm<LP-1e-9; bad["对偶界>可行值"]+=LBm>UB+1e-9; bad["某方法J<可行值"]+=min(J.values())<UB-1e-12; bad["某方法J<下界"]+=min(J.values())<max(LBm,LP)-1e-9
    bad["重结算差>1e-6"]+=mi["settle_diff"]>1e-6; bad["LP状态非0"]+=lp["status"]!=0
    rg=(UB-LBm)/UB if UB>0 else 0; bad["报告间隙与自算不符"]+=abs(rg-(mi["mip_gap"] or 0))>1e-6
    if UB>0: g1.append(100*(UB-max(LBm,LP))/UB); g2.append(100*(UB-LP)/UB)
    P.append(J["pdws"]-max(LBm,LP)); P2.append(J["pdws"]-LP); PB.append(J["pdws"]-UB); D.append(min(J[m] for m in J)-UB)
    print(k,"UB %.6f 对偶界 %.6f LP %.6f 状态 %d 间隙 %.3f%% 只用LP的间隙 %.3f%% 最小方法J %.6f"%(UB,LBm,LP,mi["status"],rg*100,100*(UB-LP)/UB if UB>0 else 0,min(J.values())))
print(dict(bad)); q=lambda x:"min %.4f med %.4f max %.4f"%(min(x),np.median(x),max(x))
print("间隙%% (论文口径)",q(g1),"| 只用 LP 作下界",q(g2)); print("P-DWS J−LB",q(P),"| J−LP",q(P2),"| J−UB",q(PB)); print("任一方法 J−UB 最小",min(D))
for m in M[next(iter(M))]["J"]: print(m,"J-LP≤0.01 个数",sum(M[k]["J"][m]-E[k]["res"]["exact:lp"]["obj"]<=.01 for k in E),"J-UB≤0.01",sum(M[k]["J"][m]-E[k]["res"]["exact:milp"]["J_settle"]<=.01 for k in E))
L=rd(R+"/results/main/C1_LP.jsonl"); lp={};inf={}
for d in L:
    c=d["cfg"]["autonomy_s"]; lp[c,d["seed"]]=d["res"]["exact:lp"]; 
    if "exact:lp_capinf" in d["res"]: inf[d["seed"]]=d["res"]["exact:lp_capinf"]["obj"]
    bad["C1状态"]+=any(v["status"]!=0 for v in d["res"].values()) or bool(d["err"])
print("C1 LP",len(lp),"capinf",len(inf),"非正常状态",bad["C1状态"])
n=0;v=0;mn=9;xx=collections.defaultdict(list)
for c in (150,300,600,1200,2400):
    for d in rd(f"{R}/results/main/C1_c{c}.jsonl"):
        cc=d["cfg"]["autonomy_s"]; key=(cc,d["seed"])
        if d["N"]!=9 or d["rho_net"]!=1.2 or d["cfg"]["rect"] is not None or key not in lp: continue
        for m,j in d["J"].items(): n+=1; z=j-lp[key]["obj"]; v+=z<-1e-9; mn=min(mn,z); xx[cc,m].append(z)
print("C1 方法J 对下界 比较",n,"违例",v,"最小差 %.5f"%mn)
for s in sorted(inf): print(s,"c150..2400",[round(lp[c,s]["obj"],5) for c in (150.,300.,600.,1200.,2400.)],"去储能上限",round(inf[s],5))
print("去上限>有上限 个数",sum(inf[s]>lp[300.,s]["obj"]+1e-9 for s in inf))
print({k:round(float(np.mean(z)),4) for k,z in xx.items() if "pdws" in k[1]})
