"""汇总 c2_solve 的整数规划输出:同一实例各求解器/设置的对偶界是否都 ≤ 所有可行值的最小者,且各自最优值互差在间隙内。用法 python c3_cmp.py FILES..."""
import sys,json,collections
d=collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith("{"): r=json.loads(l); d[r["f"]].append(r)
bad=0;n=0;w=0;opt=collections.Counter();mx=0
for k,v in sorted(d.items()):
    ub=min(r["obj"] for r in v if r["obj"]<1e9); lb=max(r["bound"] for r in v)
    for r in v:
        n+=1; opt[r["v"],r["o"],r["st"]]+=1; e=(r["bound"]-ub)/max(ub,1e-9); mx=max(mx,e); bad+=e>1e-6
        if r["st"].lower()=="optimal": w+=(r["obj"]-ub)>1.01e-4*max(ub,1e-9)
    print(k,"求解次数",len(v),"可行值最小 %.6f 界最大 %.6f"%(ub,lb),"OK" if lb<=ub*(1+1e-6) else "矛盾")
print("实例",len(d),"求解",n,"界超过他解可行值",bad,"最大相对超出 %.1e"%mx,"报最优却差>1e-4",w,dict(opt))
