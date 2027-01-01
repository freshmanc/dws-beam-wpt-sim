import os, re, json, sys
FG=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
LO,HI=int(sys.argv[1]),int(sys.argv[2])
hits={'jsonl_seed':[], 'json_seed':[], 'json_range':[], 'text':[]}
nfiles={'jsonl':0,'json':0,'text':0}
rx=re.compile(r'(?<![0-9.])(8[0-9]{4})(?![0-9])')
def inr(s): return LO<=s<HI
def walk_json(o, path, f):
    if isinstance(o, dict):
        for k,v in o.items():
            if k in ('seed',) and isinstance(v,int) and inr(v): hits['json_seed'].append((f,path+'/'+k,v))
            if k in ('seeds',) and isinstance(v,list) and len(v)==2 and all(isinstance(x,int) for x in v):
                a,b=v
                if a<HI and b>LO: hits['json_range'].append((f,path+'/'+k,v))
            if k=='seeds' and isinstance(v,list) and len(v)!=2:
                for x in v:
                    if isinstance(x,int) and inr(x): hits['json_seed'].append((f,path+'/seeds',x))
            walk_json(v, path+'/'+k, f)
    elif isinstance(o, list):
        for i,v in enumerate(o[:100000]): walk_json(v, path, f)
for root, dirs, files in os.walk(FG):
    for fn in files:
        p=os.path.join(root,fn)
        try: sz=os.path.getsize(p)
        except OSError: continue
        ext=fn.rsplit('.',1)[-1] if '.' in fn else ''
        if ext=='jsonl':
            nfiles['jsonl']+=1
            with open(p,errors='replace') as fh:
                for i,l in enumerate(fh):
                    try: d=json.loads(l)
                    except Exception:
                        for m in rx.findall(l):
                            if inr(int(m)): hits['text'].append((p,i,m)); break
                        continue
                    if isinstance(d,dict):
                        s=d.get('seed')
                        if isinstance(s,int) and inr(s): hits['jsonl_seed'].append((p,i,s))
                        # any other numeric seed fields
                        for k in ('seeds','seed_lo','seed0'):
                            if k in d: walk_json({k:d[k]},'',p)
        elif ext=='json':
            nfiles['json']+=1
            try: walk_json(json.load(open(p)),'',p)
            except Exception: pass
            if sz<50e6:
                txt=open(p,errors='replace').read()
                for m in set(rx.findall(txt)):
                    if inr(int(m)): hits['text'].append((p,'json-text',m))
        elif ext in ('log','txt','md','py','sh','out','tsv','csv','yaml','yml',''):
            if sz>200e6: continue
            nfiles['text']+=1
            try: txt=open(p,errors='replace').read()
            except Exception: continue
            ms=set(m for m in rx.findall(txt) if inr(int(m)))
            if ms: hits['text'].append((p,'text',sorted(ms)[:10]))
print('files',nfiles)
for k,v in hits.items():
    print(k,len(v))
    for x in v[:30]: print('  ',x)
