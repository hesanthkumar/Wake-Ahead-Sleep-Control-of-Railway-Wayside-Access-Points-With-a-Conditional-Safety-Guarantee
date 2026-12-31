from exp import *
import os,time,pandas as pd,json
T0=time.time()
AH=np.arange(0,3001,25.0);AM=np.arange(0,1501,10.0)
BH=(100,125,150,175,200,250); BM=(10,20,40,60,90,130)
done=set();rows=[]
if os.path.exists('res.json'): rows=json.load(open('res.json'))
done={(r['Tw'],r['regime']) for r in rows}
tp=json.load(open('tp.json')) if os.path.exists('tp.json') else {}
def tuned(Tw,rg):
    k=f'{Tw}_{rg}'
    if k not in tp:
        c=dict(CFG,Tw=Tw);D=gen_passes(1000,rg,c,1001)
        tp[k]=dict(H=tune('Heuristic',D,c,AH,BH),M=tune('Margin',D,c,AM,BM));json.dump(tp,open('tp.json','w'))
    return tp[k]
for Tw in (1.0,8.0,16.0):
  for rg in ('slow','medium','fast','mixed'):
    if (Tw,rg) in done: continue
    if time.time()-T0>170: break
    c=dict(CFG,Tw=Tw);own=tuned(Tw,rg);med=tuned(Tw,'medium')
    pols={'Heuristic':('Heuristic',own['H']),'Heuristic-transfer':('Heuristic',med['H']),'Margin':('Margin',own['M']),'Margin-transfer':('Margin',med['M']),
          'Bound':('Shield (worst-case bound)',None),'k2':('Shield (k=2)',None),'k0':('Shield (k=0)',None),'Reactive':('Reactive',None),'Always':('Always-On',None),'Oracle':('Oracle',None)}
    acc={k:[[],[],[]] for k in pols}
    for seed in (2001,7001,7002,7003,7004):
        P_=gen_passes(2000,rg,c,seed)
        for k,(p,da) in pols.items():
            r=core.run(p,P_,c,da=tuple(da) if da else None)
            acc[k][0]+=list(r['energy']);acc[k][1]+=list(r['viol_avail_s']>0);acc[k][2]+=list(r['viol_rate_s']>0)
    eo=np.array(acc['Oracle'][0])
    for k,v in acc.items():
        e=np.array(v[0]);n=len(e);ka=int(sum(v[1]));kr=int(sum(v[2]));ex=e-eo
        rows.append(dict(Tw=Tw,regime=rg,policy=k,N=n,ka=ka,kr=kr,pa=ka/n,pr=kr/n,pa_hi=cp_ci(ka,n)[1],pr_hi=cp_ci(kr,n)[1],energy=e.mean(),
            excess=100*ex.mean()/eo.mean(),ci=100*1.96*ex.std(ddof=1)/np.sqrt(n)/eo.mean()))
    json.dump(rows,open('res.json','w'));print(Tw,rg,int(time.time()-T0),flush=True)
