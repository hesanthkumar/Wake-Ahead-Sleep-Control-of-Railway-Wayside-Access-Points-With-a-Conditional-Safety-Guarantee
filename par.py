from exp import *
import pandas as pd
rows=[]
for Tw in (8.0,16.0):
  for rg in ('medium','mixed'):
    c=dict(CFG,Tw=Tw);P_=[gen_passes(2000,rg,c,s) for s in (2001,7001,7002)]
    o=np.mean([core.run('Oracle',p,c)['energy'].mean() for p in P_])
    def pt(fam,par,pol,cc,da=None):
        r=[core.run(pol,p,cc,da=da) for p in P_]
        rows.append(dict(Tw=Tw,regime=rg,fam=fam,par=par,pa=100*np.mean([(x['viol_avail_s']>0).mean() for x in r]),excess=100*(np.mean([x['energy'].mean() for x in r])-o)/o))
    for m in (0,10,20,40,60,100,160,250): pt('Margin',m,'Margin',c,(float(m),40.0 if rg=='medium' else 60.0))
    for k in (2.0,2.5,3.0,3.5,4.0,5.0): pt('Bound',k,'Shield (worst-case bound)',dict(c,eps_mult=k))
    pd.DataFrame(rows).to_csv('pareto.csv',index=False)
