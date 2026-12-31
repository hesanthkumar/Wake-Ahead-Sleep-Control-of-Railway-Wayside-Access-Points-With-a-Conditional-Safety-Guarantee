from core import *
import sys,time,json
# asymmetric-margin look-ahead: da=(ahead, behind)
_orig=commands
import core
def commands2(policy,P_,c,t,da=None):
    if policy=='Margin':
        xh,vh=P_['xh'][:,t],P_['vh'][:,t];T=c['Tw']+c['dt'];ii=np.arange(c['n_ap'])[None,:]
        lo,hi=xh-da[1],xh+vh*T+da[0]; need=P_['tracked'][:,t]&(hi>=0)&(lo<=c['L'])
        return need[:,None]&(ii>=cell_idx(np.maximum(lo,0),c)[:,None])&(ii<=cell_idx(hi,c)[:,None])
    return _orig(policy,P_,c,t,da)
core.commands=commands2
def tune(pol,P_,c,ahead,behinds,crit=0.001):
    best=None
    for b in behinds:
        pv=lambda i: float((core.run(pol,P_,c,da=(ahead[i],b))['viol_avail_s']>0).mean())
        lo,hi=0,len(ahead)-1
        if pv(hi)>crit: continue
        while lo<hi:
            m=(lo+hi)//2
            if pv(m)<=crit: hi=m
            else: lo=m+1
        e=float(core.run(pol,P_,c,da=(ahead[lo],b))['energy'].mean())
        if best is None or e<best[0]: best=(e,(float(ahead[lo]),float(b)))
    assert best; return best[1]
