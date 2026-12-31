from exp import *
import json,pandas as pd
tp=json.load(open('tp.json'));res=pd.read_json('res.json')
def stat(P_,c,k,p,da,o):
    r=core.run(p,P_,c,da=tuple(da) if da else None)
    return dict(policy=k,pa=100*(r['viol_avail_s']>0).mean(),pr=100*(r['viol_rate_s']>0).mean(),excess=100*(r['energy'].mean()-o)/o)
am=[]
for Tw in (1.0,8.0,16.0):
  for a in (0.7,1.0,1.5,2.0):
    c=dict(CFG,Tw=Tw,a_max=a,a_true=0.7,L_track=4000.0);P_=gen_passes(2000,'medium',c,2001)
    o=core.run('Oracle',P_,c)['energy'].mean();am.append(dict(Tw=Tw,a=a,**stat(P_,c,'Bound','Shield (worst-case bound)',None,o)))
pd.DataFrame(am).to_csv('amax.csv',index=False)
br=[]
for a in (-0.7,-1.2,-2.0):
    c=dict(CFG,a_true=a,noise_model='trunc3',Tw=8.0,L_track=4000.0);A=gen_passes(60,'mixed',dict(c),1,adversarial=True)
    r=core.run('Shield (worst-case bound)',A,c);br.append(dict(a=a,pa=100*(r['viol_avail_s']>0).mean(),pr=100*(r['viol_rate_s']>0).mean()))
pd.DataFrame(br).to_csv('brake.csv',index=False)
sr=[]
for rs in (0.02,0.05,0.1,0.3):
    c=dict(CFG,r_sleep=rs);P_=gen_passes(2000,'medium',c,2001);o=core.run('Oracle',P_,c)['energy'].mean()
    for k,p,da in (('Bound','Shield (worst-case bound)',None),('Heuristic','Heuristic',tp['8.0_medium']['H']),('Margin','Margin',tp['8.0_medium']['M'])):
        sr.append(dict(r=rs,**stat(P_,c,k,p,da,o)))
pd.DataFrame(sr).to_csv('sratio.csv',index=False)
# analytical energy model
an=[]
for rg,(lo,hi) in REGIMES.items():
    Ei=np.log(hi/lo)/(hi-lo);Ev=(lo+hi)/2
    for Tw in (1.0,8.0,16.0):
        c=CFG;ev=3*c['sigma_v'];ep=3*c['sigma_p'];T=Tw+c['dt'];a=c['a_max']
        extra=2*ep*Ei+c['dt']+ev/(1-ev)*T+a*T*T/2*Ei
        base=res[(res.Tw==Tw)&(res.regime==rg)&(res.policy=='Oracle')].energy.iloc[0]
        sim=res[(res.Tw==Tw)&(res.regime==rg)&(res.policy=='Bound')].excess.iloc[0]
        an.append(dict(Tw=Tw,regime=rg,model=100*(1-c['r_sleep'])*8*extra/base,sim=sim))
pd.DataFrame(an).to_csv('analytic.csv',index=False)
