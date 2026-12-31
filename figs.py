import sys,numpy as np,pandas as pd,json,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch
sys.path.insert(0,'../x');from exp import *
R='../r/';X='../x/'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7.5,'legend.fontsize':6.5,'savefig.dpi':400,'axes.linewidth':.6,'lines.linewidth':1.1,'lines.markersize':3.5})
def save(f,n):f.tight_layout(pad=.3);f.savefig(n+'.png',bbox_inches='tight',pad_inches=.02);plt.close(f)
def box(a,x,y,w,h,t,fc='#eef2f8'):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02',fc=fc,ec='k',lw=.6));a.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=6.3)
def arr(a,p,q):a.annotate('',q,p,arrowprops=dict(arrowstyle='->',lw=.7))
# fig1 system
f,a=plt.subplots(figsize=(3.45,2.0));a.set_xlim(0,10);a.set_ylim(0,6);a.axis('off')
a.plot([0,10],[1,1],'k');a.plot([0,10],[.75,.75],'k')
a.add_patch(Rectangle((.3,1.05),1.8,.6,fc='#9bb7d4',ec='k',lw=.6));a.text(1.2,1.35,'train',ha='center',va='center');arr(a,(2.1,1.35),(3.0,1.35))
for i in range(5):
    x=3+i*1.55;c=['#2e7d32','#2e7d32','#f9a825','#bdbdbd','#bdbdbd'][i]
    a.plot([x,x],[1.7,2.8],'k',lw=.8);a.add_patch(Rectangle((x-.3,2.8),.6,.4,fc=c,ec='k',lw=.6));a.text(x,3.4,f'AP {i+1}',ha='center',fontsize=6)
a.text(5,3.85,'green: serving   amber: waking   grey: asleep',ha='center',fontsize=6)
box(a,.2,4.6,2.7,1,'GNSS / odometry\nfix: position, speed');box(a,3.7,4.6,2.7,1,'wake-ahead\ncontroller');box(a,7.2,4.6,2.6,1,'AP power-state\ncommands + log')
arr(a,(2.95,5.1),(3.65,5.1));arr(a,(6.45,5.1),(7.15,5.1));arr(a,(1.2,1.7),(1.2,4.55));arr(a,(8.5,4.55),(8.5,3.7))
a.annotate('',(7.65,.35),(6.1,.35),arrowprops=dict(arrowstyle='<->',lw=.7));a.text(6.9,.05,'spacing D',ha='center')
save(f,'f_sys')
# fig2 window
f,a=plt.subplots(figsize=(3.45,1.5));a.set_xlim(0,10);a.set_ylim(0,4);a.axis('off')
a.plot([0,10],[1.5,1.5],'k')
for k in range(5):
    a.plot([k*2.5,k*2.5],[1.3,1.7],'k',lw=.7)
for k,c in enumerate(['#e0e0e0','#a5d6a7','#a5d6a7','#e0e0e0']):
    a.add_patch(Rectangle((k*2.5,.7),2.5,.45,fc=c,ec='k',lw=.5));a.text(k*2.5+1.25,.92,f'cell {k+1}',ha='center',va='center')
a.plot(3.6,1.5,'ko');a.text(3.6,1.72,r'$\hat{x}$',ha='center')
def br(x0,x1,y,t):
    a.annotate('',(x1,y),(x0,y),arrowprops=dict(arrowstyle='<->',lw=.7));a.text((x0+x1)/2,y+.12,t,ha='center')
br(2.9,3.6,2.3,r'$\epsilon$');br(3.6,4.3,2.3,r'$\epsilon$');br(4.3,6.9,2.3,r'$L_{\rm look}$');br(2.9,6.9,3.1,'wake window: cells 2 and 3 commanded on')
save(f,'f_win')
# trace
c=dict(CFG,Tw=8.0);P_=gen_passes(20,'medium',c,2001);k=1
def hist(pol):
    B,Tn,n=P_['B'],P_['Tn'],8;w=wsteps(c);act=np.zeros((B,n),bool);left=np.zeros((B,n),int);H=np.zeros((Tn,n))
    for t in range(Tn):
        cmd=core.commands(pol,P_,c,t);start=cmd&~act&(left==0);left=np.where(start,w,left);act=act&cmd;left=np.where(cmd,left,0)
        pend=left>0;H[t]=np.where(act[k],2,np.where(pend[k],1,0));left=np.maximum(left-1,0);act=act|(pend&(left==0))
    return H
x=P_['x'][k];m=(x>-1200)&(x<2150);tm=np.arange(P_['Tn'])*c['dt'];tm=tm-tm[m][0]
from matplotlib.colors import ListedColormap
f,ax=plt.subplots(2,1,figsize=(3.45,2.9),sharex=True)
for a,(p,l) in zip(ax,[('Reactive','(a) Reactive'),('Shield (worst-case bound)','(b) Bound-based wake-ahead')]):
    H=hist(p)
    a.imshow(H[m].T,origin='lower',aspect='auto',cmap=ListedColormap(['#eeeeee','#f9a825','#2e7d32']),vmin=0,vmax=2,extent=[0,tm[m][-1],.5,8.5],interpolation='nearest')
    ic=m&(x>=0)&(x<=2000);a.plot(tm[ic],np.clip(x[ic]//250,0,7)+1,'k',lw=1);a.set_title(l,fontsize=7.5);a.set_ylabel('AP index');a.set_yticks(range(1,9))
ax[1].set_xlabel('Time (s); black line: cell occupied by the train');save(f,'f_trace')
# phase
d=pd.read_csv(R+'phase_diagram.csv');f,ax=plt.subplots(3,1,figsize=(3.45,3.8),sharex=True)
for a,(p,l) in zip(ax,[('Reactive','(a) Reactive'),('Shield (k=2)','(b) 2-sigma look-ahead'),('Shield (worst-case bound)','(c) Bound-based wake-ahead')]):
    t=d[d.policy==p].pivot(index='vmax',columns='Tw',values='p_service_viol')
    a.imshow(t.values,origin='lower',vmin=0,vmax=1,cmap='viridis_r',aspect='auto')
    for i in range(3):
        for j in range(t.shape[1]):a.text(j,i,f'{t.values[i,j]:.2f}',ha='center',va='center',fontsize=6,color='w' if t.values[i,j]>.5 else 'k')
    a.set_yticks(range(3),[35,60,97]);a.set_ylabel('max speed (m/s)',fontsize=6.5);a.set_title(l,fontsize=7.5)
    a.set_xticks(range(t.shape[1]),['0' if q==0 else f'{q:g}' for q in t.columns])
ax[2].set_xlabel('Wake-up time (s)');save(f,'f_phase')
res=pd.read_json(X+'res.json');reg=['slow','medium','fast','mixed']
f,ax=plt.subplots(3,1,figsize=(3.45,3.6),sharex=True)
for a,T in zip(ax,[1,8,16]):
    for i,(k_,l,cl) in enumerate([('Heuristic','Tuned distance rule','#c0504d'),('Margin','Tuned-margin look-ahead','#f9a825'),('Bound','Bound-based (proposed)','#2e7d32')]):
        s=res[(res.policy==k_)&(res.Tw==T)].set_index('regime').loc[reg]
        a.bar(np.arange(4)+(i-1)*.27,s.excess,.27,yerr=s.ci,label=l,color=cl)
    a.set_title(f'Wake-up time {T} s',fontsize=7.5);a.set_ylabel('excess (%)')
ax[0].legend(ncol=1);ax[2].set_xticks(range(4),reg);save(f,'f_energy')
an=pd.read_csv(X+'analytic.csv');f,a=plt.subplots(figsize=(3.3,2.5))
for T,mk in zip([1,8,16],'os^'):
    s=an[an.Tw==T];a.plot(s.model,s.sim,mk,label=f'{T} s')
a.plot([4,16],[4,16],'k--',lw=.7,label='equality');a.set_xlabel('Analytical excess energy (%)');a.set_ylabel('Simulated excess energy (%)');a.legend();save(f,'f_an')
am=pd.read_csv(X+'amax.csv');f,a=plt.subplots(figsize=(3.3,2.2))
for T,mk in zip([1,8,16],'os^'):
    s=am[am.Tw==T];a.plot(s.a,s.excess,mk+'-',label=f'wake-up {T} s')
a.set_xlabel('Acceleration bound used by controller (m/s²)');a.set_ylabel('Excess energy (%)');a.legend();a.grid(alpha=.3);save(f,'f_amax')
s=pd.read_csv(R+'sens_position_outage.csv');f,ax=plt.subplots(2,1,figsize=(3.3,3.2),sharex=True)
for p,l,mk in [('Shield (k=0)','no margin','^'),('Shield (k=2)','2-sigma','o'),('Shield (worst-case bound)','bound-based','s')]:
    q=s[(s.policy==p)&(s.p_out==1.0)];ax[0].plot(q.sigma_p,100*q.p_avail_viol,mk+'-',label=l);ax[1].plot(q.sigma_p,q.excess_pct,mk+'-',label=l)
ax[0].set_yscale('log');ax[0].set_ylabel('violating passes (%)');ax[1].set_ylabel('excess energy (%)');ax[1].set_xlabel('Position error standard deviation (m)');ax[0].legend()
for a in ax:a.grid(alpha=.3)
save(f,'f_pos')
