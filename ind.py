import numpy as np
def test(Tw,seed,B=20000,dt=0.25,a=0.7,D=250.,N=8,ep=9.,ev=0.03,amult=1.0):
    g=np.random.default_rng(seed);L=N*D;w=int(round(Tw/dt));T=Tw+dt
    v=g.uniform(1,97,B);x=-(97*1.3*T+0.5*a*T*T+600)*np.ones(B)
    acc=np.zeros(B);ost=g.uniform(0,120,B);odur=g.uniform(0,20,B)
    tau=np.zeros(B);xh=x.copy();vh=v.copy();run=np.zeros((B,N),int);bad=np.zeros(B,bool);t=0
    while (x<L).any() and t<8000:
        sw=g.random(B)<0.05;acc=np.where(sw,g.choice([-1.,0.,1.],B)*a*amult,acc)
        out=(t*dt>=ost)&(t*dt<ost+odur)&(t>0)
        fx=x+g.choice([-1.,1.],B)*ep;fv=v*(1+g.choice([-1.,1.],B)*ev)
        xh=np.where(out,xh+vh*dt,fx);vh=np.where(out,vh,fv);tau=np.where(out,tau+dt,0)
        eff=ep+ev*vh/(1-ev)*tau+0.5*a*tau**2;Dl=(vh/(1-ev)+a*tau)*T+0.5*a*T*T
        lo,hi=xh-eff,xh+eff+Dl
        need=(hi>=0)&(lo<=L);il=np.clip(np.floor(np.maximum(lo,0)/D),0,N-1);ih=np.clip(np.floor(hi/D),0,N-1);ii=np.arange(N)
        cmd=need[:,None]&(ii>=il[:,None])&(ii<=ih[:,None])
        inc=(x>=0)&(x<L)
        cell=np.clip(x//D,0,N-1).astype(int)
        serving=run[np.arange(B),cell]>=w    # commanded continuously for Tw before now
        bad|=inc&~serving
        run=np.where(cmd,run+1,0)
        v2=np.maximum(v+acc*dt,0.5);x=x+0.5*(v+v2)*dt;v=v2;t+=1
    return int(bad.sum()),int((x>=L).sum())
for Tw in (1.,8.,16.):
    print(Tw,'within bounds',test(Tw,11),'accel x2 (violates A2)',test(Tw,12,amult=2.0),flush=True)
