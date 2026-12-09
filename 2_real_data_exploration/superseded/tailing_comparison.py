import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# finite-volume (van Leer) ED vs kinetic model; paper column parameters
L,v,eps,D=25.0,0.2507,0.4,8.7e-4; F=(1-eps)/eps
def run(H,kd=None,N=800,T=900.,tau=20.,c0=0.05,D=D,b=0.1):
    dz=L/N; dt=0.4*min(dz/v,dz*dz/(2*D), (0.5/(kd*(1+F*H)) if kd else 1e9))
    n=int(T/dt)+1; dt=T/n; c=np.zeros(N); q=np.zeros(N); ts=[];out=[]
    for i in range(n):
        cin=c0 if i*dt<tau else 0.
        d=np.diff(np.r_[cin,c,c[-1]]); a,bb=d[:-1],d[1:]
        s=np.where(a*bb>0,2*a*bb/(a+bb+1e-300),0)
        face=np.r_[cin,c+0.5*s]
        diff=D*np.diff(np.r_[c[0],c,c[-1]])/dz
        du=dt*(-v*np.diff(face)+np.diff(diff))/dz
        if kd is None:   # equilibrium, linear isotherm
            c=c+du/(1+F*H)
        else:            # dq/dt = kd (H c - q)
            qn=q+dt*kd*(H*c-q); c=c+du-F*(qn-q); q=qn
        ts.append((i+1)*dt); out.append(c[-1])
    return np.array(ts),np.array(out)
def stats(t,c):
    i=c.argmax(); m=c[i]; l=np.where(c[:i]<0.1*m)[0][-1]; r=i+np.where(c[i:]<0.1*m)[0][0]
    return t[i], t[r]-t[l], (t[r]-t[i])/(t[i]-t[l])
fig,ax=plt.subplots(1,3,figsize=(13,3.6),sharey=False)
ka=0.1   # fixed on-rate [1/s]; kd = ka/H, so stronger binding releases more slowly
for a,(title,kw) in zip(ax,[('Equilibrium, paper D_ax',{}),('Equilibrium, 50 x D_ax',{'D':50*D}),('Kinetic binding, kd = ka/H',{'kin':1})]):
    for H in (0.5,1,2):
        T=900; k=dict(H=H,T=T)
        if 'D' in kw:k['D']=kw['D']
        if 'kin' in kw:k['kd']=ka/H
        t,c=run(**k); p,w,As=stats(t,c); print(title,H,'tR=%.0f w10=%.1f As=%.2f area=%.3f'%(p,w,As,(getattr(np,"trapezoid",None) or np.trapz)(c,t)))
        a.plot(t,c*1000,label=f'H = {H}')
    a.set_title(title);a.set_xlabel('time (s)');a.legend()
ax[0].set_ylabel('outlet concentration (µg/mL)'); fig.suptitle('SIMULATED ONLY: not measurements; rate constants assumed'); plt.tight_layout(); plt.savefig('tailing_comparison.png',dpi=140)
