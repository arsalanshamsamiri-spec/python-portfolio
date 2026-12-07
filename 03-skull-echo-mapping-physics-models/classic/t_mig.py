import sys, time; sys.path.insert(0,'classic')
from migrate import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ids=sys.argv[1:]
fig,ax=plt.subplots(2,len(ids),figsize=(5*len(ids),10))
E=[]
for k,i in enumerate(ids):
    d=load(i); t=d['truth']; t0=time.time()
    est,A=estimate_mig(d['echo_bb0'],return_all=True)
    e2=est[:,2]-t[:,3]; eo=est[:,0]+est[:,1]*CW/CS-(t[:,0]+t[:,1]*CW/CS)
    print(f"{i:10s} outer {np.abs(eo).mean():5.2f}  d2 MAE {np.abs(e2).mean():5.2f} bias {e2.mean():+5.2f} truebone {t[:,3].mean():5.1f}  {time.time()-t0:.1f}s",flush=True)
    E.append(np.abs(e2).mean())
    a_=ax[0,k]; I1=A['I1']; v=np.abs(I1).max()*.4
    a_.imshow(I1,cmap='seismic',vmin=-v,vmax=v,aspect='auto',extent=[XI[0],XI[-1],Z1[-1],Z1[0]])
    a_.plot(XI,A['zo'],'g-',lw=.8); a_.plot(XE,t[:,0]+t[:,1]*CW/CS,'k--',lw=.8); a_.set_title(i)
    a_=ax[1,k]; I2=A['I2']; v=np.abs(I2).max()*.3
    a_.imshow(I2,cmap='seismic',vmin=-v,vmax=v,aspect='auto',extent=[XI[0],XI[-1],ZB[-1],ZB[0]])
    a_.plot(XI,A['zb'],'g-',lw=.8); a_.plot(XE,t[:,3],'k--',lw=1)
print('mean',np.mean(E))
plt.tight_layout(); plt.savefig('classic/look_mig.png',dpi=65)
