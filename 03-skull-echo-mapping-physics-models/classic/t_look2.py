import sys; sys.path.insert(0,'classic')
from core import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ids=sys.argv[1:]
fig,ax=plt.subplots(1,len(ids),figsize=(5*len(ids),8))
for a_,i in zip(np.atleast_1d(ax),ids):
    d=load(i); t=d['truth']; est,aux=estimate(d['echo_bb0'],return_all=True); r=aux['r']
    r=r/np.abs(r).max(1,keepdims=True)
    tt=np.arange(NT)*DT*1e6
    a_.imshow(r.T,aspect='auto',cmap='seismic',vmin=-.5,vmax=.5,extent=[0,64,tt[-1],0])
    to=2*(t[:,0]/1500+t[:,1]/1610)*1e3; ti=to+2*t[:,3]/2800*1e3
    x=np.arange(64)+.5
    a_.plot(x,to,'g-',x,ti,'k-',x,aux['to']*1e6,'g.',x,aux['ti']*1e6,'k.')
    a_.set_ylim(to.max()+14,to.min()-4); a_.set_title(i)
plt.savefig('classic/look2.png',dpi=70)
