import sys; sys.path.insert(0,'classic')
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ids=sys.argv[1:]
fig,ax=plt.subplots(1,len(ids),figsize=(6*len(ids),7))
for a_,i in zip(np.atleast_1d(ax),ids):
    d=load(i); e=d['echo_bb0']; t=d['truth']
    tt=np.arange(e.shape[1])*DT*1e6
    v=np.abs(e).max()*0.3
    a_.imshow(e.T,aspect='auto',cmap='seismic',vmin=-v,vmax=v,extent=[0,64,tt[-1],0])
    to=2*(t[:,0]/1500+t[:,1]/1610)*1e3
    ti=to+2*t[:,3]/2800*1e3
    a_.plot(np.arange(64)+.5,to,'g-'); a_.plot(np.arange(64)+.5,ti,'k-')
    a_.set_ylim(40,0); a_.set_title(i)
plt.savefig('classic/look.png',dpi=80)
