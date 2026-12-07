import sys; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
CB=2700; ids=sys.argv[1:]
fig,ax=plt.subplots(2,len(ids),figsize=(5*len(ids),9))
for k,i in enumerate(ids):
    A=dict(np.load(CH/'cacheA'/f'{i}.npz')); t=A['truth']; o=A['oracle']; d=load(i); r=deconv(d['echo_bb0'],Q['eps'])
    for row,mu in ((0,0.0),(1,0.8)):
        I2=image2(r,A['zo'],cb=CB/1000,mute_us=mu); est,zb=stage_b(dict(A,I2=I2))
        c=coh(phases_est(est,CB,False),o)
        print(i,'mute',mu,'MAE',np.abs(est[:,2]*2800/CB-t[:,3]).mean().round(2),'coh',round(c,3),flush=True)
        a_=ax[row,k]; v=np.abs(I2).max()*.3
        a_.imshow(I2,cmap='seismic',vmin=-v,vmax=v,aspect='auto',extent=[XI[0],XI[-1],ZB[-1],ZB[0]])
        a_.plot(XI,zb,'g-',lw=1); a_.plot(XE,t[:,3]*CB/2800,'k--',lw=1); a_.set_title(f'{i} mute {mu} coh {c:.2f}')
plt.tight_layout(); plt.savefig('classic/look_mute.png',dpi=55)
