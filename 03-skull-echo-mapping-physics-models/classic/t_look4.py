import sys; sys.path.insert(0,'classic')
from migrate import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ids=sys.argv[1:]
fig,ax=plt.subplots(3,len(ids),figsize=(5*len(ids),13))
for k,i in enumerate(ids):
    A=dict(np.load(CH/'cacheA'/f'{i}.npz')); t=A['truth']; g=load(i)['g']; B=np.load(CH/'cacheB'/f'{i}.npz')
    for row,cb in ((0,2550),(1,2700)):
        I2=B[f'I2_{cb}']; est,zb=stage_b(dict(A,I2=I2))
        a_=ax[row,k]; v=np.abs(I2).max()*.3
        a_.imshow(I2,cmap='seismic',vmin=-v,vmax=v,aspect='auto',extent=[XI[0],XI[-1],ZB[-1],ZB[0]])
        a_.plot(XI,zb,'g-',lw=1); a_.plot(XE,t[:,2],'k--',lw=1); a_.set_title(f'{i} cb{cb}')
    a_=ax[2,k]; a_.imshow(g,aspect='auto',extent=[m.Y_MM[0],m.Y_MM[-1],(160-10)*.3,-10*.3],cmap='tab20',interpolation='nearest',vmin=0,vmax=19)
    a_.plot(XI,A['zo'],'w-',lw=.8); a_.plot(XI,A['zo']+zb,'w--',lw=.8); a_.set_xlim(XI[0],XI[-1])
plt.tight_layout(); plt.savefig('classic/look4.png',dpi=55)
