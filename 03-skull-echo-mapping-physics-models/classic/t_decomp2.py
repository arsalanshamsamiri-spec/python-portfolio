import sys; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
CB=2550
for i in sys.argv[1:]:
    A=dict(np.load(CH/'cacheA'/f'{i}.npz')); A['I2']=np.load(CH/'cacheB'/f'{i}.npz')[f'I2_{CB}']
    est,_=stage_b(A); t=A['truth']; o=A['oracle']
    e1=est.copy(); e1[:,2]=t[:,3]*CB/2800          # est outer/scalp, true bone
    e2=est.copy(); e2[:,:2]=t[:,:2]                 # true outer/scalp, est bone
    print(i, 'd0 err', np.abs(est[:,0]-t[:,0]).mean().round(2), 'd1 err', np.abs(est[:,1]-t[:,1]).mean().round(2), 'd2 err',np.abs(est[:,2]*2800/CB-t[:,3]).mean().round(2),
      f"estOuter+trueBone {coh(phases_est(e1,CB,False),o):.3f} trueOuter+estBone {coh(phases_est(e2,CB,False),o):.3f}", flush=True)
    print(' d0 est',est[::8,0].round(1),' true',t[::8,0].round(1)); print(' d1 est',est[::8,1].round(1),' true',t[::8,1].round(1))
