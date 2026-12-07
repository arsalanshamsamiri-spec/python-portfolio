import sys; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
for f in sorted((CH/'cacheA').glob('*.npz')):
    A=dict(np.load(f)); est,_=stage_b(A); t=A['truth']; o=A['oracle']; T=t[:,[0,1,3]]
    e1=est.copy(); e1[:,2]=T[:,2]          # est outer, true bone
    e2=T.copy(); e2[:,2]=est[:,2]          # true outer, est bone
    e3=est.copy(); e3[:,:2]=0; e3[:,0]=est[:,0]+est[:,1]*CW/CS   # no soft layer: all water above bone
    e3[:,2]=T[:,2]
    print(f.stem, f"outer err {np.abs(est[:,0]+est[:,1]*CW/CS-(T[:,0]+T[:,1]*CW/CS)).mean():.2f} soft err {np.abs(est[:,1]-T[:,1]).mean():.2f}",
          f"estOuter+trueBone {coh(phases_est(e1),o):.3f} trueOuter+estBone {coh(phases_est(e2),o):.3f} noSoft+trueBone {coh(phases_est(e3),o):.3f}", flush=True)
