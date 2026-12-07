import sys; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
cbs=[2500,2800,3100]
for f in sorted((CH/'cacheA').glob('*.npz')):
    A=dict(np.load(f)); est,_=stage_b(A); t=A['truth']; o=A['oracle']
    out=[f"naive={coh(m.naive_phases(),o):.3f}"]
    for cb in cbs:
        out.append(f"est@{cb}={coh(phases_est(est,cb),o):.3f}")
    out.append(f"true@2800={coh(phases_est(t[:,[0,1,3]],2800),o):.3f}")
    print(f.stem, f"d2MAE={np.abs(est[:,2]-t[:,3]).mean():.2f}", ' '.join(out), flush=True)
