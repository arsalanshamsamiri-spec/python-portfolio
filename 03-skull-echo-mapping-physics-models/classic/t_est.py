import sys; sys.path.insert(0,'classic')
import core
from core import *
ids=sys.argv[1:] or data_ids('all')+data_ids('ernie_val')
E=[]
for i in ids:
    d=load(i); t=d['truth']
    est,aux=estimate(d['echo_bb0'],return_all=True)
    eo=(est[:,0]+est[:,1])-(t[:,0]+t[:,1]); e2=est[:,2]-t[:,3]; e0=est[:,0]-t[:,0]
    print(f"{i:10s} outer {np.abs(eo).mean():5.2f} d0 {np.abs(e0).mean():5.2f}  d2 MAE {np.abs(e2).mean():5.2f} bias {e2.mean():+5.2f} truebone {t[:,3].mean():5.1f}")
    E.append(np.abs(e2).mean())
print('mean d2 MAE', np.mean(E))
