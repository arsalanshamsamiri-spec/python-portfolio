import sys; sys.path.insert(0,'classic')
from common import *
import helm
def coh(a,b): return abs(np.exp(1j*(a-b)).mean())
def lay(d0,d1,d2,cb):
    full=[np.interp(np.arange(NY),m.ELEM_COLS,x) for x in (d0,d1,d2)]
    c,r,a,_=m.layered_medium(*full,cbone=cb); return c,r,a
for i in sys.argv[1:]:
    d=load(i); o=d['oracle']; t=d['truth']; out=[]
    for cb in (2400,2600,2800,3000):
        out.append(f"run@{cb}={coh(helm.phases(*lay(t[:,0],t[:,1],t[:,2],cb))[0],o):.3f}")
        out.append(f"tt@{cb}={coh(helm.phases(*lay(t[:,0],t[:,1],t[:,3]*cb/2800,cb))[0],o):.3f}")
    print(i,' '.join(out),flush=True)
