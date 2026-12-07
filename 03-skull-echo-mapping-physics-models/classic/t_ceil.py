import sys; sys.path.insert(0,'classic')
from common import *
import helm
w=m.ASSUMED['water']; sh=(NX,NY)
phw,_=helm.phases(np.full(sh,w[0]),np.full(sh,w[1]),np.full(sh,w[2])); corr=phw-m.naive_phases()
def coh(a,b): return abs(np.exp(1j*(a-b)).mean())
def lay(est):
    full=np.stack([np.interp(np.arange(NY),m.ELEM_COLS,est[:,k]) for k in range(3)],1)
    c,r,a,_=m.layered_medium(full[:,0],full[:,1],full[:,2]); return c,r,a
for i in sys.argv[1:]:
    d=load(i); g=extend(d['g']); o=d['oracle']; t=d['truth']
    res={}
    ph,_=helm.phases(*medium(g)); res['helm_true']=ph; res['helm_true_corr']=ph-corr
    ph,_=helm.phases(*medium(ct_labels(g))); res['helm_ct']=ph-corr
    ph,_=helm.phases(*lay(t[:,[0,1,3]])); res['helm_layered_true']=ph-corr
    ph,_=helm.phases(*lay(t[:,[0,1,2]])); res['helm_layered_truerun']=ph-corr
    res['naive']=m.naive_phases()
    print(i, ' '.join(f"{k}={coh(v,o):.3f}" for k,v in res.items()), 'bone',t[:,2].mean().round(1), flush=True)
