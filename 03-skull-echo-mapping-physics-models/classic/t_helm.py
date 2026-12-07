import sys, time; sys.path.insert(0,'classic'); sys.path.insert(0,'.')
from common import *
import helm
w=m.ASSUMED['water']; sh=(NX,NY)
t=time.time(); ph,_=helm.phases(np.full(sh,w[0]),np.full(sh,w[1]),np.full(sh,w[2])); print('time',time.time()-t)
print('water vs naive err deg', phase_err_deg(ph, m.naive_phases()))
def coh(a,b): return abs(np.exp(1j*(a-b)).mean())
for i in ['p0','p1','p2','p3','p4']:
    d=load(i); c,r,a=medium(extend(d['g'])); ph,_=helm.phases(c,r,a)
    print(i,'helm err',round(phase_err_deg(ph,d['oracle']),1),'coh',round(coh(ph,d['oracle']),3),'naive err',round(phase_err_deg(m.naive_phases(),d['oracle']),1), 'naive coh', round(coh(m.naive_phases(),d['oracle']),3))
