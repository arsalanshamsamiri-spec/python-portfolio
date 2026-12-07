"""calibration pings (bb0) of a flat water->bone half-space at several depths: the pulse shape as recorded"""
import sys; sys.path.insert(0,'classic')
from common import *
out=HERE/'classic'/'cal_bb0.npz'
res={}
z=np.zeros(NY)
for D in (5.0, 15.0):
    c,r,a,_=m.layered_medium(z+D, z, z+60.0)
    res[f'd{D:.0f}']=ping_raw(c[:NXC],r[:NXC],a[:NXC],'bb0')-water_ref('bb0')
    print(D, flush=True)
np.savez(out, **res)
