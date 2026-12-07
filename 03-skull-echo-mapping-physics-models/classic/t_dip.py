import sys; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
import importlib.util
_s=importlib.util.spec_from_file_location('smcore','skull_model/core.py'); smcore=importlib.util.module_from_spec(_s); _s.loader.exec_module(smcore)
_mycore=sys.modules['core']; sys.modules['core']=smcore
_s=importlib.util.spec_from_file_location('smmodel','skull_model/model.py'); smmodel=importlib.util.module_from_spec(_s); _s.loader.exec_module(smmodel)
sys.modules['core']=_mycore
exec(open('classic/t_peq.py').read().split('ce=np.searchsorted')[0].split('def dip_est')[1].join(['def dip_est','']) if False else '')
def dip_est(A, zb, thr, CB):
    I2=A['I2']; amp=A['amp']; out=np.zeros(len(XI))
    for k in range(len(XI)):
        lo=int(0.8/DZ); hi=int((zb[k]-0.8)/DZ)
        if hi<=lo+3: continue
        seg=I2[lo:hi,k]/amp[k]; jn=np.argmin(seg)
        if -seg[jn]<thr: continue
        rest=seg[jn+1:]
        if len(rest)<2 or rest.max()<thr: continue
        out[k]=(np.argmax(rest)+1)*DZ*2300/CB
    return ndimage.median_filter(out,15,mode='nearest')
CB=2700; ce=np.searchsorted(COLS, m.ELEM_COLS)
for i in sys.argv[1:]:
    d=load(i); o=d['oracle']
    fa=CH/'cacheA'/f'{i}.npz'
    if fa.exists(): A=dict(np.load(fa))
    else: A=stage_a(d['echo_bb0']); np.savez(fa, truth=d['truth'], oracle=o, **A)
    A['I2']=image2(deconv(d['echo_bb0'],Q['eps']),A['zo'],cb=CB/1000)
    est,zb=stage_b(A); eq=est[:,2]*2800/CB; dip=dip_est(A,zb,0.1,CB)[ce]
    P=smcore.elem_params(extend(d['g']))
    hp=lambda prm: helm.phases(*smmodel.build_medium(prm))[0]
    base=dict(d_water=est[:,0],d_soft=est[:,1])
    r=dict(naive=coh(m.naive_phases(),o), cur=coh(phases_est(est,CB,False),o),
           eq=coh(hp(dict(base,d_equiv=eq)),o), eqdip=coh(hp(dict(base,d_equiv=eq,d_diploe=dip)),o),
           truepeq=coh(hp(dict(d_water=P['d_water'],d_soft=P['d_soft'],d_peq=P['d_peq'])),o))
    print(i, f"truedip {P['d_diploe'].mean():.2f} estdip {dip.mean():.2f} eqMAE {np.abs(eq-P['d_equiv']).mean():.2f}", ' '.join(f'{k}={v:.3f}' for k,v in r.items()), flush=True)
