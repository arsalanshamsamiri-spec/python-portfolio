import sys; sys.path.insert(0,'classic')
from migrate import *
import importlib.util
_s=importlib.util.spec_from_file_location('smcore','skull_model/core.py'); smcore=importlib.util.module_from_spec(_s); _s.loader.exec_module(smcore)
params_from_truth=smcore.elem_params
CB=2700
val=set(data_ids('ernie_val'))
def dip_est(A, zb, thr):
    I2=A['I2']; amp=A['amp']; out=np.zeros(len(XI))
    for k in range(len(XI)):
        lo=int(0.8/DZ); hi=int((zb[k]-0.8)/DZ)
        if hi<=lo+3: continue
        seg=I2[lo:hi,k]/amp[k]
        jn=np.argmin(seg)
        if -seg[jn]<thr: continue
        rest=seg[jn+1:]
        if len(rest)<2: continue
        jp=jn+1+np.argmax(rest)
        if rest.max()<thr: continue
        out[k]=(jp-jn)*DZ*2300/CB
    return ndimage.median_filter(out,15,mode='nearest')
ce=np.searchsorted(COLS, m.ELEM_COLS)
rows=[]
for f in sorted((CH/'cacheB').glob('*.npz')):
    i=f.stem; B=np.load(f)
    if f'I2_{CB}' not in B: continue
    A=dict(np.load(CH/'cacheA'/f.name)); A['I2']=B[f'I2_{CB}']
    est,zb=stage_b(A); eq=est[:,2]*2800/CB
    P=params_from_truth(extend(load(i)['g']))
    r=[i, 'val' if i in val else 'fit', np.abs(eq-P['d_equiv']).mean(), np.abs(eq-P['d_peq']).mean()]
    for k in (0.85,0.9,0.95): r.append(np.abs(eq*k-P['d_peq']).mean())
    for thr in (0.05,0.1,0.2):
        de=dip_est(A,zb,thr)[ce]; r.append(np.abs(eq-0.479*de-P['d_peq']).mean())
    r.append(P['d_diploe'].mean()); r.append(np.abs(dip_est(A,zb,0.1)[ce]-P['d_diploe']).mean())
    rows.append(r)
import pandas as pd
d=pd.DataFrame(rows,columns=['id','split','mae_equiv','mae_peq_raw','k.85','k.90','k.95','dip.05','dip.1','dip.2','true_dip','dip_err'])
pd.set_option('display.width',200); print(d.round(2).to_string()); print(d[d.id.str[0]=='e'].groupby('split').mean(numeric_only=True).round(2))
print(d[d.id.str[0]=='e'].median(numeric_only=True).round(2))
