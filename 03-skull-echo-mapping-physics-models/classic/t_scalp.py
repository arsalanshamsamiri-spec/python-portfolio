import sys; sys.path.insert(0,'classic')
from migrate import *
val=set(data_ids('ernie_val'))
ce=np.searchsorted(COLS, m.ELEM_COLS)
def scalp(A,mode,thr):
    I1=A['I1']; zo=A['zo']; pos=np.clip(I1,0,None).T; pos=pos/(np.percentile(pos.max(1),90)+1e-30)
    zs=np.full(len(XI),np.nan)
    for k in range(len(XI)):
        jo=int(round((zo[k]-Z1[0])/DZ)); hi=jo-int(1.0/DZ); lo=int(1.0/DZ)
        if hi<=lo+2: continue
        seg=pos[k,lo:hi]
        if mode=='max':
            j=np.argmax(seg); 
            if seg[j]>thr: zs[k]=Z1[lo+j]
        else:
            idx=np.nonzero(seg>thr)[0]
            if len(idx):
                j=idx[0]
                while j+1<len(seg) and seg[j+1]>=seg[j]: j+=1
                zs[k]=Z1[lo+j]
    zs_e=ndimage.median_filter(np.where(np.isnan(zs),zo,zs),5,mode='nearest')[ce]
    return np.minimum(zs_e, zo[ce])
for mode in ('max','first'):
  for thr in (0.03,0.05,0.08,0.12):
    errs=[]
    for f in sorted((CH/'cacheA').glob('*.npz')):
        if f.stem in val: continue
        A=dict(np.load(f)); t=A['truth']; errs.append(np.abs(scalp(A,mode,thr)-t[:,0]).mean())
    print(mode,thr,'d0 MAE %.2f'%np.mean(errs), 'median %.2f'%np.median(errs))
