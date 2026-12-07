"""retune the inner-table picker on TRAINING files (proc + ernie_fit) with the cb=2550 bone images; criterion = d2 equiv MAE"""
import sys; sys.path.insert(0,'classic')
from migrate import *
CB=2550
val=set(data_ids('ernie_val'))
As={}
for f in sorted((CH/'cacheB').glob('*.npz')):
    if f.stem in val: continue
    A=dict(np.load(CH/'cacheA'/f.name)); A['I2']=np.load(f)[f'I2_{CB}']; As[f.stem]=A
grid=[dict(Q,gain_db_mm=g,zb_min=zm,in_pen=p,lat_avg=la,conf=cf) for g in (0,0.5,1.0) for zm in (1.5,2.0) for p in (0.03,0.1,0.3) for la in (5,11) for cf in (0,0.3,0.5)]
res=[]
for q in grid:
    e={k:np.abs(stage_b(A,q)[0][:,2]*2800/CB-A['truth'][:,3]).mean() for k,A in As.items()}
    er=[v for k,v in e.items() if k[0]=='e']; pr=[v for k,v in e.items() if k[0]=='p']
    res.append((np.mean(er),np.median(er),np.mean(pr),q))
res.sort(key=lambda x:x[0])
for a,b,c,q in res[:10]:
    print(f"ernie mean {a:.2f} med {b:.2f} proc {c:.2f}", {k:q[k] for k in ('gain_db_mm','zb_min','in_pen','lat_avg','conf')})
d=[r for r in res if r[3]['gain_db_mm']==Q['gain_db_mm'] and r[3]['zb_min']==Q['zb_min'] and r[3]['in_pen']==Q['in_pen'] and r[3]['lat_avg']==Q['lat_avg'] and r[3]['conf']==0][0]
print('current', d[:3], 'n', len(As))
