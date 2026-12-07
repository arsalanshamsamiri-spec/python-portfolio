import sys, itertools; sys.path.insert(0,'classic')
from migrate import *
val=set(data_ids('ernie_val'))
F=sorted((CH/'cacheA').glob('*.npz')); F=[f for f in F if f.stem not in val]
As={f.stem:dict(np.load(f)) for f in F}
grid=[]
for mode in ('dp','deep'):
  for g in (0,0.5,1.0,1.5,2.0):
    for zm in (1.0,1.5,2.0):
      if mode=='dp':
        for pen in (0.01,0.03,0.1):
          for la in (1,5): grid.append(dict(Q,mode=mode,gain_db_mm=g,zb_min=zm,in_pen=pen,lat_avg=la))
      else:
        for lv in (0.2,0.3,0.4,0.5,0.6):
          for la in (1,5): grid.append(dict(Q,mode=mode,gain_db_mm=g,zb_min=zm,level=lv,lat_avg=la))
res=[]
for q in grid:
    e={k:np.abs(stage_b(A,q)[0][:,2]-A['truth'][:,3]).mean() for k,A in As.items()}
    er=np.mean([v for k,v in e.items() if k[0]=='e']); pr=np.mean([v for k,v in e.items() if k[0]=='p'])
    res.append((er,pr,q))
res.sort(key=lambda x:x[0])
for er,pr,q in res[:12]:
    print(f"ernie {er:.2f} proc {pr:.2f}", {k:q[k] for k in ('mode','gain_db_mm','zb_min','in_pen','level','lat_avg') if k in q})
print('n files',len(As))
