"""post-processing variants, scored by Helmholtz phase coherence vs oracle (no k-Wave)"""
import sys, csv; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
CB=int(sys.argv[1]) if len(sys.argv)>1 else 2700
V={'cur':dict(Q), 'g0':dict(Q,gain_db_mm=0,zb_min=2.0,in_pen=0.03,lat_avg=5),
   'cur_med15':dict(Q,smooth=15), 'g0_med15':dict(Q,gain_db_mm=0,zb_min=2.0,in_pen=0.03,lat_avg=5,smooth=15),
   'g0_med31':dict(Q,gain_db_mm=0,zb_min=2.0,in_pen=0.03,lat_avg=5,smooth=31)}
V={'cur_med15':V['cur_med15'], 'cur_median':dict(Q,const=True), 'cur_med31':dict(Q,smooth=31), 'outer_only_true_med':dict(Q,truemed=True)}
fo=CH/f'var2_{CB}.csv'
done={l.split(',')[0] for l in open(fo)} if fo.exists() else set()
for f in sorted((CH/'cacheB').glob('*.npz')):
    i=f.stem
    if i in done: continue
    A=dict(np.load(CH/'cacheA'/f.name)); A['I2']=np.load(f)[f'I2_{CB}']; o=A['oracle']; t=A['truth']
    row=dict(id=i)
    for k,q in V.items():
        est,_=stage_b(A,q)
        if q.get('const'): est[:,2]=np.median(est[:,2])
        if q.get('truemed'): est[:,2]=np.median(t[:,3])*CB/2800
        row[k]=round(coh(phases_est(est,CB,False),o),4)
    new=not fo.exists()
    with open(fo,'a') as fh:
        w=csv.DictWriter(fh,fieldnames=list(row)); 
        if new: w.writeheader()
        w.writerow(row)
    print(row,flush=True)
