"""per file: stage A (outer), bone image at cb in CBS, picks, Helmholtz coh vs oracle. Results -> classic/cb_results.csv"""
import sys, csv; sys.path.insert(0,'classic')
from migrate import *
from phasemodel import *
CBS=[2550,2700]
outdir=CH/'cacheB'; outdir.mkdir(exist_ok=True)
ids=[i for i in data_ids('all')+data_ids('ernie_val')]
done={l.split(',')[0] for l in open(CH/'cb_results.csv')} if (CH/'cb_results.csv').exists() else set()
for i in ids:
    if i in done: continue
    d=load(i); t=d['truth']; o=d['oracle']
    fa=CH/'cacheA'/f'{i}.npz'
    if fa.exists(): A=dict(np.load(fa))
    else:
        A=stage_a(d['echo_bb0']); np.savez(fa, truth=t, oracle=o, **A)
    r=deconv(d['echo_bb0'],Q['eps'])
    row=dict(id=i, naive=coh(m.naive_phases(),o), true2800=coh(phases_est(t[:,[0,1,3]]),o), bone=t[:,3].mean())
    save={}
    for cb in CBS:
        I2=image2(r,A['zo'],cb=cb/1000); est,zb=stage_b(dict(A,I2=I2))
        ph=phases_est(est,cb,scale=False)
        row[f'coh{cb}']=coh(ph,o); row[f'mae{cb}']=np.abs(est[:,2]*2800/cb-t[:,3]).mean()
        save[f'I2_{cb}']=I2.astype(np.float32); save[f'ph_{cb}']=ph
    np.savez(outdir/f'{i}.npz', **save)
    new=not (CH/'cb_results.csv').exists()
    with open(CH/'cb_results.csv','a') as fh:
        w=csv.DictWriter(fh,fieldnames=list(row))
        if new: w.writeheader()
        w.writerow({k:(round(v,4) if isinstance(v,float) else v) for k,v in row.items()})
    print(row, flush=True)
