"""cache stage-A images (migration) for every data file: classic/cacheA/<id>.npz"""
import sys; sys.path.insert(0,'classic')
from migrate import *
out=CH/'cacheA'; out.mkdir(exist_ok=True)
for i in data_ids('all')+data_ids('ernie_val'):
    f=out/f'{i}.npz'
    if f.exists(): continue
    d=load(i); A=stage_a(d['echo_bb0'])
    np.savez(f, truth=d['truth'], oracle=d['oracle'], **A); print(i,flush=True)
