import numpy as np, json, sys
sys.argv=[sys.argv[0]]
import V2_grid_convergence as V
V.configure(0.5)
z=dict(np.load('focus3d/day11_oz_f300.npz')); g=z['label']; NL=g.shape[1]
sk=np.nonzero(np.isin(g[:,NL//2,NL//2],(4,7,8)))[0]; z['skull_end']=int(sk.max()); z['vox']=0.5
np.savez_compressed('focus3d/ref05.npz',**z)
m=V.metrics('focus3d/ref05.npz'); m['source']='Mac Day 11 run'; print(json.dumps(m))
rows=json.load(open('results/V2_part1.json')); rows.append(m)
json.dump(rows,open('results/V2_grid_convergence.json','w'),indent=1)
