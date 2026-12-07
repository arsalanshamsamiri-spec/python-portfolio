import os, sys; os.environ["OMP_NUM_THREADS"]="1"
import grid_run as G, numpy as np
f0 = float(sys.argv[1]); scale = float(sys.argv[2])
mot = dict(card_amp_um=50*scale, resp_amp_um=30*scale, drift_sd_mm_s=0.2*scale)
G.run(f0, 500.0, nimg=12, seed=77, motion=mot, tag=f"f{f0}_prf500_mot{scale:g}")
