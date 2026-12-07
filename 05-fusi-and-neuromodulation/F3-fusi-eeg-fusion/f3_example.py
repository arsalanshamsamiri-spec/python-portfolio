import os, sys
os.environ["EXAMPLE"] = "1"
sys.argv = ["x", "0"]
import numpy as np
import f3_localization as FL
from f3_common import NAMES
tr = [(NAMES.index(n), -1) for n in ["L_M1", "L_angular", "R_S1", "LDLPFC_BA46", "L_V1", "R_A1"]]
rng = np.random.default_rng(555)
X, evs = FL.run_batch(tr, rng)
rows = FL.analyse(X, evs, tr, np.random.default_rng(1), "contrast")
for r in rows: print(r["target"], r["fus_detect"], round(r["err_fus"], 1), round(r["err_eeg"], 1), round(r["err_joint"], 1), round(r["fast_eeg"], 2), round(r["fast_joint"], 2), round(r["slow_fus"], 2))
