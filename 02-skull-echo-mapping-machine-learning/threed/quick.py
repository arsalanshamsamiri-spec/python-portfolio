import importlib.util, sys
from pathlib import Path
import numpy as np
TD = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("r", TD / "run3d.py"); r = importlib.util.module_from_spec(s); s.loader.exec_module(r)
for f in sorted(r.CACHE.glob("z*_oracle_A.npy")):
    pos = f.name.split("_oracle")[0]; g = r.get_box(int(pos[1:4]), int(pos[6:])); A = np.load(f)
    lab = g[r.TARGET]
    for k in ["naive", "oracle", "ct", "layered_true", "layered_e05", "layered_e10"]:
        if k == "naive": ph = r.naive_phases()
        elif (r.CACHE / f"{pos}_{k}_A.npy").exists(): ph = -np.angle(np.load(r.CACHE / f"{pos}_{k}_A.npy"))
        else: continue
        print(pos, k, round(r.recip_pct(A, lab, ph), 1), round(r.phase_err_deg(ph, -np.angle(A)), 1))
