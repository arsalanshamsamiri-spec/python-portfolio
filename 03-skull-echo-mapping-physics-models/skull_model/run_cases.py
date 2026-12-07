"""./run.sh skull_model/run_cases.py <set or comma-list of cases> <comma-list of variants> [worker n_workers]"""
import sys, time; sys.path.insert(0, "skull_model")
from core import *
import cases as CS
cs = CS.get(sys.argv[1]); vs = sys.argv[2].split(",")
w, n = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
for i, c in enumerate(cs):
    if i % n != w: continue
    t0 = time.time(); ti = truth_info(c)
    for v in vs:
        if v in ("", "none"): continue
        h = run_variant(c, v); print(f"{c:12s} {v:22s} pred {predict_pct(c, -np.angle(h)):5.1f}  oracle {ti['oracle_pct']:5.1f}  ({time.time()-t0:.0f}s)", flush=True)
