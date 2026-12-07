"""sim-free screen: phases of a variant ~ oracle TR phases + (straight-ray phases through variant - through the truth)"""
import sys; sys.path.insert(0, "skull_model")
from core import *
import cases as CS, pandas as pd
cs = CS.get(sys.argv[1]); vs = sys.argv[2].split(",")
rows = []
for c in cs:
    if not (CACHE_SM / f"truth_{c}.npz").exists(): continue
    g = case_grid(c); t = truth_info(c); base = -np.angle(t["H"]); r0 = m.ray_phases(medium(g)[0])
    r = dict(case=c, oracle=float(t["oracle_pct"]))
    for v in vs:
        r[v + "_ray"] = predict_pct(c, base + m.ray_phases(VARIANTS[v](g)[0]) - r0)
        f = CACHE_SM / f"tr_{c}__{v}.npy"
        r[v + "_sim"] = predict_pct(c, -np.angle(np.load(f))) if f.exists() else np.nan
    rows.append(r)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
d = pd.DataFrame(rows).set_index("case").round(1); print(d); print(d.mean().round(1).to_string())
