"""print the oracle-information ladder from the cache: predicted at_target % per case x variant"""
import sys; sys.path.insert(0, "skull_model")
from core import *
import cases as CS, pandas as pd
cs = CS.get(sys.argv[1] if len(sys.argv) > 1 else "sel")
rows = []
for c in cs:
    p = CACHE_SM / f"truth_{c}.npz"
    if not p.exists(): continue
    t = truth_info(c); r = dict(case=c, oracle=float(t["oracle_pct"]), naive=predict_pct(c, m.naive_phases()))
    for f in sorted(CACHE_SM.glob(f"tr_{c}__*.npy")):
        v = f.stem.split("__")[1]
        if v == "oracle": continue
        r[v] = predict_pct(c, -np.angle(np.load(f)))
    rows.append(r)
d = pd.DataFrame(rows).set_index("case").round(1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(d); print(d.mean().round(1).to_string())
