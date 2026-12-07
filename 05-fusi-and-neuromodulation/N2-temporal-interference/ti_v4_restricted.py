"""N2 step 5: best TI montage per target restricted to the 16 v4 CAD TI pads (20 mm), 2 pairs, 4 mA total.
Exhaustive search over all disjoint pair-of-pairs x current splits. Compared with the unrestricted 64-electrode optimum."""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from itertools import combinations
from ti_common import *
lf = load_lf("_v4"); S = setup(lf); E = lf["E"].astype(np.float64); names = list(lf["names"])
full = pd.read_csv(f"{DATA}/ti_results.csv")
pairs = list(combinations(range(len(names)), 2))
rows = []; maps = {}
for t, roi in S["rois"].items():
    sub = roi | S["cortex"]; r_s = roi[sub]; c_s = S["cortex"][sub]; L = E[:, sub]
    ev = []
    for i, (a, b) in enumerate(pairs):
        for j, (c, d) in enumerate(pairs):
            if j <= i or len({a, b, c, d}) < 4: continue
            for I1 in (1.5, 2.0, 2.5):
                E1 = I1 * (L[a] - L[b]); E2 = (4 - I1) * (L[c] - L[d])
                tg = np.median(ti_envelope(E1[r_s], E2[r_s])); cp = np.percentile(ti_envelope(E1[c_s], E2[c_s]), 99.9)
                ev.append((tg, cp, a, b, c, d, I1))
    ev = np.array(ev)
    for mode, sel in [("v4_TI_intense", ev[:, 0].argmax()), ("v4_TI_focal", None)]:
        if sel is None:
            ok = ev[:, 0] >= 0.5 * ev[:, 0].max(); sel = np.where(ok)[0][(ev[ok, 0] / ev[ok, 1]).argmax()]
        tg, cp, a, b, c, d, I1 = ev[sel]; a, b, c, d = map(int, (a, b, c, d))
        E1 = I1 * (E[a] - E[b]); E2 = (4 - I1) * (E[c] - E[d]); am = ti_envelope(E1, E2)
        tg = float(np.median(am[roi])); cp = float(np.percentile(am[S["cortex"]], 99.9))
        car = np.linalg.norm(E1, axis=1) + np.linalg.norm(E2, axis=1)
        ref = full[(full.target == t) & (full["mode"] == mode.replace("v4_", ""))].iloc[0]
        rows.append(dict(target=t, mode=mode, groupA=json.dumps([[names[a], names[b], I1]]), groupB=json.dumps([[names[c], names[d], 4 - I1]]),
                         target_Vm=tg, cortex999_Vm=cp, ratio=tg / cp, focality_cm3=float((am >= 0.5 * tg).sum() * 8e-3),
                         carrier_cortex999_Vm=float(np.percentile(car[S["cortex"]], 99.9)),
                         unrestricted_target_Vm=ref.target_Vm, unrestricted_ratio=ref.ratio,
                         ratio_vs_unrestricted_pct=100 * (tg / cp) / ref.ratio, target_vs_unrestricted_pct=100 * tg / ref.target_Vm))
        maps[f"{t}__{mode}"] = am.astype(np.float32)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(f"{DATA}/ti_v4_restricted.csv", index=False)
np.savez_compressed(f"{DATA}/ti_v4_maps.npz", **maps)
