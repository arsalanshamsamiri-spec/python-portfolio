"""N2 step 5b: does adding 6 pads (TP7, P8, FCz, FC6, O1, T7) to the v4 16-pad set recover the
unrestricted optimum? ROI-mean screening of all disjoint pair-of-pairs, then full evaluation of top 2500."""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from itertools import combinations
from ti_common import *
lf = load_lf("_v4plus"); S = setup(lf); E = lf["E"].astype(np.float64); names = list(lf["names"])
full = pd.read_csv(f"{DATA}/ti_results.csv"); v4 = pd.read_csv(f"{DATA}/ti_v4_restricted.csv")
pairs = np.array(list(combinations(range(len(names)), 2))); P = len(pairs)
rows = []
for t in ["hippocampus", "putamen", "thalamus", "amygdala"]:
    roi = S["rois"][t]; sub = roi | S["cortex"]; r_s = roi[sub]; c_s = S["cortex"][sub]; L = E[:, sub]
    Fp = E[pairs[:, 0]][:, roi].mean(1) - E[pairs[:, 1]][:, roi].mean(1)
    cand = []
    for I1 in (1.5, 2.0, 2.5):
        for i in range(P):
            a, b = pairs[i]; j = np.arange(i + 1, P)
            j = j[~np.isin(pairs[j, 0], [a, b]) & ~np.isin(pairs[j, 1], [a, b])]
            am = ti_envelope(np.broadcast_to(I1 * Fp[i], (len(j), 3)), (4 - I1) * Fp[j])
            for k in np.argsort(am)[-8:]: cand.append((am[k], i, j[k], I1))
    cand.sort(key=lambda c: -c[0]); ev = []
    for _, i, j, I1 in cand[:2500]:
        (a, b), (c, d) = pairs[i], pairs[j]
        E1 = I1 * (L[a] - L[b]); E2 = (4 - I1) * (L[c] - L[d])
        ev.append((np.median(ti_envelope(E1[r_s], E2[r_s])), np.percentile(ti_envelope(E1[c_s], E2[c_s]), 99.9), a, b, c, d, I1))
    ev = np.array(ev); ok = ev[:, 0] >= 0.5 * ev[:, 0].max(); k = np.where(ok)[0][(ev[ok, 0] / ev[ok, 1]).argmax()]
    tg, cp, a, b, c, d, I1 = ev[k]; a, b, c, d = map(int, (a, b, c, d))
    ref = full[(full.target == t) & (full["mode"] == "TI_focal")].iloc[0]
    r4 = v4[(v4.target == t) & (v4["mode"] == "v4_TI_focal")].iloc[0]
    rows.append(dict(target=t, groupA=json.dumps([[names[a], names[b], I1]]), groupB=json.dumps([[names[c], names[d], 4 - I1]]),
                     target_Vm=tg, ratio=tg / cp, v4_ratio=r4.ratio, unrestricted_ratio=ref.ratio, v4_target_Vm=r4.target_Vm, unrestricted_target_Vm=ref.target_Vm))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{DATA}/ti_v4plus.csv", index=False)
