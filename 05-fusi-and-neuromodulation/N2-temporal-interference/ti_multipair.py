"""N2 step 2b: multi-electrode ("multi-pair", mTI) TI optimisation by stochastic hill climbing.
Each frequency group (f1, f2) is a set of up to 8 electrodes (= up to 4 pairs) with currents summing to 0
and fixed injected current (I1 for group A, I2 for group B; I1+I2 = 4 mA as in the 2-pair case).
Start = best 2-pair focal montage. Objective = target median |E_AM| / cortex 99.9th pct, target >= 50% of
the max-intensity 2-pair TI value. Each electrode carries only one frequency.
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from ti_common import *
rng = np.random.default_rng(1)
lf = load_lf(); S = setup(lf); E = lf["E"].astype(np.float64); names = list(lf["names"]); ne = len(names)
df = pd.read_csv(f"{DATA}/ti_results.csv")
MAXE = 8; NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
rows = []; maps = {}
for t, roi in S["rois"].items():
    sub = roi | S["cortex"]; r_s = roi[sub]; c_s = S["cortex"][sub]
    L = E[:, sub]  # (ne, nsub, 3)
    foc = df[(df.target == t) & (df["mode"] == "TI_focal")].iloc[0]
    tint = df[(df.target == t) & (df["mode"] == "TI_intense")].iloc[0].target_Vm
    tmin = 0.5 * tint
    cA = np.zeros(ne); cB = np.zeros(ne)
    (a, b, i1), = json.loads(foc.groupA); (c, d, i2), = json.loads(foc.groupB)
    cA[names.index(a)] = i1; cA[names.index(b)] = -i1; cB[names.index(c)] = i2; cB[names.index(d)] = -i2
    def score(cA, cB):
        E1 = np.tensordot(cA, L, 1); E2 = np.tensordot(cB, L, 1)
        tg = np.median(ti_envelope(E1[r_s], E2[r_s])); cp = np.percentile(ti_envelope(E1[c_s], E2[c_s]), 99.9)
        return tg / cp, tg
    best, tg = score(cA, cB); hist = [best]
    for it in range(NIT):
        nA, nB = cA.copy(), cB.copy()
        g = nA if rng.random() < 0.5 else nB; other = nB if g is nA else nA
        Itot = g[g > 0].sum()
        act = np.flatnonzero(g); free = np.flatnonzero((nA == 0) & (nB == 0))
        sgn = 1 if rng.random() < 0.5 else -1
        src = [e for e in act if np.sign(g[e]) == sgn]
        if not src: continue
        s = rng.choice(src); delta = rng.uniform(0.1, 0.6) * abs(g[s])
        if rng.random() < 0.5 and len(act) < MAXE and len(free):
            dst = rng.choice(free)       # recruit new electrode
        else:
            same = [e for e in act if np.sign(g[e]) == sgn and e != s]
            if not same: continue
            dst = rng.choice(same)       # shift current between same-sign electrodes
        g[s] -= sgn * delta; g[dst] += sgn * delta
        g[np.abs(g) < 0.05] = 0
        if abs(g.sum()) > 1e-9 or abs(g[g > 0].sum() - Itot) > 1e-6: continue
        sc, tgn = score(nA, nB)
        if tgn >= tmin and sc > best:
            best, tg, cA, cB = sc, tgn, nA, nB
        hist.append(best)
    E1 = np.tensordot(cA, E, 1); E2 = np.tensordot(cB, E, 1); am = ti_envelope(E1, E2)
    tgt = float(np.median(am[roi])); cpk = float(np.percentile(am[S["cortex"]], 99.9))
    carrier = np.linalg.norm(E1, axis=1) + np.linalg.norm(E2, axis=1)
    gA = [(names[e], round(float(cA[e]), 2)) for e in np.flatnonzero(cA)]
    gB = [(names[e], round(float(cB[e]), 2)) for e in np.flatnonzero(cB)]
    rows.append(dict(target=t, mode="TI_multielectrode", electrodesA=json.dumps(gA), electrodesB=json.dumps(gB),
                     n_electrodes=len(gA) + len(gB), target_Vm=tgt, cortex999_Vm=cpk, ratio=tgt / cpk,
                     focality_cm3=float((am >= 0.5 * tgt).sum() * 8e-3), carrier_cortex999_Vm=float(np.percentile(carrier[S["cortex"]], 99.9)),
                     start_ratio=hist[0], max_abs_electrode_mA=float(max(np.abs(cA).max(), np.abs(cB).max()))))
    maps[t] = am.astype(np.float32)
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{DATA}/ti_multielectrode.csv", index=False)
np.savez_compressed(f"{DATA}/ti_multielectrode_maps.npz", **maps)
