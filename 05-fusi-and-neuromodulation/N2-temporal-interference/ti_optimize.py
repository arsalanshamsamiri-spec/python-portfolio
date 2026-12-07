"""N2 step 2: TI montage optimisation (2-pair and multi-pair) for 5 targets, tACS comparison.
Total current 4 mA in every condition (TI: two pairs, I1 + I2 = 4 mA; tACS: same 4 mA).
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from itertools import combinations
from ti_common import *

tag = sys.argv[1] if len(sys.argv) > 1 else ""
lf = load_lf(tag); S = setup(lf)
E = lf["E"].astype(np.float32); names = list(lf["names"]); ne = len(names)
cortex = S["cortex"]; brain_n = len(S["labs"])
ITOT = 4.0
RATIOS = [1.0, 1.5, 2.0, 2.5, 3.0]   # I1 (mA); I2 = 4 - I1
pairs = np.array(list(combinations(range(ne), 2)))
P = len(pairs)
Ec = E[:, cortex]  # (ne, nc, 3)

def p999(x): return float(np.percentile(x, 99.9))

def evaluate(pa, pb, I1, I2, roi, full=False):
    E1 = I1 * (E[pa[0]] - E[pa[1]]); E2 = I2 * (E[pb[0]] - E[pb[1]])
    if not full:
        am_c = ti_envelope(E1[cortex], E2[cortex]); am_t = ti_envelope(E1[roi], E2[roi])
        return float(np.median(am_t)), p999(am_c)
    am = ti_envelope(E1, E2)
    tgt = float(np.median(am[roi])); cpk = p999(am[cortex])
    foc = float((am >= 0.5 * tgt).sum() * 8e-3)  # cm^3 (2 mm voxels)
    carrier = np.linalg.norm(E1, axis=1) + np.linalg.norm(E2, axis=1)  # peak HF field amplitude upper bound
    return dict(target=tgt, cortex999=cpk, ratio=tgt / cpk, focality_cm3=foc,
                carrier_cortex999=p999(carrier[cortex]), carrier_target=float(np.median(carrier[roi])),
                am=am)

results = {}
rows = []
for tname, roi in S["rois"].items():
    t0 = time.time()
    Er = E[:, roi].mean(1)  # (ne,3) ROI-mean field per electrode (vs ref)
    Fp = Er[pairs[:, 0]] - Er[pairs[:, 1]]  # (P,3) per pair, 1 mA
    # --- conventional tACS: single pair at 4 mA, exhaustive (full eval of all 2016 pairs)
    best_t = None; tacs_all = []
    for i, (a, b) in enumerate(pairs):
        F = ITOT * (E[a, roi] - E[b, roi]); tg = float(np.median(np.linalg.norm(F, axis=1)))
        cp = p999(np.linalg.norm(ITOT * (Ec[a] - Ec[b]), axis=1))
        tacs_all.append((tg, cp, i))
    tacs_all = np.array(tacs_all)
    i_int = int(tacs_all[tacs_all[:, 0].argmax(), 2])
    ok = tacs_all[:, 0] >= 0.5 * tacs_all[:, 0].max()
    i_foc = int(tacs_all[ok][(tacs_all[ok, 0] / tacs_all[ok, 1]).argmax(), 2])
    # --- TI screening on ROI-mean vectors: all disjoint pair-of-pairs x current ratios
    cand = []
    for I1 in RATIOS:
        I2 = ITOT - I1
        for i in range(P):
            a, b = pairs[i]
            j = np.arange(P)
            disj = ~np.isin(pairs[:, 0], [a, b]) & ~np.isin(pairs[:, 1], [a, b])
            if I1 == I2: disj &= j > i
            j = j[disj]
            am = ti_envelope(np.broadcast_to(I1 * Fp[i], (len(j), 3)), I2 * Fp[j])
            keep = np.argsort(am)[-12:]
            for k in keep: cand.append((am[k], i, j[k], I1))
    cand.sort(key=lambda c: -c[0])
    cand = cand[:6000]
    # stage 2: cortex-aware evaluation of top candidates
    ev = []
    for am0, i, j, I1 in cand:
        tg, cp = evaluate(pairs[i], pairs[j], I1, ITOT - I1, roi)
        ev.append((tg, cp, i, j, I1))
    ev = np.array(ev)
    k_int = ev[:, 0].argmax()
    ok = ev[:, 0] >= 0.5 * ev[:, 0].max()
    k_foc = np.where(ok)[0][(ev[ok, 0] / ev[ok, 1]).argmax()]
    # stage 3: local search from the 5 best-ratio candidates (swap one electrode or the current split)
    tmin = 0.5 * ev[:, 0].max()
    starts = np.where(ok)[0][np.argsort(-(ev[ok, 0] / ev[ok, 1]))[:5]]
    best_ls = None
    for st in starts:
        _, _, i, j, I1 = ev[st]; m = list(pairs[int(i)]) + list(pairs[int(j)])
        tg, cp = evaluate(m[:2], m[2:], I1, ITOT - I1, roi); cur = tg / cp
        improved = True
        while improved:
            improved = False
            for slot in range(4):
                for e in range(ne):
                    if e in m: continue
                    mm = list(m); mm[slot] = e
                    tg, cp = evaluate(mm[:2], mm[2:], I1, ITOT - I1, roi)
                    if tg >= tmin and tg / cp > cur * 1.001: cur, m, improved = tg / cp, mm, True
            for I1n in RATIOS:
                tg, cp = evaluate(m[:2], m[2:], I1n, ITOT - I1n, roi)
                if tg >= tmin and tg / cp > cur * 1.001: cur, I1, improved = tg / cp, I1n, True
        if best_ls is None or cur > best_ls[0]: best_ls = (cur, m, I1)
    res = {}
    for mode, k in [("TI_intense", k_int), ("TI_focal", k_foc)]:
        _, _, i, j, I1 = ev[k]; i, j = int(i), int(j)
        pa, pb = list(pairs[i]), list(pairs[j])
        if mode == "TI_focal" and best_ls is not None:
            pa, pb, I1 = best_ls[1][:2], best_ls[1][2:], best_ls[2]
        r = evaluate(pa, pb, I1, ITOT - I1, roi, full=True)
        r.update(pairA=[names[pa[0]], names[pa[1]]], pairB=[names[pb[0]], names[pb[1]]],
                 I1=I1, I2=ITOT - I1, groupA=[(names[pa[0]], names[pa[1]], float(I1))],
                 groupB=[(names[pb[0]], names[pb[1]], float(ITOT - I1))])
        res[mode] = r
    for mode, i in [("tACS_intense", i_int), ("tACS_focal", i_foc)]:
        a, b = pairs[i]; F = ITOT * (E[a] - E[b]); n = np.linalg.norm(F, axis=1)
        tg = float(np.median(n[roi])); cp = p999(n[cortex])
        res[mode] = dict(target=tg, cortex999=cp, ratio=tg / cp, focality_cm3=float((n >= 0.5 * tg).sum() * 8e-3),
                         carrier_cortex999=np.nan, carrier_target=np.nan, am=n,
                         pairA=[names[a], names[b]], pairB=["", ""], I1=ITOT, I2=0.0,
                         groupA=[(names[a], names[b], ITOT)], groupB=[])
    # same TI electrodes driven as in-phase tACS (same frequency)
    r = res["TI_focal"]; a1, b1 = [names.index(x) for x in r["pairA"]]; a2, b2 = [names.index(x) for x in r["pairB"]]
    F = r["I1"] * (E[a1] - E[b1]) + r["I2"] * (E[a2] - E[b2]); n = np.linalg.norm(F, axis=1)
    tg = float(np.median(n[roi])); cp = p999(n[cortex])
    res["tACS_sameElectrodes"] = dict(target=tg, cortex999=cp, ratio=tg / cp, focality_cm3=float((n >= 0.5 * tg).sum() * 8e-3),
                                      carrier_cortex999=np.nan, carrier_target=np.nan, am=n,
                                      pairA=r["pairA"], pairB=r["pairB"], I1=r["I1"], I2=r["I2"], groupA=r["groupA"], groupB=r["groupB"])
    # --- multi-pair TI (greedy): add pairs to frequency group A or B, total current fixed at 4 mA
    pool = np.argsort(-np.linalg.norm(Fp, axis=1))[:150]
    gA = [tuple(names.index(x) for x in res["TI_focal"]["pairA"])]
    gB = [tuple(names.index(x) for x in res["TI_focal"]["pairB"])]
    def field(group, Itot):
        F = np.zeros_like(E[0]); w = Itot / len(group)
        for a, b in group: F += w * (E[a] - E[b])
        return F
    I1m = res["TI_focal"]["I1"]
    sub = roi | cortex; r_s = roi[sub]; c_s = cortex[sub]; Es = E[:, sub]
    def field_s(group, Itot):
        F = np.zeros_like(Es[0]); w = Itot / len(group)
        for a, b in group: F += w * (Es[a] - Es[b])
        return F
    def score(gA, gB):
        E1, E2 = field_s(gA, I1m), field_s(gB, ITOT - I1m)
        am_t = ti_envelope(E1[r_s], E2[r_s]); am_c = ti_envelope(E1[c_s], E2[c_s])
        return float(np.median(am_t)) / p999(am_c), float(np.median(am_t))
    best, tg0 = score(gA, gB)
    hist = [(len(gA) + len(gB), best, tg0)]
    while len(gA) + len(gB) < 8:
        trial = None
        for p in pool:
            pr = tuple(pairs[p])
            used = {e for g in gA + gB for e in g}
            if pr[0] in used or pr[1] in used: continue  # each electrode carries one frequency
            for sgn in (pr, pr[::-1]):
                for which in "AB":
                    nA = gA + [sgn] if which == "A" else gA; nB = gB + [sgn] if which == "B" else gB
                    s, tg = score(nA, nB)
                    if tg < 0.5 * res["TI_intense"]["target"]: continue
                    if trial is None or s > trial[0]: trial = (s, tg, nA, nB)
        if trial is None or trial[0] <= best * 1.01: break
        best, tg0, gA, gB = trial; hist.append((len(gA) + len(gB), best, tg0))
    E1, E2 = field(gA, I1m), field(gB, ITOT - I1m); am = ti_envelope(E1, E2)
    tg = float(np.median(am[roi])); cp = p999(am[cortex]); carrier = np.linalg.norm(E1, axis=1) + np.linalg.norm(E2, axis=1)
    res["TI_multipair"] = dict(target=tg, cortex999=cp, ratio=tg / cp, focality_cm3=float((am >= 0.5 * tg).sum() * 8e-3),
                               carrier_cortex999=p999(carrier[cortex]), carrier_target=float(np.median(carrier[roi])), am=am,
                               pairA=["+".join(f"{names[a]}-{names[b]}" for a, b in gA), ""], pairB=["+".join(f"{names[a]}-{names[b]}" for a, b in gB), ""],
                               I1=I1m, I2=ITOT - I1m,
                               groupA=[(names[a], names[b], I1m / len(gA)) for a, b in gA],
                               groupB=[(names[a], names[b], (ITOT - I1m) / len(gB)) for a, b in gB], greedy_history=hist)
    results[tname] = res
    for mode, r in res.items():
        rows.append(dict(target=tname, mode=mode, groupA=json.dumps(r["groupA"]), groupB=json.dumps(r["groupB"]),
                         I1_mA=r["I1"], I2_mA=r["I2"], target_Vm=r["target"], cortex999_Vm=r["cortex999"], ratio=r["ratio"],
                         focality_cm3=r["focality_cm3"], carrier_cortex999_Vm=r["carrier_cortex999"], carrier_target_Vm=r["carrier_target"]))
        print(f"{tname:12s} {mode:20s} tgt {r['target']:.3f} V/m  ctx {r['cortex999']:.3f}  ratio {r['ratio']:.2f}  foc {r['focality_cm3']:.0f} cm3  carrier_ctx {r['carrier_cortex999']:.2f}  A={r['groupA']} B={r['groupB']}", flush=True)
    print(tname, "done in", round(time.time() - t0), "s", flush=True)

import pandas as pd
pd.DataFrame(rows).to_csv(f"{DATA}/ti_results{tag}.csv", index=False)
np.savez_compressed(f"{DATA}/ti_maps{tag}.npz", **{f"{t}__{m}": r["am"].astype(np.float32) for t, res in results.items() for m, r in res.items()})
print("saved")
