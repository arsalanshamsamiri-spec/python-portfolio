"""N1 fix for shallow cortical targets: fire only the elements whose beams get through the skull well.
For each target, try transmission thresholds and keep the element set that needs the least total
acoustic power for the same focal pressure (power ~ n_on / G^2). Writes pose_XXs.npz + targets_sub.csv."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd
from n1_common import OUT
from n1_ray import field, drive_phases
KW_CAL = 0.74
df = pd.read_csv(OUT / "targets_raw.csv")
ids = [int(x) for x in sys.argv[1:]]
rows = []
for ti in ids:
    z = dict(np.load(OUT / f"pose_{ti:02d}.npz"))
    el, nr, A, tau, T = z["el"], z["nr"], z["A"], z["tau"], z["T"]
    best = None
    for thr in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        on = A >= max(thr * A.max(), 1e-9)
        G = np.abs(field(el[on], nr[on], drive_phases(el, T, tau)[on], A[on], tau[on], T, T[None]))[0]
        cost = on.sum() / G ** 2
        print(ti, thr, on.sum(), round(G, 1), round(cost * 1e3, 3))
        if best is None or cost < best[0]:
            best = (cost, thr, on, G)
    cost, thr, on, G = best
    A2 = np.where(on, A, 0.0)
    T_ = T; loc = z["loc"].astype(float)
    from n1_targets import rot_z_to
    pts = T + loc @ rot_z_to(z["ax"]).T
    pc = np.abs(field(el[on], nr[on], drive_phases(el, T, tau)[on], A[on], tau[on], T, pts))
    z["A"] = A2; z["pc"] = pc.astype(np.float32)
    np.savez_compressed(OUT / f"pose_{ti:02d}s.npz", **z)
    r = df[df.i == ti].iloc[0].to_dict()
    r["gain_corrected_sub"] = round(G, 1); r["n_active_sub"] = int(on.sum()); r["thr_sub"] = thr
    r["p0_need_corr_MPa"] = round(r["p_need_MPa"] / (G * KW_CAL), 4)
    rows.append(r)
    print("BEST", ti, r["target"], thr, on.sum(), G, r["p0_need_corr_MPa"], flush=True)
pd.DataFrame(rows).to_csv(OUT / "targets_sub.csv", index=False)
