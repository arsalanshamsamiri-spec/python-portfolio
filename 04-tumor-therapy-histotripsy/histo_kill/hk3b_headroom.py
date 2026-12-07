"""Step 4b: drive headroom. The fastest intrinsic plan (overdrive 1.6) leaves little room under the 1 MPa element
limit, so a skull that is worse than expected makes the controller abort. Re-run the 3 cm Monte Carlo with
lower planned overdrive (more headroom, slower) to show the trade-off."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import hk_common as H
import hk3_montecarlo as M

rows = []
for od in (1.2, 1.4, 1.6):
    M.best["intrinsic"] = dict(M.best["intrinsic"], overdrive=od)
    for scen in ("naive_feedback", "echo_learned", "echo_0p5mm", "ct_time_reversal"):
        r = M.run("intrinsic", 30, scen, 40, seed=11)
        for x in r: x["overdrive"] = od
        rows += r
        t = np.array([x["time_min"] for x in r], float)
        print(od, scen, "Pcomplete", np.mean([x["complete_gtv_kill"] for x in r]), "abort", np.mean([x["aborted"] for x in r]),
              "GTV", round(np.mean([x["gtv_destroyed_pct"] for x in r]), 2), "t_med", np.nanmedian(t), flush=True)
H.A.write_csv(H.OUT / "mc_headroom_3cm.csv", rows)
