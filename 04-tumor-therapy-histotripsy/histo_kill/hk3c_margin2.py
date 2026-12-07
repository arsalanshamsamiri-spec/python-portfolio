"""Step 4c: 3 cm tumour with a 2x dose margin (instead of 1.5x) for the feedback scenarios."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import hk_common as H
import hk3_montecarlo as M
rows = []
for mod in ("intrinsic", "nanodroplet"):
    for scen in ("naive_feedback", "echo_learned", "echo_0p5mm", "ct_time_reversal"):
        r = M.run(mod, 30, scen, 40, seed=21, ppl_factor=2.0); rows += r
        t = np.array([x["time_min"] for x in r], float)
        print(mod, scen, "Pc", np.mean([x["complete_gtv_kill"] for x in r]), "GTV", round(np.mean([x["gtv_destroyed_pct"] for x in r]), 2),
              "abort", np.mean([x["aborted"] for x in r]), "beyond2", round(np.mean([x["healthy_destroyed_beyond2mm_mL"] for x in r]), 3),
              "t_med", np.nanmedian(t), flush=True)
H.A.write_csv(H.OUT / "mc_margin2_3cm.csv", rows)
