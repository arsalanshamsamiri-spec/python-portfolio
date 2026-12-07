"""Step 6b: scalp heating for the full-cap EEG TTFields pattern if the helmet's temperature-controlled
coupling water cools the scalp (h = 200 W/m2/K, assumption for flowing water over a thin gel/membrane layer)
compared with still air (10 W/m2/K). Uses the fields saved by s06."""
import json, numpy as np, fd_core as F
from pathlib import Path
D = Path(__file__).parent; LF = D / "lf"
z = np.load(LF / "model_eeg.npz"); lab = z["lab"]; gel = z["gel"]
E = np.load(LF / "eeg_full_E.npy").astype(np.float64)
sig = F.conductivity(lab, gel)
Q = sig * (np.sum(E[0] ** 2, -1) + np.sum(E[1] ** 2, -1)) / 2; Q[gel] = 0
out = {}
for h in (10.0, 50.0, 200.0):
    dT = F.pennes_dT(lab, gel, Q, h_conv=h); sc = lab == 5
    out[f"h={h:g}"] = dict(scalp_dT_p999=float(np.percentile(dT[sc], 99.9)), scalp_dT_max=float(dT[sc].max()),
                         brain_dT_max=float(dT[np.isin(lab, [1, 2, 20, 21])].max()))
    print(h, out[f"h={h:g}"], flush=True)
json.dump(out, open(D / "cooled_heating.json", "w"), indent=1)
