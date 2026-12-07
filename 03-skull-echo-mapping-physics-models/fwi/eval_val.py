"""GPU-only (free) evaluation of an inversion run on its slices: thickness error + focusing efficiency by reciprocity."""
import sys, os, numpy as np, torch
sys.path.insert(0, "fwi")
os.environ.setdefault("NC", "3")
from common import *
import evalgpu as EG, tr
from model import Curves
import invert as I
f = sys.argv[1]
d = dict(np.load(f, allow_pickle=True)); names = list(d["names"])
tt = lambda x: torch.tensor(x, dtype=torch.float32, device="mps")
d["est"] = I.est64(tt(d["theta"])); d["est0"] = I.est64(tt(d["theta0"]))
zs = [(int(n[1:4]), int(n[6:])) for n in names]
H = EG.H_true(list(zip(names, zs)))
M = I.M
th_true = np.stack([I.theta_from_truth(get_slice(*z)[:NXC]) for z in zs])
def layered_ph(est):
    out = []
    for e in est:
        full = np.stack([np.interp(np.arange(NY), m.ELEM_COLS, e[:, k]) for k in (0, 1, 3)], 1)
        ce, re, ae, _ = m.layered_medium(full[:, 0], full[:, 1], full[:, 2]); out.append((ce, re, ae))
    ph = []
    for k in range(0, len(out), 4):
        ch = out[k:k + 4]; ph.append(-np.angle(tr.transfer(*[EG.T([x[j] for x in ch]) for j in range(3)])))
    return np.concatenate(ph)
P = {"naive": np.stack([m.naive_phases()] * len(names)),
     "curves_true": EG.phases_from_theta(th_true, M),
     "fwi_init": EG.phases_from_theta(d["theta0"], M),
     "fwi": EG.phases_from_theta(d["theta"], M),
     "fwi_layered": layered_ph(d["est"])}
truth = np.stack([m.true_layers(get_slice(*z)) for z in zs])
rows = []
for i, n in enumerate(names):
    r = dict(slice=n)
    for k, ph in P.items(): r[k] = EG.eff(H[i], ph[i])
    r["mae_eq_fwi"] = np.abs(d["est"][i][:, 3] - truth[i][:, 3]).mean(); r["mae_eq_init"] = np.abs(d["est0"][i][:, 3] - truth[i][:, 3]).mean()
    r["bias_eq_fwi"] = (d["est"][i][:, 3] - truth[i][:, 3]).mean()
    r["mae_outer_fwi"] = np.abs(d["est"][i][:, 0] + d["est"][i][:, 1] - truth[i][:, 0] - truth[i][:, 1]).mean()
    r["mae_outer_init"] = np.abs(d["est0"][i][:, 0] + d["est0"][i][:, 1] - truth[i][:, 0] - truth[i][:, 1]).mean()
    rows.append(r)
import pandas as pd
df = pd.DataFrame(rows); pd.set_option("display.width", 250); print(df.round(3)); print(df.mean(numeric_only=True).round(3))
df.to_csv(f.replace(".npz", "_gpueval.csv"), index=False)
np.savez(f.replace(".npz", "_phases.npz"), **{k: v for k, v in P.items()})
