"""validation focusing estimate (0 sims, reciprocity with GPU-cached H_true) for the classic_helm val phases"""
import sys, numpy as np
sys.path.insert(0, "fwi")
from common import *
import evalgpu as EG
P = dict(np.load("classic/val_phases.npz"))
rows = []
for k, ph in P.items():
    i = k.split("__val__")[1]; z, a = map(int, i[1:].split("_")); n = slice_name(z, a)
    f = HERE / f"fwi/cache/H_{n}.npy"
    if not f.exists(): continue
    H = np.load(f); o = load(i)["oracle"]
    rows.append((i, EG.at_target_pct(H, m.naive_phases()), EG.at_target_pct(H, ph), EG.at_target_pct(H, o)))
    print("%-9s naive %5.1f  classic_helm %5.1f  oracle %5.1f" % rows[-1])
r = np.array([x[1:] for x in rows]); print("mean", r.mean(0).round(1), "beats naive", (r[:, 1] > r[:, 0]).sum(), "/", len(r))
