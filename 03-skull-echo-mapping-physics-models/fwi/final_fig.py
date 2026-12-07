import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, "fwi")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import m
from model import Curves
df = pd.read_csv("fwi/inv_valA_gpueval.csv")
d = np.load("fwi/inv_valA.npz", allow_pickle=True)
M = Curves("cpu", 3)
est = M.layers64(torch.tensor(d["theta"], dtype=torch.float32), m.ELEM_COLS)
np.savez("fwi/val_outer.npz", names=d["names"], outer_depth_mm=est[:, :, 0] + est[:, :, 1], skin_depth_mm=est[:, :, 0],
         bone_equiv_mm=est[:, :, 3], elem_cols=m.ELEM_COLS,
         note="per-element depth below array face (mm) of the FWI outer bone surface / skin; bone_equiv is NOT reliable")
print(df.round(3).to_string())
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw=dict(width_ratios=[2, 1]))
x = np.arange(len(df)); w = 0.27
for k, (col, lab, c) in enumerate([("naive", "naive (skull ignored)", "#888888"), ("fwi", "FWI skull model", "#d0632b"), ("curves_true", "same model, TRUE curves", "#3a7bd5")]):
    ax[0].bar(x + (k - 1) * w, df[col], w, label=f"{lab}: mean {df[col].mean():.2f}", color=c)
ax[0].set_xticks(x); ax[0].set_xticklabels(df.slice, rotation=40, fontsize=10)
ax[0].set_ylabel("focusing efficiency vs oracle TR (1 = CT-perfect)", fontsize=11); ax[0].set_ylim(0, 1.05)
ax[0].legend(fontsize=10, loc="lower right"); ax[0].set_title("Validation focusing (GPU reciprocity estimate): FWI loses to naive", fontsize=12)
ax[1].bar(x - 0.2, df.mae_outer_init, 0.4, label=f"echo picks: {df.mae_outer_init.mean():.2f} mm", color="#9db7e0")
ax[1].bar(x + 0.2, df.mae_outer_fwi, 0.4, label=f"after FWI: {df.mae_outer_fwi.mean():.2f} mm", color="#d0632b")
ax[1].set_xticks(x); ax[1].set_xticklabels(df.slice, rotation=40, fontsize=9); ax[1].set_ylabel("outer bone surface error (mm, MAE)", fontsize=11)
ax[1].legend(fontsize=10); ax[1].set_title("...but FWI does find the outer skull surface", fontsize=12)
fig.tight_layout(); fig.savefig("fwi/fwi_summary.png", dpi=120); print("saved")
