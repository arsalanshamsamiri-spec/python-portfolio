import sys
from f1_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for gname, G in GRIDS.items():
    for view in (sys.argv[1:] or VIEWS):
        sl = cut_view(view, G["dx_mm"], G["nx"], G["ny"])
        ns = noskull(sl)
        np.savez_compressed(DATA / f"slice_{gname}_{view}.npz", **{k: v for k, v in sl.items()})
        np.savez_compressed(DATA / f"slice_{gname}_{view}_noskull.npz", **{k: v for k, v in ns.items()})
        cc = sl["label"].shape[1] // 2
        col = sl["label"][:, cc]
        bone = np.isin(col, BONE).sum() * G["dx_mm"]
        soft = np.isin(col, [5, 10]).sum() * G["dx_mm"]
        print(gname, view, "bone on axis %.1f mm, scalp/muscle %.1f mm" % (bone, soft))
        if gname == "hf":
            fig, ax = plt.subplots(1, 2, figsize=(9, 5))
            ext = [-G["ny"] // 2 * G["dx_mm"], G["ny"] // 2 * G["dx_mm"], (G["nx"] - 10) * G["dx_mm"], -10 * G["dx_mm"]]
            ax[0].imshow(sl["c"], extent=ext, cmap="gray"); ax[0].set_title(view + " c")
            ax[1].imshow(ns["c"], extent=ext, cmap="gray"); ax[1].set_title("no skull")
            fig.savefig(OUT / f"chk_{view}.png", dpi=80); plt.close(fig)
