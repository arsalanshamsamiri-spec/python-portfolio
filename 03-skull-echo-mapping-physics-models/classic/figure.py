"""Summary figure: migrated echo image of 3 TEST slices with picked skull surfaces vs truth, plus the per-slice focusing bar chart."""
import sys
sys.path.insert(0, "classic")
from migrate import *
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = dict(np.load(CH / "test_estimates.npz")); CB = float(R["bone_speed_model"])
SHOW = sys.argv[1:] or ["z125_a+000", "z140_a+025", "z147_a-020"]
fig = plt.figure(figsize=(18, 10))
for k, n in enumerate(SHOW):
    ax = fig.add_subplot(2, 3, k + 1)
    I1 = R[f"{n}__I1"].astype(float); I2 = R[f"{n}__I2"].astype(float); zo = R[f"{n}__zo_cols_mm"]
    # stitch: water-speed image above the outer surface, bone-speed image below it (depth converted to mm of bone)
    img = I1 / (np.abs(I1).max() + 1e-30)
    I2n = I2 / (np.abs(I2).max() + 1e-30)
    for c in range(len(XI)):
        below = Z1 > zo[c]
        img[below, c] = np.interp(Z1[below] - zo[c], ZB, I2n[:, c], right=0) * 2.0
    ax.imshow(img, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto", extent=[XI[0], XI[-1], Z1[-1], Z1[0]])
    t = R[f"{n}__truth"]; d0, d1, d2 = R[f"{n}__d0"], R[f"{n}__d1"], R[f"{n}__d2_geom"]
    zo_e = d0 + d1 * CW / CS                      # outer surface in the image's depth scale
    ax.plot(XE, t[:, 0] + t[:, 1] * CW / CS, "k-", lw=2.2, label="true outer bone surface")
    ax.plot(XE, t[:, 0] + t[:, 1] * CW / CS + t[:, 3] * CB / 2800, "k--", lw=2.2, label="true inner surface (travel-time equiv.)")
    ax.plot(XE, zo_e, "-", color="#2ca02c", lw=1.6, label="echo pick: outer")
    ax.plot(XE, zo_e + d2, "--", color="#ff7f0e", lw=1.8, label="echo pick: inner")
    mae = np.abs(R[f"{n}__d2_equiv"] - t[:, 3]).mean()
    ax.set_title(f"{n}: bone thickness error {mae:.1f} mm", fontsize=13)
    ax.set_ylim(min(35, (t[:, 0] + t[:, 1] + t[:, 3]).max() + 8), max(0, (t[:, 0]).min() - 4))
    ax.set_xlabel("lateral position (mm)", fontsize=12); ax.set_ylabel("depth below array (mm, image scale)", fontsize=12)
    if k == 0: ax.legend(fontsize=9, loc="lower left")
d = pd.read_csv(RESULTS / "classic_test.csv"); b = pd.read_csv(RESULTS / "baselines.csv")
ax = fig.add_subplot(2, 1, 2)
sl = [slice_name(z, a) for z, a in TEST]; x = np.arange(len(sl)); w = 0.2
series = [("naive", b, "#9e9e9e"), ("classic_helm", d, "#ff7f0e"), ("classic_TR", d, "#d62728"), ("ct", b, "#1f77b4")]
series = [s for s in series if (s[1].method == s[0]).any()]
for j, (meth, src, col) in enumerate(series):
    v = [src[(src.slice == s) & (src.method == meth)].at_target_pct.mean() for s in sl]
    lab = {"naive": "naive (skull ignored)", "classic_helm": "echo map + Helmholtz (0 sims)", "classic_TR": "echo map + k-Wave TR",
           "ct": "CT skull model"}[meth]
    ax.bar(x + (j - (len(series) - 1) / 2) * w, v, w, color=col, label=f"{lab}: mean {np.nanmean(v):.1f}%")
ax.set_xticks(x); ax.set_xticklabels(sl, rotation=20, fontsize=11)
ax.set_ylabel("pressure at 45 mm target (% of water)", fontsize=12); ax.legend(fontsize=11, ncol=2)
ax.set_title("Held-out occipital slices: focusing with the skull mapped from the helmet's own broadband echoes", fontsize=13)
fig.tight_layout(); fig.savefig(CH / "classic_summary.png", dpi=110)
print("saved")
