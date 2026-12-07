"""Combine A02 3D runs (centre/edge/deep) into CSVs + figures for the a02_skull3d deliverable."""
import csv, glob, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.environ.get("A02DIR", "/home/user/work/runs/a02_skull3d")
ABL = os.environ.get("A02ABL", "/home/user/work/sonic-eeg-code/ablate")
FIG = os.path.join(D, "figures"); os.makedirs(FIG, exist_ok=True)
TARGETS = ["centre", "edge", "deep"]
TLAB = {"centre": "Tumour centre", "edge": "Tumour edge\n(15 mm off-centre)", "deep": "Deeper target\n(20 mm deeper)"}
COL = {"water": "#8a8984", "naive": "#eb6834", "time_reversal": "#2a78d6"}
MLAB = {"water": "Water only (no head)", "naive": "Naive delays", "time_reversal": "Time reversal (skull-corrected)"}
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "axes.spines.top": False,
                     "axes.spines.right": False})

rows = {}
for t in TARGETS:
    f = sorted(glob.glob(os.path.join(D, f"A02_{t}_dx*.csv")))
    if f:
        rows[t] = list(csv.DictReader(open(f[-1])))
all_rows = [r for t in TARGETS if t in rows for r in rows[t]]
if not all_rows:
    raise SystemExit("no results yet")
keys = list(all_rows[0].keys())
with open(os.path.join(D, "A02_full_helmet_3d_all_targets.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(all_rows)
# A08 / A03 read the time_reversal row of results/A02_full_helmet_3d.csv -> tumour centre only
if "centre" in rows:
    for dst in (os.path.join(D, "A02_full_helmet_3d.csv"), os.path.join(ABL, "results", "A02_full_helmet_3d.csv")):
        with open(dst, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows["centre"])

# ---- focus maps: coronal (x-z) and axial (x-y) slices through the target ----
for t in rows:
    S = np.load(sorted(glob.glob(os.path.join(D, f"A02_{t}_dx*_slices.npz")))[-1])
    dx = float(S["dx"]); tg = S["target"]
    T_ = {r["method"]: r for r in rows[t]}
    fig, axs = plt.subplots(2, 3, figsize=(16, 10.5))
    for i, (pl, nm, xl, yl) in enumerate((("y", "coronal", "left-right (mm)", "down-up (mm)"),
                                           ("z", "axial", "left-right (mm)", "back-front (mm)"))):
        lab = S[f"label_{pl}"]
        n0, n1 = lab.shape
        ax_i = (0, 2) if pl == "y" else (0, 1)
        ext = [(-tg[ax_i[0]]) * dx, (n0 - tg[ax_i[0]]) * dx, (-tg[ax_i[1]]) * dx, (n1 - tg[ax_i[1]]) * dx]
        for j, m in enumerate(("water", "naive", "time_reversal")):
            a = axs[i, j]
            p = S[f"{m}_{pl}"]
            im = a.imshow(20 * np.log10(np.maximum(p.T, 1e-4)), origin="lower", extent=ext, cmap="inferno", vmin=-30, vmax=0)
            bone = np.isin(lab, [4, 7, 8]).astype(float)
            if m != "water":
                a.contour(bone.T, levels=[0.5], colors="cyan", linewidths=0.7, extent=ext, origin="lower")
                a.contour((lab > 0).astype(float).T, levels=[0.5], colors="white", linewidths=0.5, extent=ext, origin="lower")
            a.contour((lab == 20).astype(float).T, levels=[0.5], colors="lime", linewidths=1.0, extent=ext, origin="lower")
            a.plot(0, 0, "+", color="white", ms=12, mew=1.5)
            r = T_[m]
            ttl = MLAB[m] if m == "water" else f"{MLAB[m]}\nT = {float(r['transmission_T']):.2f}, miss {float(r['focus_miss_mm']):.1f} mm"
            a.set_title(f"{ttl}" + (f"  ({nm})" if m == "water" else ""))
            a.set_xlabel(xl); a.set_ylabel(yl)
            a.set_xlim(-60, 60); a.set_ylim(-60, 60)
        fig.colorbar(im, ax=axs[i, :], fraction=0.02, label="dB re water focal pressure")
    rt = T_["time_reversal"]; rn = T_["naive"]
    fig.suptitle(f"{TLAB[t].replace(chr(10), ' ')}: skull keeps {100*float(rt['transmission_T']):.0f}% of the focus with time "
                 f"reversal vs {100*float(rn['transmission_T']):.0f}% with naive delays\n"
                 f"(colour = pressure in dB re the no-head focus; cyan = skull, white = scalp surface, green = 30 mm tumour, + = target; 3D k-Wave, 0.75 mm grid)", fontsize=15)
    fig.savefig(os.path.join(FIG, f"A02_focus_maps_{t}.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- bar charts: T, position error, element pressure for 1.2 x 26 MPa ----
tl = [t for t in TARGETS if t in rows]
x = np.arange(len(tl)); w = 0.36
fig, axs = plt.subplots(1, 3, figsize=(18, 6))
specs = (("transmission_T", "Transmission T (focal p / water)", "{:.2f}"),
         ("focus_miss_mm", "Focus position error (mm)", "{:.1f}"),
         ("element_MPa_for_1p2x26", "Element face pressure for 1.2 x 26 MPa (MPa)", "{:.2f}"))
for a, (k, lbl, fmt) in zip(axs, specs):
    for j, m in enumerate(("naive", "time_reversal")):
        v = [float(next(r for r in rows[t] if r["method"] == m)[k]) for t in tl]
        b = a.bar(x + (j - 0.5) * w, v, w * 0.94, color=COL[m], label=MLAB[m])
        for xi, vi in zip(x + (j - 0.5) * w, v):
            a.text(xi, vi, fmt.format(vi), ha="center", va="bottom", fontsize=11, color="#333")
    a.set_xticks(x); a.set_xticklabels([TLAB[t] for t in tl]); a.set_title(lbl)
    a.grid(axis="y", color="#ddd", lw=0.6); a.set_axisbelow(True); a.margins(y=0.12)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
c = next(r for r in rows.get("centre", rows[tl[0]]) if r["method"] == "time_reversal")
c_n = next(r for r in rows.get("centre", rows[tl[0]]) if r["method"] == "naive")
fig.suptitle(f"Skull-corrected (time-reversal) phases beat naive aiming: tumour-centre transmission "
             f"{float(c['transmission_T']):.2f} vs {float(c_n['transmission_T']):.2f}", fontsize=16)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "A02_T_and_error_bars.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("figures written:", os.listdir(FIG))
