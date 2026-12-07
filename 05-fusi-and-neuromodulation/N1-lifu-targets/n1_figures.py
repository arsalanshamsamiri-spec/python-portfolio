"""N1 figures + final table (targets_lifu.csv)."""
import os, json, glob
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from n1_common import *

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 100})
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
GOOD, WARN, CRIT, GREY = "#0ca30c", "#fab219", "#d03b3b", "#8a8986"
VCOL = {"GO": GOOD, "GO (elongated focus)": WARN, "GO (reduce duty)": "#ec835a", "NO-GO": CRIT}
P0_MAX_LP = 0.30   # MPa element surface pressure for long pulses (assumption; see NOTES)

df = pd.read_csv(OUT / "targets_raw.csv")
th = pd.read_csv(OUT / "thermal.csv")
thp = pd.read_csv(OUT / "thermal_pess.csv")
# targets re-run with transmission-based element selection (n1_subaperture.py): replace their rows
if (OUT / "thermal_sub.csv").exists():
    sub = pd.read_csv(OUT / "targets_sub.csv").set_index("i")
    for c_ in ("p0_need_corr_MPa",):
        df.loc[df.i.isin(sub.index), c_] = df.loc[df.i.isin(sub.index), "i"].map(sub[c_])
    df.loc[df.i.isin(sub.index), "n_active"] = df.loc[df.i.isin(sub.index), "i"].map(sub["n_active_sub"])
    df.loc[df.i.isin(sub.index), "gain_corrected"] = df.loc[df.i.isin(sub.index), "i"].map(sub["gain_corrected_sub"])
    df["gain_corrected_cal"] = (df["gain_corrected"] * 0.74).round(1)
    df["corr_over_naive"] = (df["gain_corrected"] / df["gain_naive_at_target"]).round(2)
    df["element_selection"] = np.where(df.i.isin(sub.index), "transmission >= 0.2-0.4 x max", "all with A>0")
    ts, tps = pd.read_csv(OUT / "thermal_sub.csv"), pd.read_csv(OUT / "thermal_pess_sub.csv")
    th = pd.concat([th[~th.i.isin(ts.i)], ts]).sort_values("i")
    thp = pd.concat([thp[~thp.i.isin(tps.i)], tps]).sort_values("i")
thp = thp[["i", "dT_skull_C", "dT_scalp_C", "dT_brain_max_C", "CEM43_skull_min", "CEM43_brain_min", "CEM43_scalp_min", "CEM43_focus_min", "p0_used_MPa", "isppa_max_thermal_Wcm2"]]
thp.columns = ["i"] + [c + "_pess" for c in thp.columns[1:]]
th = th.merge(thp, on="i")
mc = pd.read_csv(OUT / "montecarlo.csv")
d = df.merge(th.drop(columns=["target"]), on="i").merge(mc.drop(columns=["target", "gain_water"]), on="i")


def verdict(r):
    # judged on the PESSIMISTIC thermal case (bone 15 dB/cm, all absorbed, drive raised to compensate)
    worst = max(r.dT_skull_C_pess, r.dT_scalp_C_pess, r.dT_brain_max_C_pess)
    if r.p0_used_MPa_pess > P0_MAX_LP or r.MI > 1.9:
        return "NO-GO"
    cem_ok = r.CEM43_brain_min_pess <= 2 and r.CEM43_skull_min_pess <= 16 and r.CEM43_scalp_min_pess <= 21 and r.CEM43_focus_min_pess <= 2
    if not (worst <= 2.0 and cem_ok):
        return "GO (reduce duty)"
    if r.fwhm_ax_corr_mm > 8:
        return "GO (elongated focus)"
    return "GO"


d["verdict"] = d.apply(verdict, axis=1)
d["isppa_max_MI_Wcm2"] = round((1.9 * np.sqrt(0.5) * 1e6) ** 2 / (2 * 1046 * 1546) / 1e4, 1)
d["isppa_achievable_Wcm2"] = np.minimum(d["isppa_max_MI_Wcm2"], d["isppa_max_thermal_Wcm2_pess"]).round(1)
d["ispta_Wcm2"] = (d["isppa_target"] * d["duty_eff"]).round(3)
d["focal_p_max_hw_MPa"] = (d["gain_corrected_cal"] * P0_MAX_LP).round(1)
cols = ["i", "target", "condition", "element_selection", "mni_x", "mni_y", "mni_z", "coord_source", "ernie_x", "ernie_y", "ernie_z",
        "mean_brain_path_mm", "axis_tilt_deg", "positioner_off_mm", "n_active", "mean_bone_path_mm", "mean_transmission",
        "gain_water", "gain_naive_at_target", "gain_naive_peak", "gain_corrected", "gain_corrected_cal", "corr_over_naive",
        "shift_naive_mm", "shift_corrected_mm", "fwhm_lat_corr_mm", "fwhm_ax_corr_mm",
        "dose_family", "dose_ref", "isppa_target", "duty_eff", "ispta_Wcm2", "p_need_MPa", "MI",
        "p0_need_corr_MPa", "p0_need_naive_MPa", "focal_p_max_hw_MPa", "isppa_achievable_Wcm2",
        "dT_skull_C", "dT_scalp_C", "dT_brain_max_C", "CEM43_skull_min", "CEM43_brain_min",
        "p0_used_MPa_pess", "dT_skull_C_pess", "dT_scalp_C_pess", "dT_brain_max_C_pess", "CEM43_skull_min_pess",
        "perfect map median", "CT-grade map median", "echo map 0.5 mm median", "echo map 1.2 mm (Day 14) median", "naive median",
        "CT-grade map / naive median", "echo map 0.5 mm / naive median", "echo map 1.2 mm (Day 14) / naive median",
        "echo map 0.5 mm P(>=1.5x naive)", "verdict"]
T = d[cols].copy()
T.to_csv(OUT / "targets_lifu.csv", index=False)

# ------------------------------------------------------------------ fig 1: brain with targets
lab, aff = load_ernie()
brain = np.isin(lab, [1, 2])
fig, axs = plt.subplots(1, 3, figsize=(16, 6.2))
views = [("Top view (axial)", 2, 0, 1, "left-right (mm)", "back-front (mm)"),
         ("Side view (sagittal)", 0, 1, 2, "back-front (mm)", "bottom-top (mm)"),
         ("Front view (coronal)", 1, 0, 2, "left-right (mm)", "bottom-top (mm)")]
o = aff[:3, 3]
for ax, (ttl, proj, h, v, xl, yl) in zip(axs, views):
    m = brain.sum(proj).astype(float)
    m = m / m.max()
    ext = [o[h], o[h] + lab.shape[h], o[v], o[v] + lab.shape[v]]
    img = m.T if h < v else m
    ax.imshow(np.where(img > 0, 0.35 + 0.5 * img, np.nan), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1.4)
    for _, r in d.iterrows():
        xyz = (r.ernie_x, r.ernie_y, r.ernie_z)
        ax.scatter(xyz[h], xyz[v], s=70, color=VCOL[r.verdict], edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_title(ttl); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_aspect("equal")
    bb = np.nonzero(img > 0)
    ax.set_xlim(ext[0] + bb[1].min() - 5, ext[0] + bb[1].max() + 5); ax.set_ylim(ext[2] + bb[0].min() - 5, ext[2] + bb[0].max() + 5)
cnt = d.verdict.value_counts()
fig.legend(handles=[Line2D([], [], marker="o", ls="", markersize=10, color=c, label=f"{k} ({cnt.get(k, 0)})") for k, c in VCOL.items()],
           loc="lower center", ncol=4, frameon=False, fontsize=12)
fig.suptitle(f"{len(d)} LIFU targets mapped into ernie (MNI -> subject), coloured by safety/dose verdict", fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(OUT / "fig1_targets_on_ernie.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ fig 2: pressure maps
rep = [("sgACC (posterior SCC)", "Depression"), ("Amygdala L", "Anxiety/PTSD"), ("VIM thalamus L", "Tremor"), ("Hippocampus body L", "Epilepsy/AD")]
fig, axs = plt.subplots(2, 4, figsize=(17, 11))
for j, (nm, cond) in enumerate(rep):
    ti = int(d.loc[d.target == nm, "i"].iloc[0])
    z = np.load(OUT / f"pose_{ti:02d}.npz")
    a, zz = z["a"], z["z"]
    pw = z["pw"].reshape(len(a), len(a), len(zz)); vmax = pw.max()
    jc = len(a) // 2
    for i, (key, ttl) in enumerate([("pn", "naive"), ("pc", "skull-corrected")]):
        p = z[key].reshape(len(a), len(a), len(zz))[:, jc, :] / vmax * 100
        ax = axs[i, j]
        im = ax.imshow(p.T, origin="lower", extent=[a[0], a[-1], zz[0], zz[-1]], cmap="inferno", vmin=0, vmax=50, aspect="equal")
        ax.plot(0, 0, "+", color="cyan", ms=14, mew=2)
        k = np.unravel_index(p.argmax(), p.shape)
        ax.plot(a[k[0]], zz[k[1]], "o", mfc="none", mec="white", ms=10, mew=1.5)
        ax.set_title((f"{nm} ({cond})\n" if i == 0 else "") + f"{ttl}: peak {p.max():.0f}%, at target {p[len(a)//2, len(zz)//2]:.0f}%", fontsize=10.5)
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("along beam axis (mm)")
cb = fig.colorbar(im, ax=axs, shrink=0.7, label="peak pressure, % of water-only focus")
fig.suptitle("Focus through ernie's skull: naive vs skull-corrected (ray phase screen, 500 kHz, 594 elements)\n+ = target, o = actual peak",
             fontsize=13, fontweight="bold")
fig.savefig(OUT / "fig2_pressure_maps_naive_vs_corrected.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ fig 3: gain from correction (MC)
s = d.sort_values("CT-grade map / naive median")
fig, ax = plt.subplots(figsize=(11, 12))
y = np.arange(len(s))
ax.barh(y + 0.2, s["CT-grade map / naive median"], height=0.38, color=BLUE, label="CT-grade skull map (0.25 mm)")
ax.barh(y - 0.2, s["echo map 0.5 mm / naive median"], height=0.38, color=AQUA, label="helmet echo map at 0.5 mm spec")
ax.axvline(1, color="#52514e", lw=1.5); ax.axvline(1.5, color="#52514e", lw=1, ls="--")
ax.text(1.52, len(s) - 0.5, "1.5x", fontsize=10, color="#52514e")
ax.set_yticks(y); ax.set_yticklabels(s.target, fontsize=9)
ax.set_xlabel("pressure at target, corrected / naive (Monte Carlo median, 500 skulls)")
ax.set_title("Skull correction multiplies the pressure that reaches the target")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig3_correction_gain_bars.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ fig 4: thermal
s = d.sort_values("dT_skull_C_pess")
fig, ax = plt.subplots(figsize=(11, 12))
y = np.arange(len(s))
ax.barh(y + 0.27, s.dT_skull_C, height=0.26, color=YELLOW, label="skull, nominal skull model")
ax.barh(y, s.dT_skull_C_pess, height=0.26, color=ORANGE, label="skull, pessimistic (bone 15 dB/cm, more drive)")
ax.barh(y - 0.27, s.dT_brain_max_C_pess, height=0.26, color=VIOLET, label="brain incl. focus, pessimistic")
ax.axvline(2.0, color=CRIT, lw=2); ax.text(2.03, 1, "ITRUSST\n2 °C limit", color=CRIT, fontsize=10)
ax.set_xscale("log"); ax.set_xlim(1e-3, 10)
ax.set_yticks(y); ax.set_yticklabels([f"{t} ({f})" for t, f in zip(s.target, s.dose_family)], fontsize=9)
ax.set_xlabel("peak temperature rise over the session (°C, log scale)")
ax.set_title("Thermal safety at the literature dose (Pennes bioheat, whole head)")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.11), ncol=3, frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig4_thermal_safety.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ fig 5: MC strategies pooled
S = np.load(OUT / "montecarlo_samples.npz")
strats = ["naive", "echo map 1.2 mm (Day 14)", "echo map 0.5 mm", "CT-grade map"]
data = []
for st in strats:
    v = []
    for ti in d.i:
        v.append(S[f"{ti}_{st}"] / S[f"{ti}_perfect map"] * 100)   # same random skull, perfect map = 100%
    data.append(np.concatenate(v))
fig, ax = plt.subplots(figsize=(11, 5.5))
bp = ax.boxplot(data, vert=False, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.55)
for b, c in zip(bp["boxes"], [ORANGE, YELLOW, AQUA, BLUE]):
    b.set_facecolor(c); b.set_alpha(0.85); b.set_edgecolor("white")
for m in bp["medians"]: m.set_color("black")
ax.set_yticklabels(["naive (water) aiming", "echo map, 1.2 mm error (Day 14)", "echo map, 0.5 mm error (spec)", "CT-grade map (0.25 mm)"])
for k, v in enumerate(data):
    ax.text(np.median(v), k + 1.33, f"{np.median(v):.0f}%", ha="center", fontsize=10)
ax.set_xlabel("pressure at target, % of a perfect skull map on the same random skull\n(42 targets x 500 skulls; box 25-75%, whiskers 5-95%)")
ax.axvline(100, color="#52514e", lw=1, ls="--"); ax.set_xlim(0, 110)
ax.set_title("How good must the skull map be? (Monte Carlo)")
fig.tight_layout(); fig.savefig(OUT / "fig5_montecarlo_skull_map_accuracy.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ fig 6: validation
v9 = json.load(open(OUT / "val_day9.json"))
kw2 = json.load(open(OUT / "kw2d_results_0_1_2.json"))
me = {r["target"]: r for r in json.load(open(OUT / "kw2d_maperr.json"))} if (OUT / "kw2d_maperr.json").exists() else {}
fig, axs = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw=dict(width_ratios=[1, 1.5]))
# left: ray model vs k-Wave (prediction check)
labels = ["Day 9 3D box\n(48 mm patch)"] + [f"2D {r['plane']}\n{r['target']}" for r in kw2]
ray_n = [v9["ray"]["naive"]["pct_water_at_target"]] + [r["ray_model"]["naive_pct"] for r in kw2]
ray_c = [v9["ray"]["corrected"]["pct_water_at_target"]] + [r["ray_model"]["corrected_pct"] for r in kw2]
kw_n = [v9["kwave"]["naive"]["pct_water_at_target"]] + [r["naive"]["at_target_pct"] for r in kw2]
kw_tr = [v9["kwave"]["time_reversal"]["pct_water_at_target"]] + [r["tr"]["at_target_pct"] for r in kw2]
x = np.arange(len(labels)); w = 0.2
ax = axs[0]
for k, (vals, c, lb) in enumerate([(ray_n, "#f4b49a", "ray model, naive"), (kw_n, ORANGE, "k-Wave, naive"),
                                   (ray_c, "#9ec5f4", "ray model, corrected"), (kw_tr, VIOLET, "k-Wave, time reversal")]):
    ax.bar(x + (k - 1.5) * w, vals, w * 0.92, color=c, label=lb)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("pressure at target, % of water-only")
ax.set_title("A. Does the fast ray model predict full-wave k-Wave?")
ax.legend(frameon=False, fontsize=9)
# right: full-wave k-Wave with the phases the helmet would actually use
ax = axs[1]
labels = [f"{r['target']}\n(2D {r['plane']})" for r in kw2]
series = [([r["naive"]["at_target_pct"] for r in kw2], ORANGE, "naive (water) aiming"),
          ([np.mean(me[r["target"]]["map_1.2mm_at_target_pct"]) if r["target"] in me else np.nan for r in kw2], YELLOW, "skull map, 1.2 mm error (Day 14)"),
          ([np.mean(me[r["target"]]["map_0.5mm_at_target_pct"]) if r["target"] in me else np.nan for r in kw2], AQUA, "skull map, 0.5 mm error (spec)"),
          ([r["ray"]["at_target_pct"] for r in kw2], BLUE, "perfect skull map (ray phases)"),
          ([r["tr"]["at_target_pct"] for r in kw2], VIOLET, "time reversal (oracle)")]
x = np.arange(len(labels)); w = 0.16
for k, (vals, c, lb) in enumerate(series):
    ax.bar(x + (k - 2) * w, vals, w * 0.92, color=c, label=lb)
    if k in (0, 3):
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 2) * w, v + 0.8, f"{v:.0f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("pressure at target, % of water-only (k-Wave)")
ax.set_title("B. Full-wave k-Wave: what each aiming method delivers")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Validation of skull-corrected aiming (500 kHz, ernie)", fontsize=14, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig6_validation_ray_vs_kwave.png", dpi=200); plt.close(fig)
print(T[["target", "gain_naive_at_target", "gain_corrected", "corr_over_naive", "p0_need_corr_MPa", "MI", "dT_skull_C", "dT_brain_max_C", "verdict"]].to_string())
print(d.verdict.value_counts())

# ------------------------------------------------------------------ fig 7: full-wave k-Wave maps
fig, axs = plt.subplots(3, 3, figsize=(13.5, 13))
for row, (f, nm) in enumerate([("kw2d_00_sagittal.npz", "sgACC, sagittal"), ("kw2d_22_coronal.npz", "VIM thalamus L, coronal"), ("kw2d_20_coronal.npz", "Amygdala L, coronal")]):
    z = np.load(OUT / f); g = z["g"]; c = g.shape[0] // 2; dxm = 0.75; hw = int(45 / dxm)
    sl = (slice(c - hw, c + hw), slice(c - hw, c + hw))
    W = z["water"][c, c]
    ext = [-45, 45, -45, 45]
    for j, (k, ttl) in enumerate([("naive", "naive aiming"), ("ray", "skull-map (ray) aiming"), ("tr", "time reversal (oracle)")]):
        ax = axs[row, j]
        p = z[k][sl] / W * 100
        ax.imshow(p.T, origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=45)
        ax.contour(np.linspace(-45, 45, 2 * hw), np.linspace(-45, 45, 2 * hw), np.isin(g[sl], (4, 7, 8)).T.astype(float), levels=[0.5], colors="cyan", linewidths=0.6)
        ax.plot(0, 0, "+", color="white", ms=14, mew=2)
        ax.set_title(f"{nm}\n{ttl}: {z[k][c, c] / W * 100:.0f}% at target", fontsize=11)
        ax.set_xlabel("mm"); ax.set_ylabel("mm (up)")
fig.suptitle("Full-wave 2D k-Wave through ernie (500 kHz, 0.75 mm grid). Cyan = skull, + = target. Colour: % of water focus", fontsize=13, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig7_kwave2d_maps.png", dpi=200); plt.close(fig)
