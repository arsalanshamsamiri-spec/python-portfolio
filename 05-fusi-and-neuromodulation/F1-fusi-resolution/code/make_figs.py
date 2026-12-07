"""All F1 figures + CSV summaries."""
import csv
from budget_fov import *
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
COL = {1.0: "#2a78d6", 1.5: "#eb6834", 2.5: "#1baf7a", 0.5: "#eda100"}
FIG = OUT
rows = load_metrics()
fitd = fits(rows); FITS_GLOBAL.update(fitd)
mc = mc_samples()

def sel(**kw):
    return [r for r in rows if all((r[k] == v) if not isinstance(v, (list, tuple)) else r[k] in v for k, v in kw.items())]

# ---------- Fig 1: PSF panels ----------
def img(fn, key, axkey):
    z = np.load(DATA / fn); a = z[axkey]; nz = int(a[0])
    return z[key].astype(float), a[1:1 + nz], a[1 + nz:]
panels = [("img_helmet.npz", "helm|{m}|v50", "axes|v50", "Helmet as-is, 0.5 MHz\n(31-element arc, full matrix), 50 mm"),
          ("img_hf_temporal.npz", "1.5MHz_l2|{m}|50|0", "axes|50|0", "1.5 MHz module, temporal\nwindow (25 mm, 50 el), 50 mm"),
          ("img_hf_temporal.npz", "2.5MHz_l2|{m}|50|0", "axes|50|0", "2.5 MHz module, temporal\nwindow (25 mm, 81 el), 50 mm"),
          ("img_hf_cad_temporal.npz", "2.0MHz_CADv4|{m}|50|0", "axes|50|0", "v4 CAD 2 MHz RCA, temporal\n(32 mm, 128 el in plane), 50 mm"),
          ("img_hf_occipital.npz", "1.5MHz_l2|{m}|50|0", "axes|50|0", "1.5 MHz module, occipital\n(8 mm bone, 40 mm), 50 mm")]
meths = [("water", "No skull (ideal window)"), ("naive", "Through skull, naive delays"),
         ("skullmap", "Through skull + skull map"), ("skullmap_err1.0_2", "Skull map with 1 mm error")]
panels = [p for p in panels if (DATA / p[0]).exists()]
fig, axs = plt.subplots(len(panels), 4, figsize=(15, 3.1 * len(panels)), constrained_layout=True)
for i, (fn, kt, ak, lab_) in enumerate(panels):
    for j, (m, mt) in enumerate(meths):
        ax = axs[i, j]; ax.grid(False)
        try:
            E, zax, xax = img(fn, kt.format(m=m), ak)
        except KeyError:
            ax.axis("off"); continue
        D = 20 * np.log10(E / E.max() + 1e-6)
        im = ax.imshow(D, vmin=-30, vmax=0, cmap="magma", extent=[xax[0], xax[-1], zax[-1], zax[0]], aspect="auto")
        ax.set_title((lab_ + "\n" if j == 0 else "\n\n") + mt, fontsize=9.5)
        r = [q for q in rows if q["method"] == m and ((fn == "img_helmet.npz" and q["grid"] == "helmet" and q["depth_mm"] == "v50") or
             (fn != "img_helmet.npz" and q["grid"] == "hf" and float(q["depth_mm"]) == 50 and float(q["lat_mm"]) == 0 and kt.startswith(q["cfg"]) and fn.endswith("_" + q["view"] + ".npz")))]
        if r:
            r = r[0]
            fa_ = "n/a" if not np.isfinite(r['fwhm_ax']) else f"{r['fwhm_ax']:.1f}"
            ax.text(0.02, 0.03, f"{r['fwhm_lat']:.1f} x {fa_} mm (lat x ax)\npeak {r['gain_db_vs_water']:+.0f} dB, side lobe {r['psl_db']:.0f} dB",
                    transform=ax.transAxes, color="white", fontsize=8.5, va="bottom")
        ax.set_xlabel("lateral (mm)"); ax.set_ylabel("depth (mm)" if j == 0 else "")
fig.colorbar(im, ax=axs, fraction=0.015, label="dB re. each image's own peak (signal loss printed in panel)")
fig.suptitle("Point-spread functions of one point target 50 mm deep, through ernie's skull (k-Wave 2D)", fontsize=14)
fig.savefig(FIG / "F1_psf_panels.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- Fig 2: resolution vs depth ----------
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for f in (1.0, 1.5, 2.5):
    for meth, ls, lab_ in [("skullmap", "-", "skull + skull map"), ("water", "--", "no skull")]:
        rr = sorted([r for r in sel(view="temporal", fc_MHz=f, method=meth) if float(r["lat_mm"]) == 0], key=lambda r: float(r["depth_mm"]))
        if not rr: continue
        d = [float(r["depth_mm"]) for r in rr]
        axs[0].plot(d, [r["fwhm_lat"] for r in rr], ls, color=COL[f], lw=2, marker="o", ms=6, label=f"{f} MHz, {lab_}")
        axs[1].plot(d, [r["fwhm_ax"] for r in rr], ls, color=COL[f], lw=2, marker="o", ms=6, label=f"{f} MHz, {lab_}")
for meth, ls in [("skullmap", "-"), ("water", "--")]:
    rr = sorted([r for r in sel(view="cad_temporal", cfg="2.0MHz_CADv4", method=meth)], key=lambda r: float(r["depth_mm"]))
    if rr:
        for ax, k in zip(axs, ("fwhm_lat", "fwhm_ax")):
            ax.plot([float(r["depth_mm"]) for r in rr], [r[k] for r in rr], ls, color="#e87ba4", lw=2, marker="D", ms=6,
                    label=f"2.0 MHz v4 CAD (32 mm), {'skull + skull map' if meth == 'skullmap' else 'no skull'}" if k == "fwhm_lat" else None)
hh = {"v20": 20, "v50": 50, "v80": 80, "v35": 35, "v65": 65}
for meth, ls in [("skullmap", "-"), ("water", "--")]:
    rr = sorted([r for r in sel(grid="helmet", method=meth) if r["depth_mm"] in hh], key=lambda r: hh[r["depth_mm"]])
    if rr:
        axs[0].plot([hh[r["depth_mm"]] for r in rr], [r["fwhm_lat"] for r in rr], ls, color=COL[0.5], lw=2, marker="s", ms=7,
                    label=f"0.5 MHz helmet, {'skull + skull map' if meth == 'skullmap' else 'no skull'}")
        axs[1].plot([hh[r["depth_mm"]] for r in rr], [r["fwhm_ax"] for r in rr], ls, color=COL[0.5], lw=2, marker="s", ms=7)
axs[0].set_title("Lateral resolution (FWHM)"); axs[1].set_title("Axial resolution (FWHM)")
for ax in axs:
    ax.set_xlabel("depth below probe / scalp (mm)"); ax.set_ylabel("FWHM (mm)"); ax.set_ylim(bottom=0)
axs[0].legend(fontsize=8, ncol=2, frameon=True, loc="upper left")
fig.suptitle("fUSI resolution vs depth: 25 mm temporal module, v4 CAD 32 mm array, and the 500 kHz helmet", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "F1_resolution_vs_depth.png", dpi=200); plt.close(fig)

# ---------- Fig 3: skull loss + side lobes by correction method (50 mm) ----------
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
groups = [("helmet 0.5 MHz", lambda m: sel(grid="helmet", depth_mm="v50", method=m))]
for v in ("temporal", "occipital"):
    for f in (1.0, 1.5, 2.5):
        groups.append((f"{v[:4]}. {f} MHz", (lambda v, f: (lambda m: [r for r in sel(view=v, fc_MHz=f, method=m) if float(r["depth_mm"]) == 50 and float(r["lat_mm"]) == 0]))(v, f)))
groups.append(("v4 CAD 2.0 MHz", lambda m: [r for r in sel(view="cad_temporal", cfg="2.0MHz_CADv4", method=m) if float(r["depth_mm"]) == 50]))
groups = [g for g in groups if g[1]("water")]
ms_ = [("naive", "naive delays", "#2a78d6"), ("guidestar", "guide-star (bubble) delays", "#eb6834"), ("skullmap", "skull map", "#1baf7a"),
       ("skullmap_err", "skull map, 1 mm error (mean of 2)", "#eda100")]
w = 0.2
for k, (m, lab_, c) in enumerate(ms_):
    gv, pv = [], []
    for gname_, fn in groups:
        rr = fn(m) if m != "skullmap_err" else [r for r in fn("skullmap_err1.0_2") + fn("skullmap_err1.0_3")]
        gv.append(np.mean([r["gain_db_vs_water"] for r in rr]) if rr else np.nan)
        pv.append(np.mean([r["psl_db"] for r in rr]) if rr else np.nan)
    x = np.arange(len(groups)) + (k - 1.5) * w
    axs[0].bar(x, gv, w * 0.92, color=c, label=lab_); axs[1].bar(x, pv, w * 0.92, color=c, label=lab_)
for ax in axs:
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels([g[0] for g in groups], rotation=30, ha="right", fontsize=10)
    ax.axhline(0, color="#52514e", lw=0.8)
axs[0].set_ylabel("peak echo vs no skull (dB, two-way)"); axs[0].set_title("Signal lost to the skull (50 mm deep)")
axs[1].set_ylabel("highest side lobe (dB)"); axs[1].set_title("Side-lobe / ghost level (lower is better)")
axs[1].legend(fontsize=9, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "F1_skull_loss_by_method.png", dpi=200); plt.close(fig)

# ---------- Fig 4: SNR vs depth (budget) ----------
dc = depth_curves(fitd, mc)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, mb in zip(axs, (False, True)):
    for r in dc:
        if r["mb"] != mb or r["code"]: continue
        ls = "-" if r["win"].startswith("temporal") else ":"
        ax.plot(r["zs"], r["q"][:, 1], ls, color=COL[r["f"]], lw=2, label=f"{r['f']} MHz, {r['win']}")
        if ls == "-":
            ax.fill_between(r["zs"], r["q"][:, 0], r["q"][:, 2], color=COL[r["f"]], alpha=0.12, lw=0)
    ax.axhline(THRESH, color="#d03b3b", lw=1.2); ax.text(12, THRESH + 1, "usable (6 dB)", color="#52514e", fontsize=9)
    ax.set_xlabel("depth below scalp (mm)"); ax.set_title("With microbubble contrast" if mb else "No contrast agent")
axs[0].set_ylabel("predicted blood Doppler SNR per voxel (dB)")
axs[1].legend(fontsize=8.5, frameon=False, loc="lower left")
fig.suptitle("Can fUSI see blood through the skull? 25 mm module, sensitivity budget (k-Wave skull loss + human anchors; bands = 10-90% Monte Carlo)", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "F1_snr_vs_depth.png", dpi=200); plt.close(fig)

# ---------- Fig 5: resolution x depth x frequency map ----------
fs = np.linspace(0.5, 3.0, 51); zs = np.arange(10, 141, 2.0)
F, Z = np.meshgrid(fs, zs, indexing="ij")
kl = np.median([v["k_lat"] for v in fitd.values()])
LAT = kl * (1.54 / F) * Z / AP_MM
AXR = np.interp(fs, [1.0, 1.5, 2.5], [fitd[1.0]["ax"], fitd[1.5]["ax"], fitd[2.5]["ax"]])[:, None] * np.ones_like(Z)
fig, ax = plt.subplots(figsize=(9.5, 5.2)); ax.grid(False)
im = ax.pcolormesh(Z, F, LAT, cmap="Blues_r", vmin=0.5, vmax=8, shading="auto")
cs = ax.contour(Z, F, LAT, levels=[1, 1.5, 2, 3, 5], colors="#0b0b0b", linewidths=0.8)
ax.clabel(cs, fmt="%.1f mm", fontsize=9)
# usable depth limits (median) on temporal window, with and without bubbles
for mb, ls, lab_ in [(False, "-", "usable depth, no contrast (median)"), (True, "--", "usable depth, microbubbles (median)")]:
    zz, ff = [], []
    for f in fs:
        fit = {k: np.interp(f, [1.0, 1.5, 2.5], [fitd[1.0][k], fitd[1.5][k], fitd[2.5][k]]) for k in ("a", "b", "k_lat", "ax")}
        best = 0
        for z in zs:
            s = snr_mc(f, z / 10, 2.1, fit["k_lat"] * 1.54 / f * z / AP_MM, fit["ax"], fit, mc, mb)
            if np.median(s) >= THRESH: best = z
        zz.append(best); ff.append(f)
    ax.plot(zz, ff, ls, color="#d03b3b", lw=2.2, label=lab_)
ax.set_xlabel("depth below scalp (mm)"); ax.set_ylabel("imaging frequency (MHz)")
ax.set_title("Lateral resolution of a 25 mm temporal-window module (skull-map corrected)")
fig.colorbar(im, ax=ax, label="lateral FWHM (mm)"); ax.legend(loc="upper right", fontsize=9, frameon=True)
fig.tight_layout(); fig.savefig(FIG / "F1_resolution_depth_frequency_map.png", dpi=200); plt.close(fig)

# ---------- Fig 6: field-of-view map ----------
cases = [(2.0, False, False, "v4 CAD: 2 MHz RCA, no contrast"), (2.0, False, True, "v4 CAD + coded excitation"), (2.0, True, False, "v4 CAD + microbubbles")]
fit2 = fit_at(fitd, 2.0)
_cad = [r for r in rows if r.get("cfg") == "2.0MHz_CADv4" and r["method"] == "skullmap"]
if _cad:   # use the CAD slice's own simulated loss / resolution instead of interpolation
    fit2 = dict(a=float(np.median([-r["gain_db_vs_water"] for r in _cad])), b=0.0,
                k_lat=float(np.median([r["fwhm_lat"] / (0.77 * float(r["depth_mm"]) / 32.0) for r in _cad])),
                ax=float(np.median([r["fwhm_ax"] for r in _cad])))
fitF = fit_at(fitd, 2.0); fitF.update(a=fit2["a"] - fitF["b"] * 2.4, k_lat=fit2["k_lat"], ax=fit2["ax"])
print("CAD fit", fit2, "FOV fit", fitF)
fig, axs = plt.subplots(1, 3, figsize=(16, 6.2))
fovstats = []
for ax, (f, mb, code, t) in zip(axs, cases):
    S, xw, yw, med, P = fov_map(fitF, f, mc, mb, ap=32.0, n_ch=256, code=code)
    ax.grid(False)
    ax.imshow(np.where(S.T > 0, 0.85, 1.0), cmap="gray", vmin=0, vmax=1, origin="lower", extent=[xw[0], xw[-1], yw[0], yw[-1]])
    ax.imshow(np.isin(S.T, BONE), cmap="Greys", alpha=np.isin(S.T, BONE).astype(float) * 0.6, origin="lower", extent=[xw[0], xw[-1], yw[0], yw[-1]])
    Mm = np.ma.masked_where(~np.isfinite(med.T), med.T)
    im = ax.imshow(Mm, cmap="RdYlBu", vmin=-20, vmax=30, origin="lower", extent=[xw[0], xw[-1], yw[0], yw[-1]], alpha=0.9)
    ax.contour(xw, yw, P.T, levels=[0.5], colors="#0b0b0b", linewidths=1.6)
    brain = np.isin(S, [1, 2, 3, 9])
    frac = (P[brain] >= 0.5).mean()
    fovstats.append(dict(case=t, f=f, mb=mb, code=code, frac_slice_usable=round(float(frac), 3)))
    ax.set_title(f"{t}\n{100 * frac:.0f}% of this brain slice usable (P>=50%)", fontsize=11)
    for px, py in [(-76.7, 12), (80.3, 12)]:
        ax.plot(px, py, "s", color="#6250d6", ms=10)
    ax.set_xlabel("left-right (mm)"); ax.set_ylabel("back-front (mm)")
    ax.set_xlim(-95, 95); ax.set_ylim(-115, 85)
fig.colorbar(im, ax=axs, fraction=0.02, label="median blood Doppler SNR (dB); black line = usable")
fig.suptitle("Where can fUSI work? v4 CAD: two 32 mm, 2 MHz row-column arrays on the temporal windows (squares), ernie axial slice 3 mm below the ear canal level", fontsize=12)
fig.savefig(FIG / "F1_fov_map_ernie.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- CSVs ----------
keys = ["view", "grid", "cfg", "fc_MHz", "aperture_mm", "n_el", "pitch_mm", "depth_mm", "lat_mm", "method", "fwhm_lat", "fwhm_ax", "psl_db", "shift_mm", "gain_db_vs_water"]
with open(OUT / "F1_psf_metrics_all.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, keys, extrasaction="ignore"); wr.writeheader()
    for r in rows: wr.writerow(r)
with open(OUT / "F1_usable_depth.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["freq_MHz", "window", "microbubbles", "coded_excitation", "usable_depth_median_mm", "usable_depth_pessimistic_10pct_mm", "usable_depth_optimistic_90pct_mm"])
    for r in dc: wr.writerow([r["f"], r["win"], r["mb"], r["code"], r["zmax"], r["zmax_lo"], r["zmax_hi"]])
with open(OUT / "F1_fits_and_fov.json", "w") as fh:
    json.dump(dict(fits={str(k): v for k, v in fitd.items()}, fov=fovstats), fh, indent=1)
print(json.dumps(dict(fits={str(k): v for k, v in fitd.items()}, fov=fovstats), indent=1))
for r in dc: print(r["f"], r["win"], r["mb"], r["code"], r["zmax"], r["zmax_lo"], r["zmax_hi"])

# ---------- validation / cross-checks ----------
fa = fitd[2.5]
latA = fa["k_lat"] * 1.54 / 2.5 * 50 / AP_MM
phys = snr_rabut(2.5, 5.0, 2.1, latA, fa["ax"], fa, mc, n_ch=128)
print("Rabut-anchored physics-only SNR at the Vienneau anchor point: median %.1f dB (10-90%%: %.1f..%.1f)" % (np.median(phys), *np.percentile(phys, [10, 90])))
for z in (80, 100, 120):
    lat = fa["k_lat"] * 1.54 / 2.5 * z / AP_MM
    v = snr_mc(2.5, z / 10, 2.1, lat, fa["ax"], fa, mc, mb=True, n_ch=128)
    print("Demene-type check: 2.5 MHz, 128 ch, temporal, microbubbles, %d mm: median %.1f dB, P(usable)=%.2f" % (z, np.median(v), (v >= THRESH).mean()))
# helmet as an imaging array (0.5 MHz, full matrix) using its own simulated loss and resolution
hr = [r for r in rows if r["grid"] == "helmet" and r["method"] == "skullmap" and r["depth_mm"] == "v50"]
if hr:
    hr = hr[0]
    fh = dict(a=-hr["gain_db_vs_water"], b=0.0, k_lat=1, ax=hr["fwhm_ax"])
    v = snr_mc(0.5, 5.0 - 0.7, 0.0, hr["fwhm_lat"], hr["fwhm_ax"], fh, mc, n_ch=594)
    print("helmet 0.5 MHz as fUSI array at 50 mm: median %.1f dB P(usable)=%.2f; with MB %.1f" % (np.median(v), (v >= THRESH).mean(), np.median(v + mc["g_mb"])))

# CAD v4 budget
cad_rows = []
for z in (30, 50, 70, 90, 110):     # depth below scalp; array face is ~7 mm above scalp (6 mm hydrogel pad)
    lat = fit2["k_lat"] * 1.54 / 2.0 * (z + 7) / 32.0
    for lab_, mb, code in (("none", False, False), ("coded", False, True), ("MB", True, False)):
        v = snr_mc(2.0, (z - 11.6) / 10, 2.4, lat, fit2["ax"], fit2, mc, mb, n_ch=256, code=code)
        cad_rows.append([z, lab_, round(float(np.median(v)), 1), round(float(np.percentile(v, 10)), 1), round(float(np.percentile(v, 90)), 1), round(float((v >= THRESH).mean()), 2), round(lat, 2), round(fit2["ax"], 2)])
        print("CAD v4 2MHz RCA temporal z=%d %s: median %.1f P(usable)=%.2f lat %.1f mm" % (z, lab_, np.median(v), (v >= THRESH).mean(), lat))
with open(OUT / "F1_cad_v4_budget.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["depth_below_scalp_mm", "mode", "snr_median_db", "snr_p10", "snr_p90", "P_usable", "lateral_fwhm_mm", "axial_fwhm_mm"]); wr.writerows(cad_rows)
