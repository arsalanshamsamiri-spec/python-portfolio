"""F2 results: sensitivity maps, Monte Carlo, figures, validation."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, csv, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from analyze import (Sens, NOM, tnr_btr, mdc, time_to_detect, p_detect, design, Z_THR, POWER_Z, RHO, hrf)

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12})
OUT = "out"
FREQS = [0.5, 1.0, 1.5, 2.5]
COL = {0.5: "#1f77b4", 1.0: "#2ca02c", 1.5: "#ff7f0e", 2.5: "#d62728", 7.5: "#7f7f7f"}
S = {f: Sens(f"f{f}_prf500") for f in FREQS + [7.5]}
SLONG = {f: Sens(f"f{f}_prf100") for f in [0.5, 1.0]}
geo = np.load("ernie_surface_thickness.npz")
TH = geo["thick"]; TH_MC = TH[(TH >= 3) & (TH <= 10)]
SKULL_MED = float(np.median(TH_MC))
DEPTHS = np.arange(10, 81, 5.0)
rng = np.random.default_rng(42)
NMC = 400


def draw(n):
    return dict(tnr0=rng.uniform(55, 75, n), a_brain=rng.uniform(0.5, 0.8, n), n_brain=np.full(n, 1.3),
                a_skull=rng.uniform(10, 26, n), n_skull=rng.uniform(1.0, 1.3, n), iface_db=np.full(n, 1.4),
                ab_sd_mm=rng.uniform(0.3, 1.0, n), n_patch=np.full(n, 10.0), btr75=rng.uniform(-50, -35, n),
                dn=rng.uniform(1.0, 2.5, n), G_mb=rng.uniform(9, 30, n), cvp=rng.uniform(0.02, 0.06, n),
                cvp_mb=np.full(n, 0.02), skull=rng.choice(TH_MC, n))


MC = draw(NMC)


VOX_MM = 3.0   # common in-plane voxel for all frequencies (2 x 2 lambda ROIs averaged inside it; floor 1 ROI)


def n_avg_for(f, vox=VOX_MM):
    return max(1.0, (vox / (2 * 1.54 / f)) ** 2)


def zimg(f, depth_total, skull, contrast, p=None, sens=None, n_avg=None):
    p = p or NOMC
    sens = sens or S[f]
    n_avg = n_avg_for(f) if n_avg is None else n_avg
    soft = np.maximum(depth_total - skull, 1.0)
    tnr, btr = tnr_btr(f, soft, skull, contrast, p)
    cvp = np.sqrt(np.asarray(p["cvp"]) ** 2 + (np.asarray(p["cvp_mb"]) ** 2 if contrast else 0))
    s, cv, z = sens(tnr, btr, cvp, n_avg)
    return z, s, cv, tnr, btr


# ---------------------------------------------------------------- validation / calibration vs Rabut 2024
# Rabut et al. 2024 Sci Transl Med: 7.5 MHz, 2 mm PMMA window (~1 dB/mm SNR loss), 300 frames @400 Hz per image every 1.65 s,
# blocks 100 s rest / 50 s task, two runs concatenated; active-ROI change 3.68%, P < 1e-10 (t > 6.36).
def rabut_t(delta, nblk=6, roi_mm=(2.0, 4.0), n=NMC, seed=7):
    rr = np.random.default_rng(seed)
    dt = 1.65; per = 150.0; sess = 2 * nblk * per
    t = np.arange(0, sess, dt); box = ((t % per) >= 100).astype(float)
    r = np.convolve(box, hrf(np.arange(0, 30, dt)))[: len(t)]; r /= r.max(); vr = np.var(r)
    out = []
    for i in range(n):
        p = {k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in MC.items()}
        p["tnr0"] = p["tnr0"] + delta
        tnr, btr = tnr_btr(7.5, rr.uniform(10, 20), 0.0, False, p)
        tnr -= 2.0
        nav = (rr.uniform(*roi_mm) / (2 * 1.54 / 7.5)) ** 2
        _, _, z = S[7.5](tnr, btr, p["cvp"], nav)
        out.append(0.0368 * float(z) * np.sqrt(len(t) * vr) * np.sqrt((1 - RHO) / (1 + RHO)))
    return np.array(out)


T_REQ = float(norm.isf(1e-10))
cal = {}
for d in np.arange(0, 41, 2.5):
    tt = rabut_t(d)
    cal[float(d)] = dict(t_med=float(np.median(tt)), t_p10=float(np.percentile(tt, 10)), t_p90=float(np.percentile(tt, 90)))
DELTA = min([d for d in cal if cal[d]["t_med"] >= T_REQ] or [40.0])
print("calibration offset (dB) so that median predicted t >= 6.36 for Rabut 2024:", DELTA, cal[0.0], cal[DELTA])
NOMC = dict(NOM); NOMC["tnr0"] = NOM["tnr0"] + DELTA
MC["tnr0"] = MC["tnr0"] + DELTA
json.dump(dict(delta_dB=DELTA, curve=cal), open(f"{OUT}/calibration_rabut2024.json", "w"), indent=1)

rows = []
res = {}
for f in FREQS:
    for con in [False, True]:
        for d in DEPTHS:
            zn, sn, cvn, tnr, btr = zimg(f, d, SKULL_MED, con)
            zm, *_ = zimg(f, d, MC["skull"], con, MC)
            mdc_n = float(mdc(zn)); mdc_mc = mdc(zm)
            ttd = float(time_to_detect(0.10, zn))
            pd_n = float(p_detect(0.10, zn)); pd_mc = p_detect(0.10, zm)
            res[(f, con, d)] = dict(z=float(zn), mdc=mdc_n, mdc_mc=mdc_mc, pdet=pd_n, pdet_mc=pd_mc, ttd=ttd)
            rows.append(dict(freq_MHz=f, contrast=int(con), depth_from_scalp_mm=d, skull_mm=round(SKULL_MED, 1),
                             TNR_dB=round(float(tnr), 1), blood_tissue_dB=round(float(btr), 1),
                             filter_sensitivity_s=round(float(sn), 3), cv_per_image=round(float(cvn), 3), z_per_image=round(float(zn), 3),
                             MDC_pct_10min=round(100 * mdc_n, 2), MDC_pct_MC_p10=round(100 * np.percentile(mdc_mc, 10), 2),
                             MDC_pct_MC_p50=round(100 * np.percentile(mdc_mc, 50), 2), MDC_pct_MC_p90=round(100 * np.percentile(mdc_mc, 90), 2),
                             time_to_detect_10pct_s=round(ttd, 0), Pdetect_10pct_10min=round(pd_n, 3),
                             Pdetect_MC_median=round(float(np.median(pd_mc)), 3)))
with open(f"{OUT}/sensitivity_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# long-ensemble option at low frequency (200 frames at 100 Hz = 2 s)
long_rows = []
for f in [0.5, 1.0]:
    for con in [False, True]:
        for d in [20, 40, 60]:
            z5, *_ = zimg(f, d, SKULL_MED, con)
            z1, *_ = zimg(f, d, SKULL_MED, con, sens=SLONG[f])
            long_rows.append(dict(freq_MHz=f, contrast=int(con), depth_mm=d, MDC_pct_500Hz=round(100 * float(mdc(z5)), 2), MDC_pct_100Hz_2s=round(100 * float(mdc(z1)), 2)))
with open(f"{OUT}/long_ensemble_option.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(long_rows[0])); w.writeheader(); w.writerows(long_rows)

# ---------------------------------------------------------------- Fig 2: detection probability vs depth
best_rows = []
fig, ax = plt.subplots(1, 3, figsize=(19, 5.8), sharey=True)
panels = [(False, "No contrast, 10 min", False), (True, "WITH microbubbles, 10 min", False),
          (True, "WITH microbubbles, 30 min, 2 s ensembles", True)]
for k, (con, ttl, longp) in enumerate(panels):
    for f in FREQS:
        if not longp:
            nomv = [res[(f, con, d)]["pdet"] for d in DEPTHS]
            lo = [np.percentile(res[(f, con, d)]["pdet_mc"], 10) for d in DEPTHS]
            hi = [np.percentile(res[(f, con, d)]["pdet_mc"], 90) for d in DEPTHS]
        else:
            sens = SLONG.get(f, S[f])
            nomv, lo, hi = [], [], []
            for d in DEPTHS:
                zn, *_ = zimg(f, d, SKULL_MED, con, sens=sens)
                zm, *_ = zimg(f, d, MC["skull"], con, MC, sens=sens)
                nomv.append(float(p_detect(0.10, zn, 1800, 2.0))); pm = p_detect(0.10, zm, 1800, 2.0)
                lo.append(np.percentile(pm, 10)); hi.append(np.percentile(pm, 90))
                best_rows.append(dict(freq_MHz=f, depth_mm=d, protocol="MB, 30 min, 200 frames @100 Hz" if f in SLONG else "MB, 30 min, 200 frames @500 Hz",
                                      MDC_pct=round(100 * float(mdc(zn, 1800, 2.0)), 2), MDC_MC_p10=round(100 * np.percentile(mdc(zm, 1800, 2.0), 10), 2),
                                      MDC_MC_p50=round(100 * np.percentile(mdc(zm, 1800, 2.0), 50), 2), MDC_MC_p90=round(100 * np.percentile(mdc(zm, 1800, 2.0), 90), 2),
                                      Pdetect_10pct=round(nomv[-1], 3)))
        ax[k].plot(DEPTHS, nomv, "-o", color=COL[f], lw=2.2, ms=4, label=f"{f} MHz")
        if f in (0.5, 1.0):
            ax[k].fill_between(DEPTHS, lo, hi, color=COL[f], alpha=0.10)
    ax[k].axhline(0.8, color="k", ls=":", lw=1)
    ax[k].set_title(ttl)
    ax[k].set_xlabel("depth below scalp surface (mm)")
    ax[k].set_ylim(-0.02, 1.02); ax[k].grid(alpha=0.3)
ax[0].set_ylabel("detection probability of a 10% CBV change\n(3 mm voxel, p<0.001)")
ax[2].legend(title="imaging frequency", loc="lower left")
fig.suptitle(f"Transcranial fUSI detection power (lines: nominal, {SKULL_MED:.1f} mm skull; bands for 0.5 and 1 MHz: Monte Carlo 10-90%)", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_detection_vs_depth.png", dpi=200); plt.close(fig)
with open(f"{OUT}/best_protocol_MB_30min.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(best_rows[0])); w.writeheader(); w.writerows(best_rows)

# ---------------------------------------------------------------- Fig 3: MDC vs depth (sensitivity map)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
for k, con in enumerate([False, True]):
    for f in FREQS:
        m = np.array([np.percentile(res[(f, con, d)]["mdc_mc"], [10, 50, 90]) for d in DEPTHS]) * 100
        nomv = [100 * res[(f, con, d)]["mdc"] for d in DEPTHS]
        ax[k].semilogy(DEPTHS, nomv, "-o", color=COL[f], lw=2.2, ms=4, label=f"{f} MHz")
        ax[k].fill_between(DEPTHS, m[:, 0], m[:, 2], color=COL[f], alpha=0.08)
    for y, lab in [(5, "typical task response ~5%"), (20, "strong response ~20%")]:
        ax[k].axhline(y, color="k", ls=":", lw=1); ax[k].text(11, y * 1.08, lab, fontsize=10)
    ax[k].set_ylim(0.5, 1000); ax[k].grid(alpha=0.3, which="both")
    ax[k].text(79, 700, "2.5 MHz: off the chart (>1000%)\nthrough a 6 mm skull", ha="right", fontsize=10, color=COL[2.5])
    ax[k].set_title(("WITH microbubbles" if con else "No contrast") + ": minimum detectable CBV change")
    ax[k].set_xlabel("depth below scalp surface (mm)")
ax[0].set_ylabel("minimum detectable CBV change (%), 10 min, 80% power")
ax[1].legend(title="imaging frequency")
fig.suptitle("Smaller is better. Lines: nominal parameters; bands: Monte Carlo 10-90% (skull 3-10 mm, attenuation, blood signal, physiology)", fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_min_detectable_change_vs_depth.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: contrast vs no contrast bars
fig, ax = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
for j, d in enumerate([20, 40, 60]):
    xs = np.arange(len(FREQS)); wdt = 0.38
    for k, con in enumerate([False, True]):
        med = np.array([np.percentile(res[(f, con, d)]["mdc_mc"], 50) for f in FREQS]) * 100
        lo = np.array([np.percentile(res[(f, con, d)]["mdc_mc"], 10) for f in FREQS]) * 100
        hi = np.array([np.percentile(res[(f, con, d)]["mdc_mc"], 90) for f in FREQS]) * 100
        hi = np.minimum(hi, 1400); med = np.minimum(med, 1400); lo = np.minimum(lo, med)
        b = ax[j].bar(xs + (k - 0.5) * wdt, med, wdt, color="#bbbbbb" if not con else "#1f77b4",
                      yerr=[med - lo, hi - med], capsize=3, label="with microbubbles" if con else "no contrast")
        for xi, v in zip(xs, med):
            ax[j].text(xi + (k - 0.5) * wdt, min(v * 1.15, 1100), (">1000" if v > 1000 else f"{v:.0f}") if v >= 10 else f"{v:.1f}", ha="center", fontsize=9)
    ax[j].set_yscale("log"); ax[j].set_ylim(1, 1500)
    ax[j].axhline(5, color="k", ls=":", lw=1); ax[j].axhline(20, color="k", ls="--", lw=0.8)
    ax[j].set_xticks(xs); ax[j].set_xticklabels([f"{f} MHz" for f in FREQS])
    ax[j].set_title(f"{d} mm below scalp"); ax[j].grid(alpha=0.3, axis="y")
ax[0].set_ylabel("min. detectable CBV change (%)\nMonte Carlo median, 10-90% bars")
ax[0].legend()
fig.suptitle("Microbubble contrast vs no contrast (10 min block design, 80% power; dotted line 5%, dashed 20%)", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_contrast_vs_no_contrast.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: ernie slice heatmap
sl = np.load("ernie_slice.npz")
lab = sl["labels"]; pts = sl["pts"]; thk = sl["thick"]; dep = sl["depth"]
fig, ax = plt.subplots(1, 3, figsize=(18, 6.4))
best_tbl = {}
for k, (con, ttl) in enumerate([(False, "No contrast"), (True, "With microbubbles")]):
    best = np.full(len(pts), np.inf); bestf = np.zeros(len(pts))
    for f in FREQS:
        z, *_ = zimg(f, dep, np.clip(thk, 0, None), con)
        m = mdc(z)
        upd = m < best; best[upd] = m[upd]; bestf[upd] = f
    img = np.full(lab.shape, np.nan); img[pts[:, 0], pts[:, 1]] = 100 * best
    bg = np.where(lab > 0, 0.85, 1.0)
    ax[k].imshow(bg.T, cmap="gray", vmin=0, vmax=1, origin="lower")
    im = ax[k].imshow(np.log10(img).T, cmap="viridis_r", vmin=0, vmax=2.5, origin="lower")
    cb = plt.colorbar(im, ax=ax[k], fraction=0.046); cb.set_ticks(np.log10([1, 2, 5, 10, 20, 50, 100, 300])); cb.set_ticklabels(["1", "2", "5", "10", "20", "50", "100", "300"])
    cb.set_label("min. detectable CBV change (%)")
    frac5 = np.mean(best <= 0.05); frac10 = np.mean(best <= 0.10); frac20 = np.mean(best <= 0.20)
    best_tbl[ttl] = dict(frac_le5=frac5, frac_le10=frac10, frac_le20=frac20, median_mdc=float(np.median(best)))
    ax[k].set_title(f"{ttl}, best of 0.5-2.5 MHz per voxel\nbrain area with MDC<=10%: {100*frac10:.0f}%,  <=20%: {100*frac20:.0f}%")
    ax[k].axis("off")
    if con:
        fimg = np.full(lab.shape, np.nan); fimg[pts[:, 0], pts[:, 1]] = bestf
        ax[2].imshow(bg.T, cmap="gray", vmin=0, vmax=1, origin="lower")
        from matplotlib.colors import ListedColormap, BoundaryNorm
        cm = ListedColormap([COL[f] for f in FREQS]); nrm = BoundaryNorm([0.25, 0.75, 1.25, 2.0, 3.0], 4)
        im2 = ax[2].imshow(fimg.T, cmap=cm, norm=nrm, origin="lower")
        cb2 = plt.colorbar(im2, ax=ax[2], fraction=0.046, ticks=FREQS); cb2.set_label("best imaging frequency (MHz)")
        ax[2].set_title("Best frequency per voxel (with microbubbles)"); ax[2].axis("off")
fig.suptitle(f"Ernie coronal slice (y={int(sl['yc'])}): minimum detectable CBV change for a probe on the nearest scalp point, 10 min block design", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_ernie_slice_MDC_heatmap.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: IQ-sim grid maps (s, cv, z)
fig, ax = plt.subplots(2, 4, figsize=(18, 8))
for j, f in enumerate(FREQS):
    s = S[f]
    for i, (arr, ttl, cm, vmn, vmx) in enumerate([(s.s, "filter sensitivity s (0-1)", "magma", 0, 1), (s.z, "per-image z = s/sqrt(cv^2+(s*cvp)^2)", "viridis", 0, 25)]):
        im = ax[i, j].imshow(arr, origin="lower", aspect="auto", cmap=cm, vmin=vmn, vmax=vmx,
                             extent=[s.BTR[0] - 5, s.BTR[-1] + 5, s.TNR[0] - 5, s.TNR[-1] + 5])
        plt.colorbar(im, ax=ax[i, j]); ax[i, j].set_title(f"{f} MHz: {ttl}", fontsize=11)
        ax[i, j].set_xlabel("blood/tissue ratio (dB)"); ax[i, j].set_ylabel("tissue/noise ratio (dB)")
fig.suptitle("IQ simulation results (SVD filter, best cutoff chosen on held-out images): what fraction of the CBV signal survives, and per-image detectability", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/figS1_iq_grid_maps.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- validation
val = {}
val["rabut2024"] = dict(t_required=T_REQ, uncalibrated=cal[0.0], calibrated=cal[DELTA], delta_dB=DELTA)
# (2) Errico et al. 2016 NeuroImage: 15 MHz rat, thinned skull. Measured evoked change 4% (no bubbles) vs 12% (bubbles),
#     with 9 dB contrast-to-tissue gain. In our model, measured change = s * true change. Find (TNR,BTR) where s ~ 1/3 at 7.5 MHz grid,
#     add 9 dB of blood signal, predict the ratio.
s75 = S[7.5]
ratios = []
for tnr in [20, 30, 40, 50]:
    bt = np.linspace(-70, -20, 501)
    sv, _, _ = s75(np.full_like(bt, tnr), bt)
    if sv.min() < 0.33 < sv.max():
        b0 = bt[np.argmin(np.abs(sv - 0.33))]
        s1, _, _ = s75(np.array([tnr]), np.array([b0 + 9]))
        ratios.append(float(s1[0] / 0.33))
val["errico_ratio_pred"] = ratios
val["errico_ratio_measured"] = 12 / 4
json.dump(val, open(f"{OUT}/validation.json", "w"), indent=1)
json.dump(best_tbl, open(f"{OUT}/ernie_slice_summary.json", "w"), indent=1)
print(json.dumps(val, indent=1)); print(json.dumps(best_tbl, indent=1))
print("skull median", SKULL_MED)
for f in FREQS:
    for con in [False, True]:
        print(f, con, " ".join(f"{int(d)}:{100*res[(f,con,d)]['mdc']:.1f}%/{np.median(res[(f,con,d)]['mdc_mc'])*100:.1f}" for d in [10, 20, 30, 40, 60, 80]))
print(long_rows)
