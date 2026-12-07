"""F3 figures + summary CSVs from the Monte Carlo outputs."""
import os, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from f3_common import NAMES, DLPFC_IDX, SGACC, F3IDX, N, build_regions

OUT = "/home/user/work/F3/out"; FIG = "/home/user/work/F3/final"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "figure.dpi": 100})
COL = {"EEG only": "#7f7f7f", "EEG + tABI": "#9467bd", "fUSI only": "#1f77b4", "Joint (fUSI + EEG)": "#d62728"}


def boot_ci(x, n=2000, f=np.nanmedian):
    x = np.asarray(x); x = x[~np.isnan(x)]
    rng = np.random.default_rng(0)
    bs = [f(rng.choice(x, len(x))) for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


# ============================================================ localisation
def loc():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/loc_raw_seed[0-8].csv"))])
    d["group"] = np.where(d.kind == "cx", "cortical", "deep")
    rows = []
    for tsn in ["contrast_free", "contrast"]:
        for dual in [0, 1]:
            for grp in ["cortical", "deep", "all"]:
                s = d[(d.tsnr == tsn) & (d.dual == dual)]
                if grp != "all":
                    s = s[s.group == grp]
                r = dict(tsnr=tsn, sources="2 simultaneous" if dual else "1", group=grp, n=len(s),
                         fus_detect_pct=100 * s.fus_detect.mean())
                for m, c in [("eeg", "EEG only"), ("tabi", "EEG + tABI"), ("fus", "fUSI only"), ("joint", "Joint")]:
                    e = s[f"err_{m}"]
                    r[f"err_{m}_median_mm"] = np.nanmedian(e)
                    r[f"err_{m}_p90_mm"] = np.nanpercentile(e, 90) if e.notna().any() else np.nan
                    r[f"err_{m}_pct_within_5mm"] = 100 * np.nanmean(e < 5) if e.notna().any() else np.nan
                for m in ["eeg", "fus", "joint", "tabi"]:
                    r[f"fastcorr_{m}_median"] = np.nanmedian(s[f"fast_{m}"])
                for m in ["eeg", "fus", "joint"]:
                    r[f"slowcorr_{m}_median"] = np.nanmedian(s[f"slow_{m}"])
                r["beta_pct_median"] = np.median(s.beta_pct)
                rows.append(r)
    summ = pd.DataFrame(rows)
    summ.round(3).to_csv(f"{FIG}/F3_localization_summary.csv", index=False)

    # Figure 1: % of sources found within 5 mm (misses count as failures), 2x2
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for r_, tsn in enumerate(["contrast_free", "contrast"]):
        for c_, dual in enumerate([0, 1]):
            ax = axes[r_, c_]
            s0 = d[(d.tsnr == tsn) & (d.dual == dual)]
            x = np.arange(2); w = 0.2
            for k, (m, lab) in enumerate([("eeg", "EEG only"), ("tabi", "EEG + tABI"), ("fus", "fUSI only"), ("joint", "Joint (fUSI + EEG)")]):
                vals, errs = [], []
                for grp in ["cortical", "deep"]:
                    e = s0[s0.group == grp][f"err_{m}"].fillna(999.0)
                    hit = (e < 5).values.astype(float)
                    p = hit.mean(); se = np.sqrt(p * (1 - p) / max(len(hit), 1))
                    vals.append(100 * p); errs.append(196 * se)
                ax.bar(x + (k - 1.5) * w, vals, w, yerr=errs, color=COL[lab], label=lab, capsize=3)
                for xi, mv in zip(x, vals):
                    ax.text(xi + (k - 1.5) * w, mv + 2, f"{mv:.0f}", ha="center", fontsize=9)
            ax.set_xticks(x); ax.set_xticklabels(["cortical (14-35 mm deep)", "deep (50-70 mm deep)"])
            ax.set_title(("contrast-free fUSI" if tsn == "contrast_free" else "fUSI + microbubbles") + ", " +
                         ("1 active source" if not dual else "2 simultaneous sources"), fontsize=12)
            ax.set_ylim(0, 100)
            if c_ == 0: ax.set_ylabel("sources found within 5 mm (%)")
    axes[0, 0].legend(fontsize=9, loc="upper right")
    fig.suptitle("Where is the active spot? EEG vs fUSI vs joint (synthetic network, 95% CI)", fontsize=14)
    fig.tight_layout(); fig.savefig(f"{FIG}/F3_fig1_localization_bars.png", dpi=200); plt.close(fig)

    # Figure 2: time course overlay
    cands = sorted(glob.glob(f"{OUT}/tc_example_contrast_[0-9].npz"))
    best = None
    for f in cands:
        zz = np.load(f)
        if int(zz["fus_det"]) and float(zz["err_joint"]) < 5 and (best is None or float(zz["err_eeg"]) > float(np.load(best)["err_eeg"])):
            best = f
    z = np.load(best or cands[0]); print("example", best)
    t = np.arange(len(z["truth"])) / float(z["fs"])
    def nz(x): x = x - x.mean(); return x / (x.std() + 1e-30)
    def al(x, ref): return x * np.sign(np.dot(x, ref))
    tr = nz(z["truth"])
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), gridspec_kw=dict(height_ratios=[2, 1.2]))
    ax[0].plot(t, tr, "k", lw=2, label="true neural activity")
    ax[0].plot(t, al(nz(z["eeg"]), tr) - 4, color=COL["EEG only"], label=f"EEG only (r = {abs(np.corrcoef(z['eeg'], z['truth'])[0,1]):.2f})")
    ax[0].plot(t, al(nz(z["joint"]), tr) - 8, color=COL["Joint (fUSI + EEG)"], label=f"joint (r = {abs(np.corrcoef(z['joint'], z['truth'])[0,1]):.2f})")
    ax[0].plot(t, nz(z["fus"]) * 0.5 - 12, color=COL["fUSI only"], label="fUSI only (2 frames/s, too slow)")
    ax[0].set_yticks([]); ax[0].set_xlabel("time (s)"); ax[0].set_ylim(-14, 7); ax[0].legend(fontsize=9, loc="upper right", ncol=4)
    ax[0].set_title(f"Fast time course at {z['name']} (1-40 Hz). EEG error {float(z['err_eeg']):.0f} mm, joint error {float(z['err_joint']):.0f} mm")
    ts = np.arange(len(z["truth_slow"])) / 2.0
    ax[1].plot(ts, nz(z["truth_slow"]), "k", lw=1.5, label="true synaptic drive (0.5 s bins)")
    ax[1].plot(ts, nz(z["fus_slow"]), color=COL["fUSI only"], label="fUSI power Doppler (CBV)")
    ax[1].set_xlabel("time (s)"); ax[1].set_yticks([]); ax[1].legend(fontsize=9, loc="upper right")
    ax[1].set_title("Slow view: fUSI follows the 20 s on / 20 s off blocks about 5 s late (haemodynamics)")
    fig.tight_layout(); fig.savefig(f"{FIG}/F3_fig2_timecourse_overlay.png", dpi=200); plt.close(fig)

    # Figure 5: error vs depth scatter
    fig, ax = plt.subplots(figsize=(8, 5))
    s0 = d[(d.dual == 0)]
    for tsn, mk in [("contrast_free", "o"), ("contrast", "^")]:
        s = s0[s0.tsnr == tsn]
        ax.scatter(s.depth, s.err_fus.fillna(100), marker=mk, s=18, alpha=0.6, color=COL["fUSI only"] if tsn == "contrast_free" else "#17becf",
                   label=f"fUSI only ({tsn.replace('_', '-')}; miss = 100)")
    s = s0[s0.tsnr == "contrast_free"]
    ax.scatter(s.depth, s.err_eeg, s=18, alpha=0.6, color=COL["EEG only"], label="EEG only")
    ax.set_yscale("symlog", linthresh=10); ax.set_xlabel("source depth below helmet scalp (mm)")
    ax.set_ylabel("localization error (mm)"); ax.legend(fontsize=9)
    ax.set_title("Localization error vs depth (1 active source)")
    fig.tight_layout(); fig.savefig(f"{FIG}/F3_fig5_error_vs_depth.png", dpi=200); plt.close(fig)
    return summ


# ============================================================ connectivity
def fc():
    d = pd.read_csv(f"{OUT}/fc_montecarlo_raw.csv")
    main = d[(d.rho == 0.9) & (d.shared == 0.3)]
    rows = []
    for (mode, T), s in main.groupby(["mode", "T"]):
        rows.append(dict(rho=0.9, shared=0.3, mode=mode, scan_min=T, n=len(s), fc_r_median=s.fc_r.median(),
                         fc_mae_median=s.fc_mae.median(),
                         personalized_pick_correct_pct=100 * s.pick_ok.mean(),
                         f3_correct_pct=100 * s.f3_ok.mean(),
                         personalized_frac_of_best_anticorr=s.frac_pick.mean(),
                         f3_frac_of_best_anticorr=s.frac_f3.mean(),
                         personalized_dist_mm_mean=s.dist_pick.mean(), f3_dist_mm_mean=s.dist_f3.mean(),
                         fc_best_mean=s.fc_best.mean(), fc_pick_mean=s.fc_pick.mean(), fc_f3_mean=s.fc_f3.mean()))
    for (rho, sh, mode, T), s in d[~((d.rho == 0.9) & (d.shared == 0.3))].groupby(["rho", "shared", "mode", "T"]):
        rows.append(dict(rho=rho, shared=sh, mode=mode, scan_min=T, n=len(s), fc_r_median=s.fc_r.median(),
                         fc_mae_median=s.fc_mae.median(), personalized_pick_correct_pct=100 * s.pick_ok.mean(),
                         f3_correct_pct=100 * s.f3_ok.mean(), personalized_frac_of_best_anticorr=s.frac_pick.mean(),
                         f3_frac_of_best_anticorr=s.frac_f3.mean(), personalized_dist_mm_mean=s.dist_pick.mean(),
                         f3_dist_mm_mean=s.dist_f3.mean(), fc_best_mean=s.fc_best.mean(),
                         fc_pick_mean=s.fc_pick.mean(), fc_f3_mean=s.fc_f3.mean()))
    summ = pd.DataFrame(rows)
    summ.round(3).to_csv(f"{FIG}/F3_connectivity_summary.csv", index=False)

    # Figure 3: true vs recovered FC matrices
    ex = np.load(f"{OUT}/fc_examples.npz")
    order = [SGACC] + DLPFC_IDX + [i for i in range(N) if i != SGACC and i not in DLPFC_IDX]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8))
    for ax, key, title in zip(axes, ["true", "contrast_free_5", "contrast_free_20"],
                              ["True FC (120 min, noise-free)", "fUSI, 5 min (contrast-free)", "fUSI, 20 min (contrast-free)"]):
        M = ex[key][np.ix_(order, order)].copy(); np.fill_diagonal(M, np.nan)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        ax.set_xticks(range(N)); ax.set_yticks(range(N))
        lab = [NAMES[i].replace("LDLPFC_", "DL-") for i in order]
        ax.set_xticklabels(lab, rotation=90, fontsize=6); ax.set_yticklabels(lab, fontsize=6)
        if key != "true":
            iu = np.triu_indices(N, 1)
            r = np.corrcoef(ex["true"][iu], ex[key][iu])[0, 1]
            title += f"\nr with truth = {r:.2f}"
        else:
            title += "\n"
        ax.set_title(title, fontsize=12)
    cb = fig.colorbar(im, ax=axes, shrink=0.8); cb.set_label("correlation (r)")
    fig.suptitle("Resting-state functional connectivity, one synthetic subject (sgACC and 6 left-DLPFC sites first)", fontsize=14)
    fig.savefig(f"{FIG}/F3_fig3_fc_matrices.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # Figure 4: target-selection accuracy vs scan time
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    styles = {"contrast_free": ("fUSI contrast-free", "#1f77b4", "o-"), "contrast": ("fUSI + microbubbles", "#17becf", "^-"),
              "fmri_ref": ("3T fMRI (reference, assumed)", "#2ca02c", "s--")}
    for mode, (lab, c, st) in styles.items():
        s = summ[(summ["mode"] == mode) & (summ.rho == 0.9) & (summ.shared == 0.3)].sort_values("scan_min")
        k = main[main["mode"] == mode].groupby("T").pick_ok
        n = k.count().values; p = k.mean().values
        se = np.sqrt(p * (1 - p) / n) * 100
        axes[0].errorbar(s.scan_min, s.personalized_pick_correct_pct, yerr=1.96 * se, fmt=st, color=c, label=lab, capsize=3)
        axes[1].plot(s.scan_min, 100 * s.personalized_frac_of_best_anticorr, st, color=c, label=lab)
    f3c = 100 * main.f3_ok.mean() / 1.0
    axes[0].axhline(f3c, color="#ff7f0e", lw=2, label=f"fixed Beam-F3 target ({f3c:.0f}%)")
    axes[0].axhline(100 / len(DLPFC_IDX), color="k", ls=":", lw=1, label="chance (1 of 6 sites)")
    axes[0].set_xlabel("resting scan time (min)"); axes[0].set_ylabel("best DLPFC site picked (% of subjects)")
    axes[0].set_title("Picks the true most-anticorrelated site"); axes[0].set_ylim(0, 100); axes[0].legend(fontsize=9)
    f3f = 100 * main.frac_f3.mean()
    axes[1].axhline(f3f, color="#ff7f0e", lw=2, label=f"fixed Beam-F3 target ({f3f:.0f}%)")
    axes[1].set_xlabel("resting scan time (min)"); axes[1].set_ylabel("% of best possible sgACC anticorrelation")
    axes[1].set_title("How good is the chosen target?"); axes[1].set_ylim(0, 105); axes[1].legend(fontsize=9)
    fig.suptitle("SAINT-style personalised DLPFC targeting from helmet fUSI (200 synthetic subjects)", fontsize=14)
    fig.tight_layout(); fig.savefig(f"{FIG}/F3_fig4_target_selection_vs_scantime.png", dpi=200); plt.close(fig)
    return summ


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    if os.path.exists(f"{OUT}/fc_montecarlo_raw.csv"):
        print(fc().round(3).to_string())
    if glob.glob(f"{OUT}/loc_raw_seed[0-8].csv"):
        print(loc().round(2).T.to_string())
