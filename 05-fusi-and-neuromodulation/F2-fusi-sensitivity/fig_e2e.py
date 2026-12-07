"""ROC + analytic-vs-simulated t for the end-to-end block-design runs."""
import os, glob, json; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from analyze import Sens, NOM, design, t_expected, Z_THR, hrf
from scipy.stats import norm
plt.rcParams.update({"font.size": 12})
files = sorted(glob.glob("e2e_*.npz"))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.8))
summ = {}
cols = ["#2ca02c", "#7f7f7f", "#1f77b4", "#d62728"]
for c, fn in zip(cols, files):
    d = np.load(fn); tag = fn[4:-4]
    t = d["t"].ravel(); a = d["act"].ravel().astype(bool)
    thr = np.linspace(-6, 15, 400)
    tpr = [(t[a] > h).mean() for h in thr]; fpr = [(t[~a] > h).mean() for h in thr]
    auc = np.mean(t[a][:, None] > t[~a][None, :]) + 0.5 * np.mean(t[a][:, None] == t[~a][None, :])
    f0 = float(d["f0"]); s = Sens(f"f{f0}_prf500")
    _, _, z = s(float(d["tnr"]), float(d["btr"]), np.sqrt(NOM["cvp"]**2 + (NOM["cvp_mb"]**2 if d["contrast"] else 0)))
    tt = np.arange(0, 300, 1.0); box = ((tt % 40) < 20).astype(float)
    r = np.convolve(box, hrf(np.arange(0, 30, 1.0)))[:len(tt)]; r /= r.max()
    tpred = float(t_expected(0.10, float(z), len(tt), np.var(r)))
    lab = tag.replace("_", " ").replace("noMB", "no contrast").replace("MB", "microbubbles").replace("0p5", "0.5")
    ax[0].plot(fpr, tpr, color=c, lw=2.2, label=f"{lab}: AUC {auc:.2f}")
    sens_at = float((t[a] > Z_THR).mean()); fp_at = float((t[~a] > Z_THR).mean())
    summ[tag] = dict(AUC=float(auc), t_active_mean=float(t[a].mean()), t_inactive_mean=float(t[~a].mean()), t_pred=tpred,
                     detect_rate_at_p001=sens_at, false_pos_rate_at_p001=fp_at, pred_detect=float(norm.cdf(tpred - Z_THR)),
                     n_active=int(a.sum()), n_inactive=int((~a).sum()), tnr=float(d["tnr"]), btr=float(d["btr"]))
    ax[1].hist(t[a], bins=np.linspace(-4, 7, 23), color=c, alpha=0.55, label=f"{lab} active")
    ax[1].hist(t[~a], bins=np.linspace(-4, 7, 23), color=c, alpha=0.9, histtype="step", lw=1.5, ls="--")
    ax[1].axvline(tpred, color=c, ls=":", lw=2)
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set_xlabel("false positive rate (inactive voxels)"); ax[0].set_ylabel("true positive rate (active voxels)")
ax[0].set_title("ROC, full IQ-level simulation: 10% CBV change, 5 min block design"); ax[0].legend(fontsize=10, loc="lower right"); ax[0].grid(alpha=0.3)
ax[1].axvline(Z_THR, color="k", lw=1); ax[1].text(Z_THR + 0.2, ax[1].get_ylim()[1] * 0.9, "p<0.001", fontsize=10)
ax[1].set_xlabel("voxel t-statistic"); ax[1].set_ylabel("voxels"); ax[1].set_title("t of active (filled) vs inactive (dashed) voxels\ndotted = analytic prediction from the sensitivity grid")
ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig("out/fig6_e2e_roc.png", dpi=200)
json.dump(summ, open("out/e2e_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
