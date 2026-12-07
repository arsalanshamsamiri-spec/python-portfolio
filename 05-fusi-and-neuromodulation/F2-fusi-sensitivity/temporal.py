"""v4 CAD check: 2 MHz row-column arrays on the temporal windows. Compare 0.5-2.5 MHz through ernie's temporal bone."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, csv, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from analyze import Sens, NOM, tnr_btr, mdc, p_detect
plt.rcParams.update({"font.size": 12})
DELTA = json.load(open("out/calibration_rabut2024.json"))["delta_dB"]
FR = [0.5, 1.0, 1.5, 2.0, 2.5]
COL = {0.5: "#1f77b4", 1.0: "#2ca02c", 1.5: "#ff7f0e", 2.0: "#9467bd", 2.5: "#d62728"}
S = {f: Sens(f"f{f}_prf500") for f in FR}
tt = np.load("ernie_temporal_thickness.npz"); TH = np.r_[tt["T7"], tt["T8"]]; TH = TH[(TH > 0.5)]
SK = float(np.median(TH))
rng = np.random.default_rng(3); N = 400
MC = dict(tnr0=rng.uniform(55, 75, N) + DELTA, a_brain=rng.uniform(0.5, 0.8, N), n_brain=np.full(N, 1.3), a_skull=rng.uniform(10, 26, N),
          n_skull=rng.uniform(1.0, 1.3, N), iface_db=np.full(N, 1.4), ab_sd_mm=rng.uniform(0.3, 1.0, N), n_patch=np.full(N, 10.0),
          btr75=rng.uniform(-50, -35, N), dn=rng.uniform(1.0, 2.5, N), G_mb=rng.uniform(9, 30, N), cvp=rng.uniform(0.02, 0.06, N), cvp_mb=np.full(N, 0.02))
SKMC = rng.choice(TH, N)
NOMC = dict(NOM); NOMC["tnr0"] += DELTA
GEL_DB = 0.6       # 6 mm hydrogel pad, two-way (~0.5 dB/cm at 2 MHz)
def z(f, d, sk, con, p, rca_db=0.0, vox=3.0):
    tnr, btr = tnr_btr(f, np.maximum(d - sk, 1), sk, con, p)
    tnr = tnr - GEL_DB - rca_db
    nav = max(1.0, (vox / (2 * 1.54 / f)) ** 2)
    cvp = np.sqrt(np.asarray(p["cvp"]) ** 2 + (np.asarray(p["cvp_mb"]) ** 2 if con else 0))
    return S[f](tnr, btr, cvp, nav)[2]
D = np.arange(10, 91, 5.0)
rows = []
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
for k, con in enumerate([False, True]):
    for f in FR:
        nomv = []; 
        for d in D:
            zn = z(f, d, SK, con, NOMC); zr = z(f, d, SK, con, NOMC, rca_db=6.0); zm = z(f, d, SKMC, con, MC)
            zf = z(f, d, SK, con, NOMC, vox=2 * 1.54 / f)  # native 2-lambda voxel
            m = 100 * float(mdc(zn)); nomv.append(m)
            rows.append(dict(freq_MHz=f, contrast=int(con), depth_mm=d, temporal_bone_mm=round(SK, 2), MDC_pct_3mm=round(m, 2),
                             MDC_pct_3mm_RCA_minus6dB=round(100 * float(mdc(zr)), 2), MDC_pct_MC_p50=round(100 * np.median(mdc(zm)), 2),
                             MDC_pct_MC_p90=round(100 * np.percentile(mdc(zm), 90), 2), native_voxel_mm=round(2 * 1.54 / f, 2),
                             MDC_pct_native_voxel=round(100 * float(mdc(zf)), 2), Pdet10_10min=round(float(p_detect(0.10, zn)), 3)))
        ax[k].semilogy(D, nomv, "-o", ms=4, lw=2.4 if f == 2.0 else 1.6, color=COL[f], label=f"{f} MHz")
    ax[k].axhline(5, color="k", ls=":", lw=1); ax[k].axhline(20, color="k", ls="--", lw=0.8)
    ax[k].set_ylim(1, 1000); ax[k].grid(alpha=0.3, which="both"); ax[k].set_xlabel("depth below scalp (mm)")
    ax[k].set_title(("WITH microbubbles" if con else "No contrast") + f": temporal window ({SK:.1f} mm bone)")
ax[0].set_ylabel("min. detectable CBV change (%), 3 mm voxel, 10 min")
ax[1].legend(title="frequency")
fig.suptitle("v4 temporal-window probes: which frequency? (nominal; dotted 5%, dashed 20%)", fontsize=13)
fig.tight_layout(); fig.savefig("out/fig7_temporal_window_frequency.png", dpi=200)
with open("out/temporal_window_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("temporal bone median", SK)
for r in rows:
    if r["depth_mm"] in (20, 40, 60, 80): print(r)
