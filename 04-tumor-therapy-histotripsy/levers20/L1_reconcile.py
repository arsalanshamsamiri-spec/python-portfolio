"""L1: why surgery_prep says 8 min and histo_kill says 153 min for the 3 cm tumour, and one agreed estimate."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lv_common import *

plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14})

# --- the two plans, side by side (numbers from the agents' CSVs) ---
A08 = dict(volume_mL=14.14, spots_per_mL=22737 / 33.51, pps=10, lesion_mm3=np.pi / 6 * 1.25 ** 2 * 2.75,
           spot_mm3=33.51e3 / 22737, PRF=200, overdrive=1.2, p_el=0.603, skull="+2.1 C (chosen, not maxed)")
HKp = dict(volume_mL=33.51, spots_per_mL=45985 / 33.51, pps=29.1, pps_1x=19.4, PRF=146, overdrive=1.6, p_el=0.803)
clouds_A08 = A08["pps"] * A08["lesion_mm3"] / A08["spot_mm3"]          # overlapping clouds per voxel
clouds_HK = 210.0                                                       # histo_kill notes (n0 30, 99 %, x1.5)
lesion_HK = clouds_HK / HKp["pps"] * (33.51e3 / 45985)                 # implied cloud volume per pulse (mm3)

f_vol = HKp["volume_mL"] / A08["volume_mL"]
f_margin = HKp["pps"] / HKp["pps_1x"]
f_clouds = (clouds_HK / f_margin) / clouds_A08
f_lesion = lesion_HK / A08["lesion_mm3"]
f_prf = A08["PRF"] / HKp["PRF"]
steps = [("surgery_prep: liquefy tumour only\n(14.1 mL, 10 pulses/spot, 200 Hz)", 8.0, None),
         ("Add the 5 mm margin\n(33.5 mL)", 8.0 * f_vol, f"×{f_vol:.2f}"),
         ("Kill model: 99 %% kill needs\n~140 vs ~%d clouds per voxel" % round(clouds_A08), 8.0 * f_vol * f_clouds, f"×{f_clouds:.2f}"),
         ("Bigger cloud per pulse\n(overdrive 1.6: %.1f vs %.1f mm³)" % (lesion_HK, A08["lesion_mm3"]), 8.0 * f_vol * f_clouds / f_lesion, f"÷{f_lesion:.2f}"),
         ("1.5× dose safety margin", 8.0 * f_vol * f_clouds / f_lesion * f_margin, f"×{f_margin:.2f}"),
         ("Pulse rate 146 vs 200 Hz\n(1.78× heat/pulse, CEM43 cap)", 8.0 * f_vol * f_clouds / f_lesion * f_margin * f_prf, f"×{f_prf:.2f}")]
with open("reconcile_8_vs_153.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "time_min", "factor"])
    for s, t, fa in steps:
        w.writerow([s.replace("\n", " "), round(t, 1), fa or ""])
    w.writerow(["histo_kill reported", 153.4, ""])

fig, ax = plt.subplots(figsize=(17, 6.5))
for i, (s, t, fa) in enumerate(steps):
    ax.bar(i, t, color="#2a7ab9" if i else "#c9a227", edgecolor="k")
    ax.text(i, t * 1.08, f"{t:.0f} min", ha="center", fontweight="bold")
    if fa:
        ax.text(i, t * 0.5, fa, ha="center", color="white", fontweight="bold")
ax.bar(len(steps), 153.4, color="#555555", edgecolor="k"); ax.text(len(steps), 153.4 * 1.08, "153 min", ha="center", fontweight="bold")
ax.axhline(20, color="red", ls="--", lw=2)
ax.set_yscale("log"); ax.set_ylim(4, 400)
ax.set_xticks(range(len(steps) + 1)); ax.set_xticklabels([s for s, _, _ in steps] + ["histo_kill\n(reported)"], fontsize=10)
ax.set_ylabel("3 cm tumour treatment time (min, log)")
ax.set_title("8 min vs 153 min: same physics, different job. Biggest gap = how many bubble clouds kill a voxel (×%.1f)" % f_clouds, fontsize=13)
ax.grid(axis="y", which="both", alpha=0.3)
plt.tight_layout(); plt.savefig("figures/reconcile_8_vs_153.png", dpi=200); plt.close()

# --- literature: overlapping clouds per voxel used for complete destruction ---
lit = [  # study, tissue, freq kHz, clouds per voxel (low, high), note
    ("Gerhardson 2017 (UMB)", "clot through human skull", 500, 5, 15, "50 pulses/point on lambda (3 mm) grid; 3.2-5.1 mL/min; skull < 4 C"),
    ("Duclos 2023 (IJH)", "mouse brain tumour", 1000, 10, 20, "damage plateaus at 10-20 pulses/point; more = more bleeding"),
    ("Lu 2024 (PMB)", "brain (design)", 750, 10, 10, "10 pulses per target, 1-cycle, 10 Hz"),
    ("A08 / surgery_prep", "model", 500, 15, 15, "10 pulses/spot at 0.7x lesion spacing"),
    ("Lu 2022 (pig brain, in vivo)", "brain", 700, 50, 100, "50 pulses/point on 1 mm grid (as cited by histo_kill)"),
    ("THIS WORK central", "brain/tumour", 500, 100, 100, "incl. 1.5x margin"),
    ("Haskell 2025 (UMB)", "ex vivo brain", 0, 100, 300, "near-complete by 30 pulses/point on 0.5 mm grid"),
    ("histo_kill (n0 30, 99 %)", "model", 500, 210, 210, "incl. 1.5x margin"),
]
with open("dose_literature.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["study", "tissue", "freq_kHz", "clouds_per_voxel_low", "clouds_per_voxel_high", "note"])
    w.writerows(lit)
fig, ax = plt.subplots(figsize=(12, 6))
for i, (s, ti, fr, lo, hi, note) in enumerate(lit):
    c = "#1b5e20" if "THIS" in s else ("#888888" if ti == "model" else "#2a7ab9")
    ax.plot([lo, hi], [i, i], lw=10, color=c, solid_capstyle="round")
    ax.text(hi * 1.15, i, f"{ti}", va="center", fontsize=10)
ax.set_xscale("log"); ax.set_xlim(3, 2000)
ax.set_yticks(range(len(lit))); ax.set_yticklabels([l[0] for l in lit], fontsize=11)
ax.set_xlabel("Overlapping bubble clouds per tissue voxel (estimated, log)")
ax.set_title("Published brain/clot protocols sit between the two agents: ~10-100 clouds per voxel")
ax.grid(axis="x", which="both", alpha=0.3); ax.invert_yaxis()
plt.tight_layout(); plt.savefig("figures/dose_literature.png", dpi=200); plt.close()

# --- agreed best estimate for the 3 cm tumour + 5 mm margin, with today's helmet assumptions ---
fix = HK[30][3] / plan_time(30, 2, "A08")
est = {}
for c in (2, 1):
    for k, d in DOSE.items():
        est[(c, k)] = plan_time(30, c, "A08", d) * fix
with open("agreed_estimate_3cm.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pulse_cycles", "dose_model", "time_min_noCooling_plus4C", "time_min_with_2x_margin_feedback"])
    for (c, k), t in est.items():
        acc = plan_time(30, c, "A08", DOSE[k], ACC[k]) * fix
        w.writerow([c, k, round(t, 1), round(acc, 1)])
print({k: round(v, 1) for k, v in est.items()})
print("factors vol %.2f clouds %.2f lesion %.2f margin %.2f prf %.2f -> %.1f" % (f_vol, f_clouds, f_lesion, f_margin, f_prf, steps[-1][1]))
print("clouds A08 %.1f, lesion A08 %.2f, lesion HK %.2f" % (clouds_A08, A08["lesion_mm3"], lesion_HK))
