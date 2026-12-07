"""Step 7: figures + CSVs for notes.md."""
import json, csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import fd_core as F
D = Path(__file__).parent; LF = D / "lf"; FIG = D / "figures"; FIG.mkdir(exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "axes.grid": False})
m = F.load_model(); lab = m["lab"]; tc = np.round(m["tc"]).astype(int)
tum = np.isin(lab, [20, 21]); head = lab > 0
pads = json.load(open(LF / "pads_summary.json"))
ttf = json.load(open(D / "ttf_eeg_results.json"))
I_OPT = 0.707


def lmi_pads(i):
    E = np.load(LF / f"pads_{i}_E.npy").astype(np.float32)
    return np.minimum(np.linalg.norm(E[0], axis=-1), np.linalg.norm(E[1], axis=-1)) * I_OPT / 100


maps = {"Optune standard layout\n(4 pads, 0.71 A)": lmi_pads(0),
        "Tumour-centred pads\n(4 pads, 0.71 A)": lmi_pads(6)}
Ee = np.load(LF / "eeg_full_E.npy").astype(np.float32)
maps["All 74 cap EEG electrodes\n(39 mA each, 1.45 A total)"] = np.minimum(np.linalg.norm(Ee[0], axis=-1), np.linalg.norm(Ee[1], axis=-1)) / 100
# helmet-14 map rebuilt from lead fields
_z = np.load(LF / "model_eeg.npz"); _P = np.load(LF / "phi_eeg.npy", mmap_mode="r"); _p = np.load(LF / "ttf_eeg_1.npz")
_sig = F.conductivity(_z["lab"], _z["gel"]); _E = []
for _I in (_p["I1"], _p["I2"]):
    _ph = np.zeros(lab.shape, np.float32); _ph.ravel()[_z["nodes"]] = np.asarray(_P).T @ _I[:-1]
    _E.append(np.linalg.norm(F.efield_flux(_ph, _sig), axis=-1))
maps["Only the 14 helmet EEG electrodes\n(39 mA each, 0.27 A total)"] = np.minimum(*_E) / 100
del _P

# ---- Fig 1: field slices ----
fig, axs = plt.subplots(2, 4, figsize=(19, 9.5), constrained_layout=True)
for j, (name, M) in enumerate(maps.items()):
    for r, (sl, lbl) in enumerate([((slice(None), slice(None), tc[2]), "axial"), ((slice(None), tc[1], slice(None)), "coronal")]):
        a = axs[r, j]
        img = np.where(head[sl], M[sl], np.nan).T
        im = a.imshow(img, origin="lower", cmap="magma", vmin=0, vmax=2.0)
        a.contour(tum[sl].T.astype(float), [0.5], colors="#1baf7a", linewidths=2.2)
        a.contour((lab[sl] > 0).T.astype(float), [0.5], colors="#888", linewidths=0.8)
        a.set_xticks([]); a.set_yticks([])
        if r == 0:
            a.set_title(name)
        if j == 0:
            a.set_ylabel(lbl + " slice through tumour")
cb = fig.colorbar(im, ax=axs, shrink=0.7, label="TTFields strength, weaker of 2 directions (V/cm rms)")
fig.suptitle("Tumour-centred pads or ALL 74 cap electrodes reach ~1 V/cm in the tumour (green outline); the 14 helmet electrodes reach only 0.2 V/cm\n"
             "axial and coronal slices through the tumour centre; colour capped at 2 V/cm (scalp is far above)", fontsize=15)
fig.savefig(FIG / "fig1_efield_slices.png"); plt.close(fig)

# ---- Fig 2: coverage histogram ----
fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
rows = []
bins = np.linspace(0, 2.5, 51)
for k, (name, M) in enumerate(maps.items()):
    v = M[tum]
    ax.hist(v, bins=bins, histtype="step", lw=2.4, color=C[k], label=f"{name.replace(chr(10), ' ')}: mean {v.mean():.2f} V/cm, {100*(v>=1).mean():.0f}% >= 1 V/cm")
    h, _ = np.histogram(v, bins)
    rows.append([name.replace("\n", " ")] + list(h))
ax.axvline(1.0, color="#52514e", ls="--"); ax.text(1.08, ax.get_ylim()[1] * 0.55, "1 V/cm target\n(Ballo 2019: 1.06)", color="#52514e")
ax.axvline(1.06, color="#52514e", ls=":", lw=1)
ax.set_xlabel("Field in tumour voxel, weaker of the 2 directions (V/cm rms)")
ax.set_ylabel("Tumour voxels (2 mm)")
ax.set_title("Tumour coverage at >= 1 V/cm: pads 51 %, all-cap EEG 44 %, 14 helmet electrodes 0 %")
ax.legend(fontsize=10.5, frameon=False, loc="upper right")
fig.savefig(FIG / "fig2_coverage_histogram.png"); plt.close(fig)
with open(D / "fig2_coverage_histogram.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config"] + [f"{b:.2f}-{b+0.05:.2f}" for b in bins[:-1]]); w.writerows(rows)

# ---- Fig 3: timeline ----
steps = [("Fit helmet, gel, EEG impedance + coupling check", 0, 2, C[6]),
         ("Skull map (pulse-echo) + register to MRI", 2, 4, C[0]),
         ("Map eloquent cortex: EEG evoked + tABI -> no-go zones", 4, 7, C[2]),
         ("Histotripsy: liquefy core (200 Hz, skull +2.1 C)", 7, 16, C[7]),
         ("Bubble/AE check of the lesion; re-shoot gaps", 16, 17, C[0]),
         ("Microbubbles IV + BBB opening of 3 mm margin (5-ALA on board)", 17, 20, C[1])]
mon = ("EEG seizure watch + cavitation listening (whole session)", 0, 20, "#9a9a95")
fig, ax = plt.subplots(figsize=(13, 5.6), constrained_layout=True)
for i, (n, a, b, c) in enumerate([mon] + steps):
    ax.barh(i, b - a, left=a, color=c, height=0.62, edgecolor="white")
    ax.text(a + 0.15 if b - a > 6 else b + 0.15, i, n, va="center", fontsize=10.5 if b - a < 15 else 11,
            color="white" if b - a > 6 and c != "#9a9a95" else "#0b0b0b")
ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(0, 30); ax.set_xticks(range(0, 21, 2))
ax.set_xlabel("Minutes into the session (patient awake; oral 5-ALA taken ~3 h before)")
ax.axvline(20, color="#e34948", lw=1.5, ls="--"); ax.text(20.2, 6.4, "20 min", color="#e34948")
ax.set_title("A 20-minute pre-surgical session: map, liquefy the core, open the margin for 5-ALA, then hand over to the surgeon")
fig.savefig(FIG / "fig3_session_timeline.png"); plt.close(fig)
with open(D / "fig3_session_timeline.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "start_min", "end_min"]); w.writerows([(n, a, b) for n, a, b, _ in [mon] + steps])

# ---- Fig 4: histotripsy liquefied volume vs time ----
pn = json.load(open(D / "presurgery_numbers.json")); vs = pn["v_spot_mm3"]
t = np.linspace(0, 20, 201)
fig, ax = plt.subplots(figsize=(10.5, 6), constrained_layout=True)
for k, (pps, rate, ls) in enumerate([(10, 200, "-"), (50, 200, "-"), (10, 500, "--"), (50, 500, "--")]):
    V = np.minimum(rate * t * 60 / pps * vs / 1000, 33.5)
    ax.plot(t, V, ls, color=C[k % 2 if rate == 200 else 2 + k % 2], lw=2.4,
            label=f"{pps} pulses/spot, {rate} Hz ({'skull +2.1 C' if rate == 200 else 'skull +5.3 C, skull CEM43 hits 2 min at ~9 min'})")
ax.axhline(14.1, color="#52514e", ls=":"); ax.text(0.3, 14.6, "whole 3 cm tumour (14.1 cm3)", color="#52514e")
ax.axhline(33.5, color="#52514e", ls=":"); ax.text(0.3, 32.0, "tumour + 5 mm margin (33.5 cm3)", color="#52514e")
ax.set_xlabel("Histotripsy time (min)"); ax.set_ylabel("Tissue liquefied (cm3)")
ax.set_ylim(0, 36); ax.set_xlim(0, 20)
ax.set_title("Incisionless debulking: 10 pulses/spot liquefies the whole tumour in 8 min;\n50 pulses/spot only half of it in 20 min at a skull-safe rate")
ax.legend(frameon=False, fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
fig.savefig(FIG / "fig4_histotripsy_debulk.png"); plt.close(fig)

# ---- Fig 5: field needed vs achievable (log) ----
eeg = ttf["Full 64-ch cap (74 sites, 10-10)"]; ep = ttf["electroporation"]
items = [("Helmet 14 EEG (39 mA each)", ttf["Helmet 14 EEG electrodes"]["LMiFI_Vcm"], C[3]),
         ("Full 64-ch cap EEG (39 mA each)", eeg["LMiFI_Vcm"], C[2]),
         ("Optune standard pads (0.71 A)", pads[[k for k in pads if pads[k]["i"] == 0][0]]["LMiFI_0707A_Vcm"], C[0]),
         ("Tumour-centred pads (0.71 A)", pads[[k for k in pads if pads[k]["i"] == 6][0]]["LMiFI_0707A_Vcm"], C[1])]
thr = [("TTFields dose (Ballo 2019)", 1.06), ("H-FIRE BBB opening (rat)", 113.5), ("Reversible electroporation (~400)", 400),
       ("H-FIRE ablation in vitro", 861)]
fig, ax = plt.subplots(figsize=(11, 5.8), constrained_layout=True)
ax.barh(range(len(items)), [v for _, v, _ in items], color=[c for *_, c in items], height=0.55)
for i, (n, v, _) in enumerate(items):
    ax.text(1.4, i, f"{n}: {v:.2f} V/cm", va="center", fontsize=11)
for n, v in thr:
    ax.axvline(v, color="#52514e", ls="--", lw=1); ax.text(v * 1.06, -0.45, n, rotation=90, va="bottom", fontsize=10, color="#52514e")
ax.set_xscale("log"); ax.set_xlim(0.05, 3000); ax.set_ylim(-0.5, len(items) - 0.5); ax.set_yticks([])
ax.set_xlabel("Mean field in tumour, weaker of 2 directions (V/cm rms, log scale)")
ax.set_title("Scalp electrodes can reach the TTFields dose (~1 V/cm) but are 100-1000x short of electroporation", pad=12)
fig.savefig(FIG / "fig5_field_vs_thresholds.png"); plt.close(fig)

# ---- Fig 6: TI ----
ti = json.load(open(D / "ti_results.json")); z = np.load(LF / "ti_maps.npz"); tv = np.round(z["target"]).astype(int)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
h = ti["Left hippocampus"]
for a, (M, nm) in zip(axs, [(z["tacs"], f"Ordinary tACS, {h['tACS_pair']} at 4 mA"),
                             (z["env"], f"TI envelope, {h['TI_pairs'][0]} + {h['TI_pairs'][1]}, 2 mA each")]):
    sl = (slice(None), tv[1], slice(None))
    img = np.where(lab[sl] > 0, M[sl], np.nan).T
    vmax = float(np.nanpercentile(img, 99.5))
    im = a.imshow(img, origin="lower", cmap="magma", vmin=0, vmax=vmax)
    a.plot(tv[0], tv[2], "o", mfc="none", mec="#1baf7a", ms=14, mew=2.5)
    a.set_title(nm, fontsize=12); a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=a, shrink=0.8, label="V/m")
fig.suptitle(f"Temporal interference: target/cortex ratio {h['TI_focality']:.2f} vs {h['tACS_focality']:.2f} for tACS "
             f"(left hippocampus, green circle; higher = more focal)", fontsize=14)
fig.savefig(FIG / "fig6_temporal_interference.png"); plt.close(fig)
print("figures done")
