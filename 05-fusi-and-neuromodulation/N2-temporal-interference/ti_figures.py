"""N2 step 3: figures for TI results."""
import os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from ti_common import *

FIG = "/home/user/work/N2-temporal-interference/figs"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 13, "axes.labelsize": 12})
C = {"TI_focal": "#2a78d6", "TI_intense": "#86b6ef", "TI_multipair": "#1c5cab", "tACS_focal": "#eb6834",
     "tACS_intense": "#f4a582", "tACS_sameElectrodes": "#eda100"}
LBL = {"TI_focal": "TI (focal montage)", "TI_intense": "TI (max-intensity montage)", "tACS_focal": "tACS (best single pair)",
       "tACS_sameElectrodes": "tACS (same 4 electrodes)", "TI_multipair": "TI multi-electrode (up to 16)"}
seq = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
seq_o = LinearSegmentedColormap.from_list("orng", ["#fde0d2", "#f4a582", "#eb6834", "#b8461d", "#7a2a0f"])
TN = {"hippocampus": "Hippocampus (L)", "putamen": "Putamen / striatum (L)", "thalamus": "Thalamus (L)",
      "amygdala": "Amygdala (L)", "M1_hand": "M1 hand knob (L)"}

lf = load_lf(); S = setup(lf); lab = lf["lab"]; A = lf["affine"]; bidx = lf["bidx"]
df = pd.read_csv(f"{DATA}/ti_results.csv"); maps = dict(np.load(f"{DATA}/ti_maps.npz"))
if os.path.exists(f"{DATA}/ti_multielectrode.csv"):
    me = pd.read_csv(f"{DATA}/ti_multielectrode.csv"); mm = np.load(f"{DATA}/ti_multielectrode_maps.npz")
    df = df[df["mode"] != "TI_multipair"]
    for _, r in me.iterrows():
        maps[f"{r.target}__TI_multipair"] = mm[r.target]
    me = me.assign(mode="TI_multipair", groupA=me.electrodesA, groupB=me.electrodesB)
    df = pd.concat([df, me[["target", "mode", "groupA", "groupB", "target_Vm", "cortex999_Vm", "ratio", "focality_cm3", "carrier_cortex999_Vm"]]], ignore_index=True)

# ---------- Fig 1 validation
E = lf["E"]; names = list(lf["names"])
mont = [("C3", "Fp2"), ("C3", "C4"), ("F3", "F4"), ("T7", "T8"), ("Fp1", "O2")]
p99, p999 = [], []
for a, b in mont:
    n = np.linalg.norm(E[names.index(a)] - E[names.index(b)], axis=1)[S["cortex"]]
    p99.append(np.percentile(n, 99)); p999.append(np.percentile(n, 99.9))
fig, ax = plt.subplots(figsize=(8, 4.8))
x = np.arange(len(mont))
ax.axhspan(0.2, 0.5, color="#d9d9d9", alpha=0.6, lw=0)
ax.text(4.45, 0.35, "measured in humans\n0.2 to 0.5 V/m per mA\n(Opitz 2016; Huang 2017)", ha="right", va="center", fontsize=10, color="#444")
ax.bar(x - 0.18, p99, 0.34, color="#2a78d6", label="model, 99th percentile")
ax.bar(x + 0.18, p999, 0.34, color="#1c5cab", label="model, 99.9th percentile (peak)")
ax.set_xticks(x, [f"{a}-{b}" for a, b in mont]); ax.set_ylabel("Cortical field per 1 mA (V/m)")
ax.set_title("Validation: cortical field of 1 mA scalp montages in ernie")
ax.legend(frameon=False, loc="upper left"); ax.set_ylim(0, 1.0)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_validation_field_per_mA.png", dpi=200); plt.close(fig)
pd.DataFrame(dict(montage=[f"{a}-{b}" for a, b in mont], cortex_p99_Vm_per_mA=p99, cortex_p999_Vm_per_mA=p999)).to_csv(f"{DATA}/validation_field_per_mA.csv", index=False)

# ---------- maps
inv = np.linalg.inv(A)
def vol(v):
    V = np.full(lab.shape, np.nan); V[tuple(bidx.T)] = v; return V
def slices(V, c):
    i, j, k = np.round(inv @ np.r_[c, 1])[:3].astype(int)
    return [V[:, :, k].T, V[:, j, :].T, V[i, :, :].T]
def map_fig(t, modes, fn):
    c = S["centres"][t]
    bg = slices(lab.astype(float), c)
    fig, axs = plt.subplots(len(modes), 3, figsize=(12, 4.9 * len(modes)), gridspec_kw=dict(hspace=0.55))
    vmax = max(np.percentile(maps[f"{t}__{m}"][S["labs"] > 0], 99.5) for m in modes)
    for r, m in enumerate(modes):
        row = df[(df.target == t) & (df["mode"] == m)].iloc[0]
        sl = slices(vol(maps[f"{t}__{m}"]), c)
        cm = seq if m.startswith("TI") else seq_o
        for k, (b, s, ttl) in enumerate(zip(bg, sl, ["axial", "coronal", "sagittal"])):
            ax = axs[r, k]
            ax.imshow(b, origin="lower", cmap="gray_r", vmin=0, vmax=8, interpolation="nearest")
            im = ax.imshow(s, origin="lower", cmap=cm, vmin=0, vmax=vmax, interpolation="nearest")
            ij = np.round(inv @ np.r_[c, 1])[:3]
            xy = [(ij[0], ij[1]), (ij[0], ij[2]), (ij[1], ij[2])][k]
            ax.add_patch(plt.Circle(xy, ROI_R / 2, fill=False, ec="k", lw=1.5))
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{ttl}", fontsize=11)
            for sp_ in ax.spines.values(): sp_.set_visible(False)
        ga = json.loads(row.groupA); gb = json.loads(row.groupB)
        if ga and len(ga[0]) == 2:
            mtxt = "f1: " + ", ".join(f"{a} {i:+.2f}" for a, i in ga) + "\nf2: " + ", ".join(f"{a} {i:+.2f}" for a, i in gb) + " (mA)"
        else:
            mtxt = " + ".join(f"{a}-{b} {i:.1f} mA" for a, b, i in ga)
            if gb: mtxt += "  |  " + " + ".join(f"{a}-{b} {i:.1f} mA" for a, b, i in gb)
        q = "|E_AM| envelope" if m.startswith("TI") else "|E| amplitude"
        axs[r, 0].set_ylabel(f"{LBL[m]}\n{q}", fontsize=11)
        axs[r, 1].set_xlabel(f"{mtxt}\ntarget {row.target_Vm:.2f} V/m, cortex peak {row.cortex999_Vm:.2f} V/m, ratio {row.ratio:.2f}", fontsize=10)
        cb = fig.colorbar(im, ax=axs[r, :].tolist(), shrink=0.85, pad=0.01); cb.set_label("V/m (4 mA total)")
    fig.suptitle(f"{TN[t]} target (black circle, 5 mm): TI vs tACS in ernie (image left = patient left)", fontsize=14)
    fig.savefig(f"{FIG}/{fn}", dpi=200, bbox_inches="tight"); plt.close(fig)
map_fig("hippocampus", ["TI_focal", "TI_multipair", "tACS_focal"], "fig2_hippocampus_TI_vs_tACS_maps.png")
map_fig("putamen", ["TI_focal", "TI_multipair", "tACS_focal"], "fig3_putamen_TI_vs_tACS_maps.png")
map_fig("thalamus", ["TI_focal", "tACS_focal"], "figS_thalamus_maps.png")
map_fig("amygdala", ["TI_focal", "tACS_focal"], "figS_amygdala_maps.png")
map_fig("M1_hand", ["TI_focal", "tACS_focal"], "figS_M1_maps.png")

# ---------- Fig 4 target vs cortex
modes = ["TI_focal", "TI_intense", "TI_multipair", "tACS_focal", "tACS_sameElectrodes"]
tg = list(TN)
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
w = 0.16; x = np.arange(len(tg))
for i, m in enumerate(modes):
    d = df[df["mode"] == m].set_index("target").loc[tg]
    axs[0].bar(x + (i - 2) * w, d.ratio, w * 0.92, color=C[m], label=LBL[m])
    axs[1].bar(x + (i - 2) * w, d.target_Vm, w * 0.92, color=C[m])
    axs[1].scatter(x + (i - 2) * w, d.cortex999_Vm, marker="_", s=120, color="#222", zorder=3)
axs[0].axhline(1, color="#444", ls="--", lw=1); axs[0].text(4.45, 1.03, "target = cortex peak", ha="right", fontsize=10, color="#444")
axs[0].set_xticks(x, [TN[t].replace(" / ", "/\n") for t in tg], fontsize=10); axs[0].set_ylabel("Target field / cortex peak field")
axs[0].set_title("Selectivity (above 1 = target gets more than cortex)")
axs[1].set_xticks(x, [TN[t].replace(" / ", "/\n") for t in tg], fontsize=10); axs[1].set_ylabel("Field at target (V/m), 4 mA total")
axs[1].set_title("Target strength (bars) and cortex peak (black ticks)")
axs[0].set_ylim(0, 1.25)
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=10, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{FIG}/fig4_target_vs_cortex.png", dpi=200); plt.close(fig)

# ---------- Fig 5 carrier vs envelope
d = df[df["mode"] == "TI_focal"].set_index("target").loc[tg]
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.bar(x - 0.2, d.carrier_cortex999_Vm, 0.38, color="#86b6ef", label="2 kHz carrier, cortex peak")
ax.bar(x + 0.2, d.target_Vm, 0.38, color="#1c5cab", label="10 Hz envelope at target")
ax.set_xticks(x, [TN[t].replace(" / ", "/\n") for t in tg], fontsize=10); ax.set_ylabel("Field amplitude (V/m)")
ax.set_title("TI: the cortex still gets a strong kHz carrier field")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_carrier_vs_envelope.png", dpi=200); plt.close(fig)
print("figs done")

# ---------- Fig 8 v4 16-pad set vs unrestricted 64-electrode optimum
if os.path.exists(f"{DATA}/ti_v4_restricted.csv"):
    v4 = pd.read_csv(f"{DATA}/ti_v4_restricted.csv")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8)); x = np.arange(len(tg))
    for ax, col, ylab in [(axs[0], "ratio", "Target / cortex peak"), (axs[1], "target_Vm", "Target envelope (V/m), 4 mA")]:
        u = df[df["mode"] == "TI_focal"].set_index("target").loc[tg][col]
        v = v4[v4["mode"] == "v4_TI_focal"].set_index("target").loc[tg][col]
        ax.bar(x - 0.2, u, 0.38, color="#2a78d6", label="64 EEG sites (unrestricted)")
        ax.bar(x + 0.2, v, 0.38, color="#1baf7a", label="v4 CAD, 16 TI pads")
        for xi, a, b in zip(x, u, v): ax.text(xi + 0.2, b + 0.01, f"{100*b/a:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, [TN[t].replace(" / ", "/\n") for t in tg], fontsize=9); ax.set_ylabel(ylab)
    axs[0].set_title("Focal TI selectivity"); axs[1].set_title("Focal TI strength at target")
    axs[0].legend(frameon=False, fontsize=10)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig8_v4_pads_vs_unrestricted.png", dpi=200); plt.close(fig)
print("fig8 done")
