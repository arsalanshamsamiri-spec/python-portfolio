"""N2 step 6: app montage CSV + TI vs tACS vs LIFU comparison table (CSV + PNG)."""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ti_common import DATA, TARGETS
FIG = "/home/user/work/N2-temporal-interference/figs"
df = pd.read_csv(f"{DATA}/ti_results.csv"); me = pd.read_csv(f"{DATA}/ti_multielectrode.csv")
v4 = pd.read_csv(f"{DATA}/ti_v4_restricted.csv"); sens = pd.read_csv(f"{DATA}/skull_sensitivity_ranges.csv")
DF = {"hippocampus": (5, "theta, Violante 2023"), "putamen": (20, "beta, Wessel 2023"), "thalamus": (10, "alpha, assumed"),
      "amygdala": (5, "theta, assumed"), "M1_hand": (20, "beta, assumed")}
rows = []
def add(t, method, ga, gb, r, set_):
    s = sens[(sens.target == t) & (sens["mode"] == r.get("smode", ""))]
    rows.append(dict(target=t, mni_x=TARGETS[t][0], mni_y=TARGETS[t][1], mni_z=TARGETS[t][2], electrode_set=set_, method=method,
                     f1_Hz=2000 if gb else DF[t][0], f2_Hz=(2000 + DF[t][0]) if gb else "", beat_Hz=DF[t][0], beat_note=DF[t][1],
                     channel_A=ga, channel_B=gb, total_mA=4.0,
                     target_field_Vm=round(r["target_Vm"], 3), cortex_peak_Vm=round(r["cortex999_Vm"], 3), target_to_cortex=round(r["ratio"], 3),
                     ratio_range_skull=(f"{s.ratio_min.iloc[0]:.2f}-{s.ratio_max.iloc[0]:.2f}" if len(s) else ""),
                     target_range_skull_Vm=(f"{s.target_min.iloc[0]:.2f}-{s.target_max.iloc[0]:.2f}" if len(s) else ""),
                     volume_above_half_target_cm3=round(r["focality_cm3"], 0),
                     carrier_cortex_peak_Vm=(round(r["carrier_cortex999_Vm"], 2) if pd.notna(r.get("carrier_cortex999_Vm", np.nan)) else "")))
fmt = lambda g: "; ".join(f"{a}->{b} {i:.2f} mA" for a, b, i in json.loads(g))
for t in TARGETS:
    for mode, method in [("TI_focal", "TI 2-pair focal"), ("TI_intense", "TI 2-pair max intensity"), ("tACS_focal", "tACS best pair")]:
        r = df[(df.target == t) & (df["mode"] == mode)].iloc[0].to_dict(); r["smode"] = mode
        add(t, method, fmt(r["groupA"]), fmt(r["groupB"]) if json.loads(r["groupB"]) else "", r, "64 EEG (10-10)")
    r = me[me.target == t].iloc[0].to_dict()
    fe = lambda g: "; ".join(f"{a} {i:+.2f} mA" for a, i in json.loads(g))
    add(t, "TI multi-electrode", fe(r["electrodesA"]), fe(r["electrodesB"]), r, "64 EEG (10-10)")
    for mode, method in [("v4_TI_focal", "TI 2-pair focal"), ("v4_TI_intense", "TI 2-pair max intensity")]:
        r = v4[(v4.target == t) & (v4["mode"] == mode)].iloc[0].to_dict()
        add(t, method, fmt(r["groupA"]), fmt(r["groupB"]), r, "v4 16 TI pads")
out = pd.DataFrame(rows); out.to_csv(f"{DATA}/best_montages_per_target.csv", index=False); print(out.iloc[:, [0, 6, 7, 15, 16, 17]].to_string())

h = df[df.target == "hippocampus"].set_index("mode"); p = df[df.target == "putamen"].set_index("mode")
cmp = pd.DataFrame([
    ["Deep target field", f"{h.loc['TI_focal','target_Vm']:.2f} V/m hippo, {p.loc['TI_focal','target_Vm']:.2f} V/m putamen (envelope)",
     f"{h.loc['tACS_focal','target_Vm']:.2f} V/m hippo, {p.loc['tACS_focal','target_Vm']:.2f} V/m putamen", "0.2-0.6 MPa at focus (ITRUSST-safe, any depth)"],
    ["Target / cortex peak", f"{h.loc['TI_focal','ratio']:.2f} hippo, {p.loc['TI_focal','ratio']:.2f} putamen",
     f"{h.loc['tACS_focal','ratio']:.2f} hippo, {p.loc['tACS_focal','ratio']:.2f} putamen", "much greater than 1 (focal gain)"],
    ["Region above half target", f"{h.loc['TI_focal','focality_cm3']:.0f} cm3 (hippo)", f"{h.loc['tACS_focal','focality_cm3']:.0f} cm3 (hippo)",
     "about 0.01 cm3 (2 x 5 mm focus, v3.1 helmet; 4.9 x 18 mm single element, Legon 2014)"],
    ["Cortex side effect", f"2 kHz carrier {h.loc['TI_focal','carrier_cortex999_Vm']:.1f} V/m in cortex", "full low-frequency field in cortex", "skull heating; near-field cortex exposure low"],
    ["Human evidence", "Violante 2023 (hippocampus), Wessel 2023 (striatum)", "many trials; effects mostly cortical", "Legon 2018 (thalamus), Riis 2024 (subgenual cingulate)"],
    ["Helmet hardware", "4-ch isolated current source + pads (about $15-40k)", "same source", "already in helmet (594 elements)"],
], columns=["Metric", "TI (2 pairs, 4 mA)", "tACS (1 pair, 4 mA)", "LIFU (500 kHz helmet)"])
cmp.to_csv(f"{DATA}/comparison_TI_tACS_LIFU.csv", index=False)
fig, ax = plt.subplots(figsize=(15, 4.4)); ax.axis("off")
import textwrap
cells = [[textwrap.fill(str(c), 34) for c in row] for row in cmp.values]
tb = ax.table(cellText=cells, colLabels=list(cmp.columns), loc="center", cellLoc="left", colLoc="left",
              colWidths=[0.14, 0.29, 0.25, 0.32])
tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 3.0)
for (r_, c_), cell in tb.get_celld().items():
    cell.set_edgecolor("#bbb")
    if r_ == 0: cell.set_facecolor("#e8eef8"); cell.set_text_props(weight="bold")
ax.set_title("Deep-brain neuromodulation options on the SONIC-EEG helmet (ernie model, this work + literature)", fontsize=13, pad=12)
fig.tight_layout(); fig.savefig(f"{FIG}/fig7_comparison_table.png", dpi=200, bbox_inches="tight")
