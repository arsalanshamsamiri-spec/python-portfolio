"""N2 step 4: re-evaluate the chosen montages with skull conductivity 0.006 and 0.02 S/m
(range used in SimNIBS uncertainty work, Saturnino 2019; McCann 2019 review)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ti_common import *
df = pd.read_csv(f"{DATA}/ti_results.csv"); out = []
for tag, s in [("_skull0.006", 0.006), ("", 0.010), ("_skull0.02", 0.02)]:
    lf = load_lf(tag); S = setup(lf); E = lf["E"]; names = list(lf["names"])
    for _, r in df.iterrows():
        def fld(g):
            F = np.zeros_like(E[0], dtype=np.float64)
            for a, b, i in g: F += i * (E[names.index(a)] - E[names.index(b)])
            return F
        gA, gB = json.loads(r.groupA), json.loads(r.groupB)
        roi = S["rois"][r.target]
        if gB: v = ti_envelope(fld(gA), fld(gB))
        else: v = np.linalg.norm(fld(gA) + (fld(gB) if gB else 0), axis=1)
        if r["mode"] == "tACS_sameElectrodes": v = np.linalg.norm(fld(gA) + fld(gB), axis=1)
        tg = float(np.median(v[roi])); cp = float(np.percentile(v[S["cortex"]], 99.9))
        out.append(dict(skull_S_m=s, target=r.target, mode=r["mode"], target_Vm=tg, cortex999_Vm=cp, ratio=tg / cp))
o = pd.DataFrame(out); o.to_csv(f"{DATA}/skull_sensitivity.csv", index=False)
g = o.groupby(["target", "mode"]).agg(target_min=("target_Vm", "min"), target_max=("target_Vm", "max"),
                                      ratio_min=("ratio", "min"), ratio_max=("ratio", "max")).reset_index()
g.to_csv(f"{DATA}/skull_sensitivity_ranges.csv", index=False); print(g.to_string())
TN = ["hippocampus", "putamen", "thalamus", "amygdala", "M1_hand"]
fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(len(TN))
for i, (m, c, l) in enumerate([("TI_focal", "#2a78d6", "TI (focal)"), ("tACS_focal", "#eb6834", "tACS (best pair)")]):
    d = o[o["mode"] == m]
    for j, t in enumerate(TN):
        v = d[d.target == t].sort_values("skull_S_m").ratio.values
        ax.plot([j + (i - 0.5) * 0.3] * 2, [v.min(), v.max()], color=c, lw=6, solid_capstyle="round", label=l if j == 0 else None)
        ax.scatter(j + (i - 0.5) * 0.3, v[1], color="white", edgecolor=c, s=50, zorder=3)
ax.axhline(1, color="#444", ls="--", lw=1)
ax.set_xticks(x, ["Hippocampus", "Putamen", "Thalamus", "Amygdala", "M1 hand"]); ax.set_ylabel("Target / cortex peak")
ax.set_title("Skull conductivity 0.006 to 0.02 S/m (dot = 0.01)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("/home/user/work/N2-temporal-interference/figs/fig6_skull_sensitivity.png", dpi=200)
