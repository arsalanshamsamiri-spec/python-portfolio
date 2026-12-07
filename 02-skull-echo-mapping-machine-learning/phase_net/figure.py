"""Summary figure: per-slice test bars (naive, CT, oracle, phase-net) + val scatter. python phase_net/figure.py <method>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; LAB = HERE.parent
meth = sys.argv[1]
b = pd.read_csv(LAB / "results" / "baselines.csv").drop_duplicates(["slice", "method"], keep="last")
t = pd.read_csv(LAB / "results" / "phase_net_test.csv").drop_duplicates(["slice", "method"], keep="last")
P = pd.concat([b[["slice", "method", "at_target_pct"]], t[["slice", "method", "at_target_pct"]]]).pivot(index="slice", columns="method", values="at_target_pct")
cols = [("naive", "#9a9a9a", "naive (skull ignored)"), (meth, "#d0632b", "phase-net (echoes -> phases)"),
        ("ct", "#3a7bd5", "CT skull model"), ("oracle", "#222222", "full truth (oracle)")]
cols = [c for c in cols if c[0] in P]
fig, ax = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw=dict(width_ratios=[3, 1.2]))
x = np.arange(len(P)); wd = 0.8 / len(cols)
for k, (c, col, lab) in enumerate(cols):
    ax[0].bar(x + (k - (len(cols) - 1) / 2) * wd, P[c], wd, color=col, label=f"{lab}: mean {P[c].mean():.1f}%")
ax[0].set_xticks(x); ax[0].set_xticklabels(P.index, rotation=35, ha="right", fontsize=11)
ax[0].set_ylabel("pressure at 45 mm target (% of water)", fontsize=12); ax[0].legend(fontsize=11, loc="upper left")
nb = int((P[meth] > P["naive"]).sum())
ax[0].set_title(f"12 held-out occipital slices: phase-net beats naive on {nb}/12", fontsize=13)
v = pd.read_csv(HERE / "val_sims.csv").drop_duplicates(["slice", "method"], keep="last").pivot(index="slice", columns="method", values="at_target_pct")
if meth in v:
    ax[1].scatter(v["naive"], v[meth], s=50, color="#d0632b"); lim = [0, max(v.max().max(), 10) * 1.1]
    ax[1].plot(lim, lim, "k--", lw=1); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("naive (% of water)", fontsize=12); ax[1].set_ylabel("phase-net (% of water)", fontsize=12)
    ax[1].set_title(f"validation ernie slices (n={v[meth].notna().sum()})", fontsize=13)
fig.suptitle("Day 15 | phase-net: a CNN reads the helmet's echoes and outputs the 64 focusing phases directly (no skull model)", fontsize=13)
fig.tight_layout(); fig.savefig(HERE / "phase_net_summary.png", dpi=130)
print(P.round(1)); print(P.mean().round(2))
