"""tolerance figure from tolerance_<set>_c<corr>.csv files.  ./run.sh skull_model/tolfig.py <set> <corr> [corr2 ...]"""
import sys; sys.path.insert(0, "skull_model")
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
SM = Path("skull_model"); st = sys.argv[1]; corrs = sys.argv[2:]
LAB = {"eq": "Day 13 layered (d_water, d_soft, d_equiv)", "eqdip": "time + diploe (d_water, d_soft, d_equiv, d_diploe)",
       "peq": "phase-equivalent (d_water, d_soft, d_peq)", "eqspan": "time + geometric span (d_water, d_soft, d_equiv, d_span)"}
COL = {"eq": "#d0632b", "eqdip": "#3a7bd5", "peq": "#1f4e9c", "eqspan": "#8e5ab5"}
fig, axs = plt.subplots(1, len(corrs), figsize=(7.5 * len(corrs), 5.8), squeeze=False)
out = []
for ax, corr in zip(axs[0], corrs):
    d = pd.read_csv(SM / f"tolerance_{st}_c{corr}.csv")
    naive = d.groupby("case").naive.first().mean()
    for mod in [x for x in ["eq", "eqspan", "eqdip", "peq"] if x in set(d.model)]:
        q = d[d.model == mod].groupby(["sigma", "case"]).pct.mean().groupby("sigma")
        mu = q.mean(); ax.plot(mu.index, mu.values, "o-", color=COL[mod], lw=2.2, label=LAB[mod])
        # tolerance = largest sigma with mean >= naive + 8 (linear interpolation)
        s, y = mu.index.values, mu.values - (naive + 8)
        tol = next((s[i] + (s[i + 1] - s[i]) * y[i] / (y[i] - y[i + 1]) for i in range(len(s) - 1) if y[i] >= 0 > y[i + 1]),
                   s[-1] if y[-1] >= 0 else 0.0)
        out.append(dict(corr=corr, model=mod, tolerance_mm=round(tol, 2), at0=round(mu.values[0], 1)))
    ax.axhline(naive, color="#9e9e9e", ls="--", lw=1.5, label=f"naive ({naive:.1f}%)")
    ax.axhline(naive + 8, color="k", ls=":", lw=1.5, label="naive + 8 points")
    ax.set_xlabel("RMS error of EACH measured parameter (mm)", fontsize=12)
    ax.set_ylabel("pressure at target (% of water), mean", fontsize=12)
    ax.set_title(f"error smooth over {corr} elements ({float(corr)*0.75:.1f} mm)" if int(corr) > 0 else "independent error per element", fontsize=12)
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.suptitle(f"Noise tolerance of the skull models ({st} set, {d.case.nunique()} slices, {d.seed.max()+1} noise draws each)", fontsize=13)
fig.tight_layout(); fig.savefig(SM / f"tolerance_{st}.png", dpi=130)
print(pd.DataFrame(out).to_string())
