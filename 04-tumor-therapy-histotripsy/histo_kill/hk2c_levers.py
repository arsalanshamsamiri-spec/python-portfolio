"""Step 2c: what would it take to treat a 3 cm tumour (+5 mm margin) in < 20 min? One lever at a time, then combined."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hk_common as H
import hk2_planner as P

best = np.load(H.OUT / "best_plans.npy", allow_pickle=True).item()
D = 30; R_ptv = D / 2 + 5
rows = []
for mod, b in best.items():
    ev = P.evaluate(mod, b["overdrive"], b["s_lat_mm"], b["s_ax_mm"], b["inset_mm"], R_ptv, D / 2)
    n0b = H.MOD[mod]["n0"]
    def t(T=0.4, cycles=2, n0=n0b, kill_frac=1.0, skull=40.0):
        H.SKULL_DIST = skull
        s = [P.schedule(mod, b["overdrive"], ev["n_spots"], ev["ppl_req_per_n0"] * n0 * kill_frac * 1.5, T, blk, cycles=cycles, R_ptv=R_ptv)
             for blk in (10, 15, 20)]
        H.SKULL_DIST = 40.0
        s = [x for x in s if x]
        return min(s, key=lambda d: d["time_min"]) if s else None
    lev = [("baseline (T 0.40, 2-cycle, 99 % kill)", {}),
           ("1-cycle pulses (half the heat)", dict(cycles=1)),
           ("skull T = 0.60 instead of 0.40", dict(T=0.6)),
           ("tumour 60 mm from skull (deep)", dict(skull=60.0)),
           ("accept 90 % kill instead of 99 %", dict(kill_frac=0.5)),
           (f"softer tissue (n0 {n0b/3:g} not {n0b:g})", dict(n0=n0b / 3)),
           ("1-cycle + deep + T 0.6", dict(cycles=1, skull=60.0, T=0.6)),
           ("1-cycle + T 0.6 + soft tissue", dict(cycles=1, T=0.6, n0=n0b / 3))]
    for name, kw in lev:
        s = t(**kw)
        rows.append(dict(modality=mod, tumour_mm=D, lever=name, time_min=round(s["time_min"], 1) if s else np.nan,
                         PRF_Hz=s["PRF_Hz"] if s else np.nan, skull_dT_C=s["skull_dT_C"] if s else np.nan,
                         pulses_per_spot=s["pulses_per_spot"] if s else np.nan))
        print(rows[-1])
H.A.write_csv(H.OUT / "levers_3cm.csv", rows)

fig, ax = plt.subplots(figsize=(13, 7))
names = [r["lever"] for r in rows if r["modality"] == "intrinsic"]
y = np.arange(len(names))
for k, (mod, c) in enumerate((("intrinsic", "#c0392b"), ("nanodroplet", "#2471a3"))):
    v = [r["time_min"] for r in rows if r["modality"] == mod]
    ax.barh(y + (k - 0.5) * 0.38, v, 0.38, color=c, label=mod)
    for yy, vv in zip(y, v):
        ax.text(vv * 1.04, yy + (k - 0.5) * 0.38, f"{vv:.0f}", va="center", fontsize=11)
ax.axvline(20, c="k", ls=":", lw=2); ax.text(20.5, len(names) - 0.45, "20 min", fontsize=13)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=12); ax.invert_yaxis(); ax.set_xscale("log")
ax.set_xlabel("treatment time for a 3 cm tumour + 5 mm margin (min, log scale)", fontsize=14)
ax.set_title("3 cm tumour (1.5× dose margin): no single lever reaches 20 min.\nIntrinsic gets there only with several levers together; droplets do not", fontsize=14)
ax.legend(fontsize=12, loc="upper right"); ax.grid(alpha=0.3, axis="x", which="both"); ax.tick_params(labelsize=12)
fig.tight_layout(); fig.savefig(H.FIG / "levers_3cm.png", dpi=200)
