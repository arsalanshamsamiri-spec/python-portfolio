"""Step 2b: apply the best raster (from hk2_planner) to 1-4 cm tumours (+5 mm margin), sweep skull T,
the kill-model constant n0, and the pulse length (2 vs 1 cycle). Headline figure: time vs size with the 20 min line."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hk_common as H
from hk2_planner import evaluate, schedule, grid_for, SIZES

best = np.load(H.OUT / "best_plans.npy", allow_pickle=True).item()
N0 = {"intrinsic": (10, 30, 100), "nanodroplet": (100, 300, 500)}
rows = []
for mod, b in best.items():
    for D in SIZES:
        R_ptv = D / 2 + 5
        ev = evaluate(mod, b["overdrive"], b["s_lat_mm"], b["s_ax_mm"], b["inset_mm"], R_ptv, D / 2)
        for T in (0.2, 0.3, 0.4, 0.5, 0.6):
            for n0 in N0[mod]:
                for cyc, rob in ((2, 1.0), (2, 1.5), (1, 1.5)):
                    ppl_req = ev["ppl_req_per_n0"] * n0 * rob
                    sch = [schedule(mod, b["overdrive"], ev["n_spots"], ppl_req, T, blk, cycles=cyc, R_ptv=R_ptv) for blk in (10, 15, 20)]
                    sch = [s for s in sch if s]
                    base = dict(modality=mod, dose_margin=rob, tumour_mm=D, ptv_mL=round(4 / 3 * np.pi * R_ptv ** 3 / 1000, 1), T=T, n0=n0, cycles=cyc,
                                overdrive=b["overdrive"], s_lat_mm=b["s_lat_mm"], s_ax_mm=b["s_ax_mm"], n_spots=ev["n_spots"],
                                collateral_mL_ideal=ev["collateral_mL"], overshoot_mm=ev["overshoot_mm"])
                    if not sch:
                        rows.append(dict(base, feasible=False, time_min=np.nan)); continue
                    s = min(sch, key=lambda d: d["time_min"])
                    s["time_min"] = round(s["time_min"], 2)
                    rows.append(dict(base, feasible=True, **s))
        print(mod, D, ev, flush=True)
H.A.write_csv(H.OUT / "plan_by_size.csv", rows)

# ---------------- headline figure
fig, axs = plt.subplots(1, 2, figsize=(15, 6))
col = {"intrinsic": "#c0392b", "nanodroplet": "#2471a3"}
ax = axs[0]
for mod in best:
    for cyc, ls in ((2, "-"), (1, "--")):
        mid = [r for r in rows if r["modality"] == mod and r["T"] == 0.4 and r["n0"] == N0[mod][1] and r["cycles"] == cyc and r["dose_margin"] == 1.5]
        lo = [r for r in rows if r["modality"] == mod and r["T"] == 0.4 and r["n0"] == N0[mod][0] and r["cycles"] == cyc and r["dose_margin"] == 1.5]
        hi = [r for r in rows if r["modality"] == mod and r["T"] == 0.4 and r["n0"] == N0[mod][2] and r["cycles"] == cyc and r["dose_margin"] == 1.5]
        x = [r["tumour_mm"] / 10 for r in mid]
        ax.plot(x, [r["time_min"] for r in mid], ls, marker="o", c=col[mod], lw=2.5,
                label=f"{mod}, {cyc}-cycle pulses")
        if cyc == 2:
            ax.fill_between(x, [r["time_min"] for r in lo], [r["time_min"] for r in hi], color=col[mod], alpha=0.15)
ax.axhline(20, c="k", ls=":", lw=2); ax.text(3.2, 15, "20 min target", fontsize=13); ax.set_ylim(3, 3000)
ax.set_yscale("log"); ax.set_xlabel("tumour diameter (cm), +5 mm margin", fontsize=14); ax.set_ylabel("treatment time (min)", fontsize=14)
ax.set_title("Skull T 0.40, skull ≤ +4 °C & CEM43 ≤ 2 min, 1.5× dose margin.\nShaded = tissue toughness range (2-cycle)", fontsize=12)
ax.legend(fontsize=11); ax.grid(alpha=0.3, which="both"); ax.tick_params(labelsize=12)
ax = axs[1]
for mod in best:
    for D, mk in ((20, "s"), (30, "o"), (40, "^")):
        rr = [r for r in rows if r["modality"] == mod and r["tumour_mm"] == D and r["n0"] == N0[mod][1] and r["cycles"] == 2 and r["dose_margin"] == 1.5]
        ax.plot([r["T"] for r in rr], [r["time_min"] for r in rr], marker=mk, c=col[mod], lw=2, label=f"{mod}, {D//10} cm")
ax.axhline(20, c="k", ls=":", lw=2)
ax.set_ylim(10, 3e4); ax.set_yscale("log"); ax.set_xlabel("skull transmission T", fontsize=14); ax.set_ylabel("treatment time (min)", fontsize=14)
ax.set_title("Thinner/clearer skull = faster (missing point = element > 1 MPa)", fontsize=13)
ax.legend(fontsize=10, ncol=2); ax.grid(alpha=0.3, which="both"); ax.tick_params(labelsize=12)
fig.suptitle("Only ~1 cm tumours fit in 20 min (2 cm with 1-cycle pulses). Nanodroplets are slower, not faster", fontsize=15)
fig.tight_layout(); fig.savefig(H.FIG / "time_vs_size.png", dpi=200)
print("saved")
