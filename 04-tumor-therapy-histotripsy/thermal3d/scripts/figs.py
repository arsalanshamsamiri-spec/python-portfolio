"""Figures for thermal3d (reads results/*.csv and cache_*.pkl; re-runs chosen plans for peak-T maps)."""
import sys, os, pickle, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#e34948"]
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.facecolor": "white"})
os.makedirs("figures", exist_ok=True)
STRIDE = 2


def rd(f):
    return list(csv.DictReader(open(f))) if os.path.exists(f) else []


def num(x):
    try:
        return float(x)
    except Exception:
        return np.nan


hist = rd(f"results/histotripsy_plans_s{STRIDE}.csv")
hT = rd(f"results/histotripsy_plans_s{STRIDE}_Tsweep.csv")
hifu = rd(f"results/hifu_plans_s{STRIDE}.csv")
hifuT = rd(f"results/hifu_plans_s{STRIDE}_Tsweep.csv")
cache_h = pickle.load(open(f"cache_hist_s{STRIDE}.pkl", "rb")) if os.path.exists(f"cache_hist_s{STRIDE}.pkl") else {}
cache_f = pickle.load(open(f"cache_hifu_s{STRIDE}.pkl", "rb")) if os.path.exists(f"cache_hifu_s{STRIDE}.pkl") else {}

# ---------------- 1. time to treat vs pulses/spot ----------------
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
for ax, lim, ttl in ((axs[0], "therapy_skull47", "Therapy limits: skull <= 47 C, off-target brain < 2 CEM43"),
                     (axs[1], "stim_plus2C", "Strict limit: nothing outside the target warms > 2 C")):
    j = 0
    for plan, mode, lab in (("intrinsic", "inter", "Histotripsy 26 MPa, interleaved"),
                            ("intrinsic", "seq", "Histotripsy 26 MPa, one octant at a time"),
                            ("intrinsic", "elec", "Histotripsy 26 MPa, steering only (no positioner)"),
                            ("nanodroplet", "inter", "Nanodroplet histotripsy 10.8 MPa")):
        rr = [r for r in hist if r["plan"] == plan and r["ordering"] == mode and r["limit"] == lim and not r["pause"] and r["T"] == "0.4"]
        rr = sorted(rr, key=lambda r: int(r["pulses_per_spot"]))
        if not rr:
            continue
        x = [int(r["pulses_per_spot"]) for r in rr]; y = [num(r.get("treatment_min")) for r in rr]
        ax.plot(x, y, "o-", c=C[j], lw=2, ms=8, label=lab); j += 1
    ax.axhline(20, ls="--", c="k", lw=1.5); ax.text(10.5, 21.5, "20-minute goal", fontsize=12)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([10, 50, 100]); ax.set_xticklabels(["10", "50", "100"])
    ax.set_xlabel("pulses per spot"); ax.set_title(ttl, fontsize=12)
axs[0].set_ylabel("fastest safe treatment time (min)")
axs[0].legend(loc="upper left")
fig.suptitle("3 cm tumour + 5 mm margin (33.5 cm3): fastest plan that keeps the skull and brain safe (T = 0.40)", fontsize=14)
fig.tight_layout(); fig.savefig("figures/time_vs_pulses_per_spot.png", dpi=200); plt.close(fig)

# ---------------- 2. T sweep ----------------
fig, ax = plt.subplots(figsize=(9, 5.6))
allh = hist + hT
j = 0
for plan, Np in (("intrinsic", 10), ("intrinsic", 50), ("intrinsic", 100), ("nanodroplet", 50)):
    rr = [r for r in allh if r["plan"] == plan and r["ordering"] == "inter" and not r["pause"] and r["limit"] == "therapy_skull47"
          and int(r["pulses_per_spot"]) == Np]
    rr = sorted(rr, key=lambda r: float(r["T"]))
    if rr:
        ax.plot([float(r["T"]) for r in rr], [num(r.get("treatment_min")) for r in rr], "o-", c=C[j], lw=2, ms=8,
                label=f"{'26 MPa' if plan == 'intrinsic' else 'nanodroplet'}, {Np} pulses/spot")
    j += 1
ax.axhline(20, ls="--", c="k"); ax.set_yscale("log")
ax.set_xlabel("skull pressure transmission T"); ax.set_ylabel("fastest safe time (min)")
ax.set_title("Less sound through the skull (low T) = more drive = more skull heat\n(flat parts: 5,000 pulses/s hardware cap; dashed: 20 min; k-Wave gives T = 0.29)", fontsize=12); ax.legend()
fig.tight_layout(); fig.savefig("figures/time_vs_transmission.png", dpi=200); plt.close(fig)


# ---------------- 3. temperature vs time for chosen plans ----------------
def best_key(plan, Np, mode, lim="therapy_skull47", T="0.4"):
    rr = [r for r in hist if r["plan"] == plan and r["ordering"] == mode and r["limit"] == lim and not r["pause"]
          and int(r["pulses_per_spot"]) == Np and r["T"] == T and r["feasible"] == "True"]
    return rr[0] if rr else None


panels = []
for plan, Np, mode in (("intrinsic", 10, "inter"), ("intrinsic", 50, "inter"), ("intrinsic", 100, "inter"), ("nanodroplet", 50, "inter")):
    r = best_key(plan, Np, mode)
    if r is None:
        continue
    R = float(r["total_pulse_rate_Hz"])
    thr = float(r["threshold_MPa"])
    cands = [(k, v) for k, v in cache_h.items() if k[1] == "hist" and k[2] == Np and k[3] == mode and k[4] == 0.4 and k[5] == thr and k[6] is None]
    if not cands:
        continue
    k, v = min(cands, key=lambda kv: abs(kv[0][7] - R))
    panels.append((f"{'26 MPa' if plan=='intrinsic' else 'Nanodroplet'} histotripsy, {Np} pulses/spot\n{v['treat_s']/60:.1f} min at {k[7]:.0f} pulses/s", v))
hifu_c = [(k, v) for k, v in cache_f.items() if k[1] == "hifu" and k[3] == 0.4 and k[5] is None and not k[6]]
if hifu_c:
    # the hottest drive that is still under 47 C skull, or the lowest drive tried
    ok = [kv for kv in hifu_c if kv[1]["skull_peak"] <= 47]
    k, v = max(ok, key=lambda kv: kv[0][2]) if ok else min(hifu_c, key=lambda kv: kv[0][2])
    panels.append((f"Thermal HIFU (CW), {594*(k[2]*1e6)**2*np.pi*0.005**2/3e6:.0f} W acoustic\n(highest drive with skull <= 47 C)", v))
if panels:
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(4.6 * n, 5), squeeze=False)
    for ax, (ttl, v) in zip(axs[0], panels):
        tr = v["trace"]; t = tr["t"] / 60
        ax.plot(t, tr["skull"], c=C[1], lw=2, label="skull (hottest point)")
        ax.plot(t, tr["scalp"], c=C[3], lw=2, label="scalp (hottest point)")
        ax.plot(t, tr["tumor_mean"], c=C[0], lw=2, label="tumour (average)")
        ax.plot(t, tr["off"], c=C[2], lw=2, label="brain outside target (hottest)")
        ax.axhline(47, ls="--", c="k", lw=1); ax.axhline(37, ls=":", c="grey", lw=1)
        ax.set_title(ttl, fontsize=11); ax.set_xlabel("time (min)")
    axs[0, 0].set_ylabel("temperature (C)"); axs[0, 0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Temperature during the fastest safe plans (dashed: 47 C skull limit; water 15 C)", fontsize=14)
    fig.tight_layout(); fig.savefig("figures/temperature_vs_time.png", dpi=200); plt.close(fig)

# ---------------- 4. HIFU trade-off ----------------
if hifu_c:
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for j, (dw, pz, lab) in enumerate((("uniform", None, "even sweep"), ("edge", None, "edge-weighted sweep"),
                                       ("edge", (20.0, 40.0), "edge-weighted, 20 s on / 40 s off"))):
        kv = sorted([(k, v) for k, v in cache_f.items() if k[1] == "hifu" and k[3] == 0.4 and k[4] == dw and k[5] == pz and not k[6]],
                    key=lambda kv: kv[0][2])
        if not kv:
            continue
        P = [594 * (k[2] * 1e6) ** 2 * np.pi * 0.005 ** 2 / 3e6 for k, _ in kv]
        axs[0].plot(P, [v["skull_peak"] for _, v in kv], "o-", c=C[j], lw=2, label=lab)
        axs[1].plot(P, [max(v["ptv_cem_min"], 1e-3) for _, v in kv], "o-", c=C[j], lw=2, label=lab)
    axs[0].axhline(47, ls="--", c="k"); axs[0].set_yscale("log"); axs[0].set_xscale("log")
    axs[0].set_xlabel("acoustic power (W)"); axs[0].set_ylabel("peak skull temperature (C)"); axs[0].set_title("Skull")
    axs[1].axhline(240, ls="--", c="k"); axs[1].set_yscale("log"); axs[1].set_xscale("log")
    axs[1].set_xlabel("acoustic power (W)"); axs[1].set_ylabel("lowest thermal dose in target (CEM43 min)")
    axs[1].set_title("Coolest point of tumour + margin (stops at 240 or 60 min)"); axs[1].legend()
    fig.suptitle("Thermal ablation with all 594 elements: the skull overheats before the whole target is cooked", fontsize=14)
    fig.tight_layout(); fig.savefig("figures/hifu_tradeoff.png", dpi=200); plt.close(fig)
print("figures done")

# ---------------- 5. ray model vs k-Wave source ----------------
kw = rd(f"results/histotripsy_plans_s{STRIDE}_kwave_kw.csv")
if kw:
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, lim, ttl in ((axs[0], "therapy_skull47", "Therapy limits (skull <= 47 C, brain < 2 CEM43)"),
                         (axs[1], "stim_plus2C", "Strict +2 C limit")):
        sets = [("ray model, T = 0.40", hist, "intrinsic", "0.4", C[0]),
                ("k-Wave field, T = 0.40", kw, "intrinsic", "0.4", C[1]),
                ("k-Wave field, its own T = 0.288", kw, "intrinsic", "0.288", C[2]),
                ("nanodroplet, k-Wave, T = 0.288", kw, "nanodroplet", "0.288", C[3])]
        for lab, src_, plan, T, c in sets:
            rr = sorted([r for r in src_ if r["plan"] == plan and r["ordering"] == "elec" and r["limit"] == lim and r["T"] == T and not r["pause"]],
                        key=lambda r: int(r["pulses_per_spot"]))
            rr = [r for r in rr if r["feasible"] == "True"]
            if rr:
                ax.plot([int(r["pulses_per_spot"]) for r in rr], [float(r["treatment_min"]) for r in rr], "o-", c=c, lw=2, ms=8, label=lab)
        ax.axhline(20, ls="--", c="k"); ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([10, 50, 100]); ax.set_xticklabels(["10", "50", "100"]); ax.set_xlabel("pulses per spot"); ax.set_title(ttl, fontsize=12)
    axs[0].set_ylabel("fastest safe time (min), steering only"); axs[1].set_ylabel("fastest safe time (min)"); axs[0].legend()
    fig.suptitle("The full-wave k-Wave field puts 3x hotter spots in the skull than the ray model: plans get slower", fontsize=14)
    fig.tight_layout(); fig.savefig("figures/kwave_vs_ray_time.png", dpi=200); plt.close(fig)
    print("kwave fig done")
