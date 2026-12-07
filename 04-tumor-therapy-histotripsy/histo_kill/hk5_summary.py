"""Step 6: summarise the Monte Carlo (mc_*.csv) into a table and the accuracy figure."""
import csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hk_common as H

rows = []
for f in ("mc_intrinsic.csv", "mc_nanodroplet.csv"):
    p = H.OUT / f
    if p.exists():
        rows += list(csv.DictReader(open(p)))
SCEN = ["naive", "naive_bad", "naive_feedback", "echo_learned", "echo_0p5mm", "ct_time_reversal"]
LAB = {"naive": "naive aim\n(no feedback)", "naive_bad": "naive, bad skull\n(Day 9 3D)", "naive_feedback": "naive phases\n+ bubble feedback",
       "echo_learned": "echo map today\n(Day 14, 1.2 mm)", "echo_0p5mm": "echo map 0.5 mm\n(Day 13 goal)", "ct_time_reversal": "CT time reversal\n(Day 13c)"}

def fl(x):
    try: return float(x)
    except ValueError: return np.nan

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w

summ = []
for mod in ("intrinsic", "nanodroplet"):
    for D in (10, 20, 30, 40):
        for s in SCEN:
            rr = [r for r in rows if r["modality"] == mod and int(r["tumour_mm"]) == D and r["scenario"] == s]
            if not rr: continue
            n = len(rr); k = sum(r["complete_gtv_kill"] == "True" for r in rr)
            tt = np.array([fl(r["time_min"]) for r in rr])
            lo, hi = wilson(k, n)
            summ.append(dict(modality=mod, tumour_mm=D, scenario=s, n=n,
                             focal_peak_rel_mean=round(np.mean([fl(r["focal_peak_rel"]) for r in rr]), 3),
                             focus_shift_mm_mean=round(np.mean([fl(r["focus_shift_mm"]) for r in rr]), 2),
                             ptv_destroyed_pct=round(np.mean([fl(r["ptv_destroyed_pct"]) for r in rr]), 1),
                             gtv_destroyed_pct=round(np.mean([fl(r["gtv_destroyed_pct"]) for r in rr]), 2),
                             p_complete_kill=round(k / n, 3), p_complete_lo=round(lo, 3), p_complete_hi=round(hi, 3),
                             healthy_destroyed_mL=round(np.mean([fl(r["healthy_destroyed_mL"]) for r in rr]), 2),
                             healthy_beyond2mm_mL=round(np.mean([fl(r["healthy_destroyed_beyond2mm_mL"]) for r in rr]), 3),
                             p_aborted=round(np.mean([r.get("aborted") == "True" for r in rr]), 3),
                             time_median_min=round(float(np.nanmedian(tt)), 1) if np.isfinite(tt).any() else np.nan,
                             time_p90_min=round(float(np.nanpercentile(tt, 90)), 1) if np.isfinite(tt).any() else np.nan,
                             p_under_20min=round(float(np.mean(tt <= 20)), 3)))
H.A.write_csv(H.OUT / "mc_summary.csv", summ)
for r in summ:
    print(r["modality"], r["tumour_mm"], f'{r["scenario"]:17s}', "PTV", r["ptv_destroyed_pct"], "GTV", r["gtv_destroyed_pct"], "Pc", r["p_complete_kill"],
          "healthy", r["healthy_destroyed_mL"], ">2mm", r["healthy_beyond2mm_mL"], "abort", r["p_aborted"], "t", r["time_median_min"], r["time_p90_min"])

# ------- figure: 3 cm tumour, both modalities
fig, axs = plt.subplots(1, 3, figsize=(20, 6.5))
col = {"intrinsic": "#c0392b", "nanodroplet": "#2471a3"}
x = np.arange(len(SCEN))
for k, mod in enumerate(("intrinsic", "nanodroplet")):
    ss = {r["scenario"]: r for r in summ if r["modality"] == mod and r["tumour_mm"] == 30}
    if not ss: continue
    off = (k - 0.5) * 0.38
    pc = [ss[s]["p_complete_kill"] * 100 if s in ss else np.nan for s in SCEN]
    err = [[(ss[s]["p_complete_kill"] - ss[s]["p_complete_lo"]) * 100 for s in SCEN], [(ss[s]["p_complete_hi"] - ss[s]["p_complete_kill"]) * 100 for s in SCEN]]
    axs[0].bar(x + off, pc, 0.38, yerr=err, color=col[mod], capsize=3, label=mod)
    axs[1].bar(x + off, [ss[s]["gtv_destroyed_pct"] for s in SCEN], 0.38, color=col[mod], label=mod)
    axs[2].bar(x + off, [ss[s]["healthy_beyond2mm_mL"] for s in SCEN], 0.38, color=col[mod], label=mod)
axs[0].set_ylabel("chance the whole tumour is destroyed (%)", fontsize=13); axs[0].set_title("Complete kill (≥ 99.9 % of tumour at 99 % cell kill)", fontsize=13)
axs[1].set_ylabel("tumour volume destroyed (%)", fontsize=13); axs[1].set_title("Average share of tumour destroyed", fontsize=13)
axs[2].set_ylabel("stray damage > 2 mm outside the margin (mL)", fontsize=13); axs[2].set_title("Stray damage (healthy brain > 2 mm beyond tumour + 5 mm)", fontsize=13)
for a in axs:
    a.set_xticks(x); a.set_xticklabels([LAB[s] for s in SCEN], fontsize=10, rotation=30, ha="right"); a.tick_params(axis="y", labelsize=12)
    a.grid(alpha=0.3, axis="y"); a.legend(fontsize=11)
fig.suptitle("3 cm tumour, 60 simulated patients per bar (1.5× dose margin). Naive open-loop aiming fails; skull correction + bubble feedback works best for intrinsic", fontsize=14)
fig.tight_layout(); fig.savefig(H.FIG / "accuracy_naive_vs_corrected.png", dpi=200)

# ------- figure: complete kill and time vs size (4 key scenarios)
KEY = [("naive", "#7f8c8d"), ("naive_feedback", "#d68910"), ("echo_0p5mm", "#16a085"), ("ct_time_reversal", "#c0392b")]
fig, axs = plt.subplots(1, 2, figsize=(16, 6.5))
for mod, ls in (("intrinsic", "-"), ("nanodroplet", "--")):
    for s, c in KEY:
        rr = [r for r in summ if r["modality"] == mod and r["scenario"] == s]
        lab = LAB[s].replace(chr(10), " ")
        axs[0].plot([r["tumour_mm"] / 10 for r in rr], [r["p_complete_kill"] * 100 for r in rr], ls, marker="o", c=c, lw=2.2,
                    label=f"{'intrinsic' if mod == 'intrinsic' else 'droplets'}: {lab}")
        axs[1].plot([r["tumour_mm"] / 10 for r in rr], [min(r["time_median_min"], 2000) for r in rr], ls, marker="o", c=c, lw=2.2)
axs[0].set_xlabel("tumour diameter (cm)", fontsize=14); axs[0].set_ylabel("chance of complete kill (%)", fontsize=14)
axs[0].set_title("Complete kill vs size (solid = intrinsic, dashed = droplets)", fontsize=13)
axs[1].axhline(20, c="k", ls=":", lw=2); axs[1].text(3.3, 23, "20 min", fontsize=13); axs[1].set_yscale("log"); axs[1].set_ylim(10, 2500)
axs[1].set_xlabel("tumour diameter (cm)", fontsize=14); axs[1].set_ylabel("median treatment time (min, capped at 2000)", fontsize=14)
axs[1].set_title("Median time: only 1 cm tumours get near 20 min", fontsize=13)
for a in axs: a.grid(alpha=0.3, which="both"); a.tick_params(labelsize=12)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=10, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(H.FIG / "mc_vs_size.png", dpi=200)
