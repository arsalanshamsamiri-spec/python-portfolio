"""L3: accuracy statement for the best plan = histo_kill Monte Carlo (kill, stray volume) x monitor_safety (session risk)."""
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13})
HKD = "/mnt/project-files/science-fair/tumor-20min/histo_kill/"
MSD = "/mnt/project-files/science-fair/tumor-20min/monitor_safety/"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


rows = []
for f, margin in (("mc_intrinsic.csv", 1.5), ("mc_margin2_3cm.csv", 2.0)):
    d = pd.read_csv(HKD + f); d = d[(d.tumour_mm == 30) & (d.modality == "intrinsic")]
    for s, x in d.groupby("scenario"):
        k = int(x.complete_gtv_kill.sum()); n = len(x); lo, hi = wilson(k, n)
        rows.append(dict(aiming=s, dose_margin=margin, n=n, p_complete_kill=k / n, ci_lo=lo, ci_hi=hi,
                         tumour_destroyed_pct=x.gtv_destroyed_pct.mean(), aborted=x.aborted.mean(),
                         stray_beyond2mm_mL_mean=x.healthy_destroyed_beyond2mm_mL.mean(),
                         stray_beyond2mm_mL_p95=x.healthy_destroyed_beyond2mm_mL.quantile(0.95),
                         healthy_destroyed_total_mL=x.healthy_destroyed_mL.mean()))
mc = pd.DataFrame(rows)

m4 = pd.read_csv(MSD + "M4_offtarget_summary.csv")
def p_sess(model, loud, N):
    r = m4[(m4.model == model) & (m4.stray_loudness_min_dB == loud) & (m4.n_dmg_pulses == N)].iloc[0]
    return float(r.p_damage), float(r.p_damage_95ub)
risk = {"no monitoring": (0.185, 0.185),
        "corrected PAM, strays -15..0 dB, N 50": p_sess("corrected", -15.0, 50),
        "corrected PAM, strays -6..0 dB, N 50": p_sess("corrected", -6.0, 50),
        "corrected PAM, strays -6..0 dB, N 200": p_sess("corrected", -6.0, 200)}

best = mc[(mc.aiming == "ct_time_reversal") & (mc.dose_margin == 2.0)].iloc[0]
echo = mc[(mc.aiming == "echo_0p5mm") & (mc.dose_margin == 2.0)].iloc[0]
naive = mc[(mc.aiming == "naive") & (mc.dose_margin == 1.5)].iloc[0]
summary = []
for lab, (p, ub) in risk.items():
    for sess in (1, 2):
        p_any = 1 - (1 - p) ** sess
        summary.append(dict(monitoring=lab, sessions=sess, p_offtarget_event=round(p_any, 3),
                            p_complete_kill=round(best.p_complete_kill, 3),
                            p_complete_and_no_event=round(best.p_complete_kill * (1 - p_any), 3)))
mc.round(4).to_csv("accuracy_mc_3cm.csv", index=False)
pd.DataFrame(summary).to_csv("accuracy_combined.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(19, 6.2))
labs = ["Naive aiming\n(no feedback)", "Naive phases\n+ bubble feedback\n2× margin", "Echo map 0.5 mm\n+ feedback, 2×", "CT time reversal\n+ feedback, 2×"]
sel = [naive, mc[(mc.aiming == "naive_feedback") & (mc.dose_margin == 2.0)].iloc[0], echo, best]
pk = [r.p_complete_kill * 100 for r in sel]
err = [[(r.p_complete_kill - r.ci_lo) * 100 for r in sel], [(r.ci_hi - r.p_complete_kill) * 100 for r in sel]]
cols = ["#d1495b", "#c9a227", "#2a7ab9", "#1b5e20"]
axs[0].bar(range(4), pk, color=cols, edgecolor="k", yerr=err, capsize=4)
for i, v in enumerate(pk): axs[0].text(i, v + 6, f"{v:.0f}%", ha="center", fontweight="bold")
axs[0].set_xticks(range(4)); axs[0].set_xticklabels(labs, fontsize=8.5); axs[0].set_ylim(0, 115)
axs[0].set_ylabel("Whole tumour destroyed (% of virtual patients)"); axs[0].set_title("Complete kill, 3 cm tumour")
sv = [r.stray_beyond2mm_mL_mean for r in sel]; s95 = [r.stray_beyond2mm_mL_p95 for r in sel]
axs[1].bar(range(4), sv, color=cols, edgecolor="k"); axs[1].scatter(range(4), s95, color="k", marker="_", s=400, label="95th percentile", zorder=3)
for i, v in enumerate(sv): axs[1].text(i, max(v, s95[i]) + 0.09, f"{v:.2f} mL", ha="center", fontweight="bold")
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(labs, fontsize=8.5); axs[1].legend()
axs[1].set_ylabel("Healthy brain destroyed >2 mm past margin (mL)"); axs[1].set_title("Stray damage (planning errors)")
rl = list(risk.keys()); rv = [risk[k][0] * 100 for k in rl]
axs[2].barh(range(len(rl)), rv, color=["#d1495b", "#c9a227", "#2a7ab9", "#1b5e20"], edgecolor="k")
for i, v in enumerate(rv): axs[2].text(v + 0.4, i, f"{v:.1f}%", va="center", fontweight="bold")
axs[2].set_yticks(range(len(rl))); axs[2].set_yticklabels([k.replace(", ", "\n") for k in rl], fontsize=9.5); axs[2].invert_yaxis()
axs[2].set_xlabel("Sessions with any off-target damage event (%)"); axs[2].set_title("Stray-bubble events (monitor_safety)")
axs[2].set_xlim(0, 24)
fig.suptitle("Best plan: 95 % complete kill (95 % CI 84-99 %; every miss was a flagged abort), ~0.07 mL stray damage; 3-10 % of sessions still risk a stray-bubble event", fontsize=14)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig("figures/accuracy_best_plan.png", dpi=200); plt.close()
print(mc.round(3).to_string()); print(pd.DataFrame(summary).to_string())
