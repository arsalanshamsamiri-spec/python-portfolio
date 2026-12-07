"""
B2 (bbb_drug): BBB-opening safe window, full v3.1 helmet vs the Day 15 48 mm patch.

Thresholds (500 kHz, MI = PNP[MPa] / sqrt(f[MHz])):
  opening   MI 0.46 -> 0.325 MPa   (McDannold et al. 2008, Ultrasound Med Biol 34:834; threshold tracks MI 0.26-2 MHz)
  danger    MI 0.80 -> 0.566 MPa   (assumption: onset of inertial cavitation / micro-haemorrhage with Definity-type
                                    bubbles; rodent literature ~MI 0.8-1.0. Clinical ExAblate BBB trials avoid it by
                                    backing off when cavitation is first detected, e.g. Mainprize 2019: 50 % of the power
                                    at which cavitation appeared)
  FDA diagnostic limit MI 1.9 (1.34 MPa) applies to scalp in any case.
Patch numbers come from Day 15 (full k-Wave 3D through ernie, results/day15_bbb_window.csv).
Helmet numbers from B1 (semi-analytic field, see B1 docstring), swept over skull transmission T.
Scalp worst case includes the skull-reflection standing wave (x1.55).
"""
from pathlib import Path
import csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
CODE = Path("/home/user/work/sonic-eeg-code")
P_OPEN, P_DANGER, P_FDA = 0.46 * 0.5 ** 0.5, 0.8 * 0.5 ** 0.5, 1.9 * 0.5 ** 0.5
REFL = 1.55
TARGET_R = 2.5          # mm, aim sphere (as Day 15)
OFF_R = 10.0            # mm, "off-target" brain = farther than this from the aim point

d = np.load(RES / "B1_fields.npz")
tc, G = d["tc"], float(d["G_water"])
bi = d["brain_idx"].astype(float); rb = np.linalg.norm(bi - tc, axis=1)
T_list = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
T_BASE = 0.40
a02 = CODE / "ablate/results/A02_full_helmet_3d.csv"
if a02.exists():
    rr = list(csv.DictReader(open(a02)))
    keyT = [k for k in rr[0] if k.lower().startswith("t") or "transmission" in k.lower()]
    print("A02 found, columns:", list(rr[0]))
    try:
        vals = [float(r[keyT[0]]) for r in rr if r[keyT[0]]]
        T_BASE = float(np.median(vals)); T_list = sorted(set(T_list + [round(T_BASE, 3)]))
        print("using A02 T =", T_BASE)
    except Exception as e:
        print("could not parse A02 T:", e)

# ---- patch (Day 15 k-Wave) ----
p15 = [r for r in csv.DictReader(open(CODE / "results/day15_bbb_window.csv")) if r["method"] == "time_reversal"]
drv = np.array([float(r["drive_MPa"]) for r in p15]); pt = np.array([float(r["target_pressure_MPa"]) for r in p15])
ps = np.array([float(r["soft_tissue_max_MPa"]) for r in p15]); pb = np.array([float(r["brain_max_MPa"]) for r in p15])
patch_scalp_ratio = float(np.median(ps / pt))
patch = dict(open_focal=P_OPEN, scalp_limit_focal=P_DANGER / patch_scalp_ratio, brain_limit_focal=P_DANGER,
             scalp_ratio=patch_scalp_ratio)
patch["upper"] = min(patch["scalp_limit_focal"], patch["brain_limit_focal"])
patch["ratio"] = patch["upper"] / P_OPEN
print(f"Patch (Day 15 k-Wave): scalp/focus = {patch_scalp_ratio:.2f} -> window x{patch['ratio']:.2f} (limit: scalp)")

rows = []
for method in ("tr", "naive"):
    fine = d[f"fine_{method}"]; c = fine.shape[0] // 2
    g = d["fine_g"]; FX, FY, FZ = np.meshgrid(g, g, g, indexing="ij"); rf = np.sqrt(FX**2 + FY**2 + FZ**2)
    tgt_rel = float(fine[rf <= TARGET_R].min())          # weakest point of the aim sphere (relative to TR focus)
    tgt_ctr = float(fine[c, c, c])
    b = d[f"brain_{method}"]
    off_max = float(b[rb > OFF_R].max())
    s_max = float(d[f"soft_{method}"].max()); k_max = float(d[f"skull_{method}"].max())
    for T in T_list:
        # everything in "in-situ TR focal pressure" units p_f = T * G * p_el
        f_open = P_OPEN / tgt_ctr                         # p_f at which the aim point opens
        f_full = P_OPEN / tgt_rel                         # ... at which the whole 2.5 mm aim sphere opens
        lim = dict(focus=P_DANGER / float(fine.max()), offbrain=P_DANGER / off_max,
                   scalp=P_DANGER * T / (REFL * s_max), scalp_noRefl=P_DANGER * T / s_max,
                   scalp_FDA=P_FDA * T / (REFL * s_max))
        upper = min(lim["focus"], lim["offbrain"], lim["scalp"])
        limiter = min(("focus", "offbrain", "scalp"), key=lambda k: lim[k])
        # operating point: geometric middle of the window
        p_op = np.sqrt(f_open * upper) if upper > f_open else np.nan
        opened = (b * p_op >= P_OPEN) & (b * p_op < P_DANGER) if p_op == p_op else np.zeros_like(b, bool)
        rows.append(dict(method=method, T=T, aim_point_rel=round(tgt_ctr, 3), peak_rel=round(float(fine.max()), 3),
                         peak_offset_mm=round(float(rf.ravel()[fine.argmax()]), 2),
                         focal_open_MPa=round(f_open, 3), focal_open_whole_aim_MPa=round(f_full, 3),
                         limit_focus_MPa=round(lim["focus"], 3), limit_offtarget_brain_MPa=round(lim["offbrain"], 3),
                         limit_scalp_MPa=round(lim["scalp"], 3), limit_scalp_no_reflection_MPa=round(lim["scalp_noRefl"], 3),
                         scalp_over_focus_ratio=round(REFL * s_max / T * 1.0 / 1.0, 3),
                         window_ratio=round(upper / f_open, 3), limiter=limiter,
                         scalp_headroom=round(lim["scalp"] / f_open, 2),
                         operating_focal_MPa=round(p_op, 3), operating_MI=round(p_op / 0.5 ** 0.5, 3),
                         element_MPa_at_operating=round(p_op / (T * G), 4),
                         scalp_MPa_at_operating=round(REFL * s_max * p_op / T, 3),
                         skull_incident_MPa_at_operating=round(k_max * p_op / T, 3),
                         opened_uL_per_spot=round(float((fine * p_op >= P_OPEN).sum()) * 0.125, 1),
                         opened_uL_at_95pct_danger=round(float((fine * 0.95 * lim['focus'] >= P_OPEN).sum()) * 0.125, 1),
                         opened_offtarget_uL=round(float((opened & (rb > OFF_R)).sum()), 0)))
RES.mkdir(exist_ok=True)
with open(RES / "B2_safe_window.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    w.writerow(dict(method="PATCH_day15_kwave", T="(k-Wave)", scalp_over_focus_ratio=round(patch_scalp_ratio, 3),
                    focal_open_MPa=round(P_OPEN, 3), limit_scalp_MPa=round(patch["scalp_limit_focal"], 3),
                    limit_focus_MPa=round(P_DANGER, 3), window_ratio=round(patch["ratio"], 3), limiter="scalp",
                    scalp_headroom=round(patch["scalp_limit_focal"] / P_OPEN, 2)))
for r in rows:
    if r["T"] in (0.2, 0.3, T_BASE, 0.6):
        print(f"{r['method']:<6} T={r['T']:.2f}: opens at focal {r['focal_open_MPa']} MPa, window x{r['window_ratio']} "
              f"(limit {r['limiter']}); scalp/focus {r['scalp_over_focus_ratio']}, scalp headroom x{r['scalp_headroom']}; "
              f"element {r['element_MPa_at_operating']*1000:.1f} kPa; opened/spot {r['opened_uL_per_spot']:.0f} uL, "
              f"off-target {r['opened_offtarget_uL']:.0f} uL")

# ---------------- figure 1: window bars, helmet vs patch ----------------
fig, axs = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw=dict(width_ratios=[1.05, 1]))
ax = axs[0]
bars = [("48 mm patch\n(Day 15, k-Wave)", P_OPEN, P_DANGER, patch["scalp_limit_focal"])]
for T in (0.25, T_BASE, 0.5):
    r = [x for x in rows if x["method"] == "tr" and abs(x["T"] - T) < 1e-9][0]
    bars.append((f"Full helmet\nT = {T:.2f}", r["focal_open_MPa"], r["limit_focus_MPa"], r["limit_scalp_MPa"]))
for i, (lbl, lo, hi_brain, hi_scalp) in enumerate(bars):
    hi = min(hi_brain, hi_scalp)
    ax.add_patch(plt.Rectangle((i - 0.3, lo), 0.6, hi - lo, color="#2a9d8f", alpha=0.85))
    ax.plot([i - 0.38, i + 0.38], [hi_scalp] * 2, c="#d62828", lw=3)
    ax.plot([i - 0.38, i + 0.38], [hi_brain] * 2, c="#264653", lw=2, ls="--")
    ax.text(i, hi + 0.02 if hi_scalp > hi else hi_scalp + 0.02, f"x{hi/lo:.2f}", ha="center", fontsize=13, weight="bold")
    if hi_scalp > 1.25:
        ax.annotate(f"scalp limit\n{hi_scalp:.1f} MPa (off chart)", (i, 1.42), ha="center", va="top", fontsize=10, color="#d62828")
ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=11)
ax.set_ylim(0, 1.45); ax.set_ylabel("in-situ pressure at the focus (MPa)", fontsize=12)
ax.axhline(P_OPEN, c="0.5", lw=0.8, ls=":")
ax.plot([], [], c="#d62828", lw=3, label="scalp hits MI 0.8 (with skull echo)")
ax.plot([], [], c="#264653", lw=2, ls="--", label="focus itself hits MI 0.8")
ax.add_patch(plt.Rectangle((0, 0), 0, 0, color="#2a9d8f", label="safe window (opens, nothing in danger)"))
ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(0.0, 0.62))
ax.set_title("The full helmet removes the scalp limit", fontsize=14)
ax = axs[1]
tr = [x for x in rows if x["method"] == "tr"]
ax.plot([x["T"] for x in tr], [x["scalp_over_focus_ratio"] for x in tr], "o-", c="#2a9d8f", lw=2.5, label="full helmet (time reversal)")
nv = [x for x in rows if x["method"] == "naive"]
ax.plot([x["T"] for x in nv], [x["scalp_over_focus_ratio"] / x["aim_point_rel"] for x in nv], "s--", c="#e76f51", lw=2,
        label="full helmet, naive aiming (vs aim point)")
ax.axhline(patch_scalp_ratio, c="#d62828", lw=2, ls="-.", label=f"48 mm patch (Day 15): {patch_scalp_ratio:.2f}")
ax.axhline(P_DANGER / P_OPEN, c="0.3", lw=1, ls=":", label="above this the scalp is in danger\nbefore the focus even opens")
ax.set_xlabel("skull transmission T (focal pressure / water)", fontsize=12)
ax.set_ylabel("scalp pressure / focal pressure", fontsize=12); ax.set_ylim(0, 2.0); ax.grid(alpha=0.3)
ax.set_title("Scalp gets 2-7x LESS pressure than the focus (patch: 15% MORE)", fontsize=14); ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "B2_safe_window_helmet_vs_patch.png", dpi=200); plt.close(fig)

# ---------------- figure 2: opening map (TR vs naive), slice containing the helmet axis ----------------
sys.path.insert(0, str(CODE / "ablate")); import ablate_common as A
lab, _ = A.load_ernie(str(CODE / "m2m_ernie"))
r0 = [x for x in rows if x["method"] == "tr" and abs(x["T"] - T_BASE) < 1e-9][0]
p_op = r0["operating_focal_MPa"]
g = d["fine_g"]; c = len(g) // 2
fig, axs = plt.subplots(1, 3, figsize=(17, 6))
for ax, method, ttl in ((axs[0], "tr", "Skull-corrected (time reversal)"), (axs[1], "naive", "Naive aiming (skull ignored)")):
    f = d[f"fine_{method}"][:, c, :] * p_op          # x-z plane through the tumour (axis is mostly x-z)
    sub = lab[np.ix_(np.round(tc[0] + g).astype(int), [int(round(tc[1]))], np.round(tc[2] + g).astype(int))][:, 0, :]
    z = np.zeros_like(f); z[f >= P_OPEN * 0.5] = 1; z[(f >= P_OPEN) & np.isin(sub, [1, 2])] = 2; z[f >= P_DANGER] = 3
    cm = matplotlib.colors.ListedColormap(["#f4f4f4", "#cfd8e3", "#2a9d8f", "#d62828"])
    ext = [g[0], g[-1], g[0], g[-1]]
    ax.imshow(z.T, origin="lower", cmap=cm, vmin=0, vmax=3, extent=ext, interpolation="nearest")
    ax.contour(g, g, np.isin(sub, [4, 7, 8]).T.astype(float), [0.5], colors="k", linewidths=0.8)
    ax.contour(g, g, (sub == 3).T.astype(float), [0.5], colors="#8ab", linewidths=0.6)
    ax.add_patch(plt.Circle((0, 0), TARGET_R, fill=False, ec="k", lw=1.5, ls="--"))
    ax.set_title(f"{ttl}\nfocal {p_op:.2f} MPa (MI {p_op/0.5**0.5:.2f}), T = {T_BASE}", fontsize=12)
    ax.set_xlabel("left-right from aim point (mm)"); ax.set_ylabel("down-up from aim point (mm)")
    a = d["axis"]; ax.arrow(-15 * a[0], -15 * a[2], 6 * a[0], 6 * a[2], width=0.3, color="k")
ax = axs[2]
for method, cc, lbl in (("tr", "#2a9d8f", "time reversal"), ("naive", "#e76f51", "naive")):
    f = d[f"fine_{method}"]
    ax.plot(g, f[:, c, c], c=cc, lw=2.2, label=f"{lbl}: left-right")
    ax.plot(g, f[c, c, :], c=cc, lw=1.4, ls="--", label=f"{lbl}: down-up")
ax.axhline(P_OPEN / p_op, c="#2a9d8f", ls=":", lw=1); ax.text(-19, P_OPEN / p_op + 0.02, "opens", color="#2a9d8f")
ax.axhline(P_DANGER / p_op, c="#d62828", ls=":", lw=1); ax.text(-19, P_DANGER / p_op + 0.02, "danger", color="#d62828")
ax.set_xlabel("distance from aim point (mm)"); ax.set_ylabel("pressure / time-reversal peak"); ax.grid(alpha=0.3)
ax.set_title("Profiles through the aim point", fontsize=12); ax.legend(fontsize=9)
fig.suptitle("One BBB-opening spot: teal = barrier opens, red = bubble danger, grey = half the opening pressure; "
             "dashed circle = 2.5 mm aim; thin blue = CSF", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "B2_opening_map_single_spot.png", dpi=200); plt.close(fig)
print("saved B2 csv + figures")
