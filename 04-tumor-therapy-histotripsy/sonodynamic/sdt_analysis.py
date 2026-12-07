"""Analysis + figures for the SDT study. Run after sdt_model.py (uses plans.pkl and psf_rz.npz)."""
import os, sys, pickle, csv
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdt_model as M

OUT = M.OUT; FIG = M.FIGD
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
C = dict(core="#c0392b", margin="#e67e22", rim="#8e44ad", normal="#2c7fb8", grey="#7f7f7f", green="#2e8b57")

P = pickle.load(open(OUT / "plans.pkl", "rb"))
plans = {k: dict(W=v[0], Phi=v[1], mask=v[2], ev=dict(v[3]), dT1=v[4]) for k, v in P.items()}
# small sub-volume plans for "how big a region can get the full rat dose in 20 min"
for R in (5, 8, 10):
    W, Phi, mask = M.plan(0, R)
    ev = M.evaluate(W, Phi)
    plans[f"R{R}"] = dict(W=W, Phi=Phi, mask=mask, ev={k: v for k, v in ev.items() if k != "dT1"}, dT1=ev["dT1"])
    print("plan", R, {k: round(float(v), 3) for k, v in ev.items() if k not in ("dT1",)})
W, Phi, mask = M.plan(20, 30); ev = M.evaluate(W, Phi)
plans["shell20_30"] = dict(W=W, Phi=Phi, mask=mask, ev={k: v for k, v in ev.items() if k != "dT1"}, dT1=ev["dT1"])

RAD, BRAIN = M.RAD, M.BRAIN
CORE = RAD <= 15; MARG = (RAD > 15) & (RAD <= 20) & BRAIN; RIM = (RAD > 20) & (RAD <= 30) & BRAIN
NORMAL_OUT = BRAIN & (RAD > 30)
SESSION_MIN = 20.0

def t_per_J(ev, T=0.40, skull_lim=2.0, brain_lim=2.0):
    """seconds of wall time per 1 J/cm^2 (D95), and which limit binds."""
    ts = ev["t_skull"] * (0.40 / T) ** 2 * 2.0 / skull_lim
    tb = ev["t_brain"] * 2.0 / brain_lim
    tm = ev["t_mi"]
    arr = np.array([tb, tm, ts]); return arr.max(), int(arr.argmax()), arr

rows_plan = []
for name in ("R5", "R8", "R10", "R15", "R20", "R25", "R30", "shell15_30", "shell20_30"):
    p = plans[name]; ev = p["ev"]; m = p["mask"]
    vol = m.sum() / 1000
    phi = p["Phi"]
    for sk in (2.0, 6.0):
        t1, lim, arr = t_per_J(ev, skull_lim=sk)
        phi20 = SESSION_MIN * 60 / t1
        rows_plan.append(dict(plan=name, planned_volume_cm3=round(vol, 2), skull_limit_C=sk,
                              s_per_Jcm2_brain=round(arr[0], 3), s_per_Jcm2_MI_10foci=round(arr[1], 3), s_per_Jcm2_skull=round(arr[2], 3),
                              binding_limit=M.LIMNAMES[lim], fluence_D95_in_20min_Jcm2=round(phi20, 1),
                              time_for_3000Jcm2_h=round(3000 * t1 / 3600, 2), time_for_600Jcm2_h=round(600 * t1 / 3600, 2),
                              D50_over_D95=round(float(np.median(phi[m])), 2), Dmax_over_D95=round(float(phi[m].max()), 2),
                              element_kPa_max=round(ev["p_el_kPa"], 1), focus_on_time_s_per_Jcm2=round(ev["on_time"], 2)))
M.A.write_csv(OUT / "sdt_plan_times.csv", rows_plan)
for r in rows_plan: print(r)

# ---------------- scenarios for ONE 20-minute session ----------------
# histotripsy numbers from A08 (same skull model): 22737 spots for r<=20 at 10 pulses/spot, skull steady 1.06 C per 100 Hz
HT_SPOTS_R20 = 22737; HT_DT_PER_HZ = 1.06 / 100; HT_PPSPOT = 10
def histo_minutes(R, skull_lim):
    spots = HT_SPOTS_R20 * (R / 20.0) ** 3
    rate = skull_lim / HT_DT_PER_HZ
    return spots * HT_PPSPOT / rate / 60

LOGKILL_HISTO = 3.0   # ASSUMPTION: histotripsy lesion core is acellular homogenate (>= 3-log)

def zone_logkill(phi_map, ppix_bbb=1.0, kfac=1.0, sel=M.SEL):
    pp = M.ppix_tumour(RAD, bbb=ppix_bbb)
    S_t = M.survival(phi_map, pp, k=M.K0 * kfac)
    S_n = M.survival(phi_map, 1.0 / sel, k=M.K0 * kfac)
    lk = -np.log10(np.maximum(S_t, 1e-30))
    out = {}
    for z, msk in (("core", CORE), ("margin", MARG), ("rim", RIM)):
        out[z] = float(np.median(lk[msk]))
    out["normal_kill_pct_in_plan"] = float(100 * (1 - S_n[(RAD <= 30) & BRAIN]).mean())
    out["normal_kill_pct_outside_max"] = float(100 * (1 - S_n[NORMAL_OUT]).max())
    return out, lk, S_n

scen_rows = []
maps = {}
for sk in (2.0, 6.0):
    for scen in ("SDT alone (tumour+margin+rim)", "SDT alone (tumour+margin only)", "Histotripsy core + SDT rim",
                 "Histotripsy core+margin + SDT rim", "BBB opening + SDT (rim PpIX x2, assumption)",
                 "SDT alone, optimistic potency x10 (assumption)"):
        lk_h = {}
        bbb = 1.0; kfac = 1.0
        if scen.startswith("SDT alone (tumour+margin+rim)") or scen.startswith("BBB") or scen.startswith("SDT alone, opt"):
            p = plans["R30"]; t_sdt = SESSION_MIN; t_h = 0
        elif scen.startswith("SDT alone (tumour+margin only)"):
            p = plans["R20"]; t_sdt = SESSION_MIN; t_h = 0
        elif scen == "Histotripsy core + SDT rim":
            p = plans["shell15_30"]; t_h = histo_minutes(15, sk); t_sdt = max(SESSION_MIN - t_h, 0)
            lk_h = {"core": LOGKILL_HISTO}
        else:
            p = plans["shell20_30"]; t_h = histo_minutes(20, sk); t_sdt = max(SESSION_MIN - t_h, 0)
            lk_h = {"core": LOGKILL_HISTO, "margin": LOGKILL_HISTO}
        if scen.startswith("BBB"): bbb = 2.0
        if "x10" in scen: kfac = 10.0
        t1, lim, _ = t_per_J(p["ev"], skull_lim=sk)
        phi20 = t_sdt * 60 / t1
        z, lk, Sn = zone_logkill(p["Phi"] * phi20, ppix_bbb=bbb, kfac=kfac)
        z.update(lk_h)
        brain_dT = float(p["dT1"].max() * phi20 / max(t_sdt * 60, 1))
        sessions_rim1 = int(np.ceil(1.0 / max(z["rim"], 1e-9))) if z["rim"] > 0 else None
        sessions_core1 = int(np.ceil(1.0 / max(z["core"], 1e-9)))
        scen_rows.append(dict(scenario=scen, skull_limit_C=sk, histotripsy_min=round(t_h, 1), sdt_min=round(t_sdt, 1),
                              sdt_fluence_D95_Jcm2=round(phi20, 1), binding_limit=M.LIMNAMES[lim],
                              core_logkill=round(z["core"], 3), margin_logkill=round(z["margin"], 3), rim_logkill=round(z["rim"], 4),
                              normal_kill_pct_in_plan=round(z["normal_kill_pct_in_plan"], 4),
                              normal_kill_pct_outside_max=round(z["normal_kill_pct_outside_max"], 4),
                              brain_dT_max_C=round(brain_dT, 2), skull_dT_C=sk if t_sdt > 0 else 0,
                              sessions_for_1log_core=sessions_core1, sessions_for_1log_rim=sessions_rim1,
                              element_kPa_SDT=round(p["ev"]["p_el_kPa"], 1)))
        maps[(scen, sk)] = (p["Phi"] * phi20, lk, Sn)
M.A.write_csv(OUT / "sdt_scenarios_20min.csv", scen_rows)
for r in scen_rows: print(r)

# T sweep (skull transmission)
trows = []
for T in (0.2, 0.3, 0.4, 0.5, 0.6):
    for name in ("R20", "R30"):
        for sk in (2.0, 6.0):
            t1, lim, _ = t_per_J(plans[name]["ev"], T=T, skull_lim=sk)
            phi20 = 1200 / t1
            z, _, _ = zone_logkill(plans[name]["Phi"] * phi20)
            trows.append(dict(T=T, plan=name, skull_limit_C=sk, fluence_20min_Jcm2=round(phi20, 1), binding=M.LIMNAMES[lim],
                              core_logkill=round(z["core"], 4), time_3000Jcm2_h=round(3000 * t1 / 3600, 2),
                              element_kPa_centre=round(plans[name]["ev"]["p_el_centre_kPa"] * 0.40 / T, 1)))
M.A.write_csv(OUT / "sdt_T_sweep.csv", trows)

# full-dose sub-volume: largest sphere that gets 3000 J/cm^2 (rat dose) in 20 min
Rs = np.array([5, 8, 10, 15, 20, 25, 30.]); vols = np.array([plans[f"R{int(r)}"]["mask"].sum() / 1000 for r in Rs])
sub_rows = []
for sk in (2.0, 6.0):
    tj = np.array([t_per_J(plans[f"R{int(r)}"]["ev"], skull_lim=sk)[0] for r in Rs])
    need = 3000 * tj / 60     # minutes
    # log-log interpolation for radius where need == 20
    Rfull = float(np.exp(np.interp(np.log(20), np.log(need), np.log(Rs)))) if need.min() < 20 else float("nan")
    if need.min() >= 20:
        # extrapolate below R5 with the R5-R8 slope
        sl = np.log(need[1] / need[0]) / np.log(Rs[1] / Rs[0])
        Rfull = float(Rs[0] * (20 / need[0]) ** (1 / sl))
    sub_rows.append(dict(skull_limit_C=sk, radius_full_dose_20min_mm=round(Rfull, 1), diameter_mm=round(2 * Rfull, 1),
                         volume_cm3=round(4 / 3 * np.pi * (Rfull / 10) ** 3, 2), min_for_R20_at_3000=round(need[4], 0),
                         min_for_R30_at_3000=round(need[6], 0)))
M.A.write_csv(OUT / "sdt_full_dose_subvolume.csv", sub_rows)
print(sub_rows)

# ================= FIGURES =================
# 1. dose-response + ROS vs MI
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
phi = np.logspace(0, 4.5, 300)
for lab_, pp, col in (("Tumour core (PpIX 1.0)", 1.0, C["core"]), ("Infiltrative rim (PpIX 0.1-0.3)", 0.2, C["rim"]),
                      ("Normal brain (PpIX 1/20)", 1 / M.SEL, C["normal"])):
    S = M.survival(phi, pp); ax[0].plot(phi, 100 * (1 - S), c=col, lw=3, label=lab_)
    ax[0].fill_between(phi, 100 * (1 - M.survival(phi, pp, M.K0 / 2)), 100 * (1 - M.survival(phi, pp, M.K0 * 2)), color=col, alpha=0.15)
ax[0].plot([3000], [52], "ks", ms=11, label="Ohmura 2011 rat C6 (calibration)")
ax[0].annotate("Wu 2019 rat C6: 6600 J/cm2,\nsignificant shrinkage + survival", (6600, 75), (1200, 88), arrowprops=dict(arrowstyle="->"), fontsize=10)
ax[0].plot([6600], [75], "k^", ms=11)
ax[0].axhspan(45, 49, xmin=0, xmax=1, color="#555", alpha=0.12)
ax[0].text(1.2, 50.5, "Sheehan 2020 in vitro C6: 47 % kill (dose not given)", fontsize=10, color="#333")
ax[0].axvline(600, c=C["grey"], ls=":", lw=2); ax[0].text(560, 20, "Exablate SDT trial:\n0.5 W/cm2 x 20 min", fontsize=10, color=C["grey"], ha="right")
r20_2 = [r for r in rows_plan if r["plan"] == "R20" and r["skull_limit_C"] == 2.0][0]["fluence_D95_in_20min_Jcm2"]
r20_6 = [r for r in rows_plan if r["plan"] == "R20" and r["skull_limit_C"] == 6.0][0]["fluence_D95_in_20min_Jcm2"]
for v, t in ((r20_2, "helmet 20 min\nskull +2 C"), (r20_6, "skull +6 C")):
    ax[0].axvline(v, c=C["green"], lw=2.5, ls="--"); ax[0].text(v / 1.07, 70 if "2 C" in t else 30, t, color=C["green"], fontsize=11, fontweight="bold", ha="right")
ax[0].set_xscale("log"); ax[0].set_ylim(0, 100); ax[0].set_xlim(1, 3e4)
ax[0].set_xlabel("Acoustic dose in tissue, ISPTA x time (J/cm$^2$)"); ax[0].set_ylabel("Cells killed in one session (%)")
ax[0].set_title("Kill needs ~3000 J/cm$^2$; one 20-min helmet session gives ~40-110")
ax[0].legend(loc="upper left", fontsize=10, frameon=False)
mi = np.linspace(0.02, 1.2, 200)
p_mpa = mi * np.sqrt(M.F_MHZ); I = (p_mpa * 1e6) ** 2 / (2 * M.Z_B) / 1e4
for tmin, ls in ((5, ":"), (10, "--"), (20, "-")):
    ros = I * tmin * 60 * M.h_mi(mi)
    ax[1].plot(mi, ros, c=C["core"], ls=ls, lw=2.5, label=f"{tmin} min continuous at the focus")
ax[1].axvline(0.6, c="k", lw=1); ax[1].text(0.61, ax[1].get_ylim()[1] * 0.8 if False else 6500, "MI 0.6 used\n(Alpheus level,\n0.42 MPa)", fontsize=10)
ax[1].axvline(0.2, c=C["grey"], ls=":"); ax[1].text(0.21, 9000, "assumed\nactivation\nthreshold", fontsize=10, color=C["grey"])
ax[1].set_xlabel("Mechanical index at 500 kHz"); ax[1].set_ylabel("ROS dose at a voxel (rel., J/cm$^2$ x activation)")
ax[1].set_title("ROS rises with MI$^2$ and time (single focus)"); ax[1].legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "sdt_dose_response.png", dpi=200); plt.close(fig)
dr = [dict(fluence_Jcm2=round(float(x), 2), kill_pct_core=round(100 * (1 - float(M.survival(x, 1.0))), 3),
           kill_pct_rim=round(100 * (1 - float(M.survival(x, 0.2))), 3), kill_pct_normal=round(100 * (1 - float(M.survival(x, 1 / M.SEL))), 4))
      for x in phi[::10]]
M.A.write_csv(OUT / "sdt_dose_response.csv", dr)

# 2. kill-map slice (coronal through tumour centre): R30 SDT alone 20 min, skull 2 C and 6 C, + 'focused sub-volume' contrast
k0 = M.NG // 2
lab = M.lab
fig, axs = plt.subplots(1, 4, figsize=(20, 5.6))
ext = [-80, 80, -80, 80]
def show_anat(a):
    an = np.isin(lab[:, k0, :], [1, 2]).astype(float) * 0.6 + np.isin(lab[:, k0, :], [4, 7, 8]) * 1.0 + (lab[:, k0, :] == 3) * 0.3
    a.imshow(an.T, origin="lower", cmap="Greys", extent=ext, vmin=0, vmax=1.5)
    th = np.linspace(0, 2 * np.pi, 200)
    for rr, cc_ in ((15, C["core"]), (20, C["margin"]), (30, C["rim"])):
        a.plot(rr * np.cos(th), rr * np.sin(th), c=cc_, lw=1.5)
    a.set_xlim(-60, 60); a.set_ylim(-60, 60); a.set_xlabel("left-right (mm)"); a.set_ylabel("bottom-top (mm)")
phi_map, lk, Sn = maps[("SDT alone (tumour+margin+rim)", 2.0)]
show_anat(axs[0]); axs[0].set_title("Plan: core 15 mm, margin 20, rim 30 mm")
show_anat(axs[1]); im = axs[1].imshow(np.ma.masked_where(~BRAIN[:, k0, :] | (phi_map[:, k0, :] < 1), phi_map[:, k0, :]).T, origin="lower", extent=ext, cmap="inferno", norm=LogNorm(1, 300), alpha=0.85)
plt.colorbar(im, ax=axs[1], fraction=0.046, label="dose (J/cm$^2$)"); axs[1].set_title("20-min dose (skull +2 C limit)")
show_anat(axs[2]); kp = 100 * (1 - 10 ** (-lk[:, k0, :])); kp = np.where(RAD[:, k0, :] <= 30, kp, np.nan)
im = axs[2].imshow(np.ma.masked_invalid(kp).T, origin="lower", extent=ext, cmap="Reds", vmin=0, vmax=5, alpha=0.9)
plt.colorbar(im, ax=axs[2], fraction=0.046, label="tumour cells killed (%)"); axs[2].set_title("Tumour-cell kill: <1 % per session")
# focused sub-volume at full rat dose (largest sphere at 6 C)
Rf = sub_rows[1]["radius_full_dose_20min_mm"]
RSPOT = 4
Wf, Phif, mf = M.plan(0, RSPOT); evf = M.evaluate(Wf, Phif); tspot = 3000 * max(evf["t_brain"], evf["t_mi"], evf["t_skull"] / 3) / 60
phif = Phif * 3000
lkf = -np.log10(M.survival(phif, M.ppix_tumour(RAD)))
show_anat(axs[3]); kp = 100 * (1 - 10 ** (-lkf[:, k0, :]))
im = axs[3].imshow(np.ma.masked_less(kp, 1).T, origin="lower", extent=ext, cmap="Reds", vmin=0, vmax=60, alpha=0.9)
plt.colorbar(im, ax=axs[3], fraction=0.046, label="tumour cells killed (%)")
axs[3].set_title(f"Full rat dose, {2*RSPOT} mm spot:\n{tspot:.0f} min at skull +6 C")
fig.suptitle("Sonodynamic therapy with the v3.1 helmet: coronal slice through the tumour (ernie)", fontsize=15)
fig.tight_layout(); fig.savefig(FIG / "sdt_kill_map.png", dpi=200); plt.close(fig)
# csv behind the slice
with open(OUT / "sdt_kill_map_slice.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["x_mm", "z_mm", "label", "dose_20min_Jcm2_skull2C", "tumour_kill_pct_skull2C", "normal_kill_pct_skull2C"])
    for i in range(20, 140, 2):
        for kk in range(20, 140, 2):
            w.writerow([i - k0, kk - k0, int(lab[i, k0, kk]), round(float(phi_map[i, k0, kk]), 2),
                        round(float(100 * (1 - 10 ** (-lk[i, k0, kk]))), 4) if RAD[i, k0, kk] <= 30 else "",
                        round(float(100 * (1 - Sn[i, k0, kk])), 5)])

# 3. time vs coverage
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
Rp = Rs
for sk, ls in ((2.0, "-"), (6.0, "--")):
    tj = np.array([t_per_J(plans[f"R{int(r)}"]["ev"], skull_lim=sk)[0] for r in Rp])
    for dose, col in ((3000, C["core"]), (600, C["margin"]), (100, C["normal"])):
        ax[0].plot(2 * Rp, dose * tj / 60, ls, c=col, lw=2.5, marker="o", label=f"{dose} J/cm$^2$, skull +{sk:.0f} C")
    phi20 = 1200 / tj
    ax[1].plot(2 * Rp, phi20, ls, c=C["green"], lw=3, marker="o", label=f"skull +{sk:.0f} C limit")
ax[0].axhline(20, c="k", lw=2); ax[0].text(9, 24, "20-minute target", fontsize=12, fontweight="bold")
ax[0].axvline(40, c=C["grey"], ls=":"); ax[0].text(39, 3000, "tumour+margin", color=C["grey"], ha="right"); ax[0].axvline(60, c=C["grey"], ls=":"); ax[0].text(59, 3000, "+ rim", color=C["grey"], ha="right")
ax[0].set_yscale("log"); ax[0].set_xlabel("Diameter of treated sphere (mm)"); ax[0].set_ylabel("Treatment time (min)")
ax[0].set_title("Rat-level SDT dose over a 4 cm volume takes days, not minutes"); ax[0].legend(fontsize=9, ncol=2, frameon=False, loc="lower right")
ax[1].axhline(3000, c=C["core"], ls=":"); ax[1].text(10, 3300, "rat kill dose (Ohmura 2011)", color=C["core"])
ax[1].axhline(600, c=C["margin"], ls=":"); ax[1].text(10, 660, "Exablate trial, one 20-min series", color=C["margin"])
ax[1].set_yscale("log"); ax[1].set_xlabel("Diameter of treated sphere (mm)"); ax[1].set_ylabel("Dose reached in 20 min (J/cm$^2$)")
ax[1].set_title("Skull heating caps the dose in one 20-min session"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "sdt_time_vs_coverage.png", dpi=200); plt.close(fig)

# 4. scenario comparison
fig, ax = plt.subplots(figsize=(14, 6.2))
sc = [r for r in scen_rows if r["skull_limit_C"] == 6.0]
names = ["SDT alone\n(r<=30 mm)", "SDT alone\n(r<=20 mm)", "Histotripsy core\n+ SDT rim", "Histotripsy core+margin\n+ SDT rim",
         "BBB opening\n+ SDT", "SDT, potency x10\n(optimistic)"]
x = np.arange(len(sc)); wbar = 0.26
for j, (z, col) in enumerate((("core_logkill", C["core"]), ("margin_logkill", C["margin"]), ("rim_logkill", C["rim"]))):
    vals = [max(r[z], 1e-5) for r in sc]
    ax.bar(x + (j - 1) * wbar, vals, wbar, color=col, label=z.split("_")[0])
    for xi, v in zip(x, vals):
        ax.text(xi + (j - 1) * wbar, v * 1.15, f"{v:.1g}" if v < 0.01 else f"{v:.2g}", ha="center", fontsize=9)
ax.set_yscale("log"); ax.set_ylim(1e-4, 20); ax.axhline(1, c="k", ls=":"); ax.text(-0.45, 1.15, "1-log = 90 % killed", fontsize=11)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11); ax.set_ylabel("Tumour log-kill in ONE 20-min session")
ax.set_title("Only histotripsy reaches lethal kill in 20 min; SDT adds <0.05 log per session (skull +6 C)")
ax.legend(title="zone", frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "sdt_scenarios.png", dpi=200); plt.close(fig)
print("done")
