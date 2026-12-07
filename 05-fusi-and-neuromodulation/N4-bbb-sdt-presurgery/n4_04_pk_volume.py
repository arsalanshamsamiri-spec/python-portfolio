"""
N4 step 4: how much brain can the helmet open per session, and how much more antibody gets in?

(a) Volume opened vs session time.
  One "sonication" = 120 bursts (10 ms at 1 Hz per spot, ~2 min). Electronic steering interleaves N_par spots in
  the 990 ms gap (N_par = 50 default, 100 max: 10 ms each). Each spot opens with probability P_safe (step 3,
  proposed controller, ~0.97). Opened volume per spot:
    conservative: only where p >= opening threshold, spots packed 1.1 x 1.1 x 2.8 mm so the gaps also open (3.4 uL)
    clinical-like: opening spreads to the half-max focus, spots on a 2 x 2 x 5 mm grid (20 uL)
  Microbubble supply: Definity infusion (label: 1.3 mL in 50 mL saline at 4 mL/min ~ 12.5 min per vial).
(b) Antibody uptake (2-compartment, per voxel):
  plasma: one compartment, aducanumab t1/2 24.8 d (Aduhelm label), infusion at t=0, FUS at t=2 h (Rezai 2024)
  brain:  dCb/dt = Kin(t) Cp - kout Cb, Kin = Kin0 [1 + (F-1) exp(-(t-2h)/tau)] after FUS
          tau = 8 h (Rezai 2024: BBB closed by 24-48 h on Gd MRI); kout from brain IgG t1/2 3 d (ASSUMPTION)
          F = acute fold increase in IgG permeability during opening, swept 5-1000 (rodent work reports several-fold
          to tens-fold antibody increases; ASSUMPTION range)
  Output: 28-day brain antibody exposure (AUC) in a sonicated voxel relative to an unsonicated voxel.
(c) Check against Rezai et al. 2024 NEJM 390:55 (3 patients, 6 monthly aducanumab 1-6 mg/kg + FUS):
  centiloid change at 26 wk, sonicated vs contralateral: -109.0 vs -1.6, -81.0 vs +6.5, -166.6 vs -8.5
  (reported mean SUVR reduction 32% in sonicated regions). If amyloid removal = 1 - exp(-kappa AUC), the
  contralateral/sonicated ratio tells us the AUC fold the data imply, which we compare with the model.
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from n4_common import *

mc = json.load(open(RES / "controller_mc.json"))
p_safe = np.mean([r["p_safe_open"] for r in mc["rows"] if r["method"].startswith("Skull map")])

t_min = np.arange(0, 91, 1.0)
vol = {}
for npar in (50, 100):
    for name, vc in (("conservative 3.4 uL/spot", 3.4e-3), ("clinical-like 20 uL/spot", 20e-3)):
        vol[(npar, name)] = npar * vc * p_safe * np.floor(t_min / 2.0)   # mL

def time_to(mL, npar, vc):
    return 2.0 * np.ceil(mL / (npar * vc * p_safe))

tt = {f"{v}mL": {f"{n}par_{nm.split()[0]}": float(time_to(v, n, vc)) for n in (50, 100) for nm, vc in (("conservative", 3.4e-3), ("clinical", 20e-3))}
      for v in (5, 10, 20, 40)}

# ---- PK ----
h = 1 / 24.0
t = np.arange(0, 28, 0.01)                        # days
ke_p = np.log(2) / 24.8
Cp = np.exp(-ke_p * t)                             # relative plasma conc. (infusion at t=0)
kout = np.log(2) / 3.0
def auc_fold(F, tau_h=8.0):
    Kin0 = 1.0
    Kin = np.where(t >= 2 * h, Kin0 * (1 + (F - 1) * np.exp(-(t - 2 * h) / (tau_h * h))), Kin0)
    def brain(K):
        Cb = np.zeros_like(t)
        for i in range(1, len(t)):
            dt = t[i] - t[i - 1]
            Cb[i] = Cb[i - 1] + dt * (K[i - 1] * Cp[i - 1] - kout * Cb[i - 1])
        return Cb
    # pre-existing steady background from earlier months approximated by starting both at 0 (first dose)
    b1, b0 = brain(Kin), brain(np.full_like(t, Kin0))
    return np.trapezoid(b1, t) / np.trapezoid(b0, t)
Fs = np.array([2, 5, 10, 20, 50, 100, 200, 500, 1000])
folds = {tau: [auc_fold(F, tau) for F in Fs] for tau in (4.0, 8.0, 16.0)}

son = np.array([224.2, 185.6, 251.5]); son_end = np.array([115.2, 104.6, 84.9])
con = np.array([219.7, 129.3, 246.9]); con_end = np.array([218.1, 135.8, 238.4])
r_son = 1 - son_end / son; r_con = 1 - con_end / con
r_son_m = float(r_son.mean()); r_con_m = float(max(r_con.mean(), 0.005))
implied_fold = float(np.log(1 - r_son_m) / np.log(1 - r_con_m))
F_needed = float(np.interp(implied_fold, folds[8.0], Fs)) if implied_fold <= max(folds[8.0]) else None
out = dict(p_safe_used=round(float(p_safe), 3), time_to_open_min=tt,
           auc_fold_tau8={int(F): round(float(f), 2) for F, f in zip(Fs, folds[8.0])},
           rezai_sonicated_reduction_mean=round(r_son_m, 3), rezai_contralateral_reduction_mean=round(float(r_con.mean()), 3),
           implied_exposure_fold_if_drug_only=round(implied_fold, 0), F_needed_tau8=F_needed)
print(json.dumps(out, indent=1)); json.dump(out, open(RES / "pk_volume.json", "w"), indent=1)

fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.6))
a = axs[0]
sty = {("conservative 3.4 uL/spot"): "--", ("clinical-like 20 uL/spot"): "-"}
for (npar, name), v in vol.items():
    a.plot(t_min, v, sty[name], color="#2a9d8f" if npar == 100 else "#264653", lw=2, label=f"{npar} spots interleaved, {name}")
for v, lab in ((10, "Rezai pt 1 (10 mL)"), (20, "pt 2 (20 mL)"), (40, "pt 3 (40 mL)"), (5, "one putamen (~5 mL)")):
    a.axhline(v, color="grey", ls=":", lw=0.8); a.text(91, v, lab, fontsize=8, va="center")
a.axvline(20, color="k", ls=":", lw=0.8)
a.set_xlabel("session time (min)"); a.set_ylabel("brain volume safely opened (mL)")
a.set_title(f"Volume opened per session (P(safe open) per spot = {p_safe:.2f})")
a.set_xlim(0, 112); a.set_ylim(0, 60); a.legend(fontsize=8, loc="upper left")
a = axs[1]
for tau, c in ((4.0, "#a8dadc"), (8.0, "#457b9d"), (16.0, "#1d3557")):
    a.loglog(Fs, folds[tau], "o-", color=c, lw=2, label=f"BBB closes with tau = {tau:.0f} h")
a.axhline(implied_fold, color="#c0392b", ls="--", lw=1.5)
a.text(2.1, implied_fold * 1.15, f"exposure fold the Rezai 2024 data would need if the drug alone did it (~{implied_fold:.0f}x)", fontsize=8.5, color="#c0392b")
a.set_xlabel("acute fold increase in antibody permeability while open (F)")
a.set_ylabel("28-day brain antibody exposure,\nsonicated / unsonicated")
a.set_title("One monthly opening adds a modest amount of antibody\n(so Rezai's large effect likely also needs FUS's own effects)")
a.legend(fontsize=9); a.set_ylim(0.9, 300)
fig.tight_layout(); fig.savefig(FIG / "N4_fig5_volume_and_antibody.png", dpi=200); plt.close(fig)
