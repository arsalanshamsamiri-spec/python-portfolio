"""
B5 (bbb_drug): how much drug reaches the tumour rim with and without BBB opening, and a
rough cell-kill estimate.

Model (deliberately simple, every number labelled):
  plasma C_p(t): textbook PK (1-compartment oral, or multi-exponential IV) for one standard dose.
  tissue C_t(t): dC_t/dt = K_in(t) * f_u * C_p(t) - k_out * C_t
     K_in(t) = K0 * [1 + (F_peak - 1) * exp(-(t - t_us)/tau_close)]   after sonication at t_us
     K0 is set so that, with no ultrasound, tissue AUC / free-plasma AUC = the baseline ratio below.
     F_peak is CALIBRATED so that the 24-h tissue AUC with BBB opening is `fold` x the 24-h AUC without.
     So the model does not PREDICT enhancement; it turns the published fold-increase into
     concentration-time curves and a kill estimate.
  Two tissues: tumour CORE (BBB already leaky in enhancing glioblastoma, small fold) and the
  infiltrative RIM 5-15 mm out (BBB mostly intact; this is where opening matters).
  Cell kill per cycle (Emax model on exposure):
     effect = Emax * AUC_t^h / (AUC50^h + AUC_t^h),  AUC50 = IC50 x 72 h (in-vitro 72-h assay), h = 1.
Saves results/B5_pk.csv, results/B5_pk_fold_sweep.csv, figures/B5_pk_curves.png, figures/B5_kill_vs_fold.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
TAU_CLOSE = 4.0       # h, BBB closing time constant. Assumption: human MRgFUS openings close in ~6-24 h,
                      # SonoCloud-9 mostly within ~1 h (Sonabend 2023). 4 h is a middle value; swept below.
dt = 0.01

# ---- drug table (approximate literature values; "A" = assumption) ----
DRUGS = {
    "Temozolomide": dict(n_doses=30, course="5 days x 6 cycles",
        route="oral", dose_mg=270, V_L=28, t_half_h=1.8, ka=3.0, fu=0.85, t_us=1.0, horizon_h=24,
        base_rim=0.18, base_core=0.40, kout=1.5, fold=1.7, fold_core=1.2, ic50_uM=150, mw=194.2, emax=0.95,
        src="150 mg/m2 oral (1.8 m2); t1/2 1.8 h, V/F ~0.4 L/kg. Brain ECF/plasma AUC ~0.18 "
            "(Portnow 2009 microdialysis). FUS fold ~1.7 (Wei 2013, rat, CSF/plasma 23%->39%). "
            "IC50 U87 72 h ~100-250 uM (patient lines often >500 uM). Core 0.40, kout: A."),
    "Doxorubicin": dict(n_doses=6, course="6 cycles",
        route="iv3", A=(2.5, 0.15, 0.025), th=(0.08, 1.5, 30.0), fu=0.25, t_us=0.0, horizon_h=168,
        base_rim=0.05, base_core=0.30, kout=0.3, fold=3.5, fold_core=1.5, ic50_uM=0.3, mw=543.5, emax=0.99,
        src="50 mg/m2 IV; tri-exponential (t1/2 5 min, 1.5 h, 30 h; AUC ~1.7 ug.h/mL); 75% protein bound. "
            "Brain/plasma ~0.05 (P-gp efflux, A). FUS fold 3.5 (mid of rodent 2-8x range, e.g. Treat 2007). "
            "IC50 GBM lines ~0.1-0.5 uM."),
    "Carboplatin": dict(n_doses=6, course="6 cycles",
        route="iv1", C0=23.0, t_half_h=2.5, fu=1.0, t_us=0.0, horizon_h=48,
        base_rim=0.05, base_core=0.30, kout=0.5, fold=5.9, fold_core=1.5, ic50_uM=30, mw=371.3, emax=0.99,
        src="AUC 5 dosing (free Pt AUC ~83 ug.h/mL), t1/2 2.5 h. Baseline brain/plasma 0.05 (A). "
            "FUS fold 5.9 (SonoCloud-9, Sonabend 2023, human). IC50 GBM ~10-50 uM."),
    "Trastuzumab (HER2+ mets)": dict(n_doses=17, course="17 x 3-weekly (1 year)",
        route="iv1", C0=187.0, t_half_h=240.0, fu=1.0, t_us=0.0, horizon_h=504,
        base_rim=0.003, base_core=0.02, kout=0.015, fold=4.0, fold_core=1.5, ic50_uM=0.007, mw=148000, emax=0.40,
        src="8 mg/kg load (70 kg, V ~3 L), t1/2 ~10 d. CSF/serum ~1:300-1:420 intact BBB (Stemmler 2007). "
            "FUS fold 4 (A; rodent studies 2-8x, Kinoshita 2006; human uptake shown by Meng 2021). "
            "Cytostatic: Emax 0.4, EC50 ~1 ug/mL (A). Only for HER2-positive tumours."),
}


def plasma(d, t):
    if d["route"] == "oral":
        ke = np.log(2) / d["t_half_h"]; ka = d["ka"]
        return d["dose_mg"] / d["V_L"] * ka / (ka - ke) * (np.exp(-ke * t) - np.exp(-ka * t))
    if d["route"] == "iv1":
        return d["C0"] * np.exp(-np.log(2) / d["t_half_h"] * t)
    return sum(a * np.exp(-np.log(2) / h * t) for a, h in zip(d["A"], d["th"]))


def tissue(d, t, Cp, base, Fpk, tau=TAU_CLOSE):
    K0 = base * d["kout"]                      # steady ratio K0/kout = base
    K = K0 * np.where(t >= d["t_us"], 1 + (Fpk - 1) * np.exp(-(t - d["t_us"]) / tau), 1.0)
    e = np.exp(-d["kout"] * dt)                 # exact exponential integrator, as a linear filter
    return lfilter([0.0, (1 - e) / d["kout"]], [1.0, -e], K * d["fu"] * Cp)


def calibrate(d, t, Cp, base, fold, tau=TAU_CLOSE, win=24.0):
    m = t <= d["t_us"] + win
    a0 = np.trapezoid(tissue(d, t, Cp, base, 1.0, tau)[m], t[m])
    lo, hi = 1.0, 1e5
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        a = np.trapezoid(tissue(d, t, Cp, base, mid, tau)[m], t[m])
        lo, hi = (mid, hi) if a / a0 < fold else (lo, mid)
    return np.sqrt(lo * hi)


def kill(d, auc):
    auc50 = d["ic50_uM"] * d["mw"] / 1000 * 72.0          # ug.h/mL
    return d["emax"] * auc / (auc50 + auc), auc50


rows, sweep = [], []
fig, axs = plt.subplots(2, 2, figsize=(14, 9.5))
for ax, (name, d) in zip(axs.ravel(), DRUGS.items()):
    t = np.arange(0, d["horizon_h"] + dt, dt)
    Cp = plasma(d, t)
    out = {}
    for tis, base, fold in (("rim", d["base_rim"], d["fold"]), ("core", d["base_core"], d["fold_core"])):
        Fpk = calibrate(d, t, Cp, base, fold)
        c0 = tissue(d, t, Cp, base, 1.0); c1 = tissue(d, t, Cp, base, Fpk)
        a0, a1 = np.trapezoid(c0, t), np.trapezoid(c1, t)
        k0, auc50 = kill(d, a0); k1, _ = kill(d, a1)
        out[tis] = (c0, c1)
        rows.append(dict(drug=name, tissue=tis, baseline_tissue_to_free_plasma=base, lit_fold_24h=fold,
                         F_peak_permeability=round(Fpk, 2), plasma_Cmax_ug_mL=round(Cp.max(), 3),
                         plasma_AUC_ug_h_mL=round(np.trapezoid(Cp, t), 2),
                         tissue_Cmax_noUS_ug_mL=round(c0.max(), 4), tissue_Cmax_US_ug_mL=round(c1.max(), 4),
                         tissue_AUC_noUS=round(a0, 4), tissue_AUC_US=round(a1, 4),
                         AUC_fold_whole_cycle=round(a1 / a0, 2), horizon_h=d["horizon_h"],
                         AUC50_ug_h_mL=round(auc50, 3), kill_pct_noUS=round(100 * k0, 1),
                         kill_pct_US=round(100 * k1, 1),
                         course=d["course"],
                         course_kill_pct_noUS=round(100 * (1 - (1 - k0) ** d["n_doses"]), 1) if d["emax"] > 0.9 else "n/a (cytostatic)",
                         course_kill_pct_US=round(100 * (1 - (1 - k1) ** d["n_doses"]), 1) if d["emax"] > 0.9 else "n/a (cytostatic)",
                         source=d["src"]))
        if tis == "rim":
            for f in (1, 1.5, 2, 3, 4, 6, 8):
                Fp = calibrate(d, t, Cp, base, f) if f > 1 else 1.0
                a = np.trapezoid(tissue(d, t, Cp, base, Fp), t)
                sweep.append(dict(drug=name, fold_24h=f, rim_AUC=round(a, 4), rim_kill_pct=round(100 * kill(d, a)[0], 1)))
            for tau in (1.0, 4.0, 12.0):
                Fp = calibrate(d, t, Cp, base, fold, tau=tau)
                a = np.trapezoid(tissue(d, t, Cp, base, Fp, tau=tau), t)
                rows[-1][f"rim_AUC_US_tau{int(tau)}h"] = round(a, 4)
    sc = 1.0
    ax.plot(t, Cp * d["fu"], c="0.45", lw=1.5, ls=":", label="free drug in blood")
    ax.plot(t, out["rim"][0], c="#e76f51", lw=2, label="tumour rim, BBB closed")
    ax.plot(t, out["rim"][1], c="#2a9d8f", lw=2.5, label=f"tumour rim, BBB opened ({d['fold']}x)")
    ax.plot(t, out["core"][1], c="#264653", lw=1.2, ls="--", label="tumour core, opened")
    ic50 = d["ic50_uM"] * d["mw"] / 1000
    ax.axhline(ic50, c="#d62828", lw=1, ls="-.", label=f"in-vitro IC50 {ic50:.3g} ug/mL")
    ax.set_yscale("log"); ax.set_xlabel("hours after dose"); ax.set_ylabel("concentration (ug/mL)")
    lo = max(min(out["rim"][0][t > 0.5].min(), Cp[t > 0.1].min()) * 0.5, 1e-4)
    ax.set_ylim(lo, max(Cp.max(), ic50) * 3)
    r = [x for x in rows if x["drug"] == name and x["tissue"] == "rim"][0]
    ax.set_title(f"{name}: rim kill {r['kill_pct_noUS']}% -> {r['kill_pct_US']}% per dose", fontsize=13)
    ax.legend(fontsize=8.5, loc="upper right"); ax.grid(alpha=0.25)
    if d["horizon_h"] > 100: ax.set_xscale("symlog", linthresh=1); ax.set_xlim(0, d["horizon_h"])
fig.suptitle("Opening the BBB raises drug in the tumour rim by the published fold; whether it kills depends on the drug's potency",
             fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "B5_pk_curves.png", dpi=200); plt.close(fig)

with open(RES / "B5_pk.csv", "w", newline="") as f:
    keys = []
    for r in rows: keys += [k for k in r if k not in keys]
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
with open(RES / "B5_pk_fold_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sweep[0])); w.writeheader(); w.writerows(sweep)

fig, ax = plt.subplots(figsize=(9, 5.5))
for name, c in zip(DRUGS, ("#e9c46a", "#e76f51", "#2a9d8f", "#264653")):
    s = [x for x in sweep if x["drug"] == name]
    ax.plot([x["fold_24h"] for x in s], [x["rim_kill_pct"] for x in s], "o-", c=c, lw=2.2, label=name)
    ax.plot([DRUGS[name]["fold"]], [[r for r in rows if r["drug"] == name and r["tissue"] == "rim"][0]["kill_pct_US"]],
            "*", ms=16, c=c, mec="k")
ax.set_xlabel("BBB-opening fold increase in rim drug (24-h AUC)"); ax.set_ylabel("tumour-rim cells killed per dose (%)")
ax.set_title("More delivery helps potent drugs most (stars = published fold)", fontsize=13)
ax.grid(alpha=0.3); ax.legend(); ax.set_ylim(0, 100)
fig.tight_layout(); fig.savefig(FIG / "B5_kill_vs_fold.png", dpi=200); plt.close(fig)

for r in rows:
    print(f"{r['drug']:<26}{r['tissue']:<5} Cmax {r['tissue_Cmax_noUS_ug_mL']} -> {r['tissue_Cmax_US_ug_mL']} ug/mL, "
          f"AUC x{r['AUC_fold_whole_cycle']} (whole cycle), Fpeak {r['F_peak_permeability']}, kill {r['kill_pct_noUS']}% -> {r['kill_pct_US']}%"
          f", course ({r['course']}) {r['course_kill_pct_noUS']}% -> {r['course_kill_pct_US']}%")
