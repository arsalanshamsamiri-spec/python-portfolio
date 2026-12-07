"""
N4 step 7: pre-surgery tissue preparation. Sonobiopsy detection model, immune-priming estimate, and the
feasibility table figure (what ultrasound + electricity from the helmet can do before / instead of surgery).

Sonobiopsy (liquid biopsy after BBB opening): plasma ctDNA mutant copies ~ lognormal, median c0 copies/mL;
ddPCR on 4 mL plasma, 70% extraction recovery, call positive at >= 2 mutant droplets (ASSUMPTION, common rule).
FUS fold increase observed: Yuan et al. 2023 npj Precis Oncol (n=5, 650 kHz, MI 0.4-0.7, Definity 10 uL/kg):
tumour-specific variants up to 1.9x, TERT up to 5.6x, no adverse events. Chen et al. 2025 Neurosurgery
(NaviFUS 500 kHz): total cfDNA 2.03x.
"""
import json, numpy as np
from scipy.stats import poisson
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from n4_common import *

def p_detect(c0, fold, mL=4.0, rec=0.7):
    lam = c0 * fold * mL * rec
    return 1 - poisson.cdf(1, lam)
sono = {}
for c0 in (0.1, 0.3, 1.0, 3.0):
    sono[c0] = {f: round(float(p_detect(c0, f)), 3) for f in (1.0, 1.9, 2.03, 5.6)}
print(sono)
ttf = json.load(open(RES / "ttfields_fem.json"))
sdt = json.load(open(RES / "sdt_summary.json"))
pk = json.load(open(RES / "pk_volume.json"))
mc = json.load(open(RES / "controller_mc.json"))
ps = {r["target"]: r for r in mc["rows"] if r["method"].startswith("Skull map")}

eegC = np.mean([ttf["C_eeg_16+16_1cm2|LR"]["tumour_E_mean_Vcm"], ttf["C_eeg_16+16_1cm2|AP"]["tumour_E_mean_Vcm"]])
eegB = np.mean([ttf["B_eeg_8+8_1cm2|LR"]["tumour_E_mean_Vcm"], ttf["B_eeg_8+8_1cm2|AP"]["tumour_E_mean_Vcm"]])
opt = np.mean([ttf["A_optune_like_4x28cm2|LR"]["tumour_E_mean_Vcm"], ttf["A_optune_like_4x28cm2|AP"]["tumour_E_mean_Vcm"]])

G, Y, R = "#2a9d8f", "#e9c46a", "#e76f51"
rows = [
    ("BBB opening: antibody / chemo / AAV", G, "YES",
     f"{100*ps['hippocampus_L']['p_safe_open']:.0f}% safe opening per spot (risk {100*ps['hippocampus_L']['p_damage_risk']:.0f}%); 10 mL in 12-62 min",
     "Clinical (Exablate, NaviFUS 500 kHz, Rezai 2024)"),
    ("Sonodynamic therapy (5-ALA)", Y, "PARTLY",
     f"{100*sdt['kill_bulk_20_median']:.0f}% of bulk cells per 20-min session (range {100*sdt['kill_bulk_20_p10']:.0f}-{100*sdt['kill_bulk_20_p90']:.0f}); margin {100*sdt['kill_margin_20_median']:.0f}%",
     "Phase 1/2 (Alpheus, SonALAsense); repeat monthly"),
    ("Pre-op BBB opening for 5-ALA / fluorescent agents", Y, "PROBABLY",
     "Same acoustics as row 1, aimed at the margin ~2-6 h before surgery",
     "Preclinical only; benefit to resection unproven"),
    ("Sonobiopsy (liquid biopsy before surgery)", G, "YES",
     f"ctDNA detection at 0.3 copies/mL: {100*sono[0.3][1.0]:.0f}% -> {100*sono[0.3][1.9]:.0f}% (1.9x) -> {100*sono[0.3][5.6]:.0f}% (5.6x)",
     "First-in-human (Yuan 2023, n=5); NaviFUS cfDNA 2.0x"),
    ("Immune priming (BBB opening + checkpoint drug)", Y, "PROBABLY",
     "Lets antibodies in (1.4-2.9x exposure per opening, F=20-100); mild, transient immune shifts",
     "Mouse (Sheybani 2021); trials recruiting (NCT07385846)"),
    ("Histotripsy debulking ('start surgery')", Y, "ON PAPER",
     "3 cm + margin in 7.6 min (10 pulses/spot) to 38 min (50); kills by itself",
     "Day 17 / v3.1; brain histotripsy is preclinical"),
    ("Histotripsy immune / abscopal effect", Y, "UNKNOWN",
     "Antigen + DAMP release (HMGB1, ~20x TNF-a mRNA) in flank tumours",
     "Mouse flank only (Pepple 2023); not shown in brain"),
    ("TTFields via helmet EEG electrodes", Y, "PARTLY",
     f"{eegB:.2f} V/cm (8+8) to {eegC:.2f} V/cm (16+16) vs Optune-like {opt:.2f}; needs 18 h/day",
     "Optune approved; not a one-session pre-op tool"),
    ("Irreversible electroporation from the scalp", R, "NO",
     f"{ttf['IRE_from_scalp']['current_A']:.0f} A, ~{ttf['IRE_from_scalp']['voltage_V']/1000:.0f} kV, {ttf['IRE_from_scalp']['scalp_density_A_cm2']:.0f} A/cm2 at the scalp for 500 V/cm",
     "Needs needle electrodes in the tumour (canine trials)"),
    ("H-FIRE BBB opening from the scalp", R, "NO", f"{ttf['HFIRE_BBB_from_scalp']['current_A']:.0f} A needed for 113.5 V/cm", "Needs invasive electrodes"),
    ("Thermal ablation (cooking)", R, "NO (patch)", "Skull heats ~24x faster than focus (Day 17)", "Exablate needs 1,024 el. + chilled water"),
]
fig, ax = plt.subplots(figsize=(17, 7.6)); ax.axis("off")
cols = ["What the helmet would do", "Noninvasive?", "Simulated number (this work)", "Evidence level (Nov 2026)"]
xs = [0.0, 0.26, 0.34, 0.74]
for x, c in zip(xs, cols): ax.text(x, 1.0, c, fontsize=12, weight="bold", va="bottom", transform=ax.transAxes)
for i, (a, col, verdict, num, ev) in enumerate(rows):
    y = 0.94 - i * 0.085
    ax.add_patch(plt.Rectangle((0, y - 0.035), 1, 0.075, transform=ax.transAxes, color="#f4f4f4" if i % 2 else "white", zorder=0))
    ax.text(xs[0], y, a, fontsize=10.5, va="center", transform=ax.transAxes)
    ax.add_patch(plt.Rectangle((xs[1], y - 0.025), 0.07, 0.05, transform=ax.transAxes, color=col))
    ax.text(xs[1] + 0.035, y, verdict, fontsize=9.5, ha="center", va="center", weight="bold", color="white" if col != Y else "k", transform=ax.transAxes)
    ax.text(xs[2], y, num, fontsize=9.5, va="center", transform=ax.transAxes)
    ax.text(xs[3], y, ev, fontsize=9.5, va="center", transform=ax.transAxes, style="italic")
ax.set_title("Pre-surgery tissue prep with ultrasound + electricity: what the SONIC-EEG helmet can really do", fontsize=14, weight="bold", loc="left", pad=30)
fig.tight_layout(); fig.savefig(FIG / "N4_fig6_feasibility_table.png", dpi=200); plt.close(fig)
json.dump(dict(sonobiopsy_p_detect=sono, eeg_ttf_Vcm=dict(B_8plus8=round(float(eegB), 2), C_16plus16=round(float(eegC), 2), optune_like=round(float(opt), 2))),
          open(RES / "presurgery.json", "w"), indent=1)

# ---------- one-row-per-number CSV summary ----------
import csv
anat = json.load(open(RES / "anatomy_targets.json")); val = json.load(open(RES / "validation_patch_T.json"))
mval = json.load(open(RES / "marmottant_validation.json")); thr = json.load(open(RES / "marmottant_thresholds.json"))
sens = json.load(open(RES / "controller_sensitivity.json"))
S = []
def add(sec, item, value, unit, src): S.append(dict(section=sec, item=item, value=value, unit=unit, source_or_basis=src))
for t in TARGETS:
    add("anatomy", f"{t} skull transmission (full helmet, ray model)", anat[t]["T_eff"], "fraction", "ernie ray trace, Pinton 2012 skull loss")
    add("anatomy", f"{t} element pressure for MI 0.46", anat[t]["element_MPa_for_open"], "MPa", "gain 129 (v3.1)")
add("validation", "48 mm patch transmission, occipital (ray model)", val["35"]["T_patch"], "fraction", "vs Day 9 k-Wave 3D ~0.35")
for v in mval: add("validation", f"Marmottant resonance R0={v['R0_um']} um ODE vs analytic", f"{v['f_res_ODE_MHz']} vs {v['f_res_analytic_MHz']}", "MHz", "Marmottant 2005 Eq. 6")
for k, v in thr.items(): add("bubbles", k, v, "MPa / count", "Marmottant model, Definity-like population")
for r in mc["rows"]:
    add("BBB controller", f"{r['target']} | {r['method']} | P(safe open)", r["p_safe_open"], "probability", "Monte Carlo n=4000")
    add("BBB controller", f"{r['target']} | {r['method']} | P(damage-level)", r["p_damage_risk"], "probability", "Monte Carlo n=4000")
for r in sens: add("BBB sensitivity", r["case"], r["p_safe_open"], "P(safe open), hippocampus", "proposed controller")
for v, d in pk["time_to_open_min"].items():
    for k, m in d.items(): add("BBB volume", f"time to open {v} ({k})", m, "min", "step 4")
for F, f in pk["auc_fold_tau8"].items(): add("antibody PK", f"28-day brain exposure fold, F={F}", f, "x", "2-compartment, tau 8 h")
add("antibody PK", "Rezai 2024 implied exposure fold if drug-only", pk["implied_exposure_fold_if_drug_only"], "x", "centiloids, Rezai 2024 NEJM")
for k in ("Ispta_median", "kill_bulk_20_median", "kill_bulk_20_p10", "kill_bulk_20_p90", "kill_margin_20_median", "delivered_energy_J_cm3_median", "p_bulk_kill_over_99pct"):
    add("SDT", k, round(sdt[k], 3), "", "step 5 Monte Carlo n=4000")
for k, v in ttf.items():
    if "|" in k: add("TTFields FEM", k, v["tumour_E_mean_Vcm"], "V/cm mean in tumour", f"{v['current_A_rms']} A rms")
add("IRE", "current for 500 V/cm from scalp", ttf["IRE_from_scalp"]["current_A"], "A", "FEM scaling")
for c0, d in sono.items():
    for f, p in d.items(): add("sonobiopsy", f"P(detect) c0={c0}/mL fold={f}", p, "probability", "Poisson ddPCR model")
with open(RES / "N4_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(S[0])); w.writeheader(); w.writerows(S)
print(len(S), "summary rows")
