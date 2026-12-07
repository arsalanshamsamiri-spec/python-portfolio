"""Step 8: collect every number into CSVs."""
import json, csv
from pathlib import Path
D = Path(__file__).parent
pads = json.load(open(D / "lf/pads_summary.json")); ttf = json.load(open(D / "ttf_eeg_results.json"))
hs = json.load(open(D / "heat_sens_results.json")); cool = json.load(open(D / "cooled_heating.json"))
ti = json.load(open(D / "ti_results.json"))
rows = []
for k, v in pads.items():
    h = hs.get(k + " @0.707 A", {})
    rows.append(dict(config=k, electrodes="4 pads x 28.3 cm2", current_per_direction_A=0.707,
                     tumour_LMiFI_Vcm=round(v["LMiFI_0707A_Vcm"], 3), tumour_cov_ge1Vcm_pct=round(100 * v["cov_ge1_0707A"], 1),
                     scalp_dT_p999_C_model=round(h.get("scalp_dT_p99_C", float("nan")), 1),
                     scalp_SAR_p999_Wkg=round(h.get("scalp_SAR_p999_Wkg", float("nan")), 0)))
for k, hk in (("Helmet 14 EEG electrodes", "Helmet 14 EEG electrodes @39 mA/electrode"),
              ("Full 64-ch cap (74 sites, 10-10)", "Full 64-ch cap @39 mA/electrode")):
    v = ttf[k]; h = hs[hk]
    rows.append(dict(config=k, electrodes=f"EEG 10 mm, {v['I_max_mA']:.0f} mA max each", current_per_direction_A=round(v["total_current_dir1_A"], 3),
                     tumour_LMiFI_Vcm=round(v["LMiFI_Vcm"], 3), tumour_cov_ge1Vcm_pct=round(100 * v["cov_ge1_Vcm"], 1),
                     scalp_dT_p999_C_model=round(h["scalp_dT_p99_C"], 1), scalp_SAR_p999_Wkg=round(h["scalp_SAR_p999_Wkg"], 0)))
with open(D / "ttfields_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
with open(D / "liquefaction_sensitivity.csv", "w", newline="") as f:
    s = hs["sensitivity_best_pads"]; keys = list(next(iter(s.values())).keys())
    w = csv.writer(f); w.writerow(["case"] + keys); [w.writerow([k] + [None if v[x] is None else round(v[x], 3) for x in keys]) for k, v in s.items()]
with open(D / "ti_results.csv", "w", newline="") as f:
    keys = [k for k in next(iter(ti.values())).keys() if k != "target_vox"]
    w = csv.writer(f); w.writerow(["target"] + keys)
    for k, v in ti.items():
        w.writerow([k] + [v[x] if not isinstance(v[x], float) else round(v[x], 3) for x in keys])
with open(D / "heating_cooling.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config", "h_W_m2K", "scalp_dT_p999_C", "scalp_dT_max_C", "brain_dT_max_C"])
    for k, v in cool.items():
        w.writerow(["Full 64-ch cap EEG TTFields", k[2:], round(v["scalp_dT_p999"], 2), round(v["scalp_dT_max"], 2), round(v["brain_dT_max"], 2)])
print(open(D / "ttfields_summary.csv").read())
