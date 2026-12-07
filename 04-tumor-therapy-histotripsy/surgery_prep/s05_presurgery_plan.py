"""Step 5: pre-surgical 'prep + start surgery' session numbers (analytic, from earlier helmet results).
Histotripsy numbers come from A08 (sonic-eeg-code/ablate/results/A08_treatment_plan.csv: 22,737 spots for a
3 cm tumour + 5 mm margin = 33.5 cm3 -> 1.47 mm3 per spot; T = 0.40; element 0.603 MPa; skull heating from
A08's lumped model). BBB numbers from Day 15 (one spot opens ~40 uL; window MI 0.46-0.8 at 500 kHz).
All BBB timing figures (120 s per spot group, 100 interleaved spots, 5 ms bursts) are ASSUMPTIONS based on
clinical BBB-opening practice, labelled as such in notes.md."""
import csv, json, numpy as np
from pathlib import Path
D = Path(__file__).parent
a08 = list(csv.DictReader(open("/home/user/work/sonic-eeg-code/ablate/results/A08_treatment_plan.csv")))
n_spots = int(a08[0]["n_spots"]); V_plan = 4 / 3 * np.pi * 20.0 ** 3          # mm3
v_spot = V_plan / n_spots
V_tum = 4 / 3 * np.pi * 15.0 ** 3
rows = []
for r in a08:
    pps, rate = int(r["pulses_per_spot"]), int(r["total_pulse_rate_Hz"])
    if rate not in (200, 500):
        continue
    for t_min in (2, 5, 6, 10, 15, 20):
        V = min(rate * t_min * 60 / pps * v_spot, V_plan)
        rows.append(dict(pulses_per_spot=pps, rate_Hz=rate, skull_dT_C=float(r["skull_dT_max_C"]),
                         skull_CEM43_full_plan_min=float(r["skull_CEM43_min"]), minutes=t_min,
                         liquefied_cm3=round(V / 1000, 2), frac_of_tumour=round(min(V / V_tum, 1), 3),
                         core_diameter_mm=round(2 * (3 * min(V, V_tum) / (4 * np.pi)) ** (1 / 3), 1),
                         minutes_for_whole_tumour=round(V_tum / v_spot * pps / rate / 60, 1),
                         minutes_for_tumour_plus_margin=float(r["treatment_min"])))
with open(D / "histotripsy_debulk.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows:
    if r["minutes"] in (6, 20):
        print(r)

# BBB opening of the infiltrated margin (3 mm and 5 mm shells around the 30 mm tumour)
bbb = {}
for shell in (3, 5):
    V = 4 / 3 * np.pi * ((15 + shell) ** 3 - 15 ** 3) / 1000          # mL
    spots = int(np.ceil(V / 0.040))
    for inter in (50, 100):
        groups = int(np.ceil(spots / inter)); t = groups * 120 / 60
        bbb[f"{shell}mm_shell_{inter}_interleaved"] = dict(volume_mL=round(V, 1), spots=spots, minutes=t,
                                                          duty_pct=inter * 0.5)
# skull load of BBB vs histotripsy (A08 formula: average intensity ~ p_el^2 * duty)
T, G = 0.40, float(a08[0]["G"])
p_bbb_el = 0.45 / (T * G)                                          # MPa at element for 0.45 MPa in brain
p_h_el = float(a08[0]["element_MPa"])
duty_h = 2 / 500e3 * 500
for k, v in bbb.items():
    v["skull_load_vs_histotripsy_500Hz"] = round((p_bbb_el ** 2 * v["duty_pct"] / 100) / (p_h_el ** 2 * duty_h), 3)
print(json.dumps(bbb, indent=1))
json.dump(dict(v_spot_mm3=v_spot, n_spots_plan=n_spots, V_tumour_cm3=V_tum / 1000, bbb=bbb,
               p_bbb_element_MPa=p_bbb_el), open(D / "presurgery_numbers.json", "w"), indent=1)
