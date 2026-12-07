"""1 mm grid check of the 2 mm results (electronic-steering-only plans, which need only the centre source)."""
import sys, os, csv
sys.argv = ["plans.py", "v1", "1"]; os.environ["SRCFILE"] = "src_s1.npz"
import plans as P
rows2 = list(csv.DictReader(open("results/histotripsy_plans_s2.csv")))
out = []
for r in rows2:
    if r["ordering"] == "elec" and r["plan"] == "intrinsic" and r["T"] == "0.4" and r["feasible"] == "True" \
            and r["limit"] in ("therapy_skull47", "stim_plus2C") and r["pulses_per_spot"] in ("10", "50"):
        R, Np = float(r["total_pulse_rate_Hz"]), int(r["pulses_per_spot"])
        o = P.evaluate(("v1", Np, R), lambda: P.hist_schedule(R, Np, "elec", 0.4, 26.0))
        out.append(dict(pulses_per_spot=Np, limit=r["limit"], rate_Hz=R, treatment_min=r["treatment_min"],
                        skull_peak_2mm=r["skull_peak_C"], skull_peak_1mm=round(o["skull_peak"], 2),
                        skull_rise_2mm=r["skull_rise_C"], skull_rise_1mm=round(o["skull_rise"], 2),
                        offbrain_CEM_2mm=r["offbrain_CEM43_min"], offbrain_CEM_1mm=round(o["off_cem"], 4),
                        nonPTV_rise_2mm=r["nonPTV_rise_C"], nonPTV_rise_1mm=round(o["nonptv_rise"], 2)))
        P.A.write_csv("results/grid_check_1mm_vs_2mm.csv", out)
        print(out[-1], flush=True)
