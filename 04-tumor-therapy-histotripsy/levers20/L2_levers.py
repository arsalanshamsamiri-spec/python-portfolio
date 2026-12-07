"""L2: quantify each lever, the honest combination, the 3 cm waterfall, and which sizes meet 20 min."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lv_common import *

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14})
T_A02 = float(os.environ.get("T_A02", "0.40"))   # skull transmission used for the headline (A02 if available)

# ------------------------------------------------------------------ 1. lever table (3 cm, each alone) -------
base = HK[30][3]
base_model = plan_time(30, 2, "A08")
fix = base / base_model       # report relative to histo_kill's exact 153 min
def t3(**kw):
    kw.setdefault("cycles", 2); kw.setdefault("curve", "A08")
    return plan_time(30, **kw) * fix

rim_bbb_rate = 33.5 / 20.0   # mL/min, bbb_drug (8 foci, skull <= +4 C, 0.37 s per spot)
def core_rim(size, sc, sessions=1, T=0.40):
    r = size / 2
    vf = ((r + 2) / (r + 5)) ** 3
    th = plan_time(size, 1, THERM[sc], DOSE[sc], ACC[sc], APERTURE[sc], vol_frac=vf, sessions=sessions, T=T, prf_cap=PRF_CAP[sc])
    rim_mL = HK[size][0] * (1 - vf)
    rate = rim_bbb_rate if sc != "optimistic" else 33.5 / 10.8   # bbb_drug: 0.2 s per spot
    return th + rim_mL / rate / sessions

levers = [
    # name, time alone, evidence, note
    ("Baseline (histo_kill)", base, "-", "2-cycle, no cooling credit (+4 C), 99 % kill model n0 = 30, 1.5x margin"),
    ("1-cycle pulses", t3(cycles=1), "Strong", "All Michigan transcranial arrays use 1-cycle pulses; same 26 MPa intrinsic threshold (Vlaisavljevich 2015). Needs broadband elements."),
    ("Chilled water 15 C + 45 C skull cap", t3(curve="chill_seq"), "Moderate", "thermal3d 3D Pennes on ernie. Water cooling is standard on Exablate; the 45 C absolute cap (vs +4 C rise) is below the 47 C/1 min bone-injury threshold (Eriksson & Albrektsson 1983). Model-only for histotripsy."),
    ("+ octant interleaving (skull patches rest)", t3(curve="chill_int"), "Moderate (model)", "thermal3d: interleaving 8 positioner octants in 20 s blocks lets 1.49x more pulses through than doing them one after another (1016 vs 682 Hz at 45 C)."),
    ("Bubble-memory-aware ordering", base, "Strong (already in baseline)", "Wang 2012: re-hitting a spot within 2 ms needs ~12x more pulses. histo_kill already keeps >= 200 ms between hits (efficiency 1.0). Losing it would cost up to 12x."),
    ("Overdrive 1.6 (bigger cloud per shot)", base, "Model (already in baseline)", "histo_kill planner: 1.2x = 85 min, 1.4x = 39, 1.6x = 35, 2.6x = 94 (2 cm). 1.6 is already the optimum; more hits the 1 MPa element cap."),
    ("Literature dose (central)", t3(dose=DOSE["central"]), "Moderate", "~100 overlapping clouds per voxel instead of ~210 (Lu 2022 pig brain 50 pulses/mm3 at 700 kHz, scaled to 500 kHz focal volume)."),
    ("Literature dose (optimistic)", t3(dose=DOSE["optimistic"]), "Weak-moderate", "~30 clouds per voxel (Duclos 2023 damage plateau at 10-20 pulses/point; Gerhardson 2017 clot liquefaction at 50 pulses on a 3 mm grid). Clot is softer than tumour."),
    ("Larger radiating area (+40 %)", t3(k_heat=1.4), "Physics (cost +$0.1-0.2M)", "Skull heat per pulse ~ 1/(total element area) at fixed focal pressure. Extend 75 -> 84 deg and tile elements (fill 0.82 -> 0.95). New array build."),
    ("Accuracy overhead (2x margin + feedback)", t3(accuracy=ACC["central"]), "Model (histo_kill MC)", "Needed to reach 95 % complete kill. This makes things SLOWER (x1.33-1.75; MC median, IQR x1.0-2.0)."),
    ("Two sessions (per-session time)", t3(sessions=2), "Strong (clinical practice)", "Staged treatments are routine (radiosurgery, liver histotripsy of several tumours). Skull cools between days. Total time is unchanged."),
    ("Core + rim hybrid (histotripsy GTV+2 mm, BBB rim)", None, "Weak for killing the rim", "Rim gets BBB opening + chemo: delivery up 1.7-5.9x but rim kill only 3-16 % per course (bbb_drug); SDT adds < 0.001 log (sonodynamic). Faster, but the rim is NOT accurately killed."),
]
r = 15.0; vf3 = ((r + 2) / (r + 5)) ** 3
levers[-1] = (levers[-1][0], t3(vol_frac=vf3) + HK[30][0] * (1 - vf3) / rim_bbb_rate, levers[-1][2], levers[-1][3])
with open("lever_table_3cm.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["lever", "time_alone_min", "speedup_vs_baseline", "evidence", "note"])
    for n, t, e, note in levers:
        w.writerow([n, round(t, 1), round(base / t, 2), e, note])

# ------------------------------------------------------------------ 2. waterfall (3 cm, central path) -------
steps = []
def add(label, t, kind="lever"):
    steps.append((label, t, kind))
add("histo_kill\nbaseline\n(T 0.40)", base, "start")
Ta = T_A02
t = plan_time(30, 2, "A08", T=Ta) * fix; add("A02 3D skull:\nT = %.2f\n(1 MPa cap ->\noverdrive 1.4)" % Ta, t, "up")
t = plan_time(30, 1, "A08", T=Ta) * fix; add("1-cycle\npulses", t)
t = plan_time(30, 1, "chill_seq", T=Ta) * fix; add("Chilled water\n+ 45 °C cap", t)
t = plan_time(30, 1, "chill_int", T=Ta) * fix; add("Interleave\noctants", t)
add("Memory-aware\norder (kept)", t, "zero")
t = plan_time(30, 1, "chill_int", DOSE["central"], T=Ta) * fix; add("Literature\ndose (central)", t)
t_c1 = plan_time(30, 1, "chill_int", DOSE["central"], ACC["central"], T=Ta) * fix; add("Accuracy:\n2× margin\n+ feedback", t_c1, "up")
add("ONE SESSION\n(central)", t_c1, "total")
t_c2 = plan_time(30, 1, "chill_int", DOSE["central"], ACC["central"], sessions=2, T=Ta) * fix; add("2 sessions\n(per session)", t_c2, "opt")
t_cr = core_rim(30, "central", T=Ta) * fix
add("Option: core\n+ BBB rim\n(rim not killed)", t_cr, "opt2")

with open("waterfall_3cm.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "time_after_step_min", "kind"])
    for l, tt, k in steps:
        w.writerow([l.replace("\n", " "), round(tt, 1), k])

fig, ax = plt.subplots(figsize=(15, 7.5))
prev = None
col = {"start": "#555555", "lever": "#2a7ab9", "zero": "#9bbbd4", "up": "#d1495b", "total": "#1b5e20",
       "opt": "#8e6c8a", "opt2": "#c9a227"}
for i, (l, tt, k) in enumerate(steps):
    if k in ("start", "total", "opt", "opt2"):
        lo, hi = 0, tt
    else:
        lo, hi = min(prev, tt), max(prev, tt)
        if k == "zero":
            lo, hi = tt * 0.97, tt * 1.03
    ax.bar(i, hi - lo, bottom=lo, color=col[k], edgecolor="k", width=0.7, hatch="//" if k == "opt2" else None)
    lab_ = f"{tt:.0f} min" if tt >= 10 else f"{tt:.1f} min"
    if k == "lever":
        ax.text(i, lo / 1.06, lab_, ha="center", va="top", fontsize=12, fontweight="bold")
    else:
        ax.text(i, hi * 1.06, lab_, ha="center", fontsize=12, fontweight="bold")
    if k in ("lever", "up") and prev:
        ax.text(i, np.sqrt(lo * hi), f"×{prev / tt:.2f}" if k == "lever" else f"×{tt / prev:.2f}", ha="center",
                va="center", color="white", fontsize=11, fontweight="bold")
    if k not in ("opt", "opt2"):
        prev = tt
ax.axhline(20, color="red", ls="--", lw=2.5); ax.text(-0.45, 21.5, "20-min goal", color="red", ha="left", fontsize=13, fontweight="bold")
ax.set_yscale("log"); ax.set_ylim(2, 800)
ax.set_xticks(range(len(steps))); ax.set_xticklabels([s[0] for s in steps], fontsize=10.5)
ax.set_ylabel("Treatment time for 3 cm tumour + 5 mm margin (min, log scale)")
ax.set_title("3 cm tumour (A02 skull T %.2f): levers bring %d min to %d min in one session, or 2 sessions of %d min (central case)" % (Ta, round(steps[1][1]), round(t_c1), round(t_c2)), fontsize=13.5)
ax.grid(axis="y", which="both", alpha=0.3)
plt.tight_layout(); plt.savefig("figures/waterfall_3cm.png", dpi=200); plt.close()

# ------------------------------------------------------------------ 3. sizes x scenarios -------------------
rows = []
for sc in ("conservative", "central", "optimistic"):
    for s in SIZES:
        fx = HK[s][3] / plan_time(s, 2, "A08")
        for T in (0.288, 0.30, 0.40, 0.50):
            one = plan_time(s, 1, THERM[sc], DOSE[sc], ACC[sc], APERTURE[sc], T=T, prf_cap=PRF_CAP[sc]) * fx
            two = plan_time(s, 1, THERM[sc], DOSE[sc], ACC[sc], APERTURE[sc], sessions=2, T=T, prf_cap=PRF_CAP[sc]) * fx
            cr = core_rim(s, sc, T=T) * fx
            # element pressure check: 0.803 MPa at T 0.4 scales as 0.4/T; feedback raises it further
            p_el = P_EL * 0.40 / T
            p_el = p_el * 1.4 / 1.6 if p_el > 1.0 else p_el   # overdrive drops to 1.4 under the 1 MPa cap
            rows.append(dict(scenario=sc, tumour_mm=s, ptv_mL=HK[s][0], T=T, element_MPa=round(p_el, 2),
                             element_ok=p_el <= 1.0, one_session_min=round(one, 1), meets_20_one=one <= 20,
                             two_sessions_min_each=round(two, 1), meets_20_two=two <= 20,
                             core_rim_min=round(cr, 1), meets_20_core_rim=cr <= 20))
with open("sizes_scenarios.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

fig, axs = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
for ax, sc in zip(axs, ("conservative", "central", "optimistic")):
    x = np.arange(len(SIZES))
    for j, (key, lab, c) in enumerate([("one_session_min", "1 session", "#2a7ab9"),
                                        ("two_sessions_min_each", "2 sessions (each)", "#8e6c8a"),
                                        ("core_rim_min", "core + BBB rim*", "#c9a227")]):
        y = [next(r[key] for r in rows if r["scenario"] == sc and r["tumour_mm"] == s and r["T"] == T_A02) for s in SIZES]
        lo = [next(r[key] for r in rows if r["scenario"] == sc and r["tumour_mm"] == s and r["T"] == 0.5) for s in SIZES]
        hi = [next(r[key] for r in rows if r["scenario"] == sc and r["tumour_mm"] == s and r["T"] == 0.4) for s in SIZES]
        ax.bar(x + (j - 1) * 0.27, y, 0.27, color=c, edgecolor="k", label=lab, hatch="//" if j == 2 else None,
               yerr=[np.maximum(np.array(y) - lo, 0), np.maximum(np.array(hi) - y, 0)], capsize=3)
    ax.axhline(20, color="red", ls="--", lw=2)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{s // 10} cm" for s in SIZES])
    ax.set_title(sc.capitalize()); ax.grid(axis="y", which="both", alpha=0.3)
axs[0].set_ylabel("Minutes per session (log)"); axs[0].legend(fontsize=10, loc="upper left")
fig.suptitle("Which tumours fit in 20 min? (bars: A02 skull T = %.3f; whiskers down to T = 0.5)" % T_A02, fontsize=14)
fig.text(0.5, 0.005, "*core + rim: histotripsy kills tumour + 2 mm; the outer 3 mm only gets BBB opening (not a kill).", ha="center", fontsize=11)
plt.tight_layout(rect=(0, 0.03, 1, 0.95)); plt.savefig("figures/sizes_vs_20min.png", dpi=200); plt.close()

# ------------------------------------------------------------------ print summary ---------------------------
for n, t, e, note in levers:
    print(f"{n:50s} {t:7.1f} min  x{base / t:5.2f}  {e}")
print()
for l, tt, k in steps:
    print(f"{l.replace(chr(10), ' '):45s} {tt:7.1f}")
print()
for r_ in rows:
    if r_["T"] == T_A02:
        print(r_)
