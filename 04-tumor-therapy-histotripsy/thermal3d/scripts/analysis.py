"""Extra numbers: acoustic power budget, skull-vs-focus heating rates (spot vs whole tumour), pre-cooling time."""
import numpy as np, th3d as H
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#e34948"]

src = np.load("src_s2.npz")
m = H.build_model(2, verbose=False)
st = dict(zip(("P_total", "P_bone", "P_brain", "P_scalp", "P_reflect", "P_ptv"), src["stats"][0]))
rows = []
other = st["P_total"] - st["P_bone"] - st["P_brain"] - st["P_scalp"] - st["P_reflect"]
budget = [("absorbed in skull", st["P_bone"]), ("reflected at skull/water", st["P_reflect"]),
          ("absorbed in scalp + muscle", st["P_scalp"]), ("absorbed in brain (all)", st["P_brain"] - st["P_ptv"]),
          ("absorbed in tumour + margin", st["P_ptv"]), ("leaves the head / other", other)]
fig, ax = plt.subplots(figsize=(10, 4.8))
names = [b[0] for b in budget][::-1]; vals = [100 * b[1] / st["P_total"] for b in budget][::-1]
cols = [C[1], C[5], C[3], C[2], C[0], "#9a9a96"][::-1]
ax.barh(names, vals, color=cols, height=0.6)
for i, v in enumerate(vals):
    ax.text(v + 0.5, i, f"{v:.1f} %", va="center")
ax.set_xlabel("share of the sound power the helmet sends out (%)")
ax.set_title(f"Where the helmet's sound energy goes (ray model, ernie): skull absorbs {st['P_bone']/st['P_ptv']:.0f}x more than the target")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout(); fig.savefig("figures/power_budget.png", dpi=200); plt.close(fig)
for n, v in budget:
    rows.append(dict(quantity=n, percent_of_emitted=round(100 * v / st["P_total"], 2), W_per_MPa2=round(v, 1)))

# heating rates per (1 MPa element pressure)^2
T = 0.40; G = float(src["G"])
alpha_b = H.A.day6().PROPS[2][2] * 0.5 ** 1.5 * 100 / 8.686
q_focus = 2 * alpha_b * (T * G * 1e6) ** 2 / (2 * 1546 * 1046)       # W/m3, stationary focal spot, linear
rc_brain = 1045 * 3696; rc_bone = 1908 * 1313
q = src["q_c"]
q_skull_pk = float(q[m.bone].max()); q_skull_p99 = float(np.percentile(q[m.bone], 99.9))
q_ptv = float(q[m.ptv].mean())
V_eff = float(src["V_eff"])
q_ptv_focal = 2 * alpha_b * (T * G * 1e6) ** 2 / (2 * 1546 * 1046) * V_eff / (m.ptv.sum() * 8e-9)   # swept focus spread over PTV
r_spot = (q_focus / rc_brain) / (q_skull_pk / rc_bone)
r_vol = ((q_ptv + q_ptv_focal) / rc_brain) / (q_skull_pk / rc_bone)
print(f"stationary focus dT/dt {q_focus/rc_brain:.1f} C/s per MPa^2; hottest skull voxel {q_skull_pk/rc_bone:.1f} C/s per MPa^2")
print(f"single spot: focus heats {r_spot:.1f}x faster than hottest skull (Day 17 patch: skull 24x faster than focus)")
print(f"whole PTV (swept): target heats {r_vol:.3f}x as fast as hottest skull (i.e. skull {1/r_vol:.0f}x faster)")
rows += [dict(quantity="stationary focus dT/dt per MPa^2 (C/s)", value=round(q_focus / rc_brain, 2)),
         dict(quantity="hottest skull voxel dT/dt per MPa^2 (C/s)", value=round(q_skull_pk / rc_bone, 3)),
         dict(quantity="skull 99.9th percentile dT/dt per MPa^2 (C/s)", value=round(q_skull_p99 / rc_bone, 3)),
         dict(quantity="whole-PTV mean dT/dt per MPa^2, swept focus (C/s)", value=round((q_ptv + q_ptv_focal) / rc_brain, 4)),
         dict(quantity="single spot: focus/skull heating-rate ratio", value=round(r_spot, 2)),
         dict(quantity="whole tumour+margin: target/skull heating-rate ratio", value=round(r_vol, 4)),
         dict(quantity="swept focal share of PTV heating", value=round(q_ptv_focal / (q_ptv + q_ptv_focal), 3))]

# pre-cooling: from 37 C everywhere, chilled water switched on at t = 0
S = H.Solver(m, verbose=False)
Tst = S.T0.copy()
iv = int(np.argmax(np.where(S.i_bone, S.vec(q), -1)))
Tcur = np.full(S.nT, 37.0); tt = [0]; tv = [37.0]
for k in range(40):
    S.T0 = Tcur
    oo = S.run([(60.0, None)], full=True)
    Tcur = oo["T_final"]; tt.append(60 * (k + 1)); tv.append(float(Tcur[iv]))
S.T0 = Tst
tv = np.array(tv); goal = Tst[iv] + 0.1 * (37 - Tst[iv])
t90 = tt[int(np.argmax(tv <= goal))] / 60 if (tv <= goal).any() else np.nan
print("hottest-heated skull voxel: steady chilled baseline %.1f C; 90%% of the cooling reached after %.0f min" % (Tst[iv], t90))
rows.append(dict(quantity="steady chilled baseline at hottest-heated skull voxel (C)", value=round(float(Tst[iv]), 2)))
rows.append(dict(quantity="pre-cool time to reach 90% of that cooling (min)", value=t90))
rows.append(dict(quantity="hottest-heated skull voxel temperature after 10/20/40 min pre-cool (C)",
                 value=f"{tv[10]:.1f}/{tv[20]:.1f}/{tv[40]:.1f}"))
H.A.write_csv("results/power_budget_and_rates.csv", rows)
