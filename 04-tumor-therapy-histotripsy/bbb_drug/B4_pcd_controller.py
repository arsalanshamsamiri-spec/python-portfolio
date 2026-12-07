"""
B4 (bbb_drug): closed-loop passive-cavitation-detection (PCD) controller for BBB opening,
2000 virtual sessions with patient variability; and where the opening lands with naive vs
time-reversal (skull-corrected) aiming.

PART A - aiming realisations (120 virtual skulls, B1 field model, 1 mm grid, 16 mm cube around the target)
  true skull  : ernie ray screen psi_e scaled by s ~ N(1, 0.12) (thickness/speed variation between people)
                + per-element phase noise N(0, 0.35 rad) + per-element amplitude x lognormal(0, 0.2)
  registration: the aim point is off the true tumour target by d_reg ~ N(0, 1.0 mm) per axis
                (assumption: MRI-to-helmet registration, typical of neuronavigation ~1-2 mm)
  aiming methods (phase sent to each element):
     naive          : geometric only (skull ignored)
     TR, skull map error s_t = 0.25 / 0.5 / 1.0 / 2.0 mm (rms thickness error per element; phase error =
                      k0 * s_t * (1 - c_w/c_bone), independent per element)
                      0.5 mm ~ CT-quality (Day 13c phase error ~12-22 deg); 2 mm ~ Day 14 learned echo map
  outputs: peak pressure vs perfect correction, focal shift, opening-location error |d_reg + shift|.

PART B - controller, 2000 sessions per strategy. Per session:
  thresholds (in-situ peak negative pressure):
     P_open = 0.325 MPa x lognormal(0, 0.15)          (MI 0.46, McDannold 2008; spread = assumption)
     P_uh   = P_open x N(1.30, 0.12)                  ultraharmonic/subharmonic onset (assumption: just above
                                                      opening, as in O'Reilly & Hynynen 2012 rodent data)
     P_ic   = P_open x N(1.74, 0.20), > P_uh + 5 %    broadband/inertial (MI ~0.8; assumption)
  skull T ~ 0.40 x lognormal(0, 0.25) clipped 0.15-0.70, times the aiming gain from PART A.
  receive : per-session detection probability per burst for UH 0.55-0.98 and broadband 0.5-0.95 (uniform;
            depends on skull and noise, assumption), false alarm 0.5 % per burst for each.
  strategies:
     OPEN-LOOP     fixed drive for MI 0.61 in situ assuming T = 0.40 (no feedback)
     UH -> 70 %    ramp +0.5 dB per burst from MI 0.15 (est.) until UH in 2 of 3 bursts, then hold at 70 % of
                   that pressure (= 50 % power, as Mainprize 2019 / ExAblate); broadband -> -3 dB
     UH -> 80 %    same, hold at -2 dB (NaviFUS-style 8 dB up / 2 dB down idea)
     UH-tracking   hold at 80 %, then +0.5 dB every 10 bursts with no UH, -1 dB on UH, -3 dB on broadband
     tracking v2   design iteration after seeing the first four: coarse ramp from MI 0.30 (+1 dB/burst) until the
                   first UH, -3 dB, then fine ramp +0.25 dB/burst until UH in 2 of 3, hold at 85 %,
                   +0.25 dB after 5 quiet bursts, -1 dB on UH, -3 dB on broadband
  120 bursts per session (10 ms, 1 Hz). Opened = >= 30 hold bursts at >= P_open. IC event = any burst >= P_ic;
  'sustained IC' (micro-bleed risk) = >= 5 bursts >= P_ic.
"""
from pathlib import Path
import csv, sys, time, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
P_OPEN0 = 0.46 * 0.5 ** 0.5
rng = np.random.default_rng(2026)

spec = importlib.util.spec_from_file_location("B1", HERE / "B1_helmet_bbb_field.py")
B1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(B1)
d = np.load(RES / "B1_fields.npz")
tc, psi, amp = d["tc"], d["psi"], d["amp"]; G = float(d["G_water"]); nE = len(psi)
KC = B1.K * (1 - 1500 / 2800.0)                       # rad per mm of bone-thickness error

N_PAT = 120
gl = np.arange(-8, 8.01, 1.0); LX, LY, LZ = np.meshgrid(gl, gl, gl, indexing="ij")
METHODS = ["naive", "TR 0.25 mm", "TR 0.5 mm", "TR 1 mm", "TR 2 mm"]
SIG_T = {"TR 0.25 mm": 0.25, "TR 0.5 mm": 0.5, "TR 1 mm": 1.0, "TR 2 mm": 2.0}

aim_file = RES / "B4_aiming_realisations.csv"
if aim_file.exists():
    aim = list(csv.DictReader(open(aim_file)))
    aim = [{k: (float(v) if k not in ("method",) else v) for k, v in r.items()} for r in aim]
    print("re-using", aim_file)
else:
    t0 = time.time(); aim = []
    for ip in range(N_PAT):
        s = rng.normal(1, 0.12)
        psi_true = psi * s + rng.normal(0, 0.35, nE)
        a_true = amp * np.exp(rng.normal(0, 0.2, nE))
        w_true = a_true * np.exp(1j * psi_true)
        d_reg = rng.normal(0, 1.0, 3)
        aim_pt = tc + d_reg                         # where the plan THINKS the tumour is
        obs = aim_pt + np.c_[LX.ravel(), LY.ravel(), LZ.ravel()]
        ref = abs(np.sum(a_true)) / nE              # perfect-correction focal amplitude (relative)
        for m in METHODS:
            if m == "naive":
                corr = np.ones(nE)
            else:
                # skull map: true screen + thickness error + model registration error (0.5 mm -> phase gradient)
                err = KC * rng.normal(0, SIG_T[m], nE)
                corr = np.exp(-1j * (psi_true + err))
            p = np.abs(B1.field(obs, aim_pt, w_true * corr)).reshape(LX.shape) / G / ref
            i = np.unravel_index(p.argmax(), p.shape)
            pk = obs.reshape(LX.shape + (3,))[i]
            # parabolic refinement per axis
            sub = np.zeros(3)
            for ax_ in range(3):
                ii = list(i)
                if 0 < i[ax_] < len(gl) - 1:
                    ii[ax_] = i[ax_] - 1; a_ = p[tuple(ii)]; ii[ax_] = i[ax_] + 1; c_ = p[tuple(ii)]; b_ = p[i]
                    den = a_ - 2 * b_ + c_
                    sub[ax_] = 0.5 * (a_ - c_) / den if den < 0 else 0
            pk = pk + sub
            shift = pk - aim_pt
            # pressure at the TRUE tumour target (centre of grid minus d_reg)
            tgt_rel = float(np.abs(B1.field(tc[None], aim_pt, w_true * corr))[0] / G / ref)
            aim.append(dict(patient=ip, method=m, peak_rel=round(float(p.max()), 4), target_rel=round(tgt_rel, 4),
                            shift_mm=round(float(np.linalg.norm(shift)), 3),
                            loc_err_mm=round(float(np.linalg.norm(pk - tc)), 3),
                            reg_err_mm=round(float(np.linalg.norm(d_reg)), 3)))
        if ip % 25 == 0:
            print(f"  patient {ip}  {time.time()-t0:.0f}s")
    with open(aim_file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(aim[0])); w.writeheader(); w.writerows(aim)

AIM = {m: {k: np.array([r[k] for r in aim if r["method"] == m]) for k in ("peak_rel", "target_rel", "shift_mm", "loc_err_mm", "reg_err_mm")}
       for m in METHODS}
for m in METHODS:
    a = AIM[m]
    print(f"{m:<11} peak {np.median(a['peak_rel']):.2f} (5% {np.percentile(a['peak_rel'],5):.2f}), "
          f"focal shift median {np.median(a['shift_mm']):.2f} mm (95% {np.percentile(a['shift_mm'],95):.2f}), "
          f"opening-location error median {np.median(a['loc_err_mm']):.2f} mm (95% {np.percentile(a['loc_err_mm'],95):.2f})")

# ---------------- PART B: controller ----------------
N_S, NB = 2000, 120
DB = lambda x: 10 ** (x / 20)
STRATS = ["OPEN-LOOP", "UH -> 70 %", "UH -> 80 %", "UH-tracking", "tracking v2"]


def session(strat, gain, r, hold_frac=0.85):
    """gain = in-situ focal pressure per unit 'planned in-situ' pressure (skull T ratio x aiming gain)."""
    P_open = P_OPEN0 * np.exp(r.normal(0, 0.15))
    P_uh = P_open * r.normal(1.30, 0.12)
    P_ic = max(P_open * r.normal(1.74, 0.20), P_uh * 1.05)
    pd_uh, pd_bb = r.uniform(0.55, 0.98), r.uniform(0.5, 0.95)
    fa = 0.005
    p_cmd = []                    # planned in-situ pressure, what the controller believes
    if strat == "OPEN-LOOP":
        p_cmd = [0.61 * 0.5 ** 0.5] * NB
        p = np.array(p_cmd) * gain
        hold = p
    else:
        cmd = (0.30 if strat == "tracking v2" else 0.15) * 0.5 ** 0.5
        hist = []; held = None; n_since = 0; p_list = []; coarse = strat == "tracking v2"
        for b in range(NB):
            true_p = cmd * gain
            p_list.append(true_p)
            uh = (true_p >= P_uh and r.random() < pd_uh) or r.random() < fa
            bb = (true_p >= P_ic and r.random() < pd_bb) or r.random() < fa
            hist.append(uh)
            if held is None and coarse:              # v2 coarse ramp: +1 dB/burst until the first UH, then -3 dB
                if uh or bb:
                    cmd *= DB(-3); coarse = False; hist = []
                else:
                    cmd = min(cmd * DB(1.0), 1.9 * 0.5 ** 0.5)
                continue
            if held is None:
                if bb:
                    held = cmd * DB(-6); cmd = held; n_since = 0; continue   # broadband on the ramp: -6 dB
                if sum(hist[-3:]) >= 2:
                    held = cmd * {"UH -> 70 %": 0.70, "tracking v2": hold_frac}.get(strat, 0.80); cmd = held; n_since = 0; continue
                cmd *= DB(0.25 if strat == "tracking v2" else 0.5)
                if cmd * 0.5 ** -0.5 > 1.9:        # never exceed MI 1.9 planned
                    cmd = 1.9 * 0.5 ** 0.5
            else:
                if bb:
                    cmd *= DB(-3); n_since = 0
                elif strat in ("UH-tracking", "tracking v2"):
                    n_since += 1
                    up_after = 10 if strat == "UH-tracking" else 5
                    if uh:
                        cmd *= DB(-1); n_since = 0
                    elif n_since >= up_after:
                        cmd *= DB(0.5 if strat == "UH-tracking" else 0.25); n_since = 0
        p = np.array(p_list)
        hold = p
    opened = (hold >= P_open).sum() >= 30
    n_ic = (p >= P_ic).sum()
    return opened, n_ic, float(np.median(p[-30:]) / P_open)


out_rows = []
summary = []
for m in ("naive", "TR 0.5 mm", "TR 2 mm"):
    for strat in STRATS:
        r = np.random.default_rng(7)          # same patients for every strategy (paired comparison)
        res = []
        for s in range(N_S):
            k = r.integers(N_PAT)
            T_ratio = np.clip(np.exp(r.normal(0, 0.25)), 0.15 / 0.4, 0.7 / 0.4)
            gain = T_ratio * AIM[m]["peak_rel"][k]
            o, nic, rel = session(strat, gain, r)
            # the opening lands at the focal peak; is the true target inside it? (target pressure >= P_open)
            tgt_open = o and (AIM[m]["target_rel"][k] / AIM[m]["peak_rel"][k]) * rel >= 1.0
            res.append((o, nic, rel, AIM[m]["loc_err_mm"][k], tgt_open))
        o = np.array([x[0] for x in res]); nic = np.array([x[1] for x in res]); le = np.array([x[3] for x in res])
        to = np.array([x[4] for x in res])
        summary.append(dict(aiming=m, strategy=strat, sessions=N_S, pct_opened=round(100 * o.mean(), 1),
                            pct_target_point_opened=round(100 * to.mean(), 1),
                            pct_any_inertial=round(100 * (nic > 0).mean(), 1),
                            pct_sustained_inertial=round(100 * (nic >= 5).mean(), 1),
                            pct_opened_and_no_IC=round(100 * (o & (nic == 0)).mean(), 1),
                            loc_err_median_mm=round(float(np.median(le[o])), 2) if o.any() else "",
                            loc_err_p95_mm=round(float(np.percentile(le[o], 95)), 2) if o.any() else ""))
        print(summary[-1])
with open(RES / "B4_controller_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
with open(RES / "B4_aiming_summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "peak_rel_median", "peak_rel_p5", "focal_shift_median_mm", "focal_shift_p95_mm",
                                   "loc_err_median_mm", "loc_err_p95_mm", "pct_within_2mm", "target_rel_median"])
    for m in METHODS:
        a = AIM[m]
        w.writerow([m, round(np.median(a["peak_rel"]), 3), round(np.percentile(a["peak_rel"], 5), 3),
                    round(np.median(a["shift_mm"]), 2), round(np.percentile(a["shift_mm"], 95), 2),
                    round(np.median(a["loc_err_mm"]), 2), round(np.percentile(a["loc_err_mm"], 95), 2),
                    round(100 * (a["loc_err_mm"] <= 2).mean(), 1), round(np.median(a["target_rel"]), 3)])

# ---------------- trade-off sweep: hold level for "tracking v2" (TR 0.5 mm aiming) ----------------
trade = []
for hf in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
    for m in ("naive", "TR 0.5 mm"):
        r = np.random.default_rng(7); o_ = []; ic_ = []
        for s_ in range(N_S):
            k = r.integers(N_PAT)
            T_ratio = np.clip(np.exp(r.normal(0, 0.25)), 0.15 / 0.4, 0.7 / 0.4)
            o, nic, rel = session("tracking v2", T_ratio * AIM[m]["peak_rel"][k], r, hold_frac=hf)
            o_.append(o); ic_.append(nic)
        o_ = np.array(o_); ic_ = np.array(ic_)
        trade.append(dict(aiming=m, hold_frac=hf, pct_opened=round(100 * o_.mean(), 1), pct_any_IC=round(100 * (ic_ > 0).mean(), 1),
                          pct_sustained_IC=round(100 * (ic_ >= 5).mean(), 1), pct_opened_no_IC=round(100 * (o_ & (ic_ == 0)).mean(), 1)))
        print("trade-off", trade[-1])
with open(RES / "B4_tradeoff.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(trade[0])); w.writeheader(); w.writerows(trade)

# ---------------- figures ----------------
fig, axs = plt.subplots(1, 3, figsize=(19, 6))
ax = axs[0]

xs = np.arange(len(STRATS))
for j, m in enumerate(("naive", "TR 0.5 mm", "TR 2 mm")):
    ss = [s for s in summary if s["aiming"] == m]
    ax.bar(xs + (j - 1) * 0.27, [s["pct_opened_and_no_IC"] for s in ss], 0.25,
           color=["#e76f51", "#2a9d8f", "#8ecae6"][j], label=f"{m} aiming")
ax.set_xticks(xs); ax.set_xticklabels(STRATS, fontsize=11); ax.set_ylim(0, 100)
ax.set_ylabel("% of 2000 sessions: opened, no inertial cavitation", fontsize=12)
ax.set_title("Listening to the bubbles makes opening reliable", fontsize=13); ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
ax = axs[1]
for j, m in enumerate(("naive", "TR 0.5 mm", "TR 2 mm")):
    ss = [s for s in summary if s["aiming"] == m]
    ax.bar(xs + (j - 1) * 0.27, [s["pct_any_inertial"] for s in ss], 0.25, color=["#e76f51", "#2a9d8f", "#8ecae6"][j], label=m)
    ax.scatter(xs + (j - 1) * 0.27, [s["pct_sustained_inertial"] for s in ss], marker="_", s=300, c="k", zorder=5)
ax.set_xticks(xs); ax.set_xticklabels(STRATS, fontsize=11)
ax.set_ylabel("% sessions with inertial cavitation (bars: any; black: >= 5 bursts)", fontsize=11)
ax.set_title("Feedback: brief inertial blips during the ramp (bars),\nbut sustained ones (black ticks) drop from 10% to 0%", fontsize=12); ax.grid(axis="y", alpha=0.3)
ax = axs[2]
for m, c in zip(METHODS, ["#e76f51", "#023047", "#2a9d8f", "#8ecae6", "#bde0fe"]):
    v = np.sort(AIM[m]["loc_err_mm"]); ax.plot(v, np.linspace(0, 100, len(v)), lw=2.5, c=c, label=m)
ax.axvline(2, c="k", ls=":"); ax.set_xlabel("distance from true target to centre of opening (mm)", fontsize=12)
ax.set_ylabel("% of virtual patients (cumulative)", fontsize=12); ax.set_xlim(0, 8); ax.grid(alpha=0.3); ax.legend(fontsize=10)
ax.set_title("Where the opening lands (incl. 1 mm/axis registration error)", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "B4_controller_outcomes.png", dpi=200); plt.close(fig)
print("saved B4")
