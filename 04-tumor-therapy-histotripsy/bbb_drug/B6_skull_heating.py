"""
B6 (bbb_drug): does skull heating limit how fast the helmet can open a big volume?

Throughput of the plan = S = (foci in parallel N) x (array duty D) "spot-seconds of sound per second".
Skull heat is set by the same S: more foci or more duty = more acoustic power through the skull.
For N = 1, 4, 8, 16 (equalised multi-focus patterns, as B3) at the B2 operating point (MI 0.61 in situ, T = 0.40):
  * incident pressure on the outer skull (B1 model, water path), intensity I = p^2 / (2 rho c)
  * smoothed over 5 mm (thermal diffusion length in ~90 s is ~7 mm, so 1-mm hot spots do not survive)
  * lumped steady rise dT = 2 alpha I_avg tau / (rho c)_bone, alpha = 8 dB/cm/MHz^1.5 (Day 6 value, includes
    scattering so it OVER-estimates heating), tau = 90 s (A08 estimate), (rho c)_bone = 1850 x 1300.
  -> max duty D for dT <= 2 C and <= 4 C, and the shortest time for the B3 plans.
Saves results/B6_skull_heating.csv, figures/B6_skull_heating.png
"""
from pathlib import Path
import csv, importlib.util
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
P_OPEN, P_DANGER = 0.46 * 0.5 ** 0.5, 0.8 * 0.5 ** 0.5
P_OP = np.sqrt(P_OPEN * P_DANGER); T = 0.40
ALPHA = 8.0 * 0.5 ** 1.5 * 100 / 8.686; TAU = 90.0; RHOC_B = 1850 * 1300.0; Z = 1.5e6
spec = importlib.util.spec_from_file_location("B1", HERE / "B1_helmet_bbb_field.py")
B1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(B1)
d = np.load(RES / "B1_fields.npz")
tc, psi, amp = d["tc"], d["psi"], d["amp"]; G = float(d["G_water"]); T_model = float(d["T_model"])
w_true = amp * np.exp(1j * psi)
axis = d["axis"]; e3 = axis; e1 = np.cross(axis, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(e3, e1)
geo = lambda tgt: np.exp(1j * B1.K * np.linalg.norm(B1.el - tgt, axis=1))
cand = sorted([np.array([i, j, k]) * 10.0 for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], key=np.linalg.norm)
offs = [o[0] * e1 + o[1] * e2 + o[2] * e3 for o in cand]
sk = d["skull_idx"].astype(float); tree = cKDTree(sk); nb = tree.query_ball_point(sk, 5.0)
rng = np.random.default_rng(3)
plan = list(csv.DictReader(open(RES / "B3_plan.csv")))
rows = []
for nf in (1, 4, 8, 16):
    foci = [tc + o for o in offs[:nf]]; best = None
    for trial in range(6):
        ph = rng.uniform(0, 2 * np.pi, nf) if trial else np.zeros(nf)
        a = np.ones(nf)
        for it in range(11):
            w_el = sum(a[k] * np.exp(1j * ph[k]) * geo(f) * np.exp(-1j * psi) for k, f in enumerate(foci)) / geo(tc)
            pf = np.abs(B1.field(np.array(foci), tc, w_true * w_el / T_model)) / G
            a = a / np.maximum(pf / pf.mean(), 1e-3) ** 0.8
        if best is None or pf.min() / pf.max() > best[1].min() / best[1].max():
            best = (w_el, pf)
    w_el, pf = best
    scale = P_OP / (T * G * pf.min())                        # element MPa per unit weight so weakest focus = P_OP
    ps = np.abs(B1.field(sk, tc, w_el)) * scale             # MPa incident on outer skull
    I = (ps * 1e6) ** 2 / (2 * Z)                            # W/m^2 while sounding
    I_s = np.array([I[n].mean() for n in nb])                # 5 mm smoothing
    dT_per_duty = 2 * ALPHA * I_s.max() * TAU / RHOC_B       # C at duty 1 (steady)
    r = dict(n_foci=nf, skull_peak_MPa=round(ps.max(), 3), skull_peak_I_W_cm2=round(I.max() / 1e4, 3),
             skull_hotspot5mm_I_W_cm2=round(I_s.max() / 1e4, 3), dT_at_100pct_duty_C=round(dT_per_duty, 2),
             max_duty_dT2=round(min(1.0, 2 / dT_per_duty), 3), max_duty_dT4=round(min(1.0, 4 / dT_per_duty), 3))
    for lim in (2, 4):
        Dm = min(0.5, lim / dT_per_duty)                     # also cap duty at 50 % (listening time)
        for rim in (5, 10, 15):
            for on in (0.2, 0.37):
                p = [x for x in plan if x["operating"].startswith("middle") and int(float(x["rim_mm"])) == rim
                     and float(x["on_time_per_spot_s"]) == on and int(float(x["foci_in_parallel"])) == nf][0]
                r[f"time_min_rim{rim}_on{on}_dT{lim}"] = round(int(float(p["n_spots"])) * on / (nf * Dm) / 60, 1)
    rows.append(r); print(r)
with open(RES / "B6_skull_heating.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
ax = axs[0]
ax.bar([str(r["n_foci"]) for r in rows], [r["dT_at_100pct_duty_C"] * 0.5 for r in rows], color="#e76f51")
ax.axhline(2, c="k", ls="--"); ax.axhline(4, c="k", ls=":")
ax.set_xlabel("foci at once"); ax.set_ylabel("skull temperature rise at 50 % duty (C)")
ax.set_title("Skull heating grows with foci x duty", fontsize=13); ax.grid(axis="y", alpha=0.3)
ax = axs[1]
for rim, c in ((5, "#2a9d8f"), (10, "#e9c46a"), (15, "#e76f51")):
    ax.plot([r["n_foci"] for r in rows], [r[f"time_min_rim{rim}_on0.37_dT4"] for r in rows], "o-", c=c, lw=2.5,
            label=f"tumour + {rim} mm rim, skull <= +4 C")
    ax.plot([r["n_foci"] for r in rows], [r[f"time_min_rim{rim}_on0.37_dT2"] for r in rows], "o--", c=c, lw=1.5,
            label=f"tumour + {rim} mm rim, skull <= +2 C")
ax.axhline(20, c="k", lw=1.5); ax.set_yscale("log"); ax.set_xscale("log", base=2)
ax.set_xlabel("foci at once"); ax.set_ylabel("sonication time (min), 0.37 s per spot")
ax.set_title("Fastest plan once skull heating caps the duty", fontsize=13); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "B6_skull_heating.png", dpi=200); plt.close(fig)
