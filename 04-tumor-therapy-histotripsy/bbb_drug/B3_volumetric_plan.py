"""
B3 (bbb_drug): volumetric BBB-opening plan over a 30 mm tumour + 5/10/15 mm infiltrative rim, < 20 min?

Steps
 1. Opening kernel = the single-spot field from B1 (time reversal, 0.5 mm grid), rotated into the helmet
    frame (z' = helmet axis), thresholded at MI 0.46 for a given focal operating pressure.
 2. Spot lattice (lateral spacing sx, axial sz) over the treatment sphere; coverage = union of kernels
    (FFT convolution). Pick the sparsest lattice giving >= 95 % coverage.
 3. Multi-focus check: the helmet's element drive at BBB pressures is only ~8 kPa (it is built for
    0.6 MPa histotripsy), so it can make N foci at once. For N = 1, 4, 8, 16 foci (>= 10 mm apart) we
    compute with the B1 model the focus-to-focus spread, the worst off-target brain lobe and scalp.
 4. Time = n_spots x on-time per spot / (array duty x N foci in parallel).
    On-time per spot: Mainprize 2019 (ExAblate 220 kHz, Sci Rep 9:321): 50 s per target at 0.74 % duty
    -> 0.37 s of sound per target. Swept 0.1-1.2 s. Array duty (time the array is transmitting, rest is
    listening for cavitation + switching): 50 % (assumption).
 5. Microbubbles: continuous Definity infusion (label: 1.3 mL activated in 50 mL saline at ~4 mL/min)
    = ~18.6 uL/kg for a 70 kg patient, under the 20 uL/kg session cap used by Mainprize 2019.
Saves results/B3_plan.csv, results/B3_multifocus.csv, figures/B3_plan_time.png, figures/B3_opening_map_volume.png
"""
from pathlib import Path
import csv, sys, time
import numpy as np
from scipy import ndimage, signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
sys.path.insert(0, str(HERE))
P_OPEN, P_DANGER = 0.46 * 0.5 ** 0.5, 0.8 * 0.5 ** 0.5
REFL = 1.55
T_BASE = 0.40
d = np.load(RES / "B1_fields.npz")
axis = d["axis"]; g = d["fine_g"]; fine = d["fine_tr"]
# helmet frame basis
e3 = axis; e1 = np.cross(axis, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(e3, e1)
h = 0.5
gk = np.arange(-12, 12.01, h); KX, KY, KZ = np.meshgrid(gk, gk, gk, indexing="ij")
P = KX[..., None] * e1 + KY[..., None] * e2 + KZ[..., None] * e3      # helmet-frame -> voxel-frame offsets
idx = (P - g[0]) / h
kern_rel = ndimage.map_coordinates(fine, idx.reshape(-1, 3).T, order=1).reshape(KX.shape)
c = len(gk) // 2
def width(prof, lvl):
    m = prof >= lvl; return m.sum() * h
print(f"single spot -6 dB: lateral {width(kern_rel[:, c, c], 0.5):.1f} x {width(kern_rel[c, :, c], 0.5):.1f} mm, "
      f"axial {width(kern_rel[c, c, :], 0.5):.1f} mm")

OPS = {"middle of window (MI 0.61)": np.sqrt(P_OPEN * P_DANGER), "near top (MI 0.72)": 0.9 * P_DANGER}


def coverage(kmask, R, sx, sz, hex_=True):
    n = int(np.ceil((R + 6) / h)); ga = np.arange(-n, n + 1) * h
    X, Y, Z = np.meshgrid(ga, ga, ga, indexing="ij")
    tgt = X ** 2 + Y ** 2 + Z ** 2 <= R ** 2
    lat = np.zeros_like(tgt)
    zs = np.arange(-R - sz, R + sz + 1e-9, sz)
    ns = 0
    for iz, z0 in enumerate(zs):
        off = (sx / 2 if (hex_ and iz % 2) else 0.0)
        xs = np.arange(-R - sx, R + sx + 1e-9, sx) + off
        for x0 in xs:
            for y0 in xs:
                if x0 ** 2 + y0 ** 2 + z0 ** 2 <= (R + 1.0) ** 2:       # only spots inside (plus 1 mm)
                    i = np.round((np.array([x0, y0, z0]) + n * h) / h).astype(int)
                    if np.all(i >= 0) and np.all(i < len(ga)):
                        lat[tuple(i)] = True; ns += 1
    cov = signal.fftconvolve(lat.astype(np.float32), kmask.astype(np.float32), mode="same") > 0.5
    return (cov & tgt).sum() / tgt.sum(), ns, ((cov & ~tgt).sum() * h ** 3 / 1000)


rows = []
import os
if os.environ.get("SKIP_COVER") and (RES / "B3_plan.csv").exists():
    for r in csv.DictReader(open(RES / "B3_plan.csv")):
        rows.append({k: (v if k == "operating" else (v == "True" if k == "under_20min" else float(v))) for k, v in r.items()})
    for r in rows:
        for k in ("rim_mm", "n_spots", "foci_in_parallel"): r[k] = int(r[k])
for op_name, p_op in ([] if rows else OPS.items()):
    km = kern_rel * p_op >= P_OPEN
    vspot = km.sum() * h ** 3
    lw = width(kern_rel[:, c, c] * p_op, P_OPEN); la = width(kern_rel[c, c, :] * p_op, P_OPEN)
    for rim in (5, 10, 15):
        R = 15 + rim
        best = None
        for sx in np.arange(1.0, lw * 1.6 + 0.01, 0.25):
            for sz in np.arange(2.0, la * 1.6 + 0.01, 0.5):
                if best is not None and (4 / 3 * np.pi * R ** 3) / (sx * sx * sz) > best[1] * 1.15:
                    continue
                cv, ns, spill = coverage(km, R, sx, sz)
                if cv >= 0.95 and (best is None or ns < best[1]):
                    best = (sx, ns, sz, cv, spill)
        sx, ns, sz, cv, spill = best
        for on_time in (0.1, 0.2, 0.37, 0.6, 1.2):
            for nf in (1, 4, 8, 16):
                tmin = ns * on_time / (0.5 * nf) / 60
                rows.append(dict(operating=op_name, focal_MPa=round(p_op, 3), rim_mm=rim, treat_diam_mm=2 * R,
                                 treat_vol_mL=round(4 / 3 * np.pi * R ** 3 / 1000, 1), spot_open_uL=round(vspot, 1),
                                 spot_open_lat_mm=lw, spot_open_ax_mm=la, spacing_lat_mm=sx, spacing_ax_mm=sz,
                                 n_spots=ns, coverage_pct=round(100 * cv, 1), opened_outside_target_mL=round(spill, 1),
                                 on_time_per_spot_s=on_time, foci_in_parallel=nf, array_duty=0.5,
                                 time_min=round(tmin, 1), under_20min=tmin < 20))
        print(f"{op_name:<28} rim {rim:>2} mm ({rows[-1]['treat_vol_mL']} mL): spot {vspot:.1f} uL ({lw:.1f} x {la:.1f} mm), "
              f"spacing {sx:.2f} x {sz:.1f} mm, {ns} spots, coverage {100*cv:.1f}%")
with open(RES / "B3_plan.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---------------- multi-focus check with the B1 field model ----------------
import importlib.util
spec = importlib.util.spec_from_file_location("B1", HERE / "B1_helmet_bbb_field.py")
B1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(B1)
tc = d["tc"]; psi, amp = d["psi"], d["amp"]; T_model = float(d["T_model"]); G = float(d["G_water"])
nE = len(psi); w_true = amp * np.exp(1j * psi)
geo = lambda tgt: np.exp(1j * B1.K * np.linalg.norm(B1.el - tgt, axis=1))
rng = np.random.default_rng(3)
cand = [np.array([i, j, k]) * 10.0 for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
cand = sorted(cand, key=lambda v: np.linalg.norm(v))
offsets_all = [o[0] * e1 + o[1] * e2 + o[2] * e3 for o in cand]           # 10 mm lattice in helmet frame
gb = np.arange(-30, 30.01, 1.0); BX, BY, BZ = np.meshgrid(gb, gb, gb, indexing="ij")
box = tc + np.c_[BX.ravel(), BY.ravel(), BZ.ravel()]
soft = d["soft_idx"].astype(float)
mf_rows = []
for nf in (1, 4, 8, 16):
    foci = [tc + o for o in offsets_all[:nf]]
    best = None
    for trial in range(6):                                            # random relative phases; keep the best
        ph = rng.uniform(0, 2 * np.pi, nf) if trial else np.zeros(nf)
        wsend = sum(np.exp(1j * ph[k]) * geo(f) * np.exp(-1j * psi) for k, f in enumerate(foci))
        # field(): geometric phase toward its `target` argument is multiplied in; pass target=tc and divide it out
        w_el = wsend / geo(tc)
        pf = np.abs(B1.field(np.array(foci), tc, w_true * w_el / T_model)) / G
        # equalise the foci: re-weight each focus pattern by 1/|p_k| (10 iterations, cheap)
        amp_k = np.ones(nf)
        for it in range(10):
            amp_k = amp_k / np.maximum(pf / pf.mean(), 1e-3) ** 0.8
            wsend = sum(amp_k[k] * np.exp(1j * ph[k]) * geo(f) * np.exp(-1j * psi) for k, f in enumerate(foci))
            w_el = wsend / geo(tc)
            pf = np.abs(B1.field(np.array(foci), tc, w_true * w_el / T_model)) / G
        if best is None or pf.min() / pf.max() > best[1].min() / best[1].max():
            best = (w_el, pf, ph)
    w_el, pf, ph = best
    t0 = time.time()
    pb = np.abs(B1.field(box, tc, w_true * w_el / T_model)) / G
    dist = np.min([np.linalg.norm(box - f, axis=1) for f in foci], axis=0)
    ps = np.abs(B1.field(soft, tc, w_el)) / G
    scale = 1.0 / pf.min()                                          # set weakest focus = 1 (x p_op)
    mf_rows.append(dict(n_foci=nf, focus_min_rel=1.0, focus_max_rel=round(pf.max() * scale, 3),
                        focus_spread_pct=round(100 * (pf.max() / pf.min() - 1), 1),
                        offtarget_peak_rel=round(pb[dist > 5].max() * scale, 3),
                        offtarget_peak_dist_mm=round(float(dist[dist > 5][pb[dist > 5].argmax()]), 1),
                        scalp_over_focus_T04=round(REFL * ps.max() * scale / T_BASE, 3),
                        element_peak_kPa_at_MI061=round(np.abs(w_el).max() * scale * np.sqrt(P_OPEN * P_DANGER) / (T_BASE * G) * 1000, 1),
                        window_ratio=round(min(P_DANGER / (pf.max() * scale), P_DANGER / (pb[dist > 5].max() * scale),
                                               P_DANGER * T_BASE / (REFL * ps.max() * scale)) / P_OPEN, 3)))
    print(f"N={nf:>2} foci: spread {mf_rows[-1]['focus_spread_pct']}%, off-target peak {mf_rows[-1]['offtarget_peak_rel']} x focus, "
          f"scalp/focus {mf_rows[-1]['scalp_over_focus_T04']}, element {mf_rows[-1]['element_peak_kPa_at_MI061']} kPa, "
          f"window x{mf_rows[-1]['window_ratio']} ({time.time()-t0:.0f}s)")
with open(RES / "B3_multifocus.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(mf_rows[0])); w.writeheader(); w.writerows(mf_rows)

# ---------------- figures ----------------
fig, axs = plt.subplots(1, 2, figsize=(15, 6))
ax = axs[0]
op0 = list(OPS)[0]
cols = {1: "#e76f51", 4: "#e9c46a", 8: "#2a9d8f", 16: "#264653"}
for nf in (1, 4, 8, 16):
    rr = [r for r in rows if r["operating"] == op0 and r["foci_in_parallel"] == nf and r["on_time_per_spot_s"] == 0.37]
    ax.plot([r["treat_vol_mL"] for r in rr], [r["time_min"] for r in rr], "o-", lw=2.5, c=cols[nf], label=f"{nf} focus/foci at once")
ax.axhline(20, c="k", ls="--"); ax.text(35, 21.5, "20-minute goal", fontsize=11)
ax.set_yscale("log"); ax.set_xlabel("volume to open: 30 mm tumour + 5 / 10 / 15 mm rim (mL)", fontsize=12)
ax.set_ylabel("sonication time (min)", fontsize=12); ax.grid(alpha=0.3, which="both")
ax.set_title("0.37 s of sound per spot, 50 % duty, skull heating NOT yet applied (see B6):\none focus is far too slow; parallel foci are needed", fontsize=12)
# clinical references
ax.scatter([2.4], [5 * (50 + 60) / 60], marker="s", s=90, c="k", zorder=5)
ax.annotate("Mainprize 2019\n(5 targets, ~2.4 mL)", (2.4, 9.2), xytext=(4, 3), fontsize=9, arrowprops=dict(arrowstyle="->"))
ax.scatter([11.9], [4.5], marker="^", s=110, c="k", zorder=5)
ax.annotate("SonoCloud-9 implant\n(11.9 mL median, 4.5 min)", (11.9, 4.5), xytext=(12, 1.2), fontsize=9, arrowprops=dict(arrowstyle="->"))
ax.legend(fontsize=10, loc="upper left"); ax.set_xscale("log")
ax = axs[1]
rr = [r for r in rows if r["operating"] == op0 and r["rim_mm"] == 10]
for nf in (1, 4, 8, 16):
    q = [r for r in rr if r["foci_in_parallel"] == nf]
    ax.plot([r["on_time_per_spot_s"] for r in q], [r["time_min"] for r in q], "o-", lw=2.5, c=cols[nf], label=f"{nf} at once")
ax.axhline(20, c="k", ls="--"); ax.axvline(0.37, c="0.5", ls=":"); ax.text(0.38, 1.1, "ExAblate\n(Mainprize)", fontsize=9)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sound on-time needed per spot (s)", fontsize=12)
ax.set_ylabel("sonication time (min)", fontsize=12); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=10)
r0 = rr[0]
ax.set_title(f"Tumour + 10 mm rim ({r0['treat_vol_mL']} mL, {r0['n_spots']} spots of {r0['spot_open_uL']} uL)", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "B3_plan_time.png", dpi=200); plt.close(fig)

# opening map of the whole plan (10 mm rim), central slice, union of kernels
p_op = OPS[op0]; km = kern_rel * p_op >= P_OPEN
r10 = [r for r in rows if r["operating"] == op0 and r["rim_mm"] == 10][0]
R = 25; n = int(np.ceil((R + 6) / h)); ga = np.arange(-n, n + 1) * h
X, Y, Z = np.meshgrid(ga, ga, ga, indexing="ij")
lat = np.zeros(X.shape, np.float32)
sx, sz = r10["spacing_lat_mm"], r10["spacing_ax_mm"]
for iz, z0 in enumerate(np.arange(-R - sz, R + sz + 1e-9, sz)):
    off = sx / 2 if iz % 2 else 0
    for x0 in np.arange(-R - sx, R + sx + 1e-9, sx) + off:
        for y0 in np.arange(-R - sx, R + sx + 1e-9, sx) + off:
            if x0 ** 2 + y0 ** 2 + z0 ** 2 <= (R + 1) ** 2:
                i = np.round((np.array([x0, y0, z0]) + n * h) / h).astype(int)
                if np.all(i >= 0) and np.all(i < len(ga)): lat[tuple(i)] = 1
cov = signal.fftconvolve(lat, km.astype(np.float32), mode="same") > 0.5
fig, axs = plt.subplots(1, 2, figsize=(13, 6))
for ax, sl, ttl in ((axs[0], np.s_[:, n, :], "side view (helmet axis up)"), (axs[1], np.s_[:, :, n], "view down the helmet axis")):
    ax.imshow(cov[sl].T, origin="lower", extent=[ga[0], ga[-1], ga[0], ga[-1]], cmap=matplotlib.colors.ListedColormap(["#f4f4f4", "#2a9d8f"]))
    for rr_, ls, lbl in ((15, "-", "tumour"), (25, "--", "+10 mm rim")):
        ax.add_patch(plt.Circle((0, 0), rr_, fill=False, ec="k", ls=ls, lw=1.6, label=lbl))
    ax.set_title(ttl, fontsize=12); ax.set_xlabel("mm"); ax.set_ylabel("mm")
axs[0].legend(loc="upper right")
fig.suptitle(f"Planned BBB opening (teal): {r10['n_spots']} spots, spacing {sx} x {sz} mm, {r10['coverage_pct']}% of the 50 mm sphere covered", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "B3_opening_map_volume.png", dpi=200); plt.close(fig)
print("saved B3")
