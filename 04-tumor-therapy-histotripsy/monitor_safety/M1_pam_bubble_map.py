"""
Monitor M1 (rewrite of A05): can the helmet HEAR where the bubble cloud is, through ernie's skull,
and catch a stray bubble somewhere it should not be?

2D k-Wave (C++ binary, 1 thread) on a coronal ernie slice through the tumour, at 0.5 mm.
Each source run = one bubble-cloud "pop" (several point emitters with random jitter, broadband
0.6 MHz-centred pulse). The helmet arc (R = 120 mm, +-75 deg, EEG gaps) is split into 10 mm
receive elements at 10.5 mm pitch (the real element size), each one averaging the arc cells it covers.

Passive acoustic mapping (time-exposure acoustics, TEA; Gyongy & Coussios 2010; Jones et al. 2013/2015):
    E(x) = sum_t ( sum_i  s_i(t + tau_i(x)) )^2
with three delay models tau_i(x):
  * naive      : head = water, straight rays at 1500 m/s
  * corrected  : eikonal (fast-marching) travel times through the true ernie speed map
  * corrected_err : eikonal through a WRONG skull model (bone speed -8 %, skull mask shifted 1 mm)
                    = what you get from an imperfect MRI/CT-derived skull model (assumption)
Signals are linear in the sources, so target + stray + noise mixtures are made after the runs.
"""
import argparse, time, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
import skfmm

import ablate_common as A
from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder import kspaceFirstOrder

ap = argparse.ArgumentParser()
ap.add_argument("m2m", nargs="?", default="/home/user/work/sonic-eeg-code/m2m_ernie")
ap.add_argument("--dx", type=float, default=0.6)
ap.add_argument("--plane", default="coronal")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--records-only", nargs="*", default=None)
args = ap.parse_args()
OUT = A.HERE / "m1_cache"; OUT.mkdir(exist_ok=True)
BACKEND = "cpp"
rng = np.random.default_rng(7)

lab, aff = A.load_ernie(args.m2m)
tc = A.tumor_center(lab); bc, hc = A.head_geometry(lab)
labT = A.add_tumor(lab, tc)
axis = A.nrm(tc - hc)
e1, e2 = A.plane_basis(axis, args.plane)
N = int(round(2 * (A.SHELL_R_MM + 8) / args.dx)); N += N % 2
g, off = A.cut_plane(labT, tc, -e1, e2, N, args.dx)        # row 0 = helmet side
C = np.array([N // 2, N // 2])
ARC, in_head = A.arc_mask(g, args.dx, hole_every_mm=0)   # no 35 mm EEG gaps in the slice: in 3D the 14 sleeves are sparse
print(f"grid {N}x{N} at {args.dx} mm, arc cells {ARC.sum()}, arc cells inside head {in_head}", flush=True)
BONE = A.day6().BONE
order = A.sensor_order_2d(BACKEND)
arc_rc = A.mask_coords_in_order(ARC, order)                 # row, col of each recorded trace
arc_mm = (arc_rc - C) * args.dx
# ---- group arc cells into 10 mm elements at 10.5 mm pitch along the arc
s_arc = A.SHELL_R_MM * np.arctan2(arc_mm[:, 1], -arc_mm[:, 0])
el_id = np.round(s_arc / A.EL_PITCH_MM).astype(int)
keep = np.abs(s_arc - el_id * A.EL_PITCH_MM) <= A.EL_D_MM / 2
ids = np.unique(el_id[keep])
groups = [np.nonzero(keep & (el_id == i))[0] for i in ids]
groups = [gr for gr in groups if len(gr) >= 0.6 * A.EL_D_MM / args.dx]   # drop elements cut by EEG gaps
el_mm = np.array([arc_mm[gr].mean(0) for gr in groups])
print(f"{len(groups)} receive elements in this slice", flush=True)

DX = args.dx * 1e-3
kg = kWaveGrid([N, N], [DX, DX])
dt = 0.4 * DX / 2800.0
T_END = 115e-6
Nt = int(np.ceil(T_END / dt)); kg.setTime(Nt, dt)
t = np.arange(Nt) * dt
F_EMIT = 0.6e6
def pulse(t0):
    return np.exp(-((t - t0) / 0.45e-6) ** 2) * np.cos(2 * np.pi * F_EMIT * (t - t0))

MED = A.kw_medium(g)


def record(points_mm, name, delays=None):
    """k-Wave run with point emitters at points_mm (row, col mm rel. focus). Cached. Returns element traces."""
    f = OUT / f"{name}.npy"
    if f.exists():
        return np.load(f)
    rcs = C + np.round(np.asarray(points_mm) / args.dx).astype(int)
    m = np.zeros((N, N), bool)
    m[rcs[:, 0], rcs[:, 1]] = True
    src = kSource(); src.p_mask = m
    # k-Wave orders source signals like the mask (same ordering convention as sensors)
    src_rc = A.mask_coords_in_order(m, order)
    if delays is None:
        delays = np.zeros(len(rcs))
    dmap = {tuple(r): d for r, d in zip(rcs, delays)}
    src.p = np.array([pulse(4e-6 + dmap[tuple(r)]) for r in src_rc]).astype(np.float32)
    t0 = time.time()
    rec = np.asarray(kspaceFirstOrder(kg, MED, src, kSensor(mask=ARC, record=["p"]), pml_size=20,
                                      quiet=True, backend=BACKEND, num_threads=args.threads)["p"])
    rec = rec if rec.shape[0] == ARC.sum() else rec.T
    el = np.array([rec[gr].mean(0) for gr in groups]).astype(np.float32)
    np.save(f, el)
    print(f"  k-Wave {name}: {time.time()-t0:.0f} s", flush=True)
    return el


def cloud(centre_mm, n=6, r_mm=1.5):
    """A histotripsy bubble cloud: n emitters within r_mm of centre, collapse times jittered +-0.3 us."""
    pts = [np.asarray(centre_mm, float)]
    while len(pts) < n:
        p = rng.uniform(-r_mm, r_mm, 2)
        if np.hypot(*p) <= r_mm:
            pts.append(np.asarray(centre_mm) + p)
    pts = np.round(np.array(pts) / args.dx) * args.dx
    pts = np.unique(pts, axis=0)
    return pts, rng.uniform(-0.3e-6, 0.3e-6, len(pts))


# ----------------------------------------------------- source positions
col = g[:C[0], C[1]][::-1]                       # from focus toward the helmet along the axis
bone_rows = np.nonzero(np.isin(col, BONE))[0]
skull_in, skull_out = bone_rows[0] * args.dx, bone_rows[-1] * args.dx
scalp_rows = np.nonzero(col == 5)[0]
scalp_mm = np.median(scalp_rows) * args.dx if len(scalp_rows) else skull_out + 3
print(f"skull along axis: {skull_in:.1f}-{skull_out:.1f} mm from focus; scalp ~{scalp_mm:.1f} mm", flush=True)


def skull_point(angle_deg, where="mid"):
    """Point in the skull (or scalp) along a ray from the focus at angle (0 = toward helmet)."""
    a = np.deg2rad(angle_deg); d = np.array([-np.cos(a), np.sin(a)])
    rr = np.arange(0, 110, args.dx)
    pts = C + np.round(np.outer(rr, d) / args.dx).astype(int)
    lb = g[pts[:, 0], pts[:, 1]]
    if where == "scalp":
        k = np.nonzero(lb == 5)[0]
    else:
        k = np.nonzero(np.isin(lb, BONE))[0]
    k = k[len(k) // 2]
    return rr[k] * d


R_T = A.TUMOR_D_MM / 2
TARGETS = {"T_centre": (0, 0), "T_up10_left5": (-10, -5), "T_down8": (8, 0), "T_edge12": (-6, 10.4)}
STRAYS = {"S_skull_axis": tuple(skull_point(0)), "S_skull_25deg": tuple(skull_point(25)),
          "S_scalp_axis": tuple(skull_point(0, "scalp")),
          "S_brain_prefocal25": (-25, 0), "S_brain_margin22": (-12, -18.5)}
if args.quick:
    TARGETS = {"T_centre": (0, 0)}; STRAYS = {"S_skull_axis": STRAYS["S_skull_axis"]}

traces = {}
truth = {}
ALL = {**TARGETS, **STRAYS}
if args.records_only is not None:
    ALL = {k: ALL[k] for k in args.records_only}
for nm, p in ALL.items():
    rng = np.random.default_rng(sum(map(ord, nm)))
    pts, dl = cloud(p, n=6 if nm.startswith("T") else 2, r_mm=1.5 if nm.startswith("T") else 0.5)
    traces[nm] = record(pts, nm, dl)
    truth[nm] = np.asarray(p, float)
    lb = g[tuple(C + np.round(np.asarray(p) / args.dx).astype(int))]
    print(f"{nm}: at {np.round(p,1)} mm, label {lb}", flush=True)
if args.records_only is not None:
    raise SystemExit
rng = np.random.default_rng(7)

# ----------------------------------------------------- delay models
c_true = np.zeros(g.shape, np.float32)
props = dict(A.day6().PROPS); props[20] = props[2]
for k_, (ck, rk, ak) in props.items():
    c_true[g == k_] = ck
bone = np.isin(g, BONE)
c_err = c_true.copy()
c_err[bone] *= 0.92                                   # bone speed off by -8 % (assumption: CT/MRI->speed error)
shift = ndimage.shift(bone.astype(float), (1.0 / args.dx, 0), order=0) > 0.5   # skull model 1 mm misregistered
c_err[bone & ~shift] = 1546; c_err[shift & ~bone] = 0.92 * 2800
# crop to a working window for the eikonal to save time
def eikonal_times(cmap):
    T = np.zeros((len(el_mm), N, N), np.float32)
    for i, e in enumerate(el_mm):
        rc = C + e / args.dx
        X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        phi = np.hypot(X - rc[0], Y - rc[1]) - 1.5
        T[i] = skfmm.travel_time(phi, cmap.astype(float), dx=DX)
    return T

t0 = time.time()
HALF = 62.0; STEP = 0.5
axg = np.arange(-HALF, HALF + STEP / 2, STEP)
gi = np.round((axg / args.dx)).astype(int) + C[0]
gj = np.round((axg / args.dx)).astype(int) + C[1]
TAU = {}
for nm_, cm in (("corrected", c_true), ("corrected_err", c_err)):
    f = OUT / f"tau_{nm_}.npy"
    if f.exists():
        TAU[nm_] = np.load(f)
    else:
        Tm = eikonal_times(cm)
        TAU[nm_] = Tm[:, gi][:, :, gj]
        np.save(f, TAU[nm_])
AI, AJ = np.meshgrid(axg, axg, indexing="ij")
TAU["naive"] = (np.hypot(el_mm[:, 0, None, None] - AI[None], el_mm[:, 1, None, None] - AJ[None]) * 1e-3 / 1500.0).astype(np.float32)
print(f"delay maps {time.time()-t0:.0f} s", flush=True)
in_head_map = g[np.ix_(gi, gj)] > 0


def tea_map(sig, tau, dec=2):
    """Time-exposure-acoustics PAM: E(x) = sum_t (sum_i s_i(t + tau_i(x)))^2, frequency-domain shifts."""
    s = sig[:, ::dec]; L = s.shape[1]; dts = dt * dec
    nf = 2 * L
    S = np.fft.rfft(s, nf, axis=1)
    f = np.fft.rfftfreq(nf, dts)
    band = (f > 0.25e6) & (f < 1.2e6)
    S = S[:, band]; f = f[band]
    # sum_i S_i(f) exp(+j 2 pi f tau_i(x)) ; energy by Parseval
    tt = tau.reshape(len(tau), -1)
    E = np.zeros(tt.shape[1])
    for k0 in range(0, tt.shape[1], 2048):
        ph = np.exp(2j * np.pi * f[None, None, :] * tt[:, k0:k0 + 2048, None])   # el x pix x f
        B = np.einsum("if,ipf->pf", S, ph)
        E[k0:k0 + 2048] = (np.abs(B) ** 2).sum(1)
    return E.reshape(tau.shape[1:])


def peak(E):
    Em = np.where(in_head_map, E, 0)
    k = np.unravel_index(np.argmax(Em), Em.shape)
    return np.array([axg[k[0]], axg[k[1]]])


# ----------------------------------------------------- 1) localisation of single clouds
noise_ref = np.median([np.abs(traces[k]).max() for k in TARGETS])
rows = []
maps = {}
for nm in list(TARGETS) + list(STRAYS):
    for model in ("naive", "corrected", "corrected_err"):
        E = tea_map(traces[nm], TAU[model])
        pk = peak(E)
        err = float(np.hypot(*(pk - truth[nm])))
        rows.append(dict(source=nm, kind="target" if nm.startswith("T") else "stray",
                         true_row_mm=truth[nm][0], true_col_mm=truth[nm][1], model=model,
                         found_row_mm=pk[0], found_col_mm=pk[1], error_mm=round(err, 2)))
        maps[(nm, model)] = E
    print(nm, [r["error_mm"] for r in rows[-3:]], flush=True)
A.write_csv(A.HERE / "M1_localisation.csv", rows)

# ----------------------------------------------------- 2) stray-bubble detection (ROC)
# Each "pulse" record = target cloud (random target position) + noise [+ stray at level L dB re target].
# Detector: max PAM energy outside tumour+margin (inside head), divided by the peak energy at the target, in dB.
# Noise: white, band-limited by the TEA band, per-element SNR set relative to the target's peak trace (assumption).
outside = np.hypot(AI, AJ) > R_T + A.MARGIN_MM
def det_stat(E):
    Em = np.where(in_head_map, E, 0)
    return 10 * np.log10(Em[outside].max() / Em[~outside].max())

SNR_DB = 10.0           # per-element, single pulse, re the target's loudest element trace (assumption)
N_AVG = 5               # PAM map = energy summed over 5 consecutive pulses (25 ms at 200 Hz)
LEVELS = [-20, -15, -12, -9, -6, -3, 0]
N_TRIAL = 48 if not args.quick else 4
tnames = list(TARGETS); snames = list(STRAYS)
roc_rows = []
stat = {}
CSTEP = 1.0
ci = np.arange(0, len(axg), int(round(CSTEP / STEP)))
in_c = in_head_map[np.ix_(ci, ci)]; out_c = outside[np.ix_(ci, ci)]
dec = 3; Ls = traces[tnames[0]][:, ::dec].shape[1]; fr = np.fft.rfftfreq(Ls, dt * dec)
band = (fr > 0.25e6) & (fr < 1.2e6); fr = fr[band]
def spec(x):
    return np.fft.rfft(x[:, ::dec], axis=1)[:, band].astype(np.complex64)
SPEC = {k: spec(v) for k, v in traces.items()}
nem = {k: (6 if k.startswith("T") else 2) for k in traces}
for m in ("naive", "corrected", "corrected_err"):
    t0 = time.time()
    tt = TAU[m][:, ci][:, :, ci].reshape(len(el_mm), -1)
    STEER = np.exp(2j * np.pi * fr[None, None, :] * tt[:, :, None]).astype(np.complex64)   # el x pix x f
    def bf(S):
        return np.einsum("if,ipf->pf", S, STEER, optimize=True)
    def stat_of(Bt_list):
        E = sum((np.abs(B) ** 2).sum(1) for B in Bt_list).reshape(len(ci), len(ci))
        Em = np.where(in_c, E, 0)
        return 10 * np.log10(Em[out_c].max() / Em[~out_c].max())
    r2 = np.random.default_rng(11)
    stat[m] = {"none": []}; [stat[m].__setitem__(L, []) for L in LEVELS]
    BT = {k: bf(SPEC[k]) for k in traces}
    nsh = SPEC[tnames[0]].shape
    for trial in range(N_TRIAL):
        tn = tnames[trial % len(tnames)]; sn = snames[(trial // len(tnames) + trial) % len(snames)]
        amp = np.abs(traces[tn]).max(); ns = amp * 10 ** (-SNR_DB / 20)
        # white noise of std ns in the time domain -> complex gaussian per rfft bin with var Ls*ns^2
        Bn = [bf((r2.normal(0, 1, nsh) + 1j * r2.normal(0, 1, nsh)).astype(np.complex64) * ns * np.sqrt(Ls / 2))
              for _ in range(N_AVG)]
        jt = r2.normal(1, 0.15, N_AVG); js = r2.normal(1, 0.15, N_AVG)
        for L in ["none"] + LEVELS:
            a_s = 0 if L == "none" else 10 ** (L / 20) * nem[tn] / nem[sn]
            stat[m][L].append(stat_of([jt[k] * BT[tn] + a_s * js[k] * BT[sn] + Bn[k] for k in range(N_AVG)]))
    del STEER
    print(f"  ROC {m}: {time.time()-t0:.0f} s", flush=True)
# L = stray's total emitted amplitude vs. the target cloud's (6 vs 2 emitters rescaled), in dB.
json.dump({m: {str(k): v for k, v in d.items()} for m, d in stat.items()}, open(A.HERE / "M1_detection_stats.json", "w"))


def roc(neg, pos):
    th = np.sort(np.r_[neg, pos])[::-1]
    tpr = [(np.asarray(pos) >= x).mean() for x in th]; fpr = [(np.asarray(neg) >= x).mean() for x in th]
    return np.r_[0, fpr, 1], np.r_[0, tpr, 1]


for m in stat:
    neg = np.asarray(stat[m]["none"])
    thr = np.quantile(neg, 0.99) + 0.5            # threshold: above 99th percentile of stray-free maps (+0.5 dB)
    for L in LEVELS:
        pos = np.asarray(stat[m][L])
        fp, tp = roc(neg, pos)
        auc = np.trapezoid(tp, fp)
        roc_rows.append(dict(model=m, stray_level_dB=L, AUC=round(auc, 3), threshold_dB=round(thr, 2),
                             sensitivity_at_thr=round((pos >= thr).mean(), 3),
                             false_alarm_at_thr=round((neg >= thr).mean(), 3)))
A.write_csv(A.HERE / "M1_stray_detection_roc.csv", roc_rows)
for r in roc_rows:
    print(r)

# ----------------------------------------------------- figures
FIG = A.HERE / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 13})
show = ["T_centre", "T_up10_left5", "S_skull_axis", "S_brain_prefocal25"]
fig, axs = plt.subplots(2, len(show), figsize=(4.4 * len(show), 9))
bone_c = np.isin(g[np.ix_(gi, gj)], BONE).astype(float)
tum_c = (g[np.ix_(gi, gj)] == 20).astype(float)
for j, nm in enumerate(show):
    for i, m in enumerate(("naive", "corrected")):
        a = axs[i, j]; E = maps[(nm, m)]; E = E / E.max()
        a.imshow(10 * np.log10(E + 1e-6), cmap="magma", vmin=-12, vmax=0, extent=[axg[0], axg[-1], axg[-1], axg[0]])
        a.contour(axg, axg, bone_c, [0.5], colors="cyan", linewidths=0.6)
        a.contour(axg, axg, tum_c, [0.5], colors="w", linewidths=0.8, linestyles="--")
        tr = truth[nm]; pk = peak(maps[(nm, m)])
        a.plot(tr[1], tr[0], "+", color="lime", ms=16, mew=2.5)
        a.plot(pk[1], pk[0], "x", color="deepskyblue", ms=12, mew=2.5)
        err = next(r["error_mm"] for r in rows if r["source"] == nm and r["model"] == m)
        a.set_title(f"{nm}\n{'naive (water)' if m == 'naive' else 'skull-corrected'}: error {err:.1f} mm", fontsize=11)
        a.set_xlabel("mm (sideways)"); a.set_ylabel("mm (helmet at top)")
fig.suptitle("Passive bubble maps through ernie's skull (green + = true bubbles, blue x = map peak; cyan = skull)", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "M1_bubble_maps.png", dpi=200); plt.close(fig)

# localisation bar chart
import collections
fig, ax = plt.subplots(figsize=(13, 5.5))
srcs = list(TARGETS) + list(STRAYS)
w = 0.27
cols = {"naive": "#c9563c", "corrected_err": "#e0a03a", "corrected": "#2f7bbf"}
lbl = {"naive": "naive (assume water)", "corrected_err": "skull-corrected, imperfect skull model", "corrected": "skull-corrected, exact model"}
for k, m in enumerate(("naive", "corrected_err", "corrected")):
    v = [next(r["error_mm"] for r in rows if r["source"] == s and r["model"] == m) for s in srcs]
    ax.bar(np.arange(len(srcs)) + (k - 1) * w, v, w, color=cols[m], label=lbl[m])
ax.axhline(A.MARGIN_MM, color="k", ls=":", lw=1); ax.text(len(srcs) - 0.5, A.MARGIN_MM + 0.3, "5 mm safety margin", ha="right")
ax.set_xticks(range(len(srcs))); ax.set_xticklabels(srcs, rotation=35, ha="right")
ax.set_ylabel("bubble localisation error (mm)")
mn = {m: np.mean([r["error_mm"] for r in rows if r["model"] == m and r["kind"] == "target"]) for m in cols}
ax.set_title(f"Skull correction makes the bubble map accurate: mean target error naive {mn['naive']:.1f} mm "
             f"-> corrected {mn['corrected']:.1f} mm (imperfect model {mn['corrected_err']:.1f} mm)", fontsize=12)
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "M1_localisation_error.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
for m, ls in (("naive", "--"), ("corrected", "-")):
    neg = stat[m]["none"]
    for L, c in zip([-15, -9, -6, -3], ["#bbbbbb", "#e0a03a", "#c9563c", "#7a1f12"]):
        fp, tp = roc(neg, stat[m][L]); axs[0].plot(fp, tp, ls, color=c, label=f"{m}, stray {L} dB")
axs[0].plot([0, 1], [0, 1], "k:", lw=0.8); axs[0].set_xlabel("false-alarm rate"); axs[0].set_ylabel("stray-bubble detection rate")
axs[0].set_title("ROC: detect a stray bubble during treatment"); axs[0].legend(fontsize=9, loc="lower right")
for m in cols:
    axs[1].plot(LEVELS, [r["sensitivity_at_thr"] for r in roc_rows if r["model"] == m], "o-", color=cols[m], label=lbl[m])
axs[1].set_xlabel("stray bubble loudness vs. target cloud (dB)"); axs[1].set_ylabel("detected (at 1 % false alarm)")
axs[1].set_title("Detection vs. stray loudness (10-pulse maps)"); axs[1].legend(fontsize=10); axs[1].set_ylim(-0.03, 1.03)
fig.tight_layout(); fig.savefig(FIG / "M1_stray_roc.png", dpi=200); plt.close(fig)
print("done")
