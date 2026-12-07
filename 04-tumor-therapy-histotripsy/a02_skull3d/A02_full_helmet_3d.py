"""
SONIC-EEG Ablate A02: the full helmet's focus through ernie's real skull, in 3D.

Question: how much of the helmet's pressure survives the skull when the sound comes
from the whole crown (not one 48 mm patch), and does the focus stay on the target?

Why a box and not the whole helmet: the real helmet is 240 mm across, which is far too big
for a laptop in 3D. So we simulate a box around the target and put the "helmet" on the box
walls: every water voxel on the walls that lies inside the helmet's 75-degree cone (as seen
from the target) is a source. Sound from those walls reaches the target from the same
directions as the real helmet, so the skull loss (transmission T) is the same idea. The
helmet's own focal gain G comes from the CAD element layout (Rayleigh integral), so

        element pressure needed = threshold / (T x G)

Four k-Wave runs per target:
  1. TR recording: a CW point source at the target, recorded on the source walls (skull in).
  2. water     : naive geometric delays, no head  (reference, defines T = 1)
  3. time_reversal: phase-conjugated recording, through the skull
  4. naive     : straight-line delays at 1500 m/s, through the skull
Each beam is a CW tone (3-cycle ramp); the peak pressure is recorded only over the last
few cycles, so p_max = steady-state amplitude.

v2 (overnight batch, agent a02_skull3d) changes from the never-run v1:
 - target choice (--target centre|edge|deep), helmet axis fixed by the tumour centre
 - source walls subsampled every 2nd voxel in-plane (keeps the HDF5 input < 200 MB; the
   missing points' spatial frequency is above the water wavenumber, so they don't radiate)
 - dt chosen so one 500 kHz period is an integer number of steps; record_start_index for
   steady-state p_max and the TR phase window
 - water run before TR/naive and skull absorbed-power export for the thermal model
 - metrics: -6 dB size along/across the helmet axis, local vs global focus, hotspots.

Run:   python A02_full_helmet_3d.py ../m2m_ernie --target centre --dx 0.75 --box 140 --threads 2
"""
import time, copy, argparse, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

import ablate_common as A

ap = argparse.ArgumentParser()
ap.add_argument("m2m", nargs="?", default="m2m_ernie")
ap.add_argument("--dx", type=float, default=0.75, help="voxel size, mm")
ap.add_argument("--box", type=float, default=140.0, help="box edge, mm")
ap.add_argument("--shift", type=float, default=0.0, help="move box centre outward along the helmet axis, mm")
ap.add_argument("--target", default="centre", choices=["centre", "edge", "deep"])
ap.add_argument("--edge-mm", type=float, default=15.0)
ap.add_argument("--deep-mm", type=float, default=20.0)
ap.add_argument("--sub", type=int, default=2, help="in-plane source subsampling on the walls")
ap.add_argument("--cfl", type=float, default=0.4)
ap.add_argument("--rec-cycles", type=int, default=4, help="cycles over which p_max is taken")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--no-tumor", action="store_true", help="leave the tumour out (plain brain)")
ap.add_argument("--outdir", default="/home/user/work/runs/a02_skull3d")
ap.add_argument("--only-geometry", action="store_true")
args = ap.parse_args()

from kwave.kgrid import kWaveGrid
from kwave.ksource import kSource
from kwave.ksensor import kSensor
from kwave.kspaceFirstOrder3D import kspaceFirstOrder3DC
from kwave.options.simulation_options import SimulationOptions
from kwave.options.simulation_execution_options import SimulationExecutionOptions

OUT = os.path.abspath(args.outdir); os.makedirs(OUT, exist_ok=True)
KWTMP = os.path.join(OUT, "kw_tmp"); os.makedirs(KWTMP, exist_ok=True)
DX = args.dx * 1e-3
N = int(round(args.box / args.dx)); N += N % 2
PML = 10
SRC_LAYER = 2
OVERDRIVE = 1.2

lab, aff = A.load_ernie(args.m2m)
tc = A.tumor_center(lab)
bc, hc = A.head_geometry(lab)
axis = A.nrm(tc - hc)                                     # helmet axis: outward through the tumour centre
e1 = A.nrm(np.array([0, 1.0, 0]) - axis[1] * axis)        # 'anterior' direction perpendicular to the axis
e2 = np.cross(axis, e1)
if args.target == "centre":
    tv = tc.copy()
elif args.target == "edge":
    tv = tc + args.edge_mm * e1                           # tumour edge, 15 mm off-centre (anterior)
else:
    tv = tc - args.deep_mm * axis                          # 20 mm deeper along the axis (positioner range)
labT = lab if args.no_tumor else A.add_tumor(lab, tc)
name = f"A02_{args.target}_dx{args.dx:.2f}_box{int(args.box)}" + ("_notumor" if args.no_tumor else "")
lbl_t = int(ndimage.map_coordinates(labT, tv[:, None], order=0)[0])
print(f"{name}: target voxel {tv.round(1)} (label {lbl_t}), helmet axis {axis.round(3)}, grid {N}^3 + PML", flush=True)

# ---- labels in the box (ernie voxel axes); target on grid index tidx ----
tidx = np.round(N / 2 - args.shift * axis / args.dx).astype(int)
idx = np.arange(N)
offs = [(idx - tidx[i]) * args.dx for i in range(3)]     # mm from target along each axis
G = np.stack(np.meshgrid(*offs, indexing="ij"))
g = ndimage.map_coordinates(labT, (tv[:, None, None, None] + G).reshape(3, -1), order=0,
                            mode="constant", cval=0).reshape(N, N, N).astype(np.uint8)
tgt = tuple(int(i) for i in tidx)

# ---- source = water voxels on the box walls inside the helmet cone, subsampled in-plane ----
shell = np.zeros((N, N, N), bool)
s = SRC_LAYER; sb = args.sub
I, J, K = np.ogrid[:N, :N, :N]
for ax_, lay in ((0, s), (0, N - s - 1), (1, s), (1, N - s - 1), (2, s), (2, N - s - 1)):
    sl = [slice(None)] * 3; sl[ax_] = lay
    sub = np.ones((N, N), bool)
    o = [a for a in (0, 1, 2) if a != ax_]
    sub &= (np.arange(N)[:, None] % sb == 0) & (np.arange(N)[None, :] % sb == 0)
    shell[tuple(sl)] |= sub
inner = np.zeros_like(shell); inner[s:N - s, s:N - s, s:N - s] = True
shell &= inner
dn = G / np.maximum(np.linalg.norm(G, axis=0), 1e-9)
cone = np.tensordot(axis, dn, axes=1) >= np.cos(np.deg2rad(A.SHELL_HALF_ANGLE))
del dn
SRC = shell & cone & (g == 0)
blocked = (shell & cone & (g != 0)).sum()
frac_blocked = blocked / max(1, (shell & cone).sum())
print(f"  source points {SRC.sum()}; {100*frac_blocked:.1f}% of the cone's wall is inside the head"
      + ("  -> make --box bigger" if frac_blocked > 0.05 else ""), flush=True)
if args.only_geometry:
    raise SystemExit

# ---- time axis: integer steps per period ----
ppc = int(np.ceil(1.0 / (A.F0 * args.cfl * DX / 2800.0)))
dt = 1.0 / (A.F0 * ppc)
el = A.mask_coords_in_order(SRC, "F")
dist = np.linalg.norm((el - np.array(tgt)) * DX, axis=1)
diag = np.sqrt(3) * N * DX
Nt_beam = int(np.ceil(((dist.max() + 40e-3) / 1500.0 + (3 + args.rec_cycles + 2) / A.F0) / dt))
Nt_tr = int(np.ceil((dist.max() / 1450.0 + 3 / A.F0 + 10 / A.F0) / dt))
TRWIN = 6 * ppc
print(f"  dt {dt*1e9:.1f} ns ({ppc} steps/period), CFL(2800) {2800*dt/DX:.2f}, ppw(water) {3.0/args.dx:.1f}, "
      f"Nt beam {Nt_beam}, Nt TR {Nt_tr}", flush=True)


def run(medium, mask, rows, record, sensor_mask, Nt, start):
    kgrid = kWaveGrid([N, N, N], [DX, DX, DX]); kgrid.setTime(Nt, dt)
    src = kSource(); src.p_mask = mask; src.p = rows.astype(np.float32)
    sens = kSensor(mask=sensor_mask, record=[record]); sens.record_start_index = start
    tag = f"{name}_{record}_{int(time.time()*1000)}"
    fin, fout = f"{tag}_in.h5", f"{tag}_out.h5"
    so = SimulationOptions(pml_size=PML, pml_inside=False, save_to_disk=True, data_cast="single",
                           data_path=KWTMP, input_filename=fin, output_filename=fout)
    eo = SimulationExecutionOptions(is_gpu_simulation=args.gpu, show_sim_log=False, num_threads=args.threads)
    try:
        out = np.asarray(kspaceFirstOrder3DC(kgrid, src, sens, copy.deepcopy(medium), so, eo)[record])  # k-Wave pads the medium in place
    finally:
        for f_ in (fin, fout):
            try:
                os.remove(os.path.join(KWTMP, f_))
            except OSError:
                pass
    if record == "p_max":
        return out.ravel().reshape((N, N, N), order="F")
    return out if out.shape[0] == sensor_mask.sum() else out.T


med = A.kw_medium(g); medW = A.kw_medium(g, water=True)
ALL = np.ones_like(g, bool)
timing = {}

# 1. TR recording (CW point source at the target, skull in)
CACHE = os.path.join(OUT, f"cache_{name}")
os.makedirs(CACHE, exist_ok=True)
t0 = time.time()
tt = np.arange(Nt_tr) * dt
T1 = np.zeros_like(g, bool); T1[tgt] = True
fc = os.path.join(CACHE, "tr_phases.npy")
if os.path.exists(fc):
    tr = np.load(fc)
else:
    rec = run(med, T1, (np.clip(tt / (3 / A.F0), 0, 1) * np.sin(2 * np.pi * A.F0 * tt))[None, :], "p", SRC,
              Nt_tr, Nt_tr - TRWIN + 1)
    tw = tt[-rec.shape[1]:]
    tr = -np.angle((rec * np.exp(-1j * 2 * np.pi * A.F0 * tw)[None, :]).sum(1))
    del rec
    np.save(fc, tr)
timing["tr_record_s"] = time.time() - t0
print(f"  TR recording {timing['tr_record_s']:.0f} s", flush=True)

naive = 2 * np.pi * A.F0 * (dist - dist.max()) / 1500.0
tb = np.arange(Nt_beam) * dt
ramp = np.clip(tb / (3 / A.F0), 0, 1)
start = Nt_beam - args.rec_cycles * ppc + 1

# helmet focal gain from the CAD layout (water, Rayleigh): focal pressure per unit element-face pressure
eeg = A.eeg_directions(args.m2m, tc, aff)
pos = A.helmet_layout(axis, eeg)[0]
Gs = abs(A.rayleigh_field(pos, A.EL_D_MM, np.zeros(3), np.zeros((1, 3)))[0])

bone = np.isin(g, A.day6().BONE); scalp = np.isin(g, [5, 9, 10]); brain = np.isin(g, [1, 2, 3, 20])

P = {}
order = ("water", "time_reversal", "naive")
for key in order:
    t0 = time.time()
    ph = tr if key == "time_reversal" else naive
    fc = os.path.join(CACHE, f"{key}_pmax.npy")
    if os.path.exists(fc):
        P[key] = np.load(fc)
    else:
        P[key] = run(medW if key == "water" else med, SRC,
                     ramp[None, :] * np.sin(2 * np.pi * A.F0 * tb[None, :] + ph[:, None]), "p_max", ALL, Nt_beam, start)
        np.save(fc, P[key].astype(np.float32))
    timing[key + "_s"] = time.time() - t0
    print(f"  {key} {timing[key+'_s']:.0f} s", flush=True)
    if key == "time_reversal":
        # skull absorbed power density per unit element-face pressure^2 for the thermal agent
        props = dict(A.day6().PROPS); props[20] = props[2]
        c = np.zeros(g.shape, np.float32); rho = np.zeros(g.shape, np.float32); al = np.zeros(g.shape, np.float32)
        for k_, (ck, rk, ak) in props.items():
            m = g == k_; c[m], rho[m], al[m] = ck, rk, ak
        alpha_np = al * (A.F0 / 1e6) ** 1.5 * 100 / 8.686             # Np/m at 500 kHz
        ref = P["water"][tgt]
        p_per_pel = (P["time_reversal"] / ref * Gs).astype(np.float32)   # Pa per Pa of element-face pressure
        Q = (alpha_np * p_per_pel ** 2 / (rho * c)).astype(np.float32)  # W/m^3 per Pa^2 (CW, time-averaged)
        Q[g == 0] = 0
        fn = os.path.join(OUT, f"skull_power_{args.target}.npz")
        tmp = fn + ".tmp.npz"
        np.savez_compressed(tmp, label=g, Q_W_per_m3_per_Pa2=Q, p_amp_per_Pa_element=p_per_pel.astype(np.float16),
                            dx_mm=args.dx, target_index=np.array(tgt), target_ernie_voxel=tv,
                            box_origin_ernie_voxel=tv - tidx * args.dx, helmet_axis=axis,
                            shell_gain_G=Gs, transmission_T=float(P["time_reversal"][tgt] / ref),
                            element_MPa_for_1p2x26=OVERDRIVE * A.P_INTRINSIC_MPA / (P["time_reversal"][tgt] / ref * Gs),
                            info=np.array("TR beam, CW steady state, k-Wave linear 3D. label: ernie SimNIBS labels "
                                          "(20=tumour) on the box grid (axes = ernie voxel axes, 1 mm ernie voxel -> "
                                          "dx_mm box voxels; ernie_vox = box_origin_ernie_voxel + index*dx_mm). "
                                          "Q = alpha p^2/(rho c) per unit element-face pressure^2 (multiply by "
                                          "p_el[Pa]^2 x duty cycle). alpha at 500 kHz from Day6 PROPS (dB/MHz^1.5/cm)."))
        os.replace(tmp, fn)
        print("  wrote", fn, flush=True)
        del Q, p_per_pel, alpha_np, c, rho, al

ref = P["water"][tgt]
# helper: extents of a blob along the helmet axis and two perpendicular directions
def extents(blob):
    pts = (np.array(np.nonzero(blob)).T - np.array(tgt)) * args.dx
    return [float(np.ptp(pts @ v) + args.dx) for v in (axis, e1, e2)], float(blob.sum() * args.dx ** 3)

rows = []
fields = {}
for key in order:
    p = P[key] / ref
    fields[key] = p
    inside = brain if key != "water" else ALL
    # local focus: peak within 15 mm of the target
    R = np.linalg.norm(G, axis=0)
    loc = inside & (R <= 15.0)
    pk = np.unravel_index(np.argmax(np.where(loc, p, 0)), p.shape)
    miss = np.linalg.norm((np.array(pk) - np.array(tgt)) * args.dx)
    pg = np.unravel_index(np.argmax(np.where(inside, p, 0)), p.shape)
    miss_global = np.linalg.norm((np.array(pg) - np.array(tgt)) * args.dx)
    lab_, _ = ndimage.label(p >= 0.5 * p[pk]); blob = lab_ == lab_[pk]
    (s_ax, s_l1, s_l2), vol = extents(blob)
    away = ~ndimage.binary_dilation(blob, iterations=int(round(3 / args.dx)))
    pf = p[pk]
    T = p[tgt]
    TG = T * Gs
    rows.append(dict(run=name, target=args.target, method=key, transmission_T=round(float(T), 4),
                     T_at_peak=round(float(pf), 4),
                     focus_miss_mm=round(float(miss), 2), global_peak_miss_mm=round(float(miss_global), 2),
                     size_x_mm=round(s_l1, 1), size_y_mm=round(s_l2, 1), size_z_mm=round(s_ax, 1),
                     size_axial_mm=round(s_ax, 1), size_lateral1_mm=round(s_l1, 1), size_lateral2_mm=round(s_l2, 1),
                     fwhm_volume_mm3=round(vol, 1),
                     worst_sidelobe_in_brain=round(float(p[brain & away].max() / pf), 3) if (brain & away).any() else "",
                     scalp_max_rel=round(float(p[scalp].max() / pf), 3) if scalp.any() else "",
                     skull_max_rel=round(float(p[bone].max() / pf), 3) if bone.any() else "",
                     scalp_max_over_water_focus=round(float(p[scalp].max()), 3) if scalp.any() else "",
                     skull_max_over_water_focus=round(float(p[bone].max()), 3) if bone.any() else "",
                     shell_gain_G=round(float(Gs), 1), effective_gain_TG=round(float(TG), 1), n_elements=len(pos),
                     element_MPa_for_26=round(A.P_INTRINSIC_MPA / max(TG, 1e-6), 3) if key != "water" else "",
                     element_MPa_for_nanodroplet=round(A.P_NANODROP_MPA / max(TG, 1e-6), 3) if key != "water" else "",
                     element_MPa_for_1p2x26=round(OVERDRIVE * A.P_INTRINSIC_MPA / max(TG, 1e-6), 3) if key != "water" else "",
                     element_MPa_for_1p2x10p8=round(OVERDRIVE * A.P_NANODROP_MPA / max(TG, 1e-6), 3) if key != "water" else "",
                     source_wall_blocked_pct=round(100 * frac_blocked, 1), n_source_points=int(SRC.sum()),
                     dx_mm=args.dx, ppw_water=round(3.0 / args.dx, 2), box_mm=args.box, target_label=lbl_t,
                     target_x=round(float(tv[0]), 1), target_y=round(float(tv[1]), 1), target_z=round(float(tv[2]), 1),
                     sim_minutes=round(timing.get(key + "_s", 0) / 60, 1)))
    print({k: rows[-1][k] for k in ("method", "transmission_T", "focus_miss_mm", "worst_sidelobe_in_brain",
                                    "skull_max_rel", "element_MPa_for_1p2x26")}, flush=True)

A.write_csv(os.path.join(OUT, f"{name}.csv"), rows)
# compact fields for figures: three orthogonal slices through the target + label
np.savez_compressed(os.path.join(OUT, f"{name}_slices.npz"), target=np.array(tgt), axis=axis, dx=args.dx,
                    **{f"{k}_{n}": v[sl].astype(np.float32)
                       for k, v in list(fields.items()) + [("label", g)]
                       for n, sl in (("x", np.s_[tgt[0], :, :]), ("y", np.s_[:, tgt[1], :]), ("z", np.s_[:, :, tgt[2]]))})
json.dump(timing, open(os.path.join(OUT, f"{name}_timing.json"), "w"))
print("done", name, flush=True)
