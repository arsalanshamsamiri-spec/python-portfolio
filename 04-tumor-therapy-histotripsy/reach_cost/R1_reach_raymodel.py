"""
R1 (reach_cost): where in ernie's brain can the v3.1 helmet make a histotripsy lesion?

Fast 3D ray model, one straight ray per element (element centre -> target), on ernie's 1 mm labels.
Per element i:
    a_i = (k a^2 / 2 r_i) * D(theta_i) * T_skull,i * exp(-soft-tissue attenuation)
      k a^2 / 2r      far-field on-axis gain of a flat disc (a = 5 mm), so sum over 594 elements = water gain G
      D(theta)        disc directivity 2 J1(ka sin th)/(ka sin th) (only matters when the focus is steered)
      T_skull         fluid-layer model: pressure transmission scalp->bone and bone->brain at the local incidence
                      angle (Snell; 0 beyond the critical angle, i.e. shear-mode conversion ignored = conservative),
                      times bone attenuation exp(-alpha * path length in bone). Multiple reflections inside the bone
                      are averaged out (2-cycle pulse = broadband), so no layer resonance.
    rays that cross air inside the head (sinuses, label 0) are blocked.
Focal pressure p_focus = eta * sum_i a_i * p_el  (phases assumed corrected; eta = residual coherence).
Element pressure needed: p_el = 1.2 * P_thr / (eta * sum a_i).

Scenarios
  A  "re-seat": the arm puts the geometric focus on the target and may tilt the helmet; we try a set of axis
     directions and keep the best one whose elements all stay >= 8 mm from the scalp and above the neck.
  B  "one seating": helmet axis straight up, home focus at the brain centre, XYZ stage +-20 mm, then electronic
     steering for the rest (directivity loss included). Collision checked at the stage position used.

Parameter sets (pressure, literature in notes.md):
  central:     alpha_bone 6.65 dB/cm at 0.5 MHz (Pinton 2012, 13.3 dB/cm/MHz, linear), eta 0.85
  optimistic:  alpha 4.0 dB/cm,  eta 1.0, and past the critical angle the bone still passes 50% of its
               normal-incidence interface transmission by shear-mode conversion (assumption, cf. White et al. 2006)
  pessimistic: alpha 12 dB/cm (Gerhardson 2017 measured 11.7-20.4 dB/cm insertion at 500 kHz), eta 0.7

Run:  OMP_NUM_THREADS=1 python R1_reach_raymodel.py [--step 10]
"""
import argparse, sys, time, csv, json
from pathlib import Path
import numpy as np
from scipy import ndimage, special

CODE = Path("/home/user/work/sonic-eeg-code")
sys.path.insert(0, str(CODE / "ablate"))
import ablate_common as A

ap = argparse.ArgumentParser()
ap.add_argument("--step", type=float, default=10.0)
ap.add_argument("--nel", type=int, default=0, help="thin the array to this many elements (0 = all 594)")
ap.add_argument("--tag", default="")
ap.add_argument("--max", type=int, default=0)
args = ap.parse_args()
OUT = Path(__file__).resolve().parent
TAG = args.tag or (f"n{args.nel}" if args.nel else "n594")

F0 = A.F0; K = 2 * np.pi * F0 / 1500.0; a_el = A.EL_D_MM / 2 * 1e-3; ka = 2 * np.pi * F0 / 1500 * a_el
DS = 0.5                                  # mm ray step
PARAMS = {"central": (6.65, 0.85), "optimistic": (4.0, 1.0), "pessimistic": (12.0, 0.7)}
Z = {"scalp": 1610 * 1090, "bone": 2800 * 1850, "brain": 1546 * 1046}
C = {"scalp": 1610.0, "bone": 2800.0, "brain": 1546.0}
SOFT_DB_CM = {5: 0.5, 10: 0.5, 1: 0.3, 2: 0.3, 3: 0.01, 9: 0.1, 6: 0.05, 20: 0.3}   # dB/cm at 0.5 MHz (Duck 1990, ~1 dB/cm/MHz soft, 0.6 brain)
BONE = (4, 7, 8)


def t_iface(z1, c1, z2, c2, cos1):
    """Pressure transmission coefficient, fluid-fluid, oblique. cos1 array."""
    s1 = np.sqrt(np.clip(1 - cos1 ** 2, 0, 1)); s2 = s1 * c2 / c1
    ok = s2 < 1
    cos2 = np.sqrt(np.clip(1 - s2 ** 2, 0, 1))
    T = np.where(ok, 2 * z2 * cos1 / (z2 * cos1 + z1 * cos2 + 1e-30), 0.0)
    return T, cos2


lab, aff = A.load_ernie(str(CODE / "m2m_ernie"))
lab = lab.astype(np.int16)
shape = np.array(lab.shape)
bc, hc = A.head_geometry(lab)
head = lab > 0
# fill internal air (sinuses) for the head-surface definition only
head_f = ndimage.binary_fill_holes(head)
dist_out = ndimage.distance_transform_edt(~head_f).astype(np.float32)        # mm to the scalp (outside)
# outer-skull surface normals from a smoothed "inside the outer skull" mask
inner = np.isin(lab, (1, 2, 3, 9) + BONE)
inner = ndimage.binary_fill_holes(inner)
sm = ndimage.gaussian_filter(inner.astype(np.float32), 2.0)
gx, gy, gz = [np.asarray(g, np.float32) for g in np.gradient(sm)]
del sm
# neck level: smallest head cross-section below the brain
area = head_f.sum((0, 1))
zb = np.nonzero(np.isin(lab, (1, 2)))[2].min()
z_neck = int(np.argmin(np.where((np.arange(len(area)) < zb) & (area > 0), area, 1e9)))
print(f"brain centre {bc.round(1)}, head centre {hc.round(1)}, neck level z={z_neck} vox, lowest brain z={zb}")

# element layout (focus at origin, axis +z)
lay = np.loadtxt(A.HERE / "cad_element_layout.csv", delimiter=",", skiprows=1)
P0 = lay[:, 1:4]
if args.nel and args.nel < len(P0):
    rng = np.random.default_rng(0)
    P0 = P0[np.sort(rng.choice(len(P0), args.nel, replace=False))]
NEL = len(P0)
G_water = (K * a_el ** 2 / 2 / (A.SHELL_R_MM * 1e-3)) * NEL
print(f"{NEL} elements, far-field water gain at geometric focus G = {G_water:.1f}")

NS = int(A.SHELL_R_MM / DS) + 40
svec = np.arange(NS) * DS                 # distance from the TARGET outward along the ray


def ray_amp(E, t, nrm_el):
    """E: (n,3) element centres (voxel/mm), t: target, nrm_el: (n,3) element normals.
    Returns water amplitude per element, and skull factor per element for each param set, plus diagnostics."""
    d = E - t; r = np.linalg.norm(d, axis=1); u = d / r[:, None]                  # unit target -> element
    cos_el = np.clip(-(u * nrm_el).sum(1), -1, 1)                                 # angle at the element face
    sth = np.sqrt(np.clip(1 - cos_el ** 2, 0, 1)); x = ka * sth
    D = np.where(x < 1e-6, 1.0, 2 * special.j1(x) / np.maximum(x, 1e-9))
    aw = K * a_el ** 2 / 2 / (r * 1e-3) * np.abs(D) * (cos_el > 0)
    # sample labels along the ray, from the target outwards, up to the element
    pts = t[None, None, :] + u[:, None, :] * svec[None, :, None]                  # n x NS x 3
    ij = np.rint(pts).astype(np.int32)
    inside = np.all((ij >= 0) & (ij < shape), axis=2) & (svec[None, :] < r[:, None])
    ijc = np.clip(ij, 0, shape - 1)
    L = np.where(inside, lab[ijc[..., 0], ijc[..., 1], ijc[..., 2]], -1)          # -1 = outside volume / past element
    # air inside the head (label 0 between target and the last head voxel) blocks the ray
    is_head = L > 0
    last_head = NS - 1 - np.argmax(is_head[:, ::-1], axis=1)
    idx = np.arange(NS)[None, :]
    air_inside = ((L == 0) & (idx < last_head[:, None])).any(1)
    isb = np.isin(L, BONE)
    bone_mm = isb.sum(1) * DS
    # number of separate bone crossings
    nseg = (np.diff(isb.astype(np.int8), axis=1) == 1).sum(1) + isb[:, 0]
    # outermost bone voxel along the ray = where it enters the skull from outside
    has_b = isb.any(1)
    ob = NS - 1 - np.argmax(isb[:, ::-1], axis=1)
    pe = np.clip(ijc[np.arange(len(E)), ob], 0, shape - 1)
    n = np.c_[gx[pe[:, 0], pe[:, 1], pe[:, 2]], gy[pe[:, 0], pe[:, 1], pe[:, 2]], gz[pe[:, 0], pe[:, 1], pe[:, 2]]]
    n = -n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)                         # outward normal
    cos_i = np.clip(np.abs((n * u).sum(1)), 0, 1)
    T1, cos_b = t_iface(Z["scalp"], C["scalp"], Z["bone"], C["bone"], cos_i)
    T2, _ = t_iface(Z["bone"], C["bone"], Z["brain"], C["brain"], cos_b)
    Tint = np.where(has_b, (T1 * T2) ** np.maximum(nseg, 1), 1.0)
    soft_db = np.zeros(len(E))
    for lbl, db in SOFT_DB_CM.items():
        soft_db += (L == lbl).sum(1) * DS / 10 * db
    soft = 10 ** (-soft_db / 20)
    T1n, cbn = t_iface(Z["scalp"], C["scalp"], Z["bone"], C["bone"], np.ones(1))
    T2n, _ = t_iface(Z["bone"], C["bone"], Z["brain"], C["brain"], cbn)
    Tint_shear = np.where(has_b & (Tint < 0.5 * T1n * T2n), 0.5 * T1n * T2n, Tint)
    out = {}
    for name, (adb, eta) in PARAMS.items():
        Ti = Tint_shear if name == "optimistic" else Tint
        Tb = Ti * 10 ** (-(adb * bone_mm / 10) / 20) * soft * (~air_inside)
        out[name] = Tb
    diag = dict(bone_mm=bone_mm, inc_deg=np.degrees(np.arccos(cos_i)), has_b=has_b, blocked=air_inside,
                Tint=Tint)
    return aw, out, diag


def collides(E):
    """True if any element is within 8 mm of the scalp or below the neck level."""
    ij = np.rint(E).astype(int)
    ins = np.all((ij >= 0) & (ij < shape), axis=1)
    ijc = np.clip(ij, 0, shape - 1)
    dd = np.where(ins, dist_out[ijc[:, 0], ijc[:, 1], ijc[:, 2]], 99.0)
    return bool((dd < A.MIN_WATER_GAP_MM).any() or (E[:, 2] < z_neck).any())


# candidate helmet axes for scenario A
cand = A.fib_dirs(200)
cand = cand[cand[:, 2] >= -0.35]
ROT = [A.rot_z_to(a) for a in cand]

# targets
brain = np.isin(lab, (1, 2))
st = args.step
g0 = [np.arange(np.floor(bc[i] % st), shape[i], st) for i in range(3)]
G = np.stack(np.meshgrid(*g0, indexing="ij"), -1).reshape(-1, 3)
Gi = G.astype(int)
targets = G[brain[Gi[:, 0], Gi[:, 1], Gi[:, 2]]]
if args.max:
    targets = targets[np.random.default_rng(1).choice(len(targets), args.max, replace=False)]
print(f"{len(targets)} brain targets at {st:.0f} mm spacing")


def eval_A(t):
    """Best feasible axis (focus on the target)."""
    out_ = outward = A.nrm(t - hc)
    feas = []
    for a, Rm in zip(cand, ROT):
        E = t + P0 @ Rm.T
        if not collides(E):
            feas.append((a, Rm, E))
    if not feas:
        return None
    feas.sort(key=lambda x: -(x[0] @ outward))
    # the 8 most outward-pointing feasible axes plus 6 spread over the rest
    pick = feas[:8] + (feas[8::max(1, (len(feas) - 8) // 6)][:6] if len(feas) > 8 else [])
    best = None
    for a, Rm, E in pick:
        nrm_el = A.nrm(np.zeros(3)) if False else -(E - t) / np.linalg.norm(E - t, axis=1)[:, None]
        aw, Tb, diag = ray_amp(E, t, nrm_el)
        s = {k: float((aw * v).sum()) * PARAMS[k][1] for k, v in Tb.items()}
        if best is None or s["central"] > best[0]["central"]:
            best = (s, a, float(aw.sum()), diag, Tb)
    return best


AXB = np.array([0, 0, 1.0]); RB = A.rot_z_to(AXB)
H0 = bc.copy()


def eval_B(t):
    off = t - H0
    h = H0 + np.clip(off, -20, 20)
    E = h + P0 @ RB.T
    if collides(E):
        # try pulling the stage back toward home in steps
        for f in np.linspace(0.75, 0, 4):
            h = H0 + np.clip(off, -20, 20) * f
            E = h + P0 @ RB.T
            if not collides(E):
                break
        else:
            return None
    nrm_el = -(E - h) / np.linalg.norm(E - h, axis=1)[:, None]
    aw, Tb, diag = ray_amp(E, t, nrm_el)
    s = {k: float((aw * v).sum()) * PARAMS[k][1] for k, v in Tb.items()}
    return s, float(np.linalg.norm(t - h)), float(aw.sum()), diag


rows = []
t0 = time.time()
for i, t in enumerate(targets):
    vx = t.astype(float)
    rA = eval_A(vx); rB = eval_B(vx)
    depth = float(dist_out[tuple(np.rint(vx).astype(int))]) if False else None
    row = dict(i=i, vx=vx[0], vy=vx[1], vz=vx[2],
               x_mm=round(float(vx[0] - bc[0]), 1), y_mm=round(float(vx[1] - bc[1]), 1), z_mm=round(float(vx[2] - bc[2]), 1),
               label=int(lab[tuple(vx.astype(int))]))
    if rA is not None:
        s, a, wsum, diag, Tb = rA
        row.update(A_feasible=1, A_axis=" ".join(f"{q:.2f}" for q in a), A_water_gain=round(wsum, 1),
                   A_T_central=round(s["central"] / wsum, 4),
                   A_bone_mm_median=round(float(np.median(diag["bone_mm"][diag["has_b"]])) if diag["has_b"].any() else 0, 1),
                   A_inc_median_deg=round(float(np.median(diag["inc_deg"][diag["has_b"]])) if diag["has_b"].any() else 0, 1),
                   A_frac_el_beyond_crit=round(float((diag["Tint"] == 0).mean()), 3),
                   A_frac_blocked=round(float(diag["blocked"].mean()), 3))
        for k in PARAMS:
            row[f"A_pel26_{k}"] = round(1.2 * A.P_INTRINSIC_MPA / s[k], 3)
            row[f"A_pelND_{k}"] = round(1.2 * A.P_NANODROP_MPA / s[k], 3)
    else:
        row.update(A_feasible=0)
    if rB is not None:
        s, steer, wsum, diag = rB
        row.update(B_feasible=1, B_steer_mm=round(steer, 1), B_water_gain=round(wsum, 1))
        for k in PARAMS:
            row[f"B_pel26_{k}"] = round(1.2 * A.P_INTRINSIC_MPA / s[k], 3)
            row[f"B_pelND_{k}"] = round(1.2 * A.P_NANODROP_MPA / s[k], 3)
    else:
        row.update(B_feasible=0)
    rows.append(row)
    if i % 100 == 0:
        print(f"  {i}/{len(targets)}  {time.time()-t0:.0f} s  {row.get('A_pel26_central')} {row.get('B_pel26_central')}", flush=True)

A.write_csv(OUT / f"reach_targets_{TAG}.csv", rows)
json.dump(dict(bc=bc.tolist(), hc=hc.tolist(), z_neck=z_neck, nel=NEL, G_water=G_water, step=st),
          open(OUT / f"reach_meta_{TAG}.json", "w"))
print(f"done {len(rows)} targets in {(time.time()-t0)/60:.1f} min -> reach_targets_{TAG}.csv")
