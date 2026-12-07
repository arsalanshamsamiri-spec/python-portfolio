"""N1 step 1-2: helmet pose per target, naive vs skull-corrected focus, dose and MI per target.

For every target (MNI -> ernie via SimNIBS MNI2Conform_nonl):
  * choose the helmet pose (axis tilt + XYZ positioner offset) that keeps every element >= 8 mm
    from the scalp and gives the highest skull-corrected focal pressure;
  * trace 594 element rays through ernie, build the skull phase screen;
  * compute the 3D field near the target for water, naive and corrected aiming;
  * dose: element surface pressure needed for the literature in-situ Isppa, MI.
Saves out/targets_raw.csv and out/pose_<i>.npz (for thermal + MC + figures).
"""
import os, sys, time, csv
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
from n1_common import *
from n1_ray import Volume, trace, ray_weights, field, drive_phases, fwhm_1d, props_arrays

RHO_C_BRAIN = 1046 * 1546.0
KW_CAL = 0.74  # corrected-focus calibration vs Day 9 full 3D k-Wave (ray 49.7% vs k-Wave TR 36.5%)

t0 = time.time()
lab, aff = load_ernie()
origin = aff[:3, 3]
vol = Volume(lab, 1.0, origin)
brain_c = vox_to_subj(np.array(np.nonzero(np.isin(lab, [1, 2]))).mean(1), aff)[0]
head = ndimage.binary_fill_holes(lab > 0)
surf = head & ~ndimage.binary_erosion(head)
scalp_pts = vox_to_subj(np.array(np.nonzero(surf)).T, aff)
tree = cKDTree(scalp_pts)
print(f"loaded, brain centre {brain_c.round(1)}, {len(scalp_pts)} scalp surface points", flush=True)

cad = np.loadtxt(CAD_CSV, delimiter=",", skiprows=1)
P0, N0 = cad[:, 1:4], cad[:, 4:7]


def rot_z_to(axis):
    axis = axis / np.linalg.norm(axis); zc = np.array([0, 0, 1.0]); v = np.cross(zc, axis); s = np.linalg.norm(v); c = zc @ axis
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1, -1])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def candidate_axes(T):
    ax = [np.array([0, 0, 1.0])]
    out = T - brain_c
    if np.linalg.norm(out) > 15:
        o = out / np.linalg.norm(out)
        # limit tilt from vertical to 70 deg (patient seated / supine head rest)
        if o[2] < np.cos(np.deg2rad(70)):
            h = o.copy(); h[2] = 0; h /= np.linalg.norm(h)
            o = np.cos(np.deg2rad(70)) * np.array([0, 0, 1.0]) + np.sin(np.deg2rad(70)) * h
        ax.append(o / np.linalg.norm(o))
    for tilt in (20, 40):
        for az in range(0, 360, 60):
            t, a = np.deg2rad(tilt), np.deg2rad(az)
            ax.append(np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)]))
    return ax


OFFS = np.array([[x, y, z] for x in (0, -10, 10, -20, 20) for y in (0, -10, 10, -20, 20) for z in (0, -10, 10, -20, 20)], float)
OFFS = OFFS[np.argsort(np.linalg.norm(OFFS, axis=1), kind="stable")]


def pose_elements(T, axis, off):
    Rm = rot_z_to(axis)
    S = T + Rm @ off               # shell centre (geometric focus); off in shell-local frame
    return S + P0 @ Rm.T, N0 @ Rm.T, S


def clearance_ok(el):
    d, _ = tree.query(el)
    if d.min() < MIN_WATER_GAP_MM:
        return False, d.min()
    vi = np.round(subj_to_vox(el, aff)).astype(int)
    inb = np.all((vi >= 0) & (vi < np.array(lab.shape)), 1)
    inside = np.zeros(len(el), bool)
    inside[inb] = lab[tuple(vi[inb].T)] > 0
    return (not inside.any()), d.min()


def eye_rays(tr_lab_L):
    return tr_lab_L[:, 6] > 0


def evaluate_pose(T, el, nrm):
    tr = trace(vol, el, T)
    tau, A = ray_weights(tr)
    A = A.copy(); A[tr["Ll"][:, 6] > 0] = 0  # never fire through the eyes
    on = A > 0
    phc = drive_phases(el, T, tau)
    pc = np.abs(field(el[on], nrm[on], phc[on], A[on], tau[on], T, T[None]))[0]
    return tr, tau, A, pc


def grid_around(T, axis, lat=10.0, axl=20.0, h=0.75):
    Rm = rot_z_to(axis)
    a = np.arange(-lat, lat + 1e-6, h); z = np.arange(-axl, axl + 1e-6, h)
    X, Y, Z = np.meshgrid(a, a, z, indexing="ij")
    loc = np.stack([X, Y, Z], -1).reshape(-1, 3)
    return T + loc @ Rm.T, (a, z), loc


def focus_stats(p, pts, loc, coords, T):
    a, z = coords
    vi = np.round(subj_to_vox(pts, aff)).astype(int)
    l = lab[tuple(vi.T)]
    inb = np.isin(l, [1, 2, 3, 9])
    pb = np.where(inb, p, 0)
    k = pb.argmax()
    sh = pts[k] - T
    P = p.reshape(len(a), len(a), len(z))
    i, j, m = np.unravel_index(k, P.shape)
    fx = fwhm_1d(P[:, j, m], a); fy = fwhm_1d(P[i, :, m], a); fz = fwhm_1d(P[i, j, :], z)
    return dict(peak=pb[k], shift=np.linalg.norm(sh), shift_axial=loc[k, 2], fw_lat=(fx + fy) / 2, fw_ax=fz)


def main(only=None):
    rows = []
    for ti, (name, mni, cond, dose, src) in enumerate(TARGETS):
        if only is not None and ti not in only:
            continue
        T = mni_to_subject(np.array(mni, float))[0]
        tvox = np.round(subj_to_vox(T, aff)[0]).astype(int)
        tl = int(lab[tuple(tvox)])
        depth = float(tree.query(T)[0])                       # distance to the outer scalp surface
        bone_pts = vox_to_subj(np.array(np.nonzero(np.isin(lab[max(tvox[0]-60,0):tvox[0]+60, max(tvox[1]-60,0):tvox[1]+60, max(tvox[2]-60,0):tvox[2]+60], BONE))).T + np.maximum(tvox - 60, 0), aff)
        depth_skull = float(np.linalg.norm(bone_pts - T, axis=1).min()) if len(bone_pts) else np.nan
        # pose search
        cands = []
        for ax in candidate_axes(T):
            for off in OFFS:
                el, nr, S = pose_elements(T, ax, off)
                ok, dmin = clearance_ok(el)
                if ok:
                    cands.append((np.linalg.norm(off), ax, off)); break
        best = None
        for _, ax, off in cands:
            el, nr, S = pose_elements(T, ax, off)
            tr, tau, A, pc = evaluate_pose(T, el, nr)
            if best is None or pc > best["pc"]:
                best = dict(ax=ax, off=off, el=el, nr=nr, tr=tr, tau=tau, A=A, pc=pc, S=S)
        if best is None:
            print(f"{name}: no feasible pose", flush=True)
            rows.append(dict(i=ti, target=name, verdict="NO POSE")); continue
        el, nr, tau, A, ax = best["el"], best["nr"], best["tau"], best["A"], best["ax"]
        on = A > 0
        pts, coords, loc = grid_around(T, ax)
        ones = np.ones(len(el))
        pw = np.abs(field(el, nr, drive_phases(el, T), ones, 0 * tau, T, pts))
        pn = np.abs(field(el[on], nr[on], drive_phases(el, T)[on], A[on], tau[on], T, pts))
        pcf = np.abs(field(el[on], nr[on], drive_phases(el, T, tau)[on], A[on], tau[on], T, pts))
        ic = np.argmin(np.linalg.norm(loc, axis=1))
        sw, sn, sc = (focus_stats(p, pts, loc, coords, T) for p in (pw, pn, pcf))
        Gw = pw[ic]
        Gn_t, Gc_t = pn[ic], pcf[ic]
        np.savez_compressed(OUT / f"pose_{ti:02d}.npz", T=T, ax=ax, off=best["off"], S=best["S"], el=el, nr=nr, tau=tau, A=A,
                            Ll=best["tr"]["Ll"], ri=best["tr"]["ri"], l1=best["tr"]["l1"], l2=best["tr"]["l2"],
                            cosi=best["tr"]["cosi"], blocked=best["tr"]["blocked"],
                            pw=pw.astype(np.float32), pn=pn.astype(np.float32), pc=pcf.astype(np.float32),
                            a=coords[0], z=coords[1], loc=loc.astype(np.float32))
        D = DOSE[dose]
        p_need = np.sqrt(2 * RHO_C_BRAIN * D["isppa"] * 1e4) / 1e6        # MPa in situ
        Gc_cal = Gc_t * KW_CAL
        rows.append(dict(
            i=ti, target=name, condition=cond, mni_x=mni[0], mni_y=mni[1], mni_z=mni[2], coord_source=src,
            ernie_x=round(T[0], 1), ernie_y=round(T[1], 1), ernie_z=round(T[2], 1), label=tl,
            depth_from_scalp_mm=round(depth, 1), depth_from_skull_mm=round(depth_skull, 1),
            axis_tilt_deg=round(np.degrees(np.arccos(ax[2])), 0), positioner_off_mm=round(float(np.linalg.norm(best["off"])), 0),
            n_active=int(on.sum()), mean_brain_path_mm=round(float(best["tr"]["Ll"][on][:, [1, 2, 3, 9]].sum(1).mean()), 1), mean_bone_path_mm=round(float(best["tr"]["bone_len"][on].mean()), 1),
            mean_transmission=round(float(A[on].mean()), 3),
            gain_water=round(Gw, 1), gain_naive_at_target=round(Gn_t, 1), gain_naive_peak=round(sn["peak"], 1),
            gain_corrected=round(Gc_t, 1), gain_corrected_cal=round(Gc_cal, 1),
            corr_over_naive=round(Gc_t / max(Gn_t, 1e-9), 2),
            shift_naive_mm=round(sn["shift"], 1), shift_corrected_mm=round(sc["shift"], 1),
            fwhm_lat_water_mm=round(sw["fw_lat"], 1), fwhm_ax_water_mm=round(sw["fw_ax"], 1),
            fwhm_lat_corr_mm=round(sc["fw_lat"], 1), fwhm_ax_corr_mm=round(sc["fw_ax"], 1),
            fwhm_lat_naive_mm=round(sn["fw_lat"], 1), fwhm_ax_naive_mm=round(sn["fw_ax"], 1),
            dose_family=dose, dose_ref=D["ref"], isppa_target=D["isppa"], duty=D["duty"],
            p_need_MPa=round(p_need, 3), MI=round(p_need / np.sqrt(F0 / 1e6), 2),
            p0_need_corr_MPa=round(p_need / Gc_cal, 4), p0_need_naive_MPa=round(p_need / max(Gn_t * KW_CAL, 1e-9), 4),
        ))
        r = rows[-1]
        print(f"[{time.time()-t0:5.0f}s] {ti:2d} {name:30s} lab{tl} depth {depth:4.1f} tilt {r['axis_tilt_deg']:3.0f} off {r['positioner_off_mm']:2.0f} "
              f"Gw {Gw:5.1f} naive {Gn_t:5.1f} (peak {sn['peak']:5.1f}, shift {sn['shift']:4.1f}) corr {Gc_t:5.1f} "
              f"x{Gc_t/max(Gn_t,1e-9):4.2f} FWHM {sc['fw_lat']:.1f}x{sc['fw_ax']:.1f} p0 {r['p0_need_corr_MPa']:.3f}", flush=True)
    write_csv(OUT / "targets_raw.csv", rows)


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    only = [int(x) for x in sys.argv[1:]] or None
    main(only)
