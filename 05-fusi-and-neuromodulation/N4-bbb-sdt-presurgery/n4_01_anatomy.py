"""
N4 step 1: where are the three drug-door targets in ernie, and how much pressure gets through the skull?

* MNI target -> ernie via SimNIBS MNI2Conform_nonl deformation field.
* The v3.1 helmet (594 elements from cad_element_layout.csv, 120 mm shell, 75 deg cap) is centred on the
  target (the XYZ positioner + head mount). Its axis direction is chosen per target from 80 candidates
  to maximise the transmitted focal pressure (a simple "placement planner").
* Each element -> target ray is traced through the 1 mm ernie labels:
    - skull thickness, incidence angle at the outer skull (normal from a smoothed bone mask),
    - fluid-fluid plane-wave transmission at both skull surfaces (Snell; longitudinal only, no shear),
    - skull attenuation 4 dB/cm at 0.5 MHz (Pinton et al. 2012 Med Phys: 2.7 dB/cm/MHz absorption +
      10.6 dB/cm scattering at 1 MHz; absorption scaled ~f, scattering ~f^2 -> ~4 dB/cm at 0.5 MHz),
    - brain attenuation 0.6 dB/cm/MHz,
    - rays through eyes, air sinuses, or two separate bone layers, and elements that would sit inside the
      head, are switched off.
* Effective transmission T_eff = sum(T_i) / 594, i.e. focal pressure relative to the same helmet in water
  (time-reversal phase correction assumed perfect; amplitude losses only).
Validation: the same ray model for a superficial occipital target is compared with the Day 9 k-Wave
3D time-reversal result (0.35 MPa focus per 1 MPa water drive, Day 15 notes).
"""
import json
import numpy as np, nibabel as nib
from scipy.ndimage import gaussian_filter, map_coordinates
from n4_common import *

lab_img = nib.load(ERNIE / "final_tissues.nii.gz")
L = np.asarray(lab_img.dataobj).squeeze().astype(np.int16)
A = lab_img.affine; Ainv = np.linalg.inv(A)
deff = nib.load(ERNIE / "toMNI" / "MNI2Conform_nonl.nii.gz")
D = np.asarray(deff.dataobj).squeeze(); Dinv = np.linalg.inv(deff.affine)

def mni2sub(m):
    v = Dinv @ np.r_[m, 1.0]
    return np.array([map_coordinates(D[..., k], v[:3, None], order=1)[0] for k in range(3)])

def w2v(p):  # world mm (N,3) -> voxel coords (3,N)
    return (Ainv[:3, :3] @ p.T) + Ainv[:3, 3:4]

BONE = np.isin(L, [4, 7, 8])
Bs = gaussian_filter(BONE.astype(np.float32), 1.5)
G = np.stack(np.gradient(Bs))  # voxel-space gradient
# voxel axes -> world directions
Rvw = A[:3, :3]

cad = np.loadtxt(CAD_CSV, delimiter=",", skiprows=1)
U_cad = -cad[:, 4:7]; U_cad /= np.linalg.norm(U_cad, axis=1, keepdims=True)   # focus -> element (cap axis +z)

Z_W, Z_B, Z_BR = 1000 * 1500.0, 1850 * 2800.0, 1040 * 1540.0   # Aubry 2003-type skull values
C_W, C_B, C_BR = 1500.0, 2800.0, 1540.0
A_SKULL_NP_MM = 4.0 * NP_PER_DB / 10
A_BRAIN_NP_MM = ALPHA_BRAIN_DB_CM_MHZ * (F0 / 1e6) * NP_PER_DB / 10

def t_interface(Z1, c1, Z2, c2, th1):
    s2 = c2 / c1 * np.sin(th1)
    ok = s2 < 1
    th2 = np.arcsin(np.clip(s2, 0, 0.999999))
    t = 2 * Z2 * np.cos(th1) / (Z2 * np.cos(th1) + Z1 * np.cos(th2))
    return np.where(ok, t, 0.0), th2

def rot_z_to(a):
    a = a / np.linalg.norm(a); z = np.array([0, 0, 1.0])
    v = np.cross(z, a); s = np.linalg.norm(v); c = z @ a
    if s < 1e-9: return np.eye(3) if c > 0 else np.diag([1, -1, -1])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)

S = np.arange(0, SHELL_R + 0.01, 0.5)

def trace(tgt, axis):
    U = U_cad @ rot_z_to(axis).T
    P = tgt[None, None, :] + S[None, :, None] * U[:, None, :]          # (N_el, n_s, 3)
    v = w2v(P.reshape(-1, 3))
    lab = map_coordinates(L, v, order=0, mode="constant", cval=0).reshape(len(U), len(S))
    T = np.zeros(len(U)); dsk = np.zeros(len(U)); thinc = np.full(len(U), np.nan)
    for i in range(len(U)):
        l = lab[i]
        if l[-1] != 0: continue                        # element inside the head: off
        if np.any(l == 6): continue                    # through the eye
        inside = np.nonzero(l != 0)[0]
        last = inside.max() if inside.size else 0
        if np.any(l[:last] == 0): continue             # air gap inside the head (sinus / ear canal)
        b = np.isin(l, [4, 7, 8]); idx = np.nonzero(b)[0]
        if idx.size == 0:
            T[i] = np.exp(-A_BRAIN_NP_MM * last * 0.5); continue
        seg = np.sum(np.diff(idx) > 4) + 1
        if seg > 1: continue                           # two bone layers (skull base / mastoid)
        d = idx.size * 0.5; dsk[i] = d
        pout = P[i, idx.max()]
        vv = w2v(pout[None])[:, 0]
        gv = np.array([map_coordinates(G[k], vv[:, None], order=1)[0] for k in range(3)])
        gw = Rvw @ gv
        if np.linalg.norm(gw) < 1e-6: continue
        cth = abs(U[i] @ gw) / np.linalg.norm(gw); th = np.arccos(np.clip(cth, 0, 1))
        t1, th2 = t_interface(Z_W, C_W, Z_B, C_B, th)
        t2, _ = t_interface(Z_B, C_B, Z_BR, C_BR, th2)
        L_brain = idx.min() * 0.5
        T[i] = t1 * t2 * np.exp(-A_SKULL_NP_MM * d / max(np.cos(th2), 0.3)) * np.exp(-A_BRAIN_NP_MM * L_brain)
        thinc[i] = np.degrees(th)
    return T, dsk, thinc, U

def fib(n):
    i = np.arange(n) + 0.5; phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]

if __name__ == "__main__":
    out = {}
    cands = fib(200); cands = cands[cands[:, 2] > -0.2]           # world z ~ superior (RAS-ish affine)
    tg = dict(TARGETS); tg["occipital_validation"] = dict(mni=None, use="validation vs Day 9 k-Wave")
    for name, t in tg.items():
        if t["mni"] is None:
            # superficial occipital target ~ 25 mm under Oz (Day 9 aimed through Oz)
            oz = [l for l in open(ERNIE / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv") if l.strip().endswith(",Oz")][0]
            ozp = np.array(oz.split(",")[1:4], float)
            cen = np.array(mni2sub((0, -20, 10)))
            tgt = ozp + 35 * (cen - ozp) / np.linalg.norm(cen - ozp)
        else:
            tgt = mni2sub(t["mni"])
        best = None
        for ax in cands:
            T, dsk, thinc, U = trace(tgt, ax)
            if best is None or T.sum() > best[0].sum(): best = (T, dsk, thinc, U, ax)
        T, dsk, thinc, U, ax = best
        on = T > 0
        Teff = T.sum() / N_EL
        lab_t = int(map_coordinates(L, w2v(tgt[None]), order=0)[0])
        out[name] = dict(subject_xyz_mm=[round(float(x), 1) for x in tgt], label=lab_t, axis=[round(float(x), 3) for x in ax],
                         T_eff=round(float(Teff), 3), active_elements=int(on.sum()),
                         mean_skull_mm=round(float(dsk[on & (dsk > 0)].mean()), 2) if np.any(dsk[on] > 0) else 0,
                         median_incidence_deg=round(float(np.nanmedian(thinc[on])), 1) if on.any() else None,
                         focal_MPa_per_element_MPa=round(float(GAIN_V31 * Teff), 1),
                         element_MPa_for_open=round(float(P_OPEN / (GAIN_V31 * Teff)), 4) if Teff > 0 else None)
        print(name, out[name])
    json.dump(out, open(RES / "anatomy_targets.json", "w"), indent=1)
