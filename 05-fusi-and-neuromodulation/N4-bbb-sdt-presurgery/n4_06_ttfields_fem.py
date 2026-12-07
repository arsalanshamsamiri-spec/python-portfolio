"""
N4 step 6: could the helmet's EEG electrodes deliver Tumour Treating Fields (200 kHz, 1-3 V/cm)?
And what would irreversible electroporation (IRE, ~500-1000 V/cm) need from the scalp?

Quasi-static volume conductor (finite volume, 2 mm voxels of ernie, 128x128x104), conductivities in S/m
(SimNIBS defaults, as used for TTFields by Wenger et al. 2015 PMB 60:7339): WM 0.126, GM 0.275, CSF 1.654,
bone 0.010 (compact 0.008, spongy 0.025), scalp 0.465, eyes 0.5, blood 0.6, muscle 0.16; tumour 0.24
(enhancing tumour, Wenger 2015). Electrodes are equipotential scalp patches (Dirichlet), the rest of the
scalp is insulated. Solve, measure the injected current, and scale linearly to the current limit:
  Optune label: 2 A peak-peak (0.707 A RMS) per array pair, <= 50 mA RMS / cm^2 (NovoTTF label).
Configurations, each with two orthogonal pairs (the field is reported per pair; Optune alternates pairs):
  A) Optune-like: 4 discs of 28.3 cm^2 (r = 30 mm) around the tumour.
  B) Helmet EEG cap, 8 + 8 electrodes per pair, 1 cm^2 each (Ag/AgCl gel contact).
  C) Helmet EEG cap, 16 + 16 electrodes per pair.
Validation: Optune label gives ~0.7 V/cm RMS at brain centre and 1-3 V/cm in tumour (Wenger 2015 ~1-2).
"""
import json, numpy as np, nibabel as nib, time
import scipy.sparse as sp
from scipy.ndimage import binary_erosion, zoom
from n4_common import *
from n4_01_anatomy import mni2sub, L as L1, A as A1

DS = 2
Lc = L1[::DS, ::DS, ::DS].copy()
Ac = A1.copy(); Ac[:3, :3] *= DS
Acinv = np.linalg.inv(Ac)
SIG = {1: 0.126, 2: 0.275, 3: 1.654, 4: 0.010, 5: 0.465, 6: 0.5, 7: 0.008, 8: 0.025, 9: 0.6, 10: 0.16}
sig = np.zeros(Lc.shape)
for k, v in SIG.items(): sig[Lc == k] = v
tc = mni2sub(TUMOUR_CENTRE_MNI)
ii = np.indices(Lc.shape).reshape(3, -1).T
xyz = (Ac[:3, :3] @ ii.T + Ac[:3, 3:4]).T.reshape(*Lc.shape, 3)
rT = np.linalg.norm(xyz - tc, axis=-1)
TUM = (rT <= 15) & np.isin(Lc, [1, 2])
sig[TUM] = 0.24
HEAD = sig > 0
SURF = HEAD & ~binary_erosion(HEAD)

pos = {l.split(",")[4].strip(): np.array(l.split(",")[1:4], float)
       for l in open(ERNIE / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv") if l.startswith("Electrode")}

def patch(center, r_mm):
    return SURF & (np.linalg.norm(xyz - center, axis=-1) <= r_mm)

def solve(pos_mask, neg_mask):
    n = HEAD.sum(); idx = -np.ones(Lc.shape, int); idx[HEAD] = np.arange(n)
    rows, cols, vals = [], [], []; diag = np.zeros(n)
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3; a[ax] = slice(0, -1); b[ax] = slice(1, None)
        s1, s2 = sig[tuple(a)], sig[tuple(b)]
        m = (s1 > 0) & (s2 > 0)
        g = 2 * s1 * s2 / (s1 + s2 + 1e-30) * DS * 1e-3         # conductance (S) for cube faces: sigma*A/d = sigma*dx
        i1, i2, gg = idx[tuple(a)][m], idx[tuple(b)][m], g[m]
        rows += [i1, i2]; cols += [i2, i1]; vals += [-gg, -gg]
        np.add.at(diag, i1, gg); np.add.at(diag, i2, gg)
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    fixed = np.zeros(n, bool); Vf = np.zeros(n)
    pi, ni = idx[pos_mask & HEAD], idx[neg_mask & HEAD]
    fixed[pi] = True; Vf[pi] = 0.5; fixed[ni] = True; Vf[ni] = -0.5
    free = ~fixed
    Kff = K[free][:, free]; b = -K[free][:, fixed] @ Vf[fixed]
    import pyamg
    ml = pyamg.smoothed_aggregation_solver(Kff.tocsr(), symmetry="symmetric")
    x = ml.solve(b, tol=1e-8, accel="cg", maxiter=300)
    V = Vf.copy(); V[free] = x
    I = float((K @ V)[pi].sum())                               # current injected at + electrodes (A per 1 V)
    Vg = np.zeros(Lc.shape); Vg[HEAD] = V
    E = np.stack(np.gradient(Vg, DS * 1e-3)); Emag = np.linalg.norm(E, axis=0) / 100.0   # V/cm
    Emag[~HEAD] = 0
    return I, Emag

def group(names, r):
    m = np.zeros(Lc.shape, bool)
    for nm in names: m |= patch(pos[nm], r)
    return m

if __name__ == "__main__":
    t0 = time.time()
    # tumour direction defines pair axes
    cen = mni2sub((0, -18, 20))
    def nearest(target_pt, k):
        nm = [n for n in pos if n not in ("LPA", "RPA", "Nz", "Iz")]
        d = [np.linalg.norm(pos[n] - target_pt) for n in nm]
        return [nm[i] for i in np.argsort(d)[:k]]
    # surface points for the two orthogonal axes through the tumour: right-left and front-back
    R_pt = tc + np.array([80, 0, 0.0]); L_pt = tc + np.array([-140, 0, 0.0])
    F_pt = tc + np.array([0, 90, 0.0]); B_pt = tc + np.array([0, -110, 0.0])
    configs = {
        "A_optune_like_4x28cm2": dict(r=30.0, k=1, I_limit=0.707, area_cm2=28.3),
        "B_eeg_8+8_1cm2": dict(r=5.64, k=8, I_limit=8 * 0.050, area_cm2=1.0),
        "C_eeg_16+16_1cm2": dict(r=5.64, k=16, I_limit=16 * 0.050, area_cm2=1.0),
    }
    res = {}
    for cname, c in configs.items():
        for pname, (p1, p2) in {"LR": (R_pt, L_pt), "AP": (F_pt, B_pt)}.items():
            if c["k"] == 1:
                n1, n2 = nearest(p1, 1), nearest(p2, 1)
                m1, m2 = patch(pos[n1[0]], c["r"]), patch(pos[n2[0]], c["r"])
            else:
                n1, n2 = nearest(p1, c["k"]), nearest(p2, c["k"])
                m1, m2 = group(n1, c["r"]), group(n2, c["r"])
            I1, Em = solve(m1, m2)
            scale = c["I_limit"] / I1                         # volts across pair to reach the current limit
            Et = Em[TUM] * scale
            brain = np.isin(Lc, [1, 2]) & ~TUM
            res[f"{cname}|{pname}"] = dict(electrodes_pos=n1, electrodes_neg=n2, current_A_rms=c["I_limit"],
                                         voltage_V_rms=round(float(scale), 1),
                                         tumour_E_mean_Vcm=round(float(Et.mean()), 3), tumour_E_p10_Vcm=round(float(np.percentile(Et, 10)), 3),
                                         brain_E_median_Vcm=round(float(np.median(Em[brain] * scale)), 3),
                                         scalp_density_mA_cm2=round(1000 * c["I_limit"] / (c["k"] * c["area_cm2"]), 1),
                                         E_per_A_tumour=round(float(Et.mean() / c["I_limit"]), 3))
            print(cname, pname, res[f"{cname}|{pname}"], round(time.time() - t0), "s", flush=True)
            if cname.startswith("A") and pname == "LR":
                np.save(RES / "ttf_optune_LR_Emag.npy", (Em * scale).astype(np.float32))
            if cname.startswith("C") and pname == "LR":
                np.save(RES / "ttf_eegC_LR_Emag.npy", (Em * scale).astype(np.float32))
    # IRE: current/voltage needed for 500 V/cm in the tumour, using the best (Optune-like) geometry
    best = res["A_optune_like_4x28cm2|LR"]
    I_ire = 500 / best["E_per_A_tumour"]
    res["IRE_from_scalp"] = dict(E_target_Vcm=500, current_A=round(I_ire, 0), voltage_V=round(best["voltage_V_rms"] / 0.707 * I_ire, 0),
                                 scalp_density_A_cm2=round(I_ire / 28.3, 1),
                                 note="IRE needs ~500-1000 V/cm (Garcia 2010; Rossmeisl canine work uses needle electrodes in/around tumour)")
    res["HFIRE_BBB_from_scalp"] = dict(E_target_Vcm=113.5, current_A=round(113.5 / best["E_per_A_tumour"], 0))
    print(res["IRE_from_scalp"], res["HFIRE_BBB_from_scalp"])
    json.dump(res, open(RES / "ttfields_fem.json", "w"), indent=1)
    np.save(RES / "ttf_labels_2mm.npy", Lc); np.save(RES / "ttf_tumour_mask.npy", TUM)
    print("done", round(time.time() - t0), "s")
