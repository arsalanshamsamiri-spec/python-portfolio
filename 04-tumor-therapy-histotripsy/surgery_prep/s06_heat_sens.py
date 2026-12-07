"""Step 6: scalp heating (Pennes steady state, 2 mm grid) for the TTFields configurations, field change after
histotripsy liquefaction of the tumour core, and conductivity sensitivity.
Q = sigma * (|E1|^2 + |E2|^2) / 2  (two directions alternate ~1 s each, NovoTTF label), rms fields.
Surface convection h = 5 W/m2/K under pads (covered by tape, assumption) / 10 W/m2/K for EEG (assumption).
Skin baseline ~ 33-34 C (assumption), so the 41 C Optune cutoff leaves ~7 C of headroom."""
import json, numpy as np, fd_core as F
from scipy.spatial import cKDTree
from pathlib import Path
D = Path(__file__).parent; LF = D / "lf"
pads = json.load(open(LF / "pads_summary.json"))
out = {}
I_OPT = 0.707
m0 = F.load_model(); lab0 = m0["lab"]


def heat(lab, gel, E1, E2, sig, h):
    Q = sig * (np.sum(E1.astype(np.float64) ** 2, -1) + np.sum(E2.astype(np.float64) ** 2, -1)) / 2
    Q[gel] = 0.0       # gel heating is an artefact of point-like current injection in the FD model
    dT = F.pennes_dT(lab, gel, Q, h_conv=h)
    sc = lab == 5
    sar = Q[sc] / 1109.0
    return dict(scalp_dT_max_C=float(dT[sc].max()), scalp_dT_p99_C=float(np.percentile(dT[sc], 99.9)),
                brain_dT_max_C=float(dT[np.isin(lab, [1, 2, 20, 21])].max()),
                scalp_SAR_p999_Wkg=float(np.percentile(sar, 99.9)), scalp_SAR_mean_Wkg=float(sar.mean())), dT


# --- pads: Optune standard (0) and best tumour-centred (6) ---------------------------------------------
for key in [k for k, v in pads.items() if v["i"] in (0, 6)]:
    i = pads[key]["i"]
    E = np.load(LF / f"pads_{i}_E.npy").astype(np.float32) * I_OPT; gel = np.load(LF / f"pads_{i}_gel.npy")
    sig = F.conductivity(lab0, gel)
    r, dT = heat(lab0, gel, E[0], E[1], sig, 5.0)
    out[key + " @0.707 A"] = r; print(key, r, flush=True)
    if i == 6:
        np.save(LF / "dT_pads6.npy", dT.astype(np.float16))

# --- EEG patterns ---------------------------------------------------------------------------------------
z = np.load(LF / "model_eeg.npz"); gel = z["gel"]; nodes = z["nodes"]; PHI = np.load(LF / "phi_eeg.npy")
sig = F.conductivity(lab0, gel); dom = sig > 0
for j, name in ((1, "Helmet 14 EEG electrodes"), (2, "Full 64-ch cap")):
    p = np.load(LF / f"ttf_eeg_{j}.npz")
    Es = []
    for I in (p["I1"], p["I2"]):
        ph = np.zeros(lab0.shape, np.float32); ph.ravel()[nodes] = PHI.T @ I[:-1]   # last = Iz reference
        Es.append(F.efield_flux(ph, sig))
    r, dT = heat(lab0, gel, Es[0], Es[1], sig, 10.0)
    out[name + " @39 mA/electrode"] = r; print(name, r, flush=True)
    if j == 2:
        np.save(LF / "eeg_full_E.npy", np.stack(Es).astype(np.float16))
del PHI

# --- liquefaction + sensitivity on the best pad layout -----------------------------------------------------
key6 = [k for k, v in pads.items() if v["i"] == 6][0]; P = [np.array(c) for c in pads[key6]["centres"]]
cases = {"baseline": dict(), "core 20 mm liquefied (sigma 1.0)": dict(lesion_d=20.0),
         "whole tumour liquefied (sigma 1.0)": dict(lesion_d=30.0),
         "whole tumour liquefied (sigma 0.5)": dict(lesion_d=30.0, ov={22: 0.5}),
         "whole tumour liquefied (sigma 1.5)": dict(lesion_d=30.0, ov={22: 1.5}),
         "tumour sigma 0.35": dict(ov={20: 0.35}),
         "skull sigma x2": dict(ov={7: 0.016, 8: 0.050}),
         "no necrotic core": dict(nec=0.0)}
sens = {}
for cname, c in cases.items():
    m = F.load_model(nec_d=c.get("nec", F.NECROTIC_D_MM), lesion_d=c.get("lesion_d", 0.0)); lab = m["lab"]
    air = F.scalp_surface(lab); idx = np.argwhere(air); tree = cKDTree(idx)
    centre = np.array(np.nonzero(lab > 0)).mean(1)
    g = np.zeros(lab.shape, bool); pp = []
    for q in P:
        pts, _ = F.place_electrode(lab, idx, tree, q, 30.0, centre); pp.append(pts); g[tuple(pts.T)] = True
    sg = F.conductivity(lab, g, c.get("ov")); s = F.Solver(sg)
    Es = []
    for a, b in ((0, 1), (2, 3)):
        x, _ = s.solve(s.rhs([(pp[a], I_OPT), (pp[b], -I_OPT)])); Es.append(np.linalg.norm(F.efield_flux(s.to_grid(x), sg), axis=-1) / 100)
    tumour = np.isin(lab, [20, 21, 22])
    rim = np.isin(lab, [20])
    gt = np.indices(lab.shape); rr = np.linalg.norm(np.moveaxis(gt, 0, -1) - m["tc"], axis=-1) * 2
    shell = (rr > 15) & (rr <= 20) & np.isin(lab, [1, 2])      # 5 mm infiltrated margin
    lmi = np.minimum(Es[0], Es[1])
    sens[cname] = dict(tumour_LMiFI_Vcm=float(lmi[tumour].mean()), rim_LMiFI_Vcm=float(lmi[rim].mean()) if rim.any() else None,
                       margin5mm_LMiFI_Vcm=float(lmi[shell].mean()), margin_cov_ge1=float((lmi[shell] >= 1).mean()),
                       tumour_cov_ge1=float((lmi[tumour] >= 1).mean()))
    print(cname, sens[cname], flush=True)
out["sensitivity_best_pads"] = sens
json.dump(out, open(D / "heat_sens_results.json", "w"), indent=1)
