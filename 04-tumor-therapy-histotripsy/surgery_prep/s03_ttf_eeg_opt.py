"""Step 3: TTFields (200 kHz) through the helmet's EEG electrodes - current optimisation.
For a field direction d, maximise mean(d . E) over the tumour with per-electrode current |I_i| <= I_max
and sum I = 0 (linear programme; superposition of lead fields from s01). Search d over 300 directions, keep
the pattern with the highest mean |E|; second (alternating) direction searched in the plane perpendicular
to the first, maximising the Ballo-style local minimum field (LMiFI, mean over tumour of min(|E1|,|E2|)).

Current limit: Optune label 50 mA rms/cm2 (max per array) applied to the electrode contact area.
EEG contact: 10 mm gel disc = 0.785 cm2 -> 39 mA rms per electrode (assumption: same skin-current limit as
the Optune arrays; small electrodes heat more at the edge, checked with the Pennes model below)."""
import json, numpy as np, scipy.sparse as sp, fd_core as F
from scipy.optimize import linprog
from pathlib import Path
D = Path(__file__).parent; LF = D / "lf"
z = np.load(LF / "model_eeg.npz"); lab = z["lab"]; gel = z["gel"]; nodes = z["nodes"]; names = list(z["names"])
PHI = np.load(LF / "phi_eeg.npy")                       # n_el x n_nodes
allnames = names + ["Iz"]                                # Iz = reference (zero lead field column)
nid = -np.ones(lab.shape, np.int64); nid.ravel()[nodes] = np.arange(len(nodes))
h = F.H_MM * 1e-3
J_MAX = 50.0                                             # mA/cm2 rms
A_EL = np.pi * 0.5 ** 2                                  # cm2
I_MAX = J_MAX * A_EL / 1000                              # A


SIG = F.conductivity(lab, gel)


def grad_op(mask):
    return F.efield_flux_op(mask, SIG, nid, len(nodes))


def grad_op_cd(mask):
    """Sparse operator: phi(nodes) -> E (3*nv) at voxels in mask (central differences)."""
    v = np.argwhere(mask); nv = len(v); rows, cols, vals = [], [], []
    for ax in range(3):
        e = np.zeros(3, int); e[ax] = 1
        ip = nid[tuple((v + e).T)]; im = nid[tuple((v - e).T)]; i0 = nid[tuple(v.T)]
        both = (ip >= 0) & (im >= 0); onlyp = (ip >= 0) & (im < 0); onlym = (ip < 0) & (im >= 0)
        r = np.arange(nv) * 3 + ax
        rows += [r[both], r[both], r[onlyp], r[onlyp], r[onlym], r[onlym]]
        cols += [ip[both], im[both], ip[onlyp], i0[onlyp], i0[onlym], im[onlym]]
        vals += [np.full(both.sum(), -1 / (2 * h)), np.full(both.sum(), 1 / (2 * h)),
                 np.full(onlyp.sum(), -1 / h), np.full(onlyp.sum(), 1 / h),
                 np.full(onlym.sum(), -1 / h), np.full(onlym.sum(), 1 / h)]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, len(nodes)))


tum = (lab == F.LBL_ENH) | (lab == F.LBL_NEC)
brain = np.isin(lab, [1, 2])
LT = (grad_op(tum) @ PHI.T).reshape(-1, 3, len(names))          # nT x 3 x n_el  (V/m per A)
LT = np.concatenate([LT, np.zeros(LT.shape[:2] + (1,))], 2)
LB = (grad_op(brain) @ PHI.T).reshape(-1, 3, len(names)).astype(np.float32)
LB = np.concatenate([LB, np.zeros(LB.shape[:2] + (1,), np.float32)], 2)


def best_for_dir(d, sel):
    c = (np.einsum("tkn,k->n", LT, d) / LT.shape[0])[sel]
    n = len(sel)
    r = linprog(-c, A_eq=np.ones((1, n)), b_eq=[0], bounds=[(-I_MAX, I_MAX)] * n, method="highs")
    I = np.zeros(len(allnames)); I[sel] = r.x
    return I


def field(I, L=LT):
    return np.einsum("tkn,n->tk", L, I)


def optimise(sel, ndir=300):
    best = None
    for d in A.fib_dirs(ndir):
        I = best_for_dir(d, sel); e = np.linalg.norm(field(I), axis=1).mean()
        if best is None or e > best[0]:
            best = (e, I, d)
    e1, I1, d1 = best
    E1 = np.linalg.norm(field(I1), axis=1)
    u = A.nrm(np.cross(d1, [0.3, 0.2, 0.9])); w = np.cross(d1, u)
    best2 = None
    for th in np.linspace(0, np.pi, 36, endpoint=False):
        d2 = np.cos(th) * u + np.sin(th) * w
        I2 = best_for_dir(d2, sel); F2 = field(I2); E2 = np.linalg.norm(F2, axis=1)
        cosang = np.abs((field(I1) * F2).sum(1)) / np.maximum(E1 * E2, 1e-12)
        if np.median(cosang) > 0.5:            # TTFields needs a second, different direction (>= 60 deg apart)
            continue
        lmi = np.minimum(E1, E2).mean()
        if best2 is None or lmi > best2[0]:
            best2 = (lmi, I2, d2)
    print("  dir2 angle-constrained LMiFI", best2[0], flush=True)
    return I1, best2[1]


import ablate_common as A  # noqa: E402  (after fd_core put it on the path)
results = {}
sets = {"Helmet 14 EEG electrodes": [allnames.index(k) for k in F.HELMET14],
        "Full 64-ch cap (74 sites, 10-10)": list(range(len(allnames)))}
patterns = {}
for sname, sel in sets.items():
    I1, I2 = optimise(sel)
    E1 = np.linalg.norm(field(I1), axis=1) / 100; E2 = np.linalg.norm(field(I2), axis=1) / 100     # V/cm
    B1 = np.linalg.norm(field(I1, LB), axis=1) / 100; B2 = np.linalg.norm(field(I2, LB), axis=1) / 100
    lmi = np.minimum(E1, E2)
    F1v, F2v = field(I1), field(I2)
    ang = np.degrees(np.arccos(np.clip(np.abs((F1v * F2v).sum(1)) / (np.linalg.norm(F1v, axis=1) * np.linalg.norm(F2v, axis=1)), 0, 1)))
    sig_t = np.where(lab[tum] == F.LBL_ENH, F.SIGMA_TUMOR_ENH, F.SIGMA_NECROTIC)
    pd = (sig_t * (np.minimum(E1, E2) * 100) ** 2).mean() / 1e3        # mW/cm3 (W/m3 / 1000)
    scale_1 = 1.0 / lmi.mean()
    results[sname] = dict(I_max_mA=I_MAX * 1e3, n_active_dir1=int((abs(I1) > 1e-4).sum()),
                          n_active_dir2=int((abs(I2) > 1e-4).sum()),
                          total_current_dir1_A=float(abs(I1).sum() / 2), total_current_dir2_A=float(abs(I2).sum() / 2),
                          tumour_mean_dir1_Vcm=float(E1.mean()), tumour_mean_dir2_Vcm=float(E2.mean()),
                          LMiFI_Vcm=float(lmi.mean()), cov_ge1_Vcm=float((lmi >= 1).mean()), cov_ge07_Vcm=float((lmi >= 0.7).mean()),
                          LMiPD_mW_cm3=float(pd), brain_mean_Vcm=float(np.minimum(B1, B2).mean()),
                          median_angle_deg=float(np.median(ang)), tumour_to_brain_ratio=float(lmi.mean() / np.minimum(B1, B2).mean()),
                          scale_needed_for_1Vcm=float(scale_1),
                          J_needed_for_1Vcm_mA_cm2=float(J_MAX * scale_1))
    patterns[sname] = (I1, I2)
    print(sname, json.dumps(results[sname], indent=0), flush=True)
    np.savez(LF / f"ttf_eeg_{len(patterns)}.npz", I1=I1, I2=I2, lmi=lmi, E1=E1, E2=E2, names=np.array(allnames))

# electroporation check: field per amp of total injected current for the best single pattern (full cap)
I1 = patterns["Full 64-ch cap (74 sites, 10-10)"][0]
e_per_A = np.linalg.norm(field(I1), axis=1).mean() / 100 / (abs(I1).sum() / 2)
results["electroporation"] = dict(tumour_Vcm_per_A_total=float(e_per_A),
                                  A_needed_for_400Vcm=float(400 / e_per_A), A_needed_for_113Vcm_HFIRE_BBB=float(113.5 / e_per_A))
print(results["electroporation"])
json.dump(results, open(D / "ttf_eeg_results.json", "w"), indent=1)
