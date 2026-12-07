"""Step 4 (bonus): temporal interference (TI) through the helmet's EEG electrodes.
Two electrode pairs at f and f+df (e.g. 2.00 / 2.01 kHz), 2 mA rms per pair (Grossman et al. 2017 Cell;
Violante et al. 2023 Nat Neurosci used ~2 mA per pair in humans). Conductivities are taken as frequency-
independent between 2 kHz and 200 kHz (assumption). Maximum envelope amplitude from Grossman 2017 eq.
Searches all disjoint pair-of-pairs among the 21-site 10-20 set; ranks by focality
= target envelope / 99th-percentile envelope in grey matter (cortex). Compared with ordinary tACS (one pair,
4 mA) ranked the same way. Targets: left hippocampus (MNI -26,-21,-14), left thalamus (MNI -12,-18,8),
and the tumour centre, mapped to ernie with SimNIBS' MNI2Conform_nonl deformation."""
import json, itertools, numpy as np, nibabel as nib, fd_core as F
from pathlib import Path
D = Path(__file__).parent; LF = D / "lf"
exec(open(D / "s03_ttf_eeg_opt.py").read().split("tum = (lab")[0])      # reuse loaders + grad_op
SET = ["Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "FCz", "C4", "T8", "P7", "P3", "Pz", "P4",
       "P8", "O1", "Oz", "O2"]
I_PAIR = 2e-3
m = F.load_model()
mni = nib.load(str(F.CODE / "m2m_ernie/toMNI/MNI2Conform_nonl.nii.gz")); md = np.asarray(mni.dataobj)
inv1 = np.linalg.inv(m["aff1"])


def mni_to_vox(c):
    v = np.round(np.linalg.inv(mni.affine) @ np.r_[c, 1]).astype(int)[:3]
    s = md[tuple(v)].squeeze()
    return ((inv1 @ np.r_[s, 1])[:3] - 0.5) / 2


targets = {"Left hippocampus": mni_to_vox((-26, -21, -14)), "Left thalamus": mni_to_vox((-12, -18, 8)),
           "Tumour centre": m["tc"]}
gm = lab == 2
g = np.indices(lab.shape)
rng = np.random.default_rng(0)
gm_idx = np.argwhere(gm); gm_s = gm_idx[rng.choice(len(gm_idx), 12000, replace=False)]
mask_s = np.zeros(lab.shape, bool); mask_s[tuple(gm_s.T)] = True
LG = (grad_op(mask_s) @ PHI.T).reshape(-1, 3, len(names))
LG = np.concatenate([LG, np.zeros(LG.shape[:2] + (1,))], 2)
col = [allnames.index(k) for k in SET]
pairs = list(itertools.combinations(range(len(SET)), 2))


def env(E1, E2):
    a = np.linalg.norm(E1, axis=-1); b = np.linalg.norm(E2, axis=-1)
    sw = b > a
    E1, E2 = np.where(sw[..., None], E2, E1), np.where(sw[..., None], E1, E2)
    a, b = np.maximum(a, b), np.minimum(a, b)
    dot = (E1 * E2).sum(-1); E2 = np.where((dot < 0)[..., None], -E2, E2); dot = abs(dot)
    cos = dot / np.maximum(a * b, 1e-30)
    d = E1 - E2
    alt = 2 * np.linalg.norm(np.cross(E2, d), axis=-1) / np.maximum(np.linalg.norm(d, axis=-1), 1e-30)
    return np.where(b < a * cos, 2 * b, alt)


out = {}
for tname, tv in targets.items():
    roi = np.linalg.norm(np.moveaxis(g, 0, -1) - tv, axis=-1) <= 2.01            # 4 mm radius
    roi &= lab > 0
    LR = (grad_op(roi) @ PHI.T).reshape(-1, 3, len(names)); LR = np.concatenate([LR, np.zeros(LR.shape[:2] + (1,))], 2)
    PT = np.stack([(LR[:, :, col[i]] - LR[:, :, col[j]]) * I_PAIR for i, j in pairs])    # P x nR x 3
    PG = np.stack([(LG[:, :, col[i]] - LG[:, :, col[j]]) * I_PAIR for i, j in pairs]).astype(np.float32)
    best = None; rows = []
    for p, q in itertools.combinations(range(len(pairs)), 2):
        if set(pairs[p]) & set(pairs[q]):
            continue
        et = env(PT[p], PT[q]).mean()
        rows.append((p, q, et))
    rows = np.array(rows)
    top = rows[np.argsort(-rows[:, 2])[:3000]]                  # evaluate focality on the 3000 strongest
    scored = []
    for p, q, et in top:
        eg = env(PG[int(p)], PG[int(q)])
        scored.append((et / np.percentile(eg, 99), et, np.percentile(eg, 99), np.median(eg), int(p), int(q)))
    scored.sort(reverse=True)
    f, et, e99, emed, p, q = scored[0]
    # tACS comparison: one pair at 4 mA (same total current)
    tac = []
    for p2 in range(len(pairs)):
        a = np.linalg.norm(PT[p2] * 2, axis=-1).mean(); gg = np.linalg.norm(PG[p2] * 2, axis=-1)
        tac.append((a / np.percentile(gg, 99), a, np.percentile(gg, 99), p2))
    tac.sort(reverse=True)
    nm = lambda k: f"{SET[pairs[k][0]]}-{SET[pairs[k][1]]}"
    out[tname] = dict(target_vox=list(map(float, tv)), target_label=int(lab[tuple(np.round(tv).astype(int))]),
                      TI_pairs=[nm(p), nm(q)], TI_target_env_Vm=float(et), TI_cortex_p99_env_Vm=float(e99),
                      TI_cortex_median_env_Vm=float(emed), TI_focality=float(f),
                      TI_max_target_env_Vm=float(rows[:, 2].max()),
                      tACS_pair=nm(tac[0][3]), tACS_target_Vm=float(tac[0][1]), tACS_cortex_p99_Vm=float(tac[0][2]),
                      tACS_focality=float(tac[0][0]))
    print(tname, json.dumps(out[tname]), flush=True)
    if tname == "Left hippocampus":
        # full-brain maps for the figure
        def pairfield(k, I):
            i, j = pairs[k]; x = PHI[col[i]] if col[i] < len(names) else 0
            y = PHI[col[j]] if col[j] < len(names) else 0
            ph = np.zeros(lab.shape, np.float32); ph.ravel()[nodes] = (x - y) * I
            return F.efield_flux(ph, SIG)
        E1 = pairfield(p, I_PAIR); E2 = pairfield(q, I_PAIR); Et = pairfield(tac[0][3], 2 * I_PAIR)
        brain = np.isin(lab, [1, 2, 20, 21])
        envmap = np.where(brain, env(E1, E2), 0); tmap = np.where(brain, np.linalg.norm(Et, axis=-1), 0)
        np.savez_compressed(LF / "ti_maps.npz", env=envmap.astype(np.float32), tacs=tmap.astype(np.float32),
                            target=tv, lab=lab)
json.dump(out, open(D / "ti_results.json", "w"), indent=1)
