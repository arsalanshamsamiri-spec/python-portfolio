"""End-to-end check: full block-design fUS time series simulated at IQ level (every image = 200-frame
ensemble + SVD), checkerboard activation (half the 2x2-lambda voxels activated), HRF, physiological
noise, GLM t-map, ROC. Compares with the analytic power prediction from the grid."""
import os, sys; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, scipy.fft as sfft, time
import fus_iq as F
from analyze import design, hrf, tnr_btr, NOM

X = 0.10            # true CBV change (10%)
DELTA = 5.0         # calibration offset from results.py (Rabut 2024)
PERIOD, SESSION, DT = 40.0, 300.0, 1.0   # 20 s on / 20 s off, 5 min run, 1 image/s


def act_pattern():
    a = np.zeros((F.NZ // F.ROI_Z, F.NX // F.ROI_X), bool)
    a[::2, ::2] = True; a[1::2, 1::2] = True
    return a


def run(f0, depth, skull, contrast, seed, cvp=NOM["cvp"]):
    rng = np.random.default_rng(seed)
    p = dict(NOM); p["tnr0"] += DELTA
    tnr, btr = tnr_btr(f0, depth - skull, skull, contrast, p)
    cvp_tot = np.sqrt(cvp**2 + (NOM["cvp_mb"] ** 2 if contrast else 0))
    t = np.arange(0, SESSION, DT)
    box = ((t % PERIOD) < PERIOD / 2).astype(float)
    r = np.convolve(box, hrf(np.arange(0, 30, DT)))[: len(t)]; r /= r.max()
    act = act_pattern()
    act_full = np.kron(act, np.ones((F.ROI_Z, F.ROI_X))).astype(bool)
    masks = F.family_masks(rng)
    ts = (sfft.fft2(F._cn(rng, (F.NZ, F.NX))), sfft.fft2(F._cn(rng, (F.NZ, F.NX))))
    # physiological fluctuation: AR(1) per voxel (local) + global component
    nroi = act.size
    e_loc = np.zeros((len(t), nroi)); e_g = np.zeros(len(t))
    for i in range(1, len(t)):
        e_loc[i] = 0.3 * e_loc[i - 1] + np.sqrt(1 - 0.09) * rng.normal(0, cvp_tot / np.sqrt(2), nroi)
        e_g[i] = 0.3 * e_g[i - 1] + np.sqrt(1 - 0.09) * rng.normal(0, cvp_tot / np.sqrt(2))
    pd_roi = np.zeros((len(t), nroi))
    for i in range(len(t)):
        gain = (1 + e_g[i] + e_loc[i]).reshape(act.shape)
        gain = gain * (1 + X * r[i] * act)
        amp = np.sqrt(np.clip(np.kron(gain, np.ones((F.ROI_Z, F.ROI_X))), 0.05, None))
        T, B, N = F.simulate_ensemble(rng, f0, tnr, btr, masks=masks, tissue_spec=ts, act_map=amp)
        pd, _, _, _ = F.svd_pd(T + B + N, nc_list=NCS)
        pd_roi[i] = F.roi_mean(pd)[NC_IDX]
    # GLM per voxel on relative PD
    y = pd_roi / pd_roi.mean(0) - 1
    Xd = np.stack([np.ones(len(t)), r], 1)
    beta, res, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    # AR(1)-corrected dof (prewhitening would be better; use effective n)
    rho = np.mean(np.sum(resid[1:] * resid[:-1], 0) / np.sum(resid**2, 0))
    neff = len(t) * (1 - rho) / (1 + rho)
    s2 = np.sum(resid**2, 0) / (len(t) - 2)
    se = np.sqrt(s2 / np.sum((r - r.mean()) ** 2) * len(t) / neff)
    tval = beta[1] / se
    return dict(t=tval, act=act.ravel(), beta=beta[1], tnr=tnr, btr=btr)


if __name__ == "__main__":
    f0, depth, skull, contrast, nc, tag = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    NCS = np.array([nc]); NC_IDX = 0
    res = []
    t0 = time.time()
    for k in range(2):
        res.append(run(f0, depth, skull, bool(contrast), seed=1000 + k))
        print(tag, k, "%.0fs" % (time.time() - t0), np.round(res[-1]["t"][res[-1]["act"]].mean(), 2), np.round(res[-1]["t"][~res[-1]["act"]].mean(), 2), flush=True)
    np.savez(f"e2e_{tag}.npz", t=np.array([r["t"] for r in res]), act=np.array([r["act"] for r in res]),
             beta=np.array([r["beta"] for r in res]), tnr=res[0]["tnr"], btr=res[0]["btr"], f0=f0, depth=depth, skull=skull, contrast=contrast, nc=nc)
