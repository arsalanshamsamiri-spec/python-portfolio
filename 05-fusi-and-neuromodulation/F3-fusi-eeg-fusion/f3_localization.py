"""F3 part A: source localisation and time-course recovery from EEG alone, fUSI alone,
EEG+tABI prior, and joint (fUSI spatial prior + EEG timing).  SYNTHETIC-NETWORK DEMO.
Usage: python f3_localization.py <rep_seed>
"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.signal import fftconvolve, butter, sosfiltfilt
from scipy.spatial import cKDTree
from scipy import ndimage
from f3_common import *

OUT = os.path.join(WORK, "out"); os.makedirs(OUT, exist_ok=True)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
mode_fus = sys.argv[2] if len(sys.argv) > 2 else "contrast_free"
reg = build_regions()
pos, epos = reg["pos"], reg["epos"]
o, R = fit_sphere(epos)
FS = 250.0          # EEG sample rate after decimation
DT = 0.001

# ---------------------------------------------------------------- head models
# truth: 4-shell sphere TRUE_SHELL, true electrode positions
# inverse model (what an experimenter would use): mismatched conductivities/radii,
# sphere centre off by ~4 mm, radius +2 %, digitised electrodes jittered 3 mm per axis (~5 mm 3D).
mrng = np.random.default_rng(99 + seed)
MODEL = dict(rf=(0.86, 0.89, 0.95, 1.0), sig=(0.33, 1.0, 0.0066, 0.33))
o_m = o + mrng.normal(0, 2.3, 3)
R_m = R * 1.02
epos_m = epos + mrng.normal(0, 3.0, epos.shape)

grid = reg["grid"]
fgrid = os.path.join(CACHE, f"L_grid_model_{seed}.npy")
if os.path.exists(fgrid):
    Lg = np.load(fgrid)
else:
    Lg = leadfield(grid, epos_m, o_m, R_m, **MODEL).astype(np.float32)
    np.save(fgrid, Lg)
# truth uses a locally fitted sphere per electrode (radius = that electrode's real distance from the
# centre, Huang 1999 style) to mimic head-shape effects the single-sphere inverse model ignores.
Ltrue = np.concatenate([leadfield(pos, epos[e:e + 1], o, np.linalg.norm(epos[e] - o), avgref=False, **TRUE_SHELL)
                        for e in range(len(epos))], 0)
Ltrue -= Ltrue.mean(0, keepdims=True)                              # (E,N,3), average reference


def Lmodel(p):
    return leadfield(np.atleast_2d(p), epos_m, o_m, R_m, **MODEL)[:, 0, :]


# ---------------------------------------------------------------- fUSI image grid (2 mm brain voxels)
lab, aff = load_labels()
brain = (lab == 1) | (lab == 2)
sub = np.zeros_like(brain); sub[::2, ::2, ::2] = True
fg = vox_to_world(aff, np.array(np.nonzero(brain & sub)).T)
# depth of each fUSI voxel from helmet-accessible scalp
head = lab > 0
for k in range(head.shape[2]):
    head[:, :, k] = ndimage.binary_fill_holes(head[:, :, k])
surf = head & ~ndimage.binary_erosion(head)
sp = vox_to_world(aff, np.array(np.nonzero(surf)).T)
fdepth = cKDTree(sp[sp[:, 2] > -20]).query(fg)[0]
ftree = cKDTree(fg)
del lab, brain, sub, head, surf

# fUSI spatial model (assumptions, see NOTES): activated patch sigma 2 mm, imaging PSF FWHM 1.5 mm
# (contrast-free, ~5-8 MHz imaging module through a thin window would be ~0.3 mm; transcranial at
# 1-3 MHz with aberration correction ~1-2 mm), draining-vein bias 1 mm per axis.
SIG_PATCH, PSF_FWHM, VEIN_SD = 2.0, 1.5, 1.0
SIG_TOT = np.sqrt(SIG_PATCH ** 2 + (PSF_FWHM / 2.355) ** 2)


# ---------------------------------------------------------------- trial design
def make_trials(rng):
    trials = []
    for tgt in range(N):
        for dual in (0, 1):
            other = -1
            if dual:
                other = rng.choice([i for i in range(N) if np.linalg.norm(pos[i] - pos[tgt]) > 25])
            trials.append((tgt, other))
    return trials


T_ON, T_OFF, NCYC, PRE = 20.0, 20.0, 8, 20.0
TTOT = PRE + NCYC * (T_ON + T_OFF)


def event_times(rng):
    ev = []
    for c in range(NCYC):
        t = PRE + c * (T_ON + T_OFF) + 0.3
        while t < PRE + c * (T_ON + T_OFF) + T_ON - 0.5:
            ev.append(t); t += rng.uniform(0.3, 0.6)
    return np.array(ev)


def run_batch(trials, rng):
    B = len(trials)
    Cs = np.stack([base_connectivity(rng) for _ in range(B)])
    nst = int(TTOT / DT)
    drive = np.zeros((B, N, int(TTOT * 1000) // 10 + 2), np.float32)  # 10 ms resolution
    evs = []
    for b, (tgt, oth) in enumerate(trials):
        e1 = event_times(rng); evs.append(e1)
        for e in e1:
            k = int(e * 100); drive[b, tgt, k:k + 5] = 300.0       # 50 ms, +300 /s input pulse
        if oth >= 0:
            e2 = event_times(rng) + rng.uniform(0.1, 0.3)
            for e in e2:
                k = int(e * 100); drive[b, oth, k:k + 5] = 300.0
    stim = lambda t: drive[:, :, t // 10]
    X, _ = simulate_jr(Cs, TTOT, rng=rng, stim=stim, record_every=4)   # 250 Hz
    return X, evs


SOS_FAST = butter(4, [1, 40], btype="band", fs=FS, output="sos")


def lcmv_weights(Lp, Cinv):
    """Scalar LCMV at a location: max-power orientation (Sekihara)."""
    A = Lp.T @ Cinv @ Lp                       # 3x3
    Ai = np.linalg.pinv(A)
    # orientation maximising output power: min eigvec of A (Sekihara & Nagarajan 2008)
    w_, v_ = np.linalg.eigh(A)
    ori = v_[:, 0]
    l = Lp @ ori
    w = Cinv @ l / (l @ Cinv @ l)
    return w


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float(abs(a @ b) / np.sqrt((a @ a) * (b @ b) + 1e-30))


def analyse(X, evs, trials, rng, tsnr_mode_name):
    B = X.shape[1]
    rows = []
    h = hrf(1 / FUS_FS)
    nfr = int(TTOT * FUS_FS)
    tt = np.arange(nfr) / FUS_FS
    box = (((tt - PRE) % (T_ON + T_OFF)) < T_ON) & (tt >= PRE)
    reg_ = fftconvolve(box.astype(float), h)[:nfr]
    Xd = np.c_[reg_, np.ones(nfr), np.linspace(-1, 1, nfr)]
    XtXi = np.linalg.inv(Xd.T @ Xd)
    for b in range(B):
        tgt, oth = trials[b]
        srcs = [tgt] + ([oth] if oth >= 0 else [])
        v = X[:, b, :, 0].astype(float)        # mV PSP, 250 Hz
        fr = X[:, b, :, 1].astype(float)
        # ---- dipoles: orientation (cortical ~radial +-30 deg tilt, deep random), amplitude
        ori = np.zeros((N, 3)); amp = np.zeros(N)
        for i in range(N):
            radial = (pos[i] - o) / np.linalg.norm(pos[i] - o)
            if REGIONS[i][3] == "cx":
                d = radial + 0.5 * rng.standard_normal(3); amp[i] = 20e-9
            else:
                d = rng.standard_normal(3); amp[i] = 6e-9      # closed-field deep nuclei: weak at scalp
            ori[i] = d / np.linalg.norm(d)
        vz = (v - v.mean(0)) / v.std(0)        # ongoing std -> amp (nAm)
        q = vz * amp                            # (T,N) A*m
        G = np.einsum("eni,ni->en", Ltrue, ori) # (E,N)
        eeg = q @ G.T + rng.normal(0, 1e-6, (len(q), G.shape[0]))   # 1 uV rms sensor noise
        eeg -= eeg.mean(1, keepdims=True)
        eegf = sosfiltfilt(SOS_FAST, eeg, axis=0)
        # ---- evoked (target events)
        ev = evs[b]; ks = (ev * FS).astype(int)
        win = np.arange(int(-0.1 * FS), int(0.4 * FS))
        ep = np.stack([eegf[k + win] for k in ks if k + win[-1] < len(eegf)])
        evk = ep.mean(0); evk -= evk[:int(0.1 * FS)].mean(0)
        post = evk[int(0.1 * FS) + int(0.03 * FS): int(0.1 * FS) + int(0.25 * FS)]   # 30-250 ms
        # ---- EEG single dipole scan (model lead field)
        D = post.T
        best_g, best_gof = None, -1
        nrm = (D ** 2).sum()
        gofs = np.zeros(len(grid))
        for j0 in range(0, len(grid), 4000):
            Lb = Lg[:, j0:j0 + 4000, :].transpose(1, 0, 2).astype(float)   # (g,E,3)
            Q, _ = np.linalg.qr(Lb)
            gofs[j0:j0 + 4000] = (np.einsum("gei,et->git", Q, D) ** 2).sum((1, 2)) / nrm
        jbest = int(np.argmax(gofs)); p_eeg = grid[jbest]
        # ---- data covariance for LCMV (whole run, fast band)
        Cd = np.cov(eegf.T); lam = 0.05 * np.trace(Cd) / len(Cd)
        Cinv = np.linalg.inv(Cd + lam * np.eye(len(Cd)))
        # LCMV scan (neural activity index on event-locked power) for multi-source EEG peaks
        # (approximation: evoked power / noise power per grid point)
        # ---- fUSI: region CBV from firing
        k = int(FS / FUS_FS)
        a = fr[: nfr * k].reshape(nfr, k, N).mean(1)
        cbv = fftconvolve(a - a.mean(0), h[:, None])[:nfr]
        off = ~box
        scale = REST_CBV_STD / np.median(cbv[off].std(0))
        cbv *= scale
        beta_r = (XtXi @ Xd.T @ cbv)[0]                      # % per unit regressor
        resid_r = cbv - Xd @ (XtXi @ Xd.T @ cbv)
        ong_sd = resid_r.std(0)
        # autocorrelation-corrected variance factor for beta under slow ongoing fluctuations
        # (pooled residual ACF -> Toeplitz Sigma; avoids the inflated-t problem of white-noise GLM)
        rz = resid_r / resid_r.std(0)
        acf = np.array([np.mean(rz[:nfr - L] * rz[L:]) for L in range(nfr)])
        acf[np.arange(nfr) > 120] = 0.0
        from scipy.linalg import toeplitz
        Sig = toeplitz(acf)
        Pm = XtXi @ Xd.T
        vfac_ong = float(Pm[0] @ Sig @ Pm[0])
        # voxel image
        bias = rng.normal(0, VEIN_SD, (N, 3))
        centers = pos + bias
        img = np.zeros(len(fg)); ongv = np.zeros(len(fg))
        for i in range(N):
            idx = ftree.query_ball_point(centers[i], 4 * SIG_TOT)
            if not idx: continue
            w = np.exp(-((fg[idx] - centers[i]) ** 2).sum(1) / (2 * SIG_TOT ** 2))
            img[idx] += beta_r[i] * w
            ongv[idx] += (ong_sd[i] * w) ** 2
        tv = tsnr_mode(fdepth, tsnr_mode_name)
        sd_w = np.sqrt((100.0 / tv) ** 2 + 0.5 ** 2)           # white measurement noise, % per frame
        se_w = sd_w * np.sqrt(XtXi[0, 0])
        noise = rng.standard_normal(len(fg)) * se_w            # ongoing part is already inside img (beta_r)
        se_beta = np.sqrt(se_w ** 2 + ongv * vfac_ong)
        tmap = (img + noise) / se_beta
        thr = 5.0
        order = np.argsort(-tmap)
        peaks = []
        for j in order[:2000]:
            if tmap[j] < thr: break
            if all(np.linalg.norm(fg[j] - pp) > 15 for pp in peaks):
                peaks.append(fg[j])
            if len(peaks) >= 8: break
        # sub-voxel centroid
        def refine(p):
            idx = ftree.query_ball_point(p, 3.0)
            w = np.clip(tmap[idx], 0, None)
            return (fg[idx] * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else p
        peaks = [refine(p) for p in peaks]
        # joint rule (no oracle): keep fUSI peaks that EEG also supports (single-dipole GOF at the
        # peak >= 0.5 x best whole-brain GOF); EEG timing is then read out there with LCMV.
        def gof_at(p):
            Q, _ = np.linalg.qr(Lmodel(p)); return float(((Q.T @ D) ** 2).sum() / nrm)
        jpeaks = [p for p in peaks if gof_at(p) >= 0.5 * gofs[jbest]]
        for si, s in enumerate(srcs):
            truth_fast = sosfiltfilt(SOS_FAST, v[:, s])
            truth_slow = fr[: nfr * k, s].reshape(nfr, k).mean(1)
            # fUSI-only: nearest detected peak (oracle matching) to this source
            if peaks:
                dd = [np.linalg.norm(p - pos[s]) for p in peaks]
                p_fus = peaks[int(np.argmin(dd))]; fus_det = 1
            else:
                p_fus = None; fus_det = 0
            # EEG-only location: single dipole for single-source; for dual use the dipole fit too
            err_eeg = np.linalg.norm(p_eeg - pos[s])
            # time courses
            w_eeg = lcmv_weights(Lmodel(p_eeg), Cinv)
            tc_eeg = eegf @ w_eeg
            if jpeaks:
                p_j = jpeaks[int(np.argmin([np.linalg.norm(p - pos[s]) for p in jpeaks]))]
            else:
                p_j = p_eeg
            tc_j = eegf @ lcmv_weights(Lmodel(p_j), Cinv)
            if fus_det:
                err_fus = np.linalg.norm(p_fus - pos[s])
                j = ftree.query(p_fus)[1]
                fus_tc = None
                # fUSI time course at the peak voxel: region-weighted CBV + voxel noise
                wv = np.exp(-((fg[j] - centers) ** 2).sum(1) / (2 * SIG_TOT ** 2))
                fus_tc = cbv @ wv + rng.standard_normal(nfr) * (100.0 / tv[j])
            else:
                err_fus = np.nan; fus_tc = None
            err_joint = np.linalg.norm(p_j - pos[s])
            # EEG + tABI prior (assumed tABI ~5 mm resolution, Allard 2025; only for sources <=40 mm deep
            # with strong currents; earlier notes found physiological sources need 5-22x more signal)
            if reg["depth"][s] <= 40:
                p_tabi = pos[s] + rng.normal(0, 5.0 / np.sqrt(3) * 1.0, 3) * 1.5
                tc_tabi = eegf @ lcmv_weights(Lmodel(p_tabi), Cinv); tabi_ok = 1
            else:
                p_tabi = p_eeg; tc_tabi = tc_eeg; tabi_ok = 0
            # slow metric: envelope in fUSI frames
            def env(x):
                return np.sqrt((x[: nfr * k] ** 2).reshape(nfr, k).mean(1))
            if fus_tc is not None:
                # Wiener-deconvolved fUSI (HRF known) for the slow comparison
                Hf = np.fft.rfft(h, nfr); Yf = np.fft.rfft(fus_tc - fus_tc.mean(), nfr)
                dec = np.fft.irfft(Yf * np.conj(Hf) / (np.abs(Hf) ** 2 + 0.05 * np.abs(Hf).max() ** 2), nfr)
                slow_fus = corr(dec, truth_slow)
                fast_fus = corr(np.interp(np.arange(len(truth_fast)) / FS, tt, fus_tc), truth_fast)
            else:
                slow_fus = np.nan; fast_fus = np.nan
            rows.append(dict(seed=seed, tsnr=tsnr_mode_name, target=NAMES[s], kind=REGIONS[s][3],
                             depth=reg["depth"][s], dual=int(oth >= 0), role="primary" if si == 0 else "secondary",
                             err_eeg=err_eeg, err_fus=err_fus, err_joint=err_joint,
                             err_tabi=np.linalg.norm(p_tabi - pos[s]), tabi_avail=tabi_ok,
                             fus_detect=fus_det, gof=gofs[jbest], joint_used_fus=int(len(jpeaks) > 0),
                             fast_eeg=corr(tc_eeg, truth_fast), fast_fus=fast_fus, fast_joint=corr(tc_j, truth_fast),
                             fast_tabi=corr(tc_tabi, truth_fast),
                             slow_eeg=corr(env(tc_eeg), truth_slow), slow_fus=slow_fus,
                             slow_joint=corr(env(tc_j), truth_slow),
                             beta_pct=beta_r[s], tsnr_vox=float(tsnr_mode(reg["depth"][s:s+1], tsnr_mode_name)[0])))
            if os.environ.get("EXAMPLE") and si == 0:
                sl = slice(int(60 * FS), int(63 * FS))
                np.savez(os.path.join(OUT, f"tc_example_{tsnr_mode_name}_{b}.npz"), err_joint=err_joint, err_eeg=err_eeg, fus_det=fus_det, truth=truth_fast[sl],
                         eeg=tc_eeg[sl], joint=tc_j[sl], fus=np.interp(np.arange(len(truth_fast)) / FS, tt,
                         fus_tc if fus_tc is not None else np.zeros(nfr))[sl], name=NAMES[s],
                         fs=FS, truth_slow=truth_slow, fus_slow=fus_tc if fus_tc is not None else np.zeros(nfr))
    return rows


if __name__ == "__main__":
    import pandas as pd
    rng = np.random.default_rng(1000 + seed)
    trials = make_trials(rng)
    rng.shuffle(trials)
    trials = trials[:int(os.environ.get("NTR", len(trials)))]
    rows = []
    t0 = time.time()
    Bsz = 6
    for i0 in range(0, len(trials), Bsz):
        tr = trials[i0:i0 + Bsz]
        X, evs = run_batch(tr, rng)
        for m in ("contrast_free", "contrast"):
            rows += analyse(X, evs, tr, np.random.default_rng(i0 + 7 * seed + (m == "contrast")), m)
        print(f"seed {seed} batch {i0} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"loc_raw_seed{seed}.csv"), index=False)
