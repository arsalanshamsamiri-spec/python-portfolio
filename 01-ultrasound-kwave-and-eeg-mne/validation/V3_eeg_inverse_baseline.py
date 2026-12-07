"""V3: the baseline judges will ask for. How well does STANDARD EEG source imaging
(MNE, dSPM, sLORETA, eLORETA) localise the same kind of source tABI is aimed at?
4-layer sphere head (as Day 2), a 5 mm-sigma patch of radially oriented dipoles at the Oz
cortex scaled to 3.9 uV at Oz (the Day 11 SSVEP source), 64 and 256 electrodes.
Two cases: (a) inverse uses the true head model; (b) realistic model error (skull
conductivity in the inverse 0.010 S/m vs 0.004 true; electrode positions jittered 5 mm).
Metrics over 15 noise draws: peak localisation error (mm), and the blur: the
spatial extent (mm) of the region above half the map's peak."""
import json, numpy as np, mne, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
mne.set_log_level("ERROR"); rng = np.random.default_rng(0)
HERE = Path(__file__).resolve().parent

def montage_info(n):
    if n == 64:
        m = mne.channels.make_standard_montage("standard_1005")
        names = [c for c in mne.channels.make_standard_montage("biosemi64").ch_names]
        m = mne.channels.make_standard_montage("biosemi64")
    else:
        m = mne.channels.make_standard_montage("GSN-HydroCel-256")
    info = mne.create_info(m.ch_names, 1000.0, "eeg"); info.set_montage(m)
    return info

def sphere_for(info, skull):
    return mne.make_sphere_model(r0="auto", head_radius="auto", info=info,
                                 relative_radii=(0.90, 0.92, 0.97, 1.0), sigmas=(0.33, 1.0, skull, 0.33))

rows = []
for nel in (64, 256):
    info = montage_info(nel)
    sph_true = sphere_for(info, 0.004)
    r0 = sph_true["r0"]; R = sph_true.radius
    src = mne.setup_volume_source_space(sphere=(r0[0], r0[1], r0[2], 0.9 * R * 0.97), pos=5.0, exclude=20.0)
    fwd_true = mne.make_forward_solution(info, None, src, sph_true, eeg=True, meg=False)
    fwd_true_fixed = fwd_true
    G = fwd_true["sol"]["data"]                 # (n_ch, 3*n_src) free orientation
    pts = fwd_true["source_rr"]
    # true source: Oz cortex patch, 65 mm behind the centre (Day 2), sigma 5 mm, radial
    c_true = r0 + np.array([0, -0.065, 0.01])
    d = np.linalg.norm(pts - c_true, axis=1); w = np.exp(-d**2 / (2 * 0.005**2)); w[d > 0.015] = 0
    ori = (pts - r0) / np.linalg.norm(pts - r0, axis=1)[:, None]
    q = (w[:, None] * ori).ravel()
    v = G @ q
    # scale to 3.9 uV at the electrode nearest Oz
    epos = np.array([info["chs"][i]["loc"][:3] for i in range(len(info.ch_names))])
    oz = np.argmin(np.linalg.norm(epos - (r0 + np.array([0, -R, 0.01])), axis=1))
    v = v * (3.9e-6 / abs(v[oz]))
    for case in ("true model", "model error"):
        if case == "true model":
            fwd_inv = fwd_true
        else:
            info_j = info.copy()
            for ch in info_j["chs"]:
                p = ch["loc"][:3].copy(); p += rng.normal(0, 0.005 / np.sqrt(3), 3); p = r0 + (p - r0) * np.linalg.norm(ch["loc"][:3] - r0) / np.linalg.norm(p - r0)
                ch["loc"][:3] = p
            fwd_inv = mne.make_forward_solution(info_j, None, src, sphere_for(info, 0.010), eeg=True, meg=False)
            fwd_inv["info"] = info  # same channel names
        for snr in (3, 10, 30):
            sigma = np.sqrt(np.mean((v - v.mean())**2)) / snr      # white sensor noise giving this SNR
            noise_cov = mne.Covariance(np.eye(len(v)) * sigma**2, info.ch_names, [], [], nfree=1000)
            inv = mne.minimum_norm.make_inverse_operator(info, fwd_inv, noise_cov, loose=1.0, depth=0.8)
            for method in ("MNE", "dSPM", "sLORETA", "eLORETA"):
                errs, exts = [], []
                for k in range(15):
                    y = v + rng.normal(0, sigma, len(v))
                    ev = mne.EvokedArray(y[:, None], info, tmin=0.0, nave=1); ev.set_eeg_reference("average", projection=True)
                    stc = mne.minimum_norm.apply_inverse(ev, inv, lambda2=1.0 / snr**2, method=method, pick_ori=None)
                    a = np.abs(stc.data[:, 0]); pk = np.argmax(a)
                    errs.append(np.linalg.norm(pts[pk] - c_true) * 1e3)
                    hi = pts[a >= 0.5 * a[pk]]
                    exts.append(float(np.max(np.linalg.norm(hi - pts[pk], axis=1)) * 2e3) if len(hi) > 1 else 5.0)
                row = dict(electrodes=nel, case=case, snr=snr, method=method, loc_err_median_mm=float(np.median(errs)),
                           loc_err_p90_mm=float(np.percentile(errs, 90)), blur_extent_median_mm=float(np.median(exts)))
                rows.append(row); print(json.dumps(row), flush=True)
json.dump(rows, open(HERE / "results" / "V3_eeg_inverse_baseline.json", "w"), indent=1)
# figure: localisation error vs SNR, tABI line from Day 11
import pandas as pd
df = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, case in zip(axs, ("true model", "model error")):
    for (nel, m), g in df[df.case == case].groupby(["electrodes", "method"]):
        ax.plot(g.snr, g.loc_err_median_mm, "o-", label=f"{m}, {nel} el.")
    ax.plot([3, 5, 10, 20], [4.14, 3.5, 3.5, 3.5], "k*-", ms=12, lw=2.5, label="tABI 300 kHz (Day 11)")
    ax.set_xscale("log"); ax.set_xlabel("SNR"); ax.set_ylabel("median localisation error (mm)"); ax.set_title(f"EEG inverse, {case}")
    ax.legend(fontsize=7)
fig.suptitle("V3: standard EEG source imaging vs tABI on the same occipital source (graph created with Python/matplotlib)")
fig.tight_layout(); fig.savefig(HERE / "results" / "V3_eeg_inverse_baseline.png", dpi=120)
