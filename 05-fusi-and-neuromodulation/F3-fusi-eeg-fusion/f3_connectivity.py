"""F3 part B: resting-state functional connectivity from fUSI, and SAINT-style personalised
DLPFC target selection (most anticorrelated with sgACC) vs fixed Beam-F3 target.
SYNTHETIC-NETWORK DEMO.
Pipeline per synthetic subject:
  coupling C (subject-specific sgACC-DLPFC pattern) -> infraslow network state u (linear OU)
  -> Jansen-Rit static transfer f(p0+u) (+ residual fast-firing noise, size measured from full JR)
  -> canonical HRF -> CBV (%) -> + global physiological noise + per-ROI measurement noise (tSNR by depth)
  -> band-pass 0.01-0.1 Hz -> FC.  Truth = noise-free FC from an independent 120-min run.
"""
import os, sys, time, json
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.signal import fftconvolve, butter, sosfiltfilt
from f3_common import *

OUT = os.path.join(WORK, "out"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
reg = build_regions()
depth = reg["depth"]; pos = reg["pos"]

# ---------------------------------------------------------------- 1. JR static transfer + residual
def jr_transfer():
    f = os.path.join(CACHE, "jr_transfer.npz")
    if os.path.exists(f):
        z = np.load(f); return z["p"], z["fr"]
    ps = np.linspace(100, 340, 25)
    C0 = np.zeros((1, N, N))
    frs = []
    for pv in ps:
        JRl = dict(JR); JRl["p0"] = pv; JRl["sig_slow"] = 0.0; JRl["K"] = 0.0
        X, _ = simulate_jr(C0, 12, rng=np.random.default_rng(1), record_every=1, p=JRl)
        frs.append(X[2000:, 0, :, 1].mean())  # mean synaptic drive
    np.savez(f, p=ps, fr=np.array(frs))
    return ps, np.array(frs)

TP, TFR = jr_transfer()
def f_static(pin):
    return np.interp(pin, TP, TFR)

H = hrf(1 / FUS_FS)
def to_cbv(act, dt_in):
    """act (n,B,N) neural activity at dt_in -> CBV-like signal at FUS_FS (unscaled)."""
    k = int(round((1 / FUS_FS) / dt_in))
    n = act.shape[0] // k
    a = act[:n * k].reshape(n, k, *act.shape[1:]).mean(1)
    a = a - a.mean(0)
    return fftconvolve(a, H[:, None, None], axes=0)[:n]

SOS = butter(2, [0.01, 0.1], btype="band", fs=FUS_FS, output="sos")


def validate_slow_vs_full():
    """Full Jansen-Rit (1 kHz) vs fast surrogate f(p0+u), both HRF-filtered, same u."""
    B = 4; T = 300.0
    Cs = np.stack([base_connectivity(np.random.default_rng(100 + b)) for b in range(B)])
    U = simulate_slow(Cs, T, dt=0.001 * 50, rng=np.random.default_rng(7))  # u at 20 Hz
    Uf = np.repeat(U, 50, axis=0)
    X, _ = simulate_jr(Cs, T, rng=np.random.default_rng(8), record_every=1, u_in=lambda t: Uf[t])
    full = to_cbv(X[..., 1], 0.001)
    surr = to_cbv(f_static(JR["p0"] + U), 0.05)
    m = min(len(full), len(surr))
    full, surr = full[60:m], surr[60:m]
    r = np.array([[np.corrcoef(full[:, b, i], surr[:, b, i])[0, 1] for i in range(N)] for b in range(B)])
    resid = (full - surr * (full.std(0) / surr.std(0)))
    frac = (resid.var(0) / full.var(0))
    iu = np.triu_indices(N, 1)
    fcf = np.array([np.corrcoef(sosfiltfilt(SOS, full[:, b], axis=0).T)[iu] for b in range(B)])
    fcs = np.array([np.corrcoef(sosfiltfilt(SOS, surr[:, b], axis=0).T)[iu] for b in range(B)])
    rfc = [np.corrcoef(fcf[b], fcs[b])[0, 1] for b in range(B)]
    return dict(r_timecourse_median=float(np.median(r)), resid_var_frac=float(np.median(frac)),
                fc_match_r=float(np.mean(rfc)))


def bandfc(x):
    """x (n,B,N) -> FC (B,N,N) after 0.01-0.1 Hz band-pass."""
    y = sosfiltfilt(SOS, x, axis=0)
    y = y - y.mean(0); y = y / y.std(0)
    return np.einsum("tbi,tbj->bij", y, y) / len(y)


def run(nsub=200, times=(5, 10, 20, 30), modes=("contrast_free", "contrast", "fmri_ref"), rho=0.9, shared=0.3,
        resid_frac=0.3, seed=0, batch=20):
    rng = np.random.default_rng(seed)
    rows = []
    examples = {}
    iu = np.triu_indices(N, 1)
    for b0 in range(0, nsub, batch):
        B = min(batch, nsub - b0)
        Cs = np.stack([base_connectivity(rng) for _ in range(B)])
        # truth: 120 min noise-free (independent segment)
        Ut = simulate_slow(Cs, 7200, dt=0.1, rng=rng, rho=rho, shared=shared)
        At = f_static(JR["p0"] + Ut)
        cb_t = to_cbv(At, 0.1)
        cb_t = cb_t + np.sqrt(resid_frac) * cb_t.std(0) * fftconvolve(rng.standard_normal(cb_t.shape), H[:, None, None], axes=0)[:len(cb_t)] / np.sqrt((H ** 2).sum())
        FCt = bandfc(cb_t[120:])
        # scan: 30 min
        Tmax = max(times) * 60
        Us = simulate_slow(Cs, Tmax + 60, dt=0.1, rng=rng, rho=rho, shared=shared)
        As = f_static(JR["p0"] + Us)
        cb = to_cbv(As, 0.1)
        cb = cb + np.sqrt(resid_frac) * cb.std(0) * fftconvolve(rng.standard_normal(cb.shape), H[:, None, None], axes=0)[:len(cb)] / np.sqrt((H ** 2).sum())
        cb = cb[120:]   # drop 60 s
        scale = REST_CBV_STD / np.median(cb.std(0))   # -> % CBV
        cb = cb * scale
        n_all = len(cb)
        # global physiological noise (shared), 1.5 % std, slow (OU tau 10 s) + cardiac-aliased white
        g = np.zeros((n_all, B)); a = np.exp(-0.5 / 10)
        for t in range(1, n_all):
            g[t] = a * g[t - 1] + np.sqrt(1 - a * a) * rng.standard_normal(B)
        g = 1.5 * g
        drift = np.linspace(-1, 1, n_all)[:, None, None] * rng.normal(0, 2.0, (1, B, N))  # slow probe/tissue drift
        best = np.array(DLPFC_IDX)[np.argmin(FCt[:, SGACC][:, DLPFC_IDX], axis=1)]
        for mode in modes:
            if mode == "fmri_ref":
                # 3T BOLD reference (assumed): resting BOLD fluct ~1 % (vs 3 % CBV), voxel tSNR ~50 cortex,
                # ~25 at sgACC (susceptibility dropout; Triantafyllou 2005, Ojemann 1997)
                sig_scale = 1.0 / REST_CBV_STD
                tv = np.where(depth > 50, 25.0, 50.0)
            else:
                sig_scale = 1.0
                tv = tsnr_mode(depth, mode)
            noise_sd = 100.0 / (tv * np.sqrt(NEFF_ROI))   # % per frame, ROI average
            meas = cb * sig_scale + (g[..., None] + drift) * sig_scale + rng.standard_normal(cb.shape) * noise_sd
            for T in times:
                n = int(T * 60 * FUS_FS)
                FCe = bandfc(meas[:n])
                pick = np.array(DLPFC_IDX)[np.argmin(FCe[:, SGACC][:, DLPFC_IDX], axis=1)]
                for b in range(B):
                    ft = FCt[b, SGACC]; fe = FCe[b]
                    rows.append(dict(sub=b0 + b, mode=mode, T=T,
                                     fc_r=np.corrcoef(FCt[b][iu], fe[iu])[0, 1],
                                     fc_mae=np.abs(FCt[b][iu] - fe[iu]).mean(),
                                     pick_ok=int(pick[b] == best[b]),
                                     f3_ok=int(F3IDX == best[b]),
                                     frac_pick=ft[pick[b]] / ft[best[b]],
                                     frac_f3=ft[F3IDX] / ft[best[b]],
                                     dist_pick=np.linalg.norm(pos[pick[b]] - pos[best[b]]),
                                     dist_f3=np.linalg.norm(pos[F3IDX] - pos[best[b]]),
                                     fc_best=ft[best[b]], fc_f3=ft[F3IDX], fc_pick=ft[pick[b]]))
                if b0 == 0 and mode in ("contrast_free", "contrast") and T in (5, 20):
                    examples[f"{mode}_{T}"] = FCe[0]
        examples["true"] = FCt[0]; examples["C"] = Cs[0]
        print(f"batch {b0} done", flush=True)
    return rows, examples


if __name__ == "__main__":
    t0 = time.time()
    val = validate_slow_vs_full()
    print("validation", val, time.time() - t0, flush=True)
    json.dump(val, open(os.path.join(OUT, "slow_vs_full_validation.json"), "w"), indent=1)
    rf = min(max(val["resid_var_frac"], 0.05), 1.0)
    import pandas as pd
    rows, ex = run(nsub=200, resid_frac=rf, seed=0)
    df = pd.DataFrame(rows); df["rho"] = 0.9; df["shared"] = 0.3
    np.savez(os.path.join(OUT, "fc_examples.npz"), **ex)
    # sensitivity: coupling strength and shared-input fraction (fewer subjects)
    for rho, sh in ((0.8, 0.3), (0.95, 0.3), (0.9, 0.0), (0.9, 0.5)):
        r2, _ = run(nsub=100, times=(10, 20), modes=("contrast_free", "contrast"), rho=rho, shared=sh,
                    resid_frac=rf, seed=int(rho * 100 + sh * 10))
        d2 = pd.DataFrame(r2); d2["rho"] = rho; d2["shared"] = sh
        df = pd.concat([df, d2])
    df.to_csv(os.path.join(OUT, "fc_montecarlo_raw.csv"), index=False)
    print("total", time.time() - t0)
