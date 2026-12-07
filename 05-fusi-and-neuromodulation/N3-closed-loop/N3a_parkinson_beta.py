"""
N3a: closed-loop (adaptive) Parkinson's beta-burst stimulation with the SONIC-EEG helmet.

Model: STN-GPe firing-rate loop of Nevado-Holgado et al. 2010 (J Neurosci 30:12340).
  tau_S S' = F_S(w_CS*C - w_GS*G(t-T_GS)) - S
  tau_G G' = F_G(w_SG*S(t-T_SG) - w_GG*G(t-T_GG) - Str) - G
  with their parkinsonian weights (w_SG 4.87, w_GS 1.33, w_CS 2.42, w_GG 0.53, C 172.18, Str 8.46),
  tau_S 12.8 ms, tau_G 20 ms, delays 6/6/4 ms. Oscillates at ~17 Hz (beta), as in the paper.
Bursts: the loop gain k(t) multiplies w_SG and w_GS. It sits just below the Hopf point and an
  Ornstein-Uhlenbeck fluctuation (tau 0.25 s) pushes it across, giving intermittent beta bursts
  like those in patient STN LFPs (Tinkhauser 2017). Input noise added to the cortical drive.
Stimulation (LIFU or TI): modelled as a drop in loop gain, k -> k - delta, reached with a 50 ms
  time constant (ASSUMPTION). delta is swept (0.03 / 0.06 / 0.10). There is no published LIFU
  effect size on human STN beta; delta is calibrated against what continuous stimulation does to
  beta power in the model, and the paper DBS figure is the comparison (DBS lowers STN beta power,
  Kuhn 2008; Little 2013).
Detection:
  * "LFP (implant)": beta envelope of the STN rate itself, the best case (like aDBS with an implant).
  * "EEG proxy": STN beta is NOT visible on scalp EEG. The proxy is sensorimotor-cortex beta, which
    is only partly coherent with STN (cortico-STN beta coherence, Litvak 2011). Proxy = g*STN beta
    (20 ms lag) + independent cortical beta bursts + pink noise. g sets the STN-EEG beta coherence
    (swept 0.05-0.6). Default coherence ~0.2.
Controller (Little 2013 style): beta band-pass 13-30 Hz (causal Butterworth), envelope smoothed
  200 ms, threshold = 75th percentile of a stimulation-free calibration run; stim ON while above
  threshold, minimum ON 100 ms; processed in 10 ms blocks.
Conditions: off, continuous, adaptive-LFP, adaptive-EEG, random (same ON time as adaptive-EEG).
All conditions share the same noise (common random numbers) so differences are due to the control.

Run: python N3a_parkinson_beta.py  (about 6-10 min on one core)
"""
import time
import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi, filtfilt, hilbert, welch, coherence, sosfilt, sosfilt_zi, sosfiltfilt
import n3_common as N

plt = N.style()
OUT = "N3a"
DT = 0.5e-3; FS = 1 / DT
TS, TG = 12.8e-3, 20e-3
MS, BS, MG, BG = 300., 17., 400., 75.
TSG, TGS, TGG = 12, 12, 8                 # 6, 6, 4 ms in steps
WCS, WSG, WGS, WGG, CC, STR = 2.42, 4.87, 1.33, 0.53, 172.18, 8.46
K0, K_SD, K_TAU = 0.915, 0.055, 0.25     # loop-gain baseline, OU sd, OU tau (s)
IN_SD = 4.0                               # cortical input noise (spikes/s units)
STIM_TAU = 0.05
BLOCK = 20                                # 10 ms blocks
import os
T_SIM = float(os.environ.get("T_SIM", 240.0))
SMOOTH_S = 0.2
MIN_ON_S = 0.1


def F(x, M, B):
    return M / (1 + (M - B) / B * np.exp(-4 * x / M))


def make_noise(seed, T):
    rng = np.random.default_rng(seed)
    n = int(T / DT)
    a = np.exp(-DT / K_TAU)
    e = rng.normal(0, K_SD * np.sqrt(1 - a * a), n)
    ou = lfilter([1], [1, -a], e)
    inp = rng.normal(0, IN_SD, n)
    # independent cortical beta (bursty) + pink noise for the EEG proxy, generated at FS
    w = rng.normal(0, 1, n)
    sos_b = butter(4, [15, 25], "bandpass", fs=FS, output="sos")
    cb = sosfilt(sos_b, w)
    env = lfilter([1 - np.exp(-DT / 0.3)], [1, -np.exp(-DT / 0.3)], np.abs(rng.normal(0, 1, n)))
    cb *= (env > np.percentile(env, 70)) * 1.0 + 0.3
    cb /= cb.std()
    pink = np.cumsum(rng.normal(0, 1, n)); pink -= lfilter([0.002], [1, -0.998], pink); pink /= pink.std()
    return ou, inp, cb, pink


class Detector:
    """Causal beta envelope, block-processed."""
    def __init__(self, n, thr=None):
        self.sos = butter(3, [13, 30], "bandpass", fs=FS, output="sos")
        self.zi = np.repeat(sosfilt_zi(self.sos)[:, None, :], n, axis=1)  # (sections, n, 2)
        self.a = np.exp(-BLOCK * DT / SMOOTH_S)
        self.env = np.zeros(n)
        self.thr = thr

    def step(self, block):  # block: (n, BLOCK)
        y, self.zi = sosfilt(self.sos, block, axis=1, zi=self.zi)
        p = np.sqrt(np.mean(y ** 2, axis=1))
        self.env = self.a * self.env + (1 - self.a) * p
        return self.env


def simulate(T, seed, modes, delta, g_eeg, thr_lfp=None, thr_eeg=None, rand_duty=None, rec=False):
    """modes: list of 'off','cont','alfp','aeeg','rand'. Returns dict of arrays."""
    ou, inp, cb, pink = make_noise(seed, T)
    n = int(T / DT); m = len(modes)
    S = np.full((m, n), 30.0); G = np.full((m, n), 60.0)
    u = np.zeros((m, n // BLOCK + 1)); stim_eff = np.zeros(m)
    eeg = np.zeros((m, n))
    det_l = Detector(m, thr_lfp); det_e = Detector(m, thr_eeg)
    env_l = np.zeros((m, n // BLOCK + 1)); env_e = np.zeros_like(env_l)
    on = np.zeros(m, bool); on_since = np.zeros(m)
    rng = np.random.default_rng(seed + 999)
    cont = np.array([md == "cont" for md in modes])
    a_st = np.exp(-DT / STIM_TAU)
    lag = int(0.02 / DT)
    # STN beta component for the EEG proxy needs a running causal beta filter of S
    sos_b = butter(3, [13, 30], "bandpass", fs=FS, output="sos")
    zi_b = np.repeat(sosfilt_zi(sos_b)[:, None, :], m, axis=1)
    sbeta = np.zeros((m, n))
    rand_state = False
    for i in range(30, n - 1):
        k = K0 + ou[i] - delta * stim_eff
        S[:, i + 1] = S[:, i] + DT / TS * (F(WCS * CC + inp[i] - k * WGS * G[:, i - TGS], MS, BS) - S[:, i])
        G[:, i + 1] = G[:, i] + DT / TG * (F(k * WSG * S[:, i - TSG] - WGG * G[:, i - TGG] - STR, MG, BG) - G[:, i])
        b = (i + 1) // BLOCK
        stim_eff = a_st * stim_eff + (1 - a_st) * u[:, b]
        if (i + 1) % BLOCK == 0 and i + 1 >= BLOCK:
            sl = slice(i + 1 - BLOCK, i + 1)
            yb, zi_b = sosfilt(sos_b, S[:, sl], axis=1, zi=zi_b)
            sbeta[:, sl] = yb
            src = sbeta[:, max(0, sl.start - lag):sl.stop - lag] if sl.start - lag >= 0 else np.zeros((m, BLOCK))
            eeg[:, sl] = g_eeg * src / 8.0 + cb[sl] + 0.7 * pink[sl]
            el = det_l.step(S[:, sl]); ee = det_e.step(eeg[:, sl])
            env_l[:, b] = el; env_e[:, b] = ee
            t = (i + 1) * DT
            nu = np.zeros(m)
            for j, md in enumerate(modes):
                if md == "cont":
                    nu[j] = 1
                elif md in ("alfp", "aeeg"):
                    env, thr = (el[j], thr_lfp) if md == "alfp" else (ee[j], thr_eeg)
                    if env > thr:
                        if not on[j]:
                            on_since[j] = t
                        on[j] = True
                    elif on[j] and t - on_since[j] >= MIN_ON_S:
                        on[j] = False
                    nu[j] = on[j]
                elif md == "rand":
                    # random ON/OFF with the same duty and similar epoch lengths (~0.3 s)
                    if rng.random() < 0.01 / 0.3:
                        rand_state = rng.random() < rand_duty
                    nu[j] = rand_state
            if b + 1 < u.shape[1]:
                u[:, b + 1] = nu
    out = dict(S=S, eeg=eeg, u=u, env_l=env_l, env_e=env_e, sbeta=sbeta)
    return out


def beta_env_true(S):
    sos = butter(3, [13, 30], "bandpass", fs=FS, output="sos")
    y = sosfiltfilt(sos, S - S.mean(axis=-1, keepdims=True), axis=-1)
    return np.abs(hilbert(y, axis=-1))


def bursts(env, thr):
    above = env > thr
    d = np.diff(np.concatenate([[0], above.astype(int), [0]]))
    st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
    return st, en, (en - st) * DT


def metrics(S, u, thr_true, skip_s=5.0):
    i0 = int(skip_s / DT)
    env = beta_env_true(S[i0:])
    st, en, dur = bursts(env, thr_true)
    dur = dur[dur >= 0.1] if len(dur) else dur   # ignore sub-100 ms crossings (Tinkhauser 2017)
    long_frac = np.sum(dur[dur > 0.4]) / ((len(S) - i0) * DT)
    f, P = welch(S[i0:] - S[i0:].mean(), fs=FS, nperseg=4096)
    bp = P[(f >= 13) & (f <= 30)].sum()
    uu = u[int(skip_s / (BLOCK * DT)):]
    on = uu.mean()
    T = N.skull_temp_fast(uu, BLOCK * DT, 3.0)
    return dict(mean_burst_ms=1e3 * dur.mean() if len(dur) else 0, n_bursts_per_s=len(dur) / ((len(S) - i0) * DT),
                long_burst_time_frac=long_frac, beta_power=bp, stim_on_frac=on, peak_skull_dT_C=T.max())


def main():
    t0 = time.time()
    rows = []
    # ---- calibration (no stim): thresholds for LFP and EEG, coherence check
    g_list = {0.05: None, 0.1: None, 0.2: None, 0.3: None, 0.45: None, 0.6: None}
    g_vals = [0.3, 0.6, 1.0, 1.6, 2.6, 4.5]
    cal = simulate(80.0, 11, ["off"], 0.0, 0.0)
    # Recompute EEG offline for several g from one run (EEG does not feed back in 'off')
    ou, inp, cb, pink = make_noise(11, 80.0)
    S0 = cal["S"][0]
    sos_b = butter(3, [13, 30], "bandpass", fs=FS, output="sos")
    sb = sosfilt(sos_b, S0); lag = int(0.02 / DT)
    sb_l = np.concatenate([np.zeros(lag), sb[:-lag]])
    i0 = int(5 / DT)
    coh_map = {}
    for g in np.linspace(0, 8, 33):
        e = g * sb_l / 8.0 + cb + 0.7 * pink
        f, C = coherence(S0[i0:], e[i0:], fs=FS, nperseg=2048)
        coh_map[g] = C[(f >= 13) & (f <= 30)].mean()
    gs = np.array(list(coh_map)); cs = np.array(list(coh_map.values()))
    def g_for(coh):
        return float(np.interp(coh, cs, gs))
    print("coherence map", {round(k, 2): round(v, 3) for k, v in list(coh_map.items())[::4]})
    env_true0 = beta_env_true(S0[i0:])
    thr_true = np.percentile(env_true0, 75)
    thr_lfp = np.percentile(cal["env_l"][0, 500:], 75)
    f, P = welch(S0[i0:] - S0[i0:].mean(), fs=FS, nperseg=8192)
    fpk = f[(f > 5)][np.argmax(P[f > 5])]
    print(f"peak frequency {fpk:.1f} Hz; true-beta threshold {thr_true:.2f}")

    # ---- detection quality vs coherence (no stim; per-10 ms window ROC for 'in a burst now')
    blk_true = env_true0[: (len(env_true0) // BLOCK) * BLOCK].reshape(-1, BLOCK).mean(1) > thr_true
    from sklearn.metrics import roc_auc_score, roc_curve
    roc = {}
    det = Detector(1)
    envl = []
    for j in range(0, len(S0) // BLOCK):
        envl.append(det.step(S0[None, j * BLOCK:(j + 1) * BLOCK])[0])
    envl = np.array(envl)[i0 // BLOCK:][: len(blk_true)]
    roc["LFP (implant)"] = roc_curve(blk_true, envl); auc_l = roc_auc_score(blk_true, envl)
    auc_rows = [dict(scenario="PD", detector="LFP beta envelope (implant, best case)", coherence=1.0, auc=round(auc_l, 3))]
    for coh in [0.05, 0.1, 0.2, 0.3, 0.45, 0.6]:
        g = g_for(coh)
        e = g * sb_l / 8.0 + cb + 0.7 * pink
        det = Detector(1); ee = []
        for j in range(0, len(e) // BLOCK):
            ee.append(det.step(e[None, j * BLOCK:(j + 1) * BLOCK])[0])
        ee = np.array(ee)[i0 // BLOCK:][: len(blk_true)]
        a = roc_auc_score(blk_true, ee)
        auc_rows.append(dict(scenario="PD", detector="scalp EEG cortical-beta proxy", coherence=coh, auc=round(a, 3)))
        if coh in (0.1, 0.2, 0.45):
            roc[f"EEG proxy, coherence {coh}"] = roc_curve(blk_true, ee)
        print(f"coherence {coh}: g={g:.2f} AUC={a:.3f}")
    N.write_csv(N.RES / "N3a_pd_detector_auc.csv", auc_rows)

    # ---- closed-loop runs
    coh_default = 0.2; g_def = g_for(coh_default)
    thr_eeg = None
    # EEG threshold from calibration with g_def
    e = g_def * sb_l / 8.0 + cb + 0.7 * pink
    det = Detector(1); ee = []
    for j in range(0, len(e) // BLOCK):
        ee.append(det.step(e[None, j * BLOCK:(j + 1) * BLOCK])[0])
    thr_eeg = np.percentile(np.array(ee)[500:], 75)

    results = {}
    example = None
    for delta in [0.03, 0.06, 0.10]:
        for seed in [101, 202, 303]:
            modes = ["off", "cont", "alfp", "aeeg"]
            r = simulate(T_SIM, seed, modes, delta, g_def, thr_lfp, thr_eeg)
            duty = r["u"][3].mean()
            r2 = simulate(T_SIM, seed, ["rand"], delta, g_def, rand_duty=duty)
            for j, md in enumerate(modes + ["rand"]):
                S = r["S"][j] if j < 4 else r2["S"][0]
                u = r["u"][j] if j < 4 else r2["u"][0]
                mtr = metrics(S, u, thr_true)
                mtr.update(delta=delta, seed=seed, mode=md)
                rows.append(mtr)
            if delta == 0.06 and seed == 101:
                example = (r, thr_lfp, thr_eeg)
            print(f"delta {delta} seed {seed} done {time.time() - t0:.0f}s")
    N.write_csv(N.RES / "N3a_pd_runs.csv", rows)

    # ---- summary
    names = {"off": "No stim", "cont": "Continuous", "alfp": "Adaptive (LFP, implant)", "aeeg": "Adaptive (EEG proxy)", "rand": "Random, same ON time"}
    summ = []
    for delta in [0.03, 0.06, 0.10]:
        base = [r for r in rows if r["delta"] == delta and r["mode"] == "off"]
        bl = np.mean([r["long_burst_time_frac"] for r in base]); bm = np.mean([r["mean_burst_ms"] for r in base])
        bp = np.mean([r["beta_power"] for r in base])
        for md in names:
            rr = [r for r in rows if r["delta"] == delta and r["mode"] == md]
            summ.append(dict(scenario="PD beta", delta=delta, mode=names[md],
                             mean_burst_ms=round(np.mean([r["mean_burst_ms"] for r in rr]), 1),
                             mean_burst_change_pct=round(100 * (np.mean([r["mean_burst_ms"] for r in rr]) / bm - 1), 1),
                             long_burst_time_pct=round(100 * np.mean([r["long_burst_time_frac"] for r in rr]), 2),
                             long_burst_change_pct=round(100 * (np.mean([r["long_burst_time_frac"] for r in rr]) / bl - 1), 1),
                             beta_power_change_pct=round(100 * (np.mean([r["beta_power"] for r in rr]) / bp - 1), 1),
                             stim_on_pct=round(100 * np.mean([r["stim_on_frac"] for r in rr]), 1),
                             peak_skull_dT_C=round(np.mean([r["peak_skull_dT_C"] for r in rr]), 2)))
    N.write_csv(N.RES / "N3a_pd_summary.csv", summ)
    for s in summ:
        print(s)

    # ---- figures
    r, tl, te = example
    t = np.arange(r["S"].shape[1]) * DT
    sl = (t >= 60) & (t < 66)
    tb = np.arange(r["u"].shape[1]) * BLOCK * DT
    slb = (tb >= 60) & (tb < 66)
    fig, axs = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    axs[0].plot(t[sl], r["S"][0][sl], color=N.C_OFF, lw=0.7)
    envt = beta_env_true(r["S"][0])
    axs[0].plot(t[sl], r["S"][0][sl].mean() + envt[sl], color="k", lw=1)
    axs[0].axhline(r["S"][0][sl].mean() + thr_true, color="k", ls=":", lw=0.8)
    axs[0].set_ylabel("STN rate\n(spikes/s)"); axs[0].set_title("No stimulation: STN beta bursts (true envelope, dotted = 75th percentile)")
    axs[1].plot(t[sl], r["eeg"][3][sl], color=N.C_EEG, lw=0.6)
    axs[1].set_ylabel("EEG proxy\n(a.u.)"); axs[1].set_title("Scalp EEG proxy (sensorimotor beta, STN coherence ~0.2)")
    axs[2].plot(tb[slb], r["env_e"][3][slb], color=N.C_EEG, label="EEG beta envelope")
    axs[2].axhline(te, color=N.C_EEG, ls=":")
    axs[2].fill_between(tb[slb], 0, r["u"][3][slb] * r["env_e"][3][slb].max(), color=N.C_ADAPT, alpha=0.25, step="post", label="helmet ON")
    axs[2].set_ylabel("envelope"); axs[2].legend(loc="upper right", fontsize=9)
    axs[2].set_title(f"Adaptive (EEG proxy): ON only when beta is high ({100 * r['u'][3].mean():.0f}% of the time)")
    axs[3].plot(t[sl], r["S"][3][sl], color=N.C_ADAPT, lw=0.7, label="adaptive (EEG)")
    axs[3].plot(t[sl], r["S"][1][sl] + 0, color=N.C_CONT, lw=0.5, alpha=0.6, label="continuous")
    axs[3].set_ylabel("STN rate\n(spikes/s)"); axs[3].set_xlabel("time (s)"); axs[3].legend(loc="upper right", fontsize=9)
    axs[3].set_title("STN with stimulation (loop gain drop 0.06)")
    fig.tight_layout(); fig.savefig(N.FIG / "N3a_pd_timetrace.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for lab, (fp, tp, _) in roc.items():
        ax.plot(fp, tp, label=lab, lw=1.8 if "LFP" in lab else 1.3)
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("false positive rate (10 ms windows)"); ax.set_ylabel("true positive rate")
    ax.set_title("Detecting 'STN beta burst now'\nimplant LFP vs scalp EEG proxy"); ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(N.FIG / "N3a_pd_roc.png"); plt.close(fig)

    s6 = [s for s in summ if s["delta"] == 0.06]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    cols = [N.C_OFF, N.C_CONT, N.C_ADAPT, N.C_EEG, N.C_RAND]
    labs = ["No stim", "Continuous", "Adaptive\nLFP", "Adaptive\nEEG", "Random\nsame ON"]
    for ax, key, yl in zip(axs, ["long_burst_time_pct", "mean_burst_ms", "stim_on_pct"],
                           ["time in long (>400 ms) bursts (%)", "mean burst duration (ms)", "stimulation ON time (%)"]):
        vals = [s[key] for s in s6]
        ax.bar(labs, vals, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0f}" if v > 5 else f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel(yl); ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Parkinson's model: continuous vs adaptive stimulation (loop-gain drop 0.06, 3 seeds x 240 s)")
    fig.tight_layout(); fig.savefig(N.FIG / "N3a_pd_bars.png"); plt.close(fig)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
