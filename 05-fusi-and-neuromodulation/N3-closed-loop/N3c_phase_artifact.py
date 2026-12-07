"""
N3c: phase-locked closed-loop stimulation with the helmet, WITH the helmet's own ultrasound
artifact on the EEG, and what it takes to remove it.

Part A, the ultrasound artifact (500 kHz, pulsed at PRF 1 kHz, 36% duty; Legon 2014 protocol).
  The 500 kHz carrier itself is far above the EEG band and is removed by the amplifier's
  anti-alias filter. What leaks into the EEG band is:
  (a) electrical pickup demodulated by amplifier input nonlinearity: a rectangular pulse during
      every tone burst (amplitude A_e, ASSUMPTION 1 mV, swept). Its MEAN (duty x A_e) follows the
      train envelope, so it is in the EEG band and no low-pass or notch can remove it.
  (b) mechanical / electrode-gel response to radiation force: slow (tau 30 ms) step during
      each train, A_m = 50 uV (ASSUMPTION, swept).
  (c) auditory evoked potential from the audible PRF (Braun 2020; Johnstone 2021): N1/P2,
      3 uV at 100/180 ms. This is real brain activity, not removable by signal processing; the
      fix is masking noise or a ramped pulse envelope.
  Each train varies +-10% (electrical) and +-20% (mechanical) in size.
  Chain: simulate at 20 kHz, 8th-order anti-alias at 400 Hz, decimate to 1 kHz.
  Mitigations: M0 none, M1 filters only (0.5 Hz high-pass), M2 blanking at 20 kHz (gate the
  samples during each tone burst + 0.25 ms, using the helmet's own trigger, linear interpolation),
  M3 template subtraction (template = mean of 50 calibration trains fired at random times),
  M4 blanking + template.
Part B, phase-locked triggering:
  * alpha (mu) phase, Zrenner 2018 style: fire at the alpha trough. Estimator: last 500 ms,
    zero-phase FIR band-pass 8-13 Hz, drop 64 ms edges, AR(30) Yule-Walker forward prediction,
    phase of the predicted signal (Zrenner 2018 / Zrenner 2020 "ETP"-class algorithm).
  * slow-wave up-state, Ngo 2013 style: (i) Ngo threshold method (negative peak below an adaptive
    threshold, then fixed delay to the up-state), (ii) AR prediction on a 2 s window at 100 Hz.
  Ground truth phase: zero-phase filtered artifact-free EEG + Hilbert (offline).
  Signal: narrow-band oscillation (complex Ornstein-Uhlenbeck, 1.5 Hz bandwidth) on pink noise;
  SNR = oscillation band power / pink band power (1, 3, 10).
  Each condition runs the full loop: estimate -> schedule trigger after the loop latency ->
  the helmet fires a train -> that train's residual artifact is in the EEG for later estimates.

Run: python N3c_phase_artifact.py  (~8-12 min)
"""
import time
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, firwin, filtfilt, hilbert, resample_poly, lfilter
from scipy.linalg import solve_toeplitz
import n3_common as N

plt = N.style()
FS = 1000; FSR = 20000
PRF = 1000.0; DUTY = 0.36
NGO_DELAY_S = 0.5   # Ngo 2013 timed clicks to the up-state after the negative peak; 0.5 s ~ half a 1 Hz cycle
LATENCY_MS = N.ADC_BLOCK_MS + N.TRANSFER_MS + N.COMPUTE_MS + N.STEER_TABLE_MS + N.ACOUSTIC_TOF_MS


# ---------------- signals ----------------
def oscillation(T, f0, bw, seed, fs=FS):
    rng = np.random.default_rng(seed)
    n = int(T * fs); dt = 1 / fs
    g = np.pi * bw
    lam = np.exp((-g + 2j * np.pi * f0) * dt)
    e = (rng.normal(0, 1, n) + 1j * rng.normal(0, 1, n))
    z = lfilter([1], [1, -lam], e)
    x = z.real
    return x / x.std()


def pink(T, seed, fs=FS):
    rng = np.random.default_rng(seed)
    n = int(T * fs)
    X = np.fft.rfft(rng.normal(0, 1, n)); f = np.fft.rfftfreq(n, 1 / fs); f[0] = f[1]
    x = np.fft.irfft(X / np.sqrt(f), n)
    return x / x.std()


def make_eeg(kind, T, snr, seed):
    if kind == "alpha":
        f0, bw, band = 10.0, 1.5, (8, 13)
    else:
        f0, bw, band = 0.8, 0.3, (0.5, 2.0)
    osc = oscillation(T, f0, bw, seed)
    pn = pink(T, seed + 1)
    sos = butter(4, band, "bandpass", fs=FS, output="sos")
    po = np.var(sosfiltfilt(sos, osc)); pp = np.var(sosfiltfilt(sos, pn))
    amp = 20.0 if kind == "alpha" else 60.0          # uV scale of the oscillation
    x = amp * osc + amp * np.sqrt(po / (pp * snr)) * pn
    return x, band


# ---------------- artifact kernels ----------------
def train_raw(train_ms, Ae=1.0e3, Am=50.0, fsr=FSR, pad_ms=400):
    """One train at 20 kHz: electrical (uV) and mechanical (uV) parts separately, plus the pulse mask."""
    n = int((train_ms + pad_ms) * 1e-3 * fsr) + int(0.05 * fsr)
    t = np.arange(n) / fsr - 0.05            # 50 ms before the train
    on = (t >= 0) & (t < train_ms * 1e-3) & (((t * PRF) % 1.0) < DUTY)
    elec = lfilter([1 - np.exp(-1 / (20e-6 * fsr))], [1, -np.exp(-1 / (20e-6 * fsr))], on * Ae)
    mech_in = ((t >= 0) & (t < train_ms * 1e-3)).astype(float)
    mech = lfilter([1 - np.exp(-1 / (0.03 * fsr))], [1, -np.exp(-1 / (0.03 * fsr))], mech_in) * Am
    mask = np.convolve(on.astype(float), np.ones(int(0.25e-3 * fsr) + 1), "full")[:n] > 0
    return t, elec, mech, mask


SOS_AA = butter(8, 400, "lowpass", fs=FSR, output="sos")


def chain(x20, mask=None, blank=False):
    y = x20.copy()
    if blank:
        idx = np.arange(len(y)); good = ~mask
        y[mask] = np.interp(idx[mask], idx[good], y[good])
    y = sosfilt(SOS_AA, y)
    return y[::FSR // FS]


def kernels(train_ms):
    """Residual artifact after the amplifier chain at 1 kHz, for blank / no-blank, per component."""
    t, e, m, mask = train_raw(train_ms)
    k = {}
    for bl in (False, True):
        k[("elec", bl)] = chain(e, mask, bl)
        k[("mech", bl)] = chain(m, mask, bl)
    t1 = t[::FSR // FS]
    return t1, k


def aep(n, fs=FS, amp=3.0):
    t = np.arange(n) / fs
    return amp * (-np.exp(-((t - 0.10) / 0.025) ** 2) + np.exp(-((t - 0.18) / 0.035) ** 2))


# ---------------- phase estimators ----------------
def ar_coeffs(x, p):
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + p] / len(x)
    return solve_toeplitz(r[:p], r[1:p + 1])


def ar_predict(x, a, nfwd):
    from scipy.signal import lfiltic
    den = np.concatenate([[1.0], -a])
    zi = lfiltic([1.0], den, x[::-1][:len(a)])
    out, _ = lfilter([1.0], den, np.zeros(nfwd), zi=zi)
    return out


class ETP:
    """Zrenner-style: window, zero-phase FIR band-pass, cut edges, AR forward predict, Hilbert."""
    def __init__(self, band, fs, win_s, edge_s, order, fwd_s):
        self.fs = fs; self.win = int(win_s * fs); self.edge = int(edge_s * fs); self.order = order
        self.fwd = int(fwd_s * fs)
        ntap = int(0.128 * fs) if band[0] > 3 else int(1.0 * fs)
        self.h = firwin(ntap | 1, band, pass_zero=False, fs=fs)

    def predict(self, seg):
        y = filtfilt(self.h, [1.0], seg - seg.mean(), padlen=min(len(seg) - 1, 3 * len(self.h)))
        y = y[self.edge:-self.edge]
        a = ar_coeffs(y, self.order)
        nf = self.edge + self.fwd
        fut = ar_predict(y, a, nf)
        full = np.concatenate([y, fut])
        ph = np.angle(hilbert(full))
        return ph[len(y) - 1 + self.edge:]          # phase from "now" forward (index 0 = now)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def run_loop(kind, snr, mit, seed, T=150.0, refractory=1.0, train_ms=50, Ae=1e3, Am=50.0, aep_amp=3.0,
             method="etp", second_click=False):
    """Closed-loop: returns phase errors (deg) at fire times, n triggers, and traces for plotting."""
    x, band = make_eeg(kind, T, snr, seed)
    n = len(x)
    rng = np.random.default_rng(seed + 5)
    target = np.pi if kind == "alpha" else 0.0
    sos_gt = butter(4, band, "bandpass", fs=FS, output="sos")
    ph_true = np.angle(hilbert(sosfiltfilt(sos_gt, x)))
    t1, K = kernels(train_ms)
    i_on = int(np.argmin(np.abs(t1)))
    blank = mit in ("M2", "M4")
    ke, km = K[("elec", blank)], K[("mech", blank)]
    templ = None
    if mit in ("M3", "M4"):
        # calibration: 50 trains at random times on a separate stretch of EEG
        xc, _ = make_eeg(kind, 60.0, snr, seed + 77)
        epochs = []
        for j in range(50):
            s = rng.integers(200, len(xc) - len(ke) - 10)
            e = xc[s:s + len(ke)].copy() + ke * rng.normal(1, 0.1) + km * rng.normal(1, 0.2)
            e[i_on:] += aep(len(ke) - i_on, amp=aep_amp)
            epochs.append(e - e[:i_on].mean())
        templ = np.mean(epochs, 0)
    art = np.zeros(n)
    lat = int(round(LATENCY_MS * 1e-3 * FS))
    if kind == "alpha":
        est = ETP(band, FS, 0.5, 0.064, 30, 0.05); step = 5; ds = 1
    else:
        est = ETP(band, 100, 2.0, 0.25, 15, 0.6); step = 20; ds = 10
    hp = butter(2, 0.5 if kind == "alpha" else 0.16, "highpass", fs=FS, output="sos") if mit != "M0" else None
    fires = []; last = -1e9; pending = []
    i = est.win * ds + 10
    thr_neg = None
    while i < n - 2000:
        # fire anything due
        seg = (x[i - est.win * ds:i] + art[i - est.win * ds:i])
        if hp is not None:
            seg = sosfilt(hp, np.concatenate([np.zeros(500), seg]))[500:]
        if ds > 1:
            seg = resample_poly(seg, 1, ds)
        tfire = None
        if (i - last) / FS >= refractory:
            if method == "etp":
                ph = est.predict(seg)
                j0 = int(np.ceil(lat / ds)); j1 = j0 + max(1, step // ds)
                d = wrap(ph[j0:j1 + 1] - target)
                cross = np.where((d[:-1] < 0) & (d[1:] >= 0) & (np.abs(d[:-1]) < 1.0))[0]
                if len(cross):
                    tfire = i + (j0 + cross[0] + 1) * ds
            else:  # Ngo threshold: negative half-wave peak below adaptive threshold, then fixed delay
                y = sosfilt(butter(2, (0.5, 2.0), "bandpass", fs=100, output="sos"), seg)
                if thr_neg is None:
                    thr_neg = -1.0 * np.std(y) * 1.2
                if y[-1] < thr_neg and y[-2] > y[-1] and False:
                    pass
                # local min just passed (one step ago) and below threshold
                for k in (len(y) - 3, len(y) - 2):
                    if y[k] < thr_neg and y[k] <= y[k - 1] and y[k] <= y[k + 1]:
                        back = (len(y) - 1 - k) * ds
                        tfire = max(i - back + int(NGO_DELAY_S * FS), i + lat)   # fixed delay from trough to up-state
                        break
        if tfire is not None and tfire < n - 2000:
            fires.append(tfire); last = tfire
            # add this train's artifact to the EEG from tfire on
            a_e = rng.normal(1, 0.1); a_m = rng.normal(1, 0.2)
            seg_art = ke * a_e + km * a_m
            seg_art = seg_art.copy(); seg_art[i_on:] += aep(len(seg_art) - i_on, amp=aep_amp)
            if templ is not None:
                seg_art = seg_art - templ + 0  # template also carries averaged EEG residue
            s0 = tfire - i_on
            if mit != "clean":
                art[s0:s0 + len(seg_art)] += seg_art[: max(0, min(len(seg_art), n - s0))]
            if second_click and kind == "so":
                pass
        i += step
    fires = np.array(fires, int)
    err = np.degrees(wrap(ph_true[fires] - target)) if len(fires) else np.array([])
    return dict(err=err, fires=fires, x=x, art=art, ph_true=ph_true)


def circ_stats(err_deg):
    a = np.radians(err_deg)
    R = np.abs(np.mean(np.exp(1j * a)))
    mean = np.degrees(np.angle(np.mean(np.exp(1j * a))))
    csd = np.degrees(np.sqrt(-2 * np.log(max(R, 1e-9))))
    return mean, csd, 100 * np.mean(np.abs(err_deg) <= 45)


def artifact_band_table():
    """Residual artifact in EEG bands after each mitigation, for a 50 ms and a 500 ms train,
    relative to typical EEG (alpha 20 uV, beta 5 uV RMS). Sweeps the electrical pickup level."""
    rows = []
    rng = np.random.default_rng(0)
    for train_ms in (50, 500):
        t1, K = kernels(train_ms)
        i_on = int(np.argmin(np.abs(t1)))
        for Ae in (1e2, 1e3, 1e4):
            for mit in ("M0", "M1", "M2", "M3", "M4"):
                bl = mit in ("M2", "M4")
                res = []
                for rep in range(40):
                    a = (K[("elec", bl)] * Ae / 1e3) * rng.normal(1, 0.1) + K[("mech", bl)] * rng.normal(1, 0.2)
                    if mit in ("M3", "M4"):
                        a = a - (K[("elec", bl)] * Ae / 1e3 + K[("mech", bl)]) + rng.normal(0, 20 / np.sqrt(50), len(a)) * 0
                    a = np.concatenate([np.zeros(500), a, np.zeros(500)])
                    if mit != "M0":
                        a = sosfilt(butter(2, 0.5, "highpass", fs=FS, output="sos"), a)
                    res.append(a)
                res = np.array(res)
                for band, nm in (((8, 13), "alpha"), ((13, 30), "beta"), ((0.5, 40), "broad")):
                    y = sosfiltfilt(butter(4, band, "bandpass", fs=FS, output="sos"), res, axis=1)
                    win = slice(500 + i_on, 500 + i_on + int((train_ms + 200) * 1e-3 * FS))
                    rows.append(dict(scenario="US artifact", train_ms=train_ms, elec_pickup_uV=Ae, mitigation=mit,
                                     band=nm, residual_rms_uV=round(float(np.sqrt(np.mean(y[:, win] ** 2))), 3)))
    return rows


def main():
    t0 = time.time()
    print(f"loop latency budget {LATENCY_MS:.2f} ms")
    rows = []
    art_rows = artifact_band_table()
    N.write_csv(N.RES / "N3c_artifact_residual.csv", art_rows)
    for r in art_rows:
        if r["elec_pickup_uV"] == 1e3 and r["band"] in ("alpha", "beta"):
            print(r)
    # ---- artifact illustration figure
    t, e, m, mask = train_raw(50)
    tt, K = kernels(50)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    zz = (t > -0.002) & (t < 0.006)
    axs[0].plot(t[zz] * 1e3, e[zz], color=N.C_CONT, lw=1); axs[0].fill_between(t[zz] * 1e3, 0, mask[zz] * e.max(), color="k", alpha=0.08, label="blanked samples")
    axs[0].set_xlabel("time from train start (ms)"); axs[0].set_ylabel("uV at amplifier input"); axs[0].set_title("Electrical pickup, every tone burst\n(PRF 1 kHz, 36% duty, 20 kHz sampling)"); axs[0].legend(fontsize=8)
    for (lab, bl, c) in (("no blanking", False, N.C_CONT), ("blanking", True, N.C_ADAPT)):
        axs[1].plot(tt * 1e3, K[("elec", bl)] + K[("mech", bl)], color=c, label=lab)
    axs[1].plot(tt * 1e3, K[("mech", False)], color=N.C_RAND, ls="--", label="mechanical part")
    axs[1].set_xlim(-50, 300); axs[1].set_xlabel("time from train start (ms)"); axs[1].set_ylabel("uV in EEG (1 kHz)")
    axs[1].set_title("What the EEG sees after the amplifier\n(50 ms train, 1 mV pickup)"); axs[1].legend(fontsize=8)
    sub = [r for r in art_rows if r["train_ms"] == 50 and r["band"] == "alpha"]
    for Ae, c in zip((1e2, 1e3, 1e4), (N.C_ADAPT, N.C_EEG, N.C_CONT)):
        v = [r["residual_rms_uV"] for r in sub if r["elec_pickup_uV"] == Ae]
        axs[2].semilogy(["none", "filter", "blank", "template", "blank+\ntemplate"], np.maximum(v, 1e-3), "o-", color=c, label=f"pickup {Ae / 1e3:g} mV")
    axs[2].axhline(20, color="k", ls=":", lw=1); axs[2].text(0, 22, "alpha rhythm ~20 uV", fontsize=8)
    axs[2].axhline(2, color="k", ls="--", lw=0.8); axs[2].text(0, 2.3, "10% of alpha", fontsize=8)
    axs[2].set_ylabel("residual in alpha band (uV RMS)"); axs[2].set_title("Residual artifact by mitigation"); axs[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(N.FIG / "N3c_us_artifact.png"); plt.close(fig)

    # ---- calibrate the Ngo fixed delay on a separate recording (fair to that method)
    global NGO_DELAY_S
    for it in range(2):
        r = run_loop("so", 3, "clean", 999, T=400.0, refractory=2.0, train_ms=100, method="ngo")
        mu = circ_stats(r["err"])[0]
        NGO_DELAY_S -= mu / 360 / 0.8
        print(f"Ngo delay calibration: bias {mu:.0f} deg -> delay {NGO_DELAY_S:.3f} s")
    # ---- phase-locked loops
    allerr = {}
    examples = {}
    for kind, refr, train_ms in (("alpha", 1.0, 50), ("alpha", 0.25, 50), ("so", 2.0, 100)):
        for snr in ((1, 3, 10) if kind == "alpha" and refr == 1.0 else (3,)):
            for mit in ("clean", "M0", "M1", "M2", "M3", "M4"):
                if refr == 0.25 and mit in ("M1", "M3"):
                    continue
                if kind == "so" and mit in ("M1", "M2", "M3"):
                    continue
                methods = ("etp", "ngo") if kind == "so" else ("etp",)
                for method in methods:
                    errs = []; nf = 0
                    for seed in (1, 2, 3):
                        r = run_loop(kind, snr, mit, seed * 100 + snr, refractory=refr, train_ms=train_ms, method=method,
                                     T=150.0 if kind == "alpha" else 400.0)
                        errs.append(r["err"]); nf += len(r["fires"])
                        if seed == 1 and snr == 3 and mit in ("clean", "M0", "M4") and method == "etp":
                            examples[(kind, refr, mit)] = r
                    err = np.concatenate(errs)
                    mu, csd, w45 = circ_stats(err)
                    key = f"{kind} refr {refr}s SNR {snr} {mit} {method}"
                    allerr[key] = err
                    rows.append(dict(scenario="Phase-locked", rhythm="mu-alpha 10 Hz (trough)" if kind == "alpha" else "slow wave 0.8 Hz (up-state)",
                                     refractory_s=refr, snr=snr, mitigation=mit, method="AR-predict (Zrenner-type)" if method == "etp" else "threshold + fixed delay (Ngo 2013)",
                                     triggers=nf, mean_err_deg=round(mu, 1), circ_sd_deg=round(csd, 1), within_45deg_pct=round(w45, 1)))
                    print(rows[-1], f"{time.time() - t0:.0f}s")
    N.write_csv(N.RES / "N3c_phase_summary.csv", rows)

    # ---- histogram figure
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    bins = np.linspace(-180, 180, 37)
    for ax, keys, title in (
            (axs[0], [("alpha refr 1.0s SNR 10 clean etp", "SNR 10"), ("alpha refr 1.0s SNR 3 clean etp", "SNR 3"), ("alpha refr 1.0s SNR 1 clean etp", "SNR 1")], "Alpha trough, no artifact: effect of SNR"),
            (axs[1], [("alpha refr 0.25s SNR 3 clean etp", "no artifact"), ("alpha refr 0.25s SNR 3 M0 etp", "artifact, no fix"), ("alpha refr 0.25s SNR 3 M4 etp", "artifact, blank+template")], "Alpha trough, dense triggers (every 0.25 s)"),
            (axs[2], [("so refr 2.0s SNR 3 clean etp", "AR predict, no artifact"), ("so refr 2.0s SNR 3 M4 etp", "AR predict, blank+template"), ("so refr 2.0s SNR 3 clean ngo", "Ngo threshold+delay")], "Slow-wave up-state")):
        for (k, lab), c in zip(keys, (N.C_ADAPT, N.C_EEG, N.C_CONT)):
            e = allerr[k]; mu, csd, w = circ_stats(e)
            ax.hist(e, bins=bins, histtype="step", lw=2, color=c, density=True, label=f"{lab}: SD {csd:.0f} deg, {w:.0f}% in +-45")
        ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("phase error at the moment the helmet fires (deg)"); ax.set_ylabel("density")
        ax.set_title(title, fontsize=11); ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(N.FIG / "N3c_phase_error_hist.png"); plt.close(fig)

    # ---- example time trace
    r0 = examples[("alpha", 0.25, "M0")]; r4 = examples[("alpha", 0.25, "M4")]
    fs_ = FS; a, b = int(30 * fs_), int(32.5 * fs_)
    tt = np.arange(a, b) / fs_
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    for ax, r, lab in ((axs[0], r0, "artifact, no mitigation"), (axs[1], r4, "artifact, blanking + template")):
        ax.plot(tt, r["x"][a:b] + r["art"][a:b], color="k", lw=0.7, label="EEG the loop sees")
        bp = sosfiltfilt(butter(4, (8, 13), "bandpass", fs=FS, output="sos"), r["x"])
        ax.plot(tt, bp[a:b], color=N.C_EEG, lw=1.2, alpha=0.8, label="true alpha (offline)")
        f = r["fires"][(r["fires"] >= a) & (r["fires"] < b)]
        for k_, fi in enumerate(f):
            ax.axvspan(fi / fs_, fi / fs_ + 0.05, color=N.C_CONT, alpha=0.25, label="helmet fires (50 ms)" if k_ == 0 else None)
        ax.set_ylabel("uV"); ax.set_title(f"Alpha-trough closed loop, {lab}"); ax.legend(fontsize=8, loc="upper right", ncol=3)
    axs[1].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(N.FIG / "N3c_phase_timetrace.png"); plt.close(fig)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
